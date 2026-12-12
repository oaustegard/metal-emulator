// Operators: arithmetic, bitwise, shifts, compound assignment, unary, ++/--,
// comparisons, logical, vector-scalar mixes, result types and promotion.
#include "check.h"
using namespace metal;

template <class V, class T, int N, class F> void each_lane(const V& got, F want, const char* what) {
    bool ok = true;
    for (int i = 0; i < N; ++i) ok = ok && mt::same<T>(got[i], want(i));
    mt::report(ok, what, __FILE__, __LINE__);
}

int main(int, char** argv) {
    // float vectors against scalar arithmetic, all sizes
    {
        float4 a(1.5f, -2.0f, 3.25f, 0.5f), b(4.0f, 0.5f, -1.0f, 8.0f);
        each_lane<float4, float, 4>(a + b, [&](int i) { return a[i] + b[i]; }, "f4 +");
        each_lane<float4, float, 4>(a - b, [&](int i) { return a[i] - b[i]; }, "f4 -");
        each_lane<float4, float, 4>(a * b, [&](int i) { return a[i] * b[i]; }, "f4 *");
        each_lane<float4, float, 4>(a / b, [&](int i) { return a[i] / b[i]; }, "f4 /");
        each_lane<float4, float, 4>(a * 2.0f, [&](int i) { return a[i] * 2.0f; }, "f4 * s");
        each_lane<float4, float, 4>(2.0f * a, [&](int i) { return 2.0f * a[i]; }, "s * f4");
        each_lane<float4, float, 4>(a - 1.0f, [&](int i) { return a[i] - 1.0f; }, "f4 - s");
        each_lane<float4, float, 4>(1.0f - a, [&](int i) { return 1.0f - a[i]; }, "s - f4");
        each_lane<float4, float, 4>(1.0f / b, [&](int i) { return 1.0f / b[i]; }, "s / f4");
        each_lane<float4, float, 4>(a / 4, [&](int i) { return a[i] / 4; }, "f4 / int");
        each_lane<float4, float, 4>(a + 1, [&](int i) { return a[i] + 1; }, "f4 + int");
        each_lane<float4, float, 4>(-a, [&](int i) { return -a[i]; }, "-f4");
        each_lane<float4, float, 4>(+a, [&](int i) { return a[i]; }, "+f4");
        float3 c(1, 2, 3), d(4, 5, 6);
        each_lane<float3, float, 3>(c * d + c, [&](int i) { return c[i] * d[i] + c[i]; }, "f3");
        float2 e(1, 2), g(3, 4);
        each_lane<float2, float, 2>(e - g, [&](int i) { return e[i] - g[i]; }, "f2");
        // signed zero survives splat and unary minus
        CHECK(std::signbit(float4(-0.0f).x) && std::signbit((-float4(0.0f)).w));
        CHECK(std::signbit((float4(-0.0f) * 1.0f).z));
        // inf / nan arithmetic follows IEEE
        float4 z(0.0f);
        float4 q = float4(1.0f) / z;
        CHECK(std::isinf(q.x) && q.y > 0);
        float4 nn = z / z;
        CHECK(nn.x != nn.x);
    }

    // integer vectors: wraparound, division, modulo
    {
        int4 a(7, -7, 100, -100), b(2, 2, -3, 7);
        CHECK_IS(a / b, 3, -3, -33, -14);
        CHECK_IS(a % b, 1, -1, 1, -2);
        CHECK_IS(a / 2, 3, -3, 50, -50);
        CHECK_IS(a % 5, 2, -2, 0, 0);
        CHECK_IS(a * b, 14, -14, -300, -700);
        uchar4 u(250, 1, 128, 255);
        CHECK_IS(u + uchar4(10), 4, 11, 138, 9);                // wraps in 8 bits
        CHECK_IS(u + 10, 4, 11, 138, 9);                        // int scalar converts to the element type
        CHECK_IS(u * 2, 244, 2, 0, 254);
        CHECK_IS(u - 1, 249, 0, 127, 254);
        CHECK_IS(uchar4(0) - 1, 255, 255, 255, 255);
        CHECK_TYPE(u + 10, uchar4);
        short2 s(32767, -32768);
        CHECK_IS(s + short2(1), -32768, -32767);
        uint4 w(0xFFFFFFFFu, 0, 1, 2);
        CHECK_IS(w + 1u, 0, 1, 2, 3);
        CHECK_IS(w * 2u, 0xFFFFFFFEu, 0, 2, 4);
        CHECK_IS(uint2(5, 6) / uint2(2, 4), 2, 1);
        ulong2 l(0xFFFFFFFFFFFFFFFFul, 1ul);
        CHECK_IS(l + 1ul, 0, 2);
        CHECK_IS(ulong2(1ul << 40, 3) * 2, 1ul << 41, 6);
    }

    // bitwise and shifts
    {
        uint4 a(0xF0F0F0F0u, 0x12345678u, 1, 0x80000000u), b(0x0FF00FF0u, 0xFFFF0000u, 3, 1);
        CHECK_IS(a & b, 0x00F000F0u, 0x12340000u, 1, 0);
        CHECK_IS(a | b, 0xFFF0FFF0u, 0xFFFF5678u, 3, 0x80000001u);
        CHECK_IS(a ^ b, 0xFF00FF00u, 0xEDCB5678u, 2, 0x80000001u);
        CHECK_IS(~b, 0xF00FF00Fu, 0x0000FFFFu, 0xFFFFFFFCu, 0xFFFFFFFEu);
        CHECK_IS(a & 0xFFu, 0xF0, 0x78, 1, 0);
        CHECK_IS(0xFFu & a, 0xF0, 0x78, 1, 0);
        CHECK_IS(a << 4, 0x0F0F0F00u, 0x23456780u, 16, 0);
        CHECK_IS(a >> 4, 0x0F0F0F0Fu, 0x01234567u, 0, 0x08000000u);
        CHECK_IS(a >> 31, 1, 0, 0, 1);
        uint4 sh(1, 2, 3, 4);
        CHECK_IS(uint4(1) << sh, 2, 4, 8, 16);
        CHECK_IS(uint4(256) >> sh, 128, 64, 32, 16);
        int4 sg(-16, -1, 16, -256);
        CHECK_IS(sg >> 2, -4, -1, 4, -64);                      // arithmetic shift for signed
        CHECK_IS(sg << 1, -32, -2, 32, -512);
        CHECK_IS(uint4(ushort4(1, 2, 3, 4)) << 16, 0x10000, 0x20000, 0x30000, 0x40000);   // as in the erisinky weight unpack
        CHECK_IS(1u << uint2(3, 4), 8, 16);                     // scalar << vector
        ushort4 us(0x1234, 0xFFFF, 0, 1);
        CHECK_IS(us >> 4, 0x123, 0xFFF, 0, 0);
        CHECK_IS(us << 4, 0x2340, 0xFFF0, 0, 0x10);             // truncated to 16 bits
        char4 c(-128, 127, 1, -1);
        CHECK_IS(c >> 1, -64, 63, 0, -1);
        bool4 p(true, false, true, false), r(true, true, false, false);
        CHECK_IS(p & r, true, false, false, false);
        CHECK_IS(p | r, true, true, true, false);
        CHECK_IS(p ^ r, false, true, true, false);
    }

    // comparisons give boolN
    {
        float4 a(1, 2, 3, 4), b(4, 2, 1, 5);
        CHECK_IS(a < b, true, false, false, true);
        CHECK_IS(a <= b, true, true, false, true);
        CHECK_IS(a > b, false, false, true, false);
        CHECK_IS(a >= b, false, true, true, false);
        CHECK_IS(a == b, false, true, false, false);
        CHECK_IS(a != b, true, false, true, true);
        CHECK_IS(a < 2.5f, true, true, false, false);
        CHECK_IS(2.5f < a, false, false, true, true);
        CHECK_IS(a == 2, false, true, false, false);
        CHECK_IS(a > 0, true, true, true, true);
        CHECK_TYPE(a < b, bool4);
        CHECK_TYPE(float3(1) < float3(2), bool3);
        CHECK_TYPE(float2(1) == 1.0f, bool2);
        float4 n(std::numeric_limits<float>::quiet_NaN(), 1, 2, 3);
        CHECK_IS(n == n, false, true, true, true);              // NaN compares unequal to itself
        CHECK_IS(n != n, true, false, false, false);
        CHECK_IS(n < 5.0f, false, true, true, true);
        CHECK_IS(half4(a) < half4(b), true, false, false, true);
        CHECK_IS(uchar4(200, 5, 0, 255) > uchar4(100), true, false, false, true);   // unsigned compare
        CHECK_IS(int4(-1, 0, 1, 2) < 0, true, false, false, false);
        CHECK_IS(uint4(0xFFFFFFFFu, 0, 1, 2) > 5u, true, false, false, false);
        CHECK_IS(bool2(true, false) == bool2(true, true), true, false);
        CHECK_IS(char4(-1, 1, 0, 5) < char4(0), true, false, false, false);
    }

    // logical operators on boolN, !, comparisons of comparisons
    {
        bool4 p(true, false, true, false), r(true, true, false, false);
        CHECK_IS(p && r, true, false, false, false);
        CHECK_IS(p || r, true, true, true, false);
        CHECK_IS(!p, false, true, false, true);
        CHECK_IS(!(p && r), false, true, true, true);
        float4 a(1, 2, 3, 4);
        CHECK_IS((a > 1.5f) && (a < 3.5f), false, true, true, false);
        CHECK_IS((a < 1.5f) || (a > 3.5f), true, false, false, true);
        CHECK(!all(a > 1.5f) && any(a > 1.5f));
        CHECK_IS(bool2(true, false) && true, true, false);
    }

    // compound assignment and ++/--
    {
        float4 v(1, 2, 3, 4);
        v += 1;
        CHECK_IS(v, 2, 3, 4, 5);
        v *= float4(2, 2, 0.5f, 0);
        CHECK_IS(v, 4, 6, 2, 0);
        v -= 1.0f;
        CHECK_IS(v, 3, 5, 1, -1);
        v /= 2;
        CHECK_IS(v, 1.5f, 2.5f, 0.5f, -0.5f);
        (v += 1) *= 2;                                          // compound assignments return the vector
        CHECK_IS(v, 5, 7, 3, 1);
        uint4 u(1, 2, 3, 4);
        u <<= 2;
        u |= 1u;
        u ^= uint4(1, 0, 1, 0);
        u &= 0xFFu;
        u >>= 1;
        u %= 7u;
        CHECK_IS(u, 2, 4, 6, 1);
        uchar4 c(250);
        c += 10;
        CHECK_IS(c, 4, 4, 4, 4);
        half4 h(1.0f);
        h += half4(0.5f);
        h *= (half)2.0f;
        CHECK_IS(h, 3, 3, 3, 3);
        int4 i(1, 2, 3, 4);
        CHECK_IS(++i, 2, 3, 4, 5);
        CHECK_IS(i++, 2, 3, 4, 5);
        CHECK_IS(i, 3, 4, 5, 6);
        CHECK_IS(--i, 2, 3, 4, 5);
        CHECK_IS(i--, 2, 3, 4, 5);
        CHECK_IS(i, 1, 2, 3, 4);
        float2 f(1.5f, 2.5f);
        f++;
        CHECK_IS(f, 2.5f, 3.5f);
        // float -> half assignment through compound: computed in the wider type, rounded back
        half4 hh((half)1.0f);
        hh += 0.0001f;
        CHECK_IS(hh, 1, 1, 1, 1);
    }

    // result types: same element type stays, a wider float scalar promotes, half stays half
    {
        half4 h((half)1.0f);
        float4 f(1.0f);
        half hs = (half)2.0f;
        CHECK_TYPE(h * hs, half4);
        CHECK_TYPE(hs * h, half4);
        CHECK_TYPE(h * 2, half4);                               // int scalar converts to half
        CHECK_TYPE(h * 2.0f, float4);                           // float scalar: float arithmetic, as in MSL
        CHECK_TYPE(f * hs, float4);                             // half scalar converts to float
        CHECK_TYPE(h + h, half4);
        CHECK_TYPE(f + 1, float4);
        CHECK_TYPE(int4(1) * 2, int4);
        CHECK_TYPE(uint4(1) + 1u, uint4);
        CHECK_TYPE(uchar4(1) + 1, uchar4);
        CHECK_TYPE(float2(1) + float2(2), float2);
        CHECK_TYPE(float4(1).xy + float2(1), float2);
        CHECK_TYPE(float4(1).xy + float4(1).zw, float2);
        CHECK_TYPE(float4(1).xyz * 2.0f, float3);
        CHECK_TYPE(-int4(1), int4);
        CHECK_TYPE(~uint4(1), uint4);
        CHECK_TYPE(!bool4(true), bool4);
        CHECK_IS(h * 2.0f, 2, 2, 2, 2);
        // the scalar keeps float precision before rounding back
        CHECK((float)(half4(float4(1.0f)) * 1.0001f).x == 1.0001f);
        half4 back = h * 2.0f;                                  // implicit float4 -> half4 (floating types mix freely)
        CHECK_IS(back, 2, 2, 2, 2);
    }

    // packed and swizzle operands
    {
        packed_float3 p(float3(1, 2, 3));
        CHECK_IS(p + float3(1), 2, 3, 4);
        CHECK_IS(p * 2.0f, 2, 4, 6);
        CHECK_IS(float3(1) + p, 2, 3, 4);
        CHECK_IS(p + p, 2, 4, 6);
        CHECK_IS(p == float3(1, 0, 3), true, false, true);
    }
    return mt::finish(argv[0]);
}
