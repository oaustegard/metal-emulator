// Construction mixes, conversions (truncation, saturation, rounding, NaN/inf), casts,
// packed vector conversions, default values.
#include "check.h"
using namespace metal;

static const float kNaN = std::numeric_limits<float>::quiet_NaN();
static const float kInf = std::numeric_limits<float>::infinity();

int main(int, char** argv) {
    // default: zero
    CHECK_IS(float4(), 0, 0, 0, 0);
    CHECK_IS(uchar3(), 0, 0, 0);
    CHECK_IS(bool2(), false, false);
    CHECK_IS(half4(), 0, 0, 0, 0);

    // splat
    CHECK_IS(float4(2.5f), 2.5f, 2.5f, 2.5f, 2.5f);
    CHECK_IS(float3(7), 7, 7, 7);
    CHECK_IS(half2(1.5f), 1.5f, 1.5f);
    CHECK_IS(int4(-3), -3, -3, -3, -3);
    CHECK_IS(uchar4(300), 44, 44, 44, 44);          // wraps like C
    CHECK_IS(ulong2(5ul), 5, 5);
    CHECK_IS(bool3(2), true, true, true);           // nonzero is true
    CHECK_IS(bool2(0.0f), false, false);
    CHECK_IS(bool2(kNaN), true, true);
    CHECK_IS(bool3(-0.0f), false, false, false);
    { float4 v = 3.0f; CHECK_IS(v, 3, 3, 3, 3); }   // implicit splat
    { float4 v; v = 4.0f; CHECK_IS(v, 4, 4, 4, 4); }
    CHECK_IS(float4(half(1.5f)), 1.5f, 1.5f, 1.5f, 1.5f);

    // scalars, any numeric types
    CHECK_IS(float4(1, 2, 3, 4), 1, 2, 3, 4);
    CHECK_IS(float4(1, 2.5f, 3u, (half)4.0f), 1, 2.5f, 3, 4);
    CHECK_IS(int2(1.9f, -1.9f), 1, -1);             // truncation toward zero
    CHECK_IS(half3(1, 2, 3), 1, 2, 3);
    CHECK_IS(uchar2(255, 256), 255, 0);

    // mixes of scalars and vectors summing to N
    {
        float2 a(1, 2), b(3, 4);
        float3 c(5, 6, 7);
        float4 d(8, 9, 10, 11);
        CHECK_IS(float4(a, b), 1, 2, 3, 4);
        CHECK_IS(float4(a, 9, 10), 1, 2, 9, 10);
        CHECK_IS(float4(9, a, 10), 9, 1, 2, 10);
        CHECK_IS(float4(9, 10, a), 9, 10, 1, 2);
        CHECK_IS(float4(c, 1), 5, 6, 7, 1);
        CHECK_IS(float4(0, c), 0, 5, 6, 7);
        CHECK_IS(float3(a, 3), 1, 2, 3);
        CHECK_IS(float3(3, a), 3, 1, 2);
        CHECK_IS(float2(c.x, d.w), 5, 11);
        CHECK_IS(float4(a.xy, c.z, d.w), 1, 2, 7, 11);                // swizzle arguments
        CHECK_IS(float4(d.zw, d.xy), 10, 11, 8, 9);
        CHECK_IS(float4(c.zyx, 0.5f), 7, 6, 5, 0.5f);
        CHECK_IS(float4(d.xyz, d.w), 8, 9, 10, 11);
        CHECK_IS(float4(a.yx, b.yx), 2, 1, 4, 3);
        CHECK_IS(float4(half2(1, 2), half2(3, 4)), 1, 2, 3, 4);        // other element types, element-wise
        CHECK_IS(half4(float2(1.5f, 2.5f), 3, 4), 1.5f, 2.5f, 3, 4);
        CHECK_IS(uint4(ushort2(1, 2), 3, 4), 1, 2, 3, 4);
        CHECK_IS(int4(float2(1.5f, -1.5f), float2(2.9f, -2.9f)), 1, -1, 2, -2);
        CHECK_IS(half4(as_type<half2>(0x40003c00u), as_type<half2>(0x44004200u)), 1, 2, 3, 4);
    }

    // brace initialisation
    { float4 v = {1, 2, 3, 4}; CHECK_IS(v, 1, 2, 3, 4); }
    { float4 v{1.0f, 2.0, 3, 4u}; CHECK_IS(v, 1, 2, 3, 4); }
    { float3 v = {float2(1, 2), 3}; CHECK_IS(v, 1, 2, 3); }
    { uint3 v = {}; CHECK_IS(v, 0, 0, 0); }

    // element-wise conversions
    CHECK_IS(int4(float4(1.9f, -1.9f, 2.5f, -2.5f)), 1, -1, 2, -2);
    CHECK_IS(int4(float4(0.99999994f, -0.99999994f, 2147483520.0f, -2147483648.0f)), 0, 0, 2147483520, (-2147483647 - 1));
    CHECK_IS(uint4(float4(0.5f, 3.99f, 255.0f, 65536.0f)), 0, 3, 255, 65536);
    // out of range float -> integer saturates and NaN gives 0 (GPU behaviour; C leaves it undefined)
    CHECK_IS(uint4(float4(-1.5f, kInf, 1e10f, kNaN)), 0, 4294967295u, 4294967295u, 0);
    CHECK_IS(int4(float4(kInf, -kInf, 3e9f, -3e9f)), 2147483647, -2147483647 - 1, 2147483647, -2147483647 - 1);
    CHECK_IS(uchar4(float4(300, -5, 255.5f, 0.5f)), 255, 0, 255, 0);
    CHECK_IS(char4(float4(200, -200, 127.9f, -128.9f)), 127, -128, 127, -128);
    CHECK_IS(short2(float2(40000, -40000)), 32767, -32768);
    CHECK_IS(ushort2(float2(70000, -1)), 65535, 0);
    CHECK_IS(ulong2(float2(-1, 1e30f)), 0, 18446744073709551615ul);
    CHECK_IS(long2(float2(1e30f, -1e30f)), 9223372036854775807l, (-9223372036854775807l - 1));
    CHECK_IS(int2(half2(1.75f, -2.5f)), 1, -2);
    CHECK_IS(int2(half2(metal::numeric_limits<half>::infinity(), -metal::numeric_limits<half>::infinity())), 2147483647, -2147483647 - 1);
    // integer -> float
    CHECK_IS(float4(int4(1, -2, 3, -4)), 1, -2, 3, -4);
    CHECK_IS(float2(uint2(16777217u, 4294967295u)), 16777216.0f, 4294967296.0f);  // rounds to nearest even
    CHECK_IS(half2(int2(2049, 65519)), 2048, 65504);                                // 2049 ties to even; 65519 rounds down
    CHECK_IS(half2(int2(65520, 100000)), metal::numeric_limits<half>::infinity(), metal::numeric_limits<half>::infinity());
    // integer -> integer: C semantics (modulo 2^n, sign extension)
    CHECK_IS(uchar4(int4(256, 257, -1, 511)), 0, 1, 255, 255);
    CHECK_IS(int2(char2(-1, 127)), -1, 127);
    CHECK_IS(uint2(char2(-1, 127)), 4294967295u, 127);
    CHECK_IS(int2(uchar2(255, 128)), 255, 128);
    CHECK_IS(short4(ushort4(65535, 32768, 1, 0)), -1, -32768, 1, 0);
    // bool
    CHECK_IS(bool4(float4(0, -0.0f, 2, kNaN)), false, false, true, true);
    CHECK_IS(bool2(int2(0, -5)), false, true);
    CHECK_IS(int3(bool3(true, false, true)), 1, 0, 1);
    CHECK_IS(float2(bool2(true, false)), 1, 0);

    // float -> half: round to nearest even, overflow to inf, NaN and inf preserved
    {
        const float one = 1.0f, ulp = 0x1p-10f;
        float4 f(one + ulp / 2, one + 1.5f * ulp, 65519.0f, 65520.0f);
        half4 h(f);
        CHECK_IS(h, 1.0f, 1.0f + 2 * ulp, 65504.0f, metal::numeric_limits<half>::infinity());
        CHECK_IS(half4(float4(kInf, -kInf, 1e10f, -1e10f)), metal::numeric_limits<half>::infinity(), -metal::numeric_limits<half>::infinity(),
                 metal::numeric_limits<half>::infinity(), -metal::numeric_limits<half>::infinity());
        half2 n(float2(kNaN, -kNaN));
        CHECK(n.x != n.x && n.y != n.y);
        // subnormals: 2^-24 is the smallest; 2^-25 ties to even (zero); a bit above rounds up
        CHECK_IS(half4(float4(0x1p-24f, 0x1p-25f, 0x1.8p-25f, 0x1p-26f)), 0x1p-24f, 0.0f, 0x1p-24f, 0.0f);
        CHECK_IS(half2(float2(-0.0f, 0.0f)), -0.0f, 0.0f);
        CHECK(std::signbit((float)half2(float2(-0.0f, 0.0f)).x));
        CHECK(std::signbit((float)half2(float2(-1e-10f, 0.0f)).x));  // underflow keeps the sign
        CHECK_IS(half2(float2(65504.0f, -65504.0f)), 65504.0f, -65504.0f);
    }
    // half -> float exact
    {
        half4 h(float4(0.1f, 1.0f / 3, 1000.7f, -65504.0f));
        float4 f(h);
        CHECK(f.x == (float)h.x && f.y == (float)h.y && f.z == (float)h.z && f.w == -65504.0f);
        CHECK(f.x != 0.1f);  // 0.1 is not representable in half
    }
    // float -> bfloat16: round to nearest even on the top 16 bits
    {
        bfloat4 b(float4(1.0f + 0x1p-8f, 1.0f + 3 * 0x1p-8f, 3.14159265f, 1e30f));
        CHECK((float)b.x == 1.0f);                       // tie to even
        CHECK((float)b.y == 1.0f + 0x1p-6f);             // tie to even (upward)
        CHECK((float)b.z == 3.140625f);
        CHECK(std::fabs((float)b.w / 1e30f - 1.0f) < 0.004f);
        bfloat2 nn(float2(kNaN, kInf));
        CHECK(nn.x != nn.x && (float)nn.y == kInf);
        float4 back(bfloat4(float4(1, 2, 3, 4)));
        CHECK_IS(back, 1, 2, 3, 4);
    }

    // C-style casts and static_cast convert element-wise (not bit casts)
    {
        half4 h(float4(1.5f, -2.5f, 3.5f, 4.5f));
        CHECK_IS((float4)h, 1.5f, -2.5f, 3.5f, 4.5f);
        CHECK_IS(static_cast<float4>(h), 1.5f, -2.5f, 3.5f, 4.5f);
        float4 f(1.9f, -1.9f, 2.1f, 0.0f);
        CHECK_IS((int4)f, 1, -1, 2, 0);
        CHECK_IS(static_cast<int4>(f), 1, -1, 2, 0);
        CHECK_IS((uint4)ushort4(1, 2, 3, 4), 1, 2, 3, 4);
        CHECK_IS((float4)3.5f, 3.5f, 3.5f, 3.5f, 3.5f);       // scalar cast splats
        CHECK_IS((float3)f.xyz, 1.9f, -1.9f, 2.1f);

        CHECK(((half4)f).x == (half)1.9f);
    }

    // packed vectors convert to and from the vector types
    {
        packed_float3 p(float3(1, 2, 3));
        CHECK(p.x == 1 && p.y == 2 && p.z == 3 && p[1] == 2);
        float3 v = p;
        CHECK_IS(v, 1, 2, 3);
        p = float3(4, 5, 6);
        CHECK(p.x == 4 && p.z == 6);
        packed_float4 q(float4(1, 2, 3, 4));
        CHECK(q.w == 4 && q.a == 4 && q.r == 1);
        uchar b[4] = {1, 2, 0xFF, 0x80};
        const packed_char4* pc = reinterpret_cast<const packed_char4*>(b);   // as in `*(device const packed_char4 *) p`
        CHECK_IS(char4(*pc), 1, 2, -1, -128);
        CHECK_IS(float4(char4(*pc)), 1, 2, -1, -128);
        CHECK_IS(float4(*pc), 1, 2, -1, -128);                              // packed converts element-wise too
        const packed_uchar4* pu = reinterpret_cast<const packed_uchar4*>(b);
        CHECK_IS(uint4(*pu), 1, 2, 255, 128);
        uint w[3] = {7, 8, 9};
        const uint3 sc = *reinterpret_cast<const packed_uint3*>(w);        // `const uint3 sc3 = *(device const packed_uint3 *)`
        CHECK_IS(sc, 7, 8, 9);
        packed_half2 ph(half2(1.0f, 2.0f));
        CHECK((float)ph.y == 2.0f);
        char4 c(1, 2, 3, 4);
        packed_char4 pk = c;
        CHECK(pk.x == 1 && pk.w == 4);
        // packed in arithmetic
        CHECK_IS(*pc + char4(1), 2, 3, 0, -127);
    }

    // proxies convert like vectors
    {
        float4 v(1, 2, 3, 4);
        float2 a = v.zw;
        float3 b = v.xyz;
        float4 c = v.wzyx;
        CHECK_IS(a, 3, 4);
        CHECK_IS(b, 1, 2, 3);
        CHECK_IS(c, 4, 3, 2, 1);
        float4 d = v.xxxx;
        CHECK_IS(d, 1, 1, 1, 1);
        half2 h = float2(v.zw);  // swizzle -> float2 -> half2
        CHECK_IS(h, 3, 4);
    }
    return mt::finish(argv[0]);
}
