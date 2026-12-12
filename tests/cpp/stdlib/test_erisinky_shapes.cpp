// Patterns copied from erisinky's .metal sources, rewritten by hand as
// metalemu/rewrite.py would (address spaces removed, float literals suffixed).
#include "check.h"
using namespace metal;

struct BQ { uchar qs[16]; uchar qh[4]; half d; };

template <int NR>
static float dot_nr(const float4* xv, const float4* wv, float wk) {
    float acc = 0.0f;
    for (int rr = 0; rr < NR; rr++) acc += dot(xv[rr], wv[rr]) * wk;
    return acc;
}

int main() {
    // q4 nibble unpack: float4(char4(as_type<uchar4>(vv.x & 0x0F0F0F0Fu)) - char4(8))
    {
        uint4 vv(0x0F0E0504u, 0x01020308u, 0x00000000u, 0x0A0B0C0Du);
        float4 wv[8];
        wv[0] = float4(char4(as_type<uchar4>(vv.x & 0x0F0F0F0Fu)) - char4(8));
        wv[1] = float4(char4(as_type<uchar4>(vv.y & 0x0F0F0F0Fu)) - char4(8));
        wv[4] = float4(char4(as_type<uchar4>((vv.x >> 4) & 0x0F0F0F0Fu)) - char4(8));
        CHECK_IS(wv[0], -4.0f, -3.0f, 6.0f, 7.0f);
        CHECK_IS(wv[1], 0.0f, -5.0f, -6.0f, -7.0f);
        CHECK_IS(wv[4], -8.0f, -8.0f, -8.0f, -8.0f);
    }
    // packed loads: uint qh = as_type<uint>(uchar4(*(const packed_uchar4 *) bq->qh))
    {
        BQ bq{};
        for (int i = 0; i < 16; i++) bq.qs[i] = (uchar)(i * 17 - 128);
        for (int i = 0; i < 4; i++) bq.qh[i] = (uchar)(0x10 + i);
        const uint qh = as_type<uint>(uchar4(*(const packed_uchar4*)bq.qh));
        CHECK(qh == 0x13121110u);
        const packed_char4* q = (const packed_char4*)bq.qs;
        float4 v = float4(char4(q[1]));
        CHECK_IS(v, (float)(char)bq.qs[4], (float)(char)bq.qs[5], (float)(char)bq.qs[6], (float)(char)bq.qs[7]);
        const packed_uchar4* qs4 = (const packed_uchar4*)bq.qs;
        uchar4 u = uchar4(qs4[2]);
        CHECK_IS(u, bq.qs[8], bq.qs[9], bq.qs[10], bq.qs[11]);
    }
    // ushort4 from packed_ushort4 at an offset (2-byte aligned)
    {
        uchar buf[24];
        for (int i = 0; i < 24; i++) buf[i] = (uchar)i;
        const uchar* bp = buf;
        const ushort4 qa = ushort4(((const packed_ushort4*)(bp + 2))[0]);
        const ushort4 qb = ushort4(((const packed_ushort4*)(bp + 2))[1]);
        CHECK_IS(qa, 0x0302, 0x0504, 0x0706, 0x0908);
        CHECK_IS(qb, 0x0B0A, 0x0D0C, 0x0F0E, 0x1110);
    }
    // half4 loads and accumulation into float4: y += float4(*(const half4 *)(yd + ...))
    {
        half yd[16];
        for (int i = 0; i < 16; i++) yd[i] = half((float)i * 0.5f);
        float4 y(1.0f);
        y += float4(*(const half4*)(yd + 4));
        CHECK_IS(y, 3.0f, 3.5f, 4.0f, 4.5f);
        half4 wv[4];
        for (int i = 0; i < 4; i++) wv[i] = half4(*(const half4*)(yd + 4 * i));
        half4* dst = wv;
        dst[1] = half4(float4(0.1f, 0.2f, 0.3f, 0.4f));
        CHECK(dst[1].x == half(0.1f));
        float4 acc = float4(0.0f);
        for (int i = 0; i < 4; i++) acc += float4(wv[i]) * 2.0f;
        CHECK(std::fabs(acc.x - 2.0f * (0.0f + (float)half(0.1f) + 4.0f + 6.0f)) < 1e-5f);
    }
    // float <-> uint bits, uint constants
    {
        float p[4] = {1.5f, 0.0f, 2.5f, 0.0f};
        float x = p[0];
        const uint u = as_type<uint>(x);
        CHECK(u == 0x3FC00000u);
        const uint ii = as_type<uint>(p[1]);
        CHECK(ii == 0u && 0xFFFFFFFFu != ii);
        float mi = as_type<float>(0x3F800000u);
        CHECK(mi == 1.0f);
    }
    // vector math: dot, fma, mix of float4, scalar splat, swizzles
    {
        float4 a(1.0f, 2.0f, 3.0f, 4.0f), b(0.5f);
        CHECK(dot(a, b) == 5.0f);
        float4 xv[2] = {a, b}, wv[2] = {b, a};
        CHECK(dot_nr<2>(xv, wv, 2.0f) == 20.0f);
        float4 c = fma(a, b, float4(1.0f));
        CHECK_IS(c, 1.5f, 2.0f, 2.5f, 3.0f);
        float2 lo = a.xy + a.zw;
        CHECK_IS(lo, 4.0f, 6.0f);
        a.zw = float2(0.0f);
        CHECK_IS(a, 1.0f, 2.0f, 0.0f, 0.0f);
        float4 e = float4(exp(a.x), exp2(a.y), 0.0f, 1.0f);
        CHECK(std::fabs(e.x - 2.7182817f) < 1e-6f && e.y == 4.0f);
    }
    // casts used with int/uint/ushort/char
    {
        float f = 3.75f;
        CHECK((int)f == 3 && (uint)f == 3u && (ushort)70000u == 4464 && (char)200 == -56 && (uchar)300 == 44);
        int4 i4 = int4(float4(1.9f, -1.9f, 2.0f, 0.0f));
        CHECK_IS(i4, 1, -1, 2, 0);
        uint4 u4 = uint4(1u, 2u, 3u, 4u) << 4;
        CHECK_IS(u4, 16u, 32u, 48u, 64u);
        short4 s4 = short4(-1, 2, -3, 4);
        CHECK_IS(float4(s4), -1.0f, 2.0f, -3.0f, 4.0f);
        uchar4 uc = uchar4(250, 3, 4, 5);
        CHECK_IS(int4(uc) + int4(10), 260, 13, 14, 15);
        half2 h2(half(1.5f), half(2.5f));
        CHECK_IS(float2(h2) * 2.0f, 3.0f, 5.0f);
    }
    return mt::finish("test_erisinky_shapes");
}
