// Swizzles as kernels use them: assignment, compound assignment, overlap, arguments
// to functions and operators, lo/hi/even/odd, component access.
#include "check.h"
using namespace metal;

int main(int, char** argv) {
    // lo / hi / even / odd of 4-component vectors
    {
        float4 v(1, 2, 3, 4);
        CHECK_IS(v.lo, 1, 2);
        CHECK_IS(v.hi, 3, 4);
        CHECK_IS(v.even, 1, 3);
        CHECK_IS(v.odd, 2, 4);
        v.hi = float2(7, 8);
        CHECK_IS(v, 1, 2, 7, 8);
    }

    // the usual ways kernels use swizzles
    {
        float4 v(1, 2, 3, 4), w(5, 6, 7, 8);
        v.xy = float2(10, 20);
        CHECK_IS(v, 10, 20, 3, 4);
        v.zw += 1;
        CHECK_IS(v, 10, 20, 4, 5);
        v.zw -= float2(1, 2);
        CHECK_IS(v, 10, 20, 3, 3);
        v.xy = v.yx;                      // overlapping source and destination: a swap
        CHECK_IS(v, 20, 10, 3, 3);
        v.xyz = v.zyx;
        CHECK_IS(v, 3, 10, 20, 3);
        v.xy = w.zw;                      // different proxy types
        CHECK_IS(v, 7, 8, 20, 3);
        v.zw = w.zw;
        v.xy = v.xy;                      // same proxy type, self assignment
        CHECK_IS(v, 7, 8, 7, 8);
        w.xy = v.zw;                      // same proxy type, other vector
        CHECK_IS(w, 7, 8, 7, 8);
        w.rgb = float3(1, 2, 3);
        CHECK_IS(w, 1, 2, 3, 8);
        w.ba *= 2.0f;
        CHECK_IS(w, 1, 2, 6, 16);
        w.xy = 5.0f;                      // scalar splats into the selection
        CHECK_IS(w, 5, 5, 6, 16);

        float4 a(1, 2, 3, 4), b(4, 3, 2, 1);
        CHECK(dot(a.xyz, b.xyz) == 1 * 4 + 2 * 3 + 3 * 2);
        CHECK(dot(a.xy, b.yx) == 1 * 3 + 2 * 4);
        CHECK_IS(a.xy * 2.0f, 2, 4);
        CHECK_IS(2.0f * a.zw, 6, 8);
        CHECK_IS(a.xy + b.zw, 3, 3);
        CHECK_IS(a.xyz - b.xyz, -3, -1, 1);
        CHECK_IS(-a.xy, -1, -2);
        CHECK_IS(a.wzyx, 4, 3, 2, 1);
        CHECK_IS(float2(a.zw), 3, 4);
        CHECK_IS(max(a.xy, b.xy), 4, 3);
        CHECK_IS(clamp(a.xyz, 1.5f, 2.5f), 1.5f, 2, 2.5f);
        CHECK(length(float3(a.x, a.y, a.z).xy) == std::sqrt(5.0f));
        CHECK_IS(a.xy == b.xy, false, false);
        CHECK_IS(a.xy < b.xy, true, true);
        CHECK(any(a.xy < b.xy) && !all(a.xy == b.xy));

        // scalar component access and writes
        a.x = 9;
        a.w += 1;
        a[2] = 7;
        a[1] *= 2;
        CHECK_IS(a, 9, 4, 7, 5);
        CHECK(a[0] == 9 && a.r == 9 && a.g == 4 && a.b == 7 && a.a == 5);
        a.r = 1;
        CHECK(a.x == 1);
        const float4 ca(1, 2, 3, 4);
        CHECK(ca.y == 2 && ca[3] == 4);
        CHECK_IS(ca.zy, 3, 2);

        // swizzles of function results
        auto f = [] { return float4(1, 2, 3, 4); };
        CHECK_IS(f().yz, 2, 3);
        CHECK(f().w == 4);
        // swizzle of a swizzle
        CHECK_IS(float3(a.xyz).zy, 7, 4);
        // half and integer vectors
        half4 h(float4(1.5f, 2.5f, 3.5f, 4.5f));
        h.xy = h.zw;
        CHECK_IS(h, 3.5f, 4.5f, 3.5f, 4.5f);
        uint4 u(1, 2, 3, 4);
        u.xy <<= 4;
        CHECK_IS(u, 16, 32, 3, 4);
        u.zw |= uint2(0x100, 0x200);
        CHECK_IS(u, 16, 32, 0x103, 0x204);
        u.xy = u.xy >> 1;
        CHECK_IS(u, 8, 16, 0x103, 0x204);
    }
    return mt::finish(argv[0]);
}
