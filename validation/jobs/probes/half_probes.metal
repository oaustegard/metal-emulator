// Probes whose answer only the Mac can give (docs/DESIGN.md, Decisions: half semantics).
#include <metal_stdlib>
using namespace metal;

// Scalar half `a*a + c`, half4 `av*av + cv` and fma(a, a, c) on inputs where fusing changes the result:
// a = 1 + 2^-10, c = -(1 + 2^-9). Fused: 2^-20 (half 0x0010... as a subnormal); rounded product then add: 0.
// The emulator rounds the scalar expression once (fused) and each half4 operation separately.
kernel void half_fma_probe(device const half *a [[buffer(0)]], device const half *c [[buffer(1)]],
                           device ushort *o [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    const half sa = a[0], sc = c[0];
    const half s = sa * sa + sc;
    const half4 av = half4(a[0], a[1], a[2], a[3]);
    const half4 cv = half4(c[0], c[1], c[2], c[3]);
    const half4 v = av * av + cv;
    const half f = fma(sa, sa, sc);
    o[0] = as_type<ushort>(s);
    o[1] = as_type<ushort>(v.x);
    o[2] = as_type<ushort>(f);
    o[3] = 0;
}

// The type of `half4 * float`: sizeof the result (8 = half4, 16 = float4), the exact float value of its first
// lane, and the raw bytes of the result. h = 0.1h (0x2E66 = 0.0999755859375), s = 3.0f. As float4 the lane is
// 0.2999267578125; as half4 it is rounded to half first.
kernel void half4_times_float_probe(device const half *h [[buffer(0)]], constant float &s [[buffer(1)]],
                                    device uint *o [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    const half4 hv = half4(h[0], h[1], h[2], h[3]);
    const auto r = hv * s;
    o[0] = (uint)sizeof(r);
    o[1] = as_type<uint>((float)r.x);
    thread const uchar *p = (thread const uchar *)&r;
    device uchar *ob = (device uchar *)(o + 4);
    for (uint i = 0; i < sizeof(r); ++i) ob[i] = p[i];
}
