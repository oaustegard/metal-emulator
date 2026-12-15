// Kernels of the sweep5 job set (validation/README.md "sweep5"): longer dependency chains than sweep4 and the same
// chains across grid sizes, to separate the per-iteration cost of a loop, the latency of one dependent step and
// the issue rate of a full GPU. Buffer 0 is the parameter block of ../calib/kernels.metal.
#include <metal_stdlib>
using namespace metal;

struct P { uint n; uint row; uint k; uint cols; float a; float b; uint pad0; uint pad1; };

// p.k iterations of a chain of dependent steps x = x * x + c (c = 0.1875: x stays in [0, 0.25], see sweep4).
#define DEPF(NAME, STEPS) \
kernel void NAME(constant P &p [[buffer(0)]], device float *d [[buffer(1)]], uint3 g [[thread_position_in_grid]]) { \
    uint i = g.y * p.row + g.x; \
    if (i >= p.n) { return; } \
    float x = float(i & 1023u) / 4096.0f; \
    float c = p.b; \
    for (uint j = 0u; j < p.k; j++) { STEPS } \
    d[i] = x; \
}
#define SF x = x * x + c;
#define SF4 SF SF SF SF
#define SF8 SF4 SF4
DEPF(dep1_f32, SF)
DEPF(dep8_f32, SF8)
DEPF(dep16_f32, SF8 SF8)
DEPF(dep32_f32, SF8 SF8 SF8 SF8)

// The same on u32: x = (x ^ c) + e, two dependent integer ops per step.
#define SU x = (x ^ c) + e;
kernel void dep8_u32(constant P &p [[buffer(0)]], device uint *d [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    uint i = g.y * p.row + g.x;
    if (i >= p.n) { return; }
    uint x = i;
    uint c = p.cols;
    uint e = p.pad0;
    for (uint j = 0u; j < p.k; j++) { SU SU SU SU SU SU SU SU }
    d[i] = x;
}

// Two independent chains of dep8_f32.
kernel void dep8x2_f32(constant P &p [[buffer(0)]], device float *d [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    uint i = g.y * p.row + g.x;
    if (i >= p.n) { return; }
    float x = float(i & 1023u) / 4096.0f;
    float y = 0.25f - x;
    float c = p.b;
    for (uint j = 0u; j < p.k; j++) {
        SF8
        y = y * y + c; y = y * y + c; y = y * y + c; y = y * y + c; y = y * y + c; y = y * y + c; y = y * y + c; y = y * y + c;
    }
    d[i] = x + y;
}
