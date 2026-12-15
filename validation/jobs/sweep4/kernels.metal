// Kernels of the sweep4 job set (validation/README.md "sweep4"): a second family of read-after-write dispatches, so
// `chain_us` no longer rests on calib_tiny alone, and dependency chains of 1 to 8 steps per loop iteration, so the
// step latency is a slope rather than one loop's time. Buffer 0 is the parameter block of ../calib/kernels.metal.
#include <metal_stdlib>
using namespace metal;

struct P { uint n; uint row; uint k; uint cols; float a; float b; uint pad0; uint pad1; };

// One thread loads d[0] and stores d[64], a different 128-byte line of the same buffer. No dispatch loads a word an
// earlier one stored, but each reads a buffer the previous dispatch wrote.
kernel void raw_far(constant P &p [[buffer(0)]], device float *d [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    if (g.x == 0u && g.y == 0u) { d[64] = d[0] + p.a; }
}

// d[i] = d[i] + p.a for i < p.n: calib_tiny on p.n threads, each loading the word it stored in the previous dispatch.
kernel void rmw_f32(constant P &p [[buffer(0)]], device float *d [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    uint i = g.y * p.row + g.x;
    if (i >= p.n) { return; }
    d[i] = d[i] + p.a;
}

// p.k iterations of DEP dependent steps x = x * x + c. With c = 0.1875 the map has an attracting fixed point at 0.25
// and x starts in [0, 0.25), so x stays finite and normal. No compiler can merge two steps, unlike x * a + b with
// loop-invariant a and b.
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
DEPF(dep1_f32, SF)
DEPF(dep2_f32, SF SF)
DEPF(dep4_f32, SF SF SF SF)
DEPF(dep8_f32, SF SF SF SF SF SF SF SF)

// The same on u32: x = (x ^ c) + e, two dependent integer ops per step, wrapping.
#define DEPU(NAME, STEPS) \
kernel void NAME(constant P &p [[buffer(0)]], device uint *d [[buffer(1)]], uint3 g [[thread_position_in_grid]]) { \
    uint i = g.y * p.row + g.x; \
    if (i >= p.n) { return; } \
    uint x = i; \
    uint c = p.cols; \
    uint e = p.pad0; \
    for (uint j = 0u; j < p.k; j++) { STEPS } \
    d[i] = x; \
}
#define SU x = (x ^ c) + e;
DEPU(dep1_u32, SU)
DEPU(dep4_u32, SU SU SU SU)

// Two independent chains of dep4_f32: the same dependency path, twice the arithmetic.
kernel void dep4x2_f32(constant P &p [[buffer(0)]], device float *d [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    uint i = g.y * p.row + g.x;
    if (i >= p.n) { return; }
    float x = float(i & 1023u) / 4096.0f;
    float y = 0.25f - x;
    float c = p.b;
    for (uint j = 0u; j < p.k; j++) { SF SF SF SF y = y * y + c; y = y * y + c; y = y * y + c; y = y * y + c; }
    d[i] = x + y;
}
