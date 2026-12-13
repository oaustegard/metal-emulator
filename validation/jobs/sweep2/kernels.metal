// Kernels of the sweep2 job set: they separate terms the calib and sweep jobs leave entangled in the timing model
// (docs/DESIGN.md "Timing model"). Buffer 0 is the parameter block of ../calib/kernels.metal.
#include <metal_stdlib>
using namespace metal;

struct P { uint n; uint row; uint k; uint cols; float a; float b; uint pad0; uint pad1; };

// Dependent loads: p.k steps, each reads one word of a zero-filled buffer and moves p.pad0 words on (mask p.cols).
// One thread per row of the grid. The time per step is the load-to-use latency at the working-set size p.cols + 1 words.
kernel void chase(constant P &p [[buffer(0)]], const device uint *s [[buffer(1)]], device uint *d [[buffer(2)]],
                  uint3 g [[thread_position_in_grid]]) {
    uint i = g.y * p.row + g.x;
    if (i >= p.n) { return; }
    uint idx = (i * 17u) & p.cols;
    for (uint j = 0u; j < p.k; j++) { idx = (idx + s[idx] + p.pad0) & p.cols; }
    d[i] = idx;
}

// One thread that only stores: no load, so nothing waits on an earlier dispatch's store.
kernel void tiny_store(constant P &p [[buffer(0)]], device float *d [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    if (g.x == 0u && g.y == 0u) { d[0] = p.a; }
}

// One thread that loads one buffer and stores another: a load no earlier dispatch stored to.
kernel void tiny_copy(constant P &p [[buffer(0)]], const device float *s [[buffer(1)]], device float *d [[buffer(2)]],
                      uint3 g [[thread_position_in_grid]]) {
    if (g.x == 0u && g.y == 0u) { d[0] = s[0] + p.a; }
}

// The chain of alu_f32 with two dependent multiply-adds per loop iteration instead of one.
kernel void alu2_f32(constant P &p [[buffer(0)]], device float *d [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    uint i = g.y * p.row + g.x;
    if (i >= p.n) { return; }
    float x = float(i & 1023u) / 1024.0f;
    float a = p.a;
    float b = p.b;
    for (uint j = 0u; j < p.k; j++) { x = x * a + b; x = x * b + a; }
    d[i] = x;
}

// Four independent chains of alu_f32: the same loop control, four times the arithmetic, no longer dependency path.
kernel void alu_ilp4_f32(constant P &p [[buffer(0)]], device float *d [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    uint i = g.y * p.row + g.x;
    if (i >= p.n) { return; }
    float x0 = float(i & 1023u) / 1024.0f;
    float x1 = x0 + 0.25f;
    float x2 = x0 + 0.5f;
    float x3 = x0 + 0.75f;
    float a = p.a;
    float b = p.b;
    for (uint j = 0u; j < p.k; j++) { x0 = x0 * a + b; x1 = x1 * a + b; x2 = x2 * a + b; x3 = x3 * a + b; }
    d[i] = x0 + x1 + x2 + x3;
}

// matvec_f32_1 that reads the same 32 words of its row again and again: every load of w hits the L1, no new cache line
// is ever fetched, and the loop has the same instructions as matvec_f32_1.
kernel void matvec_reread_f32(constant P &p [[buffer(0)]], const device float *w [[buffer(1)]], const device float *x [[buffer(2)]],
                              device float *y [[buffer(3)]], uint3 g [[thread_position_in_grid]]) {
    uint r = g.y * p.row + g.x;
    if (r >= p.n) { return; }
    float acc = 0.0f;
    uint base = r * p.cols;
    for (uint c = 0u; c < p.cols; c++) { acc += float(w[base + (c & 31u)]) * float(x[c]); }
    y[r] = acc;
}
