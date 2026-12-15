// Kernels of the sweep6 job set (validation/README.md "sweep6"): loads that hit the L1, to separate the load-to-use
// latency of one access from the cost of the distinct cache lines one SIMD-group access touches. Buffer 0 is the
// parameter block of ../calib/kernels.metal. The working sets are 4 KB, except the sweep6_l1_set jobs (8 to 32 KB).
#include <metal_stdlib>
using namespace metal;

struct P { uint n; uint row; uint k; uint cols; float a; float b; uint pad0; uint pad1; };

// p.n threads, p.k iterations each. Thread l loads word (l % p.pad0) * 32 + (j & 31) of s: each access of a SIMD-group
// touches min(32, p.pad0) distinct 128-byte lines, and all threads together touch min(p.n, p.pad0) lines. The
// addresses do not depend on loaded data; the sum is one dependent add per iteration.
kernel void l1_spread(constant P &p [[buffer(0)]], const device float *s [[buffer(1)]], device float *d [[buffer(2)]],
                      uint3 g [[thread_position_in_grid]]) {
    uint l = g.x;
    if (l >= p.n) { return; }
    uint base = (l % p.pad0) * 32u;
    float acc = 0.0f;
    for (uint j = 0u; j < p.k; j++) { acc += s[base + (j & 31u)]; }
    d[l] = acc;
}

// One SIMD-group, p.k dependent loads per lane: idx = (idx + s[idx] + 32) & 1023 within a 4 KB buffer (1024 words,
// 32 lines). Lane l starts at line (l % p.pad0), so each access of the group touches p.pad0 distinct lines, and
// every load waits for the one before it.
kernel void l1_chase_lanes(constant P &p [[buffer(0)]], const device uint *s [[buffer(1)]], device uint *d [[buffer(2)]],
                           uint3 g [[thread_position_in_grid]]) {
    uint l = g.x;
    if (l >= p.n) { return; }
    uint idx = (l % p.pad0) * 32u;
    for (uint j = 0u; j < p.k; j++) { idx = (idx + s[idx] + 32u) & 1023u; }
    d[l] = idx;
}

// One thread, p.k dependent loads, each followed by E more dependent integer steps (x ^ c) + e before the next
// address: the load-to-use time is the intercept of the time per iteration against E.
#define CHASE_EXT(NAME, STEPS) \
kernel void NAME(constant P &p [[buffer(0)]], const device uint *s [[buffer(1)]], device uint *d [[buffer(2)]], \
                 uint3 g [[thread_position_in_grid]]) { \
    if (g.x != 0u) { return; } \
    uint c = p.cols; \
    uint e = p.pad1; \
    uint idx = 0u; \
    for (uint j = 0u; j < p.k; j++) { uint x = idx + s[idx]; STEPS idx = (x + 32u) & 1023u; } \
    d[0] = idx; \
}
#define SU x = (x ^ c) + e;
CHASE_EXT(l1_chase_e0, )
CHASE_EXT(l1_chase_e4, SU SU SU SU)
CHASE_EXT(l1_chase_e8, SU SU SU SU SU SU SU SU)
