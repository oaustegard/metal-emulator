// Kernels of the sweep3 job set: dependent loads through a working set the walk really covers, so the time per step is the
// latency of the memory level that holds the buffer (docs/DESIGN.md "Timing model", validation/README.md "sweep3").
#include <metal_stdlib>
using namespace metal;

struct P { uint n; uint row; uint k; uint cols; float a; float b; uint pad0; uint pad1; };

// One thread walks p.k steps through a buffer of p.cols + 1 words. The index moves by the full-period LCG idx*1664525 + 1013904223
// (modulo the power of two p.cols + 1: multiplier = 1 mod 4 and an odd increment, so the walk visits every word once per period, a
// pseudo-random single cycle with no stride a prefetcher could follow). The buffer is zero-filled and each step adds the word it
// loads, so the next address waits for the load. The walk starts where the previous dispatch stopped (d[0], zero on a fresh buffer):
// a pass of repeated dispatches keeps reaching lines it has not touched since the buffer was filled, until it has gone round the cycle.
kernel void chase_lcg(constant P &p [[buffer(0)]], const device uint *s [[buffer(1)]], device uint *d [[buffer(2)]],
                      uint3 g [[thread_position_in_grid]]) {
    uint i = g.y * p.row + g.x;
    if (i >= p.n) { return; }
    uint idx = d[0];
    for (uint j = 0u; j < p.k; j++) { idx = (idx * 1664525u + 1013904223u + s[idx]) & p.cols; }
    d[0] = idx;
}
