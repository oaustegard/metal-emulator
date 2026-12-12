#include <metal_stdlib>
using namespace metal;
struct P { uint n; float scale; };
kernel void reduce(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                   constant P& p [[buffer(2)]],
                   uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float part[8];
    float v = gid < p.n ? x[gid] * p.scale : 0.0;
    v = simd_sum(v);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float s = 0; for (int i = 0; i < 8; i++) s += part[i]; out[tgid] = s; }
}
kernel void racy(device float* out [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float t[256];
    t[tid] = tid;
    out[tid] = t[(tid + 64) % 256];   // no barrier: cross-simdgroup RAW
}
kernel void oob(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    out[gid + 1] = 1.0;
}
