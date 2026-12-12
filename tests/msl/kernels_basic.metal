#include <metal_stdlib>
using namespace metal;
struct P { uint n; float k; };
constant float LUT[4] = { 0.5, 1e-6, 2., 4.0 };
constant uint KK = 3;
kernel void scale(device const float * in [[buffer(0)]], device float * out [[buffer(1)]],
                  constant P & p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < p.n) out[gid] = in[gid] * p.k + 0.5;
}
[[host_name("renamed")]] kernel void orig(device float * out [[buffer(0)]], uint gid [[thread_position_in_grid]]) [[max_total_threads_per_threadgroup(64)]] {
    out[gid] = LUT[gid & 3];
}
kernel void tgsum(device const float * in [[buffer(0)]], device float * out [[buffer(1)]],
                  threadgroup float * extra [[threadgroup(0)]],
                  uint tid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float sh[4][2], total;
    threadgroup uint a, b[2];
    threadgroup float * q = (threadgroup float *) sh[0];
    sh[tid][0] = in[tid]; threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { total = sh[0][0] + sh[1][0] + sh[2][0] + sh[3][0]; a = 1; b[0] = 2; b[1] = 3; extra[0] = q[0]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) out[tg] = total + a + b[0] + b[1] + extra[0];
}
template <int N, typename T>
kernel void tk(device T * o [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    threadgroup T buf[N];
    buf[tid % N] = T(N);
    o[tid] = buf[tid % N];
}
template [[host_name("tk_4_f")]] kernel void tk<4, float>(device float *, uint);
#define INST(A, B) template [[host_name("tk_" #A "_i")]] kernel void tk<A, B>(device B *, uint);
INST(2, int) INST(8, int)
template <int Z> kernel void unused(device float * o [[buffer(0)]]) { o[0] = Z; }
