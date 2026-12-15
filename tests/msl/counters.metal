// Kernels for tests/test_counters.py: access patterns with known coalescing, threadgroup bank
// patterns, and arithmetic with known operation counts.
#include <metal_stdlib>
using namespace metal;

kernel void unit_stride(device const float* a [[buffer(0)]], device float* o [[buffer(1)]],
                        uint gid [[thread_position_in_grid]]) { o[gid] = a[gid]; }
kernel void stride2(device const float* a [[buffer(0)]], device float* o [[buffer(1)]],
                    uint gid [[thread_position_in_grid]]) { o[gid] = a[gid * 2]; }
kernel void stride32(device const float* a [[buffer(0)]], device float* o [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) { o[gid] = a[gid * 32]; }
kernel void broadcast(device const float* a [[buffer(0)]], device float* o [[buffer(1)]],
                      uint gid [[thread_position_in_grid]]) { o[gid] = a[0]; }
kernel void shifted(device const float* a [[buffer(0)]], device float* o [[buffer(1)]],
                    uint gid [[thread_position_in_grid]]) { o[gid] = a[gid + 1]; }
// four dependent-free loads per thread, 1024 floats apart: four instructions per SIMD-group
kernel void four_loads(device const float* a [[buffer(0)]], device float* o [[buffer(1)]],
                       uint gid [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (uint i = 0; i < 4; i++) s += a[gid + i * 1024];
    o[gid] = s;
}
// the same loop around a barrier: the SIMD-group instructions are rebuilt across the fold
kernel void barrier_loop(device const float* a [[buffer(0)]], device float* o [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (uint i = 0; i < 4; i++) {
        s += a[gid + i * 1024];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    o[gid] = s;
}

// threadgroup memory: word index = lane * STRIDE
#define TGK(NAME, EXPR)                                                                     \
kernel void NAME(device float* o [[buffer(0)]], uint tid [[thread_index_in_threadgroup]],   \
                 uint lane [[thread_index_in_simdgroup]]) {                                 \
    threadgroup float t[1024];                                                              \
    t[tid] = 1.0f;                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
    o[tid] = t[EXPR];                                                                       \
}
TGK(tg_unit, lane)
TGK(tg_two_way, (lane * 2) % 64)
TGK(tg_32_way, lane * 32)
TGK(tg_broadcast, 5)

// operation counts
kernel void trans(device const float* a [[buffer(0)]], device float* o [[buffer(1)]],
                  uint gid [[thread_position_in_grid]]) {
    float x = a[gid];
    o[gid] = exp(x) + log(x + 2.0f) + sin(x) + sqrt(x + 2.0f) + pow(x + 2.0f, 1.5f);
}
kernel void vec4(device const float4* a [[buffer(0)]], device const float4* b [[buffer(1)]], device float4* o [[buffer(2)]],
                 uint gid [[thread_position_in_grid]]) { o[gid] = a[gid] + b[gid]; }
kernel void fmas(device const float* a [[buffer(0)]], device float* o [[buffer(1)]], constant uint& n [[buffer(2)]],
                 uint gid [[thread_position_in_grid]]) {
    float x = a[gid], y = 1.0f;
    for (uint i = 0; i < n; i++) y = fma(x, y, 0.5f);
    o[gid] = y;
}
kernel void halfs(device const half* a [[buffer(0)]], device half* o [[buffer(1)]], constant uint& n [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    half x = a[gid], y = (half)1.0f;
    for (uint i = 0; i < n; i++) y = y * x + (half)0.5f;
    o[gid] = y;
}

// per-thread operation counts: work that differs between the threads of a group
// thread i runs i fused multiply-adds before the barrier and i after it, so the threads are switched out in between
kernel void ramp_barrier(device float* o [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    float y = 1.0f;
    for (uint i = 0; i < tid; i++) y = fma(y, 1.0001f, 0.5f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < tid; i++) y = fma(y, 1.0001f, 0.25f);
    o[tid] = y;
}
// a SIMD-group collective, then n fused multiply-adds: the sum's own arithmetic is the collective's, not the thread's
kernel void sum_then_fmas(device const float* a [[buffer(0)]], device float* o [[buffer(1)]], constant uint& n [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
    float x = simd_sum(a[gid]), y = 1.0f;
    for (uint i = 0; i < n; i++) y = fma(x, y, 0.5f);
    o[gid] = y;
}
