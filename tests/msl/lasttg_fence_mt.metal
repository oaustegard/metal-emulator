// "last threadgroup done" as erisinky's last_tg() (kernels.metal:79) uses it: EVERY thread of a threadgroup writes
// partials, a device-memory threadgroup_barrier orders them before thread 0's fence + counter bump, and then many
// threads of the last threadgroup read all the partials. tests/msl/lasttg_fence.metal has thread 0 write and read
// everything, which does not exercise the barrier -> release edge or the barrier -> acquire edge.
#include <metal_stdlib>
using namespace metal;

kernel void last_tg_sum_mt(device float * partial [[buffer(0)]], device float * out [[buffer(1)]],
                           device atomic_uint * ctr [[buffer(2)]],
                           uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint flag;
    partial[tg * 32 + tid] = float(tg * 32 + tid + 1);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
        flag = (prev == ntg - 1) ? 1u : 0u;
        if (flag) atomic_store_explicit(ctr, 0u, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (flag != 0 && tid < 8) {
        float s = 0.0f;
        for (uint i = tid; i < ntg * 32; i += 8) s += partial[i];
        out[tid] = s;
    }
}
