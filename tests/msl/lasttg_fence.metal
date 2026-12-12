// The "last threadgroup done" idiom (threadFenceReduction): every threadgroup writes a partial result to device
// memory, bumps a device counter behind a device-scope fence, and the threadgroup that sees count == total-1
// reads every partial. Correct on hardware: the fence orders the writes before the counter bump (release) and the
// reads after it (acquire).
#include <metal_stdlib>
using namespace metal;

kernel void last_tg_sum(device float * partial [[buffer(0)]], device float * out [[buffer(1)]],
                        device atomic_uint * ctr [[buffer(2)]],
                        uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]],
                        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint flag;
    if (tid == 0) partial[tg] = float(tg + 1);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
        flag = (prev == ntg - 1) ? 1u : 0u;
        if (flag) atomic_store_explicit(ctr, 0u, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (flag != 0u && tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < ntg; i++) s += partial[i];
        out[0] = s;
    }
}
