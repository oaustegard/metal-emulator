// A release covers the accesses before it in program order, not the ones after it (review, Important 2).
#include <metal_stdlib>
using namespace metal;
#define FENCE atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)

// mode 0: data, release, flag (clean). 1: release, then data (race: the consumer may read before the write).
// 2: release, fence, then data (race). 3: data, release, fence, flag, then more data (race on the second).
kernel void late(device uint * data [[buffer(0)]], device atomic_uint * flag [[buffer(1)]], constant uint & mode [[buffer(2)]],
                 device uint * sink [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    if (tg == 0) {
        if (mode == 0) data[0] = 7;
        if (mode == 3) data[0] = 7;
        FENCE;
        atomic_store_explicit(flag, 1u, memory_order_relaxed);
        if (mode == 1) data[0] = 7;
        if (mode == 2) { FENCE; data[0] = 7; }
        if (mode == 3) data[1] = 8;
    } else {
        uint f = atomic_load_explicit(flag, memory_order_relaxed);
        FENCE;
        if (f) sink[0] = data[0] + data[1];
    }
}
// Release-store form: the store itself is the release; a write after it is not covered.
kernel void late_store(device uint * data [[buffer(0)]], device atomic_uint * flag [[buffer(1)]], constant uint & mode [[buffer(2)]],
                       device uint * sink [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    if (tg == 0) {
        if (mode == 0) data[0] = 7;
        atomic_store_explicit(flag, 1u, memory_order_release);
        if (mode == 1) data[0] = 7;
    } else {
        uint f = atomic_load_explicit(flag, memory_order_acquire);
        if (f) sink[0] = data[0];
    }
}
