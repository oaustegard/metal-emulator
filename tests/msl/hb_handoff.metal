// Message passing between threadgroups through a device flag, with the release and acquire halves chosen
// by parameters, to test the device-race detector's happens-before model. Dispatched deterministically, so
// threadgroup 0 runs first and later threadgroups see its flag.
#include <metal_stdlib>
using namespace metal;

// Two threadgroups: 0 produces data[0], 1 consumes it.
//   wmode: 0 relaxed store | 1 seq_cst fence, relaxed store | 2 seq_cst store, no fence
//   rmode: 0 relaxed load  | 1 relaxed load, seq_cst fence  | 2 seq_cst load
kernel void mp(device uint * data [[buffer(0)]], device atomic_uint * flag [[buffer(1)]],
               constant uint & wmode [[buffer(2)]], constant uint & rmode [[buffer(3)]],
               device uint * sink [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
               ushort tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    if (tg == 0) {
        data[0] = 7u;
        if (wmode == 1u) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_store_explicit(flag, 1u, wmode == 2u ? memory_order_seq_cst : memory_order_relaxed);
    } else {
        const uint f = atomic_load_explicit(flag, rmode == 2u ? memory_order_seq_cst : memory_order_relaxed);
        if (rmode == 1u) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        if (f != 0u) sink[0] = data[0];
    }
}

// Three threadgroups in a chain: 0 writes data[0], 1 reads it and writes data[1], 2 reads both.
// mid: 1 threadgroup 1 releases (fence before its flag store), 0 it does not.
kernel void chain(device uint * data [[buffer(0)]], device atomic_uint * flags [[buffer(1)]],
                  constant uint & mid [[buffer(2)]], device uint * sink [[buffer(3)]],
                  uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    if (tg == 0) {
        data[0] = 5u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_store_explicit(flags, 1u, memory_order_relaxed);
    } else if (tg == 1) {
        const uint f = atomic_load_explicit(flags, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        if (f != 0u) {
            data[1] = data[0] + 1u;
            if (mid != 0u) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(flags + 1, 1u, memory_order_relaxed);
        }
    } else {
        const uint f = atomic_load_explicit(flags + 1, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        if (f != 0u) sink[0] = data[0] + data[1];
    }
}
