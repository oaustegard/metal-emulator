// An out-of-bounds atomic read-modify-write is out of bounds (review, Important 1 and 6).
#include <metal_stdlib>
using namespace metal;

kernel void hist_add_oob(device atomic_uint * h [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(h + 4 + tid, 1u, memory_order_relaxed);        // h has 4 bins
}
kernel void hist_add_ok(device atomic_uint * h [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(h + (tid % 4), 1u, memory_order_relaxed);
}
kernel void hist_cas_oob(device atomic_uint * h [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    uint e = 0;
    atomic_compare_exchange_weak_explicit(h + 4 + tid, &e, 1u, memory_order_relaxed, memory_order_relaxed);
}
// A float atomic add is a compare-exchange loop underneath.
kernel void hist_fadd_oob(device atomic_float * h [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(h + 4 + tid, 1.0f, memory_order_relaxed);
}
// 8 bins counted into one array, a second array right behind it.
kernel void tg_hist_overflow(device uint * o [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint h[8];
    threadgroup atomic_uint g[8];
    if (tid < 8) {
        atomic_store_explicit(h + tid, 0u, memory_order_relaxed);
        atomic_store_explicit(g + tid, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(h + (tid % 12), 1u, memory_order_relaxed);     // bins 8..11 do not exist
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) o[tid] = atomic_load_explicit(g + tid, memory_order_relaxed);
}
// A counter nobody initialised: Metal does not zero threadgroup memory.
kernel void tg_atomic_noinit(device uint * o [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint cnt;
    atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) o[0] = atomic_load_explicit(&cnt, memory_order_relaxed);
}
kernel void tg_atomic_init_ok(device uint * o [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint cnt;
    if (tid == 0) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) o[0] = atomic_load_explicit(&cnt, memory_order_relaxed);
}
