// sync.cpp — barriers and their divergence diagnostics.
#include "tk.h"

using namespace msl::rt;
using tk::b1;

// Every thread reaches the same barrier five times; a running total proves they all waited.
static void k_bar_rounds(uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    uint32_t n = b1(Builtin::threads_per_threadgroup);
    uint32_t* sh = (uint32_t*)tg_alloc(1024 * 4, 16, "sh", MSL_SITE());
    uint32_t v = tid;
    for (int r = 0; r < 5; r++) {
        sh[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = sh[(tid + 1) % n] + 1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[gid] = v;
}
static void t_bar_rounds(void* const* b) { k_bar_rounds((uint32_t*)b[0]); }
TK_REGISTER(bar_rounds, t_bar_rounds, TK_BUF(0, "out", "device uint *", 4, 1))

// Threads 64.. return before the barrier the first 64 wait at.
static void k_bd_early(uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    out[gid] = 0;
    if (tid >= 64) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[gid] = tid + 1;
}
static void t_bd_early(void* const* b) { k_bd_early((uint32_t*)b[0]); }
TK_REGISTER(bd_early, t_bd_early, TK_BUF(0, "out", "device uint *", 4, 1))

// Odd threads wait at one barrier call, even threads at another.
static void k_bd_sites(uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    if (tid & 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[gid] = tid + 1;
}
static void t_bd_sites(void* const* b) { k_bd_sites((uint32_t*)b[0]); }
TK_REGISTER(bd_sites, t_bd_sites, TK_BUF(0, "out", "device uint *", 4, 1))

// simdgroup_barrier: each lane swaps a value with its neighbour lane.
static void k_sg_swap(uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    uint32_t lane = b1(Builtin::thread_index_in_simdgroup);
    uint32_t* sh = (uint32_t*)tg_alloc(1024 * 4, 16, "sh", MSL_SITE());
    sh[tid] = tid * 3 + 1;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t other = (lane ^ 1) + (tid - lane);
    out[gid] = sh[other];
}
static void t_sg_swap(void* const* b) { k_sg_swap((uint32_t*)b[0]); }
TK_REGISTER(sg_swap, t_sg_swap, TK_BUF(0, "out", "device uint *", 4, 1))

// Only lanes < 16 reach the simdgroup_barrier.
static void k_sg_div(uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), lane = b1(Builtin::thread_index_in_simdgroup);
    if (lane < 16) simdgroup_barrier(mem_flags::mem_none);
    out[gid] = lane + 1;
}
static void t_sg_div(void* const* b) { k_sg_div((uint32_t*)b[0]); }
TK_REGISTER(sg_div, t_sg_div, TK_BUF(0, "out", "device uint *", 4, 1))

// Barrier-heavy: 8 rounds of write / barrier / read-neighbour / barrier.
static void k_bheavy(const uint32_t* in, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    uint32_t n = b1(Builtin::threads_per_threadgroup);
    uint32_t* sh = (uint32_t*)tg_alloc(1024 * 4, 16, "sh", MSL_SITE());
    uint32_t v = in[gid];
    for (int r = 0; r < 8; r++) {
        sh[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = sh[(tid + 1) % n] + tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[gid] = v;
}
static void t_bheavy(void* const* b) { k_bheavy((const uint32_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(bheavy, t_bheavy, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))

// Records the order in which threadgroups ran: a plain (non-atomic) counter would race
// between workers, so the counter is atomic and each threadgroup stores its ticket.
static void k_order(atomic_uint* counter, uint32_t* ticket) {
    if (b1(Builtin::thread_index_in_threadgroup) == 0)
        ticket[b1(Builtin::threadgroup_position_in_grid)] = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
}
static void t_order(void* const* b) { k_order((atomic_uint*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(order, t_order, TK_BUF(0, "counter", "device atomic_uint *", 4, 1), TK_BUF(1, "ticket", "device uint *", 4, 1))

// Many SIMD-group collectives per thread (for the collectives throughput figure).
static void k_simd_heavy(const uint32_t* in, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    uint32_t v = in[gid];
    for (int r = 0; r < 8; r++) v = simd_sum(v) + simd_shuffle_xor(v, 1);
    out[gid] = v;
}
static void t_simd_heavy(void* const* b) { k_simd_heavy((const uint32_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(simd_heavy, t_simd_heavy, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))
