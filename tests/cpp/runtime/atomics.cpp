// atomics.cpp — atomic operations, spinning, the spin watchdog.
#include "tk.h"

using namespace msl::rt;
using tk::b1;

// Histogram of in[gid] % 64 into 64 bins.
static void k_hist(const uint32_t* in, atomic_uint* hist) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    atomic_fetch_add_explicit(&hist[in[gid] % 64], 1u, memory_order_relaxed);
}
static void t_hist(void* const* b) { k_hist((const uint32_t*)b[0], (atomic_uint*)b[1]); }
TK_REGISTER(hist, t_hist, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "hist", "device atomic_uint *", 4, 1))

// cells: 0 add, 1 sub, 2 min, 3 max, 4 or, 5 and, 6 xor, 7 exchange-count (via cas loop), 8 float add (as bits)
struct Cells {
    atomic_uint add, sub, mn, mx, orr, andd, xorr, casc;
    atomic_float fadd;
    atomic_int iadd;
    atomic_bool flag;
    atomic_float fmax;
};
static void k_atomic_misc(Cells* c, const uint32_t* in) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    uint32_t v = in[gid];
    atomic_fetch_add_explicit(&c->add, 2u, memory_order_relaxed);
    atomic_fetch_sub_explicit(&c->sub, 1u, memory_order_relaxed);
    atomic_fetch_min_explicit(&c->mn, v, memory_order_relaxed);
    atomic_fetch_max_explicit(&c->mx, v, memory_order_relaxed);
    atomic_fetch_or_explicit(&c->orr, 1u << (v % 32), memory_order_relaxed);
    atomic_fetch_and_explicit(&c->andd, ~(1u << (v % 32)), memory_order_relaxed);
    atomic_fetch_xor_explicit(&c->xorr, 1u, memory_order_relaxed);
    uint32_t old = atomic_load_explicit(&c->casc, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(&c->casc, &old, old + 1u, memory_order_relaxed, memory_order_relaxed)) {
    }
    atomic_fetch_add_explicit(&c->fadd, 0.5f, memory_order_relaxed);
    atomic_fetch_add_explicit(&c->iadd, (int)gid - 100, memory_order_relaxed);
    atomic_exchange_explicit(&c->flag, true, memory_order_seq_cst);
    atomic_fetch_max_explicit(&c->fmax, (float)v, memory_order_acq_rel);
}
static void t_atomic_misc(void* const* b) { k_atomic_misc((Cells*)b[0], (const uint32_t*)b[1]); }
TK_REGISTER(atomic_misc, t_atomic_misc, TK_BUF(0, "c", "device Cells *", sizeof(Cells), 1),
            TK_BUF(1, "in", "device const uint *", 4, 1))

// A thread spins on a device flag that the last thread of the threadgroup sets.
static void k_spin_device(atomic_uint* flag, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    uint32_t n = b1(Builtin::threads_per_threadgroup);
    if (tid == 0) {
        uint32_t spins = 0;
        while (atomic_load_explicit(flag, memory_order_relaxed) == 0u) spins++;
        out[gid] = 1000000u + (spins > 0 ? 1 : 0);
    } else {
        if (tid == n - 1) atomic_store_explicit(flag, 1u, memory_order_relaxed);
        out[gid] = tid;
    }
}
static void t_spin_device(void* const* b) { k_spin_device((atomic_uint*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(spin_device, t_spin_device, TK_BUF(0, "flag", "device atomic_uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))

// The same with the flag in threadgroup memory (thread 0 initialises it before it spins).
static void k_spin_tg(uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    uint32_t n = b1(Builtin::threads_per_threadgroup);
    atomic_uint* flag = (atomic_uint*)tg_alloc(4, 4, "flag", MSL_SITE());
    if (tid == 0) {
        atomic_store_explicit(flag, 0u, memory_order_relaxed);
        while (atomic_load_explicit(flag, memory_order_relaxed) == 0u) {
        }
        out[gid] = 424242u;
    } else {
        if (tid == n - 1) atomic_store_explicit(flag, 1u, memory_order_relaxed);
        out[gid] = tid;
    }
}
static void t_spin_tg(void* const* b) { k_spin_tg((uint32_t*)b[0]); }
TK_REGISTER(spin_tg, t_spin_tg, TK_BUF(0, "out", "device uint *", 4, 1))

// Nothing ever sets the flag: the watchdog must end the dispatch.
static void k_spin_forever(atomic_uint* flag, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    while (atomic_load_explicit(flag, memory_order_relaxed) == 0u) {
    }
    out[gid] = 1;
}
static void t_spin_forever(void* const* b) { k_spin_forever((atomic_uint*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(spin_forever, t_spin_forever, TK_BUF(0, "flag", "device atomic_uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))

// Threadgroups that wait for a lower-numbered threadgroup (decoupled look-back in miniature):
// threadgroup g spins until counter == g, then increments it. Works only when lower groups run first.
static void k_chain(atomic_uint* counter, uint32_t* out) {
    uint32_t tg = b1(Builtin::threadgroup_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    if (tid == 0) {
        while (atomic_load_explicit(counter, memory_order_relaxed) != tg) {
        }
        out[tg] = tg + 1;
        atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    }
}
static void t_chain(void* const* b) { k_chain((atomic_uint*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(chain, t_chain, TK_BUF(0, "counter", "device atomic_uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))

// An atomic counter in threadgroup memory shared by all threads of the group.
static void k_tg_counter(uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    atomic_uint* c = (atomic_uint*)tg_alloc(4, 4, "counter", MSL_SITE());
    if (tid == 0) atomic_store_explicit(c, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t ticket = atomic_fetch_add_explicit(c, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[gid] = atomic_load_explicit(c, memory_order_relaxed) * 100000u + ticket;
}
static void t_tg_counter(void* const* b) { k_tg_counter((uint32_t*)b[0]); }
TK_REGISTER(tg_counter, t_tg_counter, TK_BUF(0, "out", "device uint *", 4, 1))
