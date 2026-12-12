// simd.cpp — SIMD-group and quad-group functions, divergent calls, group collectives.
#include "tk.h"

using namespace msl::rt;
using tk::b1;

struct P {
    uint32_t op, arg;
};

static void k_simd_ops(const uint32_t* in, uint32_t* out, const P* p) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    uint32_t x = in[gid];
    uint32_t r = 0;
    switch (p->op) {
        case 0: r = simd_sum(x); break;
        case 1: r = simd_max(x); break;
        case 2: r = simd_min(x); break;
        case 3: r = simd_product(x); break;
        case 4: r = simd_prefix_inclusive_sum(x); break;
        case 5: r = simd_prefix_exclusive_sum(x); break;
        case 6: r = simd_shuffle(x, (ushort)p->arg); break;
        case 7: r = simd_shuffle_xor(x, (ushort)p->arg); break;
        case 8: r = simd_shuffle_up(x, (ushort)p->arg); break;
        case 9: r = simd_shuffle_down(x, (ushort)p->arg); break;
        case 10: r = simd_shuffle_rotate_up(x, (ushort)p->arg); break;
        case 11: r = simd_shuffle_rotate_down(x, (ushort)p->arg); break;
        case 12: r = simd_broadcast(x, (ushort)p->arg); break;
        case 13: r = simd_broadcast_first(x); break;
        case 14: r = (uint32_t)(simd_vote::vote_t)simd_ballot((x & 1) != 0); break;
        case 15: r = simd_all((x & 1) != 0); break;
        case 16: r = simd_any((x & 1) != 0); break;
        case 17: r = simd_is_first(); break;
        case 18: r = (uint32_t)(simd_vote::vote_t)simd_active_threads_mask(); break;
        case 19: r = simd_and(x); break;
        case 20: r = simd_or(x); break;
        case 21: r = simd_xor(x); break;
        case 22: r = quad_sum(x); break;
        case 23: r = quad_shuffle(x, (ushort)p->arg); break;
        case 24: r = quad_shuffle_xor(x, (ushort)p->arg); break;
        case 25: r = quad_broadcast(x, (ushort)p->arg); break;
        case 26: r = simd_shuffle_and_fill_up(x, x + 1000u, (ushort)p->arg, (ushort)8); break;
        case 27: r = simd_shuffle_and_fill_down(x, x + 1000u, (ushort)p->arg, (ushort)8); break;
        case 28: r = quad_max(x); break;
        case 29: r = quad_broadcast_first(x); break;
        case 30: r = (uint32_t)(quad_vote::vote_t)quad_ballot((x & 1) != 0); break;
        case 31: r = simd_prefix_inclusive_product(x); break;
        case 32: r = simd_prefix_exclusive_product(x); break;
    }
    out[gid] = r;
}
static void t_simd_ops(void* const* b) { k_simd_ops((const uint32_t*)b[0], (uint32_t*)b[1], (const P*)b[2]); }
TK_REGISTER(simd_ops, t_simd_ops, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1),
            TK_BUF(2, "p", "constant P &", sizeof(P), 0))

// ---- value types ---------------------------------------------------------------------------------
static void k_simd_f32(const float* in, float* out, const P* p) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    float x = in[gid], r = 0;
    switch (p->op) {
        case 0: r = simd_sum(x); break;
        case 1: r = simd_max(x); break;
        case 2: r = simd_min(x); break;
    }
    out[gid] = r;
}
static void t_simd_f32(void* const* b) { k_simd_f32((const float*)b[0], (float*)b[1], (const P*)b[2]); }
TK_REGISTER(simd_f32, t_simd_f32, TK_BUF(0, "in", "device const float *", 4, 1), TK_BUF(1, "out", "device float *", 4, 1),
            TK_BUF(2, "p", "constant P &", sizeof(P), 0))

static void k_simd_vec(const f4* in, f4* out, const P* p) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    f4 x = in[gid], r = {0, 0, 0, 0};
    switch (p->op) {
        case 0: r = simd_sum(x); break;
        case 1: r = simd_max(x); break;
        case 2: r = simd_shuffle(x, (ushort)p->arg); break;
        case 3: r = simd_min(x); break;
        case 4: r = quad_sum(x); break;
    }
    out[gid] = r;
}
static void t_simd_vec(void* const* b) { k_simd_vec((const f4*)b[0], (f4*)b[1], (const P*)b[2]); }
TK_REGISTER(simd_vec, t_simd_vec, TK_BUF(0, "in", "device const float4 *", 16, 1), TK_BUF(1, "out", "device float4 *", 16, 1),
            TK_BUF(2, "p", "constant P &", sizeof(P), 0))

static void k_simd_u16(const uint16_t* in, uint16_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    out[gid] = simd_sum(in[gid]);  // wraps modulo 2^16
}
static void t_simd_u16(void* const* b) { k_simd_u16((const uint16_t*)b[0], (uint16_t*)b[1]); }
TK_REGISTER(simd_u16, t_simd_u16, TK_BUF(0, "in", "device const ushort *", 2, 1), TK_BUF(1, "out", "device ushort *", 2, 1))

// all(): did every active lane vote true; the vote object's methods
static void k_vote_methods(const uint32_t* in, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    simd_vote v = simd_ballot(in[gid] != 0);
    out[gid] = (v.all() ? 1u : 0u) | (v.any() ? 2u : 0u) | (uint32_t)(((simd_vote::vote_t)v) << 2);
}
static void t_vote_methods(void* const* b) { k_vote_methods((const uint32_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(vote_methods, t_vote_methods, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))

// ---- divergence --------------------------------------------------------------------------------------
static void k_div_lt7(const uint32_t* in, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), lane = b1(Builtin::thread_index_in_simdgroup);
    uint32_t r = 0xFFFFFFFFu;
    if (lane < 7) r = simd_sum(in[gid]);
    out[gid] = r;
}
static void t_div_lt7(void* const* b) { k_div_lt7((const uint32_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(div_lt7, t_div_lt7, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))

static void k_div_ifelse(const uint32_t* in, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), lane = b1(Builtin::thread_index_in_simdgroup);
    uint32_t r;
    if (lane < 16) {
        r = simd_sum(in[gid]);  // site A: lanes 0..15
    } else {
        r = simd_sum(in[gid]);  // site B: lanes 16..31
    }
    out[gid] = r;
}
static void t_div_ifelse(void* const* b) { k_div_ifelse((const uint32_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(div_ifelse, t_div_ifelse, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))

// Lanes of one branch run a collective, then all lanes reconverge at a later one.
static void k_reconv(const uint32_t* in, uint32_t* out, const P* p) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), lane = b1(Builtin::thread_index_in_simdgroup);
    uint32_t v = in[gid];
    bool lower = p->op == 0;  // op 0: lanes < 16 take the branch; op 1: lanes >= 16 do
    if (lower ? lane < 16 : lane >= 16) v += simd_shuffle_xor(v, 1);
    out[gid] = simd_sum(v);
}
static void t_reconv(void* const* b) { k_reconv((const uint32_t*)b[0], (uint32_t*)b[1], (const P*)b[2]); }
TK_REGISTER(reconv, t_reconv, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1),
            TK_BUF(2, "p", "constant P &", sizeof(P), 0))

// Lanes 20.. return before the collective: the active set is lanes 0..19.
static void k_div_return(const uint32_t* in, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), lane = b1(Builtin::thread_index_in_simdgroup);
    out[gid] = 0xFFFFFFFFu;
    if (lane >= 20) return;
    out[gid] = simd_sum(in[gid]);
}
static void t_div_return(void* const* b) { k_div_return((const uint32_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(div_return, t_div_return, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))

// Lanes 0..7 shuffle from lane 20, which is not active at that call: result 0 and a warning.
static void k_div_shuffle(const uint32_t* in, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), lane = b1(Builtin::thread_index_in_simdgroup);
    uint32_t r = 7777;
    if (lane < 8) r = simd_shuffle(in[gid], (ushort)20);
    out[gid] = r;
}
static void t_div_shuffle(void* const* b) { k_div_shuffle((const uint32_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(div_shuffle, t_div_shuffle, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))

// A collective in a loop whose trip count depends on the lane: lane l sums for l/8 + 1 rounds.
static void k_div_loop(const uint32_t* in, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), lane = b1(Builtin::thread_index_in_simdgroup);
    uint32_t acc = 0;
    for (uint32_t i = 0; i < lane / 8 + 1; i++) acc += simd_sum(in[gid] + i);
    out[gid] = acc;
}
static void t_div_loop(void* const* b) { k_div_loop((const uint32_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(div_loop, t_div_loop, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))

// Collectives from two different SIMD-groups and a barrier in between: the SIMD-groups
// are independent, the barrier joins them.
static void k_simd_barrier_mix(const uint32_t* in, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    uint32_t tid = b1(Builtin::thread_index_in_threadgroup);
    uint32_t* sh = (uint32_t*)tg_alloc(32 * 4, 16, "sh", MSL_SITE());
    uint32_t lane = b1(Builtin::thread_index_in_simdgroup), sg = b1(Builtin::simdgroup_index_in_threadgroup);
    uint32_t s = simd_sum(in[gid]);
    if (lane == 0) sh[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t total = 0;
    uint32_t nsg = b1(Builtin::simdgroups_per_threadgroup);
    for (uint32_t i = 0; i < nsg; i++) total += sh[i];
    out[gid] = simd_sum(total) / 32u + tid * 0u;  // every lane holds `total`; the sum is 32 * total for a full group
    (void)tid;
}
static void t_simd_barrier_mix(void* const* b) { k_simd_barrier_mix((const uint32_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(simd_barrier_mix, t_simd_barrier_mix, TK_BUF(0, "in", "device const uint *", 4, 1),
            TK_BUF(1, "out", "device uint *", 4, 1))

// ---- group collectives (what simdgroup_matrix and MPP ops use) ------------------------------------------
static void gc_sum(void*, const void* const* in, void* const* out, uint64_t mask, uint32_t width) {
    const uint64_t* words = collective_mask();
    uint32_t sum = 0, n = 0;
    for (uint32_t i = 0; i < width; i++) {
        if (words[i / 64] >> (i % 64) & 1) {
            sum += *(const uint32_t*)in[i];
            n++;
        }
    }
    for (uint32_t i = 0; i < width; i++) {
        if (words[i / 64] >> (i % 64) & 1) {
            ((uint32_t*)out[i])[0] = sum;
            ((uint32_t*)out[i])[1] = n;
        }
    }
    (void)mask;
}
static void k_group(const uint32_t* in, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    uint32_t x = in[gid], r[2] = {0, 0};
    group_collective(0, b1(Builtin::simdgroups_per_threadgroup), MSL_SITE(), &x, r, gc_sum, nullptr);
    out[gid * 2] = r[0];
    out[gid * 2 + 1] = r[1];
}
static void t_group(void* const* b) { k_group((const uint32_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(group_sum, t_group, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))

// Only the first SIMD-group reaches the group collective; the second waits at a barrier.
static void k_group_partial(const uint32_t* in, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    out[gid * 2] = 0xFFFFFFFFu;
    out[gid * 2 + 1] = 0xFFFFFFFFu;
    if (tid >= 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    uint32_t x = in[gid], r[2] = {0, 0};
    group_collective(0, 2, MSL_SITE(), &x, r, gc_sum, nullptr);
    out[gid * 2] = r[0];
    out[gid * 2 + 1] = r[1];
}
static void t_group_partial(void* const* b) { k_group_partial((const uint32_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(group_partial, t_group_partial, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))

// Two sequential group collectives over SIMD-groups 0..1 and 2..3 of a 128-thread group.
static void k_group_halves(const uint32_t* in, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), sg = b1(Builtin::simdgroup_index_in_threadgroup);
    uint32_t x = in[gid], r[2] = {0, 0};
    group_collective(sg / 2 * 2, 2, MSL_SITE(), &x, r, gc_sum, nullptr);
    out[gid * 2] = r[0];
    out[gid * 2 + 1] = r[1];
}
static void t_group_halves(void* const* b) { k_group_halves((const uint32_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(group_halves, t_group_halves, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))
