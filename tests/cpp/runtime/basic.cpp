// basic.cpp — built-ins, threadgroup reductions, threadgroup memory.
#include "tk.h"

using namespace msl::rt;
using tk::b1;
using tk::b3;

// ---- cover: every thread records its built-ins and a visit counter ------------------
// record layout (32 words): 0-2 thread_position_in_grid, 3-5 threadgroup_position_in_grid,
// 6-8 thread_position_in_threadgroup, 9-11 threads_per_threadgroup,
// 12-14 dispatch_threads_per_threadgroup, 15-17 threadgroups_per_grid, 18-20 threads_per_grid,
// 21 thread_index_in_threadgroup, 22 thread_index_in_simdgroup, 23 simdgroup_index_in_threadgroup,
// 24 simdgroups_per_threadgroup, 25 threads_per_simdgroup, 26 thread_index_in_quadgroup,
// 27 quadgroup_index_in_threadgroup, 28 quadgroups_per_threadgroup, 29 thread_execution_width,
// 30 visits
static void k_cover(uint32_t* rec) {
    const uint32_t* gid = b3(Builtin::thread_position_in_grid);
    const uint32_t* tpg = b3(Builtin::threads_per_grid);
    uint32_t lin = gid[0] + gid[1] * tpg[0] + gid[2] * tpg[0] * tpg[1];
    uint32_t* r = rec + (size_t)lin * 32;
    auto cp3 = [&](int at, Builtin b) {
        const uint32_t* p = b3(b);
        r[at] = p[0];
        r[at + 1] = p[1];
        r[at + 2] = p[2];
    };
    cp3(0, Builtin::thread_position_in_grid);
    cp3(3, Builtin::threadgroup_position_in_grid);
    cp3(6, Builtin::thread_position_in_threadgroup);
    cp3(9, Builtin::threads_per_threadgroup);
    cp3(12, Builtin::dispatch_threads_per_threadgroup);
    cp3(15, Builtin::threadgroups_per_grid);
    cp3(18, Builtin::threads_per_grid);
    r[21] = b1(Builtin::thread_index_in_threadgroup);
    r[22] = b1(Builtin::thread_index_in_simdgroup);
    r[23] = b1(Builtin::simdgroup_index_in_threadgroup);
    r[24] = b1(Builtin::simdgroups_per_threadgroup);
    r[25] = b1(Builtin::threads_per_simdgroup);
    r[26] = b1(Builtin::thread_index_in_quadgroup);
    r[27] = b1(Builtin::quadgroup_index_in_threadgroup);
    r[28] = b1(Builtin::quadgroups_per_threadgroup);
    r[29] = b1(Builtin::thread_execution_width);
    r[30] += 1;
}
static void t_cover(void* const* b) { k_cover((uint32_t*)b[0]); }
TK_REGISTER(cover, t_cover, TK_BUF(0, "rec", "device uint *", 4, 1))

// ---- tg_sum: threadgroup tree reduction with barriers ---------------------------------
static void k_tg_sum(const uint32_t* in, uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), n_in = b1(Builtin::threads_per_grid);
    uint32_t tid = b1(Builtin::thread_index_in_threadgroup), n = b1(Builtin::threads_per_threadgroup);
    uint32_t* sh = (uint32_t*)tg_alloc(1024 * 4, 16, "sh", MSL_SITE());
    sh[tid] = gid < n_in ? in[gid] : 0;
    for (uint32_t s = 1; s < n; s <<= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tid % (2 * s)) == 0 && tid + s < n) sh[tid] += sh[tid + s];
    }
    if (tid == 0) out[b1(Builtin::threadgroup_position_in_grid)] = sh[0];
}
static void t_tg_sum(void* const* b) { k_tg_sum((const uint32_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(tg_sum, t_tg_sum, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))

// ---- tg_sites: tg_alloc keyed by site (and name, size) ----------------------------------
// out: 8 words of 64 bits per thread: &a, &b, &c (from a loop: one site), a second site named
// "c", then three instantiations of one helper (one source site): uint (256 bytes), float
// (256 bytes, same name: shares the storage) and uint64 (512 bytes: its own storage).
// Also checks that the storage works: neighbour read after a barrier into out2.
template <typename T>
static T* helper_alloc(const char* name) {  // one source site, two instantiations
    return (T*)tg_alloc(64 * sizeof(T), alignof(T), name, MSL_SITE());
}
static void k_tg_sites(uint64_t* out, uint32_t* out2) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    uint32_t n = b1(Builtin::threads_per_threadgroup);
    uint32_t* a = (uint32_t*)tg_alloc(64 * 4, 16, "a", MSL_SITE());
    float* b = (float*)tg_alloc(64 * 4, 16, "b", MSL_SITE());
    uint32_t* c = nullptr;
    for (int i = 0; i < 2; i++) c = (uint32_t*)tg_alloc(64 * 4, 16, "c", MSL_SITE());
    uint32_t* h1 = helper_alloc<uint32_t>("h");
    float* h2 = helper_alloc<float>("h");  // same source line, same size, same name: still one storage
    uint64_t* h3 = helper_alloc<uint64_t>("h");  // another size: another storage
    uint64_t* o = out + (size_t)gid * 8;
    o[0] = (uint64_t)a;
    o[1] = (uint64_t)b;
    o[2] = (uint64_t)c;
    o[3] = (uint64_t)(uint32_t*)tg_alloc(64 * 4, 16, "c", MSL_SITE());  // another site
    o[4] = (uint64_t)h1;
    o[5] = (uint64_t)h2;
    o[6] = (uint64_t)h3;
    o[7] = 0;
    a[tid] = tid + 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out2[gid] = a[(tid + 1) % n];
}
static void t_tg_sites(void* const* b) { k_tg_sites((uint64_t*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(tg_sites, t_tg_sites, TK_BUF(0, "out", "device ulong *", 8, 1), TK_BUF(1, "out2", "device uint *", 4, 1))

// ---- tg_poison: a float read of untouched threadgroup memory is NaN -----------------------
static void k_tg_poison(float* first_read, float* later) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    uint32_t n = b1(Builtin::threads_per_threadgroup);
    float* a = (float*)tg_alloc(256 * 4, 16, "a", MSL_SITE());
    first_read[gid] = a[tid];
    a[tid] = (float)tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    later[gid] = a[(tid + 1) % n];
}
static void t_tg_poison(void* const* b) { k_tg_poison((float*)b[0], (float*)b[1]); }
TK_REGISTER(tg_poison, t_tg_poison, TK_BUF(0, "first", "device float *", 4, 1), TK_BUF(1, "later", "device float *", 4, 1))

// ---- tg_over: more than 32 KiB of threadgroup memory ----------------------------------------
static void k_tg_over(uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    uint32_t n = b1(Builtin::threads_per_threadgroup);
    uint32_t* a = (uint32_t*)tg_alloc(20000, 16, "big_a", MSL_SITE());
    uint32_t* b = (uint32_t*)tg_alloc(20000, 16, "big_b", MSL_SITE());  // pushes the total to 40000
    a[tid] = tid;
    b[tid] = tid * 3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[gid] = a[(tid + 1) % n] + b[(tid + 2) % n];
}
static void t_tg_over(void* const* b) { k_tg_over((uint32_t*)b[0]); }
TK_REGISTER(tg_over, t_tg_over, TK_BUF(0, "out", "device uint *", 4, 1))

// ---- tg_param: [[threadgroup(0)]] sized by the host --------------------------------------------
static void k_tg_param(uint32_t* out, float* p) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    uint32_t n = b1(Builtin::threads_per_threadgroup);
    p[tid] = (float)tid * 2.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[gid] = (uint32_t)p[(tid + 1) % n];
}
static void t_tg_param(void* const* b) { k_tg_param((uint32_t*)b[0], (float*)tg_param(0)); }
TK_REGISTER(tg_param, t_tg_param, TK_BUF(0, "out", "device uint *", 4, 1), TK_TGARG(0, "scratch"))

// ---- tg_param_poison: the host-sized region is poisoned too ---------------------------------------
static void k_tg_param_poison(float* out, float* p) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    out[gid] = p[tid];
}
static void t_tg_param_poison(void* const* b) { k_tg_param_poison((float*)b[0], (float*)tg_param(0)); }
TK_REGISTER(tg_param_poison, t_tg_param_poison, TK_BUF(0, "out", "device float *", 4, 1), TK_TGARG(0, "scratch"))

// ---- two_params: two [[threadgroup(i)]] regions do not overlap --------------------------------------
static void k_two_params(uint32_t* out, uint32_t* p0, uint32_t* p1) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    uint32_t n = b1(Builtin::threads_per_threadgroup);
    p0[tid] = 1000 + tid;
    p1[tid] = 2000 + tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[gid] = p0[(tid + 1) % n] * 10000 + p1[(tid + 2) % n];
}
static void t_two_params(void* const* b) { k_two_params((uint32_t*)b[0], (uint32_t*)tg_param(0), (uint32_t*)tg_param(1)); }
TK_REGISTER(two_params, t_two_params, TK_BUF(0, "out", "device uint *", 4, 1), TK_TGARG(0, "s0"), TK_TGARG(1, "s1"))

// ---- ids: a kernel that only writes its linear id (the simplest barrier-free kernel) -----------------
static void k_ids(uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    out[gid] = gid * 2u + 1u;
}
static void t_ids(void* const* b) { k_ids((uint32_t*)b[0]); }
TK_REGISTER(ids, t_ids, TK_BUF(0, "out", "device uint *", 4, 1))
