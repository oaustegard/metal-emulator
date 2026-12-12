// checked_k.cpp — kernels built in the `checked` flavour (sanitizer-coverage hooks), with their
// own names so they do not replace the fast-flavour kernels of the other modules.
#include "tk.h"

using namespace msl::rt;
using tk::b1;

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
TK_REGISTER(chk_tg_sum, t_tg_sum, TK_BUF(0, "in", "device const uint *", 4, 1), TK_BUF(1, "out", "device uint *", 4, 1))
