// errors.cpp — unsupported(), fiber stack overflow, memory faults.
#include "tk.h"

using namespace msl::rt;
using tk::b1;

static void k_unsup(uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    if (gid == 5) unsupported("texture sampling", MSL_SITE());
    out[gid] = gid + 1;
}
static void t_unsup(void* const* b) { k_unsup((uint32_t*)b[0]); }
TK_REGISTER(unsup, t_unsup, TK_BUF(0, "out", "device uint *", 4, 1))

// Same, but after a barrier, so other threads are blocked mid-kernel when it fires.
static void k_unsup_blocked(uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid), tid = b1(Builtin::thread_index_in_threadgroup);
    if (tid == 0) unsupported("function table", MSL_SITE());
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[gid] = 1;
}
static void t_unsup_blocked(void* const* b) { k_unsup_blocked((uint32_t*)b[0]); }
TK_REGISTER(unsup_blocked, t_unsup_blocked, TK_BUF(0, "out", "device uint *", 4, 1))

// Infinite recursion with a 1 KiB frame: lands on the fiber's guard page.
__attribute__((noinline)) static uint32_t recurse(uint32_t n) {
    volatile char frame[1024];
    for (int i = 0; i < 1024; i += 64) frame[i] = (char)(n + i);
    return recurse(n + 1) + frame[(n * 7) % 1024];
}
static void k_overflow(uint32_t* out) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    if (gid == 3) out[gid] = recurse(0);
    else out[gid] = gid;
}
static void t_overflow(void* const* b) { k_overflow((uint32_t*)b[0]); }
TK_REGISTER(overflow, t_overflow, TK_BUF(0, "out", "device uint *", 4, 1))

// Reads buffer(3), which the kernel does not declare: null when the host leaves it unbound.
static void k_null_deref(uint32_t* out, const uint32_t* undeclared) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    out[gid] = undeclared[gid];
}
static void t_null_deref(void* const* b) { k_null_deref((uint32_t*)b[0], (const uint32_t*)b[3]); }
TK_REGISTER(null_deref, t_null_deref, TK_BUF(0, "out", "device uint *", 4, 1))

// Declares buffer(1) and a reference parameter bigger than the buffer the host binds.
struct Big {
    uint32_t v[16];
};
static void k_needs_big(uint32_t* out, const Big* big) { out[b1(Builtin::thread_position_in_grid)] = big->v[0]; }
static void t_needs_big(void* const* b) { k_needs_big((uint32_t*)b[0], (const Big*)b[1]); }
TK_REGISTER(needs_big, t_needs_big, TK_BUF(0, "out", "device uint *", 4, 1), TK_BUF(1, "big", "constant Big &", sizeof(Big), 0))
