// host_k.cpp — the kernel of the DESIGN.md host-API example, for test_host.py.
#include "tk.h"

using namespace msl::rt;
using tk::b1;

struct Params {
    uint32_t n;
    float scale;
};
static void k_scale(const float* in, float* out, const Params* p) {
    uint32_t gid = b1(Builtin::thread_position_in_grid);
    if (gid < p->n) out[gid] = in[gid] * p->scale;
}
static void t_scale(void* const* b) { k_scale((const float*)b[0], (float*)b[1], (const Params*)b[2]); }
TK_REGISTER(scale, t_scale, TK_BUF(0, "in", "device const float *", 4, 1), TK_BUF(1, "out", "device float *", 4, 1),
            TK_BUF(2, "p", "constant Params &", sizeof(Params), 0))

static void k_inc(uint32_t* data) { data[b1(Builtin::thread_position_in_grid)] += 1; }
static void t_inc(void* const* b) { k_inc((uint32_t*)b[0]); }
TK_REGISTER(inc, t_inc, TK_BUF(0, "data", "device uint *", 4, 1))

// buffer(0) holds the address of another buffer (an argument buffer).
static void k_deref(const uint32_t* const* table, uint32_t* out) {
    out[b1(Builtin::thread_position_in_grid)] = table[0][b1(Builtin::thread_position_in_grid)] + 1;
}
static void t_deref(void* const* b) { k_deref((const uint32_t* const*)b[0], (uint32_t*)b[1]); }
TK_REGISTER(deref, t_deref, TK_BUF(0, "table", "device const uint * const *", 8, 1), TK_BUF(1, "out", "device uint *", 4, 1))

static void k_nop(uint32_t*) {}
static void t_nop(void* const* b) { k_nop((uint32_t*)b[0]); }
TK_REGISTER(nop, t_nop, TK_BUF(0, "d", "device uint *", 4, 1))
