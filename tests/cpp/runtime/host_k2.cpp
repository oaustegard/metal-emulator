// host_k2.cpp — registers the name `scale` again, as a second module would (last wins).
#include "tk.h"

using namespace msl::rt;
using tk::b1;

static void k_scale(float* out) { out[b1(Builtin::thread_position_in_grid)] = -1.0f; }
static void t_scale(void* const* b) { k_scale((float*)b[0]); }
TK_REGISTER(scale, t_scale, TK_BUF(0, "out", "device float *", 4, 1))
