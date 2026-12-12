// builtins.cpp — rt::builtin_ptr: the built-in kernel inputs of the calling thread.
#include "scheduler.h"

namespace msl {
namespace rt {

using sched::Thread;
using sched::tl_worker;
using sched::Worker;

namespace {
// Scalar built-ins are read through a pointer to one uint32; three-component
// ones through a pointer to three. Constants live in static arrays.
const uint32_t k_simd_width[4] = {sched::kSimdWidth, 1, 1, 0};
const uint32_t k_zero[4] = {0, 0, 0, 0};
}  // namespace

const uint32_t* builtin_ptr(Builtin b) {
    Worker* w = tl_worker;
    Thread* t = w->cur;
    switch (b) {
        case Builtin::thread_position_in_grid: return t->pos_grid;
        case Builtin::threadgroup_position_in_grid: return w->tg_pos;
        case Builtin::thread_position_in_threadgroup: return t->pos_tg;
        case Builtin::threads_per_threadgroup: return w->tg_size;
        case Builtin::dispatch_threads_per_threadgroup: return w->d->tg;
        case Builtin::threadgroups_per_grid: return w->d->ntg;
        case Builtin::threads_per_grid: return w->d->tpg;
        case Builtin::thread_index_in_threadgroup: return &t->tid;
        case Builtin::thread_index_in_simdgroup: return &t->lane;
        case Builtin::simdgroup_index_in_threadgroup: return &t->sgi;
        case Builtin::simdgroups_per_threadgroup: return &w->nsg_;
        case Builtin::threads_per_simdgroup: return k_simd_width;
        case Builtin::thread_index_in_quadgroup: return &t->qlane;
        case Builtin::quadgroup_index_in_threadgroup: return &t->qgi;
        case Builtin::quadgroups_per_threadgroup: return &w->nqg_;
        case Builtin::thread_execution_width: return k_simd_width;
        case Builtin::count_: break;
    }
    return k_zero;
}

}  // namespace rt
}  // namespace msl
