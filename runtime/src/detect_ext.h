// detect_ext.h — what detect.cpp offers beyond detect.h (proposed addition to the
// scheduler interface; WP-C includes this next to detect.h).
#pragma once
#include <setjmp.h>

#include <string>

#include "detect.h"

namespace msl {
namespace det {

// The report built by the last end_dispatch() that ran on the calling OS
// thread. dispatch.cpp's msl_last_report_json() returns last_report().c_str().
// Valid until the next end_dispatch() on this thread.
const std::string& last_report();

// Fault recovery. A kernel access that runs past a buffer's redzone onto its
// guard page raises SIGSEGV. The handler (installed by begin_dispatch when
// MSL_CHECK_BOUNDS is set, running on a per-thread sigaltstack) records an
// `oob` diagnostic and then:
//   - if this thread has a recovery point set, siglongjmp()s to it with value 1.
//     The scheduler sets it with sigsetjmp(jb, 1) around the loop that runs
//     fibers, abandons the threadgroup and the dispatch when sigsetjmp returns 1,
//     and still calls end_dispatch() so the report carries the diagnostic;
//   - otherwise prints one line on stderr and re-raises SIGSEGV with the default
//     action, so the process dies with the cause on screen.
// Pass nullptr to clear. The pointer must stay valid while set.
void set_recovery(sigjmp_buf* jb);

// Idempotent helpers, called by begin_dispatch / begin_threadgroup already; they
// are exposed for a worker that wants the handler before its first threadgroup.
void install_fault_handler();
void prepare_thread();  // sigaltstack for the calling thread

// Happens-before from atomics (device-race detector). op: 0 load, 1 store, 2 read-modify-write,
// 3 device-scope device fence; order is metal::memory_order. hb_pre runs before the operation
// (release half: publishes the thread's knowledge), hb_post after it (acquire half).
void hb_pre(const void* addr, uint32_t op, uint32_t order);
void hb_post(const void* addr, uint32_t op, uint32_t order);

// Compiler flags the checked flavour needs (not obvious: `trace-loads,trace-stores`
// alone instruments nothing in clang 18; a coverage type is required).
inline const char* sancov_flags() { return "-fsanitize-coverage=func,trace-loads,trace-stores"; }

}  // namespace det
}  // namespace msl
