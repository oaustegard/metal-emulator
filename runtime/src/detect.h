// detect.h — the interface between the scheduler/dispatch code (WP-C) and the
// detectors and report builder (WP-D). Internal to libmslrt.so.
//
// Threading: a dispatch runs threadgroups on several worker OS threads. Every
// call below except begin_dispatch/end_dispatch/buffer registration is made on
// the worker running the threadgroup it concerns; detector state per worker is
// thread_local and merged in end_dispatch.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "msl/rt.h"

namespace msl {
namespace det {

// ---- buffers (any thread, outside a dispatch) ----
// [base, base+size) is the usable range; the allocator owns the redzones and
// guard pages around it and reports their extent here.
void register_buffer(void* base, size_t size, size_t redzone);
void unregister_buffer(void* base);

// ---- dispatch lifecycle (host thread) ----
struct DispatchInfo {
    const char* kernel;
    uint32_t flags;            // MSL_CHECK_* / MSL_TRACE_LINES
    uint32_t grid_tgs[3];      // threadgroups per grid
    uint32_t tg_size[3];       // requested threadgroup size
    uint32_t nbuffers;
    void* const* buffers;      // so diagnostics can name a buffer index
    const uint64_t* buffer_sizes;
};
void begin_dispatch(const DispatchInfo& info);
// Builds the report JSON (msl_last_report_json returns it). `counters_json`
// is the scheduler's counter object, merged into "counters".
void end_dispatch(const std::string& counters_json);

// ---- threadgroup lifecycle (worker thread) ----
// arena: [base, base+size) usable; it has redzones like a buffer.
void begin_threadgroup(uint32_t tg_linear, void* arena, size_t arena_size, size_t redzone,
                       uint32_t nthreads);
void end_threadgroup();
// A named threadgroup allocation inside the arena (from rt::tg_alloc / tg_param).
void tg_region(void* base, size_t size, const char* name);

// Called on every switch to a fiber: the thread the next accesses belong to.
void set_current_thread(uint32_t tid_in_tg, uint32_t simdgroup, uint32_t lane);

// A threadgroup_barrier released with these flags (starts a new epoch for the
// memory spaces in flags). simdgroup_barrier passes the SIMD-group index.
void on_threadgroup_barrier(uint32_t flags);
void on_simdgroup_barrier(uint32_t simdgroup, uint32_t flags);

// rt::atomic_begin / atomic_end forward here; accesses in between are ignored.
void atomic_enter();
void atomic_exit();

// ---- diagnostics found by the scheduler ----
enum class Severity { warning, error };
// kind: one of the DESIGN.md diagnostic kinds. detail: a JSON object body
// (without braces) with kind-specific fields, e.g. "\"sites\":[...]".
// Deduplicated by (kind, site).
void report(const char* kind, Severity sev, const rt::Site& site, const std::string& detail);
// A `fault` diagnostic at an exact instruction address (symbolised to its source line), for a trap the
// scheduler caught, such as SIGFPE from an integer division.
void fault_at(uintptr_t pc, const std::string& detail);

}  // namespace det
}  // namespace msl
