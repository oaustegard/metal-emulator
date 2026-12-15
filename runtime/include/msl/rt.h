// msl/rt.h — the interface between emulated kernel code and libmslrt.so.
//
// Everything a header in runtime/include/msl or a rewritten kernel calls into the
// runtime is declared here. Changing a declaration needs a matching edit to
// docs/DESIGN.md. Headers depend only on this file, never on runtime/src.
#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__GNUC__)
#define MSL_RT_API __attribute__((visibility("default")))
#else
#define MSL_RT_API
#endif

namespace msl {
namespace rt {

// Source location of a call, taken at the caller through default arguments:
//   void f(..., Site site = MSL_SITE());
// With the rewriter's #line directives, file and line name the .metal source.
struct Site {
    const char* file;
    uint32_t line;
    uint32_t column;
};
#define MSL_SITE() \
    ::msl::rt::Site { __builtin_FILE(), (uint32_t)__builtin_LINE(), (uint32_t)__builtin_COLUMN() }

inline bool same_site(const Site& a, const Site& b) {
    return a.line == b.line && a.column == b.column &&
           (a.file == b.file || __builtin_strcmp(a.file, b.file) == 0);
}

// ---- built-in kernel inputs of the current thread ---------------------------
enum class Builtin : uint32_t {
    thread_position_in_grid,           // 3 values
    threadgroup_position_in_grid,      // 3
    thread_position_in_threadgroup,    // 3
    threads_per_threadgroup,           // 3: actual size of this threadgroup
    dispatch_threads_per_threadgroup,  // 3: size requested by the host
    threadgroups_per_grid,             // 3
    threads_per_grid,                  // 3
    thread_index_in_threadgroup,       // 1
    thread_index_in_simdgroup,         // 1
    simdgroup_index_in_threadgroup,    // 1
    simdgroups_per_threadgroup,        // 1
    threads_per_simdgroup,             // 1 (32; the size of a full SIMD-group)
    thread_index_in_quadgroup,         // 1
    quadgroup_index_in_threadgroup,    // 1
    quadgroups_per_threadgroup,        // 1
    thread_execution_width,            // 1 (32)
    count_
};
// Pointer to 3 uint32 values (x, y, z; scalar built-ins use [0]) for the
// calling thread. msl::builtin_as<T>(Builtin) in vec.h converts to the
// parameter's declared type (uint, ushort2, uint3, ...).
MSL_RT_API const uint32_t* builtin_ptr(Builtin b);

// ---- synchronisation --------------------------------------------------------
enum MemFlags : uint32_t {
    MEM_NONE = 0,
    MEM_DEVICE = 1,
    MEM_THREADGROUP = 2,
    MEM_TEXTURE = 4,
    MEM_THREADGROUP_IMAGEBLOCK = 8,
};
MSL_RT_API void threadgroup_barrier(uint32_t flags, const Site& site);
MSL_RT_API void simdgroup_barrier(uint32_t flags, const Site& site);

// A collective runs once over the inputs of every participating lane:
// in[i] / out[i] are lane i's pointers, valid for each i set in active_mask
// (bit i = lane i of the group, i < width). `ctx` is the caller's; it must be
// the same pointer value or carry the same meaning in every lane.
using CollectiveFn = void (*)(void* ctx, const void* const* in, void* const* out,
                              uint64_t active_mask, uint32_t width);

// SIMD-group scope: the lanes of the caller's SIMD-group blocked at this site
// (see DESIGN.md, "Semantics the scheduler enforces"). width <= 32.
MSL_RT_API void simd_collective(const Site& site, const void* in, void* out, CollectiveFn fn,
                                void* ctx);

// Scope of `n_simdgroups` consecutive SIMD-groups starting at `first_simdgroup`
// (pass 0 and simdgroups_per_threadgroup for the whole threadgroup). Every
// unfinished thread of those SIMD-groups must arrive at the same site; bit i of
// active_mask is the i-th thread of the range (ranges over 64 threads use
// the mask words from collective_mask()). For simdgroup_matrix and MPP ops.
MSL_RT_API void group_collective(uint32_t first_simdgroup, uint32_t n_simdgroups, const Site& site,
                                 const void* in, void* out, CollectiveFn fn, void* ctx);
// Inside a group_collective's fn: the active-thread bitmap of the range,
// width/64 rounded up words. Valid only during the call.
MSL_RT_API const uint64_t* collective_mask();

// ---- threadgroup memory -----------------------------------------------------
// Storage for `threadgroup T name...;` declared at `site`: the same pointer for
// every thread of one threadgroup instance, from that threadgroup's arena,
// poisoned at threadgroup start. `name` is for diagnostics.
MSL_RT_API void* tg_alloc(size_t size, size_t align, const char* name, const Site& site);
// Storage of a [[threadgroup(index)]] kernel parameter, sized by the host.
MSL_RT_API void* tg_param(uint32_t index);

// ---- atomics ----------------------------------------------------------------
// atomic.h brackets every atomic operation with these: the detectors ignore
// accesses inside, and atomic_end is a scheduler yield point.
MSL_RT_API void atomic_begin();
MSL_RT_API void atomic_end(const Site& site);
// Happens-before edges through atomics, for the device-race detector (docs/DESIGN.md "Device races").
// op: 0 load, 1 store, 2 read-modify-write, 3 device-scope device fence; order is metal::memory_order.
// atomic_hb_pre runs before the operation (release half), atomic_hb_post after it (acquire half).
MSL_RT_API void atomic_hb_pre(const void* addr, uint32_t op, uint32_t order);
MSL_RT_API void atomic_hb_post(const void* addr, uint32_t op, uint32_t order);

// ---- unsupported features ---------------------------------------------------
// Records an `unsupported` diagnostic and aborts the dispatch.
[[noreturn]] MSL_RT_API void unsupported(const char* what, const Site& site);

// ---- kernel registration (emitted by the rewriter) --------------------------
enum class ArgKind : uint8_t { buffer, builtin, threadgroup };
struct ArgDesc {
    const char* name;       // parameter name, may be ""
    const char* type;       // declared type as written, e.g. "device const float *"
    ArgKind kind;
    uint32_t index;         // [[buffer(i)]] / [[threadgroup(i)]] index, or (uint32_t)Builtin
    uint32_t pointee_size;  // sizeof the pointee or referenced type; 0 if unknown
    uint8_t is_pointer;     // 1: pointer parameter; 0: reference or value
    uint8_t is_constant;    // 1: constant address space
};
// Calls the kernel for the current thread. buffers[i] is the base of buffer
// index i (nullptr when unbound).
using Thunk = void (*)(void* const* buffers);
struct KernelDesc {
    const char* name;  // host name: [[host_name]] or the function name
    Thunk thunk;
    const ArgDesc* args;
    uint32_t nargs;
    const char* file;
    uint32_t line;
};
MSL_RT_API void register_kernel(const KernelDesc* desc);

}  // namespace rt
}  // namespace msl

// ---- C ABI for the host (host.py, through ctypes) ---------------------------
extern "C" {
typedef struct msl_dispatch_desc {
    uint32_t grid[3];          // threads (by_threads=1) or threadgroups (by_threads=0)
    uint32_t threadgroup[3];
    uint32_t by_threads;       // 1: dispatchThreads; 0: dispatchThreadgroups
    uint32_t nbuffers;         // length of buffers / buffer_sizes
    void* const* buffers;      // indexed by [[buffer(i)]]; nullptr = unbound
    const uint64_t* buffer_sizes;
    uint32_t n_tg_params;      // length of tg_param_sizes
    const uint32_t* tg_param_sizes;  // [[threadgroup(i)]] lengths in bytes
    uint32_t workers;          // 0 = CPU count
    uint32_t flags;            // MSL_CHECK_* bits
    // Per-thread operation counts of a module built with ops=True (metalemu/opcount.py); all zero otherwise.
    // ops_thread is the module's accumulator, ops_classes counters long, which the module's own code adds to; the
    // runtime saves and restores it as threads switch, starts each thread at zero and, when a thread ends, copies it
    // to ops_thread_max if the sum of the classes in ops_score_mask is greater than that of every thread before.
    // A dispatch with ops_thread set runs on one worker.
    uint64_t* ops_thread;
    uint64_t* ops_thread_max;
    uint32_t ops_classes;      // at most 16
    uint32_t ops_score_mask;   // bit i: class i counts toward the busiest thread
} msl_dispatch_desc;

enum {
    MSL_CHECK_BOUNDS = 1,
    MSL_CHECK_RACES = 2,
    MSL_CHECK_UNINIT = 4,
    MSL_TRACE_LINES = 8,       // per-buffer cache-line counters for the timing model
    MSL_DETERMINISTIC = 16,    // workers = 1, fixed thread order
};

// Returns 0 when the dispatch ran (diagnostics may still report errors),
// nonzero when it could not start (unknown kernel, bad sizes). The report of
// the last dispatch on this OS thread stays valid until the next dispatch.
int msl_dispatch(const char* kernel, const msl_dispatch_desc* desc);
// Like msl_dispatch, but resolves `kernel` among the kernels registered by the module at
// `module_path` (the .so, as passed to dlopen; compared by realpath), so a checked and a fast build
// of one source can be loaded together. msl_dispatch alone takes the most recently registered
// kernel of that name over all modules. Returns 1 when that module has no such kernel.
int msl_dispatch_in(const char* module_path, const char* kernel, const msl_dispatch_desc* desc);
const char* msl_last_report_json(void);
const char* msl_kernel_names_json(void);  // [{"name":..,"args":[ArgDesc...]}, ...]

// Buffers with redzones and guard pages, registered with the detectors.
void* msl_buffer_alloc(uint64_t size);
void msl_buffer_free(void* p);
}
