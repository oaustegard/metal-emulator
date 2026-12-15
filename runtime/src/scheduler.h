// scheduler.h — the threadgroup scheduler (internal to libmslrt.so).
//
// One Worker per OS thread that runs threadgroups. A Worker runs one threadgroup
// at a time: every thread of it is a fiber; a thread runs until it blocks on a
// barrier, a SIMD-group collective, a group collective or yields in an atomic.
// A thread that never blocks runs on a pooled stack and hands that stack to the
// next unstarted thread without a context switch.
#pragma once
#include <setjmp.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "detect.h"
#include "detect_ext.h"
#include "fiber.h"
#include "msl/rt.h"

namespace msl {
namespace sched {

constexpr uint32_t kSimdWidth = 32;
constexpr uint32_t kQuadWidth = 4;
constexpr uint32_t kMaxTgThreads = 1024;
constexpr uint32_t kMaxSimdgroups = kMaxTgThreads / kSimdWidth;
constexpr size_t kTgLimit = 32768;  // bytes of threadgroup memory per threadgroup
// Threadgroup arrays are laid out with a poisoned gap between neighbours, so an overflow of one is an
// out-of-bounds access (named after the array) and not a silent write into the next. The gaps are not
// the user's bytes: kTgLimit counts only the arrays. The arena has room for kTgGapSpace bytes of them.
constexpr size_t kTgGap = 64;
constexpr size_t kTgGapSpace = 64 * 1024;
constexpr size_t kTgArena = kTgLimit + kTgGapSpace;
constexpr size_t kRedzone = 4096;
constexpr uint32_t kMaxTgParams = 31;  // [[threadgroup(i)]] indices
constexpr uint32_t kMaxOpsClasses = 16;  // length of the per-thread operation accumulator

// ---- small helpers shared by the runtime sources ----------------------------
std::string json_str(const char* s);
std::string site_json(const rt::Site& s);  // {"file":..,"line":..,"column":..} without braces' members? (a full object)
[[noreturn]] void fatal(const char* msg);

// ---- counters (DESIGN.md "Report schema") ----------------------------------
struct Counters {
    uint64_t threads = 0, threadgroups = 0, simdgroups = 0;
    uint64_t barriers = 0;           // threadgroup_barrier releases
    uint64_t simdgroup_barriers = 0; // simdgroup_barrier releases
    uint64_t simd_collectives = 0;   // SIMD-group collective executions
    uint64_t group_collectives = 0;  // multi-SIMD-group collective executions
    uint64_t atomics = 0;            // atomic operations
    uint64_t tg_alloc = 0;           // tg_alloc calls
    uint64_t yields = 0;
    void add(const Counters& o);
    std::string json() const;
};

// ---- one dispatch, shared by its workers -----------------------------------
struct DispatchState {
    const rt::KernelDesc* kernel = nullptr;
    void* const* buffers = nullptr;          // what the thunk reads: padded[], null beyond the bound slots
    void* padded[32] = {};                   // Metal has 31 buffer slots; an undeclared slot reads as null
    const uint64_t* buffer_sizes = nullptr;
    uint32_t nbuffers = 0;
    bool by_threads = false;
    uint32_t grid[3] = {1, 1, 1};  // as requested by the host
    uint32_t tg[3] = {1, 1, 1};    // requested threadgroup size
    uint32_t ntg[3] = {1, 1, 1};   // threadgroups per grid
    uint32_t tpg[4] = {1, 1, 1, 0};// threads per grid
    uint32_t n_tg_params = 0;
    const uint32_t* tg_param_sizes = nullptr;
    uint32_t flags = 0;
    uint32_t total_tgs = 0;
    uint32_t chunk = 1;
    uint64_t spin_limit = 10000000;  // consecutive atomic-only yields before `deadlock`
    // per-thread operation counts of an ops=True module (rt.h: msl_dispatch_desc); null for any other module
    uint64_t* ops_thr = nullptr;
    uint64_t* ops_thr_max = nullptr;
    uint32_t ops_n = 0;
    uint32_t ops_score_mask = 0;
    std::atomic<uint32_t> next_tg{0};
    std::atomic<uint32_t> tgs_done{0};
    std::atomic<bool> aborted{false};
    std::mutex mu;
    Counters totals;
};

// ---- threads ---------------------------------------------------------------
enum ThreadState : uint8_t {
    ST_RUN,    // running, or about to be
    ST_READY,  // released, waiting for the scheduler
    ST_YIELD,  // yielded in an atomic; runs when nothing else can
    ST_SIMD,   // blocked in a SIMD-group collective
    ST_SGBAR,  // blocked in simdgroup_barrier
    ST_TGBAR,  // blocked in threadgroup_barrier
    ST_GROUP,  // blocked in a group collective (several SIMD-groups)
    ST_DONE,
};

struct Thread {
    fiber::Fiber* fiber;
    // built-ins of this thread (builtin_ptr returns pointers into here)
    uint32_t pos_grid[4];
    uint32_t pos_tg[4];
    uint32_t tid, lane, sgi, qlane, qgi, pad_[3];
    // bookkeeping
    uint8_t st;
    uint16_t cursor;         // predicts the next tg_alloc
    uint16_t atomic_count;   // atomics since the last yield
    // what it is blocked on
    rt::Site site;
    const void* in;
    void* out;
    rt::CollectiveFn fn;
    void* ctx;
    uint32_t flags;
    uint32_t gfirst, gn;
};

struct SimdGroup {
    uint32_t first;          // first thread index
    uint32_t width;          // 32, or fewer for the last one
    uint32_t finished;
    uint32_t blocked_simd;   // ST_SIMD or ST_SGBAR
    uint32_t blocked_other;  // ST_TGBAR or ST_GROUP
    bool queued;             // on sg_ready
};

struct Alloc {
    rt::Site site;
    const char* name;  // part of the key: a template helper instantiated twice shares one site
    size_t size;
    void* ptr;
};

struct Worker {
    Worker();
    ~Worker();
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    // Claims threadgroups from `d` and runs them until none are left or the
    // dispatch is aborted. Merges this worker's counters into d.totals.
    void work(DispatchState& d);

    // ---- persistent --------------------------------------------------------
    std::unique_ptr<Thread[]> threads;
    SimdGroup sgs[kMaxSimdgroups];
    std::vector<fiber::Fiber*> idle;
    std::vector<fiber::Fiber*> all_fibers;
    size_t stack_bytes = 0;
    char* arena_map = nullptr;
    size_t arena_map_size = 0;
    char* arena = nullptr;  // kTgArena usable bytes with a redzone and a guard page each side
    bool thread_prepared = false;

    // ---- per dispatch ------------------------------------------------------
    DispatchState* d = nullptr;
    rt::Thunk thunk = nullptr;
    void* const* bufs = nullptr;
    Counters ctr;
    sigjmp_buf jb;
    // per-thread operation counts (ops=True modules): the module's accumulator, where each thread's counts live while
    // it runs, and the counts of the threads that are switched out. All of it idle (ops_acc null) for other modules.
    uint64_t* ops_acc = nullptr;
    uint32_t ops_n = 0;
    uint32_t ops_mask = 0;
    bool ops_have_best = false;
    uint64_t ops_best = 0;
    std::vector<uint64_t> ops_saved;  // [thread index in the threadgroup * ops_n]

    // ---- per threadgroup (built-ins first: builtin_ptr returns their addresses)
    uint32_t tg_pos[4] = {0, 0, 0, 0};
    uint32_t tg_size[4] = {1, 1, 1, 0};  // actual size of this threadgroup
    uint32_t tg_origin[3] = {0, 0, 0};
    uint32_t nthreads = 0, nsg_ = 0, nqg_ = 0, pad2_ = 0;  // nsg_/nqg_ are built-ins
    uint32_t tg_linear = 0;
    uint32_t started = 0, done = 0;
    uint32_t cx = 0, cy = 0, cz = 0;
    uint32_t tgbar_blocked = 0, group_blocked = 0;
    uint32_t epoch = 0;
    std::vector<uint16_t> ready;
    size_t ready_head = 0;
    std::vector<uint16_t> yielded;
    size_t yielded_head = 0;
    std::vector<uint16_t> sg_ready;
    Thread* cur = nullptr;
    void* sched_sp = nullptr;
    bool in_kernel = false;
    bool tg_abort = false;
    // watchdog for spinning threads
    uint32_t wd_epoch = 0;
    uint32_t wd_global = 0;
    uint64_t wd_streak = 0;
    // threadgroup memory
    size_t arena_used = 0;   // physical end of the last allocation (gaps included)
    size_t tg_logical = 0;   // the user's bytes, alignment included, gaps excluded: what kTgLimit bounds
    std::vector<Alloc> allocs;
    std::vector<void*> overflow;
    void* tg_param_ptr[kMaxTgParams + 1] = {};
    // fault information written by the signal handler
    const void* fault_addr = nullptr;
    int fault_sig = 0;
    int fault_cause = 0;  // SIGFPE: 1 division by zero, 2 overflow, 0 unknown
    bool fault_stack = false;
    bool fault_set = false;
    // scratch for group collectives
    std::vector<const void*> gin;
    std::vector<void*> gout;
    std::vector<uint64_t> gmask;

    // ---- scheduler internals (sched.cpp) ------------------------------------
    void loop_tgs();
    void run_tg(uint32_t linear);
    void setup_tg(uint32_t linear);
    void abandon_tg();
    void land_fault();
    Thread* start_thread();
    void run_thread(Thread* t);
    void finish(Thread* t);
    void switch_out(Thread* t);
    void ops_save(const Thread* t);      // accumulator -> t's slot, as t is switched out
    void ops_load(const Thread* t);      // t's slot -> accumulator, as t is switched in
    void ops_capture();                  // the thread that just ended: keep it if it is the busiest so far
    fiber::Fiber* acquire_fiber();
    void check_sg(uint32_t sgi);
    void resolve_sg(uint32_t sgi);
    bool resolve_stuck();
    bool resolve_groups();
    void run_group(Thread* rep, uint32_t lo, uint32_t hi, bool forced);
    void release_tgbar();
    bool pick_yielded(Thread** out);
    void yield(Thread* t);
    void* alloc_tg(size_t size, size_t align, const char* name, const rt::Site& site, bool is_param);
    bool has_ready() const { return ready_head < ready.size(); }
};

#if defined(__linux__)
#define MSL_TLS_MODEL __attribute__((tls_model("initial-exec")))
#else
#define MSL_TLS_MODEL
#endif
extern __thread Worker* tl_worker MSL_TLS_MODEL;

// Returns this OS thread's worker, creating it on first use.
Worker* worker_for_this_thread();

// ---- dispatch.cpp ------------------------------------------------------------
// Runs the dispatch on `nworkers` workers: this thread plus nworkers-1 pooled threads.
void run_dispatch(DispatchState& d, unsigned nworkers);
unsigned default_workers();

// ---- signals (sched.cpp) ------------------------------------------------------
// Call fault_handlers_before() just before det::begin_dispatch and
// fault_handlers_after(flags) just after it: the second installs ours in front of
// whatever handler is then current, and chains to it when the detectors put it there.
void fault_handlers_before();
void fault_handlers_after(uint32_t flags);

}  // namespace sched
}  // namespace msl
