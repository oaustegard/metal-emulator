// sched.cpp — the threadgroup scheduler: fibers, barriers, collectives, atomics,
// threadgroup memory, fault recovery. Semantics: docs/DESIGN.md "Semantics the
// scheduler enforces".
#include "scheduler.h"

#include <signal.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace msl {
namespace sched {

__thread Worker* tl_worker MSL_TLS_MODEL = nullptr;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
std::string json_str(const char* s) {
    std::string o = "\"";
    if (!s) s = "";
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    snprintf(b, sizeof b, "\\u%04x", c);
                    o += b;
                } else {
                    o.push_back((char)c);
                }
        }
    }
    o += "\"";
    return o;
}

std::string site_json(const rt::Site& s) {
    char b[64];
    snprintf(b, sizeof b, ",\"line\":%u,\"column\":%u}", s.line, s.column);
    return "{\"file\":" + json_str(s.file) + b;
}

void fatal(const char* msg) {
    fprintf(stderr, "metalemu: fatal: %s\n", msg);
    abort();
}

static bool site_less(const rt::Site& a, const rt::Site& b) {
    if (a.file != b.file) {
        int c = strcmp(a.file ? a.file : "", b.file ? b.file : "");
        if (c != 0) return c < 0;
    }
    if (a.line != b.line) return a.line < b.line;
    return a.column < b.column;
}

void Counters::add(const Counters& o) {
    threads += o.threads;
    threadgroups += o.threadgroups;
    simdgroups += o.simdgroups;
    barriers += o.barriers;
    simdgroup_barriers += o.simdgroup_barriers;
    simd_collectives += o.simd_collectives;
    group_collectives += o.group_collectives;
    atomics += o.atomics;
    tg_alloc += o.tg_alloc;
    yields += o.yields;
}

std::string Counters::json() const {
    char b[512];
    snprintf(b, sizeof b,
             "{\"threads\":%llu,\"threadgroups\":%llu,\"simdgroups\":%llu,\"barriers\":%llu,"
             "\"simdgroup_barriers\":%llu,\"simd_collectives\":%llu,\"group_collectives\":%llu,"
             "\"atomics\":%llu,\"tg_alloc\":%llu,\"yields\":%llu}",
             (unsigned long long)threads, (unsigned long long)threadgroups,
             (unsigned long long)simdgroups, (unsigned long long)barriers,
             (unsigned long long)simdgroup_barriers, (unsigned long long)simd_collectives,
             (unsigned long long)group_collectives, (unsigned long long)atomics,
             (unsigned long long)tg_alloc, (unsigned long long)yields);
    return b;
}

// ---------------------------------------------------------------------------
// Worker: construction, fibers
// ---------------------------------------------------------------------------
Worker::Worker() {
    threads.reset(new Thread[kMaxTgThreads]());
    ready.reserve(kMaxTgThreads);
    yielded.reserve(kMaxTgThreads);
    sg_ready.reserve(kMaxSimdgroups);
    allocs.reserve(32);
    stack_bytes = fiber::default_stack_bytes();

    // Threadgroup arena: [guard][redzone][kTgArena][redzone][guard], zero-filled
    // by the kernel; poisoned per allocation (alloc_tg).
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    size_t rz = (kRedzone + page - 1) / page * page;
    size_t body = (kTgArena + page - 1) / page * page;
    arena_map_size = page + rz + body + rz + page;
    void* m = mmap(nullptr, arena_map_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) fatal("cannot map the threadgroup arena");
    arena_map = (char*)m;
    if (mprotect(arena_map + page, rz + body + rz, PROT_READ | PROT_WRITE) != 0)
        fatal("cannot protect the threadgroup arena");
    arena = arena_map + page + rz;
}

Worker::~Worker() {
    for (fiber::Fiber* f : all_fibers) {
        fiber::destroy(f);
        delete f;
    }
    if (arena_map) munmap(arena_map, arena_map_size);
    for (void* p : overflow) free(p);
}

static void fiber_entry();

fiber::Fiber* Worker::acquire_fiber() {
    if (!idle.empty()) {
        fiber::Fiber* f = idle.back();
        idle.pop_back();
        return f;
    }
    fiber::Fiber* f = new fiber::Fiber();
    if (!fiber::create(f, stack_bytes, &fiber_entry)) fatal("cannot map a fiber stack (out of address space or vm.max_map_count)");
    all_fibers.push_back(f);
    return f;
}

Worker* worker_for_this_thread() {
    if (tl_worker) return tl_worker;
    thread_local std::unique_ptr<Worker> owner;
    owner.reset(new Worker());
    tl_worker = owner.get();
    return tl_worker;
}

// ---------------------------------------------------------------------------
// Threads
// ---------------------------------------------------------------------------
Thread* Worker::start_thread() {
    uint32_t tid = started++;
    Thread* t = &threads[tid];
    t->fiber = nullptr;
    t->st = ST_RUN;
    t->tid = tid;
    t->lane = tid & (kSimdWidth - 1);
    t->sgi = tid / kSimdWidth;
    t->qlane = tid & (kQuadWidth - 1);
    t->qgi = tid / kQuadWidth;
    t->pos_tg[0] = cx;
    t->pos_tg[1] = cy;
    t->pos_tg[2] = cz;
    t->pos_tg[3] = 0;
    t->pos_grid[0] = tg_origin[0] + cx;
    t->pos_grid[1] = tg_origin[1] + cy;
    t->pos_grid[2] = tg_origin[2] + cz;
    t->pos_grid[3] = 0;
    if (++cx == tg_size[0]) {
        cx = 0;
        if (++cy == tg_size[1]) {
            cy = 0;
            ++cz;
        }
    }
    t->cursor = 0;
    t->atomic_count = 0;
    if (ops_acc) memset(&ops_saved[(size_t)tid * ops_n], 0, ops_n * sizeof(uint64_t));  // a thread starts with no ops done
    ++epoch;
    return t;
}

void Worker::finish(Thread* t) {
    if (ops_acc) ops_capture();
    t->st = ST_DONE;
    ++done;
    ++epoch;
    SimdGroup& sg = sgs[t->sgi];
    ++sg.finished;
    if (sg.blocked_simd) check_sg(t->sgi);
}

void Worker::switch_out(Thread* t) {
    if (ops_acc) ops_save(t);
    msl_fiber_switch(&t->fiber->sp, sched_sp);
}

// ---- per-thread operation counts. The module adds each basic block's counts to ops_acc as the block runs; a thread
// that is switched out takes its counts with it, so the accumulator always holds the running thread's.
void Worker::ops_save(const Thread* t) { memcpy(&ops_saved[(size_t)t->tid * ops_n], ops_acc, ops_n * sizeof(uint64_t)); }
void Worker::ops_load(const Thread* t) { memcpy(ops_acc, &ops_saved[(size_t)t->tid * ops_n], ops_n * sizeof(uint64_t)); }

void Worker::ops_capture() {
    uint64_t score = 0;
    for (uint32_t i = 0; i < ops_n; i++)
        if (ops_mask >> i & 1) score += ops_acc[i];
    if (ops_have_best && score <= ops_best) return;  // the first thread to end is the best so far; a tie keeps the earlier
    ops_have_best = true;
    ops_best = score;
    memcpy(d->ops_thr_max, ops_acc, ops_n * sizeof(uint64_t));
}

namespace {
// The body of a collective is module code, so its operations land in the accumulator of whichever thread runs it.
// They belong to no thread (the model's `collectives` term costs them): the accumulator is put back afterwards.
struct OpsHold {
    Worker* w;
    uint64_t keep[kMaxOpsClasses];
    explicit OpsHold(Worker* w_) : w(w_) {
        if (w->ops_acc) memcpy(keep, w->ops_acc, w->ops_n * sizeof(uint64_t));
    }
    ~OpsHold() {
        if (w->ops_acc) memcpy(w->ops_acc, keep, w->ops_n * sizeof(uint64_t));
    }
};
}  // namespace

void Worker::run_thread(Thread* t) {
    cur = t;
    if (!t->fiber) t->fiber = acquire_fiber();
    t->st = ST_RUN;
    det::set_current_thread(t->tid, t->sgi, t->lane);
    if (ops_acc) ops_load(t);
    in_kernel = true;
    msl_fiber_switch(&sched_sp, t->fiber->sp);
    in_kernel = false;
    Thread* last = cur;  // the fiber may have chained to later threads
    if (last->st == ST_DONE) {
        idle.push_back(last->fiber);
        last->fiber = nullptr;
    }
}

// The body of every fiber: run threads until one blocks or there is nothing to
// chain to, then park until the scheduler hands the fiber a thread again.
static void fiber_entry() {
    Worker* w = tl_worker;
    for (;;) {
        Thread* t = w->cur;
        for (;;) {
            w->thunk(w->bufs);
            w->finish(t);
            // Barrier-free fast path: the next unstarted thread reuses this stack.
            if (w->has_ready() || !w->sg_ready.empty() || w->started >= w->nthreads) break;
            Thread* n = w->start_thread();
            n->fiber = t->fiber;
            t->fiber = nullptr;
            w->cur = n;
            det::set_current_thread(n->tid, n->sgi, n->lane);
            if (w->ops_acc) w->ops_load(n);
            t = n;
        }
        msl_fiber_switch(&t->fiber->sp, w->sched_sp);
    }
}

// ---------------------------------------------------------------------------
// SIMD-group resolution
// ---------------------------------------------------------------------------
void Worker::check_sg(uint32_t sgi) {
    SimdGroup& sg = sgs[sgi];
    if (sg.blocked_simd && !sg.queued &&
        sg.finished + sg.blocked_simd + sg.blocked_other == sg.width) {
        sg.queued = true;
        sg_ready.push_back((uint16_t)sgi);
    }
}

// Runs one group of blocked lanes of SIMD-group `sgi`: the lanes blocked at the
// site that comes first in the source (so that lanes of a divergent branch run
// it before the join point they reach later). Returns true when `self` (a lane
// that is running, not parked) was among the released lanes.
static bool resolve_sg_impl(Worker* w, uint32_t sgi, Thread* self) {
    SimdGroup& sg = w->sgs[sgi];
    sg.queued = false;
    if (!sg.blocked_simd) return false;
    Thread* base = &w->threads[sg.first];
    Thread* rep = nullptr;
    for (uint32_t l = 0; l < sg.width; l++) {
        Thread& t = base[l];
        if (t.st != ST_SIMD && t.st != ST_SGBAR) continue;
        if (!rep || site_less(t.site, rep->site)) rep = &t;
    }
    if (!rep) return false;
    uint64_t mask = 0;
    bool mismatch = false;
    for (uint32_t l = 0; l < sg.width; l++) {
        Thread& t = base[l];
        if (t.st != rep->st || !rt::same_site(t.site, rep->site)) continue;
        if (t.fn != rep->fn) {
            mismatch = true;
            continue;
        }
        mask |= 1ull << l;
    }
    if (mismatch)
        det::report("collective_divergence", det::Severity::error, rep->site,
                    "\"message\":\"lanes of one SIMD-group reached the same call site with different operations\"");

    if (rep->st == ST_SIMD) {
        const void* in[kSimdWidth];
        void* out[kSimdWidth];
        for (uint32_t l = 0; l < sg.width; l++) {
            if (mask >> l & 1) {
                in[l] = base[l].in;
                out[l] = base[l].out;
            }
        }
        OpsHold hold(w);
        rep->fn(rep->ctx, in, out, mask, sg.width);
        ++w->ctr.simd_collectives;
    } else {
        uint32_t flags = 0;
        for (uint32_t l = 0; l < sg.width; l++)
            if (mask >> l & 1) flags |= base[l].flags;
        uint64_t full = sg.width >= 64 ? ~0ull : ((1ull << sg.width) - 1);
        if (mask != full) {
            char b[160];
            snprintf(b, sizeof b,
                     "\"scope\":\"simdgroup\",\"message\":\"simdgroup_barrier reached by %d of %u lanes\","
                     "\"arrived\":%d,\"width\":%u,\"finished\":%u",
                     __builtin_popcountll(mask), sg.width, __builtin_popcountll(mask), sg.width,
                     sg.finished);
            det::report("barrier_divergence", det::Severity::warning, rep->site, b);
        }
        det::on_simdgroup_barrier(sgi, flags);
        ++w->ctr.simdgroup_barriers;
    }

    bool self_released = false;
    for (uint32_t l = 0; l < sg.width; l++) {
        if (!(mask >> l & 1)) continue;
        Thread& t = base[l];
        --sg.blocked_simd;
        if (&t == self) {
            t.st = ST_RUN;
            self_released = true;
        } else {
            t.st = ST_READY;
            w->ready.push_back((uint16_t)t.tid);
        }
    }
    ++w->epoch;
    return self_released;
}

void Worker::resolve_sg(uint32_t sgi) { resolve_sg_impl(this, sgi, nullptr); }

// ---------------------------------------------------------------------------
// Threadgroup barrier
// ---------------------------------------------------------------------------
static void release_tgbar_impl(Worker* w, Thread* self) {
    struct SiteCount {
        rt::Site site;
        uint32_t count;
    } sites[4];
    uint32_t nsites = 0, others = 0;
    uint32_t flags = 0, waiting = 0;
    for (uint32_t i = 0; i < w->started; i++) {
        Thread& t = w->threads[i];
        if (t.st != ST_TGBAR) continue;
        ++waiting;
        flags |= t.flags;
        bool found = false;
        for (uint32_t k = 0; k < nsites; k++) {
            if (rt::same_site(sites[k].site, t.site)) {
                ++sites[k].count;
                found = true;
                break;
            }
        }
        if (!found) {
            if (nsites < 4) sites[nsites++] = {t.site, 1};
            else ++others;
        }
    }
    uint32_t finished = w->done;
    if (nsites > 1 || others) {
        std::string detail = "\"message\":\"threads of one threadgroup wait at different threadgroup_barrier calls\",\"sites\":[";
        for (uint32_t k = 0; k < nsites; k++) {
            if (k) detail += ",";
            std::string s = site_json(sites[k].site);
            s.pop_back();
            char b[48];
            snprintf(b, sizeof b, ",\"threads\":%u}", sites[k].count);
            detail += s + b;
        }
        char b[96];
        snprintf(b, sizeof b, "],\"finished\":%u,\"waiting\":%u", finished, waiting);
        detail += b;
        det::report("barrier_divergence", det::Severity::error, sites[0].site, detail);
    } else if (finished > 0) {
        char b[160];
        snprintf(b, sizeof b,
                 "\"message\":\"%u threads returned before a threadgroup_barrier that the other %u reached\","
                 "\"finished\":%u,\"waiting\":%u",
                 finished, waiting, finished, waiting);
        det::report("barrier_divergence", det::Severity::warning, sites[0].site, b);
    }
    det::on_threadgroup_barrier(flags);
    ++w->ctr.barriers;
    for (uint32_t i = 0; i < w->started; i++) {
        Thread& t = w->threads[i];
        if (t.st != ST_TGBAR) continue;
        --w->sgs[t.sgi].blocked_other;
        if (&t == self) {
            t.st = ST_RUN;
        } else {
            t.st = ST_READY;
            w->ready.push_back((uint16_t)i);
        }
    }
    w->tgbar_blocked = 0;
    ++w->epoch;
}

void Worker::release_tgbar() { release_tgbar_impl(this, nullptr); }

// ---------------------------------------------------------------------------
// Group collectives (several SIMD-groups)
// ---------------------------------------------------------------------------
static bool same_group_key(const Thread& a, const Thread& b) {
    return b.st == ST_GROUP && a.gfirst == b.gfirst && a.gn == b.gn && a.fn == b.fn &&
           rt::same_site(a.site, b.site);
}

void Worker::run_group(Thread* rep, uint32_t lo, uint32_t hi, bool forced) {
    uint32_t cnt = hi - lo;
    gin.assign(cnt, nullptr);
    gout.assign(cnt, nullptr);
    gmask.assign((cnt + 63) / 64, 0);
    uint32_t arrived = 0;
    for (uint32_t j = lo; j < hi; j++) {
        Thread& t = threads[j];
        if (!same_group_key(*rep, t)) continue;
        gin[j - lo] = t.in;
        gout[j - lo] = t.out;
        gmask[(j - lo) / 64] |= 1ull << ((j - lo) % 64);
        ++arrived;
    }
    if (forced) {
        char b[192];
        snprintf(b, sizeof b,
                 "\"message\":\"a group collective ran with %u of %u threads: the others wait elsewhere\","
                 "\"arrived\":%u,\"threads\":%u",
                 arrived, cnt, arrived, cnt);
        det::report("collective_divergence", det::Severity::error, rep->site, b);
    }
    {
        OpsHold hold(this);
        rep->fn(rep->ctx, gin.data(), gout.data(), gmask[0], cnt);
    }
    ++ctr.group_collectives;
    for (uint32_t j = lo; j < hi; j++) {
        Thread& t = threads[j];
        if (t.st != ST_GROUP || !((gmask[(j - lo) / 64] >> ((j - lo) % 64)) & 1)) continue;
        t.st = ST_READY;
        --sgs[t.sgi].blocked_other;
        --group_blocked;
        ready.push_back((uint16_t)j);
    }
    ++epoch;
}

static void group_range(const Worker* w, const Thread& t, uint32_t* lo, uint32_t* hi) {
    *lo = t.gfirst * kSimdWidth;
    *hi = std::min((t.gfirst + t.gn) * kSimdWidth, w->nthreads);
    if (*lo > *hi) *lo = *hi;
}

bool Worker::resolve_groups() {
    bool progress = false;
    for (uint32_t i = 0; i < started; i++) {
        Thread& t = threads[i];
        if (t.st != ST_GROUP) continue;
        uint32_t lo, hi;
        group_range(this, t, &lo, &hi);
        bool complete = true;
        for (uint32_t j = lo; j < hi && complete; j++) {
            const Thread& x = threads[j];
            if (x.st == ST_DONE) continue;
            if (!same_group_key(t, x)) complete = false;
        }
        if (!complete) continue;
        run_group(&t, lo, hi, false);
        progress = true;
    }
    return progress;
}

// ---------------------------------------------------------------------------
// When every unfinished thread is blocked and no SIMD-group is ready.
// ---------------------------------------------------------------------------
bool Worker::resolve_stuck() {
    bool queued = false;
    for (uint32_t s = 0; s < nsg_; s++) {
        if (sgs[s].blocked_simd && !sgs[s].queued) {
            sgs[s].queued = true;
            sg_ready.push_back((uint16_t)s);
            queued = true;
        }
    }
    if (queued) return true;
    if (group_blocked && resolve_groups()) return true;
    if (tgbar_blocked && tgbar_blocked + done == nthreads) {
        release_tgbar();
        return true;
    }
    if (group_blocked) {
        for (uint32_t i = 0; i < started; i++) {
            Thread& t = threads[i];
            if (t.st != ST_GROUP) continue;
            uint32_t lo, hi;
            group_range(this, t, &lo, &hi);
            run_group(&t, lo, hi, true);
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Yielding (atomics) and the watchdog
// ---------------------------------------------------------------------------
void Worker::yield(Thread* t) {
    t->st = ST_YIELD;
    ++ctr.yields;
    yielded.push_back((uint16_t)t->tid);
    switch_out(t);
}

bool Worker::pick_yielded(Thread** out) {
    if (yielded_head >= yielded.size()) return false;
    // Spin watchdog (DESIGN.md, "Atomics"): the threads of this threadgroup have done
    // nothing but atomics and yields for spin_limit consecutive yields. Any thread
    // starting, finishing, blocking or being released, and any threadgroup finishing
    // on another worker, counts as progress and restarts the count.
    uint32_t g = d->tgs_done.load(std::memory_order_relaxed);
    if (epoch != wd_epoch || g != wd_global) {
        wd_epoch = epoch;
        wd_global = g;
        wd_streak = 0;
    } else if (++wd_streak >= d->spin_limit) {
        char b[256];
        snprintf(b, sizeof b,
                 "\"message\":\"threads did nothing but atomics for %llu consecutive yields "
                 "(METALEMU_SPIN_LIMIT)\",\"spinning\":%zu,\"finished\":%u",
                 (unsigned long long)d->spin_limit, yielded.size() - yielded_head, done);
        rt::Site s{d->kernel->file ? d->kernel->file : "", d->kernel->line, 0};
        det::report("deadlock", det::Severity::error, s, b);
        tg_abort = true;
        return false;
    }
    uint16_t id = yielded[yielded_head++];
    if (yielded_head == yielded.size()) {
        yielded.clear();
        yielded_head = 0;
    }
    *out = &threads[id];
    return true;
}

// ---------------------------------------------------------------------------
// Threadgroup memory
// ---------------------------------------------------------------------------
void* Worker::alloc_tg(size_t size, size_t align, const char* name, const rt::Site& site,
                       bool is_param) {
    (void)is_param;
    if (size == 0) size = 1;
    if (align == 0 || (align & (align - 1)) != 0) align = 16;
    const size_t loff = (tg_logical + align - 1) / align * align;  // where it would sit without gaps: the limit counts this
    void* p;
    if (loff + size > kTgLimit) {
        char b[256];
        snprintf(b, sizeof b,
                 "\"message\":\"threadgroup memory over the %zu byte limit: %zu bytes requested "
                 "with %zu already in use\",\"requested\":%zu,\"used\":%zu,\"limit\":%zu,\"name\":",
                 kTgLimit, size, tg_logical, size, tg_logical, kTgLimit);
        det::report("tg_overflow", det::Severity::error, site, std::string(b) + json_str(name));
        // Keep the run going on storage outside the arena (detectors ignore it).
        void* m = nullptr;
        if (posix_memalign(&m, align < sizeof(void*) ? sizeof(void*) : align, size) != 0) fatal("out of memory");
        memset(m, 0xFF, size);
        overflow.push_back(m);
        p = m;
    } else {
        // A poisoned gap before every array but the first; the arena has room for kTgGapSpace bytes of them.
        size_t off = (arena_used + (arena_used ? kTgGap : 0) + align - 1) / align * align;
        if (off + size > kTgArena) off = (arena_used + align - 1) / align * align;
        p = arena + off;
        memset(arena + arena_used, 0xFF, off + size - arena_used);  // poison: a float read is NaN
        arena_used = off + size;
        tg_logical = loff + size;
        det::tg_region(p, size, name);
    }
    Alloc a;
    a.site = site;
    a.name = name ? name : "";
    a.size = size;
    a.ptr = p;
    allocs.push_back(a);
    return p;
}

// ---------------------------------------------------------------------------
// One threadgroup
// ---------------------------------------------------------------------------
void Worker::setup_tg(uint32_t linear) {
    tg_linear = linear;
    uint32_t nx = d->ntg[0], ny = d->ntg[1];
    tg_pos[0] = linear % nx;
    tg_pos[1] = (linear / nx) % ny;
    tg_pos[2] = linear / (nx * ny);
    tg_pos[3] = 0;
    uint32_t n = 1;
    for (int k = 0; k < 3; k++) {
        tg_origin[k] = tg_pos[k] * d->tg[k];
        tg_size[k] = d->by_threads ? std::min(d->tg[k], d->grid[k] - tg_origin[k]) : d->tg[k];
        n *= tg_size[k];
    }
    tg_size[3] = 0;
    nthreads = n;
    nsg_ = (n + kSimdWidth - 1) / kSimdWidth;
    nqg_ = (n + kQuadWidth - 1) / kQuadWidth;
    started = done = 0;
    cx = cy = cz = 0;
    tgbar_blocked = group_blocked = 0;
    ready.clear();
    ready_head = 0;
    yielded.clear();
    yielded_head = 0;
    sg_ready.clear();
    for (uint32_t i = 0; i < nsg_; i++) {
        SimdGroup& sg = sgs[i];
        sg.first = i * kSimdWidth;
        sg.width = std::min(kSimdWidth, n - sg.first);
        sg.finished = sg.blocked_simd = sg.blocked_other = 0;
        sg.queued = false;
    }
    arena_used = 0;
    tg_logical = 0;
    allocs.clear();
    for (void* p : overflow) free(p);
    overflow.clear();
    tg_abort = false;
    wd_epoch = epoch;
    wd_global = d->tgs_done.load(std::memory_order_relaxed);
    wd_streak = 0;
}

void Worker::abandon_tg() {
    // Threads that are blocked mid-kernel leave their stacks in an arbitrary
    // state: re-lay the initial frame so the fibers can be reused.
    for (uint32_t i = 0; i < started; i++) {
        Thread& t = threads[i];
        if (t.st != ST_DONE && t.fiber) {
            fiber::reset(t.fiber, &fiber_entry);
            idle.push_back(t.fiber);
            t.fiber = nullptr;
        }
    }
}

void Worker::run_tg(uint32_t linear) {
    setup_tg(linear);
    det::begin_threadgroup(linear, arena, kTgArena, kRedzone, nthreads);
    for (uint32_t i = 0; i <= kMaxTgParams; i++) tg_param_ptr[i] = nullptr;
    for (uint32_t i = 0; i < d->n_tg_params && i <= kMaxTgParams; i++) {
        uint32_t sz = d->tg_param_sizes[i];
        if (!sz) continue;
        char name[32];
        snprintf(name, sizeof name, "threadgroup(%u)", i);
        rt::Site site{"[[threadgroup]]", i, 0};
        tg_param_ptr[i] = alloc_tg(sz, 16, name, site, true);
    }
    for (;;) {
        if (tg_abort) break;
        if (!sg_ready.empty()) {
            uint16_t s = sg_ready.back();
            sg_ready.pop_back();
            resolve_sg(s);
            continue;
        }
        Thread* t = nullptr;
        if (has_ready()) {
            t = &threads[ready[ready_head++]];
            if (!has_ready()) {
                ready.clear();
                ready_head = 0;
            }
        } else if (started < nthreads) {
            t = start_thread();
        } else if (yielded_head < yielded.size()) {
            if (!pick_yielded(&t)) continue;  // watchdog set tg_abort
        } else if (done < nthreads) {
            if (!resolve_stuck()) {
                char b[192];
                snprintf(b, sizeof b,
                         "\"message\":\"every remaining thread is blocked and none can be released\","
                         "\"finished\":%u,\"at_barrier\":%u,\"in_group_collective\":%u",
                         done, tgbar_blocked, group_blocked);
                rt::Site s{d->kernel->file ? d->kernel->file : "", d->kernel->line, 0};
                for (uint32_t i = 0; i < started; i++)
                    if (threads[i].st == ST_TGBAR || threads[i].st == ST_GROUP) {
                        s = threads[i].site;
                        break;
                    }
                det::report("deadlock", det::Severity::error, s, b);
                tg_abort = true;
            }
            continue;
        } else {
            break;
        }
        run_thread(t);
    }
    if (tg_abort) {
        d->aborted.store(true, std::memory_order_relaxed);
        abandon_tg();
    }
    ctr.threads += started;
    ++ctr.threadgroups;
    ctr.simdgroups += nsg_;
    det::end_threadgroup();
}

// ---------------------------------------------------------------------------
// Dispatch loop and fault recovery
// ---------------------------------------------------------------------------
void Worker::loop_tgs() {
    for (;;) {
        if (d->aborted.load(std::memory_order_relaxed)) break;
        uint32_t first = d->next_tg.fetch_add(d->chunk, std::memory_order_relaxed);
        if (first >= d->total_tgs) break;
        uint32_t last = std::min(first + d->chunk, d->total_tgs);
        for (uint32_t i = first; i < last; i++) {
            run_tg(i);
            if (tg_abort || d->aborted.load(std::memory_order_relaxed)) break;
        }
        d->tgs_done.fetch_add(last - first, std::memory_order_relaxed);
    }
}

void Worker::land_fault() {
    in_kernel = false;
    d->aborted.store(true, std::memory_order_relaxed);
    if (fault_set) {
        char b[320];
        uintptr_t a = (uintptr_t)fault_addr;
        if (fault_sig == SIGFPE) {
            // Metal does not trap on integer division; the emulator's host does. Report where, and stop.
            const char* m = fault_cause == 1 ? "integer division by zero in kernel code (Metal does not trap; the result on the GPU is undefined)"
                          : fault_cause == 2 ? "integer division overflow (INT_MIN / -1) in kernel code (Metal does not trap; the result on the GPU is undefined)"
                                             : "integer division fault in kernel code: a division by zero or INT_MIN / -1 (Metal does not trap)";
            det::fault_at(a, std::string("\"message\":") + json_str(m) + ",\"signal\":" + std::to_string(fault_sig));
            fault_set = false;
        } else
        if (fault_stack) {
            snprintf(b, sizeof b,
                     "\"message\":\"stack overflow in a thread's fiber (%zu KiB stacks; raise "
                     "METALEMU_STACK_KB for deep recursion or big locals)\",\"address\":\"0x%llx\",\"signal\":%d",
                     stack_bytes / 1024, (unsigned long long)a, fault_sig);
        } else if (a < 4096) {
            snprintf(b, sizeof b,
                     "\"message\":\"null pointer dereference in kernel code (an unbound buffer?)\","
                     "\"address\":\"0x%llx\",\"signal\":%d",
                     (unsigned long long)a, fault_sig);
        } else {
            snprintf(b, sizeof b,
                     "\"message\":\"memory fault in kernel code\",\"address\":\"0x%llx\",\"signal\":%d",
                     (unsigned long long)a, fault_sig);
        }
        if (fault_set) {
            rt::Site s{d->kernel->file ? d->kernel->file : "", d->kernel->line, 0};
            det::report("fault", det::Severity::error, s, b);
        }
        fault_set = false;
    }
    abandon_tg();
    ctr.threads += started;
    ++ctr.threadgroups;
    ctr.simdgroups += nsg_;
    det::end_threadgroup();
}

void Worker::work(DispatchState& dd) {
    d = &dd;
    thunk = dd.kernel->thunk;
    bufs = dd.buffers;
    ctr = Counters();
    fault_set = false;
    ops_acc = dd.ops_thr;
    ops_n = dd.ops_n;
    ops_mask = dd.ops_score_mask;
    ops_have_best = false;
    ops_best = 0;
    if (ops_acc) ops_saved.assign((size_t)kMaxTgThreads * ops_n, 0);
    if (!thread_prepared) {
        det::prepare_thread();
        thread_prepared = true;
    }
    tl_worker = this;
    det::set_recovery(&jb);
    if (sigsetjmp(jb, 1) == 0) {
        loop_tgs();
    } else {
        land_fault();
    }
    det::set_recovery(nullptr);
    std::lock_guard<std::mutex> lk(dd.mu);
    dd.totals.add(ctr);
}

// ---------------------------------------------------------------------------
// SIGSEGV / SIGBUS. Stack overflow on a fiber's guard page, and any other fault
// while kernel code runs, abort the dispatch with a `fault` diagnostic. Faults
// the detectors classify (buffer redzones) reach their handler through the
// chain: it records the diagnostic and jumps to the recovery point.
// ---------------------------------------------------------------------------
namespace {
constexpr int kNumFaultSigs = 3;
const int kFaultSigs[kNumFaultSigs] = {SIGSEGV, SIGBUS, SIGFPE};
struct sigaction g_prev[kNumFaultSigs];
bool g_det_chain[kNumFaultSigs] = {false, false, false};
bool g_mine_installed[kNumFaultSigs] = {false, false, false};

int sig_index(int sig) { return sig == SIGSEGV ? 0 : (sig == SIGBUS ? 1 : 2); }

// Why did an x86 integer divide trap? 1: the divisor was zero, 2: the quotient overflowed
// (INT_MIN / -1), 0: unknown (a memory divisor, another architecture). Decodes [prefixes] [REX] F6|F7 /6|/7.
int fpe_cause(void* uc) {
#if defined(__x86_64__)
    ucontext_t* u = (ucontext_t*)uc;
    const uint8_t* ip = (const uint8_t*)u->uc_mcontext.gregs[REG_RIP];
    size_t i = 0;
    bool opsz16 = false;
    while (i < 4 && (ip[i] == 0x66 || ip[i] == 0x2E || ip[i] == 0x3E || ip[i] == 0xF2 || ip[i] == 0xF3)) {
        if (ip[i] == 0x66) opsz16 = true;
        i++;
    }
    int rex = 0;
    if ((ip[i] & 0xF0) == 0x40) rex = ip[i++];
    const uint8_t op = ip[i++];
    if (op != 0xF6 && op != 0xF7) return 0;
    const uint8_t modrm = ip[i++];
    const int reg = (modrm >> 3) & 7;
    if (reg != 6 && reg != 7) return 0;
    static const int map[16] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP, REG_RSI, REG_RDI,
                                REG_R8,  REG_R9,  REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15};
    auto gr = [&](int n) { return (uint64_t)u->uc_mcontext.gregs[map[n]]; };
    const unsigned bits = op == 0xF6 ? 8 : ((rex & 8) ? 64 : (opsz16 ? 16 : 32));
    const int mod = modrm >> 6;
    uint64_t v = 0;
    if (mod == 3) {
        v = gr((modrm & 7) | ((rex & 1) << 3));
    } else {  // a memory divisor: rebuild the effective address (the operand was already read, so it is mapped)
        int64_t addr = 0;
        bool riprel = false, has_base = true;
        int base = (modrm & 7) | ((rex & 1) << 3), index = -1, scale = 1;
        if ((modrm & 7) == 4) {
            const uint8_t sib = ip[i++];
            scale = 1 << (sib >> 6);
            const int idx = ((sib >> 3) & 7) | ((rex & 2) << 2);
            if (idx != 4) index = idx;
            base = (sib & 7) | ((rex & 1) << 3);
            if ((sib & 7) == 5 && mod == 0) has_base = false;
        } else if ((modrm & 7) == 5 && mod == 0) {
            riprel = true;
            has_base = false;
        }
        int64_t disp = 0;
        if (mod == 1) { disp = (int8_t)ip[i]; i += 1; }
        else if (mod == 2 || !has_base) { int32_t d32; memcpy(&d32, ip + i, 4); disp = d32; i += 4; }
        if (riprel) addr = (int64_t)(uintptr_t)(ip + i) + disp;
        else addr = (has_base ? (int64_t)gr(base) : 0) + (index >= 0 ? (int64_t)gr(index) * scale : 0) + disp;
        memcpy(&v, (const void*)(uintptr_t)addr, bits / 8);
    }
    if (bits < 64) v &= (1ull << bits) - 1;
    return v == 0 ? 1 : 2;
#else
    (void)uc;
    return 0;
#endif
}

void on_fault(int sig, siginfo_t* si, void* uc) {
    int i = sig_index(sig);
    Worker* w = tl_worker;
    if (w && w->in_kernel) {
        Thread* t = w->cur;
        bool stack = t && t->fiber && fiber::in_guard(t->fiber, si->si_addr);
        if (stack || !g_det_chain[i]) {
            if (sig == SIGFPE) w->fault_cause = fpe_cause(uc);
            w->fault_addr = si->si_addr;
            w->fault_sig = sig;
            w->fault_stack = stack;
            w->fault_set = true;
            siglongjmp(w->jb, 1);
        }
    }
    const struct sigaction& prev = g_prev[i];
    if (prev.sa_flags & SA_SIGINFO) {
        if (prev.sa_sigaction) {
            prev.sa_sigaction(sig, si, uc);
            return;
        }
    } else if (prev.sa_handler != SIG_DFL && prev.sa_handler != SIG_IGN) {
        prev.sa_handler(sig);
        return;
    }
    // No one else wants it: restore the default action and let the fault repeat.
    struct sigaction dfl;
    memset(&dfl, 0, sizeof dfl);
    dfl.sa_handler = SIG_DFL;
    sigaction(sig, &dfl, nullptr);
    g_mine_installed[i] = false;
}

bool handler_is_mine(const struct sigaction& sa) {
    return (sa.sa_flags & SA_SIGINFO) && sa.sa_sigaction == &on_fault;
}
}  // namespace

static struct sigaction g_before[kNumFaultSigs];

void fault_handlers_before() {
    for (int k = 0; k < kNumFaultSigs; k++) sigaction(kFaultSigs[k], nullptr, &g_before[k]);
}

void fault_handlers_after(uint32_t flags) {
    for (int k = 0; k < kNumFaultSigs; k++) {
        int sig = kFaultSigs[k];
        struct sigaction cur;
        sigaction(sig, nullptr, &cur);
        if ((flags & MSL_CHECK_BOUNDS) && sig != SIGFPE) {
            det::install_fault_handler();  // idempotent
            sigaction(sig, nullptr, &cur);
        }
        if (handler_is_mine(cur)) continue;
        bool changed = (cur.sa_flags & SA_SIGINFO) != (g_before[k].sa_flags & SA_SIGINFO) ||
                       cur.sa_sigaction != g_before[k].sa_sigaction;
        if (changed) g_det_chain[k] = true;  // the detectors installed it: chain to it
        g_prev[k] = cur;
        struct sigaction sa;
        memset(&sa, 0, sizeof sa);
        sa.sa_sigaction = &on_fault;
        sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
        sigemptyset(&sa.sa_mask);
        sigaction(sig, &sa, nullptr);
        g_mine_installed[k] = true;
    }
}

}  // namespace sched
}  // namespace msl

// ===========================================================================
// rt:: entry points called from kernel code
// ===========================================================================
namespace msl {
namespace rt {

using sched::kSimdWidth;
using sched::ST_GROUP;
using sched::ST_SGBAR;
using sched::ST_SIMD;
using sched::ST_TGBAR;
using sched::Thread;
using sched::tl_worker;
using sched::Worker;

void threadgroup_barrier(uint32_t flags, const Site& site) {
    Worker* w = tl_worker;
    Thread* t = w->cur;
    if (w->nthreads == 1) {
        det::on_threadgroup_barrier(flags);
        ++w->ctr.barriers;
        return;
    }
    t->site = site;
    t->flags = flags;
    t->st = ST_TGBAR;
    ++w->tgbar_blocked;
    ++w->epoch;
    ++w->sgs[t->sgi].blocked_other;
    // The last thread to arrive releases the others itself and keeps running.
    if (w->tgbar_blocked + w->done == w->nthreads) {
        sched::release_tgbar_impl(w, t);
        return;
    }
    w->check_sg(t->sgi);
    w->switch_out(t);
}

void simdgroup_barrier(uint32_t flags, const Site& site) {
    Worker* w = tl_worker;
    Thread* t = w->cur;
    sched::SimdGroup& sg = w->sgs[t->sgi];
    if (sg.width - sg.finished == 1) {
        det::on_simdgroup_barrier(t->sgi, flags);
        ++w->ctr.simdgroup_barriers;
        return;
    }
    t->site = site;
    t->flags = flags;
    t->fn = nullptr;
    t->st = ST_SGBAR;
    ++w->epoch;
    ++sg.blocked_simd;
    if (sg.finished + sg.blocked_simd + sg.blocked_other == sg.width) {
        if (sched::resolve_sg_impl(w, t->sgi, t)) return;
    }
    w->switch_out(t);
}

void simd_collective(const Site& site, const void* in, void* out, CollectiveFn fn, void* ctx) {
    Worker* w = tl_worker;
    Thread* t = w->cur;
    sched::SimdGroup& sg = w->sgs[t->sgi];
    if (sg.width - sg.finished == 1) {  // every other lane has returned: this lane is the active set
        const void* ins[kSimdWidth];
        void* outs[kSimdWidth];
        ins[t->lane] = in;
        outs[t->lane] = out;
        sched::OpsHold hold(w);
        fn(ctx, ins, outs, 1ull << t->lane, sg.width);
        ++w->ctr.simd_collectives;
        return;
    }
    t->site = site;
    t->in = in;
    t->out = out;
    t->fn = fn;
    t->ctx = ctx;
    t->st = ST_SIMD;
    ++w->epoch;
    ++sg.blocked_simd;
    // The last lane to arrive runs the collective itself.
    if (sg.finished + sg.blocked_simd + sg.blocked_other == sg.width) {
        if (sched::resolve_sg_impl(w, t->sgi, t)) return;
    }
    w->switch_out(t);
}

void group_collective(uint32_t first_simdgroup, uint32_t n_simdgroups, const Site& site,
                      const void* in, void* out, CollectiveFn fn, void* ctx) {
    Worker* w = tl_worker;
    Thread* t = w->cur;
    t->site = site;
    t->in = in;
    t->out = out;
    t->fn = fn;
    t->ctx = ctx;
    t->gfirst = first_simdgroup;
    t->gn = n_simdgroups;
    t->st = ST_GROUP;
    ++w->group_blocked;
    ++w->epoch;
    ++w->sgs[t->sgi].blocked_other;
    w->check_sg(t->sgi);
    w->switch_out(t);
}

const uint64_t* collective_mask() { return tl_worker->gmask.data(); }

static inline bool alloc_matches(const sched::Alloc& a, size_t size, const char* name, const Site& site) {
    return a.size == size && same_site(a.site, site) &&
           (a.name == name || strcmp(a.name, name ? name : "") == 0);
}

// Storage is keyed by (site, name, size): a template helper instantiated for two
// types has one source site but two allocations.
void* tg_alloc(size_t size, size_t align, const char* name, const Site& site) {
    Worker* w = tl_worker;
    Thread* t = w->cur;
    ++w->ctr.tg_alloc;
    size_t sz = size ? size : 1;
    size_t n = w->allocs.size();
    uint32_t c = t->cursor;
    if (c < n && alloc_matches(w->allocs[c], sz, name, site)) {  // threads call tg_alloc in the same order
        t->cursor = (uint16_t)(c + 1);
        return w->allocs[c].ptr;
    }
    for (size_t i = 0; i < n; i++) {
        if (alloc_matches(w->allocs[i], sz, name, site)) {
            t->cursor = (uint16_t)(i + 1);
            return w->allocs[i].ptr;
        }
    }
    void* p = w->alloc_tg(size, align, name, site, false);
    t->cursor = (uint16_t)w->allocs.size();
    return p;
}

void* tg_param(uint32_t index) {
    Worker* w = tl_worker;
    return index <= sched::kMaxTgParams ? w->tg_param_ptr[index] : nullptr;
}

void atomic_begin() { det::atomic_enter(); }
void atomic_hb_pre(const void* addr, uint32_t op, uint32_t order) { det::hb_pre(addr, op, order); }
void atomic_hb_post(const void* addr, uint32_t op, uint32_t order) { det::hb_post(addr, op, order); }

void atomic_end(const Site&) {
    Worker* w = tl_worker;
    ++w->ctr.atomics;
    det::atomic_exit();
    Thread* t = w->cur;
    // Let the other threads of the threadgroup run now and then, so a thread that
    // spins on an atomic can see another thread's store.
    if (++t->atomic_count >= 64) {
        t->atomic_count = 0;
        w->yield(t);
    }
}

void unsupported(const char* what, const Site& site) {
    det::report("unsupported", det::Severity::error, site,
                std::string("\"what\":") + sched::json_str(what));
    Worker* w = tl_worker;
    if (!w || !w->in_kernel) {
        fprintf(stderr, "metalemu: unsupported feature outside a dispatch: %s\n", what);
        abort();
    }
    w->tg_abort = true;
    w->d->aborted.store(true, std::memory_order_relaxed);
    for (;;) w->switch_out(w->cur);  // the scheduler abandons this fiber; it never resumes
}

// Extension (proposed for rt.h): a warning from a collective's body.
void collective_warn(const Site& site, const char* what) {
    det::report("collective_divergence", det::Severity::warning, site,
                std::string("\"message\":") + sched::json_str(what));
}

// Extension (proposed for rt.h): matmul2d reduced over elements past an operand's k extent
// (mpp.h, "Edges"). A warning: the result is what the M5 Max computes, but it is rarely intended.
void mpp_extent_warn(const Site& site, const char* what) {
    det::report("mpp_extent", det::Severity::warning, site, std::string("\"message\":") + sched::json_str(what));
}

}  // namespace rt
}  // namespace msl
