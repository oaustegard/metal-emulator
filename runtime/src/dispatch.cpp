// dispatch.cpp — kernel registry, the C ABI for the host, the worker pool.
#include <dlfcn.h>
#include <sched.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "scheduler.h"

using namespace msl;

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------
namespace {

struct Entry {
    rt::KernelDesc desc;
    uint64_t gen;
    std::string module;  // realpath of the .so that registered it ("" if unknown)
};

struct Registry {
    std::mutex mu;
    // key: module + '\n' + kernel name, so two builds of one source coexist
    std::unordered_map<std::string, Entry> kernels;
    uint64_t gen = 0;
};

Registry& registry() {
    static Registry* r = new Registry();  // never destroyed: modules register during static init
    return *r;
}

const char* kind_name(rt::ArgKind k) {
    switch (k) {
        case rt::ArgKind::buffer: return "buffer";
        case rt::ArgKind::builtin: return "builtin";
        case rt::ArgKind::threadgroup: return "threadgroup";
    }
    return "?";
}

}  // namespace

namespace msl {
namespace rt {

void register_kernel(const KernelDesc* desc) {
    if (!desc || !desc->name || !desc->thunk) return;
    Registry& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    std::string module;
    Dl_info di;
    if (dladdr(reinterpret_cast<void*>(desc->thunk), &di) && di.dli_fname) {
        char* rp = realpath(di.dli_fname, nullptr);
        module = rp ? rp : di.dli_fname;
        free(rp);
    }
    std::string key = module + '\n' + desc->name;
    auto it = r.kernels.find(key);
    if (it != r.kernels.end())  // the same module registering a name twice
        fprintf(stderr, "metalemu: kernel '%s' registered twice in %s (%s:%u, then %s:%u); the later one wins\n",
                desc->name, module.c_str(), it->second.desc.file ? it->second.desc.file : "?", it->second.desc.line,
                desc->file ? desc->file : "?", desc->line);
    r.kernels[key] = Entry{*desc, ++r.gen, module};
}

}  // namespace rt
}  // namespace msl

// ---------------------------------------------------------------------------
// Worker pool: nworkers-1 persistent threads plus the calling thread.
// ---------------------------------------------------------------------------
namespace {

struct Slot {
    std::mutex mu;
    std::condition_variable cv;
    sched::DispatchState* job = nullptr;
};

struct Pool {
    std::mutex run_mu;  // one dispatch at a time
    std::vector<Slot*> slots;
    std::mutex done_mu;
    std::condition_variable done_cv;
    unsigned pending = 0;

    void ensure(unsigned n);
};

Pool& pool() {
    static Pool* p = new Pool();
    return *p;
}

void slot_main(Pool* p, Slot* s) {
    sched::Worker* w = sched::worker_for_this_thread();
    for (;;) {
        sched::DispatchState* j;
        {
            std::unique_lock<std::mutex> lk(s->mu);
            s->cv.wait(lk, [&] { return s->job != nullptr; });
            j = s->job;
            s->job = nullptr;
        }
        w->work(*j);
        std::lock_guard<std::mutex> lk(p->done_mu);
        if (--p->pending == 0) p->done_cv.notify_one();
    }
}

void Pool::ensure(unsigned n) {
    while (slots.size() < n) {
        Slot* s = new Slot();
        slots.push_back(s);
        std::thread(slot_main, this, s).detach();
    }
}

}  // namespace

namespace msl {
namespace sched {

unsigned default_workers() {
    if (const char* e = getenv("METALEMU_WORKERS")) {
        long v = strtol(e, nullptr, 10);
        if (v >= 1 && v <= 1024) return (unsigned)v;
    }
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
        int n = CPU_COUNT(&set);
        if (n >= 1) return (unsigned)n;
    }
#endif
    unsigned n = std::thread::hardware_concurrency();
    return n ? n : 1;
}

void run_dispatch(DispatchState& d, unsigned nw) {
    if (nw <= 1) {
        worker_for_this_thread()->work(d);
        return;
    }
    Pool& p = pool();
    std::lock_guard<std::mutex> run(p.run_mu);
    p.ensure(nw - 1);
    {
        std::lock_guard<std::mutex> lk(p.done_mu);
        p.pending = nw - 1;
    }
    for (unsigned i = 0; i < nw - 1; i++) {
        Slot* s = p.slots[i];
        {
            std::lock_guard<std::mutex> lk(s->mu);
            s->job = &d;
        }
        s->cv.notify_one();
    }
    worker_for_this_thread()->work(d);
    std::unique_lock<std::mutex> lk(p.done_mu);
    p.done_cv.wait(lk, [&] { return p.pending == 0; });
}

}  // namespace sched
}  // namespace msl

// ---------------------------------------------------------------------------
// The C ABI
// ---------------------------------------------------------------------------
namespace {

// Fault-handler bookkeeping around det::begin_dispatch: see sched.cpp.
std::string fail_report(const char* kernel, const rt::KernelDesc& k, const msl_dispatch_desc* desc,
                        const std::string& message) {
    det::DispatchInfo info{};
    info.kernel = kernel;
    info.flags = desc->flags;
    for (int i = 0; i < 3; i++) {
        info.grid_tgs[i] = desc->grid[i];
        info.tg_size[i] = desc->threadgroup[i];
    }
    info.nbuffers = desc->nbuffers;
    info.buffers = desc->buffers;
    info.buffer_sizes = desc->buffer_sizes;
    det::begin_dispatch(info);
    rt::Site site{k.file ? k.file : "", k.line, 0};
    det::report("fault", det::Severity::error, site, "\"message\":" + sched::json_str(message.c_str()));
    det::end_dispatch(sched::Counters().json());
    return message;
}

}  // namespace

extern "C" {

static int dispatch_kernel(const rt::KernelDesc& k, const msl_dispatch_desc* desc);

// module_path == nullptr: the most recently registered kernel of that name in any module.
static int dispatch_lookup(const char* module_path, const char* kernel, const msl_dispatch_desc* desc) {
    if (!kernel || !desc) return 4;
    rt::KernelDesc k;
    {
        Registry& r = registry();
        std::lock_guard<std::mutex> lk(r.mu);
        const Entry* best = nullptr;
        if (module_path) {
            char* rp = realpath(module_path, nullptr);
            std::string m = rp ? rp : module_path;
            free(rp);
            auto it = r.kernels.find(m + '\n' + kernel);
            if (it != r.kernels.end()) best = &it->second;
        } else {
            for (auto& kv : r.kernels)
                if (kv.second.desc.name == std::string(kernel) && (!best || kv.second.gen > best->gen)) best = &kv.second;
        }
        if (!best) return 1;
        k = best->desc;
    }
    return dispatch_kernel(k, desc);
}

int msl_dispatch(const char* kernel, const msl_dispatch_desc* desc) { return dispatch_lookup(nullptr, kernel, desc); }
int msl_dispatch_in(const char* module_path, const char* kernel, const msl_dispatch_desc* desc) {
    return dispatch_lookup(module_path ? module_path : "", kernel, desc);
}

static int dispatch_kernel(const rt::KernelDesc& k, const msl_dispatch_desc* desc) {

    // ---- sizes ----
    uint64_t tgn = 1;
    for (int i = 0; i < 3; i++) {
        if (desc->grid[i] == 0 || desc->threadgroup[i] == 0) return 2;
        if (desc->threadgroup[i] > sched::kMaxTgThreads) return 3;
        tgn *= desc->threadgroup[i];
    }
    if (tgn > sched::kMaxTgThreads) return 3;

    sched::DispatchState d;
    d.kernel = &k;
    d.nbuffers = desc->nbuffers;
    if (desc->buffers)
        for (uint32_t i = 0; i < desc->nbuffers && i < 32; i++) d.padded[i] = desc->buffers[i];
    d.buffers = d.padded;
    d.buffer_sizes = desc->buffer_sizes;
    d.by_threads = desc->by_threads != 0;
    d.n_tg_params = desc->n_tg_params;
    d.tg_param_sizes = desc->tg_param_sizes;
    d.flags = desc->flags;
    uint64_t total = 1;
    for (int i = 0; i < 3; i++) {
        d.grid[i] = desc->grid[i];
        d.tg[i] = desc->threadgroup[i];
        uint64_t n = d.by_threads ? ((uint64_t)d.grid[i] + d.tg[i] - 1) / d.tg[i] : d.grid[i];
        uint64_t tpg = d.by_threads ? d.grid[i] : (uint64_t)d.grid[i] * d.tg[i];
        if (n > 0xFFFFFFFFull || tpg > 0xFFFFFFFFull) return 2;
        d.ntg[i] = (uint32_t)n;
        d.tpg[i] = (uint32_t)tpg;
        total *= n;
        if (total > 0xFFFFFFFFull) return 2;
    }
    d.total_tgs = (uint32_t)total;
    if (desc->ops_thread) {  // an ops=True module (rt.h): its accumulator is a plain global, so one worker
        if (!desc->ops_thread_max || desc->ops_classes == 0 || desc->ops_classes > sched::kMaxOpsClasses) return 2;
        d.ops_thr = desc->ops_thread;
        d.ops_thr_max = desc->ops_thread_max;
        d.ops_n = desc->ops_classes;
        d.ops_score_mask = desc->ops_score_mask;
        memset(d.ops_thr, 0, d.ops_n * sizeof(uint64_t));
        memset(d.ops_thr_max, 0, d.ops_n * sizeof(uint64_t));
    }

    // ---- every argument the kernel declares must be bound ----
    for (uint32_t i = 0; i < k.nargs; i++) {
        const rt::ArgDesc& a = k.args[i];
        char msg[256];
        if (a.kind == rt::ArgKind::buffer) {
            if (a.index >= desc->nbuffers || !desc->buffers || !desc->buffers[a.index]) {
                snprintf(msg, sizeof msg, "kernel '%s': buffer(%u) '%s' is not bound", k.name, a.index,
                         a.name ? a.name : "");
                fail_report(k.name, k, desc, msg);
                return 5;
            }
            if (!a.is_pointer && a.pointee_size && desc->buffer_sizes &&
                desc->buffer_sizes[a.index] < a.pointee_size) {
                snprintf(msg, sizeof msg,
                         "kernel '%s': buffer(%u) '%s' holds %llu bytes but the parameter is %u bytes", k.name,
                         a.index, a.name ? a.name : "", (unsigned long long)desc->buffer_sizes[a.index],
                         a.pointee_size);
                fail_report(k.name, k, desc, msg);
                return 6;
            }
        } else if (a.kind == rt::ArgKind::threadgroup) {
            if (a.index >= desc->n_tg_params || !desc->tg_param_sizes || !desc->tg_param_sizes[a.index]) {
                snprintf(msg, sizeof msg,
                         "kernel '%s': threadgroup(%u) '%s' has no length (pass threadgroup_memory={%u: nbytes})",
                         k.name, a.index, a.name ? a.name : "", a.index);
                fail_report(k.name, k, desc, msg);
                return 5;
            }
        }
    }

    // ---- workers ----
    unsigned nw = desc->workers ? desc->workers : sched::default_workers();
    if ((desc->flags & MSL_DETERMINISTIC) || getenv("METALEMU_DETERMINISTIC") || d.ops_thr) nw = 1;
    if (nw > d.total_tgs) nw = d.total_tgs;
    if (nw < 1) nw = 1;
    uint32_t chunk = d.total_tgs / (nw * 16);
    d.chunk = chunk < 1 ? 1 : (chunk > 64 ? 64 : chunk);
    if (const char* e = getenv("METALEMU_SPIN_LIMIT")) {
        long long v = strtoll(e, nullptr, 10);
        if (v > 0) d.spin_limit = (uint64_t)v;
    }

    // ---- run ----
    sched::fault_handlers_before();
    det::DispatchInfo info{};
    info.kernel = k.name;
    info.flags = desc->flags;
    for (int i = 0; i < 3; i++) {
        info.grid_tgs[i] = d.ntg[i];
        info.tg_size[i] = d.tg[i];
    }
    info.nbuffers = desc->nbuffers;
    info.buffers = desc->buffers;
    info.buffer_sizes = desc->buffer_sizes;
    det::begin_dispatch(info);
    sched::fault_handlers_after(desc->flags);
    sched::run_dispatch(d, nw);
    det::end_dispatch(d.totals.json());
    return 0;
}

const char* msl_last_report_json(void) { return det::last_report().c_str(); }

const char* msl_kernel_names_json(void) {
    static thread_local std::string out;
    Registry& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    // stable order: by registration
    std::vector<const std::pair<const std::string, Entry>*> v;
    for (auto& kv : r.kernels) v.push_back(&kv);
    std::sort(v.begin(), v.end(), [](auto* a, auto* b) { return a->second.gen < b->second.gen; });
    out = "[";
    bool first = true;
    for (auto* kv : v) {
        const rt::KernelDesc& k = kv->second.desc;
        if (!first) out += ",";
        first = false;
        char b[96];
        out += "{\"module\":" + sched::json_str(kv->second.module.c_str()) + ",\"name\":" + sched::json_str(k.name);
        snprintf(b, sizeof b, ",\"line\":%u,\"gen\":%llu,\"file\":", k.line, (unsigned long long)kv->second.gen);
        out += b + sched::json_str(k.file) + ",\"args\":[";
        for (uint32_t i = 0; i < k.nargs; i++) {
            const rt::ArgDesc& a = k.args[i];
            if (i) out += ",";
            out += "{\"name\":" + sched::json_str(a.name) + ",\"type\":" + sched::json_str(a.type) +
                   ",\"kind\":\"" + kind_name(a.kind) + "\"";
            snprintf(b, sizeof b, ",\"index\":%u,\"pointee_size\":%u,\"is_pointer\":%u,\"is_constant\":%u}", a.index,
                     a.pointee_size, (unsigned)a.is_pointer, (unsigned)a.is_constant);
            out += b;
        }
        out += "]}";
    }
    out += "]";
    return out.c_str();
}

}  // extern "C"
