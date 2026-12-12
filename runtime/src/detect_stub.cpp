// detect_stub.cpp — a minimal implementation of detect.h and detect_ext.h, used
// only until WP-D's detect.cpp exists (runtime_build.py compiles detect.cpp
// when it is present and this file otherwise).
//
// It detects nothing by itself. What it provides:
//   * every function of detect.h / detect_ext.h as a no-op, except
//   * det::report(): diagnostics raised by the scheduler (barrier_divergence,
//     collective_divergence, tg_overflow, deadlock, fault, unsupported) are
//     collected, deduplicated by (kind, site) with a count;
//   * det::end_dispatch(): builds the report JSON of DESIGN.md "Report schema"
//     with `kernel`, `ok`, `grid`, `threadgroup`, `diagnostics`, `counters`;
//   * det::last_report(), per OS thread;
//   * det::prepare_thread(): a sigaltstack for the calling thread, so the
//     scheduler's fault handler runs when a fiber overflows its stack;
//   * no-op __sanitizer_cov_* callbacks, so modules built in the `checked`
//     flavour load and run (without findings).
#include <signal.h>
#include <sys/mman.h>

#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "detect_ext.h"

namespace msl {
namespace det {

namespace {

struct Diag {
    std::string kind;
    Severity sev;
    std::string file;
    uint32_t line, column;
    std::string detail;
    uint64_t count;
};

struct State {
    std::mutex mu;
    std::string kernel;
    uint32_t grid[3] = {1, 1, 1};
    uint32_t tg[3] = {1, 1, 1};
    std::vector<Diag> diags;
};

State& state() {
    static State* s = new State();
    return *s;
}

thread_local std::string g_last = "{}";
thread_local sigjmp_buf* g_recovery = nullptr;

void escape(std::string& out, const std::string& s) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    snprintf(b, sizeof b, "\\u%04x", c);
                    out += b;
                } else {
                    out += (char)c;
                }
        }
    }
    out += '"';
}

}  // namespace

void register_buffer(void*, size_t, size_t) {}
void unregister_buffer(void*) {}

void begin_dispatch(const DispatchInfo& info) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.kernel = info.kernel ? info.kernel : "";
    for (int i = 0; i < 3; i++) {
        s.grid[i] = info.grid_tgs[i];
        s.tg[i] = info.tg_size[i];
    }
    s.diags.clear();
}

void end_dispatch(const std::string& counters_json) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    bool ok = true;
    for (const Diag& d : s.diags)
        if (d.sev == Severity::error) ok = false;
    std::string o = "{\"kernel\":";
    escape(o, s.kernel);
    o += ok ? ",\"ok\":true" : ",\"ok\":false";
    char b[128];
    snprintf(b, sizeof b, ",\"grid\":[%u,%u,%u],\"threadgroup\":[%u,%u,%u]", s.grid[0], s.grid[1], s.grid[2],
             s.tg[0], s.tg[1], s.tg[2]);
    o += b;
    o += ",\"diagnostics\":[";
    for (size_t i = 0; i < s.diags.size(); i++) {
        const Diag& d = s.diags[i];
        if (i) o += ",";
        o += "{\"kind\":";
        escape(o, d.kind);
        o += d.sev == Severity::error ? ",\"severity\":\"error\"" : ",\"severity\":\"warning\"";
        o += ",\"file\":";
        escape(o, d.file);
        snprintf(b, sizeof b, ",\"line\":%u,\"column\":%u,\"count\":%llu", d.line, d.column,
                 (unsigned long long)d.count);
        o += b;
        if (!d.detail.empty()) o += "," + d.detail;
        o += "}";
    }
    o += "],\"counters\":" + (counters_json.empty() ? std::string("{}") : counters_json) + "}";
    g_last = std::move(o);
}

const std::string& last_report() { return g_last; }

void begin_threadgroup(uint32_t, void*, size_t, size_t, uint32_t) {}
void end_threadgroup() {}
void tg_region(void*, size_t, const char*) {}
void set_current_thread(uint32_t, uint32_t, uint32_t) {}
void on_threadgroup_barrier(uint32_t) {}
void on_simdgroup_barrier(uint32_t, uint32_t) {}
void hb_pre(const void*, uint32_t, uint32_t) {}
void hb_post(const void*, uint32_t, uint32_t) {}
void atomic_enter() {}
void atomic_exit() {}

void report(const char* kind, Severity sev, const rt::Site& site, const std::string& detail) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    const char* file = site.file ? site.file : "";
    for (Diag& d : s.diags) {
        if (d.kind == kind && d.line == site.line && d.column == site.column && d.file == file) {
            d.count++;
            return;
        }
    }
    s.diags.push_back(Diag{kind, sev, file, site.line, site.column, detail, 1});
}

void set_recovery(sigjmp_buf* jb) { g_recovery = jb; }
void fault_at(uintptr_t, const std::string& detail) { report("fault", Severity::error, rt::Site{"", 0, 0}, detail); }
void install_fault_handler() {}

void prepare_thread() {
    static thread_local bool done = false;
    if (done) return;
    done = true;
    size_t size = 64 * 1024;
    void* m = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return;
    stack_t ss;
    ss.ss_sp = m;
    ss.ss_size = size;
    ss.ss_flags = 0;
    sigaltstack(&ss, nullptr);  // kept for the life of the thread
}

}  // namespace det
}  // namespace msl

// Coverage callbacks of the `checked` flavour: nothing to find without detectors.
extern "C" {
#define MSL_STUB_COV(n)                                  \
    void __sanitizer_cov_load##n(const void*) {}         \
    void __sanitizer_cov_store##n(void*) {}
MSL_STUB_COV(1)
MSL_STUB_COV(2)
MSL_STUB_COV(4)
MSL_STUB_COV(8)
MSL_STUB_COV(16)
#undef MSL_STUB_COV
void __msl_det_access(void*, uint64_t, uint32_t, void*) {}
void __msl_det_div(uint32_t, uint32_t, uint32_t) {}
void __sanitizer_cov_trace_pc_guard_init(uint32_t*, uint32_t*) {}
void __sanitizer_cov_trace_pc_guard(uint32_t*) {}
}
