// driver.cpp — a fake scheduler for the detector tests.
//
// It calls the detect.h API in the order the real scheduler (WP-C) would —
// register_buffer, begin_dispatch, begin_threadgroup, tg_region,
// set_current_thread per fiber switch, on_*_barrier, end_dispatch — and performs
// memory accesses through libdetkern.so, which is compiled with
// -fsanitize-coverage=func,trace-loads,trace-stores so the callbacks really fire.
//
// Usage: detect_driver <scenario>. Prints one JSON object on stdout:
//   {"scenario":..,"sites":{fn:addr},"bufs":{...},"maps":"..","report":{..}}
// The "bench" scenario prints {"bench":{...}} instead.
#include <dlfcn.h>
#include <setjmp.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "../../../runtime/src/detect_ext.h"

using namespace msl;
typedef float f4 __attribute__((ext_vector_type(4)));

extern "C" {
void st_f(float*, long, float);
void st_f2(float*, long, float);
void st_f3(float*, long, float);
float ld_f(const float*, long);
float ld_f2(const float*, long);
float ld_f3(const float*, long);
void st_h(uint16_t*, long, uint16_t);
void st_h2(uint16_t*, long, uint16_t);
uint16_t ld_h(const uint16_t*, long);
void st_b(uint8_t*, long, uint8_t);
uint8_t ld_b(const uint8_t*, long);
void st_q(uint64_t*, long, uint64_t);
uint64_t ld_q(const uint64_t*, long);
void st_x(f4*, long, f4);
f4 ld_x(const f4*, long);
f4 ld_xu(const char*, long);
void at_store(int*, int);
int at_load(int*);
uint32_t ld_u32_at(const char*, long);
uint32_t ld_u32_at2(const char*, long);
uint64_t bench_loads(const uint32_t*, uint64_t, uint64_t);
void bench_stores(uint32_t*, uint64_t, uint64_t);
uint64_t bench_loads_plain(const uint32_t*, uint64_t, uint64_t);
void bench_stores_plain(uint32_t*, uint64_t, uint64_t);
}

namespace {

// ---- an allocator like WP-C's: usable range, redzones, guard pages -----------
struct Buf {
    char* map = nullptr;
    size_t maplen = 0;
    char* base = nullptr;
    size_t size = 0;
    size_t rz = 0;
    char* guard_hi = nullptr;  // first inaccessible byte past the redzone
    char* guard_lo = nullptr;  // last inaccessible byte before the redzone
};

Buf alloc_buf(size_t size, size_t rz = 4096) {
    Buf b;
    const size_t gs = 4096;
    size_t acc = (rz + size + rz + 4095) & ~(size_t)4095;
    b.maplen = gs + acc + gs;
    b.map = (char*)mmap(nullptr, b.maplen, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    mprotect(b.map + gs, acc, PROT_READ | PROT_WRITE);
    b.base = b.map + gs + rz;
    b.size = size;
    b.rz = rz;
    b.guard_hi = b.map + gs + acc;
    b.guard_lo = b.map + gs - 1;
    return b;
}
void free_buf(Buf& b) {
    if (b.map) munmap(b.map, b.maplen);
    b = Buf();
}

// ---- JSON helpers -----------------------------------------------------------
std::string g_extra;  // extra top-level members, set by scenarios

std::string read_maps_for(const char* needle) {
    std::string out;
    FILE* f = fopen("/proc/self/maps", "r");
    if (!f) return out;
    char line[1024];
    while (fgets(line, sizeof line, f))
        if (strstr(line, needle)) out += line;
    fclose(f);
    return out;
}

std::string json_escape(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else o += c;
    }
    return o + "\"";
}

#define SITE(fn) first = false, out += std::string(out.size() > 1 ? "," : "") + "\"" #fn "\":" + std::to_string((uintptr_t)&fn)
std::string sites_json() {
    std::string out = "{";
    bool first = true;
    (void)first;
    SITE(st_f); SITE(st_f2); SITE(st_f3); SITE(ld_f); SITE(ld_f2); SITE(ld_f3);
    SITE(st_h); SITE(st_h2); SITE(ld_h); SITE(st_b); SITE(ld_b); SITE(st_q); SITE(ld_q);
    SITE(st_x); SITE(ld_x); SITE(ld_xu); SITE(at_store); SITE(at_load); SITE(ld_u32_at); SITE(ld_u32_at2);
    return out + "}";
}

void print_result(const char* scenario) {
    std::string r = det::last_report();
    printf("{\"scenario\":\"%s\",\"sites\":%s,\"maps\":%s,\"extra\":{%s},\"report\":%s}\n", scenario,
           sites_json().c_str(), json_escape(read_maps_for("libdetkern.so")).c_str(), g_extra.c_str(),
           r.empty() ? "null" : r.c_str());
    fflush(stdout);
}

// ---- a one-threadgroup-at-a-time fake scheduler -----------------------------
struct Disp {
    std::vector<void*> ptrs;
    std::vector<uint64_t> sizes;
    det::DispatchInfo info;
    Disp(const char* kernel, uint32_t flags, std::vector<Buf*> bufs, uint32_t ntgs = 1, uint32_t tgsize = 64) {
        for (Buf* b : bufs) {
            ptrs.push_back(b ? b->base : nullptr);
            sizes.push_back(b ? b->size : 0);
        }
        info.kernel = kernel;
        info.flags = flags;
        info.grid_tgs[0] = ntgs;
        info.grid_tgs[1] = info.grid_tgs[2] = 1;
        info.tg_size[0] = tgsize;
        info.tg_size[1] = info.tg_size[2] = 1;
        info.nbuffers = (uint32_t)ptrs.size();
        info.buffers = ptrs.data();
        info.buffer_sizes = sizes.data();
        det::begin_dispatch(info);
    }
};
void T(uint32_t tid) { det::set_current_thread(tid, tid / 32, tid % 32); }

void reg(Buf& b) { det::register_buffer(b.base, b.size, b.rz); }

constexpr uint32_t RACE = MSL_CHECK_BOUNDS | MSL_CHECK_RACES;  // races without the uninit warnings
constexpr uint32_t ALL = MSL_CHECK_BOUNDS | MSL_CHECK_RACES | MSL_CHECK_UNINIT;
constexpr uint32_t ALLT = ALL | MSL_TRACE_LINES;
const char* kCounters = "{\"threads\":64,\"threadgroups\":1,\"barriers\":0}";

// A threadgroup with a 1 KiB arena whose first 256 bytes are one allocation.
// Like the real scheduler, each thread keeps one arena for its lifetime.
struct TG {
    Buf arena;
    float* a;  // arena base
    TG(uint32_t tg = 0, uint32_t nthreads = 64, size_t alloc_bytes = 512) {
        static thread_local Buf mine = alloc_buf(1024);
        arena = mine;
        a = (float*)arena.base;
        det::begin_threadgroup(tg, arena.base, arena.size, arena.rz, nthreads);
        det::tg_region(arena.base, alloc_bytes, "tile");
    }
    ~TG() { det::end_threadgroup(); }
};

// ============================================================================
// Scenarios
// ============================================================================
void s_inbounds() {
    Buf b = alloc_buf(4096);
    reg(b);
    Disp d("inbounds", ALLT, {&b});
    {
        TG tg;
        for (uint32_t t = 0; t < 64; t++) {
            T(t);
            st_f((float*)b.base, t, 1.0f);
            (void)ld_f((float*)b.base, t);
            st_f2(tg.a, t, 2.0f);
            (void)ld_f2(tg.a, t);
        }
        det::on_threadgroup_barrier(rt::MEM_THREADGROUP);
        for (uint32_t t = 0; t < 64; t++) {
            T(t);
            (void)ld_f3(tg.a, (t + 1) % 64);  // neighbour's word, after a barrier
        }
    }
    det::end_dispatch(kCounters);
    print_result("inbounds");
}

void s_oob_over() {
    Buf other0 = alloc_buf(64), other1 = alloc_buf(64), b = alloc_buf(4096);
    reg(other0); reg(other1); reg(b);
    Disp d("oob_over", ALL, {&other0, &other1, &b});
    {
        TG tg;
        T(5);
        st_f((float*)b.base, 1024, 1.0f);       // one element past the end: offset 4096
        (void)ld_f((float*)b.base, 1027);       // 3 more: offset 4108
        st_f((float*)b.base, 1023, 1.0f);       // last element: fine
        (void)ld_f2((float*)b.base, 0);         // fine
    }
    det::end_dispatch(kCounters);
    print_result("oob_over");
}

void s_oob_under() {
    Buf b = alloc_buf(4096);
    reg(b);
    Disp d("oob_under", ALL, {&b});
    {
        TG tg;
        T(9);
        (void)ld_f((float*)b.base, -1);   // offset -4
        st_f2((float*)b.base, -3, 0.f);   // offset -12
        (void)ld_b((uint8_t*)b.base, -1); // offset -1: the byte before the buffer
        (void)ld_f2((float*)b.base, 0);
    }
    det::end_dispatch(kCounters);
    print_result("oob_under");
}

void s_oob_straddle() {  // a 4-byte access half in, half out of the end
    Buf b = alloc_buf(4094);
    reg(b);
    Disp d("oob_straddle", ALL, {&b});
    {
        TG tg;
        T(0);
        (void)ld_u32_at(b.base, 4092);   // bytes 4092..4095, buffer ends at 4094: oob
        (void)ld_u32_at2(b.base, 4091);  // bytes 4091..4094: one byte past the end
        (void)ld_u32_at(b.base, 4090);   // bytes 4090..4093: the last four bytes, fine
    }
    det::end_dispatch(kCounters);
    print_result("oob_straddle");
}

void s_oob_tg() {  // overflow of the arena, and an access in padding between allocations
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("oob_tg", ALL, {&b});
    {
        TG tg(0, 64, 512);  // allocation covers the first 512 of 1024 bytes
        T(3);
        st_f(tg.a, 127, 1.f);   // last word of the allocation: fine
        st_f2(tg.a, 256, 1.f);  // byte 1024: past the arena
        st_f3(tg.a, 128, 1.f);  // byte 512: inside the arena but outside any allocation
        (void)ld_f(tg.a, -2);   // underflow: offset -8
    }
    det::end_dispatch(kCounters);
    print_result("oob_tg");
}

// tid_a/tid_b perform access kinds on arena word 0; kinds: 'w' write, 'r' read.
void tg_pair(const char* name, uint32_t ta, char ka, uint32_t tb, char kb, bool barrier_between = false,
             uint32_t barrier_flags = rt::MEM_THREADGROUP) {
    Buf b = alloc_buf(64);
    reg(b);
    Disp d(name, RACE, {&b});
    {
        TG tg;
        T(ta);
        if (ka == 'w') st_f(tg.a, 0, 1.f); else (void)ld_f(tg.a, 0);
        if (barrier_between) det::on_threadgroup_barrier(barrier_flags);
        T(tb);
        if (kb == 'w') st_f2(tg.a, 0, 2.f); else (void)ld_f2(tg.a, 0);
    }
    det::end_dispatch(kCounters);
    print_result(name);
}

void s_raw_cross() { tg_pair("raw_cross", 0, 'w', 40, 'r'); }
void s_war_cross() { tg_pair("war_cross", 40, 'r', 0, 'w'); }
void s_waw_cross() { tg_pair("waw_cross", 0, 'w', 40, 'w'); }
void s_raw_lockstep() { tg_pair("raw_lockstep", 0, 'w', 1, 'r'); }
void s_war_lockstep() { tg_pair("war_lockstep", 1, 'r', 0, 'w'); }
void s_waw_lockstep() { tg_pair("waw_lockstep", 0, 'w', 1, 'w'); }
void s_barrier_removes() { tg_pair("barrier_removes", 0, 'w', 40, 'r', true); }
void s_barrier_wrong_flags() {  // a device-only barrier does not order threadgroup memory
    tg_pair("barrier_wrong_flags", 0, 'w', 40, 'r', true, rt::MEM_DEVICE);
}
void s_same_thread() { tg_pair("same_thread", 7, 'w', 7, 'r'); }
void s_read_read() { tg_pair("read_read", 0, 'r', 40, 'r'); }

void s_simd_barrier() {
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("simd_barrier", RACE, {&b});
    {
        TG tg;
        T(0);
        st_f(tg.a, 0, 1.f);  // lane 0 of SIMD-group 0 writes word 0
        det::on_simdgroup_barrier(0, rt::MEM_THREADGROUP);
        T(1);
        (void)ld_f(tg.a, 0);  // lane 1 of the same SIMD-group: ordered
        T(40);
        (void)ld_f2(tg.a, 0);  // SIMD-group 1: not ordered by SIMD-group 0's barrier
        // A simdgroup barrier of the reader's own group does not help either.
        det::on_simdgroup_barrier(1, rt::MEM_THREADGROUP);
        T(41);
        (void)ld_f3(tg.a, 0);  // SIMD-group 1 again: still unordered w.r.t. the write
    }
    det::end_dispatch(kCounters);
    print_result("simd_barrier");
}

void s_simd_barrier_war() {  // readers, simd barrier, writer in the same group: ordered; other group: not
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("simd_barrier_war", RACE, {&b});
    {
        TG tg;
        T(2);
        (void)ld_f(tg.a, 0);
        T(3);
        (void)ld_f(tg.a, 0);
        det::on_simdgroup_barrier(0, rt::MEM_THREADGROUP);
        T(0);
        st_f(tg.a, 0, 1.f);  // same group, after the barrier: fine
        T(33);
        st_f2(tg.a, 0, 1.f);  // group 1: races with the readers of group 0 (and the writer)
    }
    det::end_dispatch(kCounters);
    print_result("simd_barrier_war");
}

void s_subword() {  // half and byte arrays: adjacent threads own adjacent bytes
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("subword", RACE, {&b});
    {
        TG tg;
        uint16_t* h = (uint16_t*)tg.arena.base;
        uint8_t* c = (uint8_t*)tg.arena.base + 256;
        for (uint32_t t = 0; t < 64; t++) {  // each thread writes then reads its own element
            T(t);
            st_h(h, t, (uint16_t)t);
            (void)ld_h(h, t);
            st_b(c, t, (uint8_t)t);
            (void)ld_b(c, t);
        }
        // Reading another thread's element without a barrier is a race.
        T(40);
        (void)ld_h(h, 0);   // thread 0 (SIMD-group 0) wrote h[0]: cross-simdgroup RAW
        T(41);
        (void)ld_h(h, 62);  // thread 62 (SIMD-group 1, like 41) wrote h[62]: lockstep RAW
    }
    det::end_dispatch(kCounters);
    print_result("subword");
}

void s_subword_clean() {  // disjoint halves of a word, then a barrier-ordered neighbour read
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("subword_clean", RACE, {&b});
    {
        TG tg;
        uint16_t* h = (uint16_t*)tg.arena.base;
        for (uint32_t t = 0; t < 64; t++) {
            T(t);
            st_h(h, t, (uint16_t)t);
            (void)ld_h(h, t);
        }
        det::on_threadgroup_barrier(rt::MEM_THREADGROUP);
        for (uint32_t t = 0; t < 64; t++) {
            T(t);
            (void)ld_h(h, t ^ 1);  // the other half of the same word, written before the barrier
        }
        det::on_threadgroup_barrier(rt::MEM_THREADGROUP);
        for (uint32_t t = 0; t < 64; t++) {
            T(t);
            st_h2(h, t, 0);  // overwrite own element: the neighbour's read is before the barrier
        }
    }
    det::end_dispatch(kCounters);
    print_result("subword_clean");
}

void s_subword_race() {  // two threads write the same half
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("subword_race", RACE, {&b});
    {
        TG tg;
        uint16_t* h = (uint16_t*)tg.arena.base;
        T(0);
        st_h(h, 0, 1);
        T(1);
        st_h(h, 1, 1);  // neighbour half: fine
        T(40);
        st_h2(h, 0, 2);  // same half as thread 0, other SIMD-group: WAW
    }
    det::end_dispatch(kCounters);
    print_result("subword_race");
}

void s_wide() {  // 8- and 16-byte accesses span words
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("wide", RACE, {&b});
    {
        TG tg;
        T(0);
        st_x((f4*)tg.a, 0, f4{1, 2, 3, 4});  // words 0..3
        T(40);
        (void)ld_f(tg.a, 3);                 // word 3: RAW
        T(1);
        st_q((uint64_t*)tg.a, 4, 7);         // bytes 32..39: words 8,9
        T(41);
        (void)ld_x((const f4*)tg.a, 2);      // words 8..11: RAW through word 8/9
    }
    det::end_dispatch(kCounters);
    print_result("wide");
}

void s_dev_race() {
    Buf b = alloc_buf(4096);
    reg(b);
    Disp d("dev_race", RACE, {&b}, 4);
    float* p = (float*)b.base;
    {   // tg 0 writes p[0]; tg 1 reads it: different threadgroups are never ordered
        TG tg(0);
        T(0);
        st_f(p, 0, 1.f);
        det::on_threadgroup_barrier(rt::MEM_DEVICE | rt::MEM_THREADGROUP);
    }
    {
        TG tg(1);
        T(0);
        (void)ld_f(p, 0);
    }
    {   // within one threadgroup: a device barrier orders, a threadgroup-only barrier does not
        TG tg(2);
        T(0);
        st_f2(p, 10, 1.f);
        T(33);
        (void)ld_f2(p, 10);  // no barrier: race (cross-simdgroup)
        det::on_threadgroup_barrier(rt::MEM_THREADGROUP);
        T(0);
        st_f3(p, 11, 1.f);
        det::on_threadgroup_barrier(rt::MEM_THREADGROUP);  // wrong space
        T(33);
        (void)ld_f3(p, 11);  // still a race
    }
    {
        TG tg(3);
        T(0);
        st_f(p, 20, 1.f);
        det::on_threadgroup_barrier(rt::MEM_DEVICE);
        T(33);
        (void)ld_f(p, 20);  // ordered by the device barrier: no race
        T(5);
        (void)ld_f(p, 20);
    }
    det::end_dispatch(kCounters);
    print_result("dev_race");
}

void s_dev_lockstep_and_ww() {
    Buf b = alloc_buf(4096);
    reg(b);
    Disp d("dev_lockstep", RACE, {&b}, 2);
    float* p = (float*)b.base;
    {
        TG tg(0);
        T(0);
        st_f(p, 0, 1.f);
        T(1);
        st_f(p, 0, 1.f);  // same SIMD-group, same word, same site: lockstep WAW (warning)
        T(40);
        st_f2(p, 0, 1.f);  // other SIMD-group: cross-simdgroup WAW
    }
    {
        TG tg(1);
        T(0);
        st_f3(p, 0, 1.f);  // other threadgroup: cross-threadgroup WAW
    }
    det::end_dispatch(kCounters);
    print_result("dev_lockstep");
}

void s_dev_subword() {  // two threadgroups write disjoint halves of the same words: no race;
                        // then one writes a half the other wrote: race
    Buf b = alloc_buf(4096);
    reg(b);
    Disp d("dev_subword", RACE, {&b}, 3);
    uint16_t* h = (uint16_t*)b.base;
    {
        TG tg(0);
        for (uint32_t t = 0; t < 32; t++) { T(t); st_h(h, 2 * t, 1); }  // even halves
    }
    {
        TG tg(1);
        for (uint32_t t = 0; t < 32; t++) { T(t); st_h2(h, 2 * t + 1, 1); }  // odd halves
    }
    {
        TG tg(2);
        T(0);
        st_h2(h, 6, 2);  // even half 6 was written by tg 0
    }
    det::end_dispatch(kCounters);
    print_result("dev_subword");
}

void s_atomics() {
    Buf b = alloc_buf(4096);
    reg(b);
    Disp d("atomics", ALLT, {&b});
    int* p = (int*)b.base;
    {
        TG tg;
        int* a = (int*)tg.arena.base;
        T(0);
        det::atomic_enter();
        at_store(p, 1);
        at_store(a, 0);
        at_store(p + 1024, 3);  // one element past the end: still an oob
        det::atomic_exit();
        T(40);
        det::atomic_enter();
        det::atomic_enter();  // nesting
        (void)at_load(p);
        at_store(p, 2);
        (void)at_load(a);
        det::atomic_exit();
        (void)at_load(p);  // depth still 1
        det::atomic_exit();
        T(41);
        (void)at_load(a);  // depth 0 again: read of a word only atomics wrote: not uninit, not a race
    }
    det::end_dispatch(kCounters);
    print_result("atomics");
}

void s_uninit() {
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("uninit", ALL, {&b});
    {
        TG tg;
        T(0);
        (void)ld_f(tg.a, 5);    // never written
        st_f(tg.a, 6, 1.f);
        T(0);
        (void)ld_f2(tg.a, 6);   // written: fine
        st_h((uint16_t*)tg.a, 14, 1);  // bytes 28..29 of word 7
        (void)ld_f3(tg.a, 7);   // 4-byte read of a half-written word: uninit
        (void)ld_b((uint8_t*)tg.a, 28);  // the written byte: fine
    }
    {   // a new threadgroup starts uninitialised again
        TG tg(1);
        T(0);
        (void)ld_f(tg.a, 6);
    }
    det::end_dispatch(kCounters);
    print_result("uninit");
}

void s_lines() {
    Buf b = alloc_buf(8192), c = alloc_buf(1024);
    reg(b); reg(c);
    Disp d("lines", ALLT, {&b, &c});
    {
        TG tg;
        for (uint32_t t = 0; t < 32; t++) {  // 4-byte reads at stride 128: 32 distinct lines
            T(t);
            (void)ld_f((float*)b.base, t * 32);
        }
        for (uint32_t t = 0; t < 32; t++) {  // 4-byte writes at stride 32 from byte 4096: 8 lines
            T(t);
            st_f2((float*)b.base, 4096 / 4 + t * 8, 1.f);
        }
        for (uint32_t t = 0; t < 32; t++) {  // the same line read repeatedly: 1 line, 32*4 bytes
            T(t);
            (void)ld_f((float*)c.base, t);
        }
        T(0);
        (void)ld_x((const f4*)c.base, 7);  // bytes 112..127: line 0 (already counted)
        (void)ld_xu(c.base, 120);  // bytes 120..135: lines 0 and 1
        T(1);
        st_f3(tg.a, 0, 1.f);     // threadgroup traffic: 8 bytes written, 4 + 8 read
        st_f3(tg.a, 1, 1.f);
        (void)ld_f3(tg.a, 0);
        (void)ld_q((const uint64_t*)tg.a, 0);
    }
    det::end_dispatch(kCounters);
    print_result("lines");
}

void s_dedup() {
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("dedup", RACE, {&b});
    {
        TG tg;
        for (int i = 0; i < 100; i++) { T(0); st_f(tg.a, i, 1.f); }
        for (int i = 0; i < 100; i++) { T(40); (void)ld_f(tg.a, i); }  // 100 RAW at one site pair
        for (int i = 0; i < 100; i++) { T(41); (void)ld_f2(tg.a, i); }  // 100 RAW at another
        for (int i = 0; i < 5; i++) { T(2); (void)ld_f3((float*)b.base, 16 + i); }  // 64..: the redzone, 5 times
    }
    det::end_dispatch(kCounters);
    print_result("dedup");
}

void s_multi_worker() {
    // 4 worker threads, 8 threadgroups each. Every tg writes its own 64-word slice of
    // buffer 0 (clean), and reads word 0; tg 31 also writes word 0 (a device race).
    Buf b = alloc_buf(32 * 64 * 4 + 64);
    reg(b);
    Disp d("multi_worker", RACE | MSL_TRACE_LINES, {&b}, 32, 64);
    float* p = (float*)b.base;
    std::vector<std::thread> ws;
    for (int w = 0; w < 4; w++) {
        ws.emplace_back([&, w] {
            for (int k = 0; k < 8; k++) {
                uint32_t tgi = w * 8 + k;
                TG tg(tgi);
                for (uint32_t t = 0; t < 64; t++) {
                    T(t);
                    st_f(p, 16 + tgi * 64 + t, 1.f);
                    (void)ld_f2(p, 0);
                    st_f2(tg.a, t, 1.f);
                    (void)ld_f3(tg.a, t);
                }
                if (tgi == 31) {
                    T(0);
                    st_f3(p, 0, 2.f);
                }
            }
        });
    }
    for (auto& t : ws) t.join();
    det::end_dispatch("{\"threads\":2048,\"threadgroups\":32}");
    print_result("multi_worker");
}

void s_report_api() {
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("report_api", ALL, {&b});
    {
        TG tg;
        T(3);
        rt::Site s1{"k.metal", 42, 5}, s2{"k.metal", 57, 9};
        det::report("barrier_divergence", det::Severity::error, s1, "\"sites\":[{\"file\":\"k.metal\",\"line\":42},{\"file\":\"k.metal\",\"line\":50}]");
        T(4);
        det::report("barrier_divergence", det::Severity::error, s1, "\"sites\":[{\"file\":\"other\",\"line\":1}]");
        det::report("barrier_divergence", det::Severity::error, s2, "");
        det::report("collective_divergence", det::Severity::warning, s1, "\"lanes\":[1,2]");
        det::report("my \"odd\" kind", det::Severity::warning, rt::Site{"we\\ird\"file.metal", 1, 1}, "");
    }
    det::end_dispatch("{\"threads\":64,\"barriers\":3,\"simd_collectives\":0}");
    print_result("report_api");
}

void s_report_api_warning_only() {
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("report_warn", ALL, {&b});
    {
        TG tg;
        det::report("collective_divergence", det::Severity::warning, rt::Site{"k.metal", 9, 1}, "");
    }
    det::end_dispatch("{}");
    print_result("report_warn");
}

void s_bad_counters() {
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("bad_counters", ALL, {&b});
    det::end_dispatch("not json");
    print_result("bad_counters");
}

void s_inactive() {  // accesses outside a dispatch, and with no checks: nothing happens
    Buf b = alloc_buf(64);
    reg(b);
    st_f((float*)b.base, 1000, 1.f);  // outside any dispatch: no diagnostic, no crash
    {
        Disp d("inactive", 0, {&b});
        TG tg;
        T(0);
        st_f((float*)b.base, 16, 1.f);  // flags 0: not looked at
        T(40);
        (void)ld_f2(tg.a, 0);
    }
    det::end_dispatch(kCounters);
    print_result("inactive");
}

void s_ambiguous_pages() {  // two buffers with small redzones sharing one page
    Buf page = alloc_buf(8192, 4096);
    char* P = page.base;  // page aligned
    // A: [P+64 .. P+320), redzone 64 each side; B: [P+448 .. P+704)
    det::register_buffer(P + 64, 256, 64);
    det::register_buffer(P + 448, 256, 64);
    std::vector<void*> ptrs = {P + 64, P + 448};
    std::vector<uint64_t> sizes = {256, 256};
    det::DispatchInfo info{"ambiguous", ALL, {1, 1, 1}, {1, 1, 1}, 2, ptrs.data(), sizes.data()};
    det::begin_dispatch(info);
    {
        TG tg;
        T(0);
        st_f((float*)(P + 64), 63, 1.f);    // last element of A: fine
        st_f2((float*)(P + 64), 64, 1.f);   // one past A: offset 256, buffer 0
        (void)ld_f((float*)(P + 448), -1);  // before B: offset -4, buffer 1
        (void)ld_f2((float*)(P + 448), 0);  // B[0]: fine
        (void)ld_f3((float*)(P + 448), 64); // one past B: offset 256, buffer 1
    }
    det::end_dispatch(kCounters);
    print_result("ambiguous");
    det::unregister_buffer(P + 64);
    det::unregister_buffer(P + 448);
}

void s_sub_buffer() {  // a buffer index bound at an offset into a registered buffer
    Buf b = alloc_buf(4096);
    reg(b);
    std::vector<void*> ptrs = {b.base + 1024};
    std::vector<uint64_t> sizes = {3072};
    det::DispatchInfo info{"sub_buffer", ALLT, {1, 1, 1}, {1, 1, 1}, 1, ptrs.data(), sizes.data()};
    det::begin_dispatch(info);
    {
        TG tg;
        T(0);
        st_f((float*)(b.base + 1024), 0, 1.f);
        st_f2((float*)(b.base + 1024), 768, 1.f);  // one past the end of the registered buffer
        (void)ld_f((float*)(b.base + 1024), -257); // before the registered buffer: offset -1028-4? see test
    }
    det::end_dispatch(kCounters);
    print_result("sub_buffer");
}

void s_reuse() {  // two dispatches in a row: no state leaks from the first into the second
    Buf b = alloc_buf(4096);
    reg(b);
    {
        Disp d("first", ALLT, {&b});
        TG tg;
        T(0);
        st_f((float*)b.base, 1024, 1.f);  // oob
        st_f2(tg.a, 0, 1.f);
        T(40);
        (void)ld_f2(tg.a, 0);  // race
        det::end_threadgroup();
        det::end_dispatch(kCounters);
    }
    std::string first = det::last_report();
    {
        Disp d("second", ALLT, {&b});
        TG tg;
        T(0);
        st_f((float*)b.base, 0, 1.f);
        det::end_threadgroup();
        det::end_dispatch(kCounters);
    }
    g_extra = "\"first\":" + first;
    print_result("reuse");
}

void s_cap() {  // a tiny shadow cap: race tracking for a big buffer is skipped with a warning
    setenv("MSL_RACE_SHADOW_MB", "1", 1);
    Buf b = alloc_buf(2u << 20);
    reg(b);
    Disp d("cap", RACE, {&b});
    {
        TG tg;
        T(0);
        st_f((float*)b.base, 0, 1.f);
        T(40);
        (void)ld_f2((float*)b.base, 0);  // would be a race, but there is no shadow
    }
    det::end_dispatch(kCounters);
    print_result("cap");
}

// ---- guard pages -------------------------------------------------------------
sigjmp_buf g_jb;
void s_fault_recover() {
    Buf other = alloc_buf(64), b = alloc_buf(4096);
    reg(other); reg(b);
    Disp d("fault_recover", ALL, {&other, &b});
    TG tg;
    T(11);
    if (sigsetjmp(g_jb, 1) == 0) {
        det::set_recovery(&g_jb);
        // first byte of the guard page after the redzone
        long idx = (long)((b.guard_hi - b.base) / 4);
        st_f((float*)b.base, idx, 1.f);
        fprintf(stderr, "driver: store past the guard page returned?!\n");
        det::set_recovery(nullptr);
    } else {
        g_extra = "\"recovered\":true";
    }
    det::set_recovery(nullptr);
    det::end_threadgroup();
    det::end_dispatch(kCounters);
    print_result("fault_recover");
}
void s_fault_recover_under() {
    Buf b = alloc_buf(4096);
    reg(b);
    Disp d("fault_under", ALL, {&b});
    TG tg;
    T(2);
    if (sigsetjmp(g_jb, 1) == 0) {
        det::set_recovery(&g_jb);
        (void)ld_f((float*)b.base, -(long)(b.rz / 4) - 1);  // 4 bytes below the redzone: in the guard page
    } else {
        g_extra = "\"recovered\":true";
    }
    det::set_recovery(nullptr);
    det::end_threadgroup();
    det::end_dispatch(kCounters);
    print_result("fault_recover_under");
}
void s_fault_unknown() {  // a wild pointer: recovery still works but the diagnostic is a plain fault
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("fault_unknown", ALL, {&b});
    TG tg;
    T(0);
    // The guard of an unrelated mapping is not "ours": no recovery, the process dies.
    st_f((float*)8, 0, 1.f);
    det::end_dispatch(kCounters);
    print_result("fault_unknown");
}
void s_fault_death() {  // no recovery point: stderr gets a clear line and the process dies of SIGSEGV
    Buf b = alloc_buf(4096);
    reg(b);
    Disp d("fault_death", ALL, {&b, &b});
    TG tg;
    T(7);
    st_f((float*)b.base, (long)((b.guard_hi - b.base) / 4), 1.f);
    printf("survived\n");
}
void s_fault_arena() {
    Buf b = alloc_buf(64);
    reg(b);
    Disp d("fault_arena", ALL, {&b});
    TG tg;
    T(1);
    if (sigsetjmp(g_jb, 1) == 0) {
        det::set_recovery(&g_jb);
        st_f(tg.a, (long)((tg.arena.guard_hi - tg.arena.base) / 4), 1.f);
    } else {
        g_extra = "\"recovered\":true";
    }
    det::set_recovery(nullptr);
    det::end_threadgroup();
    det::end_dispatch(kCounters);
    print_result("fault_arena");
}

// ---- overhead -----------------------------------------------------------------
double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
template <class F>
double best_ns(F f, uint64_t n, int reps = 5) {
    double best = 1e30;
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        f();
        double t1 = now_s();
        best = std::min(best, (t1 - t0) * 1e9 / (double)n);
    }
    return best;
}

void s_bench() {
    const uint64_t N = 20'000'000;
    const uint64_t words = 4096;  // 16 KiB working set: fits L1
    Buf b = alloc_buf(words * 4);
    Buf heap = alloc_buf(words * 4);  // never registered: an out-of-region access
    reg(b);
    volatile uint64_t sink = 0;
    std::string out = "{";
    auto add = [&](const char* name, double ns, double base) {
        char buf[256];
        snprintf(buf, sizeof buf, "%s\"%s\":{\"ns_per_access\":%.3f,\"baseline_ns\":%.3f,\"overhead_ns\":%.3f}",
                 out.size() > 1 ? "," : "", name, ns, base, ns - base);
        out += buf;
    };
    uint32_t* inreg = (uint32_t*)b.base;
    uint32_t* outreg = (uint32_t*)heap.base;
    auto run_load = [&](uint32_t* p) { sink += bench_loads(p, N, words - 1); };
    auto run_load_plain = [&](uint32_t* p) { sink += bench_loads_plain(p, N, words - 1); };
    auto run_store = [&](uint32_t* p) { bench_stores(p, N, words - 1); };

    double base_ld = best_ns([&] { run_load_plain(inreg); }, N);
    double base_st = best_ns([&] { bench_stores_plain(inreg, N, words - 1); }, N);

    // No dispatch running.
    add("load_no_dispatch", best_ns([&] { run_load(outreg); }, N), base_ld);
    // Dispatch running, address outside every region (stack/heap/globals look like this).
    {
        Disp d("bench", ALL, {&b});
        add("load_out_of_region", best_ns([&] { run_load(outreg); }, N), base_ld);
        add("store_out_of_region", best_ns([&] { run_store(outreg); }, N), base_st);
        det::end_dispatch("{}");
    }
    struct Cfg { const char* name; uint32_t flags; };
    for (Cfg c : {Cfg{"bounds_only", MSL_CHECK_BOUNDS}, Cfg{"trace_lines", MSL_CHECK_BOUNDS | MSL_TRACE_LINES},
                  Cfg{"races", MSL_CHECK_BOUNDS | MSL_CHECK_RACES}, Cfg{"all", ALLT}}) {
        Disp d("bench", c.flags, {&b});
        TG tg;
        T(0);
        std::string n = std::string("device_load_in_region_") + c.name;
        add(n.c_str(), best_ns([&] { run_load(inreg); }, N, 3), base_ld);
        n = std::string("device_store_in_region_") + c.name;
        add(n.c_str(), best_ns([&] { run_store(inreg); }, N, 3), base_st);
        det::end_threadgroup();
        det::end_dispatch("{}");
    }
    for (Cfg c : {Cfg{"bounds_only", MSL_CHECK_BOUNDS}, Cfg{"all", ALLT}}) {
        Disp d("bench", c.flags, {&b});
        Buf arena = alloc_buf(words * 4);
        det::begin_threadgroup(0, arena.base, arena.size, arena.rz, 64);
        det::tg_region(arena.base, arena.size, "a");
        T(0);
        uint32_t* a = (uint32_t*)arena.base;
        for (uint64_t i = 0; i < words; i++) a[i] = 0;  // not instrumented (driver code)
        std::string n = std::string("arena_store_") + c.name;
        add(n.c_str(), best_ns([&] { run_store(a); }, N, 3), base_st);
        n = std::string("arena_load_") + c.name;
        add(n.c_str(), best_ns([&] { run_load(a); }, N, 3), base_ld);
        det::end_threadgroup();
        det::end_dispatch("{}");
        free_buf(arena);
    }
    out += "}";
    printf("{\"bench\":%s,\"sink\":%llu}\n", out.c_str(), (unsigned long long)sink);
}

using Fn = void (*)();
const std::map<std::string, Fn>& scenarios() {
    static const std::map<std::string, Fn> m = {
        {"inbounds", s_inbounds}, {"oob_over", s_oob_over}, {"oob_under", s_oob_under},
        {"oob_straddle", s_oob_straddle}, {"oob_tg", s_oob_tg},
        {"raw_cross", s_raw_cross}, {"war_cross", s_war_cross}, {"waw_cross", s_waw_cross},
        {"raw_lockstep", s_raw_lockstep}, {"war_lockstep", s_war_lockstep}, {"waw_lockstep", s_waw_lockstep},
        {"barrier_removes", s_barrier_removes}, {"barrier_wrong_flags", s_barrier_wrong_flags},
        {"same_thread", s_same_thread}, {"read_read", s_read_read},
        {"simd_barrier", s_simd_barrier}, {"simd_barrier_war", s_simd_barrier_war},
        {"subword", s_subword}, {"subword_clean", s_subword_clean}, {"subword_race", s_subword_race},
        {"wide", s_wide}, {"dev_race", s_dev_race}, {"dev_lockstep", s_dev_lockstep_and_ww},
        {"dev_subword", s_dev_subword}, {"atomics", s_atomics}, {"uninit", s_uninit},
        {"lines", s_lines}, {"dedup", s_dedup}, {"multi_worker", s_multi_worker},
        {"report_api", s_report_api}, {"report_warn", s_report_api_warning_only},
        {"bad_counters", s_bad_counters}, {"inactive", s_inactive},
        {"ambiguous", s_ambiguous_pages}, {"sub_buffer", s_sub_buffer}, {"reuse", s_reuse}, {"cap", s_cap},
        {"fault_recover", s_fault_recover}, {"fault_recover_under", s_fault_recover_under},
        {"fault_arena", s_fault_arena}, {"fault_unknown", s_fault_unknown}, {"fault_death", s_fault_death},
        {"bench", s_bench},
    };
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <scenario>\n", argv[0]);
        for (auto& kv : scenarios()) fprintf(stderr, "  %s\n", kv.first.c_str());
        return 2;
    }
    auto it = scenarios().find(argv[1]);
    if (it == scenarios().end()) {
        fprintf(stderr, "unknown scenario %s\n", argv[1]);
        return 2;
    }
    it->second();
    return 0;
}
