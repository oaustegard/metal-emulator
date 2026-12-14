// detect.cpp — the detectors (WP-D): sanitizer-coverage callbacks, bounds,
// threadgroup and device race detection, uninitialised reads, cache-line
// counters, the SIGSEGV guard-page handler, and the JSON report.
//
// Contract: docs/DESIGN.md ("Detectors", "Report schema"), detect.h, detect_ext.h.
//
// Overview
//   * The checked flavour of a kernel module is compiled with
//     -fsanitize-coverage=func,trace-loads,trace-stores and calls
//     __sanitizer_cov_load{1,2,4,8,16}(addr) / __sanitizer_cov_store*(addr)
//     before every load and store of 1..16 bytes. The callbacks live here.
//     (Not seen by the callbacks: llvm.memcpy/memset intrinsics, atomicrmw and
//     cmpxchg, and accesses wider than 16 bytes.)
//   * Fast path: a global "a dispatch is running" flag, then a two-level page
//     map from address to region id. Stack, globals and heap are not regions,
//     so most accesses leave after one or two loads.
//   * Regions: device buffers (from register_buffer; redzones on both sides)
//     and one threadgroup arena per worker thread.
//   * Per worker thread (thread_local pointer to a Worker owned by a global
//     pool): thread identity, epochs, arena shadow, line bitmaps, diagnostics.
//     end_dispatch merges the workers and builds the JSON report.
//
// One dispatch at a time per process: begin_dispatch/end_dispatch use global
// state. The caller (dispatch.cpp) serialises dispatches.
#include "detect.h"

#include <array>
#include <signal.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "detect_ext.h"
#include "report_json.h"

namespace msl {
namespace det {
namespace {

// ============================================================================
// Constants
// ============================================================================
constexpr size_t kMaxRegions = 65535;
constexpr uint16_t kAmbiguous = 0xFFFF;       // page shared by several regions: scan
constexpr uintptr_t kGuardSpan = 1u << 20;    // a fault this close past a region's extent is its guard page
constexpr uint32_t kCheckMask = MSL_CHECK_BOUNDS | MSL_CHECK_RACES | MSL_CHECK_UNINIT | MSL_TRACE_LINES;
constexpr uint64_t kDefaultShadowMB = 4096;   // virtual; only touched pages become resident
constexpr uint64_t kSubPoolEntries = 1ull << 22;  // split words per dispatch (128 B each, virtual)
constexpr size_t kMaxDiagsPerWorker = 20000;
constexpr uint16_t kNoTid = 0xFFFF;

enum Kind : uint16_t {
    K_OOB, K_RACE, K_UNINIT, K_BARRIER_DIVERGENCE, K_COLLECTIVE_DIVERGENCE,
    K_TG_OVERFLOW, K_DEADLOCK, K_FAULT, K_UNSUPPORTED, K_BUILTIN_COUNT
};
const char* const kKindNames[K_BUILTIN_COUNT] = {
    "oob", "race", "uninit", "barrier_divergence", "collective_divergence",
    "tg_overflow", "deadlock", "fault", "unsupported"};

enum Cls : uint8_t { C_NONE = 0, C_LOCKSTEP = 1, C_CROSS_SG = 2, C_CROSS_TG = 3 };
enum Hazard : uint8_t { H_NONE = 0, H_RAW = 1, H_WAR = 2, H_WAW = 3 };
enum Space : uint8_t { S_NONE = 0, S_DEVICE = 1, S_THREADGROUP = 2 };
const char* const kClsNames[] = {"", "lockstep", "cross-simdgroup", "cross-threadgroup"};
const char* const kHazardNames[] = {"", "RAW", "WAR", "WAW"};
const char* const kSpaceNames[] = {"", "device", "threadgroup"};

// ============================================================================
// Interning of kind names and source files (scheduler-reported diagnostics)
// ============================================================================
std::mutex g_intern_mu;
std::vector<std::string>& kind_names() {
    static std::vector<std::string>* v = [] {
        auto* p = new std::vector<std::string>();
        for (int i = 0; i < K_BUILTIN_COUNT; i++) p->push_back(kKindNames[i]);
        return p;
    }();
    return *v;
}
std::vector<std::string>& file_names() {
    static std::vector<std::string>* v = [] {
        auto* p = new std::vector<std::string>();
        p->push_back("");  // id 0: no file
        return p;
    }();
    return *v;
}
uint16_t intern_kind(const char* k) {
    std::lock_guard<std::mutex> lk(g_intern_mu);
    auto& v = kind_names();
    for (size_t i = 0; i < v.size(); i++)
        if (v[i] == k) return (uint16_t)i;
    v.push_back(k);
    return (uint16_t)(v.size() - 1);
}
uint32_t intern_file(const char* f) {
    if (!f || !*f) return 0;
    std::lock_guard<std::mutex> lk(g_intern_mu);
    auto& v = file_names();
    for (size_t i = 1; i < v.size(); i++)
        if (v[i] == f) return (uint32_t)i;
    v.push_back(f);
    return (uint32_t)(v.size() - 1);
}
std::string kind_name(uint16_t id) {
    std::lock_guard<std::mutex> lk(g_intern_mu);
    return id < kind_names().size() ? kind_names()[id] : std::string("unknown");
}
std::string file_name(uint32_t id) {
    std::lock_guard<std::mutex> lk(g_intern_mu);
    return id < file_names().size() ? file_names()[id] : std::string();
}

// ============================================================================
// Diagnostics
// ============================================================================
struct DKey {
    uint16_t kind = 0;
    uint8_t cls = 0, hazard = 0, space = 0, sign = 0;
    int32_t buffer = -1;
    uint64_t pc = 0, pc2 = 0;
    uint32_t file = 0, line = 0, col = 0;
    uint64_t tag = 0;  // distinguishes diagnostics with no site; never printed
    bool operator==(const DKey& o) const {
        return kind == o.kind && cls == o.cls && hazard == o.hazard && space == o.space &&
               sign == o.sign && buffer == o.buffer && pc == o.pc && pc2 == o.pc2 &&
               file == o.file && line == o.line && col == o.col && tag == o.tag;
    }
};
struct DKeyHash {
    size_t operator()(const DKey& k) const {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        auto mix = [&](uint64_t v) { h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2); };
        mix(k.kind | (uint64_t)k.cls << 16 | (uint64_t)k.hazard << 24 | (uint64_t)k.space << 32 |
            (uint64_t)k.sign << 40);
        mix((uint64_t)(uint32_t)k.buffer);
        mix(k.pc);
        mix(k.pc2);
        mix((uint64_t)k.file << 32 | k.line);
        mix(k.col);
        mix(k.tag);
        return (size_t)h;
    }
};

struct Diag {
    uint8_t sev = 1;  // 0 warning, 1 error
    int64_t offset = 0;
    bool has_offset = false;
    uint32_t bytes = 0;
    uint8_t access = 0;  // 0 unknown, 1 read, 2 write
    uint64_t size = 0;
    bool has_size = false;
    int32_t tid = -1, tid2 = -1;
    int64_t tg = -1, tg2 = -1;
    bool guard = false;
    bool pc_exact = false;  // site_pc is the faulting instruction, not a callback's return address
    uint64_t addr = 0;
    bool has_addr = false;
    std::string detail;  // pre-rendered JSON members from report()
    uint64_t count = 0;
    uint64_t order_tg = 0, order_seq = 0;  // identifies the "first instance" across workers
};

// ============================================================================
// Regions and the page map
// ============================================================================
enum RegionKind : uint8_t { R_FREE = 0, R_BUFFER = 1, R_ARENA = 2 };

struct Worker;
struct DCell;

struct Binding {
    int32_t index;
    uintptr_t ptr;
    uint64_t size;
};

struct Region {
    uintptr_t lo = 0, hi = 0;     // usable range
    uintptr_t elo = 0, ehi = 0;   // extent including redzones
    Worker* owner = nullptr;      // arena owner
    uint32_t bind_first = 0, bind_count = 0;
    std::atomic<DCell*> dsh{nullptr};
    std::atomic<bool> dsh_failed{false};
    uint8_t kind = R_FREE;
};

Region g_regions[kMaxRegions + 1];
uint16_t g_next_id = 1;
std::vector<uint16_t> g_free_ids;
std::mutex g_mu;  // regions, page map, worker pool, dispatch setup

constexpr unsigned kL1Shift = 31;
constexpr unsigned kL1Count = 1u << 16;
constexpr unsigned kL2Count = 1u << 19;  // 4 KiB pages in 2 GiB
std::atomic<uint16_t*> g_l1[kL1Count];

std::atomic<bool> g_active{false};
std::atomic<uint64_t> g_gen{0};
uint32_t g_flags = 0;  // written by begin_dispatch before g_active is raised

inline uint16_t lookup(uintptr_t a) {
    uintptr_t hi = a >> kL1Shift;
    if (hi >= kL1Count) return 0;
    uint16_t* t = g_l1[hi].load(std::memory_order_relaxed);
    if (!t) return 0;
    return __atomic_load_n(&t[(a >> 12) & (kL2Count - 1)], __ATOMIC_RELAXED);
}

// Caller holds g_mu.
void map_pages(uint16_t id, uintptr_t elo, uintptr_t ehi) {
    if (ehi <= elo) return;
    for (uintptr_t pg = elo >> 12; pg <= (ehi - 1) >> 12; pg++) {
        uintptr_t hi = (pg << 12) >> kL1Shift;
        if (hi >= kL1Count) continue;
        uint16_t* t = g_l1[hi].load(std::memory_order_relaxed);
        if (!t) {
            t = (uint16_t*)calloc(kL2Count, sizeof(uint16_t));
            if (!t) continue;
            g_l1[hi].store(t, std::memory_order_release);
        }
        uint16_t* e = &t[pg & (kL2Count - 1)];
        uint16_t cur = __atomic_load_n(e, __ATOMIC_RELAXED);
        if (cur == 0 || cur == id) __atomic_store_n(e, id, __ATOMIC_RELAXED);
        else __atomic_store_n(e, kAmbiguous, __ATOMIC_RELAXED);
    }
}
void unmap_pages(uint16_t id, uintptr_t elo, uintptr_t ehi) {
    if (ehi <= elo) return;
    for (uintptr_t pg = elo >> 12; pg <= (ehi - 1) >> 12; pg++) {
        uintptr_t hi = (pg << 12) >> kL1Shift;
        if (hi >= kL1Count) continue;
        uint16_t* t = g_l1[hi].load(std::memory_order_relaxed);
        if (!t) continue;
        uint16_t* e = &t[pg & (kL2Count - 1)];
        if (__atomic_load_n(e, __ATOMIC_RELAXED) == id) __atomic_store_n(e, 0, __ATOMIC_RELAXED);
    }
}

// Caller holds g_mu. Returns 0 when the table is full.
uint16_t alloc_region(uint8_t kind, uintptr_t lo, uintptr_t hi, uintptr_t rz, Worker* owner) {
    uint16_t id;
    if (!g_free_ids.empty()) {
        id = g_free_ids.back();
        g_free_ids.pop_back();
    } else if (g_next_id < kMaxRegions) {
        id = g_next_id++;
    } else {
        return 0;
    }
    Region& r = g_regions[id];
    r.lo = lo;
    r.hi = hi;
    r.elo = lo - rz;
    r.ehi = hi + rz;
    r.owner = owner;
    r.bind_first = r.bind_count = 0;
    r.dsh.store(nullptr);
    r.dsh_failed.store(false);
    r.kind = kind;
    map_pages(id, r.elo, r.ehi);
    return id;
}
// Caller holds g_mu.
void free_region(uint16_t id) {
    if (!id) return;
    Region& r = g_regions[id];
    unmap_pages(id, r.elo, r.ehi);
    r.kind = R_FREE;
    r.owner = nullptr;
    g_free_ids.push_back(id);
}

Region* scan_regions(uintptr_t a) {
    for (uint16_t i = 1; i < g_next_id; i++) {
        Region& r = g_regions[i];
        if (r.kind != R_FREE && a >= r.elo && a < r.ehi) return &r;
    }
    return nullptr;
}

// ============================================================================
// Threadgroup-arena shadow (exact: single-threaded per worker)
// ============================================================================
struct Rd {  // one reader record: some reader in SIMD-group `sg` at SIMD-group epoch `se`
    uint64_t pc;
    uint32_t se;
    uint16_t tid, tid2;  // tid2: a second distinct reader at the same (sg, se), or kNoTid
    uint8_t sg, valid;
    uint16_t pad;
};
struct Core {
    uint64_t w_pc;
    uint32_t w_ep, w_se;  // w_ep == 0: never written this threadgroup
    uint16_t w_tid;
    uint8_t w_sg, w_pad;
    uint32_t r_ep;  // threadgroup epoch of the reader slots
    Rd a, b;        // readers in at most two distinct SIMD-groups
};
struct TCell {  // one 4-byte word of the arena
    Core c;
    uint32_t gen;    // valid iff == Worker::gen
    uint32_t split;  // 0, or 1 + index into Worker::subs (per-byte state)
    uint8_t init;    // bytes written since threadgroup start
    uint8_t pad[7];
};
struct SubCell {
    Core c[4];
};

struct Hit {
    bool set = false;
    uint8_t cls = 0;
    uint16_t otid = kNoTid;
    uint64_t opc = 0;
    uint32_t off = 0;
};
struct Hits {
    Hit raw, war, waw;
};
struct Ctx {  // identity of the accessing thread
    uint32_t tid;
    uint8_t sg;
    uint32_t ep;  // threadgroup epoch
    uint32_t se;  // epoch of its SIMD-group
};

inline bool unordered(uint32_t pep, uint8_t psg, uint32_t pse, const Ctx& c) {
    // Ordered when a threadgroup barrier fell between (epoch differs), or when both
    // are in the same SIMD-group and a simdgroup barrier fell between.
    return pep == c.ep && !(psg == c.sg && pse != c.se);
}

inline void core_write(Core& k, const Ctx& c, uint64_t pc, Hits& h, uint32_t off) {
    if (k.w_ep && k.w_tid != c.tid && unordered(k.w_ep, k.w_sg, k.w_se, c) && !h.waw.set) {
        h.waw = Hit{true, (uint8_t)(k.w_sg == c.sg ? C_LOCKSTEP : C_CROSS_SG), k.w_tid, k.w_pc, off};
    }
    if (k.r_ep == c.ep && !h.war.set) {
        for (const Rd* s : {&k.a, &k.b}) {
            if (!s->valid) continue;
            bool other = s->tid != c.tid || s->tid2 != kNoTid;
            bool unord = s->sg != c.sg || s->se == c.se;
            if (other && unord) {
                h.war = Hit{true, (uint8_t)(s->sg == c.sg ? C_LOCKSTEP : C_CROSS_SG),
                            s->tid != c.tid ? s->tid : s->tid2, s->pc, off};
                break;
            }
        }
    }
    k.w_ep = c.ep;
    k.w_se = c.se;
    k.w_tid = (uint16_t)c.tid;
    k.w_sg = c.sg;
    k.w_pc = pc;
}

inline void core_read(Core& k, const Ctx& c, uint64_t pc, Hits& h, uint32_t off) {
    if (k.w_ep && k.w_tid != c.tid && unordered(k.w_ep, k.w_sg, k.w_se, c) && !h.raw.set) {
        h.raw = Hit{true, (uint8_t)(k.w_sg == c.sg ? C_LOCKSTEP : C_CROSS_SG), k.w_tid, k.w_pc, off};
    }
    if (k.r_ep != c.ep) {
        k.r_ep = c.ep;
        k.a.valid = k.b.valid = 0;
    }
    Rd* s = nullptr;
    if (k.a.valid && k.a.sg == c.sg) s = &k.a;
    else if (k.b.valid && k.b.sg == c.sg) s = &k.b;
    else if (!k.a.valid) s = &k.a;
    else if (!k.b.valid) s = &k.b;
    else return;  // a third SIMD-group: the two recorded already cover every writer
    if (!s->valid || s->se < c.se) {
        *s = Rd{pc, c.se, (uint16_t)c.tid, kNoTid, c.sg, 1, 0};
    } else if (s->tid != c.tid) {
        if (s->tid2 == kNoTid) s->tid2 = (uint16_t)c.tid;
    } else {
        s->pc = pc;
    }
}

// ============================================================================
// Device shadow (concurrent across workers; relaxed atomics, tearing tolerated)
// ============================================================================
struct DCell {
    uint64_t wa, wb;  // last writer: [wa] tg+1:32 | epoch:32   [wb] pc32 | tid:12 | mask:4
    uint64_t ra, rb;  // latest reader: same, rb adds multi:1 | xtg:1
};
constexpr uint64_t kSplitTag = 0xFFFFFFFFull << 32;

inline uint64_t ld(const uint64_t& v) { return __atomic_load_n(&v, __ATOMIC_RELAXED); }
inline void st(uint64_t& v, uint64_t x) { __atomic_store_n(&v, x, __ATOMIC_RELAXED); }

DCell* g_sub_base = nullptr;
std::atomic<uint64_t> g_sub_next{0};
std::atomic<uint64_t> g_shadow_bytes{0};
uint64_t g_shadow_cap = kDefaultShadowMB << 20;

// A device access is stamped with (device epoch << kSubBits | sub). sub counts the releases the accessing
// thread has performed in this threadgroup (see "Happens-before through atomics"): accesses a thread
// makes after one of its releases carry a larger sub, so that release does not cover them. Ordering
// between threads of one threadgroup compares the epoch part only.
constexpr unsigned kSubBits = 10;
constexpr uint32_t kSubMax = (1u << kSubBits) - 1;
constexpr uint32_t kEpochMax = (1u << (32 - kSubBits)) - 1;
inline uint32_t ep_of(uint32_t stamp) { return stamp >> kSubBits; }
inline uint32_t sub_of(uint32_t stamp) { return stamp & kSubMax; }

struct DCtx {
    uint32_t tg1;  // threadgroup + 1
    uint32_t ep;   // device epoch of the threadgroup, with the accessing thread's release count in the low bits
    uint32_t tid;
    uint8_t mask;
    const Worker* hb;  // non-null only when this worker has acquired cross-threadgroup knowledge
};
// Happens-before from atomics (see "Happens-before through atomics" below).
bool hb_covers(const Worker* w, uint32_t tg1, uint32_t ep, uint32_t tid);
struct DHit {
    bool set = false;
    uint8_t cls = 0;
    int32_t otid = -1;
    int64_t otg = -1;
    uint64_t opc = 0;
    uint64_t addr = 0;
};
struct DHits {
    DHit raw, war, waw;
};

inline uint64_t restore_pc(uint32_t lo, uint64_t near_pc) {
    uint64_t v = (near_pc & ~0xFFFFFFFFull) | lo;
    if (v > near_pc + (1ull << 31)) v -= 1ull << 32;
    else if (v + (1ull << 31) < near_pc) v += 1ull << 32;
    return v;
}
inline uint8_t dev_cls(uint32_t otg1, uint32_t otid, const DCtx& c) {
    if (otg1 != c.tg1) return C_CROSS_TG;
    return (otid / 32 == c.tid / 32) ? C_LOCKSTEP : C_CROSS_SG;
}

// One shadow unit: a word cell (mask = bytes of the access) or a per-byte sub-cell (mask 0xF).
void dev_apply(DCell& u, const DCtx& c, bool wr, uint64_t pc, DHits& h, uint64_t addr) {
    const uint8_t m = c.mask;
    uint64_t wa = ld(u.wa);
    uint32_t wtg1 = (uint32_t)(wa >> 32), wep = (uint32_t)wa;
    if (wtg1) {
        uint64_t wb = ld(u.wb);
        uint32_t wtid = (wb >> 20) & 0xFFF;
        uint8_t wmask = (wb >> 16) & 0xF;
        bool same_thread = wtg1 == c.tg1 && wtid == c.tid;
        bool unord = wtg1 != c.tg1 ? !(c.hb && hb_covers(c.hb, wtg1, wep, wtid)) : ep_of(wep) == ep_of(c.ep);
        if ((wmask & m) && !same_thread && unord) {
            DHit* slot = wr ? &h.waw : &h.raw;
            if (!slot->set)
                *slot = DHit{true, dev_cls(wtg1, wtid, c), (int32_t)wtid, (int64_t)wtg1 - 1,
                             restore_pc((uint32_t)(wb >> 32), pc), addr};
        }
    }
    if (wr) {
        uint64_t ra = ld(u.ra);
        uint32_t rtg1 = (uint32_t)(ra >> 32), rep = (uint32_t)ra;
        if (rtg1 && !h.war.set) {
            uint64_t rb = ld(u.rb);
            uint32_t rtid = (rb >> 20) & 0xFFF, rtid2 = (rb >> 2) & 0xFFF;
            uint8_t rmask = (rb >> 16) & 0xF;
            bool multi = (rb >> 15) & 1, xtg = (rb >> 14) & 1;
            bool other_tg = rtg1 != c.tg1;
            bool same_ctx = !other_tg && ep_of(rep) == ep_of(c.ep);  // the recorded reader is unordered with us
            if (rmask & m) {
                if (other_tg && !xtg && c.hb && hb_covers(c.hb, rtg1, rep, rtid)) {
                    // the one recorded reader is another threadgroup's, and it happens-before us
                } else if (xtg || other_tg) {
                    // Some reader is in another threadgroup (never ordered). The recorded
                    // one is only that reader if it is itself in another threadgroup.
                    bool known = other_tg;
                    h.war = DHit{true, C_CROSS_TG, known ? (int32_t)rtid : -1, known ? (int64_t)rtg1 - 1 : -1,
                                 restore_pc((uint32_t)(rb >> 32), pc), addr};
                } else if (same_ctx && (rtid != c.tid || multi)) {
                    uint32_t ot = rtid != c.tid ? rtid : rtid2;
                    h.war = DHit{true, dev_cls(rtg1, ot, c), (int32_t)ot, (int64_t)rtg1 - 1,
                                 restore_pc((uint32_t)(rb >> 32), pc), addr};
                }
            }
        }
        st(u.wa, (uint64_t)c.tg1 << 32 | c.ep);
        st(u.wb, (uint64_t)(uint32_t)pc << 32 | (uint64_t)(c.tid & 0xFFF) << 20 | (uint64_t)m << 16);
    } else {
        uint64_t ra = ld(u.ra), rb = ld(u.rb);
        uint32_t rtg1 = (uint32_t)(ra >> 32), rep = (uint32_t)ra;
        uint32_t rtid = (rb >> 20) & 0xFFF;
        uint8_t rmask = (rb >> 16) & 0xF;
        bool multi = (rb >> 15) & 1, xtg = (rb >> 14) & 1;
        uint64_t nra = (uint64_t)c.tg1 << 32 | c.ep;
        auto pack = [&](uint8_t mk, bool mu, bool xt, uint32_t tid2) {
            return (uint64_t)(uint32_t)pc << 32 | (uint64_t)(c.tid & 0xFFF) << 20 | (uint64_t)mk << 16 |
                   (uint64_t)mu << 15 | (uint64_t)xt << 14 | (uint64_t)(tid2 & 0xFFF) << 2;
        };
        if (!rtg1) {
            st(u.ra, nra);
            st(u.rb, pack(m, false, false, 0));
        } else if (rtg1 != c.tg1) {
            st(u.ra, nra);
            st(u.rb, pack(m, false, true, 0));
        } else if (ep_of(rep) != ep_of(c.ep)) {
            st(u.ra, nra);
            st(u.rb, pack(m, false, xtg, 0));
        } else if (rtid != c.tid) {
            if (rmask == m) {
                // The slot keeps the first reader; note that a second one exists, and who.
                if (!multi) st(u.rb, rb | 1ull << 15 | (uint64_t)(c.tid & 0xFFF) << 2);
            } else {
                st(u.rb, pack(m, false, xtg, 0));
            }
        } else {
            if (sub_of(c.ep) > sub_of(rep)) st(u.ra, nra);  // the record keeps this reader's latest release count
            if ((rmask | m) != rmask) st(u.rb, (rb & ~(0xFull << 16)) | (uint64_t)(rmask | m) << 16);
        }
    }
}

// ============================================================================
// Per-worker state
// ============================================================================
// A sparse vector clock over threadgroups. Entry {tg1, E, tid} says: every device access of
// threadgroup tg1-1 made in device epoch < E happens-before us, and so does an access made in epoch
// == E by thread tid (tid == kAnyTid: none of those). Sorted by tg1.
constexpr uint32_t kAnyTid = 0xFFFFFFFFu;
struct CE {
    uint32_t tg1, E, tid;
    uint32_t S;  // with tid: accesses of thread tid in epoch E whose release count is <= S
};
using Clk = std::vector<CE>;

struct BufStat {
    uint64_t rd = 0, wr = 0;
    uint64_t sa = 0, sl = 0;  // SIMD-group memory instructions, distinct 128-byte lines they touched (summed)
    uint64_t* lr = nullptr;  // bitmap over 128-byte lines of the region
    uint64_t* lw = nullptr;
    uint64_t nbits = 0;
};


// ---- coalescing: SIMD-group memory instructions -------------------------------------------------
// Lanes of a SIMD-group run one after another as fibers, so an "instruction" is rebuilt from the
// accesses: (SIMD-group, static access PC, k-th execution of that PC by this lane) is one instruction,
// executed by every lane that reached it. Entries are kept per SIMD-group and folded into the
// counters when the SIMD-group reaches a synchronisation point (threadgroup_barrier releases every
// SIMD-group, simdgroup_barrier its own) or the threadgroup ends. A table is capped; when it fills it
// is folded early (an instruction split by the fold counts once per part) and the fold is counted.
constexpr uint32_t kCoCap = 1u << 18;  // device instructions held per SIMD-group (a 4096-iteration loop with 9 loads: 37k)
constexpr uint32_t kCoLines = 32;      // distinct lines remembered per device instruction (extra ones are counted unmerged)
constexpr uint32_t kCoWords = 64;      // distinct words remembered per threadgroup instruction
constexpr uint32_t kCoInline = 4;      // lines stored in the entry; an instruction touching more spills to a side table
struct CoDev {
    uint8_t buf;
    uint8_t n;
    uint32_t extra;
    uint32_t spill;  // 0, or 1 + index into SgCo::spill
    uint32_t lines[kCoInline];
};
struct CoTg {
    uint8_t n;
    uint32_t words[kCoWords];
};
struct SgCo {
    std::vector<uint32_t> occ;  // [pc id * 32 + lane]: executions so far
    std::unordered_map<uint64_t, uint32_t> dev_idx, tg_idx;
    std::vector<CoDev> dev;
    std::vector<std::array<uint32_t, kCoLines - kCoInline>> spill;
    std::vector<CoTg> tg;
};

struct TgReg {
    uint64_t off, size;  // from the arena start
    const char* name;
};

struct Worker {
    // thread context
    uint32_t tg = 0, tid = 0, sg = 0, lane = 0;
    bool in_tg = false;
    uint32_t nthreads = 0;
    uint32_t atomic_depth = 0;
    uint32_t tg_epoch = 1, dev_epoch = 1;
    std::vector<uint16_t> hb_sub;  // per thread: releases performed so far (stamps its later device accesses)
    std::vector<uint32_t> se;
    // arena
    uintptr_t arena_lo = 0, arena_hi = 0;
    size_t arena_rz = 0;
    uint16_t arena_id = 0;
    TCell* cells = nullptr;
    uint32_t* agen = nullptr;  // agen[word] == gen: the word lies inside a tg_region allocation
    size_t ncells = 0;
    uint32_t gen = 0;
    uint32_t nregions = 0;
    std::vector<TgReg> tgr;  // the threadgroup's arrays, for naming the one an access overflowed
    bool rmw = false;        // the access in flight is the read half of an atomic read-modify-write
    std::vector<SubCell> subs;
    // counters
    uint64_t tg_rd = 0, tg_wr = 0;
    uint64_t tg_sa = 0, tg_conf = 0, co_overflows = 0;
    std::vector<SgCo> co;
    std::unordered_map<uint64_t, uint32_t> pcid;
    std::vector<BufStat> bs;
    // diagnostics
    std::unordered_map<DKey, Diag, DKeyHash> diags;
    uint64_t seq = 0, dropped = 0;
    sigjmp_buf* recovery = nullptr;
    // happens-before knowledge of the running threadgroup (see "Happens-before through atomics")
    bool hb_on = false;  // T or any P non-empty: the device-race path consults it
    Clk hb_T;            // known to every thread of the threadgroup (merged at threadgroup_barrier(mem_device))
    std::unordered_map<uint32_t, Clk> hb_P, hb_seen, hb_rel;  // per thread id
};

struct TL {
    Worker* w;
    uint64_t gen;
};
thread_local TL tl = {nullptr, 0};

std::vector<Worker*> g_workers;  // active this dispatch
std::vector<Worker*> g_pool;     // idle, reusable

struct Idx {  // per buffer index, this dispatch
    uintptr_t ptr = 0;
    uint64_t size = 0;
    uint16_t region = 0;
};
std::vector<Binding> g_binds;
std::vector<Idx> g_idx;
std::string g_kernel;
uint32_t g_grid[3], g_tgsize[3];
uint32_t g_nbuffers = 0;
std::vector<uint16_t> g_bound_regions;

void reset_worker(Worker& w) {
    w.tg = w.tid = w.sg = w.lane = 0;
    w.in_tg = false;
    w.nthreads = 0;
    w.atomic_depth = 0;
    w.tg_epoch = w.dev_epoch = 1;
    w.arena_lo = w.arena_hi = 0;
    w.arena_rz = 0;
    w.arena_id = 0;
    w.nregions = 0;
    w.tgr.clear();
    w.subs.clear();
    w.tg_rd = w.tg_wr = 0;
    w.tg_sa = w.tg_conf = w.co_overflows = 0;
    w.co.clear();
    w.pcid.clear();
    for (BufStat& b : w.bs) {
        free(b.lr);
        free(b.lw);
    }
    w.bs.assign(g_nbuffers, BufStat());
    w.diags.clear();
    w.seq = w.dropped = 0;
    w.recovery = nullptr;
}

__attribute__((noinline)) Worker& acquire_worker() {
    std::lock_guard<std::mutex> lk(g_mu);
    Worker* w;
    if (!g_pool.empty()) {
        w = g_pool.back();
        g_pool.pop_back();
    } else {
        w = new Worker();
    }
    reset_worker(*w);
    g_workers.push_back(w);
    tl.w = w;
    tl.gen = g_gen.load(std::memory_order_relaxed);
    return *w;
}

inline Worker& cur() {
    Worker* w = tl.w;
    if (__builtin_expect(w != nullptr && tl.gen == g_gen.load(std::memory_order_relaxed), 1)) return *w;
    return acquire_worker();
}


// ============================================================================
// Happens-before through atomics (device memory only)
//
// Model (a vector clock per threadgroup, over device epochs):
//  - A threadgroup's device epoch advances at threadgroup_barrier(mem_device). A device access is
//    identified by (threadgroup, epoch, thread), which is what the shadow cells hold.
//  - Release: a device-scope fence with order >= release by thread t, or an atomic store/RMW to a
//    device address with order >= release, snapshots what t can claim: its threadgroup's accesses
//    from earlier epochs (all threads: ordered by the barrier), t's own accesses of the current epoch
//    (program order), and every clock t has itself acquired. A fence's snapshot is kept for t; each
//    later atomic store/RMW of t publishes it (a relaxed write after a release fence releases).
//    Publishing to a location L joins the snapshot into L's clock (RMW: join, the release sequence
//    continues; plain store: replace).
//  - Acquire: an atomic load/RMW of L by t reads L's clock into t's "seen" set; it enters t's
//    knowledge at once if the operation is acquire or stronger, else at t's next device fence with
//    order >= acquire. An RMW observes every earlier RMW of L, which the emulator's serial order of
//    RMWs on one location guarantees.
//  - t's knowledge covers t's later accesses only; it reaches t's other threads at the next
//    threadgroup_barrier(mem_device) of the threadgroup (P[t] is merged into T).
//  - A race between access (X, e, u) and a later access by t in tg C != X is suppressed iff the
//    knowledge T or P[t] of C covers (X, e, u). Without any atomic synchronisation both are empty
//    and the check is skipped, so relaxed-only handoffs still report.
// Only synchronisation actually executed costs anything: clocks hold the threadgroups seen through
// atomics, so a kernel whose threadgroups all hand off through one counter (N threadgroups) pays
// O(N) per release/acquire, O(N^2) in total.
// Limits: fences/atomics of threadgroup scope or on threadgroup memory do not create edges;
// consume is treated as acquire; a failed CAS is treated as a successful one for the release half.
// ============================================================================
std::mutex g_hb_mu;
std::unordered_map<uintptr_t, Clk> g_hb_loc;

void clk_join(Clk& a, const Clk& b) {
    if (b.empty()) return;
    Clk out;
    out.reserve(a.size() + b.size());
    size_t i = 0, j = 0;
    while (i < a.size() || j < b.size()) {
        if (j == b.size() || (i < a.size() && a[i].tg1 < b[j].tg1)) out.push_back(a[i++]);
        else if (i == a.size() || b[j].tg1 < a[i].tg1) out.push_back(b[j++]);
        else {
            CE x = a[i++], y = b[j++];
            if (y.E > x.E) x = y;
            else if (y.E == x.E) {
                if (y.tid != x.tid) { x.tid = kAnyTid; x.S = 0; }
                else if (y.S > x.S) x.S = y.S;
            }
            out.push_back(x);
        }
    }
    a.swap(out);
}

inline bool clk_covers(const Clk& c, uint32_t tg1, uint32_t ep, uint32_t tid) {
    size_t lo = 0, hi = c.size();
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (c[mid].tg1 < tg1) lo = mid + 1;
        else hi = mid;
    }
    if (lo == c.size() || c[lo].tg1 != tg1) return false;
    const uint32_t e = ep_of(ep);
    return e < c[lo].E || (e == c[lo].E && tid == c[lo].tid && sub_of(ep) <= c[lo].S);
}

bool hb_covers(const Worker* w, uint32_t tg1, uint32_t ep, uint32_t tid) {
    if (clk_covers(w->hb_T, tg1, ep, tid)) return true;
    auto it = w->hb_P.find(std::min<uint32_t>(w->tid, 0xFFF));
    return it != w->hb_P.end() && clk_covers(it->second, tg1, ep, tid);
}

void hb_refresh(Worker& w) { w.hb_on = !w.hb_T.empty() || !w.hb_P.empty(); }

Clk hb_snapshot(Worker& w, uint32_t t) {
    Clk c = w.hb_T;
    auto it = w.hb_P.find(t);
    if (it != w.hb_P.end()) clk_join(c, it->second);
    // Everything before this point in t's program order: t's own release count marks where it ends.
    Clk own{CE{w.tg + 1, w.dev_epoch, t, t < w.hb_sub.size() ? (uint32_t)w.hb_sub[t] : 0u}};
    clk_join(c, own);
    return c;
}

// After a release the thread's later accesses are not covered by it.
inline void hb_bump(Worker& w, uint32_t t) {
    if (t < w.hb_sub.size() && w.hb_sub[t] < kSubMax) w.hb_sub[t]++;
}

inline bool hb_device_addr(const void* addr) {
    uint16_t id = lookup((uintptr_t)addr);
    return id && id != kAmbiguous && g_regions[id].kind == R_BUFFER;
}
inline bool hb_enabled(Worker& w) {
    return g_active.load(std::memory_order_relaxed) && (g_flags & MSL_CHECK_RACES) && w.in_tg;
}
constexpr uint32_t kOrdRelease = 3;
inline bool ord_release(uint32_t o) { return o >= kOrdRelease; }
inline bool ord_acquire(uint32_t o) { return o == 1 || o == 2 || o >= 4; }

Diag* find_or_add(Worker& w, const DKey& k, bool* created) {
    auto it = w.diags.find(k);
    if (it != w.diags.end()) {
        *created = false;
        it->second.count++;
        return &it->second;
    }
    if (w.diags.size() >= kMaxDiagsPerWorker) {
        w.dropped++;
        return nullptr;
    }
    Diag& d = w.diags[k];
    d.count = 1;
    d.order_tg = w.in_tg ? w.tg : 0;
    d.order_seq = w.seq++;
    *created = true;
    return &d;
}

void fill_thread(Worker& w, Diag& d) {
    if (w.in_tg) {
        d.tid = (int32_t)w.tid;
        d.tg = w.tg;
    }
}

// ============================================================================
// Emitters
// ============================================================================
Diag* emit_oob(Worker& w, Space space, int32_t buffer, int64_t offset, uint32_t bytes, bool wr,
               uint64_t size, bool has_size, uint64_t pc, bool guard = false, uint64_t addr = 0) {
    DKey k;
    k.kind = K_OOB;
    k.space = space;
    k.buffer = buffer;
    k.pc = pc;
    k.sign = offset < 0 ? 0 : 1;
    bool created;
    Diag* d = find_or_add(w, k, &created);
    if (!d || !created) return nullptr;
    d->sev = 1;
    d->offset = offset;
    d->has_offset = true;
    d->bytes = bytes;
    d->access = wr ? 2 : 1;
    d->size = size;
    d->has_size = has_size;
    d->guard = guard;
    d->pc_exact = guard;
    d->addr = addr;
    d->has_addr = guard;
    fill_thread(w, *d);
    return d;
}

void emit_unsupported(Worker& w, const std::string& what) {
    DKey k;
    k.kind = K_UNSUPPORTED;
    k.tag = std::hash<std::string>()(what);
    bool created;
    Diag* d = find_or_add(w, k, &created);
    if (!d || !created) return;
    d->sev = 0;
    std::string body = "\"what\":";
    json::escape_into(body, what.data(), what.size());
    d->detail = body;
}

// ---- device buffers: bounds ------------------------------------------------
const Binding* nearest_binding(const Region& R, uintptr_t a) {
    const Binding* best = nullptr;
    uint64_t best_d = ~0ull;
    for (uint32_t i = 0; i < R.bind_count; i++) {
        const Binding& b = g_binds[R.bind_first + i];
        uint64_t dist = a < b.ptr ? b.ptr - a : (a >= b.ptr + b.size ? a - (b.ptr + b.size) + 1 : 0);
        if (dist < best_d) {
            best_d = dist;
            best = &b;
        }
    }
    return best;
}

void device_oob(Worker& w, const Region& R, uintptr_t a, unsigned n, bool wr, uint64_t pc) {
    const Binding* b = nearest_binding(R, a);
    if (b) emit_oob(w, S_DEVICE, b->index, (int64_t)a - (int64_t)b->ptr, n, wr, b->size, true, pc);
    else emit_oob(w, S_DEVICE, -1, (int64_t)a - (int64_t)R.lo, n, wr, R.hi - R.lo, true, pc);
}

// ---- race emitters ----------------------------------------------------------
void emit_tg_hit(Worker& w, const Hit& h, Hazard hz, uint64_t pc) {
    // site_pc / threads[0]: the earlier access in execution order; other_pc / threads[1]: the later one.
    DKey k;
    k.kind = K_RACE;
    k.cls = h.cls;
    k.hazard = hz;
    k.space = S_THREADGROUP;
    k.pc = h.opc;
    k.pc2 = pc;
    bool created;
    Diag* d = find_or_add(w, k, &created);
    if (!d || !created) return;
    d->sev = h.cls == C_LOCKSTEP ? 0 : 1;
    d->offset = h.off;
    d->has_offset = true;
    d->size = w.arena_hi - w.arena_lo;
    d->has_size = true;
    d->tid = h.otid == kNoTid ? -1 : h.otid;
    d->tid2 = (int32_t)w.tid;
    d->tg = w.tg;
    d->tg2 = w.tg;
}

void emit_dev_hit(Worker& w, const DHit& h, Hazard hz, uint64_t pc, const Binding& b) {
    // site_pc / threads[0] / threadgroups[0]: the earlier access; [1]: the later one.
    DKey k;
    k.kind = K_RACE;
    k.cls = h.cls;
    k.hazard = hz;
    k.space = S_DEVICE;
    k.buffer = b.index;
    k.pc = h.opc;
    k.pc2 = pc;
    bool created;
    Diag* d = find_or_add(w, k, &created);
    if (!d || !created) return;
    d->sev = h.cls == C_LOCKSTEP ? 0 : 1;
    d->offset = (int64_t)h.addr - (int64_t)b.ptr;
    d->has_offset = true;
    d->size = b.size;
    d->has_size = true;
    d->tid = h.otid;
    d->tg = h.otg;
    d->tid2 = (int32_t)w.tid;
    d->tg2 = w.tg;
}

// ---- device shadow allocation ----------------------------------------------
DCell* get_shadow(Worker& w, Region& R, const Binding& b) {
    DCell* s = R.dsh.load(std::memory_order_acquire);
    if (s) return s;
    if (R.dsh_failed.load(std::memory_order_relaxed)) return nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    s = R.dsh.load(std::memory_order_acquire);
    if (s) return s;
    if (R.dsh_failed.load()) return nullptr;
    size_t words = (R.hi - R.lo + 3) / 4;
    size_t bytes = (words * sizeof(DCell) + 4095) & ~(size_t)4095;
    void* p = MAP_FAILED;
    if (bytes && g_shadow_bytes.load() + bytes <= g_shadow_cap)
        p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        R.dsh_failed.store(true);
        char msg[200];
        snprintf(msg, sizeof msg,
                 "device race tracking skipped for buffer %d (%llu bytes): shadow would need %llu MiB, cap %llu MiB",
                 b.index, (unsigned long long)(R.hi - R.lo), (unsigned long long)(bytes >> 20),
                 (unsigned long long)(g_shadow_cap >> 20));
        emit_unsupported(w, msg);
        return nullptr;
    }
    g_shadow_bytes.fetch_add(bytes);
    s = (DCell*)p;
    R.dsh.store(s, std::memory_order_release);
    return s;
}

DCell* sub_pool() {
    DCell* p = __atomic_load_n(&g_sub_base, __ATOMIC_ACQUIRE);
    if (p) return p;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_sub_base) return g_sub_base;
    void* m = mmap(nullptr, kSubPoolEntries * 4 * sizeof(DCell), PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    __atomic_store_n(&g_sub_base, (DCell*)m, __ATOMIC_RELEASE);
    return g_sub_base;
}

// Converts a word cell to four per-byte sub-cells; returns the sub-cell array
// (or nullptr when the pool is exhausted, in which case the word stays mask-tracked).
DCell* split_word(DCell& cell) {
    uint64_t wa = ld(cell.wa);
    if ((wa & kSplitTag) == kSplitTag) return &sub_pool()[(wa & 0xFFFFFFFFull) * 4];
    DCell* pool = sub_pool();
    if (!pool) return nullptr;
    uint64_t idx = g_sub_next.fetch_add(1, std::memory_order_relaxed);
    if (idx >= kSubPoolEntries) return nullptr;
    DCell* sub = &pool[idx * 4];
    for (int attempt = 0; attempt < 4; attempt++) {
        wa = ld(cell.wa);
        if ((wa & kSplitTag) == kSplitTag) return &pool[(wa & 0xFFFFFFFFull) * 4];
        uint64_t wb = ld(cell.wb), ra = ld(cell.ra), rb = ld(cell.rb);
        for (int b = 0; b < 4; b++) {
            // The word's state applies to the bytes its masks cover; the rest is empty.
            uint64_t wmask = (wb >> 16) & 0xF, rmask = (rb >> 16) & 0xF;
            bool wv = wmask & (1u << b), rv = rmask & (1u << b);
            st(sub[b].wa, wv ? wa : 0);
            st(sub[b].wb, wv ? (wb | 0xFull << 16) : 0);
            st(sub[b].ra, rv ? ra : 0);
            st(sub[b].rb, rv ? (rb | 0xFull << 16) : 0);
        }
        uint64_t expect = wa;
        if (__atomic_compare_exchange_n(&cell.wa, &expect, kSplitTag | idx, false, __ATOMIC_ACQ_REL,
                                        __ATOMIC_RELAXED))
            return sub;
    }
    return nullptr;
}

void device_race(Worker& w, Region& R, const Binding& b, uintptr_t a, unsigned n, bool wr, uint64_t pc) {
    DCell* sh = get_shadow(w, R, b);
    if (!sh) return;
    DCtx c;
    c.tg1 = w.tg + 1;
    c.ep = w.dev_epoch << kSubBits | (w.tid < w.hb_sub.size() ? w.hb_sub[w.tid] : 0u);
    c.tid = std::min<uint32_t>(w.tid, 0xFFF);
    c.hb = w.hb_on ? &w : nullptr;
    uint64_t off = a - R.lo;
    uint64_t w0 = off >> 2, w1 = (off + n - 1) >> 2;
    DHits h;
    for (uint64_t wi = w0; wi <= w1; wi++) {
        uint64_t wstart = wi * 4;
        uint32_t lo_b = (uint32_t)(std::max<uint64_t>(off, wstart) - wstart);
        uint32_t hi_b = (uint32_t)(std::min<uint64_t>(off + n, wstart + 4) - wstart);
        uint8_t m = (uint8_t)(((1u << hi_b) - 1) & ~((1u << lo_b) - 1));
        uintptr_t waddr = R.lo + wstart + lo_b;
        DCell& cell = sh[wi];
        uint64_t wa = ld(cell.wa);
        bool is_split = (wa & kSplitTag) == kSplitTag;
        DCell* sub = nullptr;
        if (is_split) sub = &sub_pool()[(wa & 0xFFFFFFFFull) * 4];
        else if (m != 0xF) sub = split_word(cell);
        if (sub) {
            for (int bi = 0; bi < 4; bi++)
                if (m & (1u << bi)) {
                    c.mask = 0xF;
                    dev_apply(sub[bi], c, wr, pc, h, waddr);
                }
        } else {
            c.mask = m;
            dev_apply(cell, c, wr, pc, h, waddr);
        }
    }
    if (h.raw.set) emit_dev_hit(w, h.raw, H_RAW, pc, b);
    if (h.war.set) emit_dev_hit(w, h.war, H_WAR, pc, b);
    if (h.waw.set) emit_dev_hit(w, h.waw, H_WAW, pc, b);
}


inline void co_fold_dev(Worker& w, SgCo& g) {
    for (const CoDev& e : g.dev) {
        if (e.buf >= w.bs.size()) continue;
        w.bs[e.buf].sa++;
        w.bs[e.buf].sl += e.n + e.extra;
    }
    g.dev.clear();
    g.spill.clear();
    g.dev_idx.clear();
}

inline void co_fold_tg(Worker& w, SgCo& g) {
    for (const CoTg& e : g.tg) {
        uint8_t cnt[32] = {0};
        uint32_t deg = 1;
        for (uint32_t i = 0; i < e.n; i++) {
            uint8_t c = ++cnt[e.words[i] & 31];
            if (c > deg) deg = c;
        }
        w.tg_sa++;
        w.tg_conf += deg - 1;
    }
    g.tg.clear();
    g.tg_idx.clear();
}

void co_fold_all(Worker& w) {
    for (SgCo& g : w.co) {
        if (!g.dev.empty()) co_fold_dev(w, g);
        if (!g.tg.empty()) co_fold_tg(w, g);
    }
}

void co_reset_threadgroup(Worker& w, uint32_t nsg) {
    if (w.co.size() < nsg) w.co.resize(nsg);
    for (SgCo& g : w.co) std::fill(g.occ.begin(), g.occ.end(), 0u);
}

// The execution number of this lane's access at `pc`, and the entry key.
inline uint64_t co_key(Worker& w, SgCo& g, uint64_t pc) {
    auto it = w.pcid.find(pc);
    uint32_t id;
    if (it == w.pcid.end()) {
        id = (uint32_t)w.pcid.size();
        w.pcid.emplace(pc, id);
    } else {
        id = it->second;
    }
    if (g.occ.size() < (size_t)(id + 1) * 32) g.occ.resize((size_t)(id + 1) * 32, 0u);
    uint32_t occ = g.occ[(size_t)id * 32 + (w.lane & 31)]++;
    return ((uint64_t)id << 32) | occ;
}

void co_note_dev(Worker& w, uint8_t buf, uint64_t first, uint64_t last, uint64_t pc) {
    if (w.sg >= w.co.size()) w.co.resize(w.sg + 1);
    SgCo& g = w.co[w.sg];
    uint64_t key = co_key(w, g, pc);
    auto it = g.dev_idx.find(key);
    CoDev* e;
    if (it == g.dev_idx.end()) {
        if (g.dev.size() >= kCoCap) {
            co_fold_dev(w, g);
            w.co_overflows++;
        }
        g.dev_idx.emplace(key, (uint32_t)g.dev.size());
        g.dev.emplace_back();
        e = &g.dev.back();
        e->buf = buf;
        e->n = 0;
        e->extra = 0;
        e->spill = 0;
    } else {
        e = &g.dev[it->second];
    }
    auto at = [&](uint32_t i) -> uint32_t& {
        return i < kCoInline ? e->lines[i] : g.spill[e->spill - 1][i - kCoInline];
    };
    for (uint64_t l = first; l <= last; l++) {
        bool dup = false;
        for (uint32_t i = 0; i < e->n; i++)
            if (at(i) == (uint32_t)l) {
                dup = true;
                break;
            }
        if (dup) continue;
        if (e->n >= kCoLines) {
            e->extra++;
            continue;
        }
        if (e->n == kCoInline && !e->spill) {
            g.spill.emplace_back();
            e->spill = (uint32_t)g.spill.size();
        }
        at(e->n++) = (uint32_t)l;
    }
}

void co_note_tg(Worker& w, uint64_t off, unsigned n, uint64_t pc) {
    if (w.sg >= w.co.size()) w.co.resize(w.sg + 1);
    SgCo& g = w.co[w.sg];
    uint64_t key = co_key(w, g, pc);
    auto it = g.tg_idx.find(key);
    CoTg* e;
    if (it == g.tg_idx.end()) {
        if (g.tg.size() >= kCoCap / 4) {
            co_fold_tg(w, g);
            w.co_overflows++;
        }
        g.tg_idx.emplace(key, (uint32_t)g.tg.size());
        g.tg.emplace_back();
        e = &g.tg.back();
        e->n = 0;
    } else {
        e = &g.tg[it->second];
    }
    for (uint64_t wi = off >> 2; wi <= (off + n - 1) >> 2; wi++) {
        bool dup = false;
        for (uint32_t i = 0; i < e->n; i++)
            if (e->words[i] == (uint32_t)wi) {
                dup = true;
                break;
            }
        if (!dup && e->n < kCoWords) e->words[e->n++] = (uint32_t)wi;
    }
}

// ============================================================================
// Access handling
// ============================================================================
inline void bump_lines(uint64_t*& bm, uint64_t nbits, uint64_t first, uint64_t last) {
    if (!bm) {
        bm = (uint64_t*)calloc((nbits + 63) / 64, 8);
        if (!bm) return;
    }
    for (uint64_t l = first; l <= last && l < nbits; l++) bm[l >> 6] |= 1ull << (l & 63);
}

void buffer_access(Worker& w, Region& R, uintptr_t a, unsigned n, bool wr, uint64_t pc, uint32_t fl) {
    const Binding* b = nullptr;
    for (uint32_t i = 0; i < R.bind_count; i++) {
        const Binding& c = g_binds[R.bind_first + i];
        if (a >= c.ptr && a < c.ptr + c.size) {
            b = &c;
            break;
        }
    }
    if (!b) return;  // not bound in this dispatch (e.g. reached through an argument buffer)
    if (fl & MSL_TRACE_LINES) {
        BufStat& s = w.bs[b->index];
        (wr ? s.wr : s.rd) += n;
        uint64_t nlines = ((R.hi - R.lo) + 127) >> 7;
        uint64_t off = a - R.lo;
        bump_lines(wr ? s.lw : s.lr, nlines, off >> 7, (off + n - 1) >> 7);
        s.nbits = nlines;
        if (w.in_tg) co_note_dev(w, (uint8_t)b->index, off >> 7, (off + n - 1) >> 7, pc);
    }
    if ((fl & MSL_CHECK_RACES) && w.in_tg) device_race(w, R, *b, a, n, wr, pc);
}

void emit_arena_oob(Worker& w, uintptr_t a, unsigned n, bool wr, uint64_t pc) {
    Diag* d = emit_oob(w, S_THREADGROUP, -1, (int64_t)a - (int64_t)w.arena_lo, n, wr, w.arena_hi - w.arena_lo, true, pc);
    if (!d || w.tgr.empty()) return;
    // Name the array the access overflowed (or underflowed): the nearest one, the earlier on a tie.
    const int64_t off = (int64_t)a - (int64_t)w.arena_lo;
    const TgReg* best = nullptr;
    uint64_t best_d = ~0ull;
    for (const TgReg& r : w.tgr) {
        uint64_t dist = off < (int64_t)r.off ? r.off - (uint64_t)off
                        : (uint64_t)off >= r.off + r.size ? (uint64_t)off - (r.off + r.size) + 1 : 0;
        if (dist < best_d) { best_d = dist; best = &r; }
    }
    if (!best) return;
    std::string body = "\"array\":";
    json::escape_into(body, best->name, strlen(best->name));
    body += ",\"array_offset\":" + std::to_string(off - (int64_t)best->off) + ",\"array_size\":" + std::to_string(best->size);
    d->detail = body;
}

void emit_uninit(Worker& w, uint64_t off, unsigned n, uint64_t pc) {
    DKey k;
    k.kind = K_UNINIT;
    k.space = S_THREADGROUP;
    k.pc = pc;
    bool created;
    Diag* d = find_or_add(w, k, &created);
    if (!d || !created) return;
    d->sev = 0;
    d->offset = (int64_t)off;
    d->has_offset = true;
    d->bytes = n;
    d->access = 1;
    d->size = w.arena_hi - w.arena_lo;
    d->has_size = true;
    fill_thread(w, *d);
}

void arena_access(Worker& w, uintptr_t a, unsigned n, bool wr, uint64_t pc, uint32_t fl) {
    const bool atomic = w.atomic_depth > 0;
    if (!atomic && (fl & MSL_TRACE_LINES)) {
        (wr ? w.tg_wr : w.tg_rd) += n;
        if (w.in_tg && a >= w.arena_lo && a + n <= w.arena_hi) co_note_tg(w, a - w.arena_lo, n, pc);
    }
    if (!w.cells || !w.in_tg || !(fl & (MSL_CHECK_BOUNDS | MSL_CHECK_RACES | MSL_CHECK_UNINIT))) return;
    const uint64_t off = a - w.arena_lo;
    const uint64_t w0 = off >> 2, w1 = (off + n - 1) >> 2;
    // Bounds apply to atomic accesses too (a histogram bin past the end is the classic bug).
    const bool check_alloc = (fl & MSL_CHECK_BOUNDS) && w.nregions;
    if (!(fl & (MSL_CHECK_RACES | MSL_CHECK_UNINIT)) || atomic) {
        // Cheap path: allocation check; and, for atomics, init bits (a read-modify-write also reports
        // a read of never-written memory: a forgotten counter initialisation).
        if (check_alloc) {
            for (uint64_t wi = w0; wi <= w1 && wi < w.ncells; wi++) {
                if (w.agen[wi] != w.gen) {
                    emit_arena_oob(w, a, n, wr, pc);
                    break;
                }
            }
        }
        if (atomic && wr) {
            bool uninit_done = false;
            for (uint64_t wi = w0; wi <= w1 && wi < w.ncells; wi++) {
                uint64_t wstart = wi * 4;
                uint32_t lo_b = (uint32_t)(std::max<uint64_t>(off, wstart) - wstart);
                uint32_t hi_b = (uint32_t)(std::min<uint64_t>(off + n, wstart + 4) - wstart);
                TCell& cell = w.cells[wi];
                if (cell.gen != w.gen) {
                    memset(&cell, 0, sizeof cell);
                    cell.gen = w.gen;
                    cell.c.a.tid2 = cell.c.b.tid2 = kNoTid;
                }
                const uint8_t m = (uint8_t)(((1u << hi_b) - 1) & ~((1u << lo_b) - 1));
                if (w.rmw && (fl & MSL_CHECK_UNINIT) && (cell.init & m) != m && !uninit_done &&
                    (!check_alloc || w.agen[wi] == w.gen)) {
                    uninit_done = true;
                    emit_uninit(w, wstart + lo_b, n, pc);
                }
                cell.init |= m;
            }
        }
        return;
    }
    Ctx c;
    c.tid = w.tid;
    c.sg = (uint8_t)std::min<uint32_t>(w.sg, 255);
    c.ep = w.tg_epoch;
    c.se = w.sg < w.se.size() ? w.se[w.sg] : 1;
    Hits hits;
    bool alloc_done = false, uninit_done = false;
    const bool whole = (off & 3) == 0 && (n & 3) == 0;  // every word fully covered
    for (uint64_t wi = w0; wi <= w1 && wi < w.ncells; wi++) {
        uint8_t m = 0xF;
        uint32_t lo_b = 0;
        const uint64_t wstart = wi * 4;
        if (!whole) {
            lo_b = (uint32_t)(std::max<uint64_t>(off, wstart) - wstart);
            uint32_t hi_b = (uint32_t)(std::min<uint64_t>(off + n, wstart + 4) - wstart);
            m = (uint8_t)(((1u << hi_b) - 1) & ~((1u << lo_b) - 1));
        }
        TCell& cell = w.cells[wi];
        if (cell.gen != w.gen) {
            memset(&cell, 0, sizeof cell);
            cell.gen = w.gen;
            cell.c.a.tid2 = cell.c.b.tid2 = kNoTid;
        }
        if (check_alloc && !alloc_done && w.agen[wi] != w.gen) {
            alloc_done = true;
            emit_arena_oob(w, a, n, wr, pc);
        }
        if (wr) {
            cell.init |= m;
        } else if ((fl & MSL_CHECK_UNINIT) && (cell.init & m) != m && !uninit_done) {
            uninit_done = true;
            emit_uninit(w, wstart + lo_b, n, pc);
        }
        if (!(fl & MSL_CHECK_RACES)) continue;
        const uint32_t hoff = (uint32_t)(wstart + lo_b);
        if (cell.split == 0 && m == 0xF) {
            if (wr) core_write(cell.c, c, pc, hits, hoff);
            else core_read(cell.c, c, pc, hits, hoff);
            continue;
        }
        if (cell.split == 0) {
            w.subs.emplace_back();
            SubCell& nsc = w.subs.back();
            for (int b = 0; b < 4; b++) nsc.c[b] = cell.c;  // the word's state applies to every byte
            cell.split = (uint32_t)w.subs.size();
        }
        SubCell& sc = w.subs[cell.split - 1];
        for (int b = 0; b < 4; b++)
            if (m & (1u << b)) {
                if (wr) core_write(sc.c[b], c, pc, hits, hoff);
                else core_read(sc.c[b], c, pc, hits, hoff);
            }
    }
    if (hits.raw.set) emit_tg_hit(w, hits.raw, H_RAW, pc);
    if (hits.war.set) emit_tg_hit(w, hits.war, H_WAR, pc);
    if (hits.waw.set) emit_tg_hit(w, hits.waw, H_WAW, pc);
}

__attribute__((noinline)) void on_access(uint16_t id, uintptr_t a, unsigned n, bool wr, uint64_t pc) {
    Region* R;
    if (id == kAmbiguous) {
        R = scan_regions(a);
        if (!R) return;
    } else {
        R = &g_regions[id];
        if (a < R->elo || a >= R->ehi) return;  // shares the page with something else
    }
    const uint32_t fl = g_flags;
    if (R->kind == R_BUFFER) {
        if (a < R->lo || a + n > R->hi) {
            if (fl & MSL_CHECK_BOUNDS) device_oob(cur(), *R, a, n, wr, pc);
            return;
        }
        if (!(fl & (MSL_CHECK_RACES | MSL_TRACE_LINES))) return;
        Worker& w = cur();
        if (w.atomic_depth) return;
        buffer_access(w, *R, a, n, wr, pc, fl);
    } else if (R->kind == R_ARENA) {
        Worker& w = cur();
        if (R->owner != &w) return;
        if (a < R->lo || a + n > R->hi) {
            if (fl & MSL_CHECK_BOUNDS) emit_arena_oob(w, a, n, wr, pc);
            return;
        }
        arena_access(w, a, n, wr, pc, fl);
    }
}

// The region an address belongs to (page map plus extent check), or null.
Region* region_at(uintptr_t a) {
    uint16_t id = lookup(a);
    if (!id) return nullptr;
    if (id == kAmbiguous) return scan_regions(a);
    Region* R = &g_regions[id];
    return (a >= R->elo && a < R->ehi) ? R : nullptr;
}

// An access whose address derives from a pointer into bound buffer B (the IR pass names that base)
// but lands in a different mapping: an index so large it jumped over the redzone. Reported against
// B. Returns true when it is one, so the caller does not also treat the bytes as a valid access of
// the buffer they landed in.
bool base_escape(uintptr_t a, uintptr_t base, unsigned n, bool wr, uint64_t pc) {
    Region* RB = region_at(base);
    if (!RB || RB->kind != R_BUFFER || base < RB->lo || base > RB->hi) return false;
    Region* RP = region_at(a);
    if (!RP || RP == RB) return false;
    Worker& w = cur();
    const Binding* b = nearest_binding(*RB, base);
    int64_t off = (int64_t)a - (int64_t)(b ? b->ptr : RB->lo);
    Diag* d = emit_oob(w, S_DEVICE, b ? b->index : -1, off, n, wr, b ? b->size : RB->hi - RB->lo, true, pc);
    if (d) d->detail = "\"message\":\"the address derives from a pointer into this buffer but lands in another one\"";
    return true;
}

}  // namespace
}  // namespace det
}  // namespace msl

// ============================================================================
// Sanitizer-coverage callbacks. Signatures confirmed against clang 18: each takes
// the address of the access; the access size is in the name; the PC is the
// callback's return address. Compile modules with
//   -fsanitize-coverage=func,trace-loads,trace-stores
// (trace-loads/trace-stores alone instrument nothing).
// ============================================================================
#define MSL_COV(NAME, N, WR)                                                                \
    extern "C" __attribute__((visibility("default"))) void NAME(void* p) {                  \
        if (__builtin_expect(!::msl::det::g_active.load(std::memory_order_relaxed), 1))     \
            return;                                                                         \
        uintptr_t a = (uintptr_t)p;                                                         \
        uint16_t id = ::msl::det::lookup(a);                                                \
        if (__builtin_expect(id == 0, 1)) return;                                           \
        ::msl::det::on_access(id, a, N, WR, (uint64_t)(uintptr_t)__builtin_return_address(0)); \
    }
MSL_COV(__sanitizer_cov_load1, 1, false)
MSL_COV(__sanitizer_cov_load2, 2, false)
MSL_COV(__sanitizer_cov_load4, 4, false)
MSL_COV(__sanitizer_cov_load8, 8, false)
MSL_COV(__sanitizer_cov_load16, 16, false)
MSL_COV(__sanitizer_cov_store1, 1, true)
MSL_COV(__sanitizer_cov_store2, 2, true)
MSL_COV(__sanitizer_cov_store4, 4, true)
MSL_COV(__sanitizer_cov_store8, 8, true)
MSL_COV(__sanitizer_cov_store16, 16, true)

namespace msl {
namespace det {
namespace {

// ============================================================================
// SIGSEGV handler: accesses that run past a redzone onto a guard page
// ============================================================================
struct sigaction g_old_segv;
struct sigaction g_old_bus;
std::atomic<bool> g_handler_installed{false};
thread_local bool tl_altstack = false;

void write_stderr(const char* s) {
    ssize_t r = write(2, s, strlen(s));
    (void)r;
}

uintptr_t fault_pc(void* uc) {
    ucontext_t* u = (ucontext_t*)uc;
#if defined(__x86_64__)
    return (uintptr_t)u->uc_mcontext.gregs[REG_RIP];
#elif defined(__aarch64__)
    return (uintptr_t)u->uc_mcontext.pc;
#else
    (void)u;
    return 0;
#endif
}
int fault_is_write(void* uc) {  // 1 write, 0 read, -1 unknown
#if defined(__x86_64__)
    ucontext_t* u = (ucontext_t*)uc;
    return (u->uc_mcontext.gregs[REG_ERR] & 2) ? 1 : 0;
#else
    (void)uc;
    return -1;
#endif
}

thread_local bool tl_in_handler = false;

void segv_handler(int sig, siginfo_t* si, void* uc) {
    if (tl_in_handler) {  // reached again through a handler chain that loops back to us
        signal(sig, SIG_DFL);
        return;
    }
    tl_in_handler = true;
    uintptr_t fa = (uintptr_t)si->si_addr;
    // Which region's guard page is this? The nearest region within kGuardSpan of its extent.
    Region* hit = nullptr;
    bool below = false;
    uintptr_t best = ~(uintptr_t)0;
    for (uint16_t i = 1; i < g_next_id; i++) {
        Region& r = g_regions[i];
        if (r.kind == R_FREE) continue;
        uintptr_t dist;
        bool bl = false;
        if (fa < r.elo) { dist = r.elo - fa; bl = true; }
        else if (fa >= r.ehi) dist = fa - r.ehi + 1;
        else dist = 0;
        if (dist <= kGuardSpan && dist < best) { best = dist; hit = &r; below = bl; }
    }
    Worker* w = (tl.w && tl.gen == g_gen.load(std::memory_order_relaxed)) ? tl.w : nullptr;
    char msg[512];
    if (hit && w) {
        const int wr = fault_is_write(uc);
        if (hit->kind == R_BUFFER) {
            const Binding* b = nearest_binding(*hit, fa);
            int64_t off = b ? (int64_t)fa - (int64_t)b->ptr : (int64_t)fa - (int64_t)hit->lo;
            emit_oob(*w, S_DEVICE, b ? b->index : -1, off, 0, wr == 1, b ? b->size : hit->hi - hit->lo, true,
                     fault_pc(uc), true, fa);
            snprintf(msg, sizeof msg,
                     "metalemu: SIGSEGV at %p: guard page %s buffer %d (offset %lld, %s); kernel %s, "
                     "threadgroup %u thread %u, pc %p\n",
                     (void*)fa, below ? "before" : "after", b ? b->index : -1, (long long)off,
                     wr == 1 ? "write" : (wr == 0 ? "read" : "access"), g_kernel.c_str(), w->tg, w->tid,
                     (void*)fault_pc(uc));
        } else {
            int64_t off = (int64_t)fa - (int64_t)hit->lo;
            emit_oob(*w, S_THREADGROUP, -1, off, 0, wr == 1, hit->hi - hit->lo, true, fault_pc(uc), true, fa);
            snprintf(msg, sizeof msg,
                     "metalemu: SIGSEGV at %p: guard page of the threadgroup arena (offset %lld); kernel %s, "
                     "threadgroup %u thread %u, pc %p\n",
                     (void*)fa, (long long)off, g_kernel.c_str(), w->tg, w->tid, (void*)fault_pc(uc));
        }
    } else {
        if (w) {
            DKey k;
            k.kind = K_FAULT;
            k.pc = fault_pc(uc);
            bool created;
            Diag* d = find_or_add(*w, k, &created);
            if (d && created) {
                d->sev = 1;
                d->addr = fa;
                d->has_addr = true;
                d->pc_exact = true;
                fill_thread(*w, *d);
                d->detail = fa < 4096 ? "\"message\":\"null pointer dereference in kernel code (an unbound buffer?)\""
                                      : "\"message\":\"memory fault in kernel code\"";
            }
        }
        snprintf(msg, sizeof msg, "metalemu: SIGSEGV at %p, not in a known guard page (pc %p, kernel %s)\n",
                 (void*)fa, (void*)fault_pc(uc), g_kernel.c_str());
    }
    write_stderr(msg);
    if (w && w->recovery) {
        tl_in_handler = false;
        siglongjmp(*w->recovery, 1);
    }
    // No way back: chain to whoever had the signal before us (default: die).
    const struct sigaction& old = sig == SIGBUS ? g_old_bus : g_old_segv;
    if ((old.sa_flags & SA_SIGINFO) && old.sa_sigaction) {
        old.sa_sigaction(sig, si, uc);
    } else if (!(old.sa_flags & SA_SIGINFO) && old.sa_handler != SIG_DFL && old.sa_handler != SIG_IGN) {
        old.sa_handler(sig);
    } else {
        signal(sig, SIG_DFL);  // returning re-executes the faulting instruction: death with the message above
    }
    tl_in_handler = false;
}

}  // namespace

void prepare_thread() {
    if (tl_altstack) return;
    tl_altstack = true;
    stack_t cur_st;
    if (sigaltstack(nullptr, &cur_st) == 0 && !(cur_st.ss_flags & SS_DISABLE)) return;  // someone set one
    const size_t sz = 256 * 1024;
    void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return;
    stack_t ss;
    ss.ss_sp = p;
    ss.ss_size = sz;
    ss.ss_flags = 0;
    sigaltstack(&ss, nullptr);
}

void install_fault_handler() {
    bool expect = false;
    if (!g_handler_installed.compare_exchange_strong(expect, true)) return;
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = segv_handler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, &g_old_segv);
    sigaction(SIGBUS, &sa, &g_old_bus);
}

void set_recovery(sigjmp_buf* jb) { cur().recovery = jb; }

// ============================================================================
// det:: API
// ============================================================================
namespace {
thread_local std::string tl_report;
}  // namespace

const std::string& last_report() { return tl_report; }

void register_buffer(void* base, size_t size, size_t redzone) {
    std::lock_guard<std::mutex> lk(g_mu);
    uintptr_t lo = (uintptr_t)base;
    // Re-registration of the same base replaces the old record.
    for (uint16_t i = 1; i < g_next_id; i++) {
        Region& r = g_regions[i];
        if (r.kind == R_BUFFER && r.lo == lo) {
            free_region(i);
            break;
        }
    }
    alloc_region(R_BUFFER, lo, lo + size, redzone, nullptr);
}

void unregister_buffer(void* base) {
    std::lock_guard<std::mutex> lk(g_mu);
    uintptr_t lo = (uintptr_t)base;
    for (uint16_t i = 1; i < g_next_id; i++) {
        Region& r = g_regions[i];
        if (r.kind == R_BUFFER && r.lo == lo) {
            free_region(i);
            return;
        }
    }
}

namespace {
void release_dispatch_state() {
    // Caller holds g_mu. Frees shadows, clears bindings, retires workers to the pool.
    for (uint16_t i = 1; i < g_next_id; i++) {
        Region& r = g_regions[i];
        if (r.kind == R_FREE) continue;
        DCell* s = r.dsh.exchange(nullptr);
        if (s) {
            size_t words = (r.hi - r.lo + 3) / 4;
            munmap(s, (words * sizeof(DCell) + 4095) & ~(size_t)4095);
        }
        r.dsh_failed.store(false);
        r.bind_first = r.bind_count = 0;
    }
    if (g_sub_base) {
        munmap(g_sub_base, kSubPoolEntries * 4 * sizeof(DCell));
        g_sub_base = nullptr;
    }
    g_sub_next.store(0);
    g_shadow_bytes.store(0);
    for (Worker* w : g_workers) {
        if (w->arena_id) {
            free_region(w->arena_id);
            w->arena_id = 0;
        }
        for (BufStat& b : w->bs) {
            free(b.lr);
            free(b.lw);
        }
        w->bs.clear();
        w->diags.clear();
        w->subs.clear();
        g_pool.push_back(w);
    }
    g_workers.clear();
}
}  // namespace

void begin_dispatch(const DispatchInfo& info) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_active.store(false);
    release_dispatch_state();  // leftovers from a dispatch that never ended
    g_gen.fetch_add(1);
    {
        std::lock_guard<std::mutex> hk(g_hb_mu);
        g_hb_loc.clear();
    }
    g_flags = info.flags;
    g_kernel = info.kernel ? info.kernel : "";
    for (int i = 0; i < 3; i++) {
        g_grid[i] = info.grid_tgs[i];
        g_tgsize[i] = info.tg_size[i];
    }
    g_nbuffers = info.nbuffers;
    const char* cap = getenv("MSL_RACE_SHADOW_MB");
    g_shadow_cap = (cap && atoll(cap) > 0 ? (uint64_t)atoll(cap) : kDefaultShadowMB) << 20;

    // Bind buffer indices to regions.
    g_idx.assign(info.nbuffers, Idx());
    std::vector<std::vector<Binding>> per_region(g_next_id);
    for (uint32_t i = 0; i < info.nbuffers; i++) {
        uintptr_t p = (uintptr_t)info.buffers[i];
        if (!p) continue;
        uint64_t sz = info.buffer_sizes ? info.buffer_sizes[i] : 0;
        uint16_t id = lookup(p);
        Region* r = nullptr;
        if (id == kAmbiguous) r = scan_regions(p);
        else if (id) r = &g_regions[id];
        if (!r || r->kind != R_BUFFER || p < r->lo || p > r->hi) continue;
        uint16_t rid = (uint16_t)(r - g_regions);
        g_idx[i] = Idx{p, sz, rid};
        per_region[rid].push_back(Binding{(int32_t)i, p, sz});
    }
    g_binds.clear();
    for (uint16_t id = 1; id < g_next_id; id++) {
        Region& r = g_regions[id];
        r.bind_first = (uint32_t)g_binds.size();
        r.bind_count = (uint32_t)per_region[id].size();
        for (const Binding& b : per_region[id]) g_binds.push_back(b);
    }
    if (info.flags & MSL_CHECK_BOUNDS) install_fault_handler();
    prepare_thread();
    g_active.store((info.flags & kCheckMask) != 0, std::memory_order_release);
}

void begin_threadgroup(uint32_t tg_linear, void* arena, size_t arena_size, size_t redzone,
                       uint32_t nthreads) {
    Worker& w = cur();
    prepare_thread();
    w.tg = tg_linear;
    w.in_tg = true;
    w.nthreads = nthreads;
    w.atomic_depth = 0;
    w.tg_epoch = w.dev_epoch = 1;
    w.hb_sub.assign(nthreads + 1, 0);
    w.hb_on = false;
    w.hb_T.clear();
    w.hb_P.clear();
    w.hb_seen.clear();
    w.hb_rel.clear();
    w.tid = w.sg = w.lane = 0;
    w.se.assign((size_t)(nthreads + 31) / 32 + 1, 1);
    if (g_flags & MSL_TRACE_LINES) co_reset_threadgroup(w, (nthreads + 31) / 32 + 1);
    w.nregions = 0;
    w.tgr.clear();
    w.subs.clear();
    if (!g_active.load(std::memory_order_relaxed)) return;
    uintptr_t lo = (uintptr_t)arena;
    if (!w.arena_id || w.arena_lo != lo || w.arena_hi != lo + arena_size || w.arena_rz != redzone) {
        std::lock_guard<std::mutex> lk(g_mu);
        if (w.arena_id) free_region(w.arena_id);
        w.arena_lo = lo;
        w.arena_hi = lo + arena_size;
        w.arena_rz = redzone;
        w.arena_id = arena ? alloc_region(R_ARENA, lo, lo + arena_size, redzone, &w) : 0;
        size_t need = arena_size / 4 + 2;
        if ((g_flags & (MSL_CHECK_BOUNDS | MSL_CHECK_RACES | MSL_CHECK_UNINIT)) && need > w.ncells) {
            free(w.cells);
            free(w.agen);
            w.cells = (TCell*)calloc(need, sizeof(TCell));
            w.agen = (uint32_t*)calloc(need, sizeof(uint32_t));
            w.ncells = (w.cells && w.agen) ? need : 0;
            w.gen = 0;
        }
    }
    if (++w.gen == 0) {
        if (w.cells) memset(w.cells, 0, w.ncells * sizeof(TCell));
        if (w.agen) memset(w.agen, 0, w.ncells * sizeof(uint32_t));
        w.gen = 1;
    }
}

void end_threadgroup() {
    Worker& w = cur();
    if (g_flags & MSL_TRACE_LINES) co_fold_all(w);
    w.in_tg = false;
    w.atomic_depth = 0;
}

void tg_region(void* base, size_t size, const char* name) {
    Worker& w = cur();
    if (!w.cells || !size) return;
    uintptr_t a = (uintptr_t)base;
    if (a < w.arena_lo || a + size > w.arena_hi) return;
    w.nregions++;
    w.tgr.push_back(TgReg{a - w.arena_lo, size, name ? name : ""});
    uint64_t w0 = (a - w.arena_lo) >> 2, w1 = (a - w.arena_lo + size - 1) >> 2;
    for (uint64_t wi = w0; wi <= w1 && wi < w.ncells; wi++) w.agen[wi] = w.gen;
}

void set_current_thread(uint32_t tid_in_tg, uint32_t simdgroup, uint32_t lane) {
    Worker& w = cur();
    w.tid = tid_in_tg;
    w.sg = simdgroup;
    w.lane = lane;
    if (__builtin_expect(simdgroup >= w.se.size(), 0)) w.se.resize(simdgroup + 1, 1);
}

void on_threadgroup_barrier(uint32_t flags) {
    Worker& w = cur();
    if (g_flags & MSL_TRACE_LINES) co_fold_all(w);
    if (flags & rt::MEM_THREADGROUP) w.tg_epoch++;
    if (flags & rt::MEM_DEVICE) {
        if (w.dev_epoch < kEpochMax) w.dev_epoch++;
    }
    // Knowledge a thread acquired now holds for the whole threadgroup. Any threadgroup barrier carries it,
    // whichever memory it orders: erisinky's last_tg() acquires in thread 0 and then runs
    // threadgroup_barrier(mem_threadgroup) before the other threads read the partials.
    if (!w.hb_P.empty()) {
        for (auto& kv : w.hb_P) clk_join(w.hb_T, kv.second);
        w.hb_P.clear();
    }
}

void on_simdgroup_barrier(uint32_t simdgroup, uint32_t flags) {
    Worker& w = cur();
    if ((g_flags & MSL_TRACE_LINES) && simdgroup < w.co.size()) {
        SgCo& g = w.co[simdgroup];
        if (!g.dev.empty()) co_fold_dev(w, g);
        if (!g.tg.empty()) co_fold_tg(w, g);
    }
    if (!(flags & rt::MEM_THREADGROUP)) return;
    if (simdgroup >= w.se.size()) w.se.resize(simdgroup + 1, 1);
    w.se[simdgroup]++;
}


void hb_pre(const void* addr, uint32_t op, uint32_t order) {
    Worker& w = cur();
    if (!hb_enabled(w)) return;
    const uint32_t t = std::min<uint32_t>(w.tid, 0xFFF);
    if (op == 3) {  // device-scope device fence
        if (ord_release(order)) {
            w.hb_rel[t] = hb_snapshot(w, t);
            hb_bump(w, t);
        }
        if (ord_acquire(order)) {
            auto it = w.hb_seen.find(t);
            if (it != w.hb_seen.end() && !it->second.empty()) {
                clk_join(w.hb_P[t], it->second);
                hb_refresh(w);
            }
        }
        return;
    }
    if ((op != 1 && op != 2) || !hb_device_addr(addr)) return;
    Clk pub;
    if (ord_release(order)) {
        pub = hb_snapshot(w, t);
        hb_bump(w, t);
    } else {
        auto it = w.hb_rel.find(t);
        if (it != w.hb_rel.end()) pub = it->second;
    }
    std::lock_guard<std::mutex> lk(g_hb_mu);
    if (op == 2) {
        if (!pub.empty()) clk_join(g_hb_loc[(uintptr_t)addr], pub);
    } else if (pub.empty()) {
        g_hb_loc.erase((uintptr_t)addr);
    } else {
        g_hb_loc[(uintptr_t)addr] = std::move(pub);
    }
}

void hb_post(const void* addr, uint32_t op, uint32_t order) {
    if (op != 0 && op != 2) return;
    Worker& w = cur();
    if (!hb_enabled(w) || !hb_device_addr(addr)) return;
    Clk got;
    {
        std::lock_guard<std::mutex> lk(g_hb_mu);
        auto it = g_hb_loc.find((uintptr_t)addr);
        if (it == g_hb_loc.end()) return;
        got = it->second;
    }
    const uint32_t t = std::min<uint32_t>(w.tid, 0xFFF);
    if (ord_acquire(order)) {
        clk_join(w.hb_P[t], got);
        hb_refresh(w);
    }
    clk_join(w.hb_seen[t], got);
}

void atomic_enter() { cur().atomic_depth++; }
void atomic_exit() {
    Worker& w = cur();
    if (w.atomic_depth) w.atomic_depth--;
}

void report(const char* kind, Severity sev, const rt::Site& site, const std::string& detail) {
    Worker& w = cur();
    DKey k;
    k.kind = intern_kind(kind ? kind : "unknown");
    k.file = intern_file(site.file);
    k.line = site.line;
    k.col = site.column;
    bool created;
    Diag* d = find_or_add(w, k, &created);
    if (!d || !created) return;
    d->sev = sev == Severity::error ? 1 : 0;
    d->detail = detail;
    fill_thread(w, *d);
}

// ============================================================================
// end_dispatch: merge workers, build the report
// ============================================================================
namespace {

int kind_rank(uint16_t k) { return k; }

void write_diag(json::Writer& j, const DKey& k, const Diag& d) {
    j.begin_obj();
    j.key("kind").str(kind_name(k.kind));
    j.key("severity").str(d.sev ? "error" : "warning");
    if (k.cls) j.key("class").str(kClsNames[k.cls]);
    if (k.hazard) j.key("hazard").str(kHazardNames[k.hazard]);
    if (k.space) j.key("space").str(kSpaceNames[k.space]);
    if (k.space == S_DEVICE && (k.kind == K_OOB || k.kind == K_RACE)) {
        if (k.buffer >= 0) j.key("buffer").i64(k.buffer);
        else j.key("buffer").null();
    }
    if (k.pc) j.key("site_pc").hex(k.pc);
    if (k.pc2) j.key("other_pc").hex(k.pc2);
    if (d.pc_exact) j.key("pc_exact").boolean(true);
    if (k.file) {
        j.key("file").str(file_name(k.file));
        j.key("line").u64(k.line);
    }
    if (k.kind == K_RACE) {
        j.key("threads").begin_arr();
        if (d.tid >= 0) j.u64((uint64_t)d.tid); else j.null();
        if (d.tid2 >= 0) j.u64((uint64_t)d.tid2); else j.null();
        j.end_arr();
        if (k.space == S_DEVICE) {
            j.key("threadgroups").begin_arr();
            if (d.tg >= 0) j.u64((uint64_t)d.tg); else j.null();
            if (d.tg2 >= 0) j.u64((uint64_t)d.tg2); else j.null();
            j.end_arr();
        } else if (d.tg >= 0) {
            j.key("threadgroup").u64((uint64_t)d.tg);
        }
    } else {
        if (d.tid >= 0) j.key("threads").begin_arr().u64((uint64_t)d.tid).end_arr();
        if (d.tg >= 0) j.key("threadgroup").u64((uint64_t)d.tg);
    }
    if (d.has_offset) j.key("offset").i64(d.offset);
    if (d.bytes) j.key("bytes").u64(d.bytes);
    if (d.access) j.key("access").str(d.access == 2 ? "write" : "read");
    if (d.has_size) j.key("size").u64(d.size);
    if (d.guard) j.key("guard").boolean(true);
    if (d.has_addr) j.key("address").hex(d.addr);
    j.members(d.detail);
    j.key("count").u64(d.count);
    j.end_obj();
}

}  // namespace

void end_dispatch(const std::string& counters_json) {
    g_active.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lk(g_mu);

    // ---- merge diagnostics ----
    std::unordered_map<DKey, Diag, DKeyHash> merged;
    uint64_t dropped = 0;
    uint64_t tg_rd = 0, tg_wr = 0, tg_sa = 0, tg_conf = 0, co_ovf = 0;
    for (Worker* w : g_workers) {
        dropped += w->dropped;
        tg_rd += w->tg_rd;
        tg_wr += w->tg_wr;
        tg_sa += w->tg_sa;
        tg_conf += w->tg_conf;
        co_ovf += w->co_overflows;
        for (auto& kv : w->diags) {
            auto it = merged.find(kv.first);
            if (it == merged.end()) {
                merged.emplace(kv.first, kv.second);
            } else {
                Diag& m = it->second;
                uint64_t cnt = m.count + kv.second.count;
                if (std::make_pair(kv.second.order_tg, kv.second.order_seq) <
                    std::make_pair(m.order_tg, m.order_seq))
                    m = kv.second;
                m.count = cnt;
            }
        }
    }
    std::vector<std::pair<DKey, Diag>> diags(merged.begin(), merged.end());
    std::sort(diags.begin(), diags.end(), [](const auto& a, const auto& b) {
        const DKey &x = a.first, &y = b.first;
        if (x.kind != y.kind) return kind_rank(x.kind) < kind_rank(y.kind);
        if (x.space != y.space) return x.space < y.space;
        if (x.buffer != y.buffer) return x.buffer < y.buffer;
        if (x.hazard != y.hazard) return x.hazard < y.hazard;
        if (x.cls != y.cls) return x.cls < y.cls;
        if (x.pc != y.pc) return x.pc < y.pc;
        if (x.pc2 != y.pc2) return x.pc2 < y.pc2;
        if (x.file != y.file) return x.file < y.file;
        if (x.line != y.line) return x.line < y.line;
        return x.sign < y.sign;
    });
    bool ok = true;
    for (auto& d : diags)
        if (d.second.sev) ok = false;

    // ---- per-buffer line counters ----
    json::Writer buffers;
    buffers.begin_obj();
    if (g_flags & MSL_TRACE_LINES) {
        std::vector<uint64_t> acc_r, acc_w;
        for (uint32_t i = 0; i < g_nbuffers; i++) {
            if (!g_idx[i].region) continue;
            uint64_t rd = 0, wr = 0, nbits = 0, sa = 0, sl = 0;
            for (Worker* w : g_workers) {
                if (i >= w->bs.size()) continue;
                sa += w->bs[i].sa;
                sl += w->bs[i].sl;
                rd += w->bs[i].rd;
                wr += w->bs[i].wr;
                nbits = std::max(nbits, w->bs[i].nbits);
            }
            uint64_t nw = (nbits + 63) / 64;
            acc_r.assign(nw, 0);
            acc_w.assign(nw, 0);
            for (Worker* w : g_workers) {
                if (i >= w->bs.size()) continue;
                const BufStat& s = w->bs[i];
                for (uint64_t k = 0; s.lr && k < (s.nbits + 63) / 64; k++) acc_r[k] |= s.lr[k];
                for (uint64_t k = 0; s.lw && k < (s.nbits + 63) / 64; k++) acc_w[k] |= s.lw[k];
            }
            uint64_t lr = 0, lw = 0, span = 0;
            {   // address span of the lines read: lowest to highest, in lines (the footprint a scattered read covers)
                uint64_t lo = UINT64_MAX, hi = 0;
                for (uint64_t k = 0; k < nw; k++) {
                    if (!acc_r[k]) continue;
                    if (lo == UINT64_MAX) lo = k * 64 + __builtin_ctzll(acc_r[k]);
                    hi = k * 64 + 63 - __builtin_clzll(acc_r[k]);
                }
                if (lo != UINT64_MAX) span = hi - lo + 1;
            }
            for (uint64_t v : acc_r) lr += __builtin_popcountll(v);
            for (uint64_t v : acc_w) lw += __builtin_popcountll(v);
            buffers.key(std::to_string(i).c_str()).begin_obj();
            buffers.key("read").u64(rd).key("write").u64(wr);
            buffers.key("lines_read").u64(lr).key("lines_written").u64(lw);
            buffers.key("span_lines_read").u64(span);
            buffers.key("simd_accesses").u64(sa).key("simd_lines").u64(sl);
            buffers.end_obj();
        }
    }
    buffers.end_obj();

    // ---- assemble ----
    std::string sched_body;
    bool sched_ok = counters_json.empty() || json::object_body(counters_json, &sched_body);
    json::Writer j;
    j.begin_obj();
    j.key("kernel").str(g_kernel);
    j.key("ok").boolean(ok);
    j.key("grid").begin_arr().u64(g_grid[0]).u64(g_grid[1]).u64(g_grid[2]).end_arr();
    j.key("threadgroup").begin_arr().u64(g_tgsize[0]).u64(g_tgsize[1]).u64(g_tgsize[2]).end_arr();
    j.key("diagnostics").begin_arr();
    for (auto& d : diags) write_diag(j, d.first, d.second);
    j.end_arr();
    j.key("counters").begin_obj();
    j.members(sched_body);
    if (!sched_ok) j.key("scheduler_counters_invalid").boolean(true);
    if (g_flags & MSL_TRACE_LINES) {
        j.key("tg_bytes").begin_obj().key("read").u64(tg_rd).key("write").u64(tg_wr).end_obj();
        j.key("tg_simd_accesses").u64(tg_sa).key("tg_bank_conflicts").u64(tg_conf);
        j.key("simd_table_overflows").u64(co_ovf);
        j.key("buffers").raw(buffers.out);
    }
    if (dropped) j.key("diagnostics_dropped").u64(dropped);
    j.end_obj();
    j.end_obj();
    tl_report = std::move(j.out);

    release_dispatch_state();
    g_gen.fetch_add(1);  // threads still holding a worker pointer must not use a pooled one
}

}  // namespace det
}  // namespace msl

// ============================================================================
// Entry points called by the instrumented IR of the checked flavour (metalemu/detir.py). The
// sanitizer-coverage callbacks above see plain loads and stores only: atomicrmw / cmpxchg,
// llvm.memcpy / memmove / memset and accesses wider than 16 bytes are reported through these.
//   __msl_det_access(p, len, mode, base)
//       mode: 1 write, 2 read, 4 atomic (3|4 is a read-modify-write: races skip it, bounds and
//       uninitialised reads apply). base: the pointer p derives from (a kernel argument, say), or null;
//       a p in another bound buffer than base's is out of bounds even when it clears the redzone.
//   __msl_det_div(dz, ov, op)
//       an integer division whose divisor was zero (dz) or that overflowed, INT_MIN / -1 (ov); the IR has
//       already substituted a result so the host never traps. op: 0 sdiv, 1 udiv, 2 srem, 3 urem.
// ============================================================================
extern "C" __attribute__((visibility("default"), noinline)) void __msl_det_access(void* p, uint64_t len, uint32_t mode,
                                                                                void* base) {
    if (__builtin_expect(!::msl::det::g_active.load(std::memory_order_relaxed), 1)) return;
    if (len == 0) return;
    if (len > 0xFFFFFFFFull) len = 0xFFFFFFFFull;
    const uint64_t pc = (uint64_t)(uintptr_t)__builtin_return_address(0);
    const uintptr_t a = (uintptr_t)p;
    const bool wr = (mode & 1) != 0;
    if (base && (::msl::det::g_flags & MSL_CHECK_BOUNDS) && ::msl::det::base_escape(a, (uintptr_t)base, (unsigned)len, wr, pc))
        return;
    uint16_t id = ::msl::det::lookup(a);
    if (id == 0) return;
    if (mode & 4) {
        ::msl::det::Worker& w = ::msl::det::cur();
        w.atomic_depth++;
        w.rmw = (mode & 3) == 3;
        ::msl::det::on_access(id, a, (unsigned)len, wr, pc);
        w.rmw = false;
        w.atomic_depth--;
    } else {
        ::msl::det::on_access(id, a, (unsigned)len, wr, pc);
    }
}

extern "C" __attribute__((visibility("default"), noinline)) void __msl_det_div(uint32_t dz, uint32_t ov, uint32_t op) {
    if (!(dz | ov)) return;
    ::msl::det::Worker& w = ::msl::det::cur();
    ::msl::det::DKey k;
    k.kind = ::msl::det::K_FAULT;
    k.pc = (uint64_t)(uintptr_t)__builtin_return_address(0);
    k.tag = (dz ? 1 : 2) | (uint64_t)op << 8;
    bool created;
    ::msl::det::Diag* d = ::msl::det::find_or_add(w, k, &created);
    if (!d || !created) return;
    d->sev = 1;
    const bool rem = op >= 2;
    d->detail = dz ? (rem ? "\"message\":\"integer remainder by zero in kernel code; Metal does not trap and the result on the GPU is "
                            "undefined; the emulator continues with x % 0 = x\""
                          : "\"message\":\"integer division by zero in kernel code; Metal does not trap and the result on the GPU is "
                            "undefined; the emulator continues with x / 0 = 0\"")
                   : (rem ? "\"message\":\"integer remainder overflow (INT_MIN % -1) in kernel code; Metal does not trap and the result on the "
                            "GPU is undefined; the emulator continues with 0\""
                          : "\"message\":\"integer division overflow (INT_MIN / -1) in kernel code; Metal does not trap and the result on the "
                            "GPU is undefined; the emulator continues with INT_MIN\"");
    d->pc_exact = false;
    ::msl::det::fill_thread(w, *d);
}

namespace msl {
namespace det {
// A fault the scheduler caught (SIGFPE) at an exact instruction address.
void fault_at(uintptr_t pc, const std::string& detail) {
    Worker& w = cur();
    DKey k;
    k.kind = K_FAULT;
    k.pc = pc;
    bool created;
    Diag* d = find_or_add(w, k, &created);
    if (!d || !created) return;
    d->sev = 1;
    d->pc_exact = true;
    d->detail = detail;
    fill_thread(w, *d);
}
}  // namespace det
}  // namespace msl
