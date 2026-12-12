// buffer.cpp — device buffers with redzones and guard pages.
//
//   [guard page][redzone][ data, page-rounded ][redzone][guard page]
//
// The usable range [p, p + size) starts on a page boundary. The redzones are
// readable and writable memory (so a one-element overrun does not fault) that
// the detectors watch; the guard pages are PROT_NONE (so a long overrun faults).
// anonymous mmap memory is zero-filled, so a fresh buffer reads as zeros.
#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <mutex>
#include <unordered_map>

#include "detect.h"
#include "msl/rt.h"
#include "scheduler.h"

namespace {

struct Mapping {
    char* base;
    size_t total;
};

std::mutex g_mu;
std::unordered_map<void*, Mapping>& table() {
    static auto* t = new std::unordered_map<void*, Mapping>();
    return *t;
}

size_t page_size() {
    static const size_t p = (size_t)sysconf(_SC_PAGESIZE);
    return p;
}

}  // namespace

extern "C" {

void* msl_buffer_alloc(uint64_t size) {
    size_t page = page_size();
    size_t rz = (msl::sched::kRedzone + page - 1) / page * page;
    size_t body = ((size ? (size_t)size : 1) + page - 1) / page * page;
    if (size > (1ull << 46)) return nullptr;
    size_t total = page + rz + body + rz + page;
    void* m = mmap(nullptr, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    char* base = (char*)m;
    if (mprotect(base + page, rz + body + rz, PROT_READ | PROT_WRITE) != 0) {
        munmap(m, total);
        return nullptr;
    }
    void* p = base + page + rz;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        table()[p] = Mapping{base, total};
    }
    msl::det::register_buffer(p, (size_t)size, msl::sched::kRedzone);
    return p;
}

void msl_buffer_free(void* p) {
    if (!p) return;
    Mapping mp;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = table().find(p);
        if (it == table().end()) {
            fprintf(stderr, "metalemu: msl_buffer_free(%p): not a buffer from msl_buffer_alloc\n", p);
            return;
        }
        mp = it->second;
        table().erase(it);
    }
    msl::det::unregister_buffer(p);
    munmap(mp.base, mp.total);
}

}  // extern "C"
