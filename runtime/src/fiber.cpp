// fiber.cpp — context switch (x86-64 System V, aarch64) and stack allocation.
#include "fiber.h"

// ---------------------------------------------------------------------------
// The switch. Naked functions: the body is only the assembly below.
// ---------------------------------------------------------------------------
#if defined(__x86_64__)

// Stack layout of a suspended fiber, low to high: r15 r14 r13 r12 rbx rbp, return address.
extern "C" __attribute__((naked, noinline, visibility("hidden"))) void msl_fiber_switch(
    void** save_sp, void* new_sp) {
    __asm__ volatile(
        "pushq %rbp\n\t"
        "pushq %rbx\n\t"
        "pushq %r12\n\t"
        "pushq %r13\n\t"
        "pushq %r14\n\t"
        "pushq %r15\n\t"
        "movq %rsp, (%rdi)\n\t"
        "movq %rsi, %rsp\n\t"
        "popq %r15\n\t"
        "popq %r14\n\t"
        "popq %r13\n\t"
        "popq %r12\n\t"
        "popq %rbx\n\t"
        "popq %rbp\n\t"
        "ret\n\t");
}

// First "return" of a new fiber lands here with r12 = entry. rsp is 16-byte
// aligned, so the call below gives entry() the alignment the ABI requires.
extern "C" __attribute__((naked, noinline, visibility("hidden"))) void msl_fiber_tramp() {
    __asm__ volatile(
        "callq *%r12\n\t"
        "ud2\n\t");
}

#elif defined(__aarch64__)

// Stack layout of a suspended fiber (160 bytes): x19..x30 at 0..95, d8..d15 at 96..159.
extern "C" __attribute__((naked, noinline, visibility("hidden"))) void msl_fiber_switch(
    void** save_sp, void* new_sp) {
    __asm__ volatile(
        "sub sp, sp, #160\n\t"
        "stp x19, x20, [sp, #0]\n\t"
        "stp x21, x22, [sp, #16]\n\t"
        "stp x23, x24, [sp, #32]\n\t"
        "stp x25, x26, [sp, #48]\n\t"
        "stp x27, x28, [sp, #64]\n\t"
        "stp x29, x30, [sp, #80]\n\t"
        "stp d8, d9, [sp, #96]\n\t"
        "stp d10, d11, [sp, #112]\n\t"
        "stp d12, d13, [sp, #128]\n\t"
        "stp d14, d15, [sp, #144]\n\t"
        "mov x9, sp\n\t"
        "str x9, [x0]\n\t"
        "mov sp, x1\n\t"
        "ldp x19, x20, [sp, #0]\n\t"
        "ldp x21, x22, [sp, #16]\n\t"
        "ldp x23, x24, [sp, #32]\n\t"
        "ldp x25, x26, [sp, #48]\n\t"
        "ldp x27, x28, [sp, #64]\n\t"
        "ldp x29, x30, [sp, #80]\n\t"
        "ldp d8, d9, [sp, #96]\n\t"
        "ldp d10, d11, [sp, #112]\n\t"
        "ldp d12, d13, [sp, #128]\n\t"
        "ldp d14, d15, [sp, #144]\n\t"
        "add sp, sp, #160\n\t"
        "ret\n\t");
}

// First "return" of a new fiber lands here with x19 = entry.
extern "C" __attribute__((naked, noinline, visibility("hidden"))) void msl_fiber_tramp() {
    __asm__ volatile(
        "blr x19\n\t"
        "brk #0\n\t");
}

#else
#error "libmslrt fibers: unsupported architecture (x86-64 and aarch64 are implemented)"
#endif

#ifndef MSL_FIBER_ASM_ONLY
// ---------------------------------------------------------------------------
// Stacks.
// ---------------------------------------------------------------------------
#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" void msl_fiber_tramp();

namespace msl {
namespace fiber {

static size_t page_size() {
    static const size_t p = (size_t)sysconf(_SC_PAGESIZE);
    return p;
}

size_t default_stack_bytes() {
    static const size_t bytes = [] {
        size_t kb = 64;
        if (const char* e = getenv("METALEMU_STACK_KB")) {
            char* end = nullptr;
            unsigned long v = strtoul(e, &end, 10);
            if (end != e && v >= 8 && v <= (1ul << 20)) kb = v;
            else fprintf(stderr, "metalemu: ignoring METALEMU_STACK_KB=%s (want 8..1048576)\n", e);
        }
        size_t p = page_size();
        return (kb * 1024 + p - 1) / p * p;
    }();
    return bytes;
}

static void lay_frame(Fiber* f, Entry entry) {
    uintptr_t top = (uintptr_t)f->hi & ~(uintptr_t)15;
#if defined(__x86_64__)
    // r15 r14 r13 r12 rbx rbp ret; after the pops and the ret, rsp == top.
    void** p = (void**)(top - 7 * sizeof(void*));
    p[0] = p[1] = p[2] = nullptr;
    p[3] = (void*)entry;  // r12
    p[4] = p[5] = nullptr;
    p[6] = (void*)&msl_fiber_tramp;
    f->sp = p;
#else
    uint64_t* p = (uint64_t*)(top - 160);
    memset(p, 0, 160);
    p[0] = (uint64_t)entry;                   // x19
    p[11] = (uint64_t)&msl_fiber_tramp;       // x30
    f->sp = p;
#endif
}

bool create(Fiber* f, size_t stack_bytes, Entry entry) {
    size_t p = page_size();
    size_t body = (stack_bytes + p - 1) / p * p;
    size_t total = body + p;
    int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
    flags |= MAP_NORESERVE;
#endif
    void* m = mmap(nullptr, total, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (m == MAP_FAILED) return false;
    if (mprotect(m, p, PROT_NONE) != 0) {
        munmap(m, total);
        return false;
    }
    f->map = (char*)m;
    f->map_size = total;
    f->guard = p;
    f->lo = f->map + p;
    f->hi = f->map + total;
    lay_frame(f, entry);
    return true;
}

void reset(Fiber* f, Entry entry) { lay_frame(f, entry); }

void destroy(Fiber* f) {
    if (f->map) munmap(f->map, f->map_size);
    *f = Fiber();
}

bool in_guard(const Fiber* f, const void* addr) {
    const char* a = (const char*)addr;
    return f && f->map && a >= f->map && a < f->lo + f->guard;
}

}  // namespace fiber
}  // namespace msl
#endif  // MSL_FIBER_ASM_ONLY
