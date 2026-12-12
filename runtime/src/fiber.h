// fiber.h — minimal user-space context switch and guarded stacks.
//
// A Fiber is a saved stack pointer plus an mmap'd stack with a PROT_NONE guard
// page at its low end. msl_fiber_switch() saves the callee-saved registers on
// the current stack, stores the stack pointer through `save_sp`, loads `new_sp`
// and restores the registers saved there: no syscall (ucontext makes one per
// switch for the signal mask), about a function call's worth of work.
//
// x86-64 System V and aarch64 (Linux and Apple) are implemented in fiber.cpp.
#pragma once
#include <cstddef>
#include <cstdint>

namespace msl {
namespace fiber {

struct Fiber {
    void* sp = nullptr;      // saved stack pointer while the fiber is not running
    char* map = nullptr;     // mapping base; [map, map + guard) is PROT_NONE
    size_t map_size = 0;
    size_t guard = 0;
    char* lo = nullptr;      // lowest usable stack address
    char* hi = nullptr;      // one past the highest usable stack address
};

using Entry = void (*)();    // must never return

// Stack size in bytes: METALEMU_STACK_KB (default 64), rounded up to whole pages.
size_t default_stack_bytes();

// Maps a stack and lays out the initial frame so that the first switch to the
// fiber calls `entry()`. Returns false when mmap/mprotect fail.
bool create(Fiber* f, size_t stack_bytes, Entry entry);
// Lays the initial frame again: whatever the fiber was doing is abandoned.
void reset(Fiber* f, Entry entry);
void destroy(Fiber* f);

// True when `addr` lies in the guard page of this fiber's stack, or within one
// page above it (the first frames of an overflow that skipped the guard).
bool in_guard(const Fiber* f, const void* addr);

}  // namespace fiber
}  // namespace msl

extern "C" {
// Saves the current context's stack pointer in *save_sp, resumes the context
// whose stack pointer is new_sp. Returns when something switches back.
void msl_fiber_switch(void** save_sp, void* new_sp);
}
