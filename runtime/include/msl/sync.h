// msl/sync.h — mem_flags, threadgroup_barrier, simdgroup_barrier (namespace metal).
//
// Every function takes its call site through a trailing default argument
// (`::msl::rt::Site site = MSL_SITE()`), evaluated at the caller, and is
// always_inline so it costs the kernel nothing but the call into the runtime.
// Self-contained: depends on rt.h only. Included by msl/stdlib.h.
#pragma once
#include <cstdint>

#include "rt.h"

#ifndef MSLRT_INLINE
#define MSLRT_INLINE inline __attribute__((always_inline))
#endif

namespace metal {

// Unscoped, so both `mem_flags::mem_threadgroup` and `mem_threadgroup` work, and
// `mem_device | mem_threadgroup` goes through the operator below.
enum mem_flags : uint32_t {
    mem_none = 0,
    mem_device = 1,
    mem_threadgroup = 2,
    mem_texture = 4,
    mem_threadgroup_imageblock = 8,
    mem_object_data = 16,
};

constexpr mem_flags operator|(mem_flags a, mem_flags b) {
    return static_cast<mem_flags>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
constexpr mem_flags operator&(mem_flags a, mem_flags b) {
    return static_cast<mem_flags>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}

// All threads of the threadgroup wait here. Threads at different barriers, or
// threads that returned first, are diagnosed (barrier_divergence); the run then
// continues as hardware usually does.
MSLRT_INLINE void threadgroup_barrier(mem_flags flags, ::msl::rt::Site site = MSL_SITE()) {
    ::msl::rt::threadgroup_barrier(static_cast<uint32_t>(flags), site);
}

// The lanes of the caller's SIMD-group wait here.
MSLRT_INLINE void simdgroup_barrier(mem_flags flags, ::msl::rt::Site site = MSL_SITE()) {
    ::msl::rt::simdgroup_barrier(static_cast<uint32_t>(flags), site);
}

}  // namespace metal
