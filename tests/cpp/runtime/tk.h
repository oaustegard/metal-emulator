// tk.h — helpers for the hand-written test kernels. A kernel here is what the
// rewriter would emit: a function, a thunk that fetches the built-ins and buffers,
// and a static registration through rt::register_kernel.
//
// Self-contained on purpose: it uses only msl/rt.h, sync.h, simd.h and atomic.h, so
// these tests exercise libmslrt.so and those headers without the stdlib types.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#include "msl/atomic.h"
#include "msl/rt.h"
#include "msl/simd.h"
#include "msl/sync.h"

using namespace metal;
using msl::rt::ArgDesc;
using msl::rt::ArgKind;
using msl::rt::Builtin;
using msl::rt::KernelDesc;

typedef uint32_t uint;
typedef uint16_t ushort;

namespace tk {
inline uint32_t b1(Builtin b) { return msl::rt::builtin_ptr(b)[0]; }
inline const uint32_t* b3(Builtin b) { return msl::rt::builtin_ptr(b); }
}  // namespace tk

#define TK_BUF(I, NAME, TYPE, SIZE, PTR) \
    ArgDesc { NAME, TYPE, ArgKind::buffer, I, SIZE, PTR, 0 }
#define TK_TGARG(I, NAME) \
    ArgDesc { NAME, "threadgroup void *", ArgKind::threadgroup, I, 0, 1, 0 }

// TK_REGISTER(name, thunk, args...) registers a kernel called `name`.
#define TK_REGISTER(NAME, THUNK, ...)                                                           \
    static const ArgDesc NAME##_args[] = {__VA_ARGS__};                                         \
    static const KernelDesc NAME##_desc = {#NAME, THUNK, NAME##_args,                           \
                                           (uint32_t)(sizeof(NAME##_args) / sizeof(ArgDesc)),   \
                                           __FILE__, (uint32_t)__LINE__};                       \
    static const struct NAME##_reg {                                                            \
        NAME##_reg() { msl::rt::register_kernel(&NAME##_desc); }                                \
    } NAME##_reg_instance;

// A tiny float4 stand-in with the operators the reductions need (WP-A's real
// vector types are exercised by the stdlib tests, not here).
struct f4 {
    float x, y, z, w;
};
inline f4 operator+(const f4& a, const f4& b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
inline f4 operator*(const f4& a, const f4& b) { return {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; }
inline f4 max(const f4& a, const f4& b) {
    return {a.x < b.x ? b.x : a.x, a.y < b.y ? b.y : a.y, a.z < b.z ? b.z : a.z, a.w < b.w ? b.w : a.w};
}
inline f4 min(const f4& a, const f4& b) {
    return {b.x < a.x ? b.x : a.x, b.y < a.y ? b.y : a.y, b.z < a.z ? b.z : a.z, b.w < a.w ? b.w : a.w};
}
