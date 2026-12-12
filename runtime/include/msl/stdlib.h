// msl/stdlib.h — what `#include <metal_stdlib>` resolves to: the MSL standard
// library types and functions (namespace metal) and the runtime interface.
//
//   types.h   scalars, numeric_limits, constants (INFINITY, M_PI_F, FLT_MAX, ...), array
//   vec.h     vector and packed vector types, swizzles, operators, as_type, builtin_as
//   math.h    common / integer / relational / geometric / math functions, fast::, precise::
//   matrix.h  float2x2 .. half4x4
//   simdgroup_matrix.h  simdgroup_float8x8 ..., simdgroup_load/store/multiply
//   rt.h      the runtime interface (barriers, threadgroup memory, built-ins)
//
// Compile with: clang++ -std=c++20 -Xclang -ffloat16-excess-precision=standard (metalemu/build.py has the full flag set)
#pragma once
#include "rt.h"
#include "types.h"
#include "vec.h"
#include "math.h"
#include "matrix.h"

// WP-C headers (barriers, SIMD-group functions, atomics): included when present.
#if __has_include("sync.h")
#include "sync.h"
#endif
#if __has_include("simd.h")
#include "simd.h"
#endif
#if __has_include("atomic.h")
#include "atomic.h"
#endif

// WP-E: simdgroup_matrix is part of <metal_stdlib> in Metal. It calls rt::simd_collective.
#include "simdgroup_matrix.h"
