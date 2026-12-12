// kernels.cpp — stands in for a rewritten kernel module in the detector tests.
//
// Built twice: instrumented (-fsanitize-coverage=func,trace-loads,trace-stores, as
// the checked flavour is) into libdetkern.so, and plain (-DPLAIN) into
// libdetkern_plain.so for the overhead baseline. Each access function is a
// separate noinline function so every call site has its own PC. The comment
// "SITE:<name>" on the access line lets the tests map a symbolised PC back to
// this file's line.
#include <stdint.h>

#ifdef PLAIN
#define BN(x) x##_plain
#else
#define BN(x) x
#endif

typedef float f4 __attribute__((ext_vector_type(4)));
typedef float f4u __attribute__((ext_vector_type(4), aligned(1)));

#define K extern "C" __attribute__((noinline))

#ifndef PLAIN
K void st_f(float* p, long i, float v) { p[i] = v; }  // SITE:st_f
K void st_f2(float* p, long i, float v) { p[i] = v; }  // SITE:st_f2
K void st_f3(float* p, long i, float v) { p[i] = v; }  // SITE:st_f3
K float ld_f(const float* p, long i) { return p[i]; }  // SITE:ld_f
K float ld_f2(const float* p, long i) { return p[i]; }  // SITE:ld_f2
K float ld_f3(const float* p, long i) { return p[i]; }  // SITE:ld_f3
K void st_h(uint16_t* p, long i, uint16_t v) { p[i] = v; }  // SITE:st_h
K void st_h2(uint16_t* p, long i, uint16_t v) { p[i] = v; }  // SITE:st_h2
K uint16_t ld_h(const uint16_t* p, long i) { return p[i]; }  // SITE:ld_h
K void st_b(uint8_t* p, long i, uint8_t v) { p[i] = v; }  // SITE:st_b
K uint8_t ld_b(const uint8_t* p, long i) { return p[i]; }  // SITE:ld_b
K void st_q(uint64_t* p, long i, uint64_t v) { p[i] = v; }  // SITE:st_q
K uint64_t ld_q(const uint64_t* p, long i) { return p[i]; }  // SITE:ld_q
K void st_x(f4* p, long i, f4 v) { p[i] = v; }  // SITE:st_x
K f4 ld_x(const f4* p, long i) { return p[i]; }  // SITE:ld_x
K f4 ld_xu(const char* p, long off) { return *(const f4u*)(p + off); }  // SITE:ld_xu
K void at_store(int* p, int v) { __atomic_store_n(p, v, __ATOMIC_RELAXED); }  // SITE:at_store
K int at_load(int* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }  // SITE:at_load
// 4-byte access at an unaligned byte offset, to cover words straddled by an access.
K uint32_t ld_u32_at(const char* p, long byte_off) { return *(const uint32_t*)(p + byte_off); }  // SITE:ld_u32_at
K uint32_t ld_u32_at2(const char* p, long byte_off) { return *(const uint32_t*)(p + byte_off); }  // SITE:ld_u32_at2
#endif

// Overhead loops. The index pattern defeats vectorisation and hoisting.
K uint64_t BN(bench_loads)(const uint32_t* p, uint64_t n, uint64_t mask) {
    uint64_t s = 0;
    for (uint64_t i = 0; i < n; i++) s += p[(i * 7) & mask];
    return s;
}
K void BN(bench_stores)(uint32_t* p, uint64_t n, uint64_t mask) {
    for (uint64_t i = 0; i < n; i++) p[(i * 7) & mask] = (uint32_t)i;
}
