// Threadgroup arrays are not adjacent: overflowing one is out of bounds, whichever array sits behind it
// (review, Important 3). Each kernel writes through an index that leaves `a`.
#include <metal_stdlib>
using namespace metal;

kernel void adj_overflow(device float * o [[buffer(0)]], constant uint & idx [[buffer(1)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float a[16];
    threadgroup float b[16];
    if (tid == 0) {
        for (uint i = 0; i < 16; i++) b[i] = 2.0f;
        a[idx] = 1.0f;                          // idx == 16: one past a, where b used to begin
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) o[0] = b[0];
}
kernel void adj_underflow(device float * o [[buffer(0)]], constant uint & idx [[buffer(1)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float a[16];
    threadgroup float b[16];
    if (tid == 0) {
        for (uint i = 0; i < 16; i++) a[i] = 2.0f;
        b[int(idx) - 1] = 1.0f;                 // idx == 0: b[-1]
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) o[0] = a[15];
}
// Bigger than one gap: 100 floats over the end still lands outside every array.
kernel void adj_far(device float * o [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float a[16];
    threadgroup float b[64];
    if (tid == 0) { b[0] = 2.0f; a[16 + 1] = 3.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) o[0] = b[0];
}
// In bounds everywhere, many arrays: no diagnostic.
kernel void adj_ok(device float * o [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float a[16];
    threadgroup float b[16];
    threadgroup int c;
    if (tid < 16) { a[tid] = 1.0f; b[tid] = 2.0f; }
    if (tid == 0) c = 3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) o[0] = a[15] + b[0] + float(c);
}
// Exactly 32 KiB of arrays: the limit counts the user's bytes, not the gaps between them.
kernel void adj_limit(device float * o [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float a[4096];
    threadgroup float b[4096];
    if (tid == 0) { a[4095] = 1.0f; b[0] = 2.0f; b[4095] = 3.0f; o[0] = a[4095] + b[0] + b[4095]; }
}
kernel void adj_limit_over(device float * o [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float a[4096];
    threadgroup float b[4096];
    threadgroup float c[1];
    if (tid == 0) { a[0] = 1.0f; b[0] = 2.0f; c[0] = 3.0f; o[0] = a[0] + b[0] + c[0]; }
}
