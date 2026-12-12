// Whole-aggregate copies are memcpy calls, which the sanitizer does not instrument (review, Important 4).
#include <metal_stdlib>
using namespace metal;

struct S3 { float a, b, c; };                  // 12 bytes
struct S16 { float v[16]; };                   // 64 bytes

kernel void copy_s3(device S3 * o [[buffer(0)]], device const S3 * in [[buffer(1)]], constant uint & shift [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    o[i] = in[i + shift];                      // shift == 1 reads one element past the end
}
kernel void copy_s3_write(device S3 * o [[buffer(0)]], device const S3 * in [[buffer(1)]], constant uint & shift [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    o[i + shift] = in[i];
}
kernel void copy_s16(device S16 * o [[buffer(0)]], device const S16 * in [[buffer(1)]], constant uint & shift [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    o[i] = in[i + shift];
}
// device -> threadgroup struct copy, barrier, read by another thread: correct, and no uninit warning.
kernel void d2tg(device float * o [[buffer(0)]], device const S16 * in [[buffer(1)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup S16 t[1];
    if (tid == 0) t[0] = in[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[tid] = t[0].v[tid % 16];
}
// The same without the barrier: a race on threadgroup memory.
kernel void d2tg_nobarrier(device float * o [[buffer(0)]], device const S16 * in [[buffer(1)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup S16 t[1];
    if (tid == 0) t[0] = in[0];
    o[tid] = t[0].v[tid % 16];
}
// Two threadgroups copy into the same device struct: a cross-threadgroup race through memcpy.
kernel void dev_copy_race(device S16 * o [[buffer(0)]], device const S16 * in [[buffer(1)]], uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    if (tid == 0) o[0] = in[tg];
}
