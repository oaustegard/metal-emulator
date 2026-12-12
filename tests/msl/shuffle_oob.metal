// simd_shuffle* with a computed source lane outside the SIMD-group: Metal leaves it undefined; the emulator
// returns 0 and records a collective_divergence warning, in full and partial groups alike.
#include <metal_stdlib>
using namespace metal;
kernel void shuf_idx(device int* o [[buffer(0)]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    o[tid] = simd_shuffle((int)tid + 1, (ushort)40);
}
kernel void shuf_up(device int* o [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    o[tid] = simd_shuffle_up((int)tid + 1, (ushort)1);
}
kernel void shuf_down(device int* o [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    o[tid] = simd_shuffle_down((int)tid + 1, (ushort)1);
}
kernel void shuf_xor(device int* o [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    o[tid] = simd_shuffle_xor((int)tid + 1, (ushort)32);
}
