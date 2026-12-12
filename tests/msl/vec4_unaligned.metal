// A float4 store through a pointer that is only 8-byte aligned. erisinky's k_attn_prefix_h writes its partials as
// float4 at ((b * NH + H) * (HD + 2) + 2 + col) floats, a 130-float row pitch, so half of the rows are 8-byte
// aligned only. Apple GPUs accept that (the kernel runs on an M5); the emulator's vector types are 16-byte aligned
// and the compiler emits an aligned store, which faults.
#include <metal_stdlib>
using namespace metal;

kernel void store_f4_at_offset(device float * out [[buffer(0)]], constant uint & off [[buffer(1)]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    if (tid == 0) *(device float4 *) (out + off) = float4(1.0f, 2.0f, 3.0f, 4.0f);
}

kernel void load_f4_at_offset(device const float * in [[buffer(0)]], device float * out [[buffer(1)]], constant uint & off [[buffer(2)]],
                              ushort tid [[thread_index_in_threadgroup]]) {
    if (tid == 0) { const float4 v = *(device const float4 *) (in + off); out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w; }
}
