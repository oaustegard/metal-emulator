// Overloads that differ only by address space collapse after erasure; identical bodies fold into one.
#include <metal_stdlib>
using namespace metal;
inline float sum2(device const float* p) { return p[0] + p[1]; }
inline float sum2(threadgroup const float* p) { return p[0] + p[1]; }
inline float sum2(constant float* p) { return p[0] + p[1]; }
kernel void use_as(device float* o [[buffer(0)]], threadgroup float* t [[threadgroup(0)]], uint i [[thread_position_in_grid]]) {
    t[0] = 1; t[1] = 2; o[0] = sum2(t) + sum2((device const float*)o);
}
