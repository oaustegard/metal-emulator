// address-space overloads with different bodies cannot be emulated by erasure
#include <metal_stdlib>
using namespace metal;
inline float pick(device const float* p) { return p[0]; }
inline float pick(threadgroup const float* p) { return p[1]; }
kernel void use_as(device float* o [[buffer(0)]]) { o[0] = pick(o); }
