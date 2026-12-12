#include <metal_stdlib>
using namespace metal;
template <int N> kernel void ta(device float * o [[buffer(0)]]) { o[0] = N; }
