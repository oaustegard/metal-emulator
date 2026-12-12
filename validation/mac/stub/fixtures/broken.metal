#include <metal_stdlib>
using namespace metal;
#error this source does not compile
kernel void fx_broken(device float *d [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i] = 0.0f; }
