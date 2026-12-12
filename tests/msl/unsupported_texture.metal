#include <metal_stdlib>
using namespace metal;
kernel void k(texture2d<float> t [[texture(0)]], uint2 g [[thread_position_in_grid]]) {}
