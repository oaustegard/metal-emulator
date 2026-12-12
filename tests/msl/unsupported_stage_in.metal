#include <metal_stdlib>
using namespace metal;
struct V { float4 p; };
kernel void k(V v [[stage_in]], device float * o [[buffer(0)]]) {}
