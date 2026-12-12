#include <metal_stdlib>
using namespace metal;

kernel void bad(device float * o [[buffer(0)]]) {
    o[0] = 1.0;
    o[1] = undefined_name;
}
