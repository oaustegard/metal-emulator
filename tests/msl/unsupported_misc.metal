#include <metal_stdlib>
using namespace metal;
constant bool flag [[function_constant(0)]];
[[visible]] float helper(float x) { return x; }
