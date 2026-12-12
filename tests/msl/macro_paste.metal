// kernel names built with ## macro pasting
#include <metal_stdlib>
using namespace metal;
#define DEFK(NAME, T, OP)                                                            \
kernel void k_##NAME##_f(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { \
    o[i] = (T)(i OP 2);                                                              \
}
DEFK(add, float, +)
DEFK(mul, float, *)
#define STR_IGNORED "threadgroup [[buffer(9)]]"
kernel void plain(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 7.0f; }
