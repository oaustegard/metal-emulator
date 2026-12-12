// Integer division that traps on the host does not trap in Metal (review, Important 7).
#include <metal_stdlib>
using namespace metal;

// in: [0]=x, [1]=0, [2]=INT_MIN, [3]=-1. Results: o[0..3] = x/0, x%0, INT_MIN/-1, INT_MIN%-1.
kernel void sdiv_edges(device int * o [[buffer(0)]], device const int * in [[buffer(1)]]) {
    int x = in[0], z = in[1], mn = in[2], m1 = in[3];
    o[0] = x / z;
    o[1] = x % z;
    o[2] = mn / m1;
    o[3] = mn % m1;
}
kernel void udiv_edges(device uint * o [[buffer(0)]], device const uint * in [[buffer(1)]]) {
    uint x = in[0], z = in[1];
    o[0] = x / z;
    o[1] = x % z;
}
kernel void div_ok(device int * o [[buffer(0)]], device const int * in [[buffer(1)]]) {
    o[0] = in[0] / in[2];
    o[1] = in[0] % in[2];
    o[2] = in[0] / 4;                          // constant divisor
}
kernel void vdiv_edges(device int4 * o [[buffer(0)]], device const int4 * in [[buffer(1)]]) {
    o[0] = in[0] / in[1];
    o[1] = in[0] % in[1];
}
