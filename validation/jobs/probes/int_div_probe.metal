// Integer division edge cases: Metal does not trap; what does the GPU return? in: [0]=x=-7, [1]=0, [2]=INT_MIN, [3]=-1.
#include <metal_stdlib>
using namespace metal;
kernel void int_div_probe(device int * o [[buffer(0)]], device const int * in [[buffer(1)]]) {
    int x = in[0], z = in[1], mn = in[2], m1 = in[3];
    o[0] = x / z;      // emulator: 0
    o[1] = x % z;      // emulator: x
    o[2] = mn / m1;    // emulator: INT_MIN
    o[3] = mn % m1;    // emulator: 0
    uint ux = uint(x), uz = uint(z);
    o[4] = int(ux / uz);   // emulator: 0
    o[5] = int(ux % uz);   // emulator: ux
}
