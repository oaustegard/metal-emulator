#include <metal_stdlib>
using namespace metal;
kernel void bigarr(device float* o [[buffer(0)]], device const float* in [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    float tmp[24000];                       // 96 KB thread-local array (valid MSL: spills to private memory)
    for (int i = 0; i < 24000; i++) tmp[i] = in[i & 63] + i;
    float s = 0; for (int i = 0; i < 24000; i++) s += tmp[(i * 7) % 24000];
    o[tid] = s;
}
