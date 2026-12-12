// Names that exist only inside the emulator must not leak through `using namespace metal;`.
#include <metal_stdlib>
using namespace metal;
struct swz { int a; };
struct detail { float b; };
namespace simd_detail { inline int f() { return 3; } }
kernel void names(device float* o [[buffer(0)]]) {
    swz s; s.a = 2;
    detail d; d.b = 1.5f;
    float4 v = float4(1, 2, 3, 4);
    v.xy = v.yx;
    o[0] = (float)s.a + d.b + (float)simd_detail::f() + v.x;
}
