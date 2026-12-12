// Not a test_*.cpp: prints conversion results for tests/test_stdlib.py (numpy comparison).
// stdin: float bit patterns (hex, one per line). stdout per line: bits half_bits back_bits int uchar
#include "check.h"
using namespace metal;
int main() {
    unsigned b;
    while (std::scanf("%x", &b) == 1) {
        float f;
        std::memcpy(&f, &b, 4);
        half h = half(f);
        ushort hb = as_type<ushort>(h);
        float back = (float)as_type<half>(hb);
        unsigned bb;
        std::memcpy(&bb, &back, 4);
        int4 i = int4(float4(f));
        uchar4 u = uchar4(float4(f));
        std::printf("%08x %04x %08x %d %d\n", b, (unsigned)hb, bb, (int)i.x, (int)u.x);
    }
    return 0;
}
