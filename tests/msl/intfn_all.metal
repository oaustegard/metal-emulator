// Every integer function of the MSL spec (section 6.5), scalar and vector.
#include <metal_stdlib>
using namespace metal;
kernel void intfn(device int* o [[buffer(0)]]) {
    int k = 0;
    o[k++] = (int)abs_diff((uchar)3, (uchar)250);
    o[k++] = (int)add_sat((uchar)200, (uchar)100);
    o[k++] = (int)sub_sat((uchar)5, (uchar)9);
    o[k++] = (int)mad_sat((uchar)20, (uchar)20, (uchar)5);     // saturates to 255
    o[k++] = mad_sat(100000, 100000, 7);                        // saturates to INT_MAX
    o[k++] = (int)mad_sat((short)-200, (short)200, (short)1);   // -32768
    o[k++] = (int)mad_sat(3u, 4u, 5u);                          // 17
    o[k++] = mad24(3, 4, 5);
    o[k++] = (int)mad24(3u, 4u, 5u);
    o[k++] = mul24(0x7fffff, 2);
    o[k++] = (int)mul24(5u, 6u);
    o[k++] = (int)mulhi(0x40000000u, 8u);
    o[k++] = (int)madhi(0x40000000u, 8u, 5u);
    o[k++] = hadd(7, 8);
    o[k++] = rhadd(7, 8);
    o[k++] = clamp(15, 0, 9);
    o[k++] = clz(1);
    o[k++] = ctz(8);
    o[k++] = popcount(0xF0F0);
    o[k++] = (int)rotate(0x80000001u, 1u);
    o[k++] = extract_bits(0xABCD, 4, 8);
    o[k++] = insert_bits(0, 0xF, 4, 4);
    o[k++] = (int)reverse_bits(1u);
    int4 v = mad_sat(int4(100000, 1, 2, 3), int4(100000), int4(1));
    o[k++] = v.x; o[k++] = v.y; o[k++] = v.w;
    uchar4 u = mad_sat(uchar4(20, 1, 2, 3), uchar4(20), uchar4(5));
    o[k++] = u.x; o[k++] = u.y;
}
