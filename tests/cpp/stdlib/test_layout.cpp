// Sizes and alignments of every vector, packed vector and matrix type against the
// values documented in the Metal Shading Language specification (Table "Size and
// alignment of vector data types") and the matrix layout rules.
#include "check.h"
using namespace metal;

#define LAYOUT(T, SIZE, ALIGN)                                                             \
    static_assert(sizeof(T) == (SIZE), "sizeof " #T);                                      \
    static_assert(alignof(T) == (ALIGN), "alignof " #T);                                   \
    CHECK(sizeof(T) == (SIZE) && alignof(T) == (ALIGN))

int main(int, char** argv) {
    // Vectors: 2 components take 2*s, 3 and 4 components take 4*s, aligned to their size.
    LAYOUT(char2, 2, 2);    LAYOUT(char3, 4, 4);    LAYOUT(char4, 4, 4);
    LAYOUT(uchar2, 2, 2);   LAYOUT(uchar3, 4, 4);   LAYOUT(uchar4, 4, 4);
    LAYOUT(bool2, 2, 2);    LAYOUT(bool3, 4, 4);    LAYOUT(bool4, 4, 4);
    LAYOUT(short2, 4, 4);   LAYOUT(short3, 8, 8);   LAYOUT(short4, 8, 8);
    LAYOUT(ushort2, 4, 4);  LAYOUT(ushort3, 8, 8);  LAYOUT(ushort4, 8, 8);
    LAYOUT(half2, 4, 4);    LAYOUT(half3, 8, 8);    LAYOUT(half4, 8, 8);
    LAYOUT(bfloat2, 4, 4);  LAYOUT(bfloat3, 8, 8);  LAYOUT(bfloat4, 8, 8);
    LAYOUT(int2, 8, 8);     LAYOUT(int3, 16, 16);   LAYOUT(int4, 16, 16);
    LAYOUT(uint2, 8, 8);    LAYOUT(uint3, 16, 16);  LAYOUT(uint4, 16, 16);
    LAYOUT(float2, 8, 8);   LAYOUT(float3, 16, 16); LAYOUT(float4, 16, 16);
    LAYOUT(long2, 16, 16);  LAYOUT(long3, 32, 32);  LAYOUT(long4, 32, 32);
    LAYOUT(ulong2, 16, 16); LAYOUT(ulong3, 32, 32); LAYOUT(ulong4, 32, 32);

    // Packed vectors: no padding, alignment of the element.
    LAYOUT(packed_char2, 2, 1);    LAYOUT(packed_char3, 3, 1);    LAYOUT(packed_char4, 4, 1);
    LAYOUT(packed_uchar2, 2, 1);   LAYOUT(packed_uchar3, 3, 1);   LAYOUT(packed_uchar4, 4, 1);
    LAYOUT(packed_bool2, 2, 1);    LAYOUT(packed_bool3, 3, 1);    LAYOUT(packed_bool4, 4, 1);
    LAYOUT(packed_short2, 4, 2);   LAYOUT(packed_short3, 6, 2);   LAYOUT(packed_short4, 8, 2);
    LAYOUT(packed_ushort2, 4, 2);  LAYOUT(packed_ushort3, 6, 2);  LAYOUT(packed_ushort4, 8, 2);
    LAYOUT(packed_half2, 4, 2);    LAYOUT(packed_half3, 6, 2);    LAYOUT(packed_half4, 8, 2);
    LAYOUT(packed_bfloat2, 4, 2);  LAYOUT(packed_bfloat3, 6, 2);  LAYOUT(packed_bfloat4, 8, 2);
    LAYOUT(packed_int2, 8, 4);     LAYOUT(packed_int3, 12, 4);    LAYOUT(packed_int4, 16, 4);
    LAYOUT(packed_uint2, 8, 4);    LAYOUT(packed_uint3, 12, 4);   LAYOUT(packed_uint4, 16, 4);
    LAYOUT(packed_float2, 8, 4);   LAYOUT(packed_float3, 12, 4);  LAYOUT(packed_float4, 16, 4);
    LAYOUT(packed_long2, 16, 8);   LAYOUT(packed_long3, 24, 8);   LAYOUT(packed_long4, 32, 8);
    LAYOUT(packed_ulong2, 16, 8);  LAYOUT(packed_ulong3, 24, 8);  LAYOUT(packed_ulong4, 32, 8);

    // Scalars.
    LAYOUT(half, 2, 2);   LAYOUT(bfloat, 2, 2);  LAYOUT(float, 4, 4);
    LAYOUT(char, 1, 1);   LAYOUT(uchar, 1, 1);   LAYOUT(bool, 1, 1);
    LAYOUT(short, 2, 2);  LAYOUT(ushort, 2, 2);  LAYOUT(int, 4, 4);   LAYOUT(uint, 4, 4);
    LAYOUT(long, 8, 8);   LAYOUT(ulong, 8, 8);   LAYOUT(size_t, 8, 8);

    // Matrices: columns of the column vector type (floatCxR has C columns of R rows).
    LAYOUT(float2x2, 16, 8);  LAYOUT(float2x3, 32, 16); LAYOUT(float2x4, 32, 16);
    LAYOUT(float3x2, 24, 8);  LAYOUT(float3x3, 48, 16); LAYOUT(float3x4, 48, 16);
    LAYOUT(float4x2, 32, 8);  LAYOUT(float4x3, 64, 16); LAYOUT(float4x4, 64, 16);
    LAYOUT(half2x2, 8, 4);    LAYOUT(half2x3, 16, 8);   LAYOUT(half2x4, 16, 8);
    LAYOUT(half3x2, 12, 4);   LAYOUT(half3x3, 24, 8);   LAYOUT(half3x4, 24, 8);
    LAYOUT(half4x2, 16, 4);   LAYOUT(half4x3, 32, 8);   LAYOUT(half4x4, 32, 8);

    // The swizzle proxies add no storage: a vector is its native vector.
    static_assert(sizeof(msl::detail::swz<float, 0, 1>) == 1);
    CHECK(sizeof(float4) == sizeof(float) * 4);
    CHECK(sizeof(array<int, 2>) == 8 && sizeof(array<float4, 3>) == 48);

    // Components are where Metal puts them: x at offset 0, y after it, ...
    {
        float4 v(1, 2, 3, 4);
        const float* p = reinterpret_cast<const float*>(&v);
        CHECK(p[0] == 1 && p[1] == 2 && p[2] == 3 && p[3] == 4);
        CHECK((const void*)&v.x == (const void*)&v && (const void*)&v.w == (const void*)(p + 3));
        half3 h(1.0f, 2.0f, 3.0f);
        const half* q = reinterpret_cast<const half*>(&h);
        CHECK((float)q[0] == 1 && (float)q[1] == 2 && (float)q[2] == 3);
        uchar4 c(1, 2, 3, 4);
        uint32_t w;
        std::memcpy(&w, &c, 4);
        CHECK(w == 0x04030201u);  // little endian: x is the low byte
        bool3 b(true, false, true);
        uint32_t bw = 0;
        std::memcpy(&bw, &b, 3);  // 3 payload bytes, the 4th is padding
        CHECK((bw & 0xFFFFFF) == 0x010001u);
    }
    return mt::finish(argv[0]);
}
