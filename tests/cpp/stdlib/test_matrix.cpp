// matrices: construction, column access, products, transpose; float and half.
#include "check.h"
using namespace metal;

template <class T, class V2, class V3, class M2, class M3, class M23, class M32>
void run() {
    {
        M2 id(T(1));
        CHECK_IS(id[0], 1, 0);
        CHECK_IS(id[1], 0, 1);
        M2 m(V2(T(1), T(2)), V2(T(3), T(4)));  // columns (1,2) and (3,4)
        CHECK_IS(m[0], 1, 2);
        CHECK_IS(m[1], 3, 4);
        CHECK(m[1][0] == T(3) && m[0][1] == T(2));
        m[1][1] = T(9);
        CHECK(m[1][1] == T(9));
        M2 s(T(1), T(2), T(3), T(4));  // column-major scalars
        CHECK_IS(s[0], 1, 2);
        CHECK_IS(s[1], 3, 4);
        V2 r = s * V2(T(1), T(1));  // = col0 + col1
        CHECK_IS(r, 4, 6);
        V2 l = V2(T(1), T(1)) * s;  // (col0 . v, col1 . v)
        CHECK_IS(l, 3, 7);
        M2 p = s * s;  // [[1,3],[2,4]]^2 rows -> cols (7,10),(15,22)
        CHECK_IS(p[0], 7, 10);
        CHECK_IS(p[1], 15, 22);
        M2 t = transpose(s);
        CHECK_IS(t[0], 1, 3);
        CHECK_IS(t[1], 2, 4);
    }
    {
        M3 m(V3(T(1), T(0), T(0)), V3(T(0), T(2), T(0)), V3(T(0), T(0), T(3)));
        CHECK_IS(m * V3(T(1), T(1), T(1)), 1, 2, 3);
        M3 q = m * m;
        CHECK_IS(q[2], 0, 0, 9);
    }
    {
        // non-square: 2 columns x 3 rows times 3 columns x 2 rows
        M23 a(V3(T(1), T(2), T(3)), V3(T(4), T(5), T(6)));
        M32 b(V2(T(1), T(0)), V2(T(0), T(1)), V2(T(1), T(1)));
        auto ab = a * b;  // 3 cols x 3 rows
        CHECK(ab[0][0] == T(1) && ab[0][1] == T(2) && ab[0][2] == T(3));
        CHECK(ab[2][0] == T(5) && ab[2][1] == T(7) && ab[2][2] == T(9));
        auto at = transpose(a);
        CHECK_IS(at[1], 2, 5);
    }
}

int main() {
    run<float, float2, float3, float2x2, float3x3, float2x3, float3x2>();
    run<half, half2, half3, half2x2, half3x3, half2x3, half3x2>();
    {
        float4x4 m(1.0f);
        float4 v(1, 2, 3, 4);
        CHECK_IS(m * v, 1.0f, 2.0f, 3.0f, 4.0f);
        CHECK_IS(v * m, 1.0f, 2.0f, 3.0f, 4.0f);
        CHECK(sizeof(float4x4) == 64 && sizeof(float2x2) == 16);
        half2x2 h(half(1.0f));
        CHECK(sizeof(h) == 8);
    }
    return mt::finish("test_matrix");
}
