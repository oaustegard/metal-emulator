// as_type, select/all/any, metal::array, numeric_limits and MSL constants.
#include "check.h"
using namespace metal;

int main() {
    // as_type round trips
    CHECK(as_type<ushort>(half(1.0f)) == 0x3C00);
    CHECK(as_type<half>((ushort)0x3C00) == half(1.0f));
    CHECK(as_type<ushort>(half(-2.0f)) == 0xC000);
    CHECK(as_type<uint>(1.0f) == 0x3F800000u);
    CHECK(as_type<float>(0x40000000u) == 2.0f);
    CHECK(as_type<int>(-1.0f) == (int)0xBF800000u);
    {
        float4 f(1.0f, -2.0f, 0.5f, 3.0f);
        uint4 u = as_type<uint4>(f);
        CHECK(u.x == 0x3F800000u && u.y == 0xC0000000u && u.z == 0x3F000000u && u.w == 0x40400000u);
        float4 back = as_type<float4>(u);
        CHECK_IS(back, 1.0f, -2.0f, 0.5f, 3.0f);
    }
    {
        half2 h(half(1.0f), half(2.0f));
        uint u = as_type<uint>(h);
        CHECK(u == 0x40003C00u);
        half2 hb = as_type<half2>(u);
        CHECK_IS(hb, 1.0f, 2.0f);
        uchar4 b = as_type<uchar4>(0x04030201u);
        CHECK_IS(b, 1, 2, 3, 4);
        CHECK(as_type<uint>(b) == 0x04030201u);
        char4 c = as_type<char4>(0xFF80017Fu);
        CHECK_IS(c, 127, 1, -128, -1);
        ushort2 s = as_type<ushort2>(0xBEEF1234u);
        CHECK_IS(s, 0x1234, 0xBEEF);
    }

    // select / all / any on vectors
    {
        float4 a(1, 2, 3, 4), b(10, 20, 30, 40);
        bool4 m(true, false, true, false);
        CHECK_IS(select(a, b, m), 10.0f, 2.0f, 30.0f, 4.0f);
        CHECK(select(1, 2, true) == 2 && select(1, 2, false) == 1);
        CHECK(any(m) && !all(m));
        CHECK(all(bool3(true, true, true)) && !any(bool2(false, false)));
        CHECK(all(a < b) && !any(a > b));
        CHECK(any(a == float4(0, 2, 0, 0)));
        int4 i(1, 2, 3, 4);
        CHECK_IS(select(i, int4(0), i > 2), 1, 2, 0, 0);
    }

    // metal::array
    {
        const int K = 7;
        array<int, 2> a({1, K});
        CHECK(a[0] == 1 && a[1] == 7 && a.size() == 2);
        array<float, 3> f = {1.0f, 2.0f, 3.0f};
        float sum = 0;
        for (int i = 0; i < 3; ++i) sum += f[i];
        CHECK(sum == 6.0f);
        array<float4, 2> v = {float4(1), float4(2)};
        CHECK_IS(v[1], 2.0f, 2.0f, 2.0f, 2.0f);
        CHECK(sizeof(array<int, 5>) == 20);
    }

    // numeric_limits and constants
    {
        CHECK(numeric_limits<float>::max() == FLT_MAX);
        CHECK(numeric_limits<float>::min() == 1.17549435e-38f);
        CHECK(numeric_limits<float>::epsilon() == 1.1920929e-07f);
        CHECK(numeric_limits<float>::lowest() == -FLT_MAX);
        CHECK(std::isinf(numeric_limits<float>::infinity()));
        CHECK(std::isnan(numeric_limits<float>::quiet_NaN()));
        CHECK((float)numeric_limits<half>::max() == 65504.0f);
        CHECK((float)numeric_limits<half>::min() == 6.103515625e-05f);
        CHECK((float)numeric_limits<half>::epsilon() == 0.0009765625f);
        CHECK((float)numeric_limits<half>::lowest() == -65504.0f);
        CHECK(std::isinf((float)numeric_limits<half>::infinity()));
        CHECK(numeric_limits<int>::max() == 2147483647 && numeric_limits<int>::min() == -2147483647 - 1);
        CHECK(numeric_limits<uint>::max() == 4294967295u);
        CHECK(numeric_limits<uchar>::max() == 255 && numeric_limits<short>::min() == -32768);
        CHECK(M_PI_F == 3.14159265f && M_E_F == 2.71828183f);
        CHECK(std::fabs(M_PI_2_F - 1.57079633f) < 1e-7f);
        CHECK(std::fabs(M_SQRT2_F - 1.41421356f) < 1e-7f);
        CHECK((float)HALF_MAX == 65504.0f);
        CHECK((float)HALF_MIN == 6.103515625e-05f);
        CHECK(FLT_MAX == 3.40282347e+38f);
        CHECK(MAXFLOAT == FLT_MAX);
        CHECK(std::isinf(INFINITY) && INFINITY > 0);
        CHECK(std::isnan(NAN));
        CHECK(std::isinf(HUGE_VALF));
    }
    return mt::finish("test_misc");
}
