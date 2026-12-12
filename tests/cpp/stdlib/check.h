// check.h — tiny test harness for the stdlib C++ tests. A test file includes this,
// uses CHECK*, and ends main() with `return mt::finish(argv[0]);`.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <metal_stdlib>
#include <vector>

namespace mt {

inline int g_checks = 0;
inline int g_failures = 0;

inline void report(bool ok, const char* what, const char* file, int line) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        if (g_failures <= 60) std::printf("FAIL %s:%d: %s\n", file, line, what);
    }
}

inline int finish(const char* name) {
    std::printf("%s: %d checks, %d failures\n", name, g_checks, g_failures);
    return g_failures == 0 && g_checks > 0 ? 0 : 1;
}

// ---- value comparison -------------------------------------------------------------------
// exact: same bits, except that any two NaNs are equal
template <class T> inline bool same(T a, T b) {
    if constexpr (metal::detail::is_fp<T>) {
        const float fa = (float)a, fb = (float)b;
        if (fa != fa && fb != fb) return true;
        return std::memcmp(&a, &b, sizeof(T)) == 0;
    } else {
        return a == b;
    }
}

// the lanes of a vector-like value, as a vec
template <class V> inline auto vv(const V& v) { return metal::detail::as_vec(v); }

// is(v, e0, e1, ...): every lane of v equals the expected value converted to the lane type
template <class V, class... E> inline bool is(const V& v, E... e) {
    using T = metal::detail::velem<V>;
    constexpr int n = metal::detail::vn<V>;
    static_assert(sizeof...(E) == (size_t)n, "is(): wrong number of expected lanes");
    const T want[] = {(T)e...};
    const auto x = vv(v);
    for (int i = 0; i < n; ++i)
        if (!same<T>(x[i], want[i])) return false;
    return true;
}

// neighbour distance in ulps of float (sign-magnitude to ordered integers)
inline int64_t ulp_dist(float a, float b) {
    if (a != a || b != b) return (a != a && b != b) ? 0 : (int64_t)1 << 40;
    int32_t ia, ib;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    if (ia < 0) ia = (int32_t)0x80000000 - ia;
    if (ib < 0) ib = (int32_t)0x80000000 - ib;
    const int64_t d = (int64_t)ia - (int64_t)ib;
    return d < 0 ? -d : d;
}

// spacing of half-precision numbers around x (ulp of the half binade containing |x|)
inline double half_ulp(double x) {
    x = std::fabs(x);
    if (x < 6.103515625e-05) return 5.9604644775390625e-08;  // subnormal range: 2^-24
    int e;
    std::frexp(x, &e);  // x = m * 2^e, m in [0.5, 1)
    return std::ldexp(1.0, e - 11);
}

// |got - ref| <= tol, where ref is a double reference and tol absolute; NaN matches NaN
inline bool close_abs(double got, double ref, double tol) {
    if (got != got || ref != ref) return got != got && ref != ref;
    if (std::isinf(ref) || std::isinf(got)) return got == ref;
    return std::fabs(got - ref) <= tol;
}

// float result against a double reference: within `ulps` float ulps of the reference
// rounded to float (plus an absolute floor near zero)
inline bool close_f32(float got, double ref, int ulps, double abs_floor = 1e-30) {
    const float r = (float)ref;
    if (got != got || r != r) return got != got && r != r;
    if (std::isinf(r) || std::isinf(got)) return got == r;
    if (std::fabs((double)got - ref) <= abs_floor) return true;
    return ulp_dist(got, r) <= ulps;
}

// half result against a double reference: within `ulps` half ulps
inline bool close_f16(metal::half got, double ref, double ulps = 1.0) {
    const double g = (double)(float)got;
    if (g != g || ref != ref) return g != g && ref != ref;
    if (std::isinf(ref)) return g == ref || (std::fabs(g) >= 65504.0 && (g < 0) == (ref < 0));
    if (std::isinf(g)) return std::fabs(ref) >= 65504.0 - half_ulp(65504.0);
    return std::fabs(g - ref) <= ulps * half_ulp(ref) + 1e-12;
}

}  // namespace mt

#define CHECK(c) ::mt::report(!!(c), #c, __FILE__, __LINE__)
#define CHECK_IS(v, ...) ::mt::report(::mt::is((v), __VA_ARGS__), #v " == (" #__VA_ARGS__ ")", __FILE__, __LINE__)
#define CHECK_SAME(a, b) ::mt::report(::mt::same<decltype(a)>((a), (b)), #a " == " #b, __FILE__, __LINE__)
#define CHECK_TYPE(expr, T) \
    ::mt::report(std::is_same<std::remove_cv_t<std::remove_reference_t<decltype(expr)>>, T>::value, "type of " #expr " is " #T, __FILE__, __LINE__)
