// msl/math.h — MSL common, integer, relational, geometric and math functions for
// scalars and vectors, plus the metal::fast and metal::precise namespaces.
//
// Every function goes through one element-wise engine (::msl::detail::map_impl): each
// operand is a scalar or a vector-like value (vec, swizzle, packed), scalars splat,
// and the operands convert to their common element type. Floating-point functions
// compute in float and round to the element type once ("half math through float").
// float, half and bfloat are supported. The float functions call libm
// (__builtin_*f): they are the precise versions, so metal::fast:: and
// metal::precise:: expose the same functions. Not provided: frexp, modf, sincos
// (pointer/reference out-parameters), simd_* and atomics (other headers).
#pragma once
#include "vec.h"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wpsabi"
#pragma clang diagnostic ignored "-Wunused-value"
#pragma clang diagnostic ignored "-Wshadow"

namespace metal {
}  // namespace metal
namespace msl {
namespace detail {
using namespace ::metal;

// ---- element-wise engine ---------------------------------------------------------------------
template <class X> using elem_of =
    typename std::conditional<is_vecish<X>, velem<X>, canon_t<remove_cvref_t<X>>>::type;

template <class A, class B> constexpr auto common_elem_f() {
    if constexpr (is_same_v<A, B>) {
        return tag<A>{};
    } else if constexpr (is_fp<A> && is_fp<B>) {
        if constexpr (fp_rank<A> > fp_rank<B>) return tag<A>{};
        else if constexpr (fp_rank<B> > fp_rank<A>) return tag<B>{};
        else return tag<float>{};  // half with bfloat
    } else if constexpr (is_fp<A>) {
        return tag<A>{};
    } else if constexpr (is_fp<B>) {
        return tag<B>{};
    } else {
        return tag<decltype(true ? A() : B())>{};
    }
}
template <class... A> struct common_elem_s;
template <class A> struct common_elem_s<A> { using type = A; };
template <class A, class B, class... R> struct common_elem_s<A, B, R...> {
    using type = typename common_elem_s<typename decltype(common_elem_f<A, B>())::type, R...>::type;
};
template <class... X> using common_elem = typename common_elem_s<elem_of<X>...>::type;

template <class... X> constexpr int lanes_of() {
    int n = 0;
    ((n = (vn<X> > n ? vn<X> : n)), ...);
    return n;
}
template <class... X> constexpr bool shapes_ok() {
    constexpr int n = lanes_of<X...>();
    return ((vn<X> == 0 || vn<X> == n) && ...);
}

// the operand as a scalar, or as a vec
template <class X> inline decltype(auto) norm(const X& x) {
    if constexpr (is_vecish<X>) return as_vec(x);
    else return (x);
}
template <class E, class X> inline E lane(const X& x, int i) {
    if constexpr (is_vecish<X>) return cvt<E>(x[i]);
    else return cvt<E>(x);
}
template <class E, class X> constexpr E zero_of() { return E(); }

// f is called with every operand converted to the common element type; the result is a
// scalar when every operand is a scalar, else a vector of f's result type.
template <class F, class... X> inline auto map_impl(F f, const X&... x) {
    static_assert(shapes_ok<X...>(), "vector operands of different sizes");
    constexpr int n = lanes_of<X...>();
    using E = common_elem<X...>;
    if constexpr (n == 0) {
        return f(cvt<E>(x)...);
    } else {
        using R = remove_cvref_t<decltype(f(zero_of<E, X>()...))>;
        typename vec<R, n>::native_t r{};
#pragma clang loop unroll(full)
        for (int i = 0; i < n; ++i) r[i] = (storage_t<R>)f(lane<E>(x, i)...);
        return vec<R, n>(native_tag{}, r);
    }
}

// floating-point operands: scalar numbers or vectors with a floating element
template <class X> inline constexpr bool fp_arg =
    (is_sc<X> && !is_bool_t<remove_cvref_t<X>>) || (is_vecish<X> && is_fp<velem<X>>);
// any arithmetic operand (floating or integer, no bool)
template <class X> inline constexpr bool num_arg =
    (is_sc<X> && !is_bool_t<remove_cvref_t<X>>) || (is_vecish<X> && !is_bool_t<velem<X>>);
// integer operands
template <class X> inline constexpr bool int_arg =
    (is_sc<X> && is_int<remove_cvref_t<X>>) || (is_vecish<X> && is_int<velem<X>>);

// compute in float, round to the common floating element type (float for integer operands)
template <class F, class... X> inline auto fmap(F f, const X&... x) {
    return map_impl(
        [f](auto v0, auto... vs) {
            using E = decltype(v0);
            using FE = typename std::conditional<is_fp<E>, E, float>::type;
            return (FE)f((float)v0, (float)vs...);
        },
        norm(x)...);
}
template <class F, class... X> inline auto imap(F f, const X&... x) { return map_impl(f, norm(x)...); }

}  // namespace detail
}  // namespace msl
namespace metal {

#define MSL_REQ_FP1 ::msl::detail::enable_if_t<::msl::detail::fp_arg<X>, int> = 0
#define MSL_REQ_FP2 ::msl::detail::enable_if_t<::msl::detail::fp_arg<X> && ::msl::detail::fp_arg<Y>, int> = 0
#define MSL_REQ_FP3 ::msl::detail::enable_if_t<::msl::detail::fp_arg<X> && ::msl::detail::fp_arg<Y> && ::msl::detail::fp_arg<Z>, int> = 0

// float function of one / two / three operands. BODY sees the float operands as a, b, c.
#define MSL_FN1(NAME, BODY)                                                          \
    template <class X, MSL_REQ_FP1> inline auto NAME(const X& x) {                   \
        return ::msl::detail::fmap([](float a) { return (BODY); }, x);                      \
    }
#define MSL_FN2(NAME, BODY)                                                          \
    template <class X, class Y, MSL_REQ_FP2> inline auto NAME(const X& x, const Y& y) { \
        return ::msl::detail::fmap([](float a, float b) { return (BODY); }, x, y);          \
    }
#define MSL_FN3(NAME, BODY)                                                          \
    template <class X, class Y, class Z, MSL_REQ_FP3>                                \
    inline auto NAME(const X& x, const Y& y, const Z& z) {                           \
        return ::msl::detail::fmap([](float a, float b, float c) { return (BODY); }, x, y, z); \
    }

}  // namespace metal
namespace msl {
namespace detail {
using namespace ::metal;
// sin(pi x) in double with exact zeros at integers and exact +-1 at half integers
inline double sinpi_d(double x) {
    double r = __builtin_fmod(x, 2.0);  // (-2, 2), exact
    if (r > 1.0) r -= 2.0;
    else if (r < -1.0) r += 2.0;
    if (r > 0.5) r = 1.0 - r;
    else if (r < -0.5) r = -1.0 - r;
    return __builtin_sin(3.14159265358979323846264338327950288 * r);
}
inline float tanh_apple_overflow(float a) {
    const float e = __builtin_expf(2.0f * a);
    if (__builtin_isinf(e)) return __builtin_nanf("");
    const float r = 1.0f / (e + 1.0f);
    if (r < 0x1p-126f) return 0.0f;
    return __builtin_tanhf(a);
}
}  // namespace detail
}  // namespace msl
namespace metal {

// ---- math functions -----------------------------------------------------------------------------
MSL_FN1(acos, __builtin_acosf(a))
MSL_FN1(acosh, __builtin_acoshf(a))
MSL_FN1(asin, __builtin_asinf(a))
MSL_FN1(asinh, __builtin_asinhf(a))
MSL_FN1(atan, __builtin_atanf(a))
MSL_FN1(atanh, __builtin_atanhf(a))
MSL_FN1(ceil, __builtin_ceilf(a))
MSL_FN1(cos, __builtin_cosf(a))
MSL_FN1(cosh, __builtin_coshf(a))
MSL_FN1(cospi, (float)::msl::detail::sinpi_d((double)a + 0.5))
MSL_FN1(exp, __builtin_expf(a))
MSL_FN1(exp2, __builtin_exp2f(a))
MSL_FN1(exp10, (float)__builtin_exp10((double)a))
MSL_FN1(fabs, __builtin_fabsf(a))
MSL_FN1(floor, __builtin_floorf(a))
MSL_FN1(fract, __builtin_fminf(a - __builtin_floorf(a), 0x1.fffffep-1f))
MSL_FN1(log, __builtin_logf(a))
MSL_FN1(log2, __builtin_log2f(a))
MSL_FN1(log10, __builtin_log10f(a))
MSL_FN1(rint, __builtin_rintf(a))
MSL_FN1(round, __builtin_roundf(a))
MSL_FN1(rsqrt, 1.0f / __builtin_elementwise_sqrt(a))
MSL_FN1(sin, __builtin_sinf(a))
MSL_FN1(sinh, __builtin_sinhf(a))
MSL_FN1(sinpi, (float)::msl::detail::sinpi_d((double)a))
MSL_FN1(sqrt, __builtin_elementwise_sqrt(a))
MSL_FN1(tan, __builtin_tanf(a))
// tanh: Apple GPUs evaluate tanh(x) for large positive x as (e^2x - 1) * rcp(e^2x + 1) with
// flush-to-zero, measured on an M5 Max (validation/jobs/erisinky/erisinky_moe_gu.json meta):
// tanh(44) = 0 (rcp result is subnormal, flushed), tanh(45..) = NaN (e^2x = inf, inf * 0).
// Negative x is correct. Outside that overflow band the libm value is kept.
MSL_FN1(tanh, (a > 40.0f ? ::msl::detail::tanh_apple_overflow(a) : __builtin_tanhf(a)))
MSL_FN1(tanpi, (float)(::msl::detail::sinpi_d((double)a) / ::msl::detail::sinpi_d((double)a + 0.5)))
MSL_FN1(trunc, __builtin_truncf(a))
MSL_FN1(radians, a * 0.017453292519943295f)
MSL_FN1(degrees, a * 57.29577951308232f)
// sign: 1, -1, +-0 for +-0, 0 for NaN
MSL_FN1(sign, (a > 0.0f ? 1.0f : (a < 0.0f ? -1.0f : (a == a ? a : 0.0f))))
// saturate: clamp to [0, 1], NaN gives 0
MSL_FN1(saturate, __builtin_fminf(__builtin_fmaxf(a, 0.0f), 1.0f))

MSL_FN2(atan2, __builtin_atan2f(a, b))
MSL_FN2(copysign, __builtin_copysignf(a, b))
MSL_FN2(fdim, (a > b ? a - b : 0.0f))
MSL_FN2(fmax, __builtin_fmaxf(a, b))
MSL_FN2(fmin, __builtin_fminf(a, b))
MSL_FN2(fmod, __builtin_fmodf(a, b))
MSL_FN2(pow, __builtin_powf(a, b))
MSL_FN2(powr, (a >= 0.0f ? __builtin_powf(a, b) : __builtin_nanf("")))
MSL_FN2(nextafter, __builtin_nextafterf(a, b))
// step(edge, x): 0 when x < edge, else 1
MSL_FN2(step, (b < a ? 0.0f : 1.0f))

// fma: one rounding (through double for half so the product and sum are exact)
template <class X, class Y, class Z, MSL_REQ_FP3> inline auto fma(const X& x, const Y& y, const Z& z) {
    return ::msl::detail::map_impl(
        [](auto a, auto b, auto c) {
            using E = decltype(a);
            if constexpr (::msl::detail::is_same_v<E, float>) return __builtin_fmaf(a, b, c);
            else return (E)__builtin_fma((double)a, (double)b, (double)c);
        },
        ::msl::detail::norm(x), ::msl::detail::norm(y), ::msl::detail::norm(z));
}
MSL_FN3(mad, a * b + c)
// mix(x, y, a) = x + (y - x) * a
MSL_FN3(mix, a + (b - a) * c)
MSL_FN3(smoothstep, [](float e0, float e1, float v) {
    float t = (v - e0) / (e1 - e0);
    t = __builtin_fminf(__builtin_fmaxf(t, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}(a, b, c))
MSL_FN3(fmedian3, __builtin_fmaxf(__builtin_fminf(a, b), __builtin_fminf(__builtin_fmaxf(a, b), c)))

template <class X, class Y, class Z, MSL_REQ_FP3> inline auto fmax3(const X& x, const Y& y, const Z& z) {
    return fmax(fmax(x, y), z);
}
template <class X, class Y, class Z, MSL_REQ_FP3> inline auto fmin3(const X& x, const Y& y, const Z& z) {
    return fmin(fmin(x, y), z);
}

// ldexp(x, k): x * 2^k, k an integer (scalar or vector)
template <class X, class K, ::msl::detail::enable_if_t<::msl::detail::fp_arg<X> && ::msl::detail::int_arg<K>, int> = 0>
inline auto ldexp(const X& x, const K& k) {
    return ::msl::detail::map_impl(
        [](auto a, auto e) {
            using E = decltype(a);
            return (E)__builtin_ldexpf((float)a, (int)e);
        },
        ::msl::detail::norm(x), ::msl::detail::norm(k));
}

// ---- common functions (integer and floating) -------------------------------------------------------
#define MSL_REQ_NUM1 ::msl::detail::enable_if_t<::msl::detail::num_arg<X>, int> = 0
#define MSL_REQ_NUM2 ::msl::detail::enable_if_t<::msl::detail::num_arg<X> && ::msl::detail::num_arg<Y>, int> = 0
#define MSL_REQ_NUM3 ::msl::detail::enable_if_t<::msl::detail::num_arg<X> && ::msl::detail::num_arg<Y> && ::msl::detail::num_arg<Z>, int> = 0

// min(x, y) = y < x ? y : x ; max(x, y) = x < y ? y : x
template <class X, class Y, MSL_REQ_NUM2> inline auto min(const X& x, const Y& y) {
    return ::msl::detail::imap([](auto a, auto b) { return b < a ? b : a; }, x, y);
}
template <class X, class Y, MSL_REQ_NUM2> inline auto max(const X& x, const Y& y) {
    return ::msl::detail::imap([](auto a, auto b) { return a < b ? b : a; }, x, y);
}
template <class X, class Y, class Z, MSL_REQ_NUM3> inline auto clamp(const X& x, const Y& lo, const Z& hi) {
    return ::msl::detail::imap(
        [](auto v, auto l, auto h) {
            auto m = v < l ? l : v;
            return h < m ? h : m;
        },
        x, lo, hi);
}
template <class X, class Y, class Z, MSL_REQ_NUM3> inline auto min3(const X& x, const Y& y, const Z& z) {
    return min(min(x, y), z);
}
template <class X, class Y, class Z, MSL_REQ_NUM3> inline auto max3(const X& x, const Y& y, const Z& z) {
    return max(max(x, y), z);
}
template <class X, class Y, class Z, MSL_REQ_NUM3> inline auto median3(const X& x, const Y& y, const Z& z) {
    return max(min(x, y), min(max(x, y), z));
}
template <class X, MSL_REQ_NUM1> inline auto abs(const X& x) {
    return ::msl::detail::imap(
        [](auto v) {
            using E = decltype(v);
            if constexpr (::msl::detail::is_fp<E>) {
                return (E)__builtin_fabsf((float)v);
            } else if constexpr (std::is_unsigned<E>::value) {
                return v;
            } else {
                using U = ::msl::detail::unsigned_of<E>;
                return (E)(v < 0 ? (U)((U)0 - (U)v) : (U)v);
            }
        },
        x);
}

// ---- integer functions --------------------------------------------------------------------------------
#define MSL_REQ_INT1 ::msl::detail::enable_if_t<::msl::detail::int_arg<X>, int> = 0
#define MSL_REQ_INT2 ::msl::detail::enable_if_t<::msl::detail::int_arg<X> && ::msl::detail::int_arg<Y>, int> = 0
#define MSL_REQ_INT3 ::msl::detail::enable_if_t<::msl::detail::int_arg<X> && ::msl::detail::int_arg<Y> && ::msl::detail::int_arg<Z>, int> = 0

}  // namespace metal
namespace msl {
namespace detail {
using namespace ::metal;
template <class E> inline constexpr int bits_of = (int)sizeof(E) * 8;
template <class E> inline unsigned long long ubits(E v) { return (unsigned long long)(unsigned_of<E>)v; }
}  // namespace detail
}  // namespace msl
namespace metal {

template <class X, MSL_REQ_INT1> inline auto clz(const X& x) {
    return ::msl::detail::imap(
        [](auto v) {
            using E = decltype(v);
            const auto u = ::msl::detail::ubits(v);
            if (u == 0) return (E)::msl::detail::bits_of<E>;
            return (E)(__builtin_clzll(u) - (64 - ::msl::detail::bits_of<E>));
        },
        x);
}
template <class X, MSL_REQ_INT1> inline auto ctz(const X& x) {
    return ::msl::detail::imap(
        [](auto v) {
            using E = decltype(v);
            const auto u = ::msl::detail::ubits(v);
            if (u == 0) return (E)::msl::detail::bits_of<E>;
            return (E)__builtin_ctzll(u);
        },
        x);
}
template <class X, MSL_REQ_INT1> inline auto popcount(const X& x) {
    return ::msl::detail::imap([](auto v) { return (decltype(v))__builtin_popcountll(::msl::detail::ubits(v)); }, x);
}
template <class X, MSL_REQ_INT1> inline auto reverse_bits(const X& x) {
    return ::msl::detail::imap(
        [](auto v) {
            using E = decltype(v);
            using U = ::msl::detail::unsigned_of<E>;
            const U u = (U)v;
            if constexpr (sizeof(E) == 1) return (E)__builtin_bitreverse8(u);
            else if constexpr (sizeof(E) == 2) return (E)__builtin_bitreverse16(u);
            else if constexpr (sizeof(E) == 4) return (E)__builtin_bitreverse32(u);
            else return (E)__builtin_bitreverse64(u);
        },
        x);
}
// rotate(v, i): rotate left by i bits (modulo the width)
template <class X, class Y, MSL_REQ_INT2> inline auto rotate(const X& x, const Y& n) {
    return ::msl::detail::imap(
        [](auto v, auto i) {
            using E = decltype(v);
            using U = ::msl::detail::unsigned_of<E>;
            constexpr int B = ::msl::detail::bits_of<E>;
            const unsigned s = (unsigned)i & (unsigned)(B - 1);
            const U u = (U)v;
            return (E)(s == 0 ? u : (U)((U)(u << s) | (U)(u >> (B - s))));
        },
        x, n);
}
// mulhi: the high half of the double-width product
template <class X, class Y, MSL_REQ_INT2> inline auto mulhi(const X& x, const Y& y) {
    return ::msl::detail::imap(
        [](auto a, auto b) {
            using E = decltype(a);
            constexpr int B = ::msl::detail::bits_of<E>;
            if constexpr (B <= 32) {
                if constexpr (std::is_signed<E>::value)
                    return (E)(((long long)a * (long long)b) >> B);
                else
                    return (E)(((unsigned long long)a * (unsigned long long)b) >> B);
            } else {
                if constexpr (std::is_signed<E>::value)
                    return (E)(((__int128)a * (__int128)b) >> 64);
                else
                    return (E)(((unsigned __int128)a * (unsigned __int128)b) >> 64);
            }
        },
        x, y);
}
template <class X, class Y, class Z, MSL_REQ_INT3> inline auto madhi(const X& x, const Y& y, const Z& z) {
    return mulhi(x, y) + z;
}
// hadd: (x + y) >> 1 without overflow; rhadd rounds up
template <class X, class Y, MSL_REQ_INT2> inline auto hadd(const X& x, const Y& y) {
    return ::msl::detail::imap([](auto a, auto b) { return (decltype(a))((a & b) + ((a ^ b) >> 1)); }, x, y);
}
template <class X, class Y, MSL_REQ_INT2> inline auto rhadd(const X& x, const Y& y) {
    return ::msl::detail::imap([](auto a, auto b) { return (decltype(a))((a | b) - ((a ^ b) >> 1)); }, x, y);
}
// |x - y| as the unsigned type of the same width
template <class X, class Y, MSL_REQ_INT2> inline auto absdiff(const X& x, const Y& y) {
    return ::msl::detail::imap(
        [](auto a, auto b) {
            using U = ::msl::detail::unsigned_of<decltype(a)>;
            return (U)(a > b ? (U)((U)a - (U)b) : (U)((U)b - (U)a));
        },
        x, y);
}
template <class X, class Y, MSL_REQ_INT2> inline auto abs_diff(const X& x, const Y& y) { return absdiff(x, y); }
// saturating add and subtract
template <class X, class Y, MSL_REQ_INT2> inline auto addsat(const X& x, const Y& y) {
    return ::msl::detail::imap(
        [](auto a, auto b) {
            using E = decltype(a);
            E r;
            if (!__builtin_add_overflow(a, b, &r)) return r;
            if constexpr (std::is_signed<E>::value)
                return b < 0 ? numeric_limits<E>::min() : numeric_limits<E>::max();
            else
                return numeric_limits<E>::max();
        },
        x, y);
}
template <class X, class Y, MSL_REQ_INT2> inline auto subsat(const X& x, const Y& y) {
    return ::msl::detail::imap(
        [](auto a, auto b) {
            using E = decltype(a);
            E r;
            if (!__builtin_sub_overflow(a, b, &r)) return r;
            if constexpr (std::is_signed<E>::value)
                return b < 0 ? numeric_limits<E>::max() : numeric_limits<E>::min();
            else
                return numeric_limits<E>::min();
        },
        x, y);
}
template <class X, class Y, MSL_REQ_INT2> inline auto add_sat(const X& x, const Y& y) { return addsat(x, y); }
template <class X, class Y, MSL_REQ_INT2> inline auto sub_sat(const X& x, const Y& y) { return subsat(x, y); }

// mad_sat: x * y + z, saturated to the range of the type
template <class X, class Y, class Z, MSL_REQ_INT3> inline auto mad_sat(const X& x, const Y& y, const Z& z) {
    return ::msl::detail::imap(
        [](auto a, auto b, auto c) {
            using E = decltype(a);
            if constexpr (std::is_signed<E>::value) {
                const __int128 r = (__int128)a * (__int128)b + (__int128)c;
                if (r > (__int128)numeric_limits<E>::max()) return numeric_limits<E>::max();
                if (r < (__int128)numeric_limits<E>::min()) return numeric_limits<E>::min();
                return (E)r;
            } else {
                const unsigned __int128 r = (unsigned __int128)a * (unsigned __int128)b + (unsigned __int128)c;
                if (r > (unsigned __int128)numeric_limits<E>::max()) return numeric_limits<E>::max();
                return (E)r;
            }
        },
        x, y, z);
}
// mul24 / mad24: the low 24 bits of each operand (sign-extended for int, zero-extended for uint)
template <class X, class Y, MSL_REQ_INT2> inline auto mul24(const X& x, const Y& y) {
    return ::msl::detail::imap(
        [](auto a, auto b) {
            using E = decltype(a);
            using U = ::msl::detail::unsigned_of<E>;
            if constexpr (std::is_signed<E>::value) {
                const int sa = (int)((U)a << 8) >> 8, sb = (int)((U)b << 8) >> 8;
                return (E)((U)sa * (U)sb);
            } else {
                return (E)((U)((U)a & 0xffffffu) * (U)((U)b & 0xffffffu));
            }
        },
        x, y);
}
template <class X, class Y, class Z, MSL_REQ_INT3> inline auto mad24(const X& x, const Y& y, const Z& z) {
    return mul24(x, y) + z;
}

// extract_bits(x, offset, bits): bits [offset, offset+bits) of x, zero- or sign-extended
template <class X, MSL_REQ_INT1> inline auto extract_bits(const X& x, uint offset, uint bits) {
    return ::msl::detail::imap(
        [=](auto v) {
            using E = decltype(v);
            using U = ::msl::detail::unsigned_of<E>;
            constexpr unsigned B = (unsigned)::msl::detail::bits_of<E>;
            if (bits == 0 || offset >= B) return (E)0;
            const unsigned n = bits > B - offset ? B - offset : bits;
            const unsigned long long m = n >= 64 ? ~0ull : ((1ull << n) - 1);
            unsigned long long f = ((unsigned long long)(U)v >> offset) & m;
            if constexpr (std::is_signed<E>::value) {
                if (n < 64 && (f >> (n - 1)) & 1) f |= ~m;
            }
            return (E)f;
        },
        x);
}
// insert_bits(base, insert, offset, bits): replace bits [offset, offset+bits) of base
template <class X, class Y, MSL_REQ_INT2> inline auto insert_bits(const X& base, const Y& ins, uint offset, uint bits) {
    return ::msl::detail::imap(
        [=](auto b, auto v) {
            using E = decltype(b);
            using U = ::msl::detail::unsigned_of<E>;
            constexpr unsigned B = (unsigned)::msl::detail::bits_of<E>;
            if (bits == 0 || offset >= B) return b;
            const unsigned n = bits > B - offset ? B - offset : bits;
            const unsigned long long m = (n >= 64 ? ~0ull : ((1ull << n) - 1)) << offset;
            return (E)((U)(((unsigned long long)(U)b & ~m) | (((unsigned long long)(U)v << offset) & m)));
        },
        base, ins);
}

// ---- relational ------------------------------------------------------------------------------------------
#define MSL_REL1(NAME, BODY)                                                         \
    template <class X, MSL_REQ_FP1> inline auto NAME(const X& x) {                   \
        return ::msl::detail::imap([](auto v) { const float a = (float)v; return (bool)(BODY); }, x); \
    }
MSL_REL1(isnan, __builtin_isnan(a))
MSL_REL1(isinf, __builtin_isinf(a))
MSL_REL1(isfinite, __builtin_isfinite(a))
MSL_REL1(isnormal, __builtin_isnormal(a))
MSL_REL1(signbit, __builtin_signbit(a))
#undef MSL_REL1
template <class X, class Y, MSL_REQ_FP2> inline auto isunordered(const X& x, const Y& y) {
    return ::msl::detail::imap([](auto a, auto b) { return (bool)(a != a || b != b); }, x, y);
}
template <class X, class Y, MSL_REQ_FP2> inline auto isordered(const X& x, const Y& y) {
    return ::msl::detail::imap([](auto a, auto b) { return (bool)(a == a && b == b); }, x, y);
}

}  // namespace metal
namespace msl {
namespace detail {
using namespace ::metal;
// condition lane of select/all/any: bool lanes as they are, integer lanes by their top bit
template <class C> inline bool cond_lane(const C& c, int i) {
    if constexpr (is_vecish<C>) {
        using E = velem<C>;
        if constexpr (is_bool_t<E>) return (bool)c[i];
        else return (bool)(((unsigned long long)(unsigned_of<E>)c[i] >> (bits_of<E> - 1)) & 1);
    } else {
        return (bool)c;
    }
}
template <class C> inline constexpr bool cond_arg =
    is_bool_t<remove_cvref_t<C>> || (is_vecish<C> && (is_bool_t<velem<C>> || is_int<velem<C>>));
}  // namespace detail
}  // namespace msl
namespace metal {

// select(a, b, c): c ? b : a, per component for vectors (c: bool, boolN, or integer lanes by MSB)
template <class A, class B, class C,
          ::msl::detail::enable_if_t<::msl::detail::num_arg<A> && ::msl::detail::num_arg<B> && ::msl::detail::cond_arg<C>, int> = 0>
inline auto select(const A& a, const B& b, const C& c) {
    static_assert(::msl::detail::shapes_ok<A, B, C>(), "select: operands of different sizes");
    constexpr int n = ::msl::detail::lanes_of<A, B, C>();
    using E = ::msl::detail::common_elem<A, B>;
    const auto& na = ::msl::detail::norm(a);
    const auto& nb = ::msl::detail::norm(b);
    const auto& nc = ::msl::detail::norm(c);
    if constexpr (n == 0) {
        return c ? ::msl::detail::cvt<E>(nb) : ::msl::detail::cvt<E>(na);
    } else {
        typename vec<E, n>::native_t r{};
#pragma clang loop unroll(full)
        for (int i = 0; i < n; ++i)
            r[i] = (::msl::detail::storage_t<E>)(::msl::detail::cond_lane(nc, i) ? ::msl::detail::lane<E>(nb, i) : ::msl::detail::lane<E>(na, i));
        return vec<E, n>(::msl::detail::native_tag{}, r);
    }
}
template <class X, ::msl::detail::enable_if_t<::msl::detail::is_vecish<X> && (::msl::detail::is_bool_t<::msl::detail::velem<X>> || ::msl::detail::is_int<::msl::detail::velem<X>>), int> = 0>
inline bool all(const X& x) {
    const auto& v = ::msl::detail::norm(x);
    bool r = true;
    for (int i = 0; i < ::msl::detail::vn<X>; ++i) r = r && ::msl::detail::cond_lane(v, i);
    return r;
}
template <class X, ::msl::detail::enable_if_t<::msl::detail::is_vecish<X> && (::msl::detail::is_bool_t<::msl::detail::velem<X>> || ::msl::detail::is_int<::msl::detail::velem<X>>), int> = 0>
inline bool any(const X& x) {
    const auto& v = ::msl::detail::norm(x);
    bool r = false;
    for (int i = 0; i < ::msl::detail::vn<X>; ++i) r = r || ::msl::detail::cond_lane(v, i);
    return r;
}
inline bool all(bool b) { return b; }
inline bool any(bool b) { return b; }

// ---- geometric -------------------------------------------------------------------------------------------
}  // namespace metal
namespace msl {
namespace detail {
using namespace ::metal;
template <class A, class B> inline constexpr bool geo_args =
    is_vecish<A> && is_vecish<B> && vn<A> == vn<B> && is_fp<velem<A>> && is_same_v<velem<A>, velem<B>>;
// dot product accumulated in float, rounded once
template <class E, int N> inline float dot_f(const vec<E, N>& a, const vec<E, N>& b) {
    float s = (float)a[0] * (float)b[0];
#pragma clang loop unroll(full)
    for (int i = 1; i < N; ++i) s += (float)a[i] * (float)b[i];
    return s;
}
}  // namespace detail
}  // namespace msl
namespace metal {

template <class A, class B, ::msl::detail::enable_if_t<::msl::detail::geo_args<A, B>, int> = 0>
inline ::msl::detail::velem<A> dot(const A& a, const B& b) {
    return (::msl::detail::velem<A>)::msl::detail::dot_f(::msl::detail::as_vec(a), ::msl::detail::as_vec(b));
}
template <class A, class B, ::msl::detail::enable_if_t<::msl::detail::is_sc<A> && ::msl::detail::is_sc<B> && ::msl::detail::fp_arg<A> && ::msl::detail::fp_arg<B>, int> = 0>
inline auto dot(const A& a, const B& b) {
    return a * b;
}
template <class A, ::msl::detail::enable_if_t<::msl::detail::is_vecish<A> && ::msl::detail::is_fp<::msl::detail::velem<A>>, int> = 0>
inline ::msl::detail::velem<A> length_squared(const A& a) {
    const auto& v = ::msl::detail::as_vec(a);
    return (::msl::detail::velem<A>)::msl::detail::dot_f(v, v);
}
template <class A, ::msl::detail::enable_if_t<::msl::detail::is_vecish<A> && ::msl::detail::is_fp<::msl::detail::velem<A>>, int> = 0>
inline ::msl::detail::velem<A> length(const A& a) {
    const auto& v = ::msl::detail::as_vec(a);
    return (::msl::detail::velem<A>)__builtin_elementwise_sqrt(::msl::detail::dot_f(v, v));
}
template <class A, ::msl::detail::enable_if_t<::msl::detail::is_sc<A> && ::msl::detail::fp_arg<A>, int> = 0>
inline A length(const A& a) {
    return (A)__builtin_fabsf((float)a);
}
template <class A, class B, ::msl::detail::enable_if_t<::msl::detail::geo_args<A, B>, int> = 0>
inline ::msl::detail::velem<A> distance_squared(const A& a, const B& b) {
    using V = vec<::msl::detail::velem<A>, ::msl::detail::vn<A>>;
    const V d = ::msl::detail::as_vec(a) - ::msl::detail::as_vec(b);
    return (::msl::detail::velem<A>)::msl::detail::dot_f(d, d);
}
template <class A, class B, ::msl::detail::enable_if_t<::msl::detail::geo_args<A, B>, int> = 0>
inline ::msl::detail::velem<A> distance(const A& a, const B& b) {
    return (::msl::detail::velem<A>)__builtin_elementwise_sqrt((float)distance_squared(a, b));
}
// normalize(x) = x * rsqrt(dot(x, x))
template <class A, ::msl::detail::enable_if_t<::msl::detail::is_vecish<A> && ::msl::detail::is_fp<::msl::detail::velem<A>>, int> = 0>
inline vec<::msl::detail::velem<A>, ::msl::detail::vn<A>> normalize(const A& a) {
    using E = ::msl::detail::velem<A>;
    using V = vec<E, ::msl::detail::vn<A>>;
    const V& v = ::msl::detail::as_vec(a);
    const float s = 1.0f / __builtin_elementwise_sqrt(::msl::detail::dot_f(v, v));
    return ::msl::detail::imap([s](auto e) { return (decltype(e))((float)e * s); }, v);
}
template <class A, class B, ::msl::detail::enable_if_t<::msl::detail::geo_args<A, B> && ::msl::detail::vn<A> == 3, int> = 0>
inline vec<::msl::detail::velem<A>, 3> cross(const A& a, const B& b) {
    using E = ::msl::detail::velem<A>;
    const auto& x = ::msl::detail::as_vec(a);
    const auto& y = ::msl::detail::as_vec(b);
    auto f = [](E p, E q, E r, E s) { return (E)((float)p * (float)q - (float)r * (float)s); };
    return vec<E, 3>(f(x[1], y[2], x[2], y[1]), f(x[2], y[0], x[0], y[2]), f(x[0], y[1], x[1], y[0]));
}
// faceforward(n, i, nref): n when dot(nref, i) < 0, else -n
template <class A, class B, class C, ::msl::detail::enable_if_t<::msl::detail::geo_args<A, B> && ::msl::detail::geo_args<A, C>, int> = 0>
inline vec<::msl::detail::velem<A>, ::msl::detail::vn<A>> faceforward(const A& n, const B& i, const C& nref) {
    using V = vec<::msl::detail::velem<A>, ::msl::detail::vn<A>>;
    return (float)dot(nref, i) < 0.0f ? V(n) : V(-V(n));
}
// reflect(i, n) = i - 2 dot(n, i) n
template <class A, class B, ::msl::detail::enable_if_t<::msl::detail::geo_args<A, B>, int> = 0>
inline vec<::msl::detail::velem<A>, ::msl::detail::vn<A>> reflect(const A& i, const B& n) {
    using V = vec<::msl::detail::velem<A>, ::msl::detail::vn<A>>;
    return V(::msl::detail::as_vec(i) - (::msl::detail::velem<A>)(2.0f * (float)dot(n, i)) * ::msl::detail::as_vec(n));
}
template <class A, class B, class E, ::msl::detail::enable_if_t<::msl::detail::geo_args<A, B> && ::msl::detail::is_sc<E>, int> = 0>
inline vec<::msl::detail::velem<A>, ::msl::detail::vn<A>> refract(const A& i, const B& n, const E& eta) {
    using T = ::msl::detail::velem<A>;
    using V = vec<T, ::msl::detail::vn<A>>;
    const float k = 1.0f - (float)eta * (float)eta * (1.0f - (float)dot(n, i) * (float)dot(n, i));
    if (k < 0.0f) return V(T(0));
    return V((T)(float)eta * ::msl::detail::as_vec(i) - (T)((float)eta * (float)dot(n, i) + __builtin_elementwise_sqrt(k)) * ::msl::detail::as_vec(n));
}

// ---- fast:: and precise:: ----------------------------------------------------------------------------------
// The same functions: the emulator always computes with libm (see the file header).
#define MSL_EXPOSE(NS)                                                                             \
    namespace NS {                                                                                 \
    using metal::abs;     using metal::acos;     using metal::acosh;    using metal::asin;          \
    using metal::asinh;   using metal::atan;     using metal::atan2;    using metal::atanh;         \
    using metal::ceil;    using metal::clamp;    using metal::copysign; using metal::cos;           \
    using metal::cosh;    using metal::cospi;    using metal::distance; using metal::dot;           \
    using metal::exp;     using metal::exp10;    using metal::exp2;     using metal::fabs;          \
    using metal::floor;   using metal::fma;      using metal::fmax;     using metal::fmin;          \
    using metal::fmod;    using metal::fract;    using metal::length;   using metal::log;           \
    using metal::log10;   using metal::log2;     using metal::max;      using metal::min;           \
    using metal::mix;     using metal::normalize; using metal::pow;     using metal::powr;          \
    using metal::rint;    using metal::round;    using metal::rsqrt;    using metal::saturate;      \
    using metal::sign;    using metal::sin;      using metal::sinh;     using metal::sinpi;         \
    using metal::smoothstep; using metal::sqrt;  using metal::step;     using metal::tan;           \
    using metal::tanh;    using metal::tanpi;    using metal::trunc;                                \
    }
MSL_EXPOSE(fast)
MSL_EXPOSE(precise)
#undef MSL_EXPOSE

#undef MSL_FN1
#undef MSL_FN2
#undef MSL_FN3
#undef MSL_REQ_FP1
#undef MSL_REQ_FP2
#undef MSL_REQ_FP3
#undef MSL_REQ_NUM1
#undef MSL_REQ_NUM2
#undef MSL_REQ_NUM3
#undef MSL_REQ_INT1
#undef MSL_REQ_INT2
#undef MSL_REQ_INT3

}  // namespace metal

#pragma clang diagnostic pop
