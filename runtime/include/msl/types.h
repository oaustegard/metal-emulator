// msl/types.h — scalar types, type traits, numeric limits, constants and
// metal::array of the Metal Shading Language standard library.
//
// Everything a kernel sees lives in namespace metal. Internals live in
// msl::detail and are not part of the contract.
//
// Build with: clang++ -std=c++20 -Xclang -ffloat16-excess-precision=standard (metalemu/build.py has the full flag set)
// (half arithmetic then rounds to half after every operation, as the GPU's half
// ALU does). Recommended for kernels: -fwrapv (MSL integers wrap), and
// -ffp-contract=fast -march=native for speed.
#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#pragma clang diagnostic ignored "-Wnested-anon-types"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wpsabi"

// ---- constants ----------------------------------------------------------------
// Spelled as glibc/clang spell them so that including <cmath>/<cfloat> before or
// after this header redefines nothing differently.
#ifndef INFINITY
#define INFINITY (__builtin_inff ())
#endif
#ifndef NAN
#define NAN (__builtin_nanf (""))
#endif
#ifndef HUGE_VALF
#define HUGE_VALF (__builtin_huge_valf ())
#endif
#ifndef FLT_MAX
#define FLT_MAX __FLT_MAX__
#endif
#ifndef FLT_MIN
#define FLT_MIN __FLT_MIN__
#endif
#ifndef FLT_EPSILON
#define FLT_EPSILON __FLT_EPSILON__
#endif
#ifndef FLT_DIG
#define FLT_DIG __FLT_DIG__
#endif
#ifndef FLT_MANT_DIG
#define FLT_MANT_DIG __FLT_MANT_DIG__
#endif
#ifndef FLT_RADIX
#define FLT_RADIX __FLT_RADIX__
#endif
#ifndef FLT_MAX_EXP
#define FLT_MAX_EXP __FLT_MAX_EXP__
#endif
#ifndef FLT_MIN_EXP
#define FLT_MIN_EXP __FLT_MIN_EXP__
#endif
#ifndef FLT_MAX_10_EXP
#define FLT_MAX_10_EXP __FLT_MAX_10_EXP__
#endif
#ifndef FLT_MIN_10_EXP
#define FLT_MIN_10_EXP __FLT_MIN_10_EXP__
#endif
#ifndef MAXFLOAT
#define MAXFLOAT 0x1.fffffep127f
#endif
// half: 65504, 2^-14 (smallest normal), 2^-10.
#ifndef HALF_MAX
#define HALF_MAX ((::metal::half)65504.0f)
#endif
#ifndef HALF_MIN
#define HALF_MIN ((::metal::half)0x1p-14f)
#endif
#ifndef HALF_EPSILON
#define HALF_EPSILON ((::metal::half)0x1p-10f)
#endif
#ifndef HALF_DIG
#define HALF_DIG 3
#endif
#ifndef HALF_MANT_DIG
#define HALF_MANT_DIG 11
#endif
#ifndef HALF_MAX_EXP
#define HALF_MAX_EXP 16
#endif
#ifndef HALF_MIN_EXP
#define HALF_MIN_EXP (-13)
#endif
#ifndef HALF_RADIX
#define HALF_RADIX 2
#endif

#ifndef M_E_F
#define M_E_F 2.71828182845904523536028747135266250f
#define M_LOG2E_F 1.44269504088896340735992468100189214f
#define M_LOG10E_F 0.434294481903251827651128918916605082f
#define M_LN2_F 0.693147180559945309417232121458176568f
#define M_LN10_F 2.30258509299404568401799145468436421f
#define M_PI_F 3.14159265358979323846264338327950288f
#define M_PI_2_F 1.57079632679489661923132169163975144f
#define M_PI_4_F 0.785398163397448309615660845819875721f
#define M_1_PI_F 0.318309886183790671537767526745028724f
#define M_2_PI_F 0.636619772367581343075535053490057448f
#define M_2_SQRTPI_F 1.12837916709551257389615890312154517f
#define M_SQRT2_F 1.41421356237309504880168872420969808f
#define M_SQRT1_2_F 0.707106781186547524400844362104849039f
#define M_E_H ((::metal::half)2.71828182845904523536f)
#define M_LOG2E_H ((::metal::half)1.44269504088896340736f)
#define M_LOG10E_H ((::metal::half)0.434294481903251827651f)
#define M_LN2_H ((::metal::half)0.693147180559945309417f)
#define M_LN10_H ((::metal::half)2.30258509299404568402f)
#define M_PI_H ((::metal::half)3.14159265358979323846f)
#define M_PI_2_H ((::metal::half)1.57079632679489661923f)
#define M_PI_4_H ((::metal::half)0.785398163397448309616f)
#define M_1_PI_H ((::metal::half)0.318309886183790671538f)
#define M_2_PI_H ((::metal::half)0.636619772367581343076f)
#define M_2_SQRTPI_H ((::metal::half)1.12837916709551257390f)
#define M_SQRT2_H ((::metal::half)1.41421356237309504880f)
#define M_SQRT1_2_H ((::metal::half)0.707106781186547524401f)
#endif

namespace metal {

// ---- scalar types ---------------------------------------------------------------
using half = _Float16;
using bfloat = __bf16;
using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
using ulong = unsigned long;  // 64 bit, as in MSL (LP64)
static_assert(sizeof(long) == 8 && sizeof(ulong) == 8, "MSL long is 64 bit");
static_assert(sizeof(int) == 4 && sizeof(short) == 2 && sizeof(half) == 2 && sizeof(bfloat) == 2, "");

using ::int16_t;
using ::int32_t;
using ::int64_t;
using ::int8_t;
using ::intptr_t;
using ::ptrdiff_t;
using ::size_t;
using ::uint16_t;
using ::uint32_t;
using ::uint64_t;
using ::uint8_t;
using ::uintptr_t;

// <metal_type_traits>: MSL exposes the standard type traits in namespace metal.
using std::conditional; using std::conditional_t; using std::enable_if; using std::enable_if_t;
using std::is_same; using std::is_same_v; using std::is_integral; using std::is_integral_v;
using std::is_floating_point; using std::is_floating_point_v; using std::is_signed; using std::is_signed_v;
using std::is_unsigned; using std::is_unsigned_v; using std::is_arithmetic; using std::is_arithmetic_v;
using std::is_scalar; using std::is_scalar_v; using std::is_const; using std::remove_cv; using std::remove_cv_t;
using std::remove_const_t; using std::remove_reference; using std::remove_reference_t; using std::decay_t;
using std::integral_constant; using std::true_type; using std::false_type; using std::make_unsigned_t;
using std::make_signed_t; using std::is_trivially_copyable;

}  // namespace metal
namespace msl {
namespace detail {
using namespace ::metal;

template <bool C, class T = void> using enable_if_t = typename std::enable_if<C, T>::type;
using std::is_same;
template <class A, class B> inline constexpr bool is_same_v = std::is_same<A, B>::value;
template <class T> using remove_cvref_t = typename std::remove_cv<typename std::remove_reference<T>::type>::type;

// floating-point scalar types of MSL (double does not exist in MSL; it is accepted
// and treated as float so that unsuffixed literals do not break expressions).
template <class T> inline constexpr bool is_fp = false;
template <> inline constexpr bool is_fp<float> = true;
template <> inline constexpr bool is_fp<half> = true;
template <> inline constexpr bool is_fp<bfloat> = true;
template <> inline constexpr bool is_fp<double> = true;
template <> inline constexpr bool is_fp<long double> = true;

template <class T> inline constexpr bool is_int =
    std::is_integral<T>::value && !std::is_same<T, bool>::value;
template <class T> inline constexpr bool is_bool = std::is_same<T, bool>::value;
template <class T> inline constexpr bool is_arith = is_fp<T> || std::is_integral<T>::value;
template <class T> inline constexpr bool is_signed_int = is_int<T> && std::is_signed<T>::value;
template <class T> inline constexpr bool is_unsigned_int = is_int<T> && std::is_unsigned<T>::value;

// precision rank for promotion: half and bfloat 1, float 2.
template <class T> inline constexpr int fp_rank = is_fp<T> ? ((sizeof(T) == 2) ? 1 : 2) : 0;

// double and long double are treated as float.
template <class T> struct canon { using type = T; };
template <> struct canon<double> { using type = float; };
template <> struct canon<long double> { using type = float; };
template <class T> using canon_t = typename canon<T>::type;

template <class T> struct make_unsigned_ { using type = typename std::make_unsigned<T>::type; };
template <> struct make_unsigned_<bool> { using type = unsigned char; };
template <class T> using unsigned_of = typename make_unsigned_<T>::type;
template <class T> using signed_of = typename std::make_signed<T>::type;

// unsigned/signed integer of the same width as T (T may be floating)
template <int Bytes> struct int_bytes;
template <> struct int_bytes<1> { using u = uint8_t; using s = int8_t; };
template <> struct int_bytes<2> { using u = uint16_t; using s = int16_t; };
template <> struct int_bytes<4> { using u = uint32_t; using s = int32_t; };
template <> struct int_bytes<8> { using u = uint64_t; using s = int64_t; };
template <class T> using uint_like = typename int_bytes<sizeof(T)>::u;
template <class T> using int_like = typename int_bytes<sizeof(T)>::s;

}  // namespace detail
}  // namespace msl
namespace metal {

// ---- numeric_limits -------------------------------------------------------------
template <class T> struct numeric_limits {
    static constexpr bool is_specialized = false;
};

}  // namespace metal
namespace msl {
namespace detail {
using namespace ::metal;
template <class T, T Min, T Max> struct int_limits {
    static constexpr bool is_specialized = true;
    static constexpr bool is_signed = (Min != 0);
    static constexpr bool is_integer = true;
    static constexpr bool is_exact = true;
    static constexpr bool is_iec559 = false;
    static constexpr bool has_infinity = false;
    static constexpr bool has_quiet_NaN = false;
    static constexpr bool has_signaling_NaN = false;
    static constexpr int radix = 2;
    static constexpr int digits = (int)(sizeof(T) * 8) - (Min != 0 ? 1 : 0);
    static constexpr int digits10 = digits * 30103 / 100000;
    static constexpr T min() { return Min; }
    static constexpr T max() { return Max; }
    static constexpr T lowest() { return Min; }
    static constexpr T epsilon() { return 0; }
    static constexpr T round_error() { return 0; }
    static constexpr T infinity() { return 0; }
    static constexpr T quiet_NaN() { return 0; }
    static constexpr T signaling_NaN() { return 0; }
    static constexpr T denorm_min() { return 0; }
};
}  // namespace detail
}  // namespace msl
namespace metal {

template <> struct numeric_limits<bool> : ::msl::detail::int_limits<bool, false, true> {
    static constexpr bool is_signed = false;
    static constexpr int digits = 1;
    static constexpr int digits10 = 0;
};
template <> struct numeric_limits<char> : ::msl::detail::int_limits<char, (char)-128, (char)127> {};
template <> struct numeric_limits<signed char> : ::msl::detail::int_limits<signed char, -128, 127> {};
template <> struct numeric_limits<unsigned char> : ::msl::detail::int_limits<unsigned char, 0, 255> {};
template <> struct numeric_limits<short> : ::msl::detail::int_limits<short, -32768, 32767> {};
template <> struct numeric_limits<unsigned short> : ::msl::detail::int_limits<unsigned short, 0, 65535> {};
template <> struct numeric_limits<int> : ::msl::detail::int_limits<int, (-2147483647 - 1), 2147483647> {};
template <> struct numeric_limits<unsigned int> : ::msl::detail::int_limits<unsigned int, 0u, 4294967295u> {};
template <> struct numeric_limits<long>
    : ::msl::detail::int_limits<long, (-9223372036854775807L - 1), 9223372036854775807L> {};
template <> struct numeric_limits<unsigned long>
    : ::msl::detail::int_limits<unsigned long, 0ul, 18446744073709551615ul> {};

template <> struct numeric_limits<float> {
    static constexpr bool is_specialized = true;
    static constexpr bool is_signed = true;
    static constexpr bool is_integer = false;
    static constexpr bool is_exact = false;
    static constexpr bool is_iec559 = true;
    static constexpr bool has_infinity = true;
    static constexpr bool has_quiet_NaN = true;
    static constexpr bool has_signaling_NaN = true;
    static constexpr int radix = 2;
    static constexpr int digits = 24;
    static constexpr int digits10 = 6;
    static constexpr int max_digits10 = 9;
    static constexpr int min_exponent = -125;
    static constexpr int max_exponent = 128;
    static constexpr float min() { return __FLT_MIN__; }
    static constexpr float max() { return __FLT_MAX__; }
    static constexpr float lowest() { return -__FLT_MAX__; }
    static constexpr float epsilon() { return __FLT_EPSILON__; }
    static constexpr float round_error() { return 0.5f; }
    static constexpr float infinity() { return __builtin_inff(); }
    static constexpr float quiet_NaN() { return __builtin_nanf(""); }
    static constexpr float signaling_NaN() { return __builtin_nansf(""); }
    static constexpr float denorm_min() { return __FLT_DENORM_MIN__; }
};

template <> struct numeric_limits<half> {
    static constexpr bool is_specialized = true;
    static constexpr bool is_signed = true;
    static constexpr bool is_integer = false;
    static constexpr bool is_exact = false;
    static constexpr bool is_iec559 = true;
    static constexpr bool has_infinity = true;
    static constexpr bool has_quiet_NaN = true;
    static constexpr bool has_signaling_NaN = true;
    static constexpr int radix = 2;
    static constexpr int digits = 11;
    static constexpr int digits10 = 3;
    static constexpr int max_digits10 = 5;
    static constexpr int min_exponent = -13;
    static constexpr int max_exponent = 16;
    static constexpr half min() { return __builtin_bit_cast(half, (uint16_t)0x0400); }
    static constexpr half max() { return __builtin_bit_cast(half, (uint16_t)0x7bff); }
    static constexpr half lowest() { return __builtin_bit_cast(half, (uint16_t)0xfbff); }
    static constexpr half epsilon() { return __builtin_bit_cast(half, (uint16_t)0x1400); }
    static constexpr half round_error() { return __builtin_bit_cast(half, (uint16_t)0x3800); }
    static constexpr half infinity() { return __builtin_bit_cast(half, (uint16_t)0x7c00); }
    static constexpr half quiet_NaN() { return __builtin_bit_cast(half, (uint16_t)0x7e00); }
    static constexpr half signaling_NaN() { return __builtin_bit_cast(half, (uint16_t)0x7d00); }
    static constexpr half denorm_min() { return __builtin_bit_cast(half, (uint16_t)0x0001); }
};

template <> struct numeric_limits<bfloat> {
    static constexpr bool is_specialized = true;
    static constexpr bool is_signed = true;
    static constexpr bool is_integer = false;
    static constexpr bool is_exact = false;
    static constexpr bool is_iec559 = false;
    static constexpr bool has_infinity = true;
    static constexpr bool has_quiet_NaN = true;
    static constexpr bool has_signaling_NaN = true;
    static constexpr int radix = 2;
    static constexpr int digits = 8;
    static constexpr int digits10 = 2;
    static constexpr int max_digits10 = 4;
    static constexpr int min_exponent = -125;
    static constexpr int max_exponent = 128;
    static constexpr bfloat min() { return __builtin_bit_cast(bfloat, (uint16_t)0x0080); }
    static constexpr bfloat max() { return __builtin_bit_cast(bfloat, (uint16_t)0x7f7f); }
    static constexpr bfloat lowest() { return __builtin_bit_cast(bfloat, (uint16_t)0xff7f); }
    static constexpr bfloat epsilon() { return __builtin_bit_cast(bfloat, (uint16_t)0x3c00); }
    static constexpr bfloat round_error() { return __builtin_bit_cast(bfloat, (uint16_t)0x3f00); }
    static constexpr bfloat infinity() { return __builtin_bit_cast(bfloat, (uint16_t)0x7f80); }
    static constexpr bfloat quiet_NaN() { return __builtin_bit_cast(bfloat, (uint16_t)0x7fc0); }
    static constexpr bfloat signaling_NaN() { return __builtin_bit_cast(bfloat, (uint16_t)0x7fa0); }
    static constexpr bfloat denorm_min() { return __builtin_bit_cast(bfloat, (uint16_t)0x0001); }
};

// ---- metal::array -----------------------------------------------------------------
// std::array-like aggregate. `array<int, 2>({1, K})` and `array<int, 2>{1, K}` work.
template <class T, size_t N> struct array {
    T _data[N ? N : 1];
    using value_type = T;
    using size_type = size_t;
    using pointer = T*;
    using const_pointer = const T*;
    using iterator = T*;
    using const_iterator = const T*;
    constexpr T& operator[](size_t i) { return _data[i]; }
    constexpr const T& operator[](size_t i) const { return _data[i]; }
    constexpr T& at(size_t i) { return _data[i]; }
    constexpr const T& at(size_t i) const { return _data[i]; }
    constexpr T& front() { return _data[0]; }
    constexpr const T& front() const { return _data[0]; }
    constexpr T& back() { return _data[N - 1]; }
    constexpr const T& back() const { return _data[N - 1]; }
    constexpr T* data() { return _data; }
    constexpr const T* data() const { return _data; }
    constexpr iterator begin() { return _data; }
    constexpr iterator end() { return _data + N; }
    constexpr const_iterator begin() const { return _data; }
    constexpr const_iterator end() const { return _data + N; }
    constexpr const_iterator cbegin() const { return _data; }
    constexpr const_iterator cend() const { return _data + N; }
    constexpr size_t size() const { return N; }
    constexpr size_t max_size() const { return N; }
    constexpr bool empty() const { return N == 0; }
    constexpr void fill(const T& v) {
        for (size_t i = 0; i < N; ++i) _data[i] = v;
    }
};

}  // namespace metal

#pragma clang diagnostic pop
