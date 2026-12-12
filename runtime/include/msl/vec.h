// msl/vec.h — MSL vector types (vec<T,N>, packed_vec<T,N>), swizzles, operators,
// element-wise conversions, as_type and msl::builtin_as.
//
// Design (see docs/DESIGN.md, "Decisions"):
//  * vec<T,N> stores a clang ext_vector (so +,-,*,/ and friends compile to SIMD
//    code at -O2 and the sizes/alignments are Metal's: float3 is 16 bytes, half3
//    8, char3 4). bool vectors store unsigned char (0 or 1).
//  * Components x,y,z,w and r,g,b,a are union members. Every swizzle of length
//    2..4 is an empty proxy member (swz<T, i...>) of the same union: it finds the
//    components from its own address, reads as a vec, and is assignable when no
//    component repeats. The member lists are generated into vec_gen.h.
//  * Operators and functions are templates over "vector-like" operands (vec,
//    swizzle, packed_vec) and scalars, so `dot(a.xyz, b.xyz)` and `v.xy * 2.0f`
//    deduce. Operand mixing follows MSL: same element type, or a scalar that
//    converts to the element type; a float scalar with a half vector promotes the
//    result to float (as float arithmetic does in MSL).
//  * vec has a user-provided copy constructor, because the swizzle proxies have a
//    deleted one: `auto t = v.xy;` is a compile error rather than a silent copy of
//    an empty proxy. Write `float2 t = v.xy;`.
#pragma once
#include "rt.h"
#include "types.h"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#pragma clang diagnostic ignored "-Wnested-anon-types"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wpsabi"
#pragma clang diagnostic ignored "-Wunused-value"

namespace metal {

template <class T, int N> struct vec;
template <class T, int N> struct packed_vec;
// Reserved-looking name on purpose: ADL anchor, so operators declared in `metal` are found for
// swizzle proxies (which live in msl::detail, out of sight of `using namespace metal`).
struct __msl_adl_anchor {};

}  // namespace metal
namespace msl {
namespace detail {
using namespace ::metal;

template <class T, int... I> struct swz;

struct native_tag {};
template <class T> inline constexpr bool is_bool_t = std::is_same<T, bool>::value;
template <class T> using storage_t = typename std::conditional<is_bool_t<T>, unsigned char, T>::type;
template <class T, int N> using ext_t = storage_t<T> __attribute__((ext_vector_type(N)));
// Under-aligned views of a vector object's native storage. Metal accepts a float4* that is only
// element-aligned (e.g. 8 bytes); vec<T,N> is alignas(16) for struct layout, so a plain `o.v` load
// or store would be emitted as movaps. All whole-vector loads/stores go through these.
template <class V> inline typename V::native_t nat(const V& x) {
    typedef typename V::native_t __attribute__((aligned(alignof(typename V::elem)), may_alias)) U;
    return *reinterpret_cast<const U*>(&x);
}
template <class V> inline void nat_store(V& x, typename V::native_t n) {
    typedef typename V::native_t __attribute__((aligned(alignof(typename V::elem)), may_alias)) U;
    *reinterpret_cast<U*>(&x) = n;
}
template <class T, int N> struct vec_data;

}  // namespace detail
}  // namespace msl
namespace metal {
}  // namespace metal

#include "vec_gen.h"

namespace metal {
}  // namespace metal
namespace msl {
namespace detail {
using namespace ::metal;

// ---- traits: what is a vector-like operand ----------------------------------------
template <class X> struct vtr {
    using elem = void;
    static constexpr int n = 0;
};
template <class T, int N> struct vtr<vec<T, N>> {
    using elem = T;
    static constexpr int n = N;
};
template <class T, int... I> struct vtr<swz<T, I...>> {
    using elem = T;
    static constexpr int n = sizeof...(I);
};
template <class T, int N> struct vtr<packed_vec<T, N>> {
    using elem = T;
    static constexpr int n = N;
};
template <class X> inline constexpr int vn = vtr<remove_cvref_t<X>>::n;
template <class X> inline constexpr bool is_vecish = vn<X> != 0;
template <class X> using velem = typename vtr<remove_cvref_t<X>>::elem;
template <class X> inline constexpr bool is_sc = is_arith<remove_cvref_t<X>>;
template <class X> inline constexpr bool is_swz_v = false;
template <class T, int... I> inline constexpr bool is_swz_v<swz<T, I...>> = true;

constexpr bool all_distinct(const int* a, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (a[i] == a[j]) return false;
    return true;
}
template <int... I> constexpr bool distinct_f() {
    constexpr int a[sizeof...(I) ? sizeof...(I) : 1] = {I...};
    return all_distinct(a, (int)sizeof...(I));
}
template <int... I> inline constexpr bool distinct = distinct_f<I...>();

// ---- scalar conversion with MSL/GPU semantics ----------------------------------------
// float -> integer saturates and maps NaN to 0 (what Apple GPUs do; C leaves it
// undefined). Everything else converts as in C.
template <class U, class F> inline constexpr U sat_f2i(F x) {
    using W = typename std::conditional<(sizeof(F) > 4), double, float>::type;
    const W f = (W)x;
    constexpr W lo = (W)numeric_limits<U>::min();
    constexpr W hi = (W)numeric_limits<U>::max();
    if (!(f == f)) return (U)0;
    if (f <= lo) return numeric_limits<U>::min();
    if (f >= hi) return numeric_limits<U>::max();
    return (U)f;
}
template <class To, class From> inline constexpr To cvt(From x) {
    if constexpr (is_bool_t<To>) {
        return (bool)(x != 0);
    } else if constexpr (is_fp<From> && is_int<To>) {
        return sat_f2i<To>(x);
    } else {
        return static_cast<To>(x);
    }
}

template <class T, int N> inline ext_t<T, N> splat(T s) {
    const storage_t<T> e = (storage_t<T>)s;
    if constexpr (N == 2) return ext_t<T, 2>{e, e};
    else if constexpr (N == 3) return ext_t<T, 3>{e, e, e};
    else return ext_t<T, 4>{e, e, e, e};
}
template <class T, int N> inline ext_t<T, N> pack(const storage_t<T>* t) {
    if constexpr (N == 2) return ext_t<T, 2>{t[0], t[1]};
    else if constexpr (N == 3) return ext_t<T, 3>{t[0], t[1], t[2]};
    else return ext_t<T, 4>{t[0], t[1], t[2], t[3]};
}
// a comparison mask (-1 / 0 per lane, any lane width) -> bool vector storage (1 / 0)
template <int N, class M> inline ext_t<bool, N> mask_to_bool(M m) {
    return __builtin_convertvector(m, ext_t<bool, N>) & (unsigned char)1;
}

// ---- vector operand normalisation ------------------------------------------------------
template <class T, int... I> vec<T, (int)sizeof...(I)> swz_load(const swz<T, I...>& s);
template <class T, int N> inline vec<T, N> as_vec(const vec<T, N>& v) { return v; }
template <class T, int... I> inline vec<T, (int)sizeof...(I)> as_vec(const swz<T, I...>& s) { return swz_load(s); }
template <class T, int N> inline vec<T, N> as_vec(const packed_vec<T, N>& p) { return p.load(); }

// element-wise conversion of a whole vector
template <class U, class T, int N> inline vec<U, N> vec_cast(const vec<T, N>& a) {
    using To = vec<U, N>;
    if constexpr (is_same_v<T, U>) {
        return a;
    } else if constexpr (is_bool_t<U>) {
        return To(native_tag{}, mask_to_bool<N>(nat(a) != 0));
    } else if constexpr (is_fp<T> && is_int<U>) {
        typename To::native_t r{};
        for (int i = 0; i < N; ++i) r[i] = sat_f2i<U>(nat(a)[i]);
        return To(native_tag{}, r);
    } else {
        return To(native_tag{}, __builtin_convertvector(nat(a), typename To::native_t));
    }
}

// the operand `x` (scalar or vector-like) as the native vector of R = vec<E, n>
template <class R, class X> inline typename R::native_t to_native(const X& x) {
    using E = typename R::elem;
    if constexpr (is_arith<X>) {
        return splat<E, R::count>(cvt<E>(x));
    } else {
        const auto& v = as_vec(x);
        if constexpr (is_same_v<velem<X>, E>) return nat(v);
        else return vec_cast<E>(v).v;
    }
}

// ---- result type of a binary operation --------------------------------------------------
template <class T> struct tag { using type = T; };
struct bad {};

template <class E, class S, int n, bool AllowBool> constexpr auto scalar_mix() {
    if constexpr (is_bool_t<E>) {
        if constexpr (AllowBool && is_bool_t<S>) return tag<vec<E, n>>{};
        else return bad{};
    } else if constexpr (is_fp<E>) {
        if constexpr (is_fp<S>) return tag<vec<typename std::conditional<(fp_rank<S> > fp_rank<E>), S, E>::type, n>>{};
        else return tag<vec<E, n>>{};
    } else {
        if constexpr (is_fp<S>) return bad{};  // int vector with a float scalar is an MSL error
        else return tag<vec<E, n>>{};
    }
}
template <class A, class B, bool AllowBool> constexpr auto arith_result() {
    using a = remove_cvref_t<A>;
    using b = remove_cvref_t<B>;
    if constexpr (is_vecish<a> && is_vecish<b>) {
        if constexpr (vn<a> == vn<b> && is_same_v<velem<a>, velem<b>> && (AllowBool || !is_bool_t<velem<a>>))
            return tag<vec<velem<a>, vn<a>>>{};
        else
            return bad{};
    } else if constexpr (is_vecish<a> && is_arith<b>) {
        return scalar_mix<velem<a>, canon_t<b>, vn<a>, AllowBool>();
    } else if constexpr (is_arith<a> && is_vecish<b>) {
        return scalar_mix<velem<b>, canon_t<a>, vn<b>, AllowBool>();
    } else {
        return bad{};
    }
}
// operand type of + - * / (no bool vectors) and of comparisons / bitwise (bool allowed)
template <class A, class B> using arith_res_t = typename decltype(arith_result<A, B, false>())::type;
template <class A, class B> using cmp_res_t = typename decltype(arith_result<A, B, true>())::type;

// shifts: the result has the left operand's element type
template <class A, class B> constexpr auto shift_result() {
    using a = remove_cvref_t<A>;
    using b = remove_cvref_t<B>;
    if constexpr (is_vecish<a>) {
        if constexpr (is_int<velem<a>> && ((is_vecish<b> && vn<b> == vn<a> && is_int<velem<b>>) || (is_arith<b> && !is_fp<b>)))
            return tag<vec<velem<a>, vn<a>>>{};
        else return bad{};
    } else if constexpr (is_int<a> && is_vecish<b>) {
        if constexpr (is_int<velem<b>>) return tag<vec<velem<b>, vn<b>>>{};
        else return bad{};
    } else {
        return bad{};
    }
}
template <class A, class B> using shift_res_t = typename decltype(shift_result<A, B>())::type;

template <class A, class B> using int_arith_res_t =
    enable_if_t<is_int<typename arith_res_t<A, B>::elem>, arith_res_t<A, B>>;
template <class A, class B> using bitwise_res_t =
    enable_if_t<!is_fp<typename cmp_res_t<A, B>::elem>, cmp_res_t<A, B>>;
template <class A, class B> using logical_res_t =
    enable_if_t<is_bool_t<typename cmp_res_t<A, B>::elem>, cmp_res_t<A, B>>;

// number of components an argument contributes to a constructor (999: not allowed)
template <class A> constexpr int comps() {
    using a = remove_cvref_t<A>;
    if constexpr (is_arith<a>) return 1;
    else if constexpr (is_vecish<a>) return vn<a>;
    else return 999;
}
template <class... A> inline constexpr int total_comps = (0 + ... + comps<A>());

template <class T, class A> inline void put(storage_t<T>* t, int& k, const A& a) {
    if constexpr (is_arith<A>) {
        t[k++] = (storage_t<T>)cvt<T>(a);
    } else {
        const auto& v = as_vec(a);
        for (int i = 0; i < vn<A>; ++i) t[k++] = (storage_t<T>)cvt<T>(nat(v)[i]);
    }
}
template <class T, int N, class... A> inline ext_t<T, N> build(const A&... a) {
    storage_t<T> t[N];
    int k = 0;
    (put<T>(t, k, a), ...);
    return pack<T, N>(t);
}

}  // namespace detail
}  // namespace msl
namespace metal {

// ---- vec<T, N> ---------------------------------------------------------------------------
template <class T, int N> struct vec : ::msl::detail::vec_data<T, N> {
    static_assert(N >= 2 && N <= 4, "MSL vectors have 2, 3 or 4 components");
    static_assert(::msl::detail::is_arith<T> && sizeof(T) <= 8, "unsupported vector element type");
    using base = ::msl::detail::vec_data<T, N>;
    using native_t = typename base::native_t;
    using elem = T;
    using value_type = T;
    static constexpr int count = N;

    vec() : base(native_t{}) {}
    vec(const vec& o) : base(::msl::detail::nat(o)) {}
    vec& operator=(const vec& o) {
        ::msl::detail::nat_store(*this, ::msl::detail::nat(o));
        return *this;
    }
    vec(::msl::detail::native_tag, native_t n) : base(n) {}

    // splat: float4(1.0f), float4 v = 0;
    template <class S, ::msl::detail::enable_if_t<::msl::detail::is_arith<S>, int> = 0>
    vec(S s) : base(::msl::detail::splat<T, N>(::msl::detail::cvt<T>(s))) {}

    // from a swizzle or packed vector with the same element type: implicit
    template <class A, ::msl::detail::enable_if_t<::msl::detail::is_vecish<A> && ::msl::detail::vn<A> == N &&
                                               ::msl::detail::is_same_v<::msl::detail::velem<A>, T> &&
                                               !::msl::detail::is_same_v<::msl::detail::remove_cvref_t<A>, vec>,
                                           int> = 0>
    vec(const A& a) : base(::msl::detail::nat(::msl::detail::as_vec(a))) {}

    // from a vector of another element type, element-wise: float4(half4_value). Explicit,
    // like MSL, except between floating-point types (half/float/bfloat), where mixed
    // precision code is common and the conversion is exact or rounds to nearest.
    template <class A, ::msl::detail::enable_if_t<::msl::detail::is_vecish<A> && ::msl::detail::vn<A> == N &&
                                               !::msl::detail::is_same_v<::msl::detail::velem<A>, T> &&
                                               (!::msl::detail::is_fp<T> || !::msl::detail::is_fp<::msl::detail::velem<A>>),
                                           int> = 0>
    explicit vec(const A& a) : base(::msl::detail::nat(::msl::detail::vec_cast<T>(::msl::detail::as_vec(a)))) {}
    template <class A, ::msl::detail::enable_if_t<::msl::detail::is_vecish<A> && ::msl::detail::vn<A> == N &&
                                               !::msl::detail::is_same_v<::msl::detail::velem<A>, T> &&
                                               ::msl::detail::is_fp<T> && ::msl::detail::is_fp<::msl::detail::velem<A>>,
                                           int> = 0>
    vec(const A& a) : base(::msl::detail::nat(::msl::detail::vec_cast<T>(::msl::detail::as_vec(a)))) {}

    // any mix of scalars and vectors whose components add up to N
    template <class A0, class A1, class... R,
              ::msl::detail::enable_if_t<::msl::detail::total_comps<A0, A1, R...> == N, int> = 0>
    vec(const A0& a0, const A1& a1, const R&... r) : base(::msl::detail::build<T, N>(a0, a1, r...)) {}

    T& operator[](int i) { return reinterpret_cast<T*>(this)[i]; }
    const T& operator[](int i) const { return reinterpret_cast<const T*>(this)[i]; }

    // compound assignment: the result of the plain operator converts back to vec
#define MSL_VEC_COMPOUND(ASSIGN, OP, RES)                                \
    template <class B, class R = ::msl::detail::RES<vec, B>>                    \
    vec& operator ASSIGN(const B& b) {                                   \
        *this = vec(*this OP b);                                         \
        return *this;                                                    \
    }
    MSL_VEC_COMPOUND(+=, +, arith_res_t)
    MSL_VEC_COMPOUND(-=, -, arith_res_t)
    MSL_VEC_COMPOUND(*=, *, arith_res_t)
    MSL_VEC_COMPOUND(/=, /, arith_res_t)
    MSL_VEC_COMPOUND(%=, %, int_arith_res_t)
    MSL_VEC_COMPOUND(&=, &, bitwise_res_t)
    MSL_VEC_COMPOUND(|=, |, bitwise_res_t)
    MSL_VEC_COMPOUND(^=, ^, bitwise_res_t)
    MSL_VEC_COMPOUND(<<=, <<, shift_res_t)
    MSL_VEC_COMPOUND(>>=, >>, shift_res_t)
#undef MSL_VEC_COMPOUND

    vec& operator++() {
        ::msl::detail::nat_store(*this, ::msl::detail::nat(*this) + (::msl::detail::storage_t<T>)1);
        return *this;
    }
    vec& operator--() {
        ::msl::detail::nat_store(*this, ::msl::detail::nat(*this) - (::msl::detail::storage_t<T>)1);
        return *this;
    }
    vec operator++(int) {
        vec t(*this);
        ++*this;
        return t;
    }
    vec operator--(int) {
        vec t(*this);
        --*this;
        return t;
    }
};

// ---- swizzle proxy --------------------------------------------------------------------------
// An empty object living at the address of the vector's components. Kept as small as
// possible (it is instantiated once per element type and swizzle, ~340 times): the
// reading and compound-assignment helpers are free functions.
}  // namespace metal
namespace msl {
namespace detail {
using namespace ::metal;
template <class T, int... I> struct swz : ::metal::__msl_adl_anchor {
    static constexpr int count = (int)sizeof...(I);
    static_assert(count >= 2 && count <= 4, "swizzles have 2 to 4 components");
    using vec_t = vec<T, count>;
    using elem = T;

    swz() = default;
    swz(const swz&) = delete;  // `auto t = v.xy;` would copy an empty proxy: make it an error
    swz& operator=(const vec_t& r);
    swz& operator=(const swz& o);
};

template <class T, int... I> inline const T* swz_ptr(const swz<T, I...>& s) {
    return reinterpret_cast<const T*>(&s);
}
template <class T, int... I> inline T* swz_ptr(swz<T, I...>& s) { return reinterpret_cast<T*>(&s); }
template <class T, int... I> inline vec<T, (int)sizeof...(I)> swz_load(const swz<T, I...>& s) {
    using V = vec<T, (int)sizeof...(I)>;
    const T* q = swz_ptr(s);
    return V(native_tag{}, typename V::native_t{(storage_t<T>)q[I]...});
}

template <class T, int... I> inline swz<T, I...>& swz<T, I...>::operator=(const vec_t& r) {
    static_assert(distinct<I...>, "a swizzle with a repeated component cannot be assigned to");
    const vec_t tmp(r);  // r may alias the vector this proxy writes into (`a.yx = a`)
    T* q = swz_ptr(*this);
    int k = 0;
    ((q[I] = tmp[k++]), ...);
    return *this;
}
template <class T, int... I> inline swz<T, I...>& swz<T, I...>::operator=(const swz& o) {
    return *this = swz_load(o);
}

#define MSL_SWZ_COMPOUND(ASSIGN, OP, RES)                                                          \
    template <class S, class B, ::msl::detail::enable_if_t<::msl::detail::is_swz_v<S>, int> = 0,                \
              class R = ::msl::detail::RES<S, B>>                                                         \
    inline S& operator ASSIGN(S& s, const B& b) {                                                  \
        return s = typename S::vec_t(::msl::detail::swz_load(s) OP b);                                    \
    }
MSL_SWZ_COMPOUND(+=, +, arith_res_t)
MSL_SWZ_COMPOUND(-=, -, arith_res_t)
MSL_SWZ_COMPOUND(*=, *, arith_res_t)
MSL_SWZ_COMPOUND(/=, /, arith_res_t)
MSL_SWZ_COMPOUND(%=, %, int_arith_res_t)
MSL_SWZ_COMPOUND(&=, &, bitwise_res_t)
MSL_SWZ_COMPOUND(|=, |, bitwise_res_t)
MSL_SWZ_COMPOUND(^=, ^, bitwise_res_t)
MSL_SWZ_COMPOUND(<<=, <<, shift_res_t)
MSL_SWZ_COMPOUND(>>=, >>, shift_res_t)
#undef MSL_SWZ_COMPOUND
}  // namespace detail
}  // namespace msl
namespace metal {

// ---- packed vectors: element alignment, no padding ---------------------------------------------
#define MSL_PACKED_COMMON(N)                                                                    \
    using elem = T;                                                                              \
    static constexpr int count = N;                                                              \
    packed_vec() = default;                                                                      \
    packed_vec(const vec<T, N>& v) { store(v); }                                                 \
    packed_vec& operator=(const vec<T, N>& v) {                                                  \
        store(v);                                                                                \
        return *this;                                                                            \
    }                                                                                            \
    vec<T, N> load() const {                                                                     \
        ::msl::detail::storage_t<T> t[N];                                                               \
        for (int i = 0; i < N; ++i) t[i] = (::msl::detail::storage_t<T>)d_[i];                          \
        return vec<T, N>(::msl::detail::native_tag{}, ::msl::detail::pack<T, N>(t));                           \
    }                                                                                            \
    void store(const vec<T, N>& v) {                                                             \
        for (int i = 0; i < N; ++i) d_[i] = v[i];                                                \
    }                                                                                            \
    T& operator[](int i) { return d_[i]; }                                                       \
    const T& operator[](int i) const { return d_[i]; }

template <class T> struct packed_vec<T, 2> {
    union {
        struct { T x, y; };
        struct { T r, g; };
        T d_[2];
    };
    MSL_PACKED_COMMON(2)
};
template <class T> struct packed_vec<T, 3> {
    union {
        struct { T x, y, z; };
        struct { T r, g, b; };
        T d_[3];
    };
    MSL_PACKED_COMMON(3)
};
template <class T> struct packed_vec<T, 4> {
    union {
        struct { T x, y, z, w; };
        struct { T r, g, b, a; };
        T d_[4];
    };
    MSL_PACKED_COMMON(4)
};
#undef MSL_PACKED_COMMON

// ---- operators -----------------------------------------------------------------------------------
// OP is the MSL operator, NATIVE the operator applied to the ext_vectors (&& and ||
// on bool vectors are bitwise and/or on their 0/1 lanes).
#define MSL_ARITH_OP(OP, NATIVE, RES)                                                          \
    template <class A, class B, class R = ::msl::detail::RES<A, B>>                                   \
    inline R operator OP(const A& a, const B& b) {                                             \
        return R(::msl::detail::native_tag{}, ::msl::detail::to_native<R>(a) NATIVE ::msl::detail::to_native<R>(b)); \
    }
MSL_ARITH_OP(+, +, arith_res_t)
MSL_ARITH_OP(-, -, arith_res_t)
MSL_ARITH_OP(*, *, arith_res_t)
MSL_ARITH_OP(/, /, arith_res_t)
MSL_ARITH_OP(%, %, int_arith_res_t)
MSL_ARITH_OP(&, &, bitwise_res_t)
MSL_ARITH_OP(|, |, bitwise_res_t)
MSL_ARITH_OP(^, ^, bitwise_res_t)
MSL_ARITH_OP(&&, &, logical_res_t)
MSL_ARITH_OP(||, |, logical_res_t)
#undef MSL_ARITH_OP

#define MSL_SHIFT_OP(OP)                                                                   \
    template <class A, class B, class R = ::msl::detail::shift_res_t<A, B>>                       \
    inline R operator OP(const A& a, const B& b) {                                         \
        return R(::msl::detail::native_tag{}, ::msl::detail::to_native<R>(a) OP ::msl::detail::to_native<R>(b)); \
    }
MSL_SHIFT_OP(<<)
MSL_SHIFT_OP(>>)
#undef MSL_SHIFT_OP

#define MSL_CMP_OP(OP)                                                                     \
    template <class A, class B, class R = ::msl::detail::cmp_res_t<A, B>>                         \
    inline vec<bool, R::count> operator OP(const A& a, const B& b) {                       \
        return vec<bool, R::count>(::msl::detail::native_tag{},                                   \
            ::msl::detail::mask_to_bool<R::count>(::msl::detail::to_native<R>(a) OP ::msl::detail::to_native<R>(b))); \
    }
MSL_CMP_OP(==)
MSL_CMP_OP(!=)
MSL_CMP_OP(<)
MSL_CMP_OP(>)
MSL_CMP_OP(<=)
MSL_CMP_OP(>=)
#undef MSL_CMP_OP

// unary
template <class A, ::msl::detail::enable_if_t<::msl::detail::is_vecish<A> && !::msl::detail::is_bool_t<::msl::detail::velem<A>>, int> = 0>
inline vec<::msl::detail::velem<A>, ::msl::detail::vn<A>> operator-(const A& a) {
    using R = vec<::msl::detail::velem<A>, ::msl::detail::vn<A>>;
    return R(::msl::detail::native_tag{}, -::msl::detail::nat(::msl::detail::as_vec(a)));
}
template <class A, ::msl::detail::enable_if_t<::msl::detail::is_vecish<A> && !::msl::detail::is_bool_t<::msl::detail::velem<A>>, int> = 0>
inline vec<::msl::detail::velem<A>, ::msl::detail::vn<A>> operator+(const A& a) {
    return ::msl::detail::as_vec(a);
}
template <class A, ::msl::detail::enable_if_t<::msl::detail::is_vecish<A> && ::msl::detail::is_int<::msl::detail::velem<A>>, int> = 0>
inline vec<::msl::detail::velem<A>, ::msl::detail::vn<A>> operator~(const A& a) {
    using R = vec<::msl::detail::velem<A>, ::msl::detail::vn<A>>;
    return R(::msl::detail::native_tag{}, ~::msl::detail::nat(::msl::detail::as_vec(a)));
}
template <class A, ::msl::detail::enable_if_t<::msl::detail::is_vecish<A> && ::msl::detail::is_bool_t<::msl::detail::velem<A>>, int> = 0>
inline vec<bool, ::msl::detail::vn<A>> operator!(const A& a) {
    return vec<bool, ::msl::detail::vn<A>>(::msl::detail::native_tag{}, ::msl::detail::nat(::msl::detail::as_vec(a)) ^ (unsigned char)1);
}

// ---- vector type names ------------------------------------------------------------------------------
#define MSL_VEC_TYPES(NAME, T)                                \
    using NAME##2 = vec<T, 2>;                                \
    using NAME##3 = vec<T, 3>;                                \
    using NAME##4 = vec<T, 4>;                                \
    using packed_##NAME##2 = packed_vec<T, 2>;                \
    using packed_##NAME##3 = packed_vec<T, 3>;                \
    using packed_##NAME##4 = packed_vec<T, 4>;
MSL_VEC_TYPES(float, float)
MSL_VEC_TYPES(half, half)
MSL_VEC_TYPES(bfloat, bfloat)
MSL_VEC_TYPES(char, char)
MSL_VEC_TYPES(uchar, uchar)
MSL_VEC_TYPES(short, short)
MSL_VEC_TYPES(ushort, ushort)
MSL_VEC_TYPES(int, int)
MSL_VEC_TYPES(uint, uint)
MSL_VEC_TYPES(long, long)
MSL_VEC_TYPES(ulong, ulong)
MSL_VEC_TYPES(bool, bool)
#undef MSL_VEC_TYPES

// ---- as_type -------------------------------------------------------------------------------------------
// Bit cast between types of the same size (MSL: also float3 <-> float4, whose sizes match).
template <class To, class From> inline To as_type(const From& f) {
    if constexpr (::msl::detail::is_swz_v<From>) {
        return as_type<To>(::msl::detail::swz_load(f));
    } else {
        static_assert(sizeof(To) == sizeof(From), "as_type: source and destination sizes differ");
        To r;
        __builtin_memcpy((void*)&r, (const void*)&f, sizeof(To));
        return r;
    }
}

}  // namespace metal

// ---- msl::builtin_as ------------------------------------------------------------------------------------
namespace msl {
// The value of built-in kernel input `b` of the current thread as the kernel
// parameter's declared type T: a scalar takes [0], a 2/3/4-component vector the
// first components. Emitted by the rewriter in kernel thunks.
template <class T> inline T builtin_as(rt::Builtin b) {
    const uint32_t* p = rt::builtin_ptr(b);
    if constexpr (detail::is_vecish<T>) {
        using E = detail::velem<T>;
        constexpr int n = detail::vn<T>;
        if constexpr (n == 2) return T((E)p[0], (E)p[1]);
        else if constexpr (n == 3) return T((E)p[0], (E)p[1], (E)p[2]);
        else return T((E)p[0], (E)p[1], (E)p[2], (E)p[3]);
    } else {
        static_assert(detail::is_arith<T>, "builtin_as: scalar or vector type expected");
        return (T)p[0];
    }
}
}  // namespace msl

#pragma clang diagnostic pop
