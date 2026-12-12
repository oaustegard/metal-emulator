// msl/matrix.h — MSL matrices: matrix<T, C, R> has C columns of R components
// (float3x2 is 3 columns, 2 rows), stored as C column vectors, so sizes and
// alignments follow the column vector types. Construction is by columns, by C*R
// scalars in column-major order, or by one scalar for the diagonal.
// m[i] is column i; matrix * vector, vector * matrix, matrix * matrix, + - and
// scalar * / are provided, plus transpose() and determinant().
#pragma once
#include "math.h"
#include "vec.h"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wpsabi"

namespace metal {

template <class T, int C, int R> struct matrix;

}  // namespace metal
namespace msl {
namespace detail {
using namespace ::metal;
template <class X> inline constexpr bool is_matrix_v = false;
template <class T, int C, int R> inline constexpr bool is_matrix_v<matrix<T, C, R>> = true;

template <class T, int R, class A> inline constexpr bool is_col =
    is_vecish<A> && vn<A> == R && is_same_v<velem<A>, T>;
}  // namespace detail
}  // namespace msl
namespace metal {

template <class T, int C, int R> struct matrix {
    static_assert(C >= 2 && C <= 4 && R >= 2 && R <= 4, "MSL matrices have 2 to 4 columns and rows");
    static_assert(::msl::detail::is_fp<T>, "matrix element type must be floating point");
    using col_t = vec<T, R>;
    using elem = T;
    static constexpr int columns = C;
    static constexpr int rows = R;

    col_t cols[C];

    matrix() = default;

    // diagonal matrix: float3x3(1.0f) is the identity
    template <class S, ::msl::detail::enable_if_t<::msl::detail::is_arith<S>, int> = 0>
    explicit matrix(S s) {
        for (int j = 0; j < C; ++j)
            for (int i = 0; i < R; ++i) cols[j][i] = (i == j) ? ::msl::detail::cvt<T>(s) : T(0);
    }
    // C column vectors
    template <class... A, ::msl::detail::enable_if_t<(sizeof...(A) == C) && (::msl::detail::is_col<T, R, A> && ...), int> = 0>
    matrix(const A&... a) {
        int j = 0;
        ((cols[j++] = col_t(a)), ...);
    }
    // C * R scalars, column-major
    template <class... A, ::msl::detail::enable_if_t<(sizeof...(A) == C * R) && (sizeof...(A) > 1) && (::msl::detail::is_sc<A> && ...), int> = 0>
    matrix(const A&... a) {
        const T t[] = {::msl::detail::cvt<T>(a)...};
        for (int j = 0; j < C; ++j)
            for (int i = 0; i < R; ++i) cols[j][i] = t[j * R + i];
    }
    // another element type
    template <class U, ::msl::detail::enable_if_t<!::msl::detail::is_same_v<U, T>, int> = 0>
    explicit matrix(const matrix<U, C, R>& o) {
        for (int j = 0; j < C; ++j) cols[j] = col_t(o.cols[j]);
    }

    col_t& operator[](int j) { return cols[j]; }
    const col_t& operator[](int j) const { return cols[j]; }
};

#define MSL_MATRIX_TYPES(NAME, T)                                                          \
    using NAME##2x2 = matrix<T, 2, 2>; using NAME##2x3 = matrix<T, 2, 3>; using NAME##2x4 = matrix<T, 2, 4>; \
    using NAME##3x2 = matrix<T, 3, 2>; using NAME##3x3 = matrix<T, 3, 3>; using NAME##3x4 = matrix<T, 3, 4>; \
    using NAME##4x2 = matrix<T, 4, 2>; using NAME##4x3 = matrix<T, 4, 3>; using NAME##4x4 = matrix<T, 4, 4>;
MSL_MATRIX_TYPES(float, float)
MSL_MATRIX_TYPES(half, half)
#undef MSL_MATRIX_TYPES

// matrix * vector: the vector has C components, the result R
template <class T, int C, int R, class V,
          ::msl::detail::enable_if_t<::msl::detail::is_vecish<V> && ::msl::detail::vn<V> == C && ::msl::detail::is_same_v<::msl::detail::velem<V>, T>, int> = 0>
inline vec<T, R> operator*(const matrix<T, C, R>& m, const V& v) {
    const auto& x = ::msl::detail::as_vec(v);
    vec<T, R> r = m.cols[0] * x[0];
    for (int j = 1; j < C; ++j) r = r + m.cols[j] * x[j];
    return r;
}
// vector * matrix: the vector has R components, the result C; component j is dot(v, column j)
template <class T, int C, int R, class V,
          ::msl::detail::enable_if_t<::msl::detail::is_vecish<V> && ::msl::detail::vn<V> == R && ::msl::detail::is_same_v<::msl::detail::velem<V>, T>, int> = 0>
inline vec<T, C> operator*(const V& v, const matrix<T, C, R>& m) {
    vec<T, C> r;
    for (int j = 0; j < C; ++j) r[j] = dot(v, m.cols[j]);
    return r;
}
// (C1 x R1) * (C2 x R2) needs C1 == R2 and gives C2 x R1
template <class T, int C1, int R1, int C2, int R2, ::msl::detail::enable_if_t<C1 == R2, int> = 0>
inline matrix<T, C2, R1> operator*(const matrix<T, C1, R1>& a, const matrix<T, C2, R2>& b) {
    matrix<T, C2, R1> r;
    for (int j = 0; j < C2; ++j) r.cols[j] = a * b.cols[j];
    return r;
}
template <class T, int C, int R> inline matrix<T, C, R> operator+(const matrix<T, C, R>& a, const matrix<T, C, R>& b) {
    matrix<T, C, R> r;
    for (int j = 0; j < C; ++j) r.cols[j] = a.cols[j] + b.cols[j];
    return r;
}
template <class T, int C, int R> inline matrix<T, C, R> operator-(const matrix<T, C, R>& a, const matrix<T, C, R>& b) {
    matrix<T, C, R> r;
    for (int j = 0; j < C; ++j) r.cols[j] = a.cols[j] - b.cols[j];
    return r;
}
template <class T, int C, int R> inline matrix<T, C, R> operator-(const matrix<T, C, R>& a) {
    matrix<T, C, R> r;
    for (int j = 0; j < C; ++j) r.cols[j] = -a.cols[j];
    return r;
}
template <class T, int C, int R, class S, ::msl::detail::enable_if_t<::msl::detail::is_sc<S>, int> = 0>
inline matrix<T, C, R> operator*(const matrix<T, C, R>& a, const S& s) {
    matrix<T, C, R> r;
    for (int j = 0; j < C; ++j) r.cols[j] = a.cols[j] * ::msl::detail::cvt<T>(s);
    return r;
}
template <class T, int C, int R, class S, ::msl::detail::enable_if_t<::msl::detail::is_sc<S>, int> = 0>
inline matrix<T, C, R> operator*(const S& s, const matrix<T, C, R>& a) {
    return a * s;
}
template <class T, int C, int R, class S, ::msl::detail::enable_if_t<::msl::detail::is_sc<S>, int> = 0>
inline matrix<T, C, R> operator/(const matrix<T, C, R>& a, const S& s) {
    matrix<T, C, R> r;
    for (int j = 0; j < C; ++j) r.cols[j] = a.cols[j] / ::msl::detail::cvt<T>(s);
    return r;
}
template <class T, int C, int R> inline matrix<T, C, R>& operator+=(matrix<T, C, R>& a, const matrix<T, C, R>& b) {
    return a = a + b;
}
template <class T, int C, int R> inline matrix<T, C, R>& operator-=(matrix<T, C, R>& a, const matrix<T, C, R>& b) {
    return a = a - b;
}
template <class T, int C, int R, class S, ::msl::detail::enable_if_t<::msl::detail::is_sc<S>, int> = 0>
inline matrix<T, C, R>& operator*=(matrix<T, C, R>& a, const S& s) {
    return a = a * s;
}
template <class T, int N> inline matrix<T, N, N>& operator*=(matrix<T, N, N>& a, const matrix<T, N, N>& b) {
    return a = a * b;
}

template <class T, int C, int R> inline matrix<T, R, C> transpose(const matrix<T, C, R>& m) {
    matrix<T, R, C> r;
    for (int j = 0; j < C; ++j)
        for (int i = 0; i < R; ++i) r.cols[i][j] = m.cols[j][i];
    return r;
}

template <class T> inline T determinant(const matrix<T, 2, 2>& m) {
    return (T)((float)m[0][0] * (float)m[1][1] - (float)m[1][0] * (float)m[0][1]);
}
template <class T> inline T determinant(const matrix<T, 3, 3>& m) {
    const float a = m[0][0], b = m[1][0], c = m[2][0];
    const float d = m[0][1], e = m[1][1], f = m[2][1];
    const float g = m[0][2], h = m[1][2], i = m[2][2];
    return (T)(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g));
}
template <class T> inline T determinant(const matrix<T, 4, 4>& m) {
    float a[4][4];
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i) a[i][j] = (float)m[j][i];
    auto d3 = [&](int r0, int r1, int r2, int c0, int c1, int c2) {
        return a[r0][c0] * (a[r1][c1] * a[r2][c2] - a[r1][c2] * a[r2][c1]) -
               a[r0][c1] * (a[r1][c0] * a[r2][c2] - a[r1][c2] * a[r2][c0]) +
               a[r0][c2] * (a[r1][c0] * a[r2][c1] - a[r1][c1] * a[r2][c0]);
    };
    return (T)(a[0][0] * d3(1, 2, 3, 1, 2, 3) - a[0][1] * d3(1, 2, 3, 0, 2, 3) +
               a[0][2] * d3(1, 2, 3, 0, 1, 3) - a[0][3] * d3(1, 2, 3, 0, 1, 2));
}

}  // namespace metal

#pragma clang diagnostic pop
