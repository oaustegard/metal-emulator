// msl/simdgroup_matrix.h — simdgroup_matrix<T, 8, 8> and its collectives (namespace metal).
//
// On Apple hardware each lane of a SIMD-group holds two elements of an 8x8 matrix
// (`thread_elements()`): lane l holds row fm, columns fn and fn+1 with
//     qid = l / 4;  fm = (qid & 4) + ((l / 2) % 4);  fn = (qid & 2) * 2 + (l % 2) * 2
// (the layout MLX's steel kernels rely on). Here every lane keeps the whole 8x8 matrix
// in its copy, but only the lane's own two elements are authoritative as input to an
// operation: each operation gathers each lane's own elements, so a kernel that edits
// `thread_elements()` behaves as on the GPU, and after an operation every lane's copy is
// complete again.
//
//   simdgroup_load     two rendezvous. After the first every lane has arrived (so
//                      threadgroup memory written before the call is visible), then each
//                      lane reads its own two elements in its own fiber (the race
//                      detector sees real threads), then the second exchanges them.
//   simdgroup_store    one rendezvous, then each lane writes its own two elements.
//   simdgroup_multiply[_accumulate]
//                      one rendezvous that computes D = A*B (+ C) in float and hands
//                      every lane the full result. Half and bfloat results round once.
//
// A lane that reaches one of these in divergent control flow (the active lanes are not
// all lanes of the SIMD-group) records a `collective_divergence` warning at the call
// site; Metal makes that undefined. A SIMD-group of fewer than 32 lanes (the last one of
// a threadgroup whose size is not a multiple of 32) is flagged the same way and the
// elements of the missing lanes keep their old values.
//
// `matrix_origin` is (x, y) = (column, row) of the top-left element in the source
// matrix; `elements_per_row` is its row pitch. `transpose_matrix` reads or writes the
// transposed 8x8 tile.
#pragma once
#include <cstdint>
#include <type_traits>

#include "rt.h"
#include "types.h"
#include "vec.h"

namespace msl {
namespace rt {
MSL_RT_API void collective_warn(const Site& site, const char* what);
}
}  // namespace msl

#ifndef MSLRT_INLINE
#define MSLRT_INLINE inline __attribute__((always_inline))
#endif

namespace metal {

}  // namespace metal
namespace msl {
namespace sgm_detail {
using namespace ::metal;

MSLRT_INLINE uint32_t lane_id() { return ::msl::rt::builtin_ptr(::msl::rt::Builtin::thread_index_in_simdgroup)[0]; }
// first element of the pair lane l holds: row fm, column fn (and fn + 1)
MSLRT_INLINE void lane_elem(uint32_t l, int& fm, int& fn) {
    const int qid = int(l / 4);
    fm = (qid & 4) + int((l / 2) % 4);
    fn = (qid & 2) * 2 + int(l % 2) * 2;
}
// 8x8 element (r, c) of a tile at `origin` with row pitch `epr`, optionally transposed
MSLRT_INLINE uint64_t tile_index(int r, int c, uint64_t epr, uint64_t ox, uint64_t oy, bool tr) {
    return tr ? (oy + uint64_t(c)) * epr + ox + uint64_t(r) : (oy + uint64_t(r)) * epr + ox + uint64_t(c);
}

struct SiteCtx {
    ::msl::rt::Site site;
};
// Rendezvous: runs once all lanes have arrived; flags divergent participation.
inline void check_fn(void* ctx, const void* const*, void* const*, uint64_t mask, uint32_t width) {
    const uint64_t all = width >= 64 ? ~0ull : ((1ull << width) - 1);
    if ((mask & all) != all || width < 32)
        ::msl::rt::collective_warn(static_cast<SiteCtx*>(ctx)->site,
                                   "simdgroup_matrix operation reached by only some lanes of the SIMD-group "
                                   "(undefined in Metal; the missing lanes' elements are not updated)");
}
}  // namespace sgm_detail
}  // namespace msl
namespace metal {

template <class T, int Cols, int Rows>
struct simdgroup_matrix {
    static_assert(Cols == 8 && Rows == 8, "simdgroup_matrix is 8x8 only");
    using value_type = T;
    static constexpr int kCols = Cols, kRows = Rows;

    alignas(8) T _m[8][8];  // [row][column]

    simdgroup_matrix() {
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c) _m[r][c] = T(0);
    }
    // simdgroup_matrix(v): v on the diagonal, zero elsewhere (as the MSL matrix types)
    explicit simdgroup_matrix(T v) {
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c) _m[r][c] = (r == c) ? v : T(0);
    }

    // The two elements this lane holds. Writes change this lane's share only.
    MSLRT_INLINE vec<T, 2>& thread_elements() {
        int fm, fn;
        ::msl::sgm_detail::lane_elem(::msl::sgm_detail::lane_id(), fm, fn);
        return *reinterpret_cast<vec<T, 2>*>(&_m[fm][fn]);
    }
    MSLRT_INLINE const vec<T, 2>& thread_elements() const {
        int fm, fn;
        ::msl::sgm_detail::lane_elem(::msl::sgm_detail::lane_id(), fm, fn);
        return *reinterpret_cast<const vec<T, 2>*>(&_m[fm][fn]);
    }
};

template <class T> using simdgroup_matrix_8x8 = simdgroup_matrix<T, 8, 8>;
using simdgroup_half8x8 = simdgroup_matrix<half, 8, 8>;
using simdgroup_float8x8 = simdgroup_matrix<float, 8, 8>;
using simdgroup_bfloat8x8 = simdgroup_matrix<bfloat, 8, 8>;

template <class T, int Cols, int Rows>
MSLRT_INLINE simdgroup_matrix<T, Cols, Rows> make_filled_simdgroup_matrix(T v) {
    simdgroup_matrix<T, Cols, Rows> m;
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) m._m[r][c] = v;
    return m;
}

}  // namespace metal
namespace msl {
namespace sgm_detail {
using namespace ::metal;
// Exchange: every active lane's own two elements go into every active lane's copy.
template <class M>
inline void gather_fn(void*, const void* const* in, void* const* out, uint64_t mask, uint32_t width) {
    for (uint32_t l = 0; l < width; ++l) {
        if (!((mask >> l) & 1)) continue;
        int fm, fn;
        lane_elem(l, fm, fn);
        const M* src = static_cast<const M*>(in[l]);
        for (int k = 0; k < 2; ++k) {
            const auto v = src->_m[fm][fn + k];
            for (uint32_t t = 0; t < width; ++t)
                if ((mask >> t) & 1) static_cast<M*>(out[t])->_m[fm][fn + k] = v;
        }
    }
}

template <class D, class A, class B, class C>
struct MulArgs {
    const A* a;
    const B* b;
    const C* c;  // may be null
};
template <class D, class A, class B, class C>
inline void mul_fn(void* ctx, const void* const* in, void* const* out, uint64_t mask, uint32_t width) {
    using Args = MulArgs<D, A, B, C>;
    check_fn(ctx, in, out, mask, width);
    float a[8][8] = {}, b[8][8] = {}, c[8][8] = {};
    bool have_c = false;
    for (uint32_t l = 0; l < width; ++l) {
        if (!((mask >> l) & 1)) continue;
        int fm, fn;
        lane_elem(l, fm, fn);
        const Args* ar = static_cast<const Args*>(in[l]);
        for (int k = 0; k < 2; ++k) {
            a[fm][fn + k] = float(ar->a->_m[fm][fn + k]);
            b[fm][fn + k] = float(ar->b->_m[fm][fn + k]);
            if (ar->c) {
                have_c = true;
                c[fm][fn + k] = float(ar->c->_m[fm][fn + k]);
            }
        }
    }
    D d;
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < 8; ++k) acc += a[i][k] * b[k][j];
            if (have_c) acc += c[i][j];
            d._m[i][j] = static_cast<typename D::value_type>(acc);
        }
    for (uint32_t t = 0; t < width; ++t)
        if ((mask >> t) & 1) *static_cast<D*>(out[t]) = d;
}
}  // namespace sgm_detail
}  // namespace msl
namespace metal {

template <class T, class U>
MSLRT_INLINE void simdgroup_load(simdgroup_matrix<T, 8, 8>& d, const U* src, ulong elements_per_row = 8,
                                 ulong2 matrix_origin = ulong2(0, 0), bool transpose_matrix = false,
                                 ::msl::rt::Site site = MSL_SITE()) {
    using M = simdgroup_matrix<T, 8, 8>;
    ::msl::sgm_detail::SiteCtx cx{site};
    ::msl::rt::simd_collective(site, &d, &d, ::msl::sgm_detail::check_fn, &cx);  // all lanes have arrived
    int fm, fn;
    ::msl::sgm_detail::lane_elem(::msl::sgm_detail::lane_id(), fm, fn);
    for (int k = 0; k < 2; ++k)
        d._m[fm][fn + k] = static_cast<T>(
            src[::msl::sgm_detail::tile_index(fm, fn + k, elements_per_row, matrix_origin.x, matrix_origin.y, transpose_matrix)]);
    ::msl::rt::simd_collective(site, &d, &d, ::msl::sgm_detail::gather_fn<M>, nullptr);
}

template <class T, class U>
MSLRT_INLINE void simdgroup_store(const simdgroup_matrix<T, 8, 8>& a, U* dst, ulong elements_per_row = 8,
                                  ulong2 matrix_origin = ulong2(0, 0), bool transpose_matrix = false,
                                  ::msl::rt::Site site = MSL_SITE()) {
    ::msl::sgm_detail::SiteCtx cx{site};
    ::msl::rt::simd_collective(site, &a, nullptr, ::msl::sgm_detail::check_fn, &cx);
    int fm, fn;
    ::msl::sgm_detail::lane_elem(::msl::sgm_detail::lane_id(), fm, fn);
    for (int k = 0; k < 2; ++k)
        dst[::msl::sgm_detail::tile_index(fm, fn + k, elements_per_row, matrix_origin.x, matrix_origin.y, transpose_matrix)] =
            static_cast<U>(a._m[fm][fn + k]);
}

// d = a * b + c (d may alias a, b or c)
template <class TD, class TA, class TB, class TC>
MSLRT_INLINE void simdgroup_multiply_accumulate(simdgroup_matrix<TD, 8, 8>& d, const simdgroup_matrix<TA, 8, 8>& a,
                                                const simdgroup_matrix<TB, 8, 8>& b, const simdgroup_matrix<TC, 8, 8>& c,
                                                ::msl::rt::Site site = MSL_SITE()) {
    using Args = ::msl::sgm_detail::MulArgs<simdgroup_matrix<TD, 8, 8>, simdgroup_matrix<TA, 8, 8>, simdgroup_matrix<TB, 8, 8>,
                                     simdgroup_matrix<TC, 8, 8>>;
    Args ar{&a, &b, &c};
    ::msl::sgm_detail::SiteCtx cx{site};
    ::msl::rt::simd_collective(site, &ar, &d,
                               ::msl::sgm_detail::mul_fn<simdgroup_matrix<TD, 8, 8>, simdgroup_matrix<TA, 8, 8>,
                                                  simdgroup_matrix<TB, 8, 8>, simdgroup_matrix<TC, 8, 8>>,
                               &cx);
}

// d = a * b
template <class TD, class TA, class TB>
MSLRT_INLINE void simdgroup_multiply(simdgroup_matrix<TD, 8, 8>& d, const simdgroup_matrix<TA, 8, 8>& a,
                                     const simdgroup_matrix<TB, 8, 8>& b, ::msl::rt::Site site = MSL_SITE()) {
    using NoC = simdgroup_matrix<TD, 8, 8>;
    using Args = ::msl::sgm_detail::MulArgs<simdgroup_matrix<TD, 8, 8>, simdgroup_matrix<TA, 8, 8>, simdgroup_matrix<TB, 8, 8>, NoC>;
    Args ar{&a, &b, nullptr};
    ::msl::sgm_detail::SiteCtx cx{site};
    ::msl::rt::simd_collective(
        site, &ar, &d,
        ::msl::sgm_detail::mul_fn<simdgroup_matrix<TD, 8, 8>, simdgroup_matrix<TA, 8, 8>, simdgroup_matrix<TB, 8, 8>, NoC>, &cx);
}

}  // namespace metal
