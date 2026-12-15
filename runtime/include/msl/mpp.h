// msl/mpp.h — MetalPerformancePrimitives: mpp::tensor_ops::matmul2d and cooperative_tensor.
//
// Reconstructed from Apple's MPP guide, sample code, compiler logs and production
// kernels (docs: the research notes behind this file are cited per rule below; Apple's
// header text is not public). Layout, in the (inner, outer) extent order of <metal_tensor>:
//     left  (K, M), or (M, K) when transpose_left
//     right (N, K), or (K, N) when transpose_right
//     dest  (N, M)
//     D[m][n] = sum_k A[m][k] * B[k][n]            (+ D[m][n] in multiply_accumulate)
//
// Scopes: execution_thread (one thread, no rendezvous), execution_simdgroup (the caller's
// SIMD-group), execution_simdgroups<N> (the first N SIMD-groups of the threadgroup). A
// scope other than thread is a collective: every unfinished thread of it must call `run`
// at the same site (rt::group_collective). `run` is two rendezvous: after the first, every
// thread reads its interleaved share of both operand tiles in its own fiber, so the race
// and uninitialised-read detectors see real threads; the second computes once, in float
// (int32 for int8 x int8), and each element rounds once into the destination type.
//
// ---- the emulator's choices where Apple's behaviour is undocumented or device-specific
//  * Cooperative tensor element distribution is device-specific on hardware (three real
//    layouts are documented). The emulator uses one fixed layout, built so erisinky's
//    register epilogues work: elements come in runs of 4 consecutive extent-0 elements
//    ("quads"); slot s of a thread is quad s/4, element s%4. With R = ceil(N/4) quads per
//    row, C = min(R, 8) columns of threads and RG = nthreads / C row groups, thread t owns
//    quad column  b*C + t%C  and row  i*RG + t/C  for slot quad q = b*ceil(M/RG) + i. For
//    N = 64, M = 16, 32 threads that is capacity 32, 8 quads per thread, quads q and q+4 a
//    half row (32 elements) apart. CODE THAT DEPENDS ON THIS LAYOUT IS NOT PORTABLE: use
//    get_multidimensional_index, is_valid_element and get_capacity only.
//  * A fresh destination cooperative tensor is zero-filled. (Not documented; erisinky's
//    k_wo_post_sg accumulates into a fresh one and runs correctly on an M5.)
//  * Edges, k (MEASURED): with a static descriptor K, the op reduces over exactly K
//    elements and does not consult an operand's extent along k. An operand whose k extent
//    is shorter than K (the last `slice(k0, 0)` of a loop whose K is not a multiple of the
//    descriptor's) is read past that extent through its strides: those elements are
//    whatever memory holds there, and they enter the sum. Evidence: the M5 Max run of
//    validation/jobs/erisinky (2026-12-12; erisinky_gemm_sg4_2seg_T19, K=80, and
//    erisinky_wo_post_bf16_Kragged_B17, K=2288; descriptor (16, 64, 32), execution_simdgroup,
//    left = a device half tensor (K, nt) with strides (1, K)). The Mac's outputs equal
//    sum_{k<32} X_mem[t*K + k0 + k] * Wtile[r][k] on the last step, where the 16 columns past
//    the extent are row t+1's first 16 elements (for the last row of the simdgroup's tensor,
//    the memory after it), to 3e-6 on all 760 and 1700 outputs; reading them as 0 misses
//    by up to 0.83. Only a left operand short along k was measured; a right operand short
//    along k is read the same way by analogy. Reading memory is deterministic here, so the
//    emulator reproduces it; every such run is also reported once per site as an
//    `mpp_extent` warning, because it is rarely meant (the fix in a kernel is to zero-pad the
//    operand or the other operand's tile). Past the end of the buffer the read is an
//    ordinary out-of-bounds load: the checked flavour reports `oob` and does not emulate
//    what the GPU would read there.
//  * Edges, m and n: rows and columns outside an operand's extents read as 0 (no hardware
//    evidence either way: the destination is clipped to the same extents, so the measured
//    jobs cannot see them). A static slice larger than its tensor is undefined in Apple's
//    spec; it is not clipped here, it reads real memory (the checked flavour flags a buffer
//    overrun). Stores, `cooperative_tensor::store` and a tensor destination, are clipped
//    to the destination tensor's extents. Dynamic K (-1) uses the left operand's K extent
//    and reduces over min(left, right) k extents.
//  * relaxed_precision is accepted and ignored (results are full precision).
//  * A tensor destination is written by the thread that completes the collective, not by
//    its owner, so races on it are attributed to that thread.
//  * Cooperative tensors as matmul inputs, get_*_input_cooperative_tensor, reduce_rows,
//    reduce_columns, map_iterator: not implemented (erisinky does not use them).
//
// ---- compile-time constraints (static_assert, Apple's messages where known)
//  * "At least one of M or N must be a multiple of 16"   (llama.cpp PR #21048, from
//    MPPTensorOpsMatMul2dImpl.h:3765; applies at every scope here)
//  * "Input types must match cooperative tensor types"   (llama.cpp #17986, ollama #13460)
//  * "Unsupported type"   for an (A, B, C) element triple outside the 26.1-era table
//    (llama.cpp PR #16634): see supported_types(). const-qualification is ignored.
//  Not enforced: dj.kz's "M must be a multiple of 8" (a paraphrase, no header evidence).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include "rt.h"
#include "types.h"
#include "tensor.h"

#ifndef MSLRT_INLINE
#define MSLRT_INLINE inline __attribute__((always_inline))
#endif

namespace msl {
namespace rt {
MSL_RT_API void collective_warn(const Site& site, const char* what);
MSL_RT_API void mpp_extent_warn(const Site& site, const char* what);
}
}  // namespace msl

namespace metal {
struct execution_thread {};
struct execution_simdgroup {};
template <int N>
struct execution_simdgroups {};
}  // namespace metal

namespace mpp {
namespace tensor_ops {

struct matmul2d_descriptor {
    enum class mode : int { multiply = 0, multiply_accumulate = 1 };
    int m, n, k;
    bool transpose_left, transpose_right, relaxed_precision;
    mode md;
    constexpr matmul2d_descriptor(int m_, int n_, int k_ = -1, bool tl = false, bool tr = false, bool rp = false,
                                  mode md_ = mode::multiply)
        : m(m_), n(n_), k(k_), transpose_left(tl), transpose_right(tr), relaxed_precision(rp), md(md_) {}
};

namespace detail {

enum Kind { K_NONE, K_HALF, K_BF16, K_F32, K_I8, K_I32 };
template <class T>
constexpr Kind kind_of() {
    using U = std::remove_cv_t<T>;
    if constexpr (std::is_same<U, _Float16>::value) return K_HALF;
    else if constexpr (std::is_same<U, __bf16>::value) return K_BF16;
    else if constexpr (std::is_same<U, float>::value) return K_F32;
    else if constexpr (std::is_integral<U>::value && sizeof(U) == 1 && std::is_signed<U>::value) return K_I8;
    else if constexpr (std::is_same<U, int32_t>::value) return K_I32;
    else return K_NONE;
}
// The 26-row table of (left, right, destination) element types (llama.cpp PR #16634).
constexpr bool supported_types(Kind a, Kind b, Kind c) {
    struct Row { Kind a, b, c; };
    constexpr Row rows[] = {
        {K_HALF, K_HALF, K_HALF},  {K_HALF, K_I8, K_HALF},   {K_I8, K_HALF, K_HALF},
        {K_HALF, K_HALF, K_F32},   {K_HALF, K_F32, K_F32},   {K_HALF, K_I8, K_F32},
        {K_F32, K_HALF, K_F32},    {K_F32, K_F32, K_F32},    {K_F32, K_I8, K_F32},
        {K_I8, K_HALF, K_F32},     {K_I8, K_F32, K_F32},     {K_I8, K_I8, K_I32},
        {K_BF16, K_BF16, K_BF16},  {K_BF16, K_BF16, K_F32},  {K_BF16, K_F32, K_F32},
        {K_BF16, K_I8, K_BF16},    {K_BF16, K_I8, K_F32},    {K_F32, K_BF16, K_F32},
        {K_I8, K_BF16, K_BF16},    {K_I8, K_BF16, K_F32},
        {K_BF16, K_HALF, K_BF16},  {K_BF16, K_HALF, K_HALF}, {K_BF16, K_HALF, K_F32},
        {K_HALF, K_BF16, K_BF16},  {K_HALF, K_BF16, K_HALF}, {K_HALF, K_BF16, K_F32},
    };
    for (const Row& r : rows)
        if (r.a == a && r.b == b && r.c == c) return true;
    return false;
}

// ---- scopes -----------------------------------------------------------------
template <class S>
struct scope;
template <>
struct scope<metal::execution_thread> {
    static constexpr int nthreads = 1;
    static constexpr bool collective = false;
    static uint32_t first() { return 0; }
    static uint32_t count() { return 0; }
    static int thread_in_scope() { return 0; }
};
template <>
struct scope<metal::execution_simdgroup> {
    static constexpr int nthreads = 32;
    static constexpr bool collective = true;
    static uint32_t first() { return ::msl::rt::builtin_ptr(::msl::rt::Builtin::simdgroup_index_in_threadgroup)[0]; }
    static uint32_t count() { return 1; }
    static int thread_in_scope() { return (int)::msl::rt::builtin_ptr(::msl::rt::Builtin::thread_index_in_simdgroup)[0]; }
};
template <int N>
struct scope<metal::execution_simdgroups<N>> {
    static_assert(N > 0, "execution_simdgroups<N> needs N > 0");
    static constexpr int nthreads = 32 * N;
    static constexpr bool collective = true;
    static uint32_t first() { return 0; }
    static uint32_t count() {
        const uint32_t have = ::msl::rt::builtin_ptr(::msl::rt::Builtin::simdgroups_per_threadgroup)[0];
        return have < (uint32_t)N ? have : (uint32_t)N;
    }
    static int thread_in_scope() { return (int)::msl::rt::builtin_ptr(::msl::rt::Builtin::thread_index_in_threadgroup)[0]; }
};

// ---- the cooperative tensor's element distribution (see the file comment) ----
template <int N, int M, int NTHR>
struct coop_layout {
    static constexpr int R = (N + 3) / 4;
    static constexpr int C = NTHR >= 8 ? (R < 8 ? R : 8) : 1;
    static constexpr int RG = NTHR / C;
    static constexpr int NB = (R + C - 1) / C;
    static constexpr int MB = (M + RG - 1) / RG;
    static constexpr int capacity = 4 * NB * MB;
    // slot s of thread t -> (col = extent 0, row = extent 1); false when the slot holds no element
    static constexpr bool map(int t, int s, int& col, int& row) {
        const int q = s / 4, e = s % 4, b = q / MB, i = q % MB;
        const int cr = b * C + t % C;
        row = i * RG + t / C;
        col = 4 * cr + e;
        return t < C * RG && cr < R && row < M && col < N;
    }
};

}  // namespace detail
}  // namespace tensor_ops
}  // namespace mpp

namespace metal {

// What get_destination_cooperative_tensor returns: this thread's slots of an N x M tile.
template <class Elem, int N, int M, int NTHR, class LeftV, class RightV>
class cooperative_tensor {
public:
    using layout = mpp::tensor_ops::detail::coop_layout<N, M, NTHR>;
    using element_type = Elem;
    using value_type = Elem;
    using left_value_type = LeftV;
    using right_value_type = RightV;
    static constexpr int kN = N, kM = M, kThreads = NTHR;

    explicit cooperative_tensor(int thread_in_scope = 0) : t_(thread_in_scope) {
        for (int i = 0; i < layout::capacity; ++i) v_[i] = Elem(0);
    }
    static constexpr int get_capacity() { return layout::capacity; }
    bool is_valid_element(int i) const {
        int c, r;
        return i >= 0 && i < layout::capacity && layout::map(t_, i, c, r);
    }
    Elem& operator[](int i) { return v_[i]; }
    const Elem& operator[](int i) const { return v_[i]; }
    Elem get(int i) const { return v_[i]; }
    void set(int i, Elem x) { v_[i] = x; }
    // {extent 0 index, extent 1 index} of slot i: {column, row} of the (N, M) tile
    array<int, 2> get_multidimensional_index(int i) const {
        int c = 0, r = 0;
        layout::map(t_, i, c, r);
        return array<int, 2>{{c, r}};
    }
    Elem* begin() { return v_; }
    Elem* end() { return v_ + layout::capacity; }
    const Elem* begin() const { return v_; }
    const Elem* end() const { return v_ + layout::capacity; }

    // Writes this thread's valid slots to `t`, clipped to t's extents.
    template <class T, class E, class... Tags>
    void store(const tensor<T, E, Tags...>& t) const {
        static_assert(E::rank() == 2, "cooperative_tensor::store needs a rank-2 tensor");
        for (int i = 0; i < layout::capacity; ++i) {
            int c, r;
            if (!layout::map(t_, i, c, r)) continue;
            if (c < (int)t.get_extent(0) && r < (int)t.get_extent(1))
                t.data_handle()[c * t.get_stride(0) + r * t.get_stride(1)] = static_cast<std::remove_cv_t<T>>(v_[i]);
        }
    }
    // Reads this thread's valid slots from `t`. An extent of 1 broadcasts; outside reads 0.
    template <class T, class E, class... Tags>
    void load(const tensor<T, E, Tags...>& t) {
        static_assert(E::rank() == 2, "cooperative_tensor::load needs a rank-2 tensor");
        for (int i = 0; i < layout::capacity; ++i) {
            int c, r;
            if (!layout::map(t_, i, c, r)) continue;
            const int e0 = (int)t.get_extent(0), e1 = (int)t.get_extent(1);
            const int cc = e0 == 1 ? 0 : c, rr = e1 == 1 ? 0 : r;
            v_[i] = (cc < e0 && rr < e1) ? static_cast<Elem>(t.data_handle()[cc * t.get_stride(0) + rr * t.get_stride(1)])
                                         : Elem(0);
        }
    }
    int thread_in_scope() const { return t_; }

private:
    Elem v_[layout::capacity];
    int t_;
};

}  // namespace metal

namespace mpp {
namespace tensor_ops {

namespace detail {

template <class T>
struct is_coop : std::false_type {};
template <class E, int N, int M, int NT, class L, class R>
struct is_coop<metal::cooperative_tensor<E, N, M, NT, L, R>> : std::true_type {};

// A rank-2 operand: element (i0, i1), i0 the inner extent (the edge rules: "Edges" at the top).
template <class V>
struct View {
    const V* p;
    int e0, e1;
    long s0, s1;
    template <class T, class E, class... Tags>
    explicit View(const metal::tensor<T, E, Tags...>& t)
        : p(t.data_handle()), e0((int)t.get_extent(0)), e1((int)t.get_extent(1)), s0(t.get_stride(0)), s1(t.get_stride(1)) {}
};

struct SiteCtx {
    ::msl::rt::Site site;
    int expect_threads;  // threads the scope should hold; fewer is reported
};

inline bool active(const uint64_t* words, uint64_t mask, uint32_t width, uint32_t i) {
    return width <= 64 ? ((mask >> i) & 1) : ((words[i / 64] >> (i % 64)) & 1);
}

// First rendezvous: every unfinished thread has arrived.
inline void check_fn(void* ctx, const void* const*, void* const*, uint64_t mask, uint32_t width) {
    SiteCtx* c = static_cast<SiteCtx*>(ctx);
    uint32_t n = 0;
    const uint64_t* words = ::msl::rt::collective_mask();
    for (uint32_t i = 0; i < width; ++i) n += active(words, mask, width, i) ? 1u : 0u;
    if (n != width)
        ::msl::rt::collective_warn(c->site, "matmul2d reached by only some threads of its scope (undefined in Metal)");
    else if ((int)width < c->expect_threads)
        ::msl::rt::collective_warn(c->site, "matmul2d scope is larger than the threadgroup's SIMD-groups (execution_simdgroups<N>)");
}

}  // namespace detail

template <matmul2d_descriptor D, class Scope>
class matmul2d {
    using S = detail::scope<Scope>;
    static_assert(D.m > 0 && D.n > 0, "matmul2d: M and N must be positive");
    static_assert(D.k == -1 || D.k > 0, "matmul2d: K must be positive or dynamic_extent");
    static_assert((D.m % 16) == 0 || (D.n % 16) == 0, "At least one of M or N must be a multiple of 16");

public:
    static constexpr int nthreads = S::nthreads;

    constexpr matmul2d() = default;

    template <class LeftT, class RightT, class ElemT>
    auto get_destination_cooperative_tensor() const {
        using LV = typename LeftT::value_type;
        using RV = typename RightT::value_type;
        static_assert(detail::supported_types(detail::kind_of<LV>(), detail::kind_of<RV>(), detail::kind_of<ElemT>()),
                      "Unsupported type");
        return metal::cooperative_tensor<std::remove_cv_t<ElemT>, D.n, D.m, S::nthreads, std::remove_cv_t<LV>,
                                         std::remove_cv_t<RV>>(S::thread_in_scope());
    }

    template <class L, class R, class Dst>
    void run(const L& left, const R& right, Dst& dest, ::msl::rt::Site site = MSL_SITE()) const {
        static_assert(!detail::is_coop<L>::value && !detail::is_coop<R>::value,
                      "matmul2d emulator: cooperative tensors as inputs are not implemented");
        using LV = std::remove_cv_t<typename L::value_type>;
        using RV = std::remove_cv_t<typename R::value_type>;
        static_assert(L::rank == 2 && R::rank == 2, "matmul2d operands must be rank-2 tensors");
        if constexpr (detail::is_coop<Dst>::value) {
            static_assert(std::is_same<LV, typename Dst::left_value_type>::value, "Input types must match cooperative tensor types");
            static_assert(std::is_same<RV, typename Dst::right_value_type>::value, "Input types must match cooperative tensor types");
            static_assert(Dst::kN == D.n && Dst::kM == D.m && Dst::kThreads == S::nthreads,
                          "cooperative tensor was made for a different matmul2d");
        } else {
            static_assert(Dst::rank == 2, "matmul2d destination must be a rank-2 tensor");
            static_assert(detail::supported_types(detail::kind_of<LV>(), detail::kind_of<RV>(),
                                                  detail::kind_of<typename Dst::value_type>()),
                          "Unsupported type");
        }
        Arg<L, R, Dst> arg{&left, &right, &dest};
        detail::SiteCtx cx{site, S::collective ? S::nthreads : 1};
        if constexpr (!S::collective) {
            const void* in[1] = {&arg};
            compute<L, R, Dst>(&cx, in, nullptr, 1ull, 1u);
        } else {
            ::msl::rt::group_collective(S::first(), S::count(), site, &arg, nullptr, detail::check_fn, &cx);
            touch(left, right);
            ::msl::rt::group_collective(S::first(), S::count(), site, &arg, nullptr, &compute<L, R, Dst>, &cx);
        }
    }

private:
    template <class L, class R, class Dst>
    struct Arg {
        const L* left;
        const R* right;
        Dst* dest;
    };

    static constexpr int tile_k(int ext_k) { return D.k >= 0 ? D.k : ext_k; }

    // After the first rendezvous each thread reads an interleaved share of both tiles it is
    // about to be multiplied, in its own fiber, so detectors attribute the reads to it.
    template <class L, class R>
    static void touch(const L& left, const R& right) {
        float sink = 0.0f;
        const int t = S::thread_in_scope();
        const detail::View<typename L::value_type> a(left);
        const detail::View<typename R::value_type> b(right);
        const int kl = tile_k(D.transpose_left ? a.e1 : a.e0), kr = tile_k(D.transpose_right ? b.e0 : b.e1);
        // m and n are clipped to the extents; k is not (static K reads past a short k extent: "Edges", k)
        const int a0 = D.transpose_left ? std::min(a.e0, D.m) : kl, a1 = D.transpose_left ? kl : std::min(a.e1, D.m);
        const int b0 = D.transpose_right ? kr : std::min(b.e0, D.n), b1 = D.transpose_right ? std::min(b.e1, D.n) : kr;
        for (long e = t; e < (long)a0 * a1; e += S::nthreads) sink += float(a.p[(e % a0) * a.s0 + (e / a0) * a.s1]);
        for (long e = t; e < (long)b0 * b1; e += S::nthreads) sink += float(b.p[(e % b0) * b.s0 + (e / b0) * b.s1]);
        asm volatile("" ::"m"(sink));
    }

    template <class L, class R, class Dst>
    static void compute(void* ctx, const void* const* in, void* const*, uint64_t mask, uint32_t width) {
        using LV = std::remove_cv_t<typename L::value_type>;
        using RV = std::remove_cv_t<typename R::value_type>;
        constexpr bool coop = detail::is_coop<Dst>::value;
        using Elem = std::remove_cv_t<typename Dst::value_type>;
        using Acc = std::conditional_t<detail::kind_of<Elem>() == detail::K_I32, int32_t, float>;
        const uint64_t* words = S::collective ? ::msl::rt::collective_mask() : nullptr;
        int first = -1;
        for (uint32_t i = 0; i < width; ++i)
            if (detail::active(words, mask, width, i)) { first = (int)i; break; }
        if (first < 0) return;
        const Arg<L, R, Dst>* a0 = static_cast<const Arg<L, R, Dst>*>(in[first]);
        const detail::View<typename L::value_type> A(*a0->left);
        const detail::View<typename R::value_type> B(*a0->right);
        const int Kt = tile_k(D.transpose_left ? A.e1 : A.e0);
        // element strides along m, k of A and along k, n of B
        const long am = D.transpose_left ? A.s0 : A.s1, ak = D.transpose_left ? A.s1 : A.s0;
        const long bk = D.transpose_right ? B.s0 : B.s1, bn = D.transpose_right ? B.s1 : B.s0;
        const int Am = D.transpose_left ? A.e0 : A.e1, Ak = D.transpose_left ? A.e1 : A.e0;
        const int Bk = D.transpose_right ? B.e0 : B.e1, Bn = D.transpose_right ? B.e1 : B.e0;
        // Static K: exactly D.k terms, read through the strides even past a short k extent
        // (measured on the M5 Max, "Edges", k). Dynamic K: the shorter operand's k extent.
        const int kmax = D.k >= 0 ? D.k : std::min(Kt, Bk);
        if (D.k >= 0 && (Ak < D.k || Bk < D.k) && Am > 0 && Bn > 0) {
            const bool l = Ak < D.k;
            char msg[256];
            snprintf(msg, sizeof msg,
                     "matmul2d K=%d, but the %s operand's k extent is %d: the %d elements past the extent are read "
                     "from memory through its strides and enter the sum (as on the M5 Max); zero-pad the operand "
                     "if they should not count",
                     D.k, l ? "left" : "right", l ? Ak : Bk, D.k - (l ? Ak : Bk));
            ::msl::rt::mpp_extent_warn(static_cast<const detail::SiteCtx*>(ctx)->site, msg);
        }
        auto dot = [&](int m, int n) -> Acc {
            if (m >= Am || n >= Bn) return Acc(0);
            const LV* pa = A.p + (long)m * am;
            const RV* pb = B.p + (long)n * bn;
            Acc acc = 0;
            for (int k = 0; k < kmax; ++k) acc += static_cast<Acc>(pa[k * ak]) * static_cast<Acc>(pb[k * bk]);
            return acc;
        };
        constexpr bool accumulate = D.md == matmul2d_descriptor::mode::multiply_accumulate;
        if constexpr (coop) {
            for (uint32_t i = 0; i < width; ++i) {
                if (!detail::active(words, mask, width, i)) continue;
                Dst* d = static_cast<const Arg<L, R, Dst>*>(in[i])->dest;
                for (int s = 0; s < Dst::layout::capacity; ++s) {
                    int c, r;
                    if (!Dst::layout::map(d->thread_in_scope(), s, c, r)) continue;
                    const Acc v = dot(r, c);
                    (*d)[s] = static_cast<Elem>(accumulate ? Acc(static_cast<Acc>((*d)[s]) + v) : v);
                }
            }
        } else {
            Dst* d = a0->dest;
            const int e0 = std::min((int)d->get_extent(0), D.n), e1 = std::min((int)d->get_extent(1), D.m);
            for (int m = 0; m < e1; ++m)
                for (int n = 0; n < e0; ++n) {
                    auto& slot = d->data_handle()[n * d->get_stride(0) + m * d->get_stride(1)];
                    const Acc v = dot(m, n);
                    slot = static_cast<Elem>(accumulate ? Acc(static_cast<Acc>(slot) + v) : v);
                }
        }
    }
};

}  // namespace tensor_ops
}  // namespace mpp
