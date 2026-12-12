// msl/simd.h — SIMD-group and quad-group functions (namespace metal).
//
// Every function is a template on the value type, so it works for scalars and
// for any trivially copyable type with the operators the function needs (the
// vector types: reductions are element-wise through operator+, operator*,
// operator&, ... and, for min/max, an ADL-found `min(a, b)` / `max(a, b)`).
//
// Each call blocks the lane in rt::simd_collective(); when every unfinished
// lane of the SIMD-group is blocked, the lanes blocked at the same call site
// form the active set and the operation runs once over them (docs/DESIGN.md,
// "Semantics the scheduler enforces"). So
//     if (lane < 7) s = simd_sum(x);
// sums lanes 0..6, as divergent SIMT hardware does.
//
// Metal leaves the following undefined; here they are deterministic and flagged:
//   * a shuffle or broadcast that reads a lane outside the active set, or a lane
//     that does not exist in a short last SIMD-group: the result is 0 and a
//     `collective_divergence` warning is recorded at the call site;
//   * a computed source lane outside the group (simd_shuffle index >= width,
//     shuffle_up/down past either end, shuffle_xor leaving the group): the result
//     is 0 and a `collective_divergence` warning is recorded once per site, in
//     full and partial SIMD-groups alike. Rotate variants wrap by definition.
//
// Every function takes its call site through a trailing default argument
// (`::msl::rt::Site site = MSL_SITE()`), evaluated at the caller, and is
// always_inline. Self-contained: depends on rt.h only. Included by msl/stdlib.h.
#pragma once
#include <cstdint>
#include <type_traits>

#include "rt.h"

#ifndef MSLRT_INLINE
#define MSLRT_INLINE inline __attribute__((always_inline))
#endif

namespace msl {
namespace rt {
// Extension of rt.h (defined in libmslrt.so, sched.cpp): a warning raised from
// inside a collective's body. Recorded once per site as `collective_divergence`.
MSL_RT_API void collective_warn(const Site& site, const char* what);
}  // namespace rt
}  // namespace msl

namespace metal {

// ---- votes ------------------------------------------------------------------
// The result of simd_ballot / simd_active_threads_mask: one bit per lane.
class simd_vote {
public:
    typedef uint64_t vote_t;
    explicit constexpr simd_vote(vote_t v = 0, vote_t active = 0xFFFFFFFFull) : bits_(v), active_(active) {}
    explicit constexpr operator vote_t() const { return bits_; }
    // Any other integer type too, so `uint(simd_ballot(x))` works as well as `(uint)(vote_t)...`.
    template <typename I, typename = typename std::enable_if<std::is_integral<I>::value && !std::is_same<I, bool>::value &&
                                                             !std::is_same<I, vote_t>::value>::type>
    explicit constexpr operator I() const { return static_cast<I>(bits_); }
    // true when every active lane voted true / at least one did
    constexpr bool all() const { return active_ != 0 && (bits_ & active_) == active_; }
    constexpr bool any() const { return (bits_ & active_) != 0; }

private:
    vote_t bits_;
    vote_t active_;
};

class quad_vote {
public:
    typedef uint16_t vote_t;
    explicit constexpr quad_vote(vote_t v = 0, vote_t active = 0xF) : bits_(v), active_(active) {}
    explicit constexpr operator vote_t() const { return bits_; }
    template <typename I, typename = typename std::enable_if<std::is_integral<I>::value && !std::is_same<I, bool>::value &&
                                                             !std::is_same<I, vote_t>::value>::type>
    explicit constexpr operator I() const { return static_cast<I>(bits_); }
    constexpr bool all() const { return active_ != 0 && (bits_ & active_) == active_; }
    constexpr bool any() const { return (bits_ & active_) != 0; }

private:
    vote_t bits_;
    vote_t active_;
};

}  // namespace metal
namespace msl {
namespace simd_detail {
using namespace ::metal;

template <class T>
struct is_lane_fp
    : std::integral_constant<bool, std::is_floating_point<T>::value || std::is_same<T, _Float16>::value> {};
template <class T>
struct is_lane_arith
    : std::integral_constant<bool, std::is_arithmetic<T>::value || std::is_same<T, _Float16>::value> {};

constexpr uint64_t group_bits(uint32_t g) { return g >= 64 ? ~0ull : ((1ull << g) - 1); }

template <class T>
MSLRT_INLINE const T& load(const void* p) {
    return *static_cast<const T*>(p);
}
template <class T>
MSLRT_INLINE void store(void* p, const T& v) {
    *static_cast<T*>(p) = v;
}

struct SiteCtx {
    ::msl::rt::Site site;
};

// ---- element operations -------------------------------------------------------
struct OpAdd {
    template <class T> static T apply(const T& a, const T& b) { return a + b; }
};
struct OpMul {
    template <class T> static T apply(const T& a, const T& b) { return a * b; }
};
struct OpAnd {
    template <class T> static T apply(const T& a, const T& b) { return a & b; }
};
struct OpOr {
    template <class T> static T apply(const T& a, const T& b) { return a | b; }
};
struct OpXor {
    template <class T> static T apply(const T& a, const T& b) { return a ^ b; }
};
struct OpMax {
    template <class T> static T apply(const T& a, const T& b) {
        if constexpr (is_lane_fp<T>::value) return a != a ? b : (b != b ? a : (a < b ? b : a));
        else if constexpr (is_lane_arith<T>::value) return a < b ? b : a;
        else return max(a, b);  // vector types: found by argument-dependent lookup
    }
};
struct OpMin {
    template <class T> static T apply(const T& a, const T& b) {
        if constexpr (is_lane_fp<T>::value) return a != a ? b : (b != b ? a : (b < a ? b : a));
        else if constexpr (is_lane_arith<T>::value) return b < a ? b : a;
        else return min(a, b);
    }
};

// ---- collective bodies --------------------------------------------------------
// Each runs once for the whole active set. in[l]/out[l] belong to lane l; G is
// the group size within the SIMD-group (32 for simd_*, 4 for quad_*).

template <uint32_t G, class T, class Op>
struct Reduce {
    static void run(void*, const void* const* in, void* const* out, uint64_t mask, uint32_t width) {
        for (uint32_t base = 0; base < width; base += G) {
            uint64_t gm = (mask >> base) & group_bits(G);
            if (!gm) continue;
            T acc = load<T>(in[base + __builtin_ctzll(gm)]);
            for (uint64_t r = gm & (gm - 1); r; r &= r - 1) acc = Op::apply(acc, load<T>(in[base + __builtin_ctzll(r)]));
            for (uint64_t r = gm; r; r &= r - 1) store<T>(out[base + __builtin_ctzll(r)], acc);
        }
    }
};

template <uint32_t G, class T, class Op, bool Exclusive, int Identity>
struct Prefix {
    static void run(void*, const void* const* in, void* const* out, uint64_t mask, uint32_t width) {
        for (uint32_t base = 0; base < width; base += G) {
            uint64_t gm = (mask >> base) & group_bits(G);
            if (!gm) continue;
            bool first = true;
            T acc = T(Identity);
            for (uint64_t r = gm; r; r &= r - 1) {
                uint32_t l = base + __builtin_ctzll(r);
                const T& v = load<T>(in[l]);
                if (Exclusive) {
                    store<T>(out[l], first ? T(Identity) : acc);
                    acc = first ? v : Op::apply(acc, v);
                } else {
                    acc = first ? v : Op::apply(acc, v);
                    store<T>(out[l], acc);
                }
                first = false;
            }
        }
    }
};

enum class ShMode { index, xor_, up, down, rot_up, rot_down };

template <class T>
struct ShufIn {
    T data;
    uint32_t arg;
};

// Source lane (within the group) for lane `ql`; -2 means out of range (result 0 + warning).
template <uint32_t G, ShMode M>
constexpr int source_lane(uint32_t ql, uint32_t arg) {
    switch (M) {
        case ShMode::index: return arg >= G ? -2 : (int)arg;
        case ShMode::xor_: return (ql ^ arg) >= G ? -2 : (int)(ql ^ arg);
        case ShMode::up: return arg > ql ? -2 : (int)(ql - arg);
        case ShMode::down: return ql + arg >= G ? -2 : (int)(ql + arg);
        case ShMode::rot_up: return (int)((ql + G - arg % G) % G);
        case ShMode::rot_down: return (int)((ql + arg) % G);
    }
    return -1;
}

template <uint32_t G, class T, ShMode M>
struct Shuffle {
    static void run(void* ctx, const void* const* in, void* const* out, uint64_t mask, uint32_t width) {
        bool warned = false;
        for (uint64_t r = mask; r; r &= r - 1) {
            uint32_t l = __builtin_ctzll(r);
            const ShufIn<T>& me = load<ShufIn<T>>(in[l]);
            uint32_t base = l / G * G;
            int sq = source_lane<G, M>(l - base, me.arg);
            uint32_t s = base + (uint32_t)sq;
            if (sq >= 0 && s < width && (mask >> s & 1)) {
                store<T>(out[l], load<ShufIn<T>>(in[s]).data);
            } else {
                __builtin_memset(out[l], 0, sizeof(T));
                if (!warned) {
                    warned = true;
                    ::msl::rt::collective_warn(static_cast<const SiteCtx*>(ctx)->site,
                                               "shuffle or broadcast read a lane that is not active at this call");
                }
            }
        }
    }
};

template <uint32_t G, class T>
struct BroadcastFirst {
    static void run(void*, const void* const* in, void* const* out, uint64_t mask, uint32_t width) {
        for (uint32_t base = 0; base < width; base += G) {
            uint64_t gm = (mask >> base) & group_bits(G);
            if (!gm) continue;
            const T& v = load<T>(in[base + __builtin_ctzll(gm)]);
            for (uint64_t r = gm; r; r &= r - 1) store<T>(out[base + __builtin_ctzll(r)], v);
        }
    }
};

template <class T>
struct FillIn {
    T data, fill;
    uint32_t delta, modulo;
};

// shuffle_and_fill_up/down: the group is cut into vectors of `modulo` lanes; lane
// q of a vector takes data from lane q - delta (up) or q + delta (down) of the
// same vector, or, when that falls off the vector, filling_data from the lane
// that many places in from the other end.
template <uint32_t G, class T, bool Up>
struct ShuffleFill {
    static void run(void* ctx, const void* const* in, void* const* out, uint64_t mask, uint32_t width) {
        bool warned = false;
        for (uint64_t r = mask; r; r &= r - 1) {
            uint32_t l = __builtin_ctzll(r);
            const FillIn<T>& me = load<FillIn<T>>(in[l]);
            uint32_t m = me.modulo ? me.modulo : G;
            if (m > G) m = G;
            uint32_t ql = (l % G);
            uint32_t base = l - ql;
            uint32_t vbase = base + ql / m * m, q = ql % m;
            uint32_t d = me.delta % (m + 1);  // delta == m takes every lane from the filling data
            bool from_fill;
            uint32_t sq;
            if (Up) {
                from_fill = d > q;
                sq = from_fill ? q + m - d : q - d;
            } else {
                from_fill = q + d >= m;
                sq = from_fill ? q + d - m : q + d;
            }
            uint32_t s = vbase + sq;
            if (s < width && (mask >> s & 1)) {
                const FillIn<T>& src = load<FillIn<T>>(in[s]);
                store<T>(out[l], from_fill ? src.fill : src.data);
            } else {
                __builtin_memset(out[l], 0, sizeof(T));
                if (!warned) {
                    warned = true;
                    ::msl::rt::collective_warn(static_cast<const SiteCtx*>(ctx)->site,
                                               "shuffle_and_fill read a lane that is not active at this call");
                }
            }
        }
    }
};

template <uint32_t G, class Vote>
struct Ballot {
    static void run(void*, const void* const* in, void* const* out, uint64_t mask, uint32_t width) {
        for (uint32_t base = 0; base < width; base += G) {
            uint64_t gm = (mask >> base) & group_bits(G);
            if (!gm) continue;
            typename Vote::vote_t bits = 0;
            for (uint64_t r = gm; r; r &= r - 1) {
                uint32_t i = __builtin_ctzll(r);
                if (load<uint8_t>(in[base + i])) bits |= (typename Vote::vote_t)(1ull << i);
            }
            for (uint64_t r = gm; r; r &= r - 1)
                store<Vote>(out[base + __builtin_ctzll(r)], Vote(bits, (typename Vote::vote_t)gm));
        }
    }
};

template <uint32_t G, class Vote>
struct ActiveMask {
    static void run(void*, const void* const*, void* const* out, uint64_t mask, uint32_t width) {
        for (uint32_t base = 0; base < width; base += G) {
            uint64_t gm = (mask >> base) & group_bits(G);
            for (uint64_t r = gm; r; r &= r - 1)
                store<Vote>(out[base + __builtin_ctzll(r)], Vote((typename Vote::vote_t)gm, (typename Vote::vote_t)gm));
        }
    }
};

template <uint32_t G, bool All>
struct AllAny {
    static void run(void*, const void* const* in, void* const* out, uint64_t mask, uint32_t width) {
        for (uint32_t base = 0; base < width; base += G) {
            uint64_t gm = (mask >> base) & group_bits(G);
            if (!gm) continue;
            bool all = true, any = false;
            for (uint64_t r = gm; r; r &= r - 1) {
                bool v = load<uint8_t>(in[base + __builtin_ctzll(r)]) != 0;
                all = all && v;
                any = any || v;
            }
            uint8_t res = All ? all : any;
            for (uint64_t r = gm; r; r &= r - 1) store<uint8_t>(out[base + __builtin_ctzll(r)], res);
        }
    }
};

template <uint32_t G>
struct IsFirst {
    static void run(void*, const void* const*, void* const* out, uint64_t mask, uint32_t width) {
        for (uint32_t base = 0; base < width; base += G) {
            uint64_t gm = (mask >> base) & group_bits(G);
            uint64_t lowest = gm & (~gm + 1);
            for (uint64_t r = gm; r; r &= r - 1)
                store<uint8_t>(out[base + __builtin_ctzll(r)], (r & (~r + 1)) == lowest ? 1 : 0);
        }
    }
};

// ---- call helpers -------------------------------------------------------------
template <class T>
MSLRT_INLINE T collect(const ::msl::rt::Site& site, const T& x, ::msl::rt::CollectiveFn fn, void* ctx = nullptr) {
    T r = x;
    ::msl::rt::simd_collective(site, &x, &r, fn, ctx);
    return r;
}

template <uint32_t G, class T, ShMode M>
MSLRT_INLINE T shuffle_call(const ::msl::rt::Site& site, T data, uint32_t arg) {
    ShufIn<T> in{data, arg};
    T r = data;
    SiteCtx c{site};
    ::msl::rt::simd_collective(site, &in, &r, &Shuffle<G, T, M>::run, &c);
    return r;
}

template <uint32_t G, class T, bool Up>
MSLRT_INLINE T fill_call(const ::msl::rt::Site& site, T data, T fill, uint32_t delta, uint32_t modulo) {
    FillIn<T> in{data, fill, delta, modulo};
    T r = data;
    SiteCtx c{site};
    ::msl::rt::simd_collective(site, &in, &r, &ShuffleFill<G, T, Up>::run, &c);
    return r;
}

template <class Vote, uint32_t G>
MSLRT_INLINE Vote ballot_call(const ::msl::rt::Site& site, bool expr) {
    uint8_t in = expr ? 1 : 0;
    Vote r;
    ::msl::rt::simd_collective(site, &in, &r, &Ballot<G, Vote>::run, nullptr);
    return r;
}

template <uint32_t G, bool All>
MSLRT_INLINE bool allany_call(const ::msl::rt::Site& site, bool expr) {
    uint8_t in = expr ? 1 : 0, r = 0;
    ::msl::rt::simd_collective(site, &in, &r, &AllAny<G, All>::run, nullptr);
    return r != 0;
}

template <class Vote, uint32_t G>
MSLRT_INLINE Vote active_mask_call(const ::msl::rt::Site& site) {
    Vote r;
    ::msl::rt::simd_collective(site, nullptr, &r, &ActiveMask<G, Vote>::run, nullptr);
    return r;
}

template <uint32_t G>
MSLRT_INLINE bool is_first_call(const ::msl::rt::Site& site) {
    uint8_t r = 0;
    ::msl::rt::simd_collective(site, nullptr, &r, &IsFirst<G>::run, nullptr);
    return r != 0;
}

}  // namespace simd_detail
}  // namespace msl
namespace metal {

// ---- the public API, once per group size ---------------------------------------
#define MSLRT_REDUCTION(P, G, NAME, OP)                                                           \
    template <typename T>                                                                          \
    MSLRT_INLINE T P##_##NAME(T data, ::msl::rt::Site site = MSL_SITE()) {                         \
        return ::msl::simd_detail::collect<T>(site, data, &::msl::simd_detail::Reduce<G, T, ::msl::simd_detail::OP>::run); \
    }

#define MSLRT_GROUP_API(P, G, VOTE)                                                                \
    MSLRT_REDUCTION(P, G, sum, OpAdd)                                                              \
    MSLRT_REDUCTION(P, G, product, OpMul)                                                          \
    MSLRT_REDUCTION(P, G, min, OpMin)                                                              \
    MSLRT_REDUCTION(P, G, max, OpMax)                                                              \
    MSLRT_REDUCTION(P, G, and, OpAnd)                                                              \
    MSLRT_REDUCTION(P, G, or, OpOr)                                                                \
    MSLRT_REDUCTION(P, G, xor, OpXor)                                                              \
    template <typename T>                                                                          \
    MSLRT_INLINE T P##_shuffle(T data, uint16_t lane, ::msl::rt::Site site = MSL_SITE()) {         \
        return ::msl::simd_detail::shuffle_call<G, T, ::msl::simd_detail::ShMode::index>(site, data, lane);      \
    }                                                                                              \
    template <typename T>                                                                          \
    MSLRT_INLINE T P##_shuffle_xor(T data, uint16_t mask, ::msl::rt::Site site = MSL_SITE()) {     \
        return ::msl::simd_detail::shuffle_call<G, T, ::msl::simd_detail::ShMode::xor_>(site, data, mask);       \
    }                                                                                              \
    template <typename T>                                                                          \
    MSLRT_INLINE T P##_shuffle_up(T data, uint16_t delta, ::msl::rt::Site site = MSL_SITE()) {     \
        return ::msl::simd_detail::shuffle_call<G, T, ::msl::simd_detail::ShMode::up>(site, data, delta);        \
    }                                                                                              \
    template <typename T>                                                                          \
    MSLRT_INLINE T P##_shuffle_down(T data, uint16_t delta, ::msl::rt::Site site = MSL_SITE()) {   \
        return ::msl::simd_detail::shuffle_call<G, T, ::msl::simd_detail::ShMode::down>(site, data, delta);      \
    }                                                                                              \
    template <typename T>                                                                          \
    MSLRT_INLINE T P##_shuffle_rotate_up(T data, uint16_t delta, ::msl::rt::Site site = MSL_SITE()) { \
        return ::msl::simd_detail::shuffle_call<G, T, ::msl::simd_detail::ShMode::rot_up>(site, data, delta);    \
    }                                                                                              \
    template <typename T>                                                                          \
    MSLRT_INLINE T P##_shuffle_rotate_down(T data, uint16_t delta, ::msl::rt::Site site = MSL_SITE()) { \
        return ::msl::simd_detail::shuffle_call<G, T, ::msl::simd_detail::ShMode::rot_down>(site, data, delta);  \
    }                                                                                              \
    template <typename T>                                                                          \
    MSLRT_INLINE T P##_shuffle_and_fill_up(T data, T filling_data, uint16_t delta, uint16_t modulo = G, \
                                           ::msl::rt::Site site = MSL_SITE()) {                    \
        return ::msl::simd_detail::fill_call<G, T, true>(site, data, filling_data, delta, modulo);        \
    }                                                                                              \
    template <typename T>                                                                          \
    MSLRT_INLINE T P##_shuffle_and_fill_down(T data, T filling_data, uint16_t delta, uint16_t modulo = G, \
                                             ::msl::rt::Site site = MSL_SITE()) {                  \
        return ::msl::simd_detail::fill_call<G, T, false>(site, data, filling_data, delta, modulo);       \
    }                                                                                              \
    template <typename T>                                                                          \
    MSLRT_INLINE T P##_broadcast(T data, uint16_t lane, ::msl::rt::Site site = MSL_SITE()) {       \
        return ::msl::simd_detail::shuffle_call<G, T, ::msl::simd_detail::ShMode::index>(site, data, lane);      \
    }                                                                                              \
    template <typename T>                                                                          \
    MSLRT_INLINE T P##_broadcast_first(T data, ::msl::rt::Site site = MSL_SITE()) {                \
        return ::msl::simd_detail::collect<T>(site, data, &::msl::simd_detail::BroadcastFirst<G, T>::run);       \
    }                                                                                              \
    MSLRT_INLINE VOTE P##_ballot(bool expr, ::msl::rt::Site site = MSL_SITE()) {                   \
        return ::msl::simd_detail::ballot_call<VOTE, G>(site, expr);                                      \
    }                                                                                              \
    MSLRT_INLINE bool P##_all(bool expr, ::msl::rt::Site site = MSL_SITE()) {                      \
        return ::msl::simd_detail::allany_call<G, true>(site, expr);                                      \
    }                                                                                              \
    MSLRT_INLINE bool P##_any(bool expr, ::msl::rt::Site site = MSL_SITE()) {                      \
        return ::msl::simd_detail::allany_call<G, false>(site, expr);                                     \
    }                                                                                              \
    MSLRT_INLINE bool P##_is_first(::msl::rt::Site site = MSL_SITE()) {                            \
        return ::msl::simd_detail::is_first_call<G>(site);                                                \
    }                                                                                              \
    MSLRT_INLINE VOTE P##_active_threads_mask(::msl::rt::Site site = MSL_SITE()) {                 \
        return ::msl::simd_detail::active_mask_call<VOTE, G>(site);                                       \
    }

MSLRT_GROUP_API(simd, 32, simd_vote)
MSLRT_GROUP_API(quad, 4, quad_vote)

#undef MSLRT_GROUP_API
#undef MSLRT_REDUCTION

// ---- prefix scans (SIMD-group only) ---------------------------------------------
template <typename T>
MSLRT_INLINE T simd_prefix_inclusive_sum(T data, ::msl::rt::Site site = MSL_SITE()) {
    return ::msl::simd_detail::collect<T>(site, data, &::msl::simd_detail::Prefix<32, T, ::msl::simd_detail::OpAdd, false, 0>::run);
}
template <typename T>
MSLRT_INLINE T simd_prefix_exclusive_sum(T data, ::msl::rt::Site site = MSL_SITE()) {
    return ::msl::simd_detail::collect<T>(site, data, &::msl::simd_detail::Prefix<32, T, ::msl::simd_detail::OpAdd, true, 0>::run);
}
template <typename T>
MSLRT_INLINE T simd_prefix_inclusive_product(T data, ::msl::rt::Site site = MSL_SITE()) {
    return ::msl::simd_detail::collect<T>(site, data, &::msl::simd_detail::Prefix<32, T, ::msl::simd_detail::OpMul, false, 1>::run);
}
template <typename T>
MSLRT_INLINE T simd_prefix_exclusive_product(T data, ::msl::rt::Site site = MSL_SITE()) {
    return ::msl::simd_detail::collect<T>(site, data, &::msl::simd_detail::Prefix<32, T, ::msl::simd_detail::OpMul, true, 1>::run);
}

}  // namespace metal

