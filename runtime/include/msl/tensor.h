// msl/tensor.h — <metal_tensor>: tensor<ElementType, Extents, Tag>, extents, dextents.
//
// A tensor here is a view over a raw pointer. The rewriter erases address spaces,
// so `tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, ...)` arrives
// as `tensor<half, ...>`; the address space is not part of the type.
//
// Layout (Apple MPP guide p.4, notes section 3.1): extent 0 is the innermost
// dimension and has stride 1. `tensor(ptr, dextents<int,2>(w, h), array<int,2>({1, ld}))`
// is a h-row, w-column view with row pitch ld. Without strides the view is packed:
// stride i is the product of extents 0..i-1.
//
// Supported: pointer-built (`tensor_inline`) views of any rank, get_extent, get_stride,
// get_static_extent, data_handle, multi-index operator[], dynamic and static slice.
// Not supported: `tensor_handle` kernel parameters (host-bound MTLTensor): there is no
// host API for them, so such a tensor is default-constructed with a null pointer.
//
// operator[] is bounds-unchecked, like Apple's (out of bounds is undefined there); the
// `checked` flavour's buffer redzones catch what leaves a bound buffer.
#pragma once
#include <cstdint>
#include <type_traits>
#include <utility>

#include "rt.h"
#include "types.h"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc++23-extensions"

namespace metal {

inline constexpr int dynamic_extent = -1;
template <class T>
inline constexpr T dynamic_length_v = static_cast<T>(-1);

struct tensor_handle {};
struct tensor_inline {};
struct tensor_offset {};

// ---- extents ----------------------------------------------------------------
template <class IndexType, int... Es>
class extents {
public:
    using index_type = IndexType;
    using rank_type = size_t;
    static constexpr size_t rank_v = sizeof...(Es);
    static constexpr size_t rank_dynamic_v = (size_t(0) + ... + size_t(Es == dynamic_extent ? 1 : 0));

    constexpr extents() : e_{} {
        size_t i = 0;
        ((e_[i++] = (Es == dynamic_extent ? IndexType(0) : IndexType(Es))), ...);
    }
    // all extents, or only the dynamic ones, in order
    template <class... Args,
              class = std::enable_if_t<(sizeof...(Args) == sizeof...(Es) || sizeof...(Args) == rank_dynamic_v) &&
                                       sizeof...(Args) != 0 && (std::is_convertible<Args, IndexType>::value && ...)>>
    constexpr extents(Args... a) : e_{} {
        const IndexType v[sizeof...(Args)] = {static_cast<IndexType>(a)...};
        constexpr int st[sizeof...(Es)] = {Es...};
        size_t k = 0;
        for (size_t i = 0; i < sizeof...(Es); ++i) {
            if (sizeof...(Args) == sizeof...(Es)) e_[i] = v[i];
            else e_[i] = (st[i] == dynamic_extent) ? v[k++] : IndexType(st[i]);
        }
    }
    static constexpr size_t rank() { return sizeof...(Es); }
    static constexpr size_t rank_dynamic() { return rank_dynamic_v; }
    static constexpr size_t static_extent(size_t r) {
        constexpr int st[sizeof...(Es) ? sizeof...(Es) : 1] = {Es...};
        return size_t(st[r]);
    }
    static constexpr int static_extent_i(size_t r) {
        constexpr int st[sizeof...(Es) ? sizeof...(Es) : 1] = {Es...};
        return st[r];
    }
    constexpr IndexType extent(size_t r) const { return e_[r]; }

private:
    IndexType e_[sizeof...(Es) ? sizeof...(Es) : 1];
};

}  // namespace metal
namespace msl {
namespace tensor_detail {
using namespace ::metal;
template <class I, size_t R, class Seq>
struct dext;
template <class I, size_t R, size_t... Is>
struct dext<I, R, std::index_sequence<Is...>> {
    template <size_t>
    static constexpr int dyn = dynamic_extent;
    using type = extents<I, dyn<Is>...>;
};
}  // namespace tensor_detail
}  // namespace msl
namespace metal {

template <class IndexType, size_t Rank>
using dextents = typename ::msl::tensor_detail::dext<IndexType, Rank, std::make_index_sequence<Rank>>::type;

// ---- tensor -----------------------------------------------------------------
template <class T, class Extents, class Tag = tensor_handle, class... Tags>
class tensor {
public:
    using element_type = T;
    using value_type = std::remove_cv_t<T>;
    using extents_type = Extents;
    using index_type = typename Extents::index_type;
    using tag_type = Tag;
    static constexpr size_t rank = Extents::rank();

    constexpr tensor() : p_(nullptr), s_{} {}
    tensor(T* p, const Extents& e) : p_(p), e_(e), s_{} {
        long acc = 1;
        for (size_t i = 0; i < rank; ++i) {
            s_[i] = acc;
            acc *= (long)e_.extent(i);
        }
    }
    template <class S>
    tensor(T* p, const Extents& e, const array<S, rank>& strides) : p_(p), e_(e), s_{} {
        for (size_t i = 0; i < rank; ++i) s_[i] = (long)strides[i];
    }

    constexpr index_type get_extent(size_t r) const { return e_.extent(r); }
    constexpr long get_stride(size_t r) const { return s_[r]; }
    static constexpr size_t get_static_extent(size_t r) { return Extents::static_extent(r); }
    constexpr const Extents& get_extents() const { return e_; }
    constexpr T* data_handle() const { return p_; }

    // Apple spells the multi-index `t[i, j]` (C++23); the build is C++20, where that is a
    // comma expression, so the same element is `t(i, j)` here. Both forms are defined.
    template <class... I, class = std::enable_if_t<sizeof...(I) == rank && (std::is_convertible<I, long>::value && ...)>>
    T& operator()(I... idx) const {
        const long v[rank] = {static_cast<long>(idx)...};
        long off = 0;
        for (size_t i = 0; i < rank; ++i) off += v[i] * s_[i];
        return p_[off];
    }
    template <class... I, class = std::enable_if_t<sizeof...(I) == rank && (std::is_convertible<I, long>::value && ...)>>
    T& operator[](I... idx) const {
        const long v[rank] = {static_cast<long>(idx)...};
        long off = 0;
        for (size_t i = 0; i < rank; ++i) off += v[i] * s_[i];
        return p_[off];
    }

    // t.slice(o0, o1, ...): the view starting at the offsets, extending to the end of each
    // extent. Past the end gives an empty extent (Apple: undefined).
    template <class... O, class = std::enable_if_t<sizeof...(O) == rank && (std::is_convertible<O, long>::value && ...)>>
    auto slice(O... offs) const {
        using E = typename ::msl::tensor_detail::dext<index_type, rank, std::make_index_sequence<rank>>::type;
        return slice_impl<E>(std::make_index_sequence<rank>{}, static_cast<long>(offs)...);
    }
    // t.slice<E0, E1>(o0, o1): static extents (dynamic_extent = to the end).
    template <int... Es, class... O,
              class = std::enable_if_t<sizeof...(Es) == rank && sizeof...(O) == rank && (std::is_convertible<O, long>::value && ...)>>
    auto slice(O... offs) const {
        using E = extents<index_type, Es...>;
        return slice_impl<E>(std::make_index_sequence<rank>{}, static_cast<long>(offs)...);
    }

private:
    template <class E, size_t... Is, class... O>
    auto slice_impl(std::index_sequence<Is...>, O... offs) const {
        const long o[rank] = {offs...};
        long off = 0;
        long ext[rank];
        for (size_t i = 0; i < rank; ++i) {
            off += o[i] * s_[i];
            const long rest = (long)e_.extent(i) - o[i];
            ext[i] = rest > 0 ? rest : 0;
        }
        // static extents as declared, dynamic ones are what remains
        E ne(static_cast<typename E::index_type>(E::static_extent_i(Is) == dynamic_extent ? ext[Is] : E::static_extent_i(Is))...);
        array<long, rank> ns;
        for (size_t i = 0; i < rank; ++i) ns[i] = s_[i];
        return tensor<T, E, Tag, Tags...>(p_ + off, ne, ns);
    }

    T* p_;
    Extents e_;
    long s_[rank];
};

// CTAD: a pointer-built view is tensor_inline.
template <class T, class E>
tensor(T*, E) -> tensor<T, E, tensor_inline>;
template <class T, class E, class S, size_t R>
tensor(T*, E, array<S, R>) -> tensor<T, E, tensor_inline>;

}  // namespace metal

#pragma clang diagnostic pop
