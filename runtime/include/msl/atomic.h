// msl/atomic.h — atomics (namespace metal): atomic<T>, atomic_int/uint/bool/float,
// memory_order, atomic_{load,store,exchange,compare_exchange_weak,fetch_*}_explicit,
// atomic_thread_fence.
//
// The operations are real __atomic operations (threadgroups running on other
// worker threads share device memory) bracketed by rt::atomic_begin() and
// rt::atomic_end(site): the detectors ignore accesses inside the bracket, and
// atomic_end is a yield point, so a thread that spins on an atomic lets the other
// threads of its threadgroup run. Any memory_order other than relaxed is accepted
// and treated as relaxed followed by a sequentially consistent fence.
//
// The pointer parameters are templates on the (possibly const or volatile)
// atomic type, because the rewriter drops the `device` / `threadgroup` address
// space qualifiers. Every function takes its call site through a trailing default
// argument (`::msl::rt::Site site = MSL_SITE()`) and is always_inline.
// Self-contained: depends on rt.h and sync.h. Included by msl/stdlib.h.
#pragma once
#include <cstdint>
#include <type_traits>

#include "rt.h"
#include "sync.h"

namespace metal {

enum memory_order {
    memory_order_relaxed = 0,
    memory_order_consume = 1,
    memory_order_acquire = 2,
    memory_order_release = 3,
    memory_order_acq_rel = 4,
    memory_order_seq_cst = 5,
};

enum thread_scope {
    thread_scope_thread = 0,
    thread_scope_simdgroup = 1,
    thread_scope_threadgroup = 2,
    thread_scope_device = 3,
};

// A trivially copyable cell; all access goes through the functions below.
template <typename T>
struct _atomic {
    typedef T value_type;
    T value_;
};
template <typename T>
using atomic = _atomic<T>;

typedef _atomic<int> atomic_int;
typedef _atomic<unsigned int> atomic_uint;
typedef _atomic<bool> atomic_bool;
typedef _atomic<unsigned long long> atomic_ulong;
typedef _atomic<float> atomic_float;

}  // namespace metal
namespace msl {
namespace atomic_detail {
using namespace ::metal;

// begin on construction, end (a yield point) on destruction: after the operation.
// op: 0 load, 1 store, 2 read-modify-write (rt.h, atomic_hb_pre). The happens-before release half
// runs before the operation, the acquire half after it; `post_order` may be changed in between.
struct Bracket {
    ::msl::rt::Site site;
    const void* addr;
    uint32_t op;
    uint32_t post_order;
    MSLRT_INLINE Bracket(const ::msl::rt::Site& s, const void* a, uint32_t o, memory_order ord)
        : site(s), addr(a), op(o), post_order(ord) {
        ::msl::rt::atomic_begin();
        ::msl::rt::atomic_hb_pre(a, o, ord);
    }
    MSLRT_INLINE ~Bracket() {
        ::msl::rt::atomic_hb_post(addr, op, post_order);
        ::msl::rt::atomic_end(site);
    }
};

MSLRT_INLINE void fence_for(memory_order o) {
    if (o != memory_order_relaxed) __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

template <class A>
using value_of = typename std::remove_cv<A>::type::value_type;

// Read-modify-write by compare-exchange, for float and for min/max.
template <class T, class F>
MSLRT_INLINE T rmw(volatile T* p, F f) {
    T old;
    __atomic_load(p, &old, __ATOMIC_RELAXED);
    for (;;) {
        T desired = f(old);
        if (__atomic_compare_exchange(p, &old, &desired, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return old;
    }
}

}  // namespace atomic_detail
}  // namespace msl
namespace metal {

template <class A>
MSLRT_INLINE ::msl::atomic_detail::value_of<A> atomic_load_explicit(A* object, memory_order order,
                                                             ::msl::rt::Site site = MSL_SITE()) {
    ::msl::atomic_detail::Bracket b(site, object, 0, order);
    ::msl::atomic_detail::fence_for(order);
    ::msl::atomic_detail::value_of<A> r;
    __atomic_load(&object->value_, &r, __ATOMIC_RELAXED);
    return r;
}

template <class A>
MSLRT_INLINE void atomic_store_explicit(A* object, ::msl::atomic_detail::value_of<A> desired, memory_order order,
                                        ::msl::rt::Site site = MSL_SITE()) {
    ::msl::atomic_detail::Bracket b(site, object, 1, order);
    __atomic_store(&object->value_, &desired, __ATOMIC_RELAXED);
    ::msl::atomic_detail::fence_for(order);
}

template <class A>
MSLRT_INLINE ::msl::atomic_detail::value_of<A> atomic_exchange_explicit(A* object, ::msl::atomic_detail::value_of<A> desired,
                                                                 memory_order order,
                                                                 ::msl::rt::Site site = MSL_SITE()) {
    ::msl::atomic_detail::Bracket b(site, object, 2, order);
    ::msl::atomic_detail::value_of<A> old;
    __atomic_exchange(&object->value_, &desired, &old, __ATOMIC_RELAXED);
    ::msl::atomic_detail::fence_for(order);
    return old;
}

// On failure *expected receives the value found. May fail spuriously (weak).
template <class A>
MSLRT_INLINE bool atomic_compare_exchange_weak_explicit(A* object, ::msl::atomic_detail::value_of<A>* expected,
                                                        ::msl::atomic_detail::value_of<A> desired, memory_order success,
                                                        memory_order failure, ::msl::rt::Site site = MSL_SITE()) {
    ::msl::atomic_detail::Bracket b(site, object, 2, success);
    bool ok = __atomic_compare_exchange(&object->value_, expected, &desired, true, __ATOMIC_RELAXED,
                                        __ATOMIC_RELAXED);
    ::msl::atomic_detail::fence_for(ok ? success : failure);
    if (!ok) {  // a failed exchange only loads
        b.op = 0;
        b.post_order = failure;
    }
    return ok;
}

#define MSLRT_ATOMIC_FETCH(NAME, INT_BUILTIN, EXPR)                                                      \
    template <class A>                                                                                   \
    MSLRT_INLINE ::msl::atomic_detail::value_of<A> atomic_fetch_##NAME##_explicit(                              \
        A* object, ::msl::atomic_detail::value_of<A> operand, memory_order order,                               \
        ::msl::rt::Site site = MSL_SITE()) {                                                             \
        typedef ::msl::atomic_detail::value_of<A> T;                                                            \
        ::msl::atomic_detail::Bracket b(site, object, 2, order);                                                \
        T old;                                                                                           \
        if constexpr (std::is_integral<T>::value) {                                                      \
            old = INT_BUILTIN(&object->value_, operand, __ATOMIC_RELAXED);                               \
        } else {                                                                                         \
            old = ::msl::atomic_detail::rmw(&object->value_, [operand](T cur) -> T { return (EXPR); });          \
        }                                                                                                \
        ::msl::atomic_detail::fence_for(order);                                                                 \
        return old;                                                                                      \
    }

#define MSLRT_ATOMIC_FETCH_CAS(NAME, EXPR)                                                               \
    template <class A>                                                                                   \
    MSLRT_INLINE ::msl::atomic_detail::value_of<A> atomic_fetch_##NAME##_explicit(                              \
        A* object, ::msl::atomic_detail::value_of<A> operand, memory_order order,                               \
        ::msl::rt::Site site = MSL_SITE()) {                                                             \
        typedef ::msl::atomic_detail::value_of<A> T;                                                            \
        ::msl::atomic_detail::Bracket b(site, object, 2, order);                                                \
        T old = ::msl::atomic_detail::rmw(&object->value_, [operand](T cur) -> T { return (EXPR); });            \
        ::msl::atomic_detail::fence_for(order);                                                                 \
        return old;                                                                                      \
    }

MSLRT_ATOMIC_FETCH(add, __atomic_fetch_add, cur + operand)
MSLRT_ATOMIC_FETCH(sub, __atomic_fetch_sub, cur - operand)
MSLRT_ATOMIC_FETCH(and, __atomic_fetch_and, cur & operand)
MSLRT_ATOMIC_FETCH(or, __atomic_fetch_or, cur | operand)
MSLRT_ATOMIC_FETCH(xor, __atomic_fetch_xor, cur ^ operand)
MSLRT_ATOMIC_FETCH_CAS(min, (operand < cur ? operand : cur))
MSLRT_ATOMIC_FETCH_CAS(max, (cur < operand ? operand : cur))

#undef MSLRT_ATOMIC_FETCH
#undef MSLRT_ATOMIC_FETCH_CAS

MSLRT_INLINE void atomic_thread_fence(mem_flags flags, memory_order order,
                                      thread_scope scope = thread_scope_threadgroup,
                                      ::msl::rt::Site site = MSL_SITE()) {
    ::msl::rt::atomic_begin();
    if ((flags & mem_device) && scope == thread_scope_device) ::msl::rt::atomic_hb_pre(nullptr, 3, order);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    ::msl::rt::atomic_end(site);
}

}  // namespace metal
