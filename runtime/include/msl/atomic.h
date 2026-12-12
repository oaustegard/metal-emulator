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

namespace atomic_detail {

// begin on construction, end (a yield point) on destruction: after the operation.
struct Bracket {
    ::msl::rt::Site site;
    explicit MSLRT_INLINE Bracket(const ::msl::rt::Site& s) : site(s) { ::msl::rt::atomic_begin(); }
    MSLRT_INLINE ~Bracket() { ::msl::rt::atomic_end(site); }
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

template <class A>
MSLRT_INLINE atomic_detail::value_of<A> atomic_load_explicit(A* object, memory_order order,
                                                             ::msl::rt::Site site = MSL_SITE()) {
    atomic_detail::Bracket b(site);
    atomic_detail::fence_for(order);
    atomic_detail::value_of<A> r;
    __atomic_load(&object->value_, &r, __ATOMIC_RELAXED);
    return r;
}

template <class A>
MSLRT_INLINE void atomic_store_explicit(A* object, atomic_detail::value_of<A> desired, memory_order order,
                                        ::msl::rt::Site site = MSL_SITE()) {
    atomic_detail::Bracket b(site);
    __atomic_store(&object->value_, &desired, __ATOMIC_RELAXED);
    atomic_detail::fence_for(order);
}

template <class A>
MSLRT_INLINE atomic_detail::value_of<A> atomic_exchange_explicit(A* object, atomic_detail::value_of<A> desired,
                                                                 memory_order order,
                                                                 ::msl::rt::Site site = MSL_SITE()) {
    atomic_detail::Bracket b(site);
    atomic_detail::value_of<A> old;
    __atomic_exchange(&object->value_, &desired, &old, __ATOMIC_RELAXED);
    atomic_detail::fence_for(order);
    return old;
}

// On failure *expected receives the value found. May fail spuriously (weak).
template <class A>
MSLRT_INLINE bool atomic_compare_exchange_weak_explicit(A* object, atomic_detail::value_of<A>* expected,
                                                        atomic_detail::value_of<A> desired, memory_order success,
                                                        memory_order failure, ::msl::rt::Site site = MSL_SITE()) {
    atomic_detail::Bracket b(site);
    bool ok = __atomic_compare_exchange(&object->value_, expected, &desired, true, __ATOMIC_RELAXED,
                                        __ATOMIC_RELAXED);
    atomic_detail::fence_for(ok ? success : failure);
    return ok;
}

#define MSLRT_ATOMIC_FETCH(NAME, INT_BUILTIN, EXPR)                                                      \
    template <class A>                                                                                   \
    MSLRT_INLINE atomic_detail::value_of<A> atomic_fetch_##NAME##_explicit(                              \
        A* object, atomic_detail::value_of<A> operand, memory_order order,                               \
        ::msl::rt::Site site = MSL_SITE()) {                                                             \
        typedef atomic_detail::value_of<A> T;                                                            \
        atomic_detail::Bracket b(site);                                                                  \
        T old;                                                                                           \
        if constexpr (std::is_integral<T>::value) {                                                      \
            old = INT_BUILTIN(&object->value_, operand, __ATOMIC_RELAXED);                               \
        } else {                                                                                         \
            old = atomic_detail::rmw(&object->value_, [operand](T cur) -> T { return (EXPR); });          \
        }                                                                                                \
        atomic_detail::fence_for(order);                                                                 \
        return old;                                                                                      \
    }

#define MSLRT_ATOMIC_FETCH_CAS(NAME, EXPR)                                                               \
    template <class A>                                                                                   \
    MSLRT_INLINE atomic_detail::value_of<A> atomic_fetch_##NAME##_explicit(                              \
        A* object, atomic_detail::value_of<A> operand, memory_order order,                               \
        ::msl::rt::Site site = MSL_SITE()) {                                                             \
        typedef atomic_detail::value_of<A> T;                                                            \
        atomic_detail::Bracket b(site);                                                                  \
        T old = atomic_detail::rmw(&object->value_, [operand](T cur) -> T { return (EXPR); });            \
        atomic_detail::fence_for(order);                                                                 \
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
    (void)flags;
    (void)order;
    (void)scope;
    atomic_detail::Bracket b(site);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

}  // namespace metal
