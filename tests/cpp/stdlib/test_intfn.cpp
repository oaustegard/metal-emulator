// Integer functions (clz, ctz, popcount, reverse_bits, rotate, mulhi, hadd, rhadd,
// absdiff, addsat, subsat, extract_bits, insert_bits, abs, min/max/clamp, min3/max3/
// median3) on every integer width, scalar and vector, against straightforward
// reference implementations written with loops and 128-bit arithmetic.
#include "check.h"
using namespace metal;

typedef __int128 i128;

template <class T> constexpr int B = (int)sizeof(T) * 8;
template <class T> using U = metal::detail::unsigned_of<T>;

template <class T> static T ref_clz(T v) { int n = 0; for (int i = B<T> - 1; i >= 0 && !(((U<T>)v >> i) & 1); --i) ++n; return (T)n; }
template <class T> static T ref_ctz(T v) { int n = 0; for (int i = 0; i < B<T> && !(((U<T>)v >> i) & 1); ++i) ++n; return (T)n; }
template <class T> static T ref_pop(T v) { int n = 0; for (int i = 0; i < B<T>; ++i) n += ((U<T>)v >> i) & 1; return (T)n; }
template <class T> static T ref_rev(T v) { U<T> r = 0; for (int i = 0; i < B<T>; ++i) if (((U<T>)v >> i) & 1) r = (U<T>)(r | ((U<T>)1 << (B<T> - 1 - i))); return (T)r; }
template <class T> static T ref_rot(T v, int k) {
    k = ((k % B<T>) + B<T>) % B<T>;
    U<T> r = 0;
    for (int i = 0; i < B<T>; ++i)
        if (((U<T>)v >> i) & 1) r = (U<T>)(r | ((U<T>)1 << ((i + k) % B<T>)));
    return (T)r;
}
template <class T> static T ref_mulhi(T a, T b) { return (T)(((i128)a * (i128)b) >> B<T>); }
template <class T> static T ref_hadd(T a, T b) { return (T)(((i128)a + (i128)b) >> 1); }
template <class T> static T ref_rhadd(T a, T b) { return (T)(((i128)a + (i128)b + 1) >> 1); }
template <class T> static U<T> ref_absdiff(T a, T b) { i128 d = (i128)a - (i128)b; return (U<T>)(d < 0 ? -d : d); }
template <class T> static T sat(i128 v) {
    const i128 lo = (i128)std::numeric_limits<T>::min(), hi = (i128)std::numeric_limits<T>::max();
    return (T)(v < lo ? lo : (v > hi ? hi : v));
}
template <class T> static T ref_extract(T v, int off, int n) {
    if (n == 0) return 0;
    i128 f = 0;
    for (int i = 0; i < n; ++i) f |= (i128)(((U<T>)v >> (off + i)) & 1) << i;
    if (std::is_signed<T>::value && ((f >> (n - 1)) & 1)) f -= ((i128)1 << n);
    return (T)f;
}
template <class T> static T ref_insert(T base, T ins, int off, int n) {
    U<T> r = (U<T>)base;
    for (int i = 0; i < n; ++i) {
        const U<T> bit = (U<T>)1 << (off + i);
        r = (U<T>)((r & ~bit) | ((((U<T>)ins >> i) & 1) ? bit : 0));
    }
    return (T)r;
}

template <class T> static void run(const char* tname) {
    // interesting values plus a deterministic pseudo-random set
    std::vector<T> vals;
    #define V(x) vals.push_back((T)(x))
    V(0); V(1); V(2); V(3); V(-1); V(-2); V(127); V(128); V(255); V(100); V(-100);
    V(std::numeric_limits<T>::max()); V(std::numeric_limits<T>::min());
    V((T)(std::numeric_limits<T>::max() - 1)); V((T)(std::numeric_limits<T>::min() + 1));
    V((T)0x5555555555555555ull); V((T)0xAAAAAAAAAAAAAAAAull); V((T)0x0123456789ABCDEFull);
    #undef V
    uint64_t s = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < 40; ++i) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        vals.push_back((T)(s >> (i % 3 == 0 ? 0 : 24 + i % 20)));
    }
    bool ok = true;
    auto bad = [&](const char* fn, T a, T b = 0) {
        if (ok) std::printf("  %s failed for %s a=%lld b=%lld\n", fn, tname, (long long)a, (long long)b);
        ok = false;
    };
    for (T a : vals) {
        if (clz(a) != ref_clz(a)) bad("clz", a);
        if (ctz(a) != ref_ctz(a)) bad("ctz", a);
        if (popcount(a) != ref_pop(a)) bad("popcount", a);
        if (reverse_bits(a) != ref_rev(a)) bad("reverse_bits", a);
        for (int k : {0, 1, 3, B<T> - 1, B<T>, B<T> + 5})
            if (rotate(a, (T)k) != ref_rot(a, k)) bad("rotate", a, (T)k);
        if (std::is_signed<T>::value ? abs(a) != (T)(a < 0 ? (T)(0 - (U<T>)a) : a) : abs(a) != a) bad("abs", a);
        CHECK_TYPE(clz(a), T);
        CHECK_TYPE(abs(a), T);
        for (T b : vals) {
            if (mulhi(a, b) != ref_mulhi(a, b)) bad("mulhi", a, b);
            if (hadd(a, b) != ref_hadd(a, b)) bad("hadd", a, b);
            if (rhadd(a, b) != ref_rhadd(a, b)) bad("rhadd", a, b);
            if (absdiff(a, b) != ref_absdiff(a, b)) bad("absdiff", a, b);
            if (addsat(a, b) != sat<T>((i128)a + b)) bad("addsat", a, b);
            if (subsat(a, b) != sat<T>((i128)a - b)) bad("subsat", a, b);
            if (add_sat(a, b) != addsat(a, b) || sub_sat(a, b) != subsat(a, b)) bad("add_sat alias", a, b);
            if (min(a, b) != (b < a ? b : a) || max(a, b) != (a < b ? b : a)) bad("min/max", a, b);
            if (mulhi(a, b) + (T)1 != madhi(a, b, (T)1)) bad("madhi", a, b);
        }
        const T lo = vals[1], hi = vals[5];
        const T cl = clamp(a, lo, hi);
        if (cl != min(max(a, lo), hi)) bad("clamp", a);
        for (int off : {0, 1, 3, B<T> / 2})
            for (int n : {0, 1, 2, 5, B<T> / 2}) {
                if (off + n > B<T>) continue;
                if (extract_bits(a, (uint)off, (uint)n) != ref_extract(a, off, n)) bad("extract_bits", a, (T)(off * 100 + n));
                const T ins = vals[(size_t)(off + n) % vals.size()];
                if (insert_bits(a, ins, (uint)off, (uint)n) != ref_insert(a, ins, off, n)) bad("insert_bits", a, ins);
            }
    }
    mt::report(ok, tname, __FILE__, __LINE__);

    // vectors: every lane equals the scalar function, scalar operands splat
    {
        T x[4] = {vals[3], vals[8], vals[16], vals[20]}, y[4] = {vals[5], vals[11], vals[17], vals[21]};
        vec<T, 4> a(x[0], x[1], x[2], x[3]), b(y[0], y[1], y[2], y[3]);
        auto lanes = [&](auto r, auto f) {
            bool k = true;
            for (int i = 0; i < 4; ++i) k = k && r[i] == f(i);
            return k;
        };
        mt::report(lanes(clz(a), [&](int i) { return clz(x[i]); }), "clz4", __FILE__, __LINE__);
        mt::report(lanes(ctz(a), [&](int i) { return ctz(x[i]); }), "ctz4", __FILE__, __LINE__);
        mt::report(lanes(popcount(a), [&](int i) { return popcount(x[i]); }), "popcount4", __FILE__, __LINE__);
        mt::report(lanes(reverse_bits(a), [&](int i) { return reverse_bits(x[i]); }), "reverse4", __FILE__, __LINE__);
        mt::report(lanes(mulhi(a, b), [&](int i) { return mulhi(x[i], y[i]); }), "mulhi4", __FILE__, __LINE__);
        mt::report(lanes(hadd(a, b), [&](int i) { return hadd(x[i], y[i]); }), "hadd4", __FILE__, __LINE__);
        mt::report(lanes(addsat(a, b), [&](int i) { return addsat(x[i], y[i]); }), "addsat4", __FILE__, __LINE__);
        mt::report(lanes(subsat(a, b), [&](int i) { return subsat(x[i], y[i]); }), "subsat4", __FILE__, __LINE__);
        mt::report(lanes(absdiff(a, b), [&](int i) { return absdiff(x[i], y[i]); }), "absdiff4", __FILE__, __LINE__);
        mt::report(lanes(rotate(a, (T)3), [&](int i) { return rotate(x[i], (T)3); }), "rotate4", __FILE__, __LINE__);
        mt::report(lanes(rotate(a, b), [&](int i) { return rotate(x[i], y[i]); }), "rotate4v", __FILE__, __LINE__);
        mt::report(lanes(min(a, y[1]), [&](int i) { return min(x[i], y[1]); }), "min4s", __FILE__, __LINE__);
        mt::report(lanes(max(x[2], b), [&](int i) { return max(x[2], y[i]); }), "max4s", __FILE__, __LINE__);
        mt::report(lanes(clamp(a, y[0], y[3]), [&](int i) { return clamp(x[i], y[0], y[3]); }), "clamp4", __FILE__, __LINE__);
        mt::report(lanes(abs(a), [&](int i) { return abs(x[i]); }), "abs4", __FILE__, __LINE__);
        mt::report(lanes(extract_bits(a, 2u, 3u), [&](int i) { return extract_bits(x[i], 2u, 3u); }), "extract4", __FILE__, __LINE__);
        mt::report(lanes(insert_bits(a, b, 1u, 4u), [&](int i) { return insert_bits(x[i], y[i], 1u, 4u); }), "insert4", __FILE__, __LINE__);
        mt::report(lanes(min3(a, b, a), [&](int i) { return min3(x[i], y[i], x[i]); }), "min3", __FILE__, __LINE__);
        mt::report(lanes(median3(a, b, vec<T, 4>(vals[2])), [&](int i) { return median3(x[i], y[i], vals[2]); }), "median3", __FILE__, __LINE__);
        using V4 = vec<T, 4>;
        using UV4 = vec<U<T>, 4>;
        using V3 = vec<T, 3>;
        CHECK_TYPE(clz(a), V4);
        CHECK_TYPE(absdiff(a, b), UV4);
        CHECK_TYPE(mulhi(a.xyz, b.xyz), V3);
    }
}

int main(int, char** argv) {
    run<uchar>("uchar");
    run<char>("char");
    run<ushort>("ushort");
    run<short>("short");
    run<uint>("uint");
    run<int>("int");
    run<ulong>("ulong");
    run<long>("long");

    // spot values
    CHECK(clz((uint)0) == 32 && clz((uint)1) == 31 && clz((uint)0x80000000u) == 0);
    CHECK(clz((uchar)0) == 8 && clz((uchar)1) == 7 && clz((ushort)1) == 15 && clz((ulong)1) == 63);
    CHECK(ctz((uint)0) == 32 && ctz((uint)8) == 3 && ctz((ushort)0) == 16 && ctz((uchar)0x80) == 7);
    CHECK(popcount(0xFFu) == 8 && popcount((uchar)0xFF) == 8 && popcount((int)-1) == 32 && popcount((long)-1) == 64);
    CHECK(reverse_bits((uint)1) == 0x80000000u && reverse_bits((uchar)1) == 0x80 && reverse_bits((ushort)0x00FF) == 0xFF00);
    CHECK(rotate(0x80000001u, 1u) == 3u && rotate((uchar)0x81, (uchar)1) == 3 && rotate(1u, 32u) == 1u && rotate(1u, 33u) == 2u);
    CHECK(mulhi(0xFFFFFFFFu, 0xFFFFFFFFu) == 0xFFFFFFFEu && mulhi(-1, -1) == 0 && mulhi(INT32_MIN, 2) == -1);
    CHECK(mulhi((uchar)200, (uchar)200) == 156 && mulhi((short)-300, (short)300) == -2);
    CHECK(hadd(255u, 255u) == 255u && hadd((uchar)255, (uchar)254) == 254 && rhadd((uchar)255, (uchar)254) == 255 && hadd(-3, 0) == -2);
    CHECK(absdiff(3u, 10u) == 7u && absdiff(-100, 100) == 200u && absdiff((char)-100, (char)100) == 200);
    CHECK_TYPE(absdiff((char)1, (char)2), uchar);
    CHECK(addsat((uchar)200, (uchar)100) == 255 && subsat((uchar)5, (uchar)10) == 0 && addsat(INT32_MAX, 1) == INT32_MAX && subsat(INT32_MIN, 1) == INT32_MIN);
    CHECK(addsat((char)100, (char)100) == 127 && subsat((char)-100, (char)100) == -128);
    CHECK(extract_bits(0xABCD1234u, 8u, 8u) == 0x12 && extract_bits((int)0xF0, 4u, 4u) == -1 && extract_bits(0xF0u, 4u, 4u) == 0xF);
    CHECK(insert_bits(0xFFFFFFFFu, 0u, 8u, 8u) == 0xFFFF00FFu && insert_bits(0u, 0xFFu, 4u, 4u) == 0xF0u);
    // (a plain abs(int) resolves to libc's abs when <cstdlib> is included: use the template explicitly)
    CHECK(metal::abs<int>(INT32_MIN) == INT32_MIN && abs(-5) == 5 && abs((short)-7) == 7 && abs(5u) == 5u);
    CHECK(min(1, 2) == 1 && max(1u, 2) == 2u && min(-1, 1u) == 1u);   // int with uint: unsigned wins, as in C
    CHECK_TYPE(min(1, 2), int);
    CHECK_TYPE(max(1u, 2), uint);
    CHECK_TYPE(max((ushort)1, (ushort)2), ushort);
    CHECK_TYPE(max((uchar)1, 2), int);                                // distinct types: usual conversions
    CHECK_TYPE(min(uint4(1), 3u), uint4);
    CHECK_TYPE(min(uint4(1), 3), uint4);
    CHECK_TYPE(min(int4(1), 3), int4);
    CHECK_TYPE(min(uchar4(1), (uchar)3), uchar4);
    CHECK_IS(min(uint4(1, 5, 9, 12), 7u), 1, 5, 7, 7);
    CHECK_IS(clamp(int4(-5, 0, 5, 50), 0, 10), 0, 0, 5, 10);
    CHECK_IS(clz(uint4(0, 1, 2, 0x80000000u)), 32, 31, 30, 0);
    CHECK_IS(popcount(uchar4(0, 1, 3, 255)), 0, 1, 2, 8);
    CHECK_IS(ctz(ushort2(8, 0)), 3, 16);
    CHECK_IS(popcount(ulong2(~0ul, 1ul)), 64, 1);
    CHECK(max3(1, 5, 3) == 5 && min3(4u, 2u, 3u) == 2u && median3(9, 1, 5) == 5);
    return mt::finish(argv[0]);
}
