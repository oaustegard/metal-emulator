// Floating-point math, common and geometric functions on scalars (float, half) and
// vectors (float2..4, half2..4), checked against libm computed in double.
//
// Tolerances: a float result is within N float ulps of the correctly rounded double
// reference (N is stated per function; libm is accurate to ~1 ulp). A half result is
// within 1 half ulp of the reference and bit-identical to rounding the float result
// to half (the header computes "through float"). Vector lanes equal the scalar
// function of each lane exactly. Arguments are a grid over the stated domain.
#include "check.h"
using namespace metal;

static const int kGrid = 41;

// one-argument function f over [lo, hi]
template <class F, class R>
static void test_un(const char* name, double lo, double hi, int ulps, F f, R ref, double abs_floor = 1e-30) {
    constexpr int K = kGrid;
    float xs[K];
    half hs[K];
    for (int i = 0; i < K; ++i) {
        xs[i] = (float)(lo + (hi - lo) * i / (K - 1));
        hs[i] = (half)xs[i];
    }
    for (int i = 0; i < K; ++i) {
        const float x = xs[i];
        const float got = f(x);
        mt::report(mt::close_f32(got, ref((double)x), ulps, abs_floor), name, __FILE__, __LINE__);
        const half hx = hs[i];
        const half hg = f(hx);
        mt::report(mt::close_f16(hg, ref((double)(float)hx)), name, __FILE__, __LINE__);
        mt::report(mt::same<half>(hg, (half)f((float)hx)), name, __FILE__, __LINE__);
    }
    CHECK_TYPE(f(xs[0]), float);
    CHECK_TYPE(f(hs[0]), half);
    // vector lanes equal the scalar function of the lane
    for (int i = 0; i + 4 <= K; i += 3) {
        float4 v(xs[i], xs[i + 1], xs[i + 2], xs[i + 3]);
        half4 hv(v);
        float4 r4 = f(v);
        float3 r3 = f(v.xyz);
        float2 r2 = f(v.wz);
        half4 h4 = f(hv);
        half2 h2 = f(hv.yx);
        bool ok = true;
        for (int k = 0; k < 4; ++k) ok = ok && mt::same<float>(r4[k], f(v[k])) && mt::same<half>(h4[k], f(hv[k]));
        ok = ok && mt::same<float>(r3.z, f(v.z)) && mt::same<float>(r2.x, f(v.w)) && mt::same<float>(r2.y, f(v.z));
        ok = ok && mt::same<half>(h2.x, f(hv.y)) && mt::same<half>(h2.y, f(hv.x));
        mt::report(ok, name, __FILE__, __LINE__);
    }
    CHECK_TYPE(f(float4(0.5f)), float4);
    CHECK_TYPE(f(half3((half)0.5f)), half3);
    CHECK_TYPE(f(float4(0.5f).xy), float2);
}

template <class F, class R>
static void test_bin(const char* name, double lo1, double hi1, double lo2, double hi2, int ulps, F f, R ref) {
    constexpr int K = 13;
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            const float x = (float)(lo1 + (hi1 - lo1) * i / (K - 1));
            const float y = (float)(lo2 + (hi2 - lo2) * j / (K - 1));
            mt::report(mt::close_f32(f(x, y), ref((double)x, (double)y), ulps), name, __FILE__, __LINE__);
            const half hx = (half)x, hy = (half)y;
            const half hg = f(hx, hy);
            mt::report(mt::close_f16(hg, ref((double)(float)hx, (double)(float)hy)), name, __FILE__, __LINE__);
            mt::report(mt::same<half>(hg, (half)f((float)hx, (float)hy)), name, __FILE__, __LINE__);
        }
    }
    // vectors: lanewise, and a scalar operand splats
    for (int i = 0; i < K; ++i) {
        const float a = (float)(lo1 + (hi1 - lo1) * i / (K - 1));
        float4 x(a, (float)(lo1 + (hi1 - lo1) * ((i + 3) % K) / (K - 1)), (float)lo1, (float)hi1);
        float4 y((float)(lo2 + (hi2 - lo2) * ((i + 5) % K) / (K - 1)), (float)hi2, (float)lo2, (float)(lo2 + (hi2 - lo2) * 0.5));
        float4 r = f(x, y);
        half4 hr = f(half4(x), half4(y));
        float4 rs = f(x, y.y);
        float4 rl = f(x.x, y);
        bool ok = true;
        for (int k = 0; k < 4; ++k) {
            ok = ok && mt::same<float>(r[k], f(x[k], y[k]));
            ok = ok && mt::same<half>(hr[k], f((half)x[k], (half)y[k]));
            ok = ok && mt::same<float>(rs[k], f(x[k], y.y));
            ok = ok && mt::same<float>(rl[k], f(x.x, y[k]));
        }
        mt::report(ok, name, __FILE__, __LINE__);
        float2 r2 = f(x.zw, y.xy);
        mt::report(mt::same<float>(r2.x, f(x.z, y.x)) && mt::same<float>(r2.y, f(x.w, y.y)), name, __FILE__, __LINE__);
    }
}

template <class F, class R>
static void test_tern(const char* name, double lo, double hi, int ulps, F f, R ref) {
    constexpr int K = 7;
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
            for (int l = 0; l < K; ++l) {
                const float x = (float)(lo + (hi - lo) * i / (K - 1));
                const float y = (float)(lo + (hi - lo) * j / (K - 1)) + 0.37f;
                const float z = (float)(lo + (hi - lo) * l / (K - 1)) - 0.21f;
                mt::report(mt::close_f32(f(x, y, z), ref((double)x, (double)y, (double)z), ulps, 1e-6), name, __FILE__, __LINE__);
                const half hx = (half)x, hy = (half)y, hz = (half)z;
                const half hg = f(hx, hy, hz);
                mt::report(mt::close_f16(hg, ref((double)(float)hx, (double)(float)hy, (double)(float)hz), 1.0), name, __FILE__, __LINE__);
                float4 v = f(float4(x, y, z, x), float4(y, z, x, z), float4(z, x, y, y));
                mt::report(mt::same<float>(v.y, f(y, z, x)) && mt::same<float>(v.w, f(x, z, y)), name, __FILE__, __LINE__);
            }
}

#define UN(NAME, REF, LO, HI, ULPS) \
    test_un(#NAME, LO, HI, ULPS, [](const auto& x) { return NAME(x); }, [](double x) { return (double)(REF); })
// the reference sin(pi x) is not exactly zero at integers (double pi): allow an absolute floor
#define UNF(NAME, REF, LO, HI, ULPS, FLOOR) \
    test_un(#NAME, LO, HI, ULPS, [](const auto& x) { return NAME(x); }, [](double x) { return (double)(REF); }, FLOOR)
#define BIN(NAME, REF, LO1, HI1, LO2, HI2, ULPS) \
    test_bin(#NAME, LO1, HI1, LO2, HI2, ULPS, [](const auto& x, const auto& y) { return NAME(x, y); }, [](double x, double y) { return (double)(REF); })
#define TERN(NAME, REF, LO, HI, ULPS) \
    test_tern(#NAME, LO, HI, ULPS, [](const auto& x, const auto& y, const auto& z) { return NAME(x, y, z); }, [](double x, double y, double z) { return (double)(REF); })

int main(int, char** argv) {
    // ---- one argument (float ulps in the last argument)
    UN(sin, std::sin(x), -20, 20, 2);
    UN(cos, std::cos(x), -20, 20, 2);
    UN(tan, std::tan(x), -1.4, 1.4, 3);
    UN(asin, std::asin(x), -1, 1, 3);
    UN(acos, std::acos(x), -1, 1, 3);
    UN(atan, std::atan(x), -50, 50, 2);
    UN(sinh, std::sinh(x), -8, 8, 3);
    UN(cosh, std::cosh(x), -8, 8, 3);
    UN(tanh, std::tanh(x), -8, 8, 3);
    UN(asinh, std::asinh(x), -50, 50, 3);
    UN(acosh, std::acosh(x), 1, 60, 3);
    UN(atanh, std::atanh(x), -0.95, 0.95, 3);
    UN(exp, std::exp(x), -20, 20, 2);
    UN(exp2, std::exp2(x), -30, 30, 2);
    UN(exp10, std::pow(10.0, x), -10, 10, 2);
    UN(log, std::log(x), 0.001, 1000, 2);
    UN(log2, std::log2(x), 0.001, 1000, 2);
    UN(log10, std::log10(x), 0.001, 1000, 2);
    UN(sqrt, std::sqrt(x), 0, 1000, 1);
    UN(rsqrt, 1.0 / std::sqrt(x), 0.01, 100, 2);
    UN(floor, std::floor(x), -9.7, 9.7, 0);
    UN(ceil, std::ceil(x), -9.7, 9.7, 0);
    UN(trunc, std::trunc(x), -9.7, 9.7, 0);
    UN(round, std::round(x), -9.7, 9.7, 0);
    UN(rint, std::nearbyint(x), -9.7, 9.7, 0);
    UN(fabs, std::fabs(x), -9.7, 9.7, 0);
    UN(abs, std::fabs(x), -9.7, 9.7, 0);
    UN(fract, std::fmin(x - std::floor(x), (double)0x1.fffffep-1f), -9.7, 9.7, 1);
    UN(sign, (x > 0 ? 1.0 : (x < 0 ? -1.0 : x)), -3, 3, 0);
    UN(saturate, std::fmin(std::fmax(x, 0.0), 1.0), -2, 3, 0);
    UN(radians, x * (3.14159265358979323846 / 180.0), -360, 360, 2);
    UN(degrees, x * (180.0 / 3.14159265358979323846), -7, 7, 2);
    UNF(sinpi, std::sin(3.14159265358979323846 * x), -3, 3, 2, 1e-12);
    UNF(cospi, std::cos(3.14159265358979323846 * x), -3, 3, 2, 1e-12);
    UNF(tanpi, std::tan(3.14159265358979323846 * x), -0.4, 0.4, 3, 1e-12);
    UN(fast::exp, std::exp(x), -20, 20, 2);
    UN(precise::sin, std::sin(x), -20, 20, 2);
    UN(fast::sqrt, std::sqrt(x), 0, 1000, 1);
    UN(precise::rsqrt, 1.0 / std::sqrt(x), 0.01, 100, 2);
    UN(fast::log2, std::log2(x), 0.001, 1000, 2);
    UN(precise::tanh, std::tanh(x), -8, 8, 3);

    // ---- two arguments
    BIN(atan2, std::atan2(x, y), -5, 5, -5, 5, 2);
    BIN(pow, std::pow(x, y), 0.1, 8, -3, 3, 3);
    BIN(powr, std::pow(x, y), 0.1, 8, -3, 3, 3);
    BIN(fmod, std::fmod(x, y), -9, 9, 0.7, 3.3, 1);
    BIN(fmin, std::fmin(x, y), -3, 3, -3, 3, 0);
    BIN(fmax, std::fmax(x, y), -3, 3, -3, 3, 0);
    BIN(min, (y < x ? y : x), -3, 3, -3, 3, 0);
    BIN(max, (x < y ? y : x), -3, 3, -3, 3, 0);
    BIN(copysign, std::copysign(x, y), -3, 3, -3, 3, 0);
    BIN(fdim, std::fdim(x, y), -3, 3, -3, 3, 1);
    BIN(step, (y < x ? 0.0 : 1.0), -3, 3, -3, 3, 0);
    BIN(precise::pow, std::pow(x, y), 0.1, 8, -3, 3, 3);
    BIN(fast::fmin, std::fmin(x, y), -3, 3, -3, 3, 0);

    // ---- three arguments
    TERN(fma, x * y + z, -4, 4, 1);
    TERN(mad, x * y + z, -4, 4, 2);
    TERN(mix, x + (y - x) * z, -4, 4, 2);
    TERN(clamp, std::fmin(std::fmax(x, y), z), -4, 4, 0);
    TERN(smoothstep, ([&] {
             double t = (z - x) / (y - x);
             t = std::fmin(std::fmax(t, 0.0), 1.0);
             return t * t * (3.0 - 2.0 * t);
         }()), -4, 4, 8);
    TERN(precise::fma, x * y + z, -4, 4, 1);

    // ---- geometric
    {
        const float av[4] = {1.5f, -2.25f, 3.0f, 0.5f}, bv[4] = {-0.5f, 4.0f, 1.25f, -3.0f};
        float4 a(av[0], av[1], av[2], av[3]), b(bv[0], bv[1], bv[2], bv[3]);
        double d4 = 0, d3 = 0, d2 = 0, l4 = 0, ds4 = 0;
        for (int i = 0; i < 4; ++i) {
            d4 += (double)av[i] * bv[i];
            l4 += (double)av[i] * av[i];
            ds4 += ((double)av[i] - bv[i]) * ((double)av[i] - bv[i]);
            if (i < 3) d3 += (double)av[i] * bv[i];
            if (i < 2) d2 += (double)av[i] * bv[i];
        }
        CHECK(mt::close_f32(dot(a, b), d4, 2));
        CHECK(mt::close_f32(dot(a.xyz, b.xyz), d3, 2));
        CHECK(mt::close_f32(dot(a.xy, b.xy), d2, 2));
        CHECK(mt::close_f32(length(a), std::sqrt(l4), 2));
        CHECK(mt::close_f32(length_squared(a), l4, 2));
        CHECK(mt::close_f32(distance(a, b), std::sqrt(ds4), 2));
        CHECK(mt::close_f32(distance_squared(a, b), ds4, 2));
        CHECK_TYPE(dot(a, b), float);
        CHECK_TYPE(dot(half4(a), half4(b)), half);
        CHECK_TYPE(length(half2((half)1.0f)), half);
        CHECK_TYPE(normalize(half3((half)1.0f)), half3);
        CHECK((float)dot(half4(a), half4(b)) == (float)(half)(float)d4);        // accumulated in float, rounded once
        CHECK(length(5.0f) == 5.0f && length(-5.0f) == 5.0f && dot(2.0f, 3.0f) == 6.0f);
        float4 n = normalize(a);
        double inv = 1.0 / std::sqrt(l4);
        bool ok = true;
        for (int i = 0; i < 4; ++i) ok = ok && mt::close_f32(n[i], av[i] * inv, 3);
        CHECK(ok);
        CHECK(mt::close_f32(length(n), 1.0, 3));
        float3 u(1, 0, 0), v(0, 1, 0);
        CHECK_IS(cross(u, v), 0, 0, 1);
        CHECK_IS(cross(v, u), 0, 0, -1);
        float3 p(1, 2, 3), q(-4, 5, 0.5f);
        CHECK_IS(cross(p, q), 2 * 0.5f - 3 * 5, 3 * -4 - 1 * 0.5f, 1 * 5 - 2 * -4);
        CHECK_IS(cross(p.zyx, q.xyz), -4, -5.5f, 23);      // p.zyx = (3, 2, 1)
        half3 hp((half)1.0f, (half)2.0f, (half)3.0f), hq((half)-4.0f, (half)5.0f, (half)0.5f);
        CHECK_TYPE(cross(hp, hq), half3);
        CHECK_IS(cross(hp, hq), 2 * 0.5f - 3 * 5, 3 * -4 - 1 * 0.5f, 1 * 5 - 2 * -4);
        // reflect, faceforward, refract
        float3 i(1, -1, 0), nn(0, 1, 0);
        CHECK_IS(reflect(i, nn), 1, 1, 0);
        CHECK_IS(faceforward(nn, i, nn), 0, 1, 0);              // dot(nref, i) = -1 < 0: keep n
        CHECK(all(faceforward(nn, -i, nn) == float3(0, -1, 0)));   // -n; the zero lanes come out as -0
        float3 rr = refract(normalize(float3(1, -1, 0)), nn, 1.0f);   // eta = 1: straight through
        CHECK(mt::close_abs(rr.x, std::sqrt(0.5), 1e-6) && mt::close_abs(rr.y, -std::sqrt(0.5), 1e-6));
        CHECK_IS(refract(float3(1, -0.1f, 0), nn, 5.0f), 0, 0, 0);    // total internal reflection
    }

    // ---- special values
    {
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        CHECK(sign(nan) == 0 && sign(inf) == 1 && sign(-inf) == -1);
        CHECK(std::signbit(sign(-0.0f)) && sign(0.0f) == 0 && !std::signbit(sign(0.0f)));
        CHECK(saturate(nan) == 0 && saturate(inf) == 1 && saturate(-inf) == 0);
        CHECK(fmin(nan, 1.0f) == 1.0f && fmax(nan, 1.0f) == 1.0f && fmin(2.0f, nan) == 2.0f);
        CHECK(min(1.0f, 2.0f) == 1.0f && max(1.0f, 2.0f) == 2.0f && min(-0.0f, 0.0f) == 0.0f);
        CHECK(max(nan, 1.0f) != max(nan, 1.0f) && max(1.0f, nan) == 1.0f);  // max(x,y) = x < y ? y : x
        CHECK(min(nan, 1.0f) != min(nan, 1.0f) && min(1.0f, nan) == 1.0f);  // min(x,y) = y < x ? y : x
        CHECK(isnan(nan) && !isnan(1.0f) && !isnan(inf));
        CHECK(isinf(inf) && isinf(-inf) && !isinf(nan) && !isinf(1.0f));
        CHECK(isfinite(1.0f) && !isfinite(inf) && !isfinite(nan));
        CHECK(isnormal(1.0f) && !isnormal(0.0f) && !isnormal(1e-40f) && !isnormal(inf));
        CHECK(signbit(-1.0f) && signbit(-0.0f) && !signbit(0.0f) && signbit(-inf));
        CHECK_IS(isnan(float4(nan, 1, inf, nan)), true, false, false, true);
        CHECK_IS(isinf(float4(nan, 1, inf, -inf)), false, false, true, true);
        CHECK_IS(isfinite(float3(nan, 1, inf)), false, true, false);
        CHECK_IS(signbit(float2(-1, 1)), true, false);
        CHECK_IS(isnan(half2(float2(nan, 1))), true, false);
        CHECK_TYPE(isnan(float4(1)), bool4);
        CHECK_TYPE(isnan(1.0f), bool);
        CHECK_IS(isordered(float2(1, nan), float2(1, 1)), true, false);
        CHECK_IS(isunordered(float2(1, nan), float2(1, 1)), false, true);
        CHECK(pow(0.0f, 0.0f) == 1.0f && pow(2.0f, 10.0f) == 1024.0f);
        CHECK(powr(-1.0f, 2.0f) != powr(-1.0f, 2.0f));          // powr(x<0) is NaN
        CHECK(round(2.5f) == 3 && round(-2.5f) == -3 && round(0.49999997f) == 0);
        CHECK(rint(2.5f) == 2 && rint(3.5f) == 4 && rint(-2.5f) == -2 && rint(-0.5f) == 0 && std::signbit(rint(-0.5f)));
        CHECK(floor(-0.5f) == -1 && ceil(-0.5f) == 0 && std::signbit(ceil(-0.5f)) && trunc(-1.9f) == -1);
        CHECK(fract(-0.25f) == 0.75f && fract(1.25f) == 0.25f && fract(3.0f) == 0);
        CHECK(fract(-1e-10f) == 0x1.fffffep-1f);                // clamped below 1
        CHECK(fmod(5.5f, 2.0f) == 1.5f && fmod(-5.5f, 2.0f) == -1.5f);
        CHECK(exp(-inf) == 0 && exp(inf) == inf && log(0.0f) == -inf && sqrt(-1.0f) != sqrt(-1.0f));
        CHECK(step(1.0f, 0.5f) == 0 && step(1.0f, 1.0f) == 1 && step(1.0f, 2.0f) == 1);
        CHECK(mix(1.0f, 3.0f, 0.5f) == 2.0f && mix(1.0f, 3.0f, 0.0f) == 1.0f && mix(1.0f, 3.0f, 1.0f) == 3.0f);
        CHECK(smoothstep(0.0f, 1.0f, -1.0f) == 0 && smoothstep(0.0f, 1.0f, 2.0f) == 1 && smoothstep(0.0f, 1.0f, 0.5f) == 0.5f);
        CHECK(clamp(5.0f, 0.0f, 1.0f) == 1 && clamp(-5.0f, 0.0f, 1.0f) == 0 && clamp(0.25f, 0.0f, 1.0f) == 0.25f);
        CHECK(ldexp(1.5f, 3) == 12.0f && ldexp(float2(1, 2), int2(1, 2)).y == 8.0f && ldexp((half)1.5f, 3) == (half)12.0f);
        CHECK(fma(2.0f, 3.0f, 1.0f) == 7.0f);
        // fma is fused: the product keeps its low bits
        const float e = 0x1p-12f;
        CHECK(fma(1.0f + e, 1.0f - e, -1.0f) == -e * e);
        CHECK(median3(1.0f, 5.0f, 3.0f) == 3.0f && min3(4, 2, 3) == 2 && max3(4, 2, 3) == 4 && fmin3(4.0f, 2.0f, 3.0f) == 2.0f);
        CHECK(fmax3(4.0f, 2.0f, 3.0f) == 4.0f && fmedian3(4.0f, 2.0f, 3.0f) == 3.0f);
        // integer scalars convert to float, never to double
        CHECK_TYPE(exp(1), float);
        CHECK_TYPE(sqrt(4u), float);
        CHECK_TYPE(pow(2, 3), float);
        CHECK_TYPE(pow(2.0f, 3), float);
        CHECK_TYPE(sin(1), float);
        CHECK(pow(2, 3) == 8.0f && sqrt(16u) == 4.0f);
        CHECK_TYPE(fma(1.0f, 2.0f, (half)3.0f), float);
        CHECK_TYPE(max(1.0f, (half)2.0f), float);
        CHECK_TYPE(max((half)1.0f, (half)2.0f), half);
        CHECK_TYPE(max(float4(1), 2.0f), float4);
        CHECK_TYPE(max(half4((half)1.0f), (half)2.0f), half4);
        CHECK_TYPE(clamp(float2(1), 0.0f, 1.0f), float2);
        // bfloat
        CHECK(exp((bfloat)0.0f) == (bfloat)1.0f);
        CHECK_TYPE(sqrt((bfloat)4.0f), bfloat);
        CHECK((float)sqrt((bfloat)4.0f) == 2.0f);
        CHECK_TYPE(exp(bfloat2((bfloat)0.0f)), bfloat2);
        // precise:: and fast:: reach the same functions
        CHECK(fast::exp(1.0f) == exp(1.0f) && precise::exp(1.0f) == exp(1.0f));
        CHECK_IS(fast::normalize(float2(3, 4)), 0.6f, 0.8f);
    }

    // half results are rounded once to half per function call, not per internal step
    {
        half h = (half)0.1f;
        half r = exp(h);
        CHECK(mt::same<half>(r, (half)std::exp((float)h)));
        half4 hv = half4((half)0.3f);
        CHECK(mt::same<half>(sin(hv).z, (half)std::sin((float)(half)0.3f)));
        // half precision shows in the value: sin(0.3h) is not the float answer
        CHECK((float)sin(hv).x != std::sin(0.3f));
    }
    return mt::finish(argv[0]);
}
