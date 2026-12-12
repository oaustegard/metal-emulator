// half arithmetic rounds to half after every operation (not once per expression, not
// in float), for scalars and vectors; float and half accumulation differ; the
// reference is a software round-to-nearest-even float -> half written with integers.
#include "check.h"
using namespace metal;

// float -> half bits, round to nearest even, written without any half type
static uint16_t ref_half_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFF, man = u & 0x7FFFFFu;
    if (exp == 0xFF) return (uint16_t)(sign | 0x7C00u | (man ? 0x200u | (man >> 13) : 0));  // inf / nan
    int e = (int)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);                                         // overflow
    if (e <= 0) {                                                                            // subnormal or zero
        if (e < -10) return (uint16_t)sign;
        const uint32_t m = man | 0x800000u;
        const int shift = 14 - e;                                                            // 14 .. 24
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;                                   // may carry into the exponent: correct
    return (uint16_t)(sign | h);
}
static float ref_half(float f) {
    const uint16_t b = ref_half_bits(f);
    const uint32_t sign = (b & 0x8000u) << 16;
    const uint32_t exp = (b >> 10) & 0x1F, man = b & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) u = sign;
        else {
            float v = (float)man * 0x1p-24f;
            std::memcpy(&u, &v, 4);
            u |= sign;
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (man << 13);
    } else {
        u = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

static uint32_t rng_state = 12345u;
static uint32_t rnd() { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5; return rng_state; }
static half rnd_half(float scale) { return (half)(((float)(rnd() % 20001) - 10000.0f) * scale); }

int main(int, char** argv) {
    // the software reference agrees with the hardware conversion
    {
        bool ok = true;
        for (int i = 0; i < 200000 && ok; ++i) {
            uint32_t bits = rnd();
            if (i % 3 == 0) bits = (bits & 0x807FFFFFu) | ((rnd() % 40 + 100) << 23);  // exponents near half's range
            float f;
            std::memcpy(&f, &bits, 4);
            const half h = (half)f;
            uint16_t hb;
            std::memcpy(&hb, &h, 2);
            const uint16_t rb = ref_half_bits(f);
            const bool nan = (rb & 0x7C00) == 0x7C00 && (rb & 0x3FF);
            ok = nan ? (h != h) : hb == rb;
        }
        CHECK(ok);
    }

    // scalar accumulation: stalls once the increment is below half an ulp of the sum
    {
        half acc = (half)0.0f;
        float facc = 0, racc = 0;
        for (int i = 0; i < 3000; ++i) {
            acc += (half)0.01f;
            facc += (float)(half)0.01f;
            racc = ref_half(racc + ref_half(0.01f));
        }
        CHECK((float)acc == racc);
        CHECK((float)acc == 32.0f);              // 0.01 < half an ulp (0.0156) at 32: stuck
        CHECK(facc > 29.0f && facc < 31.0f);     // the float sum keeps counting: ~30.0
        CHECK((float)acc != facc);
    }
    // vector accumulation rounds every lane after every add
    {
        half4 s((half)0.0f);
        const half4 inc((half)0.1f);
        float racc = 0;
        for (int i = 0; i < 3000; ++i) {
            s += inc;
            racc = ref_half(racc + ref_half(0.1f));
        }
        CHECK_IS(s, racc, racc, racc, racc);
        CHECK((float)s.x == 256.0f);             // 0.1 < half an ulp (0.125) at 256
        half2 t((half)0.0f);
        for (int i = 0; i < 3000; ++i) t = t + half2((half)0.1f);
        CHECK((float)t.y == 256.0f);
        // same through a swizzle destination
        half4 u((half)0.0f);
        for (int i = 0; i < 3000; ++i) u.xy += (half)0.1f;
        CHECK((float)u.x == 256.0f && (float)u.z == 0.0f);
    }

    // every operation rounds: (a * b) is rounded before the subtraction, scalar and vector
    {
        const half a = (half)(1.0f + 0x1p-10f), c = (half)(1.0f + 0x1p-9f);
        // exact a*a = 1 + 2^-9 + 2^-20; rounded to half: 1 + 2^-9. Then minus c is 0 (excess precision would leave 2^-20)
        const half r = a * a - c;
        CHECK((float)r == 0.0f);
        half4 va(a), vc(c);
        CHECK_IS(va * va - vc, 0, 0, 0, 0);
        CHECK_IS(va * a - vc, 0, 0, 0, 0);
        CHECK_IS(a * va - vc, 0, 0, 0, 0);
        // float arithmetic does keep the low bits
        CHECK((float)a * (float)a - (float)c == 0x1p-20f);
    }

    // random operations: vector and scalar results equal round(float op)
    {
        bool ok = true;
        for (int i = 0; i < 4000 && ok; ++i) {
            half4 a(rnd_half(0.01f), rnd_half(0.5f), rnd_half(0.001f), rnd_half(3.0f));
            half4 b(rnd_half(0.5f), rnd_half(0.01f), rnd_half(3.0f), rnd_half(0.001f));
            const half4 add = a + b, sub = a - b, mul = a * b, div = a / b;
            for (int k = 0; k < 4; ++k) {
                const float x = (float)a[k], y = (float)b[k];
                ok = ok && mt::same<half>(add[k], (half)ref_half(x + y)) && mt::same<half>(sub[k], (half)ref_half(x - y));
                ok = ok && mt::same<half>(mul[k], (half)ref_half(x * y)) && mt::same<half>(div[k], (half)ref_half(x / y));
                ok = ok && mt::same<half>((half)(a[k] + b[k]), add[k]) && mt::same<half>((half)(a[k] * b[k]), mul[k]);
            }
        }
        CHECK(ok);
    }

    // half scalar with a half vector stays in half; with float, float arithmetic
    {
        half4 h((half)1.0f);
        h *= (half)0.1f;
        CHECK((float)h.x == (float)(half)0.1f);
        float4 p = h * 3.0f;                       // float arithmetic: 3 * float(0.1h)
        CHECK(p.x == 3.0f * (float)(half)0.1f);
        half4 q = h * (half)3.0f;                  // half arithmetic: rounded product
        CHECK((float)q.x == ref_half(3.0f * (float)(half)0.1f));
        CHECK(p.x != (float)q.x);
    }

    // half math functions round once, at the end
    {
        const half x = (half)0.7f;
        CHECK(mt::same<half>(sin(x), (half)ref_half(std::sin((float)x))));
        const half2 hv((half)0.7f, (half)1.3f);
        CHECK(mt::same<half>(exp(hv).y, (half)ref_half(std::exp((float)(half)1.3f))));
        CHECK((float)dot(half4((half)0.1f), half4((half)0.1f)) == ref_half(4 * (float)(half)0.1f * (float)(half)0.1f));
    }
    return mt::finish(argv[0]);
}
