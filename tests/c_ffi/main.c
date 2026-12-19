#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Exported verified Godel functions (AAPCS64 C ABI) */
extern uint64_t verified_add_mul(uint64_t a, uint64_t b, uint64_t c);
extern int32_t verified_clamp_i32(int32_t x, int32_t lo, int32_t hi);
extern uint32_t godel_crc32c_u64(uint32_t seed, uint64_t word);
extern double f64_poly(double x, double a, double b, double c);
extern float f32_scale_add(float x, float s, float bias);
extern int32_t narrow_i8_add(int8_t a, int8_t b);
extern bool bool_xor(bool a, bool b);
extern uint64_t godel_custom_mix(uint64_t x, uint64_t y);
extern uint64_t call_c_and_combine(uint64_t a, uint64_t b, uint64_t c, uint64_t d);
extern double call_c_float_bridge(double x, double y, double z);
extern uint32_t rodata_prime_at(size_t idx);
extern uint64_t sum8_u64(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,
                         uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7);
extern double sum8_f64(double d0, double d1, double d2, double d3,
                       double d4, double d5, double d6, double d7);

/* External C functions imported by Godel via @[extern_c] ... ! FFI */
static uint64_t g_callback_calls = 0;

uint64_t c_callback(uint64_t x) {
    g_callback_calls++;
    /* Deterministic non-trivial transform */
    return (x ^ 0x5A5A5A5A5A5A5A5AULL) * 3ULL + 17ULL;
}

double c_host_fma(double a, double b, double c) {
    return a * b + c;
}

static uint32_t ref_crc32c_u64(uint32_t seed, uint64_t word) {
    uint32_t c = seed ^ 0xffffffffU;
    for (int i = 0; i < 8; i++) {
        c ^= (uint32_t)(word & 0xffU);
        word >>= 8;
        for (int b = 0; b < 8; b++) {
            c = (c >> 1) ^ ((c & 1U) ? 0x82F63B78U : 0U);
        }
    }
    return c ^ 0xffffffffU;
}

#define CHECK(cond, msg)                                                 \
    do {                                                                 \
        if (!(cond)) {                                                   \
            fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__);    \
            exit(1);                                                     \
        }                                                                \
    } while (0)

int main(void) {
    /* 1. Verified arithmetic */
    CHECK(verified_add_mul(123, 456, 789) == 123ULL * 456ULL + 789ULL,
          "verified_add_mul");
    CHECK(verified_clamp_i32(-50, -10, 20) == -10, "clamp low");
    CHECK(verified_clamp_i32(7, -10, 20) == 7, "clamp mid");
    CHECK(verified_clamp_i32(999, -10, 20) == 20, "clamp high");

    /* 2. CRC32C with internal STB_LOCAL helper */
    uint64_t test_word = 0x3837363534333231ULL; /* "12345678" */
    uint32_t got_crc = godel_crc32c_u64(0, test_word);
    uint32_t exp_crc = ref_crc32c_u64(0, test_word);
    CHECK(got_crc == exp_crc, "godel_crc32c_u64 matches reference");

    /* 3. Floating-point f64 & f32 AAPCS64 */
    double poly = f64_poly(2.5, 3.0, -4.0, 1.25);
    double exp_poly = 3.0 * 2.5 * 2.5 - 4.0 * 2.5 + 1.25;
    CHECK(fabs(poly - exp_poly) < 1e-12, "f64_poly");

    float f32r = f32_scale_add(1.5f, 4.0f, -2.25f);
    CHECK(fabsf(f32r - 3.75f) < 1e-6f, "f32_scale_add");

    /* 4. Narrow scalars & Bool */
    CHECK(narrow_i8_add(-100, -20) == -120, "narrow_i8_add negative");
    CHECK(narrow_i8_add(100, 27) == 127, "narrow_i8_add positive");
    CHECK(bool_xor(true, false) == true, "bool_xor T/F");
    CHECK(bool_xor(true, true) == false, "bool_xor T/T");

    /* 5. Custom @[export_c("godel_custom_mix")] symbol */
    uint64_t x = 0x123456789abcdef0ULL, y = 0xfedcba9876543210ULL;
    uint64_t exp_mix = ((x * 6364136223846793005ULL) + y) ^ (x >> 17);
    CHECK(godel_custom_mix(x, y) == exp_mix, "godel_custom_mix");

    /* 6. Bidirectional C -> Godel -> C @[extern_c] callback */
    uint64_t a = 11, b = 22, c = 33, d = 44;
    uint64_t got_cb = call_c_and_combine(a, b, c, d);
    uint64_t exp_cb =
        (((a + b) ^ 0x5A5A5A5A5A5A5A5AULL) * 3ULL + 17ULL) +
        (((c + d) ^ 0x5A5A5A5A5A5A5A5AULL) * 3ULL + 17ULL) +
        a * 3ULL + b * 5ULL + c * 7ULL + d * 11ULL;
    CHECK(got_cb == exp_cb, "call_c_and_combine bidirectional callback");
    CHECK(g_callback_calls == 2, "c_callback invoked exactly twice");

    /* 7. Bidirectional C -> Godel -> C float callback */
    double fb = call_c_float_bridge(2.0, 3.5, -1.25);
    double exp_fb = (2.0 * 3.5 + (-1.25)) + (3.5 * (-1.25) + 2.0) + (2.0 - 3.5) * (-1.25);
    CHECK(fabs(fb - exp_fb) < 1e-12, "call_c_float_bridge");

    /* 8. Cross-section .rodata ADRP+ADD relocations at runtime */
    const uint32_t exp_primes[8] = {2, 3, 5, 7, 11, 13, 17, 19};
    for (size_t i = 0; i < 8; i++) {
        CHECK(rodata_prime_at(i) == exp_primes[i], "rodata_prime_at");
    }

    /* 9. Full 8-register AAPCS64 integer (x0..x7) and float (d0..d7) calls */
    uint64_t s8i = sum8_u64(1, 2, 3, 4, 5, 6, 7, 8);
    CHECK(s8i == 1 + 4 + 9 + 16 + 25 + 36 + 49 + 64, "sum8_u64");
    double s8f = sum8_f64(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0);
    CHECK(fabs(s8f - 18.0) < 1e-12, "sum8_f64");

    printf("C_FFI_PASS: all 9 test groups verified (crc=0x%08x, cb_calls=%llu)\n",
           got_crc, (unsigned long long)g_callback_calls);
    return 0;
}
