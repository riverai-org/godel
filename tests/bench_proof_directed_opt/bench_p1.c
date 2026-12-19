#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

__attribute__((noinline))
uint64_t pow2_mod_div_kernel(const uint64_t *keys, size_t n, uint64_t cap) {
  uint64_t acc = 0;
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; i++) {
    h = h + keys[i];
    uint64_t slot = h % cap;
    uint64_t grp = h / cap;
    h = slot ^ grp;
    acc += h;
  }
  return acc;
}

__attribute__((noinline))
uint64_t mod_add_prime_chain(const uint64_t *xs, size_t n, uint64_t p) {
  uint64_t acc = 0;
  for (size_t i = 0; i < n; i++) {
    uint64_t x = xs[i] & 65535ULL;
    acc = (acc + x) % p;
  }
  return acc;
}

__attribute__((noinline))
uint64_t ring_inc_sum(const uint64_t *ring, size_t cap, size_t start_idx, size_t steps) {
  size_t idx = start_idx;
  uint64_t acc = 0;
  for (size_t t = 0; t < steps; t++) {
    acc += ring[idx];
    idx = (idx + 1) % cap;
  }
  return acc;
}

__attribute__((noinline))
uint64_t lut_gather_u16(const uint64_t *lut, const uint16_t *toks, size_t n) {
  uint64_t acc = 0;
  for (size_t i = 0; i < n; i++) {
    size_t k = (size_t)toks[i];
    acc += lut[k];
  }
  return acc;
}

__attribute__((noinline))
uint32_t dot_u32_exact16(const uint32_t *a, const uint32_t *b, size_t n) {
  uint32_t acc = 0;
  for (size_t i = 0; i < n; i++) {
    acc += a[i] * b[i];
  }
  return acc;
}

int main(int argc, char **argv) {
  (void)argv;
  size_t dyn_z = (argc > 999999) ? 1 : 0;
  size_t n_keys = 65536;
  uint64_t *keys = (uint64_t *)malloc(n_keys * sizeof(uint64_t));
  for (size_t i = 0; i < n_keys; i++) {
    keys[i] = ((uint64_t)i * 2654435761ULL) + 17ULL;
  }
  uint64_t cap_pow2 = (dyn_z == 0) ? 4096ULL : 8192ULL;
  uint64_t p_prime = (dyn_z == 0) ? 1000000007ULL : 1000000009ULL;
  size_t ring_cap = (dyn_z == 0) ? 4093 : 4099;
  size_t ring_start = (dyn_z == 0) ? 137 : 251;
  uint64_t *lut = (uint64_t *)malloc(65536 * sizeof(uint64_t));
  for (size_t i = 0; i < 65536; i++) {
    lut[i] = ((uint64_t)i * 6364136223846793005ULL) + 1442695040888963407ULL;
  }
  uint16_t *toks = (uint16_t *)malloc(n_keys * sizeof(uint16_t));
  for (size_t i = 0; i < n_keys; i++) {
    toks[i] = (uint16_t)(((uint64_t)i * 2654435761ULL) & 65535ULL);
  }
  size_t n_vec = (dyn_z == 0) ? 64 : 128;
  uint32_t *va = (uint32_t *)malloc(512 * sizeof(uint32_t));
  uint32_t *vb = (uint32_t *)malloc(512 * sizeof(uint32_t));
  for (size_t i = 0; i < 512; i++) {
    va[i] = ((uint32_t)i * 37U) + 3U;
    vb[i] = ((uint32_t)i * 91U) + 7U;
  }

  size_t reps1 = 600;
  uint64_t t0 = now_ms();
  uint64_t s1 = 0;
  for (size_t r = 0; r < reps1; r++) {
    asm volatile("" : "+r"(cap_pow2), "+r"(n_keys) : : "memory");
    s1 += pow2_mod_div_kernel(keys, n_keys, cap_pow2);
  }
  uint64_t t1 = now_ms();

  size_t reps2 = 600;
  uint64_t t2 = now_ms();
  uint64_t s2 = 0;
  for (size_t r = 0; r < reps2; r++) {
    asm volatile("" : "+r"(p_prime), "+r"(n_keys) : : "memory");
    s2 += mod_add_prime_chain(keys, n_keys, p_prime);
  }
  uint64_t t3 = now_ms();

  size_t reps3 = 600;
  uint64_t t4 = now_ms();
  uint64_t s3 = 0;
  for (size_t r = 0; r < reps3; r++) {
    asm volatile("" : "+r"(ring_cap), "+r"(ring_start), "+r"(n_keys) : : "memory");
    s3 += ring_inc_sum(keys, ring_cap, ring_start, n_keys);
  }
  uint64_t t5 = now_ms();

  size_t reps4 = 1000;
  uint64_t t6 = now_ms();
  uint64_t s4 = 0;
  for (size_t r = 0; r < reps4; r++) {
    asm volatile("" : "+r"(n_keys) : : "memory");
    s4 += lut_gather_u16(lut, toks, n_keys);
  }
  uint64_t t7 = now_ms();

  size_t reps5 = 3000000;
  uint64_t t8 = now_ms();
  uint32_t s5 = 0;
  for (size_t r = 0; r < reps5; r++) {
    asm volatile("" : "+r"(n_vec) : : "memory");
    s5 += dot_u32_exact16(va, vb, n_vec);
  }
  uint64_t t9 = now_ms();

  printf("pow2_mod_div %llu %llu\n", (unsigned long long)s1, (unsigned long long)(t1 - t0));
  printf("mod_add_prime %llu %llu\n", (unsigned long long)s2, (unsigned long long)(t3 - t2));
  printf("ring_inc_sum %llu %llu\n", (unsigned long long)s3, (unsigned long long)(t5 - t4));
  printf("lut_gather_u16 %llu %llu\n", (unsigned long long)s4, (unsigned long long)(t7 - t6));
  printf("dot_u32_exact16 %u %llu\n", s5, (unsigned long long)(t9 - t8));

  free(keys); free(lut); free(toks); free(va); free(vb);
  return 0;
}
