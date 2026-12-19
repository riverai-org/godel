#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MROWS = 128, KCOLS = 256, NCOLS = 128, ROUNDS = 4 };
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline double f64_of_bits(uint64_t b) {
  double d;
  memcpy(&d, &b, sizeof(d));
  return d;
}

static inline uint64_t f64_to_bits(double d) {
  uint64_t b;
  memcpy(&b, &d, sizeof(b));
  return b;
}

static inline int64_t round_nearest_i64(double x) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic = f64_of_bits(magic_bits);
  double sh = x + magic;
  return (int64_t)(f64_to_bits(sh) - magic_bits);
}

static inline uint8_t clamp_u8(int64_t v) {
  if (v <= 0) return 0;
  if (v >= 255) return 255;
  return (uint8_t)v;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void init_u8(uint8_t *restrict qa, uint8_t *restrict qb, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < MROWS * KCOLS; i++) {
    rng = splitmix64(rng);
    qa[i] = (uint8_t)(rng & 255ULL);
  }
  for (size_t i = 0; i < KCOLS * NCOLS; i++) {
    rng = splitmix64(rng);
    qb[i] = (uint8_t)(rng & 255ULL);
  }
}

static void run_gemm(const uint8_t *restrict qa, const uint8_t *restrict qb,
                     uint8_t *restrict qc, int32_t *restrict row_sum, int32_t *restrict col_sum) {
  const double scale_a = 0.0153, scale_b = 0.0127, scale_c = 0.451;
  const int32_t zp_a = 121, zp_b = 132;
  const int64_t zp_c = 128;
  for (size_t i = 0; i < MROWS; i++) {
    int32_t rs = 0;
    const uint8_t *ar = qa + i * KCOLS;
    for (size_t k = 0; k < KCOLS; k++) rs += (int32_t)ar[k];
    row_sum[i] = rs;
  }
  for (size_t j = 0; j < NCOLS; j++) {
    int32_t cs = 0;
    for (size_t k = 0; k < KCOLS; k++) cs += (int32_t)qb[k * NCOLS + j];
    col_sum[j] = cs;
  }
  const double mult = scale_a * scale_b / scale_c;
  const int32_t k_zp = (int32_t)KCOLS * zp_a * zp_b;
  for (size_t i = 0; i < MROWS; i++) {
    const uint8_t *ar = qa + i * KCOLS;
    uint8_t *cr = qc + i * NCOLS;
    const int32_t r_term = k_zp - zp_b * row_sum[i];
    for (size_t j = 0; j < NCOLS; j += 4) {
      int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (size_t k = 0; k < KCOLS; k++) {
        int32_t av = (int32_t)ar[k];
        const uint8_t *br = qb + k * NCOLS + j;
        s0 += av * (int32_t)br[0];
        s1 += av * (int32_t)br[1];
        s2 += av * (int32_t)br[2];
        s3 += av * (int32_t)br[3];
      }
      int32_t acc0 = s0 + r_term - zp_a * col_sum[j];
      int32_t acc1 = s1 + r_term - zp_a * col_sum[j + 1];
      int32_t acc2 = s2 + r_term - zp_a * col_sum[j + 2];
      int32_t acc3 = s3 + r_term - zp_a * col_sum[j + 3];
      cr[j] = clamp_u8(round_nearest_i64((double)acc0 * mult) + zp_c);
      cr[j + 1] = clamp_u8(round_nearest_i64((double)acc1 * mult) + zp_c);
      cr[j + 2] = clamp_u8(round_nearest_i64((double)acc2 * mult) + zp_c);
      cr[j + 3] = clamp_u8(round_nearest_i64((double)acc3 * mult) + zp_c);
    }
  }
}

int main(void) {
  uint8_t *qa = (uint8_t *)calloc(MROWS * KCOLS, sizeof(uint8_t));
  uint8_t *qb = (uint8_t *)calloc(KCOLS * NCOLS, sizeof(uint8_t));
  uint8_t *qc = (uint8_t *)calloc(MROWS * NCOLS, sizeof(uint8_t));
  int32_t *row_sum = (int32_t *)calloc(MROWS, sizeof(int32_t));
  int32_t *col_sum = (int32_t *)calloc(NCOLS, sizeof(int32_t));
  if (!qa || !qb || !qc || !row_sum || !col_sum) return 1;

  init_u8(qa, qb, 0x6760a80000001234ULL);
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    run_gemm(qa, qb, qc, row_sum, col_sum);
    for (size_t i = 0; i < MROWS * NCOLS; i++) checksum = fnv_u64(checksum, (uint64_t)qc[i]);
    for (size_t i = 0; i < MROWS; i++) qa[i * KCOLS + r] = (uint8_t)(qa[i * KCOLS + r] + 7);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0334_uint8_affine_zp_gemm checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(qa); free(qb); free(qc); free(row_sum); free(col_sum);
  return 0;
}
