#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { VEC_SZ = 1024, N_BATCHES = 512, N_ROWS = 524288 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static size_t filter_gt_i64(const int64_t *restrict col, int64_t thresh, uint16_t *restrict sel) {
  size_t n = 0;
  for (size_t i = 0; i < VEC_SZ; i++) {
    if (col[i] > thresh) sel[n++] = (uint16_t)i;
  }
  return n;
}

static size_t filter_sel_between_u32(const uint32_t *restrict col, uint32_t lo, uint32_t hi,
                                     const uint16_t *restrict sel_in, size_t n_in,
                                     uint16_t *restrict sel_out) {
  size_t n = 0;
  for (size_t i = 0; i < n_in; i++) {
    uint16_t idx = sel_in[i];
    uint32_t v = col[idx];
    if (v >= lo && v <= hi) sel_out[n++] = idx;
  }
  return n;
}

static void eval_net_revenue(const int64_t *restrict price, const uint32_t *restrict qty,
                             const uint32_t *restrict disc_bp, const uint32_t *restrict tax_bp,
                             const uint16_t *restrict sel, size_t n, int64_t *restrict out_rev) {
  for (size_t i = 0; i < n; i++) {
    size_t idx = sel[i];
    int64_t gross = price[idx] * (int64_t)qty[idx];
    int64_t after_disc = (gross * (int64_t)(10000U - disc_bp[idx])) / 10000LL;
    out_rev[i] = (after_disc * (int64_t)(10000U + tax_bp[idx])) / 10000LL;
  }
}

int main(void) {
  int64_t *price = (int64_t *)malloc(N_ROWS * sizeof(int64_t));
  uint32_t *qty = (uint32_t *)malloc(N_ROWS * sizeof(uint32_t));
  uint32_t *disc_bp = (uint32_t *)malloc(N_ROWS * sizeof(uint32_t));
  uint32_t *tax_bp = (uint32_t *)malloc(N_ROWS * sizeof(uint32_t));

  uint64_t rng = 0x78eec70078eec701ULL;
  for (size_t i = 0; i < N_ROWS; i++) {
    rng = splitmix64(rng);
    price[i] = 100LL + (int64_t)(rng % 20000ULL);
    qty[i] = (uint32_t)(1ULL + ((rng >> 16) % 64ULL));
    disc_bp[i] = (uint32_t)((rng >> 24) % 1500ULL);
    tax_bp[i] = (uint32_t)((rng >> 36) % 1000ULL);
  }

  uint16_t sel1[VEC_SZ], sel2[VEC_SZ];
  int64_t rev[VEC_SZ];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 8; round++) {
    int64_t min_p = 4000LL + (int64_t)round * 500LL;
    uint32_t lo_q = 4U + (uint32_t)round;
    uint32_t hi_q = 48U - (uint32_t)round;
    uint64_t tot_cnt = 0, tot_sum = 0;
    int64_t max_all = 0;
    for (size_t b = 0; b < N_BATCHES; b++) {
      size_t off = b * VEC_SZ;
      size_t n1 = filter_gt_i64(price + off, min_p, sel1);
      size_t n2 = filter_sel_between_u32(qty + off, lo_q, hi_q, sel1, n1, sel2);
      eval_net_revenue(price + off, qty + off, disc_bp + off, tax_bp + off, sel2, n2, rev);
      tot_cnt += (uint64_t)n2;
      int64_t mx = -INT64_MAX;
      for (size_t i = 0; i < n2; i++) {
        tot_sum += (uint64_t)rev[i];
        if (rev[i] > mx) mx = rev[i];
      }
      if (n2 > 0 && mx > max_all) max_all = mx;
    }
    checksum = (checksum ^ tot_cnt ^ tot_sum ^ ((uint64_t)max_all << 7)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0042_vectorized_expr_eval checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(price); free(qty); free(disc_bp); free(tax_bp);
  return 0;
}
