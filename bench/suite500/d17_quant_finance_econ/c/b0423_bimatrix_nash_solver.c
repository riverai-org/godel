#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { M = 24, ROUNDS = 1600, GAMES = 40 };
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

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

static inline uint64_t quantize_e5(double v) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v * 100000.0 + f64_of_bits(mb);
  return f64_to_bits(sh) - mb;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double u01(uint64_t r) {
  return (double)(int64_t)((r >> 16) & 0x3fffffffULL) * 9.313225746154785e-10;
}

typedef struct {
  double val_row, val_col, nash_gap;
  size_t supp_row;
} NashOut;

static NashOut solve_game(uint64_t seed, double blend) {
  double pay_a[M * M], pay_b[M * M], x[M], y[M], ev_row[M], ev_col[M];
  uint64_t rng = seed;
  for (size_t i = 0; i < M; i++) {
    for (size_t j = 0; j < M; j++) {
      rng = splitmix64(rng);
      double u_zs = (u01(rng) - 0.5) * 2.0;
      rng = splitmix64(rng);
      double u_co = (u01(rng) - 0.5) * 1.5;
      pay_a[i * M + j] = u_zs + blend * u_co;
      pay_b[i * M + j] = -u_zs + blend * u_co;
    }
  }
  double init = 1.0 / (double)M;
  for (size_t i = 0; i < M; i++) {
    x[i] = init;
    y[i] = init;
  }
  for (size_t i = 0; i < M; i++) {
    double sr = 0.0, sc = 0.0;
    for (size_t k = 0; k < M; k++) {
      sr += pay_a[i * M + k] * y[k];
      sc += x[k] * pay_b[k * M + i];
    }
    ev_row[i] = sr;
    ev_col[i] = sc;
  }
  for (size_t t = 1; t <= ROUNDS; t++) {
    double eta = 1.0 / (double)(t + 4);
    double keep = 1.0 - eta;
    size_t br_r = 0;
    double best_r = ev_row[0];
    for (size_t i = 1; i < M; i++) {
      if (ev_row[i] > best_r) {
        best_r = ev_row[i];
        br_r = i;
      }
    }
    for (size_t i = 0; i < M; i++) x[i] *= keep;
    x[br_r] += eta;
    const double *row_b = &pay_b[br_r * M];
    for (size_t j = 0; j < M; j++) ev_col[j] = ev_col[j] * keep + eta * row_b[j];

    size_t br_c = 0;
    double best_c = ev_col[0];
    for (size_t j = 1; j < M; j++) {
      if (ev_col[j] > best_c) {
        best_c = ev_col[j];
        br_c = j;
      }
    }
    for (size_t j = 0; j < M; j++) y[j] *= keep;
    y[br_c] += eta;
    for (size_t i = 0; i < M; i++) ev_row[i] = ev_row[i] * keep + eta * pay_a[i * M + br_c];
  }
  double val_row = 0.0, val_col = 0.0, max_row = -1e18, max_col = -1e18;
  size_t supp = 0;
  for (size_t i = 0; i < M; i++) {
    val_row += x[i] * ev_row[i];
    val_col += y[i] * ev_col[i];
    if (ev_row[i] > max_row) max_row = ev_row[i];
    if (ev_col[i] > max_col) max_col = ev_col[i];
    if (x[i] > 0.01) supp++;
  }
  return (NashOut){val_row, val_col, (max_row - val_row) + (max_col - val_col), supp};
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t g = 0; g < GAMES; g++) {
    double blend = (double)(g & 7) * 0.12;
    NashOut out = solve_game(0x8454a54000000001ULL + (uint64_t)g * 0x9e3779b97f4a7c15ULL, blend);
    h = fnv_u64(h, quantize_e5(out.val_row * 100.0));
    h = fnv_u64(h, quantize_e5(out.val_col * 100.0));
    h = fnv_u64(h, quantize_e5(out.nash_gap * 100.0));
    h = fnv_u64(h, (uint64_t)out.supp_row);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0423_bimatrix_nash_solver checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
