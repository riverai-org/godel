#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_MONITORS = 256, WIN_LEN = 64, WIN_MASK = 63, N_EVENTS = 524288 };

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

static inline uint64_t isqrt_u64(uint64_t n) {
  if (n < 2ULL) return n;
  uint64_t x = n;
  uint64_t y = (x + 1ULL) >> 1;
  for (size_t it = 0; it < 32 && y < x; it++) {
    x = y;
    y = (x + n / x) >> 1;
  }
  return x;
}

static inline uint64_t compute_phi_milli(uint64_t dt, uint64_t mean, uint64_t stddev) {
  if (dt <= mean) return 0ULL;
  uint64_t s = (stddev < 16ULL) ? 16ULL : stddev;
  uint64_t z = ((dt - mean) << 8) / s;
  if (z > 4096ULL) z = 4096ULL;
  uint64_t z2 = (z * z) >> 8;
  uint64_t inner = 409ULL + ((18ULL * z2) >> 8);
  uint64_t y = (z * inner) >> 8;
  uint64_t linear_milli = (y * 1696ULL) / 1000ULL;
  uint64_t corr_milli = (301ULL * 128ULL) / (128ULL + y);
  return linear_milli + corr_milli;
}

typedef struct {
  uint32_t samples[N_MONITORS * WIN_LEN];
  uint8_t head[N_MONITORS];
  uint8_t count[N_MONITORS];
  uint64_t sum[N_MONITORS];
  uint64_t sum_sq[N_MONITORS];
  uint64_t last_hb[N_MONITORS];
  uint64_t suspects[N_MONITORS];
  uint64_t threshold_milli;
} PhiBank;

static inline void record_heartbeat(PhiBank *restrict b, size_t node, uint64_t ts) {
  uint64_t prev = b->last_hb[node];
  if (prev == 0ULL) { b->last_hb[node] = ts; return; }
  if (ts <= prev) return;
  b->last_hb[node] = ts;
  uint32_t dt = (uint32_t)(ts - prev);
  uint64_t dt64 = (uint64_t)dt;
  size_t h = b->head[node];
  size_t base = node * WIN_LEN;
  size_t cnt = b->count[node];
  if (cnt == WIN_LEN) {
    uint64_t old = b->samples[base + h];
    b->sum[node] -= old;
    b->sum_sq[node] -= old * old;
  } else {
    b->count[node] = (uint8_t)(cnt + 1);
  }
  b->samples[base + h] = dt;
  b->sum[node] += dt64;
  b->sum_sq[node] += dt64 * dt64;
  b->head[node] = (uint8_t)((h + 1) & WIN_MASK);
}

static inline uint64_t query_phi(PhiBank *restrict b, size_t node, uint64_t now) {
  uint64_t cnt = b->count[node];
  if (cnt < 4ULL || now <= b->last_hb[node]) return 0ULL;
  uint64_t mean = b->sum[node] / cnt;
  uint64_t mean_sq = b->sum_sq[node] / cnt;
  uint64_t m2 = mean * mean;
  uint64_t var_val = (mean_sq > m2) ? (mean_sq - m2) : 0ULL;
  uint64_t stddev = isqrt_u64(var_val);
  uint64_t phi = compute_phi_milli(now - b->last_hb[node], mean, stddev);
  if (phi >= b->threshold_milli) b->suspects[node]++;
  return phi;
}

int main(void) {
  PhiBank *bank = (PhiBank *)calloc(1, sizeof(PhiBank));
  bank->threshold_milli = 8000ULL;
  uint64_t rng = 0x71500715f00d0715ULL;

  uint64_t t0 = clock_ns();
  uint64_t now = 10000ULL, total_phi = 0;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < 32; step++) {
    now += 1000ULL;
    for (size_t n = 0; n < N_MONITORS; n++) {
      rng = splitmix64(rng);
      record_heartbeat(bank, n, now + (rng & 127ULL));
    }
  }
  for (size_t i = 0; i < N_EVENTS; i++) {
    rng = splitmix64(rng);
    now += 8ULL + (rng & 31ULL);
    size_t node = (size_t)(rng >> 8) & (N_MONITORS - 1);
    if (((rng >> 16) & 3ULL) != 0ULL) {
      if ((node & 15) != ((i >> 14) & 15)) {
        record_heartbeat(bank, node, now);
      }
    } else {
      uint64_t phi = query_phi(bank, node, now);
      total_phi += phi;
      checksum = (checksum ^ (phi + ((uint64_t)node << 16))) * 0x100000001b3ULL;
    }
  }
  for (size_t n = 0; n < N_MONITORS; n++) {
    checksum = (checksum ^ (bank->suspects[n] * ((uint64_t)n + 1ULL))) * 0x100000001b3ULL;
  }
  checksum ^= total_phi;
  uint64_t t1 = clock_ns();

  printf("RESULT b0356_phi_accrual_detector checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(bank);
  return 0;
}
