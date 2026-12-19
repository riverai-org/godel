#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_D = 300, V_STRIDE = 601 };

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static uint64_t myers_compute(int32_t *restrict trace, int32_t *restrict v,
                              const uint32_t *restrict a, size_t alen,
                              const uint32_t *restrict b, size_t blen) {
  int32_t n = (int32_t)alen, m = (int32_t)blen, off = MAX_D;
  size_t found_d = MAX_D;
  v[off + 1] = 0;
  for (size_t d = 0; d <= MAX_D; d++) {
    int32_t di = (int32_t)d;
    size_t row_base = d * V_STRIDE;
    for (int32_t k = -di; k <= di; k += 2) {
      size_t ki = (size_t)(k + off);
      int32_t x = (k == -di || (k != di && v[ki - 1] < v[ki + 1])) ? v[ki + 1] : (v[ki - 1] + 1);
      int32_t y = x - k;
      while (x < n && y < m && a[x] == b[y]) { x++; y++; }
      v[ki] = x;
      trace[row_base + ki] = x;
      if (x >= n && y >= m) { found_d = d; goto done; }
    }
  }
done:;
  int32_t x = n, y = m;
  size_t d = found_d;
  uint64_t script_h = fnv_mix(0xcbf29ce484222325ULL, found_d);
  uint64_t ins_cnt = 0, del_cnt = 0;
  while (d > 0) {
    int32_t di = (int32_t)d;
    size_t prev_base = (d - 1) * V_STRIDE;
    int32_t k = x - y;
    size_t ki = (size_t)(k + off);
    int32_t prev_k = (k == -di || (k != di && trace[prev_base + ki - 1] < trace[prev_base + ki + 1]))
                   ? (k + 1) : (k - 1);
    int32_t prev_x = trace[prev_base + (size_t)(prev_k + off)];
    int32_t prev_y = prev_x - prev_k;
    while (x > prev_x && y > prev_y) { x--; y--; }
    if (x == prev_x) { ins_cnt++; script_h = fnv_mix(script_h, 0x10000ULL | (uint64_t)(int64_t)y); }
    else { del_cnt++; script_h = fnv_mix(script_h, 0x20000ULL | (uint64_t)(int64_t)x); }
    x = prev_x; y = prev_y; d--;
  }
  return fnv_mix(script_h, (ins_cnt << 16) | del_cnt);
}

int main(void) {
  const size_t n_lines = 600;
  uint32_t *a = (uint32_t *)malloc(n_lines * sizeof(uint32_t));
  uint32_t *b = (uint32_t *)malloc((n_lines + 128) * sizeof(uint32_t));
  int32_t *trace = (int32_t *)calloc((MAX_D + 1) * V_STRIDE, sizeof(int32_t));
  int32_t *v = (int32_t *)calloc(V_STRIDE, sizeof(int32_t));
  uint64_t rng = 0x2330a3e45d1ff001ULL;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 550; r++) {
    for (size_t i = 0; i < n_lines; i++) { rng = splitmix64(rng); a[i] = (uint32_t)(rng & 0x7ffULL); }
    size_t blen = 0;
    for (size_t i = 0; i < n_lines; i++) {
      rng = splitmix64(rng);
      uint64_t act = rng % 20ULL;
      if (act == 0) {}
      else if (act == 1) { b[blen++] = (uint32_t)((rng >> 8) & 0x7ffULL); b[blen++] = a[i]; }
      else if (act == 2) { b[blen++] = (uint32_t)((rng >> 8) & 0x7ffULL); }
      else { b[blen++] = a[i]; }
    }
    checksum = fnv_mix(checksum, myers_compute(trace, v, a, n_lines, b, blen) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0117_myers_line_diff checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(a); free(b); free(trace); free(v);
  return 0;
}
