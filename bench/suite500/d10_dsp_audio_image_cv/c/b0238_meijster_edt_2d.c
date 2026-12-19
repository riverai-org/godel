#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { W = 512, H = 512, FRAMES = 16 };
static const int64_t INF_D = 1000000000LL;
static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline int64_t sep_edt(int64_t i, int64_t u, int64_t gi, int64_t gu) {
  int64_t num = u * u - i * i + gu - gi;
  int64_t den = 2 * (u - i);
  return (num >= 0) ? (num / den) : ((num - den + 1) / den);
}

static void meijster_edt(const uint8_t *restrict mask, int64_t *restrict g, int64_t *restrict s,
                         int64_t *restrict t, int64_t *restrict dt2, size_t w, size_t h) {
  int64_t inf_1d = (int64_t)(w + h);
  for (size_t x = 0; x < w; x++) {
    g[x] = mask[x] ? 0 : inf_1d;
    for (size_t y = 1; y < h; y++) {
      size_t idx = y * w + x;
      if (mask[idx]) {
        g[idx] = 0;
      } else {
        int64_t prev = g[(y - 1U) * w + x];
        g[idx] = (prev < inf_1d) ? (prev + 1) : inf_1d;
      }
    }
    for (size_t rev = 1; rev < h; rev++) {
      size_t y = h - 1U - rev, idx = y * w + x;
      int64_t below = g[(y + 1U) * w + x] + 1;
      if (below < g[idx]) g[idx] = below;
    }
    for (size_t y = 0; y < h; y++) {
      int64_t v = g[y * w + x];
      g[y * w + x] = (v >= inf_1d) ? INF_D : (v * v);
    }
  }
  for (size_t y = 0; y < h; y++) {
    const int64_t *restrict gr = &g[y * w];
    int64_t *restrict dr = &dt2[y * w];
    size_t q = 0;
    s[0] = 0;
    t[0] = 0;
    for (size_t u = 1; u < w; u++) {
      int64_t ui = (int64_t)u, gu = gr[u];
      while (true) {
        int64_t sq = s[q], tq = t[q];
        int64_t lhs = (tq - sq) * (tq - sq) + gr[sq];
        int64_t rhs = (tq - ui) * (tq - ui) + gu;
        if (lhs > rhs) {
          if (q == 0) {
            s[0] = ui;
            t[0] = 0;
            break;
          }
          q--;
        } else {
          int64_t w_sep = 1 + sep_edt(sq, ui, gr[sq], gu);
          if (w_sep < (int64_t)w) {
            q++;
            s[q] = ui;
            t[q] = (w_sep < 0) ? 0 : w_sep;
          }
          break;
        }
      }
    }
    for (size_t rev = 0; rev < w; rev++) {
      size_t x = w - 1U - rev;
      int64_t xi = (int64_t)x;
      while (q > 0 && xi < t[q]) q--;
      int64_t dx = xi - s[q];
      dr[x] = dx * dx + gr[s[q]];
    }
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint8_t *mask = (uint8_t *)malloc(W * H);
  int64_t *g = (int64_t *)malloc(W * H * sizeof(int64_t));
  int64_t *dt2 = (int64_t *)malloc(W * H * sizeof(int64_t));
  int64_t s[W], t[W];
  uint64_t h = FNV_OFFSET;
  for (size_t f = 0; f < FRAMES; f++) {
    memset(mask, 0, W * H);
    uint64_t rng = 0x1122334455667788ULL ^ ((uint64_t)f * 0x9e3779b97f4a7c15ULL);
    for (size_t k = 0; k < 240; k++) {
      rng = splitmix64(rng);
      size_t x = (size_t)(rng % W);
      rng = splitmix64(rng);
      size_t y = (size_t)(rng % H);
      mask[y * W + x] = 1;
    }
    for (size_t k = 0; k < W; k++) mask[((k + f * 11U) % H) * W + k] = 1;
    meijster_edt(mask, g, s, t, dt2, W, H);
    uint64_t sum_d = 0;
    int64_t max_d = 0;
    for (size_t i = 0; i < W * H; i++) {
      sum_d += (uint64_t)dt2[i];
      if (dt2[i] > max_d) max_d = dt2[i];
    }
    h = (h ^ sum_d ^ (uint64_t)max_d) * FNV_PRIME;
    for (size_t k = 0; k < 32; k++) {
      h = (h ^ (uint64_t)dt2[(k * 7919U + f * 53U) % (W * H)]) * FNV_PRIME;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0238_meijster_edt_2d checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(mask);
  free(g);
  free(dt2);
  return 0;
}
