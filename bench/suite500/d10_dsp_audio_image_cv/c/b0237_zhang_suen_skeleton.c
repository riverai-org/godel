#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { W = 256, H = 256, FRAMES = 6 };
static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static size_t zs_subiter(uint8_t *restrict img, uint8_t *restrict mark, size_t w, size_t h,
                         size_t step) {
  size_t removed = 0;
  for (size_t y = 1; y + 1U < h; y++) {
    const uint8_t *restrict rm1 = &img[(y - 1U) * w];
    const uint8_t *restrict r0 = &img[y * w];
    const uint8_t *restrict rp1 = &img[(y + 1U) * w];
    uint8_t *restrict mr = &mark[y * w];
    for (size_t x = 1; x + 1U < w; x++) {
      mr[x] = 0;
      if (!r0[x]) continue;
      uint8_t p2 = rm1[x], p3 = rm1[x + 1U], p4 = r0[x + 1U], p5 = rp1[x + 1U];
      uint8_t p6 = rp1[x], p7 = rp1[x - 1U], p8 = r0[x - 1U], p9 = rm1[x - 1U];
      unsigned b = (unsigned)(p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9);
      if (b < 2 || b > 6) continue;
      unsigned a = (p2 == 0 && p3 == 1) + (p3 == 0 && p4 == 1) + (p4 == 0 && p5 == 1) +
                   (p5 == 0 && p6 == 1) + (p6 == 0 && p7 == 1) + (p7 == 0 && p8 == 1) +
                   (p8 == 0 && p9 == 1) + (p9 == 0 && p2 == 1);
      if (a != 1) continue;
      bool ok = (step == 0) ? ((p2 * p4 * p6) == 0 && (p4 * p6 * p8) == 0)
                            : ((p2 * p4 * p8) == 0 && (p2 * p6 * p8) == 0);
      if (ok) {
        mr[x] = 1;
        removed++;
      }
    }
  }
  if (removed > 0) {
    for (size_t y = 1; y + 1U < h; y++) {
      uint8_t *restrict r0 = &img[y * w];
      const uint8_t *restrict mr = &mark[y * w];
      for (size_t x = 1; x + 1U < w; x++)
        if (mr[x]) r0[x] = 0;
    }
  }
  return removed;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint8_t *img = (uint8_t *)malloc(W * H);
  uint8_t *mark = (uint8_t *)calloc(W * H, 1);
  uint64_t h = FNV_OFFSET;
  for (size_t f = 0; f < FRAMES; f++) {
    size_t off = f * 3U;
    for (size_t y = 0; y < H; y++) {
      for (size_t x = 0; x < W; x++) {
        if (x < 4 || y < 4 || x + 4U >= W || y + 4U >= H) {
          img[y * W + x] = 0;
        } else {
          bool hb = ((y + off) % 44U) >= 14 && ((y + off) % 44U) < 26;
          bool vb = ((x + off) % 44U) >= 14 && ((x + off) % 44U) < 26;
          int64_t dx = (int64_t)x - 128, dy = (int64_t)y - 128, r2 = dx * dx + dy * dy;
          img[y * W + x] = (hb || vb || (r2 >= 2500 && r2 <= 4900)) ? 1 : 0;
        }
      }
    }
    size_t iters = 0;
    for (size_t it = 0; it < 40; it++) {
      size_t r1 = zs_subiter(img, mark, W, H, 0);
      size_t r2 = zs_subiter(img, mark, W, H, 1);
      iters++;
      if (r1 == 0 && r2 == 0) break;
    }
    uint64_t kept = 0, sh = FNV_OFFSET;
    for (size_t i = 0; i < W * H; i++) {
      if (img[i]) {
        kept++;
        sh = (sh ^ (uint64_t)i) * FNV_PRIME;
      }
    }
    h = (h ^ (uint64_t)iters ^ kept ^ sh) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0237_zhang_suen_skeleton checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(img);
  free(mark);
  return 0;
}
