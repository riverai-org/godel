#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void fannkuch_10(size_t *restrict perm, size_t *restrict perm1,
                        size_t *restrict count, int64_t *restrict out_ck, size_t *restrict out_mf) {
  for (size_t i = 0; i < 10; i++) {
    perm1[i] = i;
    count[i] = i + 1;
  }
  int64_t checksum = 0;
  size_t max_flips = 0;
  for (size_t perm_idx = 0; perm_idx < 3628800; perm_idx++) {
    size_t k = perm1[0];
    if (k != 0) {
      for (size_t i = 0; i < 10; i++) {
        perm[i] = perm1[i];
      }
      size_t flips = 0;
      while (k != 0 && k < 10 && flips < 64) {
        size_t lo = 0;
        size_t hi = k;
        while (lo < hi) {
          size_t tmp = perm[lo];
          perm[lo] = perm[hi];
          perm[hi] = tmp;
          lo++;
          hi--;
        }
        flips++;
        k = perm[0];
      }
      if (flips > max_flips) max_flips = flips;
      if ((perm_idx & 1) == 0) {
        checksum += (int64_t)flips;
      } else {
        checksum -= (int64_t)flips;
      }
    }
    size_t r = 1;
    bool advanced = false;
    while (r < 10 && !advanced) {
      size_t p0 = perm1[0];
      for (size_t j = 0; j < r; j++) {
        perm1[j] = perm1[j + 1];
      }
      perm1[r] = p0;
      if (count[r] > 1) {
        count[r]--;
        advanced = true;
      } else {
        count[r] = r + 1;
        r++;
      }
    }
  }
  *out_ck = checksum;
  *out_mf = max_flips;
}

int main(void) {
  size_t perm[10], perm1[10], count[10];
  int64_t ck = 0;
  size_t mf = 0;
  uint64_t t0 = clock_ns();
  fannkuch_10(perm, perm1, count, &ck, &mf);
  uint64_t t1 = clock_ns();
  uint64_t checksum = (uint64_t)ck * 1000ULL + (uint64_t)mf;
  printf("RESULT b0002_fannkuch_redux checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
