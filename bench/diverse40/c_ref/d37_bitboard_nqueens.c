#include <stdint.h>
#include <stdio.h>
#include <time.h>

enum { N = 14, ALL_COLS = (1U << 14) - 1U };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t nqueens_bb(uint32_t row, uint32_t cols, uint32_t d1, uint32_t d2) {
  if (row == N) return 1;
  uint64_t count = 0;
  uint32_t avail = ALL_COLS & ~(cols | d1 | d2);
  while (avail != 0) {
    uint32_t bit = avail & (0U - avail);
    avail ^= bit;
    count += nqueens_bb(row + 1, cols | bit, (d1 | bit) << 1, (d2 | bit) >> 1);
  }
  return count;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t solutions = nqueens_bb(0, 0, 0, 0);
  uint64_t t1 = clock_ns();
  printf("RESULT d37_bitboard_nqueens checksum=%llu ns=%llu\n",
         (unsigned long long)solutions, (unsigned long long)(t1 - t0));
  return 0;
}
