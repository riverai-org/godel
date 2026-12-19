#include <stdint.h>
#include <stdio.h>
#include <time.h>

enum { N = 13 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t solve_nqueens(size_t row, uint8_t *restrict col_used,
                              uint8_t *restrict diag1, uint8_t *restrict diag2) {
  if (row == N) return 1;
  uint64_t count = 0;
  for (size_t c = 0; c < N; c++) {
    size_t d1 = row + c;
    size_t d2 = row + (N - 1 - c);
    if (col_used[c] == 0 && diag1[d1] == 0 && diag2[d2] == 0) {
      col_used[c] = 1;
      diag1[d1] = 1;
      diag2[d2] = 1;
      count += solve_nqueens(row + 1, col_used, diag1, diag2);
      col_used[c] = 0;
      diag1[d1] = 0;
      diag2[d2] = 0;
    }
  }
  return count;
}

int main(void) {
  uint8_t col_used[N] = {0};
  uint8_t diag1[26] = {0};
  uint8_t diag2[26] = {0};
  uint64_t t0 = clock_ns();
  uint64_t solutions = solve_nqueens(0, col_used, diag1, diag2);
  uint64_t t1 = clock_ns();
  printf("RESULT d20_nqueens_backtrack_naive checksum=%llu ns=%llu\n",
         (unsigned long long)solutions, (unsigned long long)(t1 - t0));
  return 0;
}
