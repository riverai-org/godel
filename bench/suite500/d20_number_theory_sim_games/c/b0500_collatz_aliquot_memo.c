#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 Domain 20 (`b0500_collatz_aliquot_memo`): Memoized Collatz
   stopping-time & peak-excursion table (`N = 1,000,000`) paired with a
   proper-divisor-sum `s(n)` sieve and Brent aliquot cycle detector. */

enum { COLLATZ_N = 1000000, ALIQUOT_N = 350000 };

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static uint64_t run_collatz_memo(void) {
  uint16_t *memo = calloc(COLLATZ_N + 1, sizeof(uint16_t));
  uint64_t path_v[512];
  uint16_t path_s[512];
  uint64_t sum_steps = 0, max_steps = 0, max_n = 1, max_peak = 1;

  for (size_t n0 = 2; n0 <= COLLATZ_N; n0++) {
    if (memo[n0] != 0) {
      sum_steps += memo[n0];
      continue;
    }
    uint64_t x = (uint64_t)n0;
    uint16_t steps = 0;
    size_t plen = 0;
    for (int it = 0; it < 1024; it++) {
      if (x <= COLLATZ_N && (x == 1 || memo[x] != 0)) {
        steps = (uint16_t)(steps + memo[x]);
        break;
      }
      if (plen < 512) {
        path_v[plen] = x;
        path_s[plen] = steps;
        plen++;
      }
      if ((x & 1ULL) == 0ULL) {
        unsigned tz = (unsigned)__builtin_ctzll(x);
        x >>= tz;
        steps = (uint16_t)(steps + tz);
      } else {
        x = x * 3ULL + 1ULL;
        if (x > max_peak) max_peak = x;
        unsigned tz = (unsigned)__builtin_ctzll(x);
        x >>= tz;
        steps = (uint16_t)(steps + 1U + tz);
      }
    }
    for (size_t i = 0; i < plen; i++) {
      if (path_v[i] <= COLLATZ_N) memo[path_v[i]] = (uint16_t)(steps - path_s[i]);
    }
    sum_steps += steps;
    if (steps > max_steps) {
      max_steps = steps;
      max_n = (uint64_t)n0;
    }
  }
  free(memo);
  return fnv_mix(fnv_mix(fnv_mix(fnv_mix(FNV_OFFSET, sum_steps), max_steps), max_n), max_peak);
}

static uint64_t run_aliquot_cycles(void) {
  uint32_t *s = calloc(ALIQUOT_N + 1, sizeof(uint32_t));
  for (size_t d = 1; d <= (ALIQUOT_N >> 1); d++) {
    uint32_t du = (uint32_t)d;
    for (size_t m = d + d; m <= ALIQUOT_N; m += d) s[m] += du;
  }

  uint64_t perfect = 0, amicable = 0, sociable = 0, term_steps = 0, escaped = 0;
  for (size_t start = 2; start <= 60000; start++) {
    size_t power = 1, lam = 1, tort = start, hare = s[start], steps = 0;
    bool bounded = true;
    for (int it = 0; it < 80; it++) {
      if (hare == 0 || hare == tort) break;
      if (hare > ALIQUOT_N) { bounded = false; break; }
      if (power == lam) { tort = hare; power <<= 1; lam = 0; }
      hare = s[hare];
      lam++;
      steps++;
    }
    if (!bounded) escaped++;
    else if (hare == 0) term_steps += (uint64_t)steps;
    else if (hare == tort) {
      if (lam == 1 && tort == start) perfect++;
      else if (lam == 2 && s[start] <= ALIQUOT_N && s[s[start]] == start) amicable++;
      else if (lam >= 3) sociable++;
    }
  }
  free(s);
  uint64_t h = fnv_mix(FNV_OFFSET, perfect);
  h = fnv_mix(h, amicable);
  h = fnv_mix(h, sociable);
  h = fnv_mix(h, term_steps);
  return fnv_mix(h, escaped);
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t h1 = run_collatz_memo();
  uint64_t h2 = run_aliquot_cycles();
  uint64_t checksum = fnv_mix(h1, h2);
  uint64_t t1 = clock_ns();
  printf("RESULT b0500_collatz_aliquot_memo checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
