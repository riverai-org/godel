#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { SEQ_LEN = 300000, SWITCH_OUT = -4605, SWITCH_IN = -5300, STAY_PLUS = -10, STAY_MINUS = -5 };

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

static const int32_t PLUS_TBL[16] = {
    -1715, -1295, -853, -2120,
    -1766, -999, -1295, -1671,
    -1826, -1082, -981, -2079,
    -2538, -1036, -957, -1704,
};

static const int32_t MINUS_TBL[16] = {
    -1204, -1585, -1255, -1561,
    -1133, -1211, -2551, -1197,
    -1394, -1402, -1211, -1570,
    -1732, -1431, -1231, -1231,
};

static uint8_t *gen_chromosome(size_t len, uint64_t seed) {
  uint8_t *seq = (uint8_t *)malloc(len);
  uint64_t rng = seed;
  int in_island = 0;
  size_t seg_rem = 1200;
  uint8_t prev = 0;
  for (size_t i = 0; i < len; i++) {
    if (seg_rem == 0) {
      rng = splitmix64(rng);
      in_island = !in_island;
      seg_rem = in_island ? (220 + (size_t)(rng % 480ULL)) : (1100 + (size_t)(rng % 2400ULL));
    }
    seg_rem--;
    rng = splitmix64(rng);
    size_t r = (size_t)(rng & 15ULL);
    uint8_t b;
    if (in_island) {
      if (prev == 1 && r < 6) b = 2;
      else if (r < 3) b = 0;
      else if (r < 8) b = 1;
      else if (r < 13) b = 2;
      else b = 3;
    } else {
      if (prev == 1 && r < 1) b = 2;
      else if (r < 5) b = 0;
      else if (r < 8) b = 1;
      else if (r < 11) b = 2;
      else b = 3;
    }
    seq[i] = b;
    prev = b;
  }
  return seq;
}

static void viterbi_cpg(const uint8_t *restrict seq, size_t n,
                        uint8_t *restrict back, uint8_t *restrict states,
                        uint64_t *out_meta, uint64_t *out_sh, int32_t *out_sc) {
  int32_t vp = -1386, vm = -1386;
  back[0] = 0;
  for (size_t i = 1; i < n; i++) {
    size_t di = ((size_t)seq[i - 1] << 2) | (size_t)seq[i];
    int32_t ep = PLUS_TBL[di], em = MINUS_TBL[di];

    int32_t pp = vp + STAY_PLUS, mp = vm + SWITCH_IN;
    uint8_t bp = 0;
    int32_t next_vp = pp >= mp ? (pp + ep) : (bp = 1, mp + ep);

    int32_t mm = vm + STAY_MINUS, pm = vp + SWITCH_OUT;
    uint8_t bm = 2;
    int32_t next_vm = mm >= pm ? (mm + em) : (bm = 0, pm + em);

    vp = next_vp;
    vm = next_vm;
    back[i] = (uint8_t)(bp | bm);
  }
  int32_t best_sc = vp >= vm ? vp : vm;
  uint8_t st = vp >= vm ? 0 : 1;
  states[n - 1] = st;
  for (size_t i = n - 1; i > 0; i--) {
    uint8_t bits = back[i];
    st = st == 0 ? (bits & 1u) : ((bits >> 1) & 1u);
    states[i - 1] = st;
  }

  uint64_t n_islands = 0, total_bp = 0, span_hash = 0xcbf29ce484222325ULL;
  int in_isl = 0;
  size_t isl_start = 0;
  for (size_t idx = 0; idx < n; idx++) {
    if (states[idx] == 0) {
      total_bp++;
      if (!in_isl) {
        in_isl = 1;
        isl_start = idx;
      }
    } else if (in_isl) {
      in_isl = 0;
      size_t slen = idx - isl_start;
      if (slen >= 100) {
        n_islands++;
        span_hash = (span_hash ^ (uint64_t)isl_start ^ ((uint64_t)slen << 20)) * 0x100000001b3ULL;
      }
    }
  }
  *out_meta = n_islands ^ (total_bp << 24);
  *out_sh = span_hash;
  *out_sc = best_sc;
}

int main(void) {
  uint8_t *seq = gen_chromosome(SEQ_LEN, 0x0573c001ULL);
  uint8_t *back = (uint8_t *)malloc(SEQ_LEN);
  uint8_t *states = (uint8_t *)malloc(SEQ_LEN);

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 8; rep++) {
    uint64_t meta = 0, sh = 0;
    int32_t sc = 0;
    viterbi_cpg(seq, SEQ_LEN, back, states, &meta, &sh, &sc);
    checksum = (checksum ^ meta ^ sh ^ (uint64_t)(int64_t)sc) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0281_cpg_island_viterbi checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(seq);
  free(back);
  free(states);
  return 0;
}
