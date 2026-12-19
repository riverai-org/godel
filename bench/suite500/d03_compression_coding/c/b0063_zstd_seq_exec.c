#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { OUT_LEN = 262144, MAX_SEQS = 32768, ROUNDS = 24 };

typedef struct {
  uint32_t lit_len;
  uint32_t match_len;
  uint32_t off_code;
} Seq;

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

static void build_sequences(uint8_t *restrict lits, Seq *restrict seqs, uint64_t seed0,
                            size_t *restrict out_lp, size_t *restrict out_nseq) {
  uint64_t rng = seed0;
  size_t produced = 0, lp = 0, nseq = 0;
  const size_t init_l = 32;
  for (size_t i = 0; i < init_l; i++) {
    rng = splitmix64(rng);
    lits[i] = (uint8_t)((rng & 63ULL) + 32ULL);
  }
  lp = init_l;
  produced = init_l;
  seqs[0] = (Seq){(uint32_t)init_l, 0, 0};
  nseq = 1;

  while (produced < OUT_LEN && nseq < MAX_SEQS) {
    rng = splitmix64(rng);
    size_t rem = OUT_LEN - produced;
    if (rem <= 8) {
      size_t ll = (lp + rem <= OUT_LEN) ? rem : (OUT_LEN - lp);
      for (size_t k = 0; k < ll; k++) {
        rng = splitmix64(rng);
        lits[lp + k] = (uint8_t)(rng & 255ULL);
      }
      lp += ll;
      seqs[nseq++] = (Seq){(uint32_t)ll, 0, 0};
      produced += ll;
      break;
    }
    size_t ll = (size_t)(rng & 15ULL);
    if ((rng & 31ULL) == 0) ll = 0;
    if (ll > rem - 4) ll = rem - 4;
    if (lp + ll > OUT_LEN) ll = OUT_LEN - lp;
    for (size_t k = 0; k < ll; k++) {
      rng = splitmix64(rng);
      lits[lp + k] = (uint8_t)((rng & 63ULL) + 48ULL);
    }
    lp += ll;
    produced += ll;

    size_t avail_rem = OUT_LEN - produced;
    size_t ml = (size_t)((rng >> 8) & 31ULL) + 4;
    if (ml > avail_rem) ml = avail_rem;
    uint64_t kind = (rng >> 16) & 7ULL;
    uint32_t off_code;
    if (kind < 3) off_code = (uint32_t)(kind + 1);
    else if (kind == 3) off_code = 4;
    else if (kind == 4) off_code = 5;
    else {
      size_t max_off = (produced > 4096) ? 4096 : produced;
      uint32_t raw = (uint32_t)(((size_t)(rng >> 20) % max_off) + 1);
      off_code = raw + 3U;
    }
    seqs[nseq++] = (Seq){(uint32_t)ll, (uint32_t)ml, off_code};
    produced += ml;
  }
  *out_lp = lp;
  *out_nseq = nseq;
}

static size_t exec_sequences(const uint8_t *restrict lits, size_t lit_len_total,
                             const Seq *restrict seqs, size_t nseq, uint8_t *restrict dst) {
  size_t rep1 = 1, rep2 = 4, rep3 = 8;
  size_t lp = 0, op = 0;
  for (size_t i = 0; i < nseq; i++) {
    Seq s = seqs[i];
    size_t ll = (size_t)s.lit_len;
    for (size_t k = 0; k < ll && lp < lit_len_total && op < OUT_LEN; k++) {
      dst[op++] = lits[lp++];
    }
    size_t ml = (size_t)s.match_len;
    if (ml == 0 || s.off_code == 0) continue;
    size_t offset;
    if (s.off_code > 3) {
      offset = (size_t)(s.off_code - 3U);
      rep3 = rep2;
      rep2 = rep1;
      rep1 = offset;
    } else {
      uint32_t rcode = (ll == 0) ? (s.off_code + 1U) : s.off_code;
      if (rcode == 1) {
        offset = rep1;
      } else if (rcode == 2) {
        offset = rep2;
        rep2 = rep1;
        rep1 = offset;
      } else if (rcode == 3) {
        offset = rep3;
        rep3 = rep2;
        rep2 = rep1;
        rep1 = offset;
      } else {
        offset = (rep1 > 1) ? (rep1 - 1) : 1;
        rep3 = rep2;
        rep2 = rep1;
        rep1 = offset;
      }
    }
    if (offset == 0 || offset > op) offset = (op > 0) ? 1 : 0;
    if (offset == 1 && op > 0) {
      uint8_t b = dst[op - 1];
      size_t n = (op + ml <= OUT_LEN) ? ml : (OUT_LEN - op);
      memset(dst + op, b, n);
      op += n;
    } else if (offset > 0) {
      for (size_t k = 0; k < ml && op < OUT_LEN; k++) {
        dst[op] = dst[op - offset];
        op++;
      }
    }
  }
  return op;
}

int main(void) {
  uint8_t *lits = (uint8_t *)malloc(OUT_LEN);
  uint8_t *dst = (uint8_t *)malloc(OUT_LEN);
  Seq *seqs = (Seq *)malloc(MAX_SEQS * sizeof(Seq));

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    size_t lp = 0, nseq = 0;
    build_sequences(lits, seqs, 0x2020313142425353ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL,
                    &lp, &nseq);
    size_t out_n = exec_sequences(lits, lp, seqs, nseq, dst);
    uint64_t bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < out_n; i++) bh = (bh ^ (uint64_t)dst[i]) * 0x100000001b3ULL;
    acc = (acc ^ (uint64_t)out_n ^ ((uint64_t)nseq << 17) ^ bh) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0063_zstd_seq_exec checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(lits);
  free(dst);
  free(seqs);
  return 0;
}
