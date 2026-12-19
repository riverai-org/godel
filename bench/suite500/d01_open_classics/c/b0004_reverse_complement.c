#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static const size_t N_FASTA = 204000;
static const size_t REPS = 15;
static const size_t LINE_LEN = 60;
static const uint32_t IM = 139968;
static const uint32_t IA = 3877;
static const uint32_t IC = 29573;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint32_t lcg_next(uint32_t seed) {
  return (seed * IA + IC) % IM;
}

static void build_comp_table(uint8_t *tbl) {
  for (size_t i = 0; i < 128; i++) tbl[i] = (uint8_t)i;
  tbl['A'] = 'T'; tbl['T'] = 'A'; tbl['U'] = 'A';
  tbl['C'] = 'G'; tbl['G'] = 'C';
  tbl['M'] = 'K'; tbl['K'] = 'M';
  tbl['R'] = 'Y'; tbl['Y'] = 'R';
  tbl['W'] = 'W'; tbl['S'] = 'S';
  tbl['V'] = 'B'; tbl['B'] = 'V';
  tbl['H'] = 'D'; tbl['D'] = 'H';
  tbl['N'] = 'N';
  tbl['a'] = 't'; tbl['t'] = 'a'; tbl['u'] = 'a';
  tbl['c'] = 'g'; tbl['g'] = 'c';
  tbl['m'] = 'k'; tbl['k'] = 'm';
  tbl['r'] = 'y'; tbl['y'] = 'r';
  tbl['w'] = 'w'; tbl['s'] = 's';
  tbl['v'] = 'b'; tbl['b'] = 'v';
  tbl['h'] = 'd'; tbl['d'] = 'h';
  tbl['n'] = 'n';
}

static size_t append_str(uint8_t *restrict out, size_t len, const char *restrict s) {
  size_t sl = strlen(s);
  memcpy(out + len, s, sl);
  return len + sl;
}

static size_t append_repeat_fasta(uint8_t *restrict out, size_t len, const uint8_t *restrict alu, size_t total) {
  size_t rem = total, pos = 0;
  while (rem > 0) {
    size_t chunk = rem < LINE_LEN ? rem : LINE_LEN;
    for (size_t i = 0; i < chunk; i++) {
      out[len++] = alu[pos++];
      if (pos == 287) pos = 0;
    }
    out[len++] = '\n';
    rem -= chunk;
  }
  return len;
}

static uint8_t select_base(double r, const uint8_t *restrict syms, const double *restrict probs, size_t n_syms) {
  for (size_t j = 0; j + 1 < n_syms; j++) {
    if (r < probs[j]) return syms[j];
  }
  return syms[n_syms - 1];
}

static size_t append_random_fasta(uint8_t *restrict out, size_t len, const uint8_t *restrict syms,
                                  const double *restrict probs, size_t n_syms, size_t total,
                                  uint32_t *restrict seed_io) {
  uint32_t seed = *seed_io;
  size_t rem = total;
  const double im_f = 139968.0;
  while (rem > 0) {
    size_t chunk = rem < LINE_LEN ? rem : LINE_LEN;
    for (size_t i = 0; i < chunk; i++) {
      seed = lcg_next(seed);
      double r = (double)seed / im_f;
      out[len++] = select_base(r, syms, probs, n_syms);
    }
    out[len++] = '\n';
    rem -= chunk;
  }
  *seed_io = seed;
  return len;
}

static void revcomp_record(uint8_t *restrict buf, size_t start, size_t end,
                           const uint8_t *restrict tbl) {
  size_t lo = start;
  size_t hi = end;
  while (lo < hi) {
    if (buf[lo] == '\n') {
      lo++;
    } else if (buf[hi - 1] == '\n') {
      hi--;
    } else {
      uint8_t a = tbl[buf[lo] & 127];
      uint8_t b = tbl[buf[hi - 1] & 127];
      buf[lo] = b;
      buf[hi - 1] = a;
      lo++;
      hi--;
    }
  }
}

static void revcomp_all(uint8_t *restrict buf, size_t n, const uint8_t *restrict tbl) {
  size_t pos = 0;
  while (pos < n) {
    if (buf[pos] == '>') {
      size_t nl = pos;
      while (nl < n && buf[nl] != '\n') nl++;
      size_t body_start = nl < n ? nl + 1 : n;
      size_t next_rec = body_start;
      while (next_rec < n && buf[next_rec] != '>') next_rec++;
      revcomp_record(buf, body_start, next_rec, tbl);
      pos = next_rec;
    } else {
      pos++;
    }
  }
}

int main(void) {
  const char *alu_str =
      "GGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGGGAGGCCGAGGCGGGCGGATCACCTGAGGTCAGGAGTTCGAGACCAGCCTGGCCAACATGGTGAAACCCCGTCTCTACTAAAAATACAAAAATTAGCCGGGCGTGGTGGCGCGCGCCTGTAATCCCAGCTACTCGGGAGGCTGAGGCAGGAGAATCGCTTGAACCCGGGAGGCGGAGGTTGCAGTGAGCCGAGATCGCGCCACTGCACTCCAGCCTGGGCGACAGAGCGAGACTCCGTCTCAAAAA";
  uint8_t iub_syms[15] = {'a', 'c', 'g', 't', 'B', 'D', 'H', 'K',
                          'M', 'N', 'R', 'S', 'V', 'W', 'Y'};
  double iub_probs[15] = {0.27, 0.12, 0.12, 0.27, 0.02, 0.02, 0.02, 0.02,
                          0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02};
  double cp = 0.0;
  for (size_t i = 0; i < 15; i++) { cp += iub_probs[i]; iub_probs[i] = cp; }
  iub_probs[14] = 1.0;

  uint8_t homo_syms[4] = {'a', 'c', 'g', 't'};
  double homo_probs[4] = {0.3029549426680, 0.1979883004921,
                          0.1975473066391, 0.3015094502008};
  cp = 0.0;
  for (size_t i = 0; i < 4; i++) { cp += homo_probs[i]; homo_probs[i] = cp; }
  homo_probs[3] = 1.0;

  uint8_t *buf = (uint8_t *)malloc(2200000);
  size_t n = 0;
  uint32_t seed = 42;
  n = append_str(buf, n, ">ONE Homo sapiens alu\n");
  n = append_repeat_fasta(buf, n, (const uint8_t *)alu_str, 2 * N_FASTA);
  n = append_str(buf, n, ">TWO IUB ambiguity codes\n");
  n = append_random_fasta(buf, n, iub_syms, iub_probs, 15, 3 * N_FASTA, &seed);
  n = append_str(buf, n, ">THREE Homo sapiens frequency\n");
  n = append_random_fasta(buf, n, homo_syms, homo_probs, 4, 5 * N_FASTA, &seed);

  uint8_t tbl[128];
  build_comp_table(tbl);

  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < REPS; r++) {
    revcomp_all(buf, n, tbl);
  }
  uint64_t h = FNV_OFFSET;
  for (size_t i = 0; i < n; i++) {
    h = (h ^ (uint64_t)buf[i]) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0004_reverse_complement checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(buf);
  return 0;
}
