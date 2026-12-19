#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static const size_t N_FASTA = 250000;
static const size_t LINE_LEN = 60;
static const uint32_t IM = 139968;
static const uint32_t IA = 3877;
static const uint32_t IC = 29573;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t fnv_bytes(uint64_t h, const uint8_t *bs, size_t len) {
  for (size_t i = 0; i < len; i++) {
    h = (h ^ (uint64_t)bs[i]) * FNV_PRIME;
  }
  return h;
}

static inline uint32_t lcg_next(uint32_t seed) {
  return (seed * IA + IC) % IM;
}

static uint64_t repeat_fasta(const uint8_t *restrict alu, size_t total,
                             uint8_t *restrict line, uint64_t h) {
  size_t rem = total;
  size_t pos = 0;
  while (rem > 0) {
    size_t chunk = rem < LINE_LEN ? rem : LINE_LEN;
    for (size_t i = 0; i < chunk; i++) {
      line[i] = alu[pos++];
      if (pos == 287) pos = 0;
    }
    line[chunk] = '\n';
    h = fnv_bytes(h, line, chunk + 1);
    rem -= chunk;
  }
  return h;
}

static inline uint8_t select_base(double r, const uint8_t *restrict syms,
                                  const double *restrict probs, size_t n_syms) {
  for (size_t j = 0; j + 1 < n_syms; j++) {
    if (r < probs[j]) return syms[j];
  }
  return syms[n_syms - 1];
}

static uint64_t random_fasta(const uint8_t *restrict syms, const double *restrict probs,
                             size_t n_syms, size_t total, uint8_t *restrict line,
                             uint32_t *restrict seed_io, uint64_t h) {
  uint32_t seed = *seed_io;
  size_t rem = total;
  const double im_f = 139968.0;
  while (rem > 0) {
    size_t chunk = rem < LINE_LEN ? rem : LINE_LEN;
    for (size_t i = 0; i < chunk; i++) {
      seed = lcg_next(seed);
      double r = (double)seed / im_f;
      line[i] = select_base(r, syms, probs, n_syms);
    }
    line[chunk] = '\n';
    h = fnv_bytes(h, line, chunk + 1);
    rem -= chunk;
  }
  *seed_io = seed;
  return h;
}

static void make_cumulative(double *probs, size_t n) {
  double cp = 0.0;
  for (size_t i = 0; i < n; i++) {
    cp += probs[i];
    probs[i] = cp;
  }
  probs[n - 1] = 1.0;
}

int main(void) {
  const char *alu_str =
      "GGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGGGAGGCCGAGGCGGGCGGATCACCTGAGGTCAGGAGTTCGAGACCAGCCTGGCCAACATGGTGAAACCCCGTCTCTACTAAAAATACAAAAATTAGCCGGGCGTGGTGGCGCGCGCCTGTAATCCCAGCTACTCGGGAGGCTGAGGCAGGAGAATCGCTTGAACCCGGGAGGCGGAGGTTGCAGTGAGCCGAGATCGCGCCACTGCACTCCAGCCTGGGCGACAGAGCGAGACTCCGTCTCAAAAA";
  const char *hdr1 = ">ONE Homo sapiens alu\n";
  const char *hdr2 = ">TWO IUB ambiguity codes\n";
  const char *hdr3 = ">THREE Homo sapiens frequency\n";

  uint8_t iub_syms[15] = {'a', 'c', 'g', 't', 'B', 'D', 'H', 'K',
                          'M', 'N', 'R', 'S', 'V', 'W', 'Y'};
  double iub_probs[15] = {0.27, 0.12, 0.12, 0.27, 0.02, 0.02, 0.02, 0.02,
                          0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02};
  make_cumulative(iub_probs, 15);

  uint8_t homo_syms[4] = {'a', 'c', 'g', 't'};
  double homo_probs[4] = {0.3029549426680, 0.1979883004921,
                          0.1975473066391, 0.3015094502008};
  make_cumulative(homo_probs, 4);

  uint8_t line[64];
  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  uint32_t seed = 42;
  h = fnv_bytes(h, (const uint8_t *)hdr1, strlen(hdr1));
  h = repeat_fasta((const uint8_t *)alu_str, 2 * N_FASTA, line, h);
  h = fnv_bytes(h, (const uint8_t *)hdr2, strlen(hdr2));
  h = random_fasta(iub_syms, iub_probs, 15, 3 * N_FASTA, line, &seed, h);
  h = fnv_bytes(h, (const uint8_t *)hdr3, strlen(hdr3));
  h = random_fasta(homo_syms, homo_probs, 4, 5 * N_FASTA, line, &seed, h);
  uint64_t t1 = clock_ns();

  printf("RESULT clbg05_fasta checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
