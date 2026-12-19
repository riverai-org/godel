#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MIN_CODONS = 25, START_CODON = 14, STOP_TAA = 48, STOP_TAG = 50, STOP_TGA = 56 };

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

static inline uint64_t quantize(double x, double scale) {
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double magic_round;
  memcpy(&magic_round, &MAGIC_BITS, sizeof(magic_round));
  double sh = x * scale + magic_round;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return bits - MAGIC_BITS;
}

static inline int is_stop(size_t codon) {
  return codon == STOP_TAA || codon == STOP_TAG || codon == STOP_TGA;
}

static void build_log_cai_weights(double *restrict w) {
  uint64_t rng = 0x0572ca10ULL;
  for (size_t c = 0; c < 64; c++) {
    rng = splitmix64(rng);
    if (is_stop(c)) {
      w[c] = 0.0;
    } else {
      double rel = 0.15 + (double)(rng & 255ULL) * (0.85 / 255.0);
      w[c] = log(rel);
    }
  }
}

static uint8_t *gen_contig(size_t len, uint64_t seed) {
  uint8_t *seq = (uint8_t *)malloc(len);
  uint64_t rng = seed;
  for (size_t i = 0; i < len; i++) {
    rng = splitmix64(rng);
    size_t r = (size_t)(rng & 7ULL);
    seq[i] = r < 2 ? 0 : (r < 4 ? 1 : (r < 7 ? 2 : 3));
  }
  for (size_t pos = 30; pos + 6 < len; pos += 180) {
    seq[pos] = 0;
    seq[pos + 1] = 3;
    seq[pos + 2] = 2;
  }
  return seq;
}

static void scan_three_frames(const uint8_t *restrict seq, size_t n, const double *restrict log_w,
                              uint64_t *out_cnt, uint64_t *out_bp, double *out_cai) {
  uint64_t orf_count = 0, total_bp = 0;
  double cai_sum = 0.0;
  for (size_t frame = 0; frame < 3; frame++) {
    int in_orf = 0;
    size_t cur_codons = 0;
    double cur_log_sum = 0.0;
    for (size_t pos = frame; pos + 3 <= n; pos += 3) {
      size_t codon = ((size_t)seq[pos] << 4) | ((size_t)seq[pos + 1] << 2) | (size_t)seq[pos + 2];
      if (!in_orf) {
        if (codon == START_CODON) {
          in_orf = 1;
          cur_codons = 1;
          cur_log_sum = log_w[codon];
        }
      } else if (is_stop(codon)) {
        if (cur_codons >= MIN_CODONS) {
          orf_count++;
          total_bp += cur_codons * 3;
          cai_sum += exp(cur_log_sum / (double)cur_codons);
        }
        in_orf = 0;
        cur_codons = 0;
        cur_log_sum = 0.0;
      } else {
        cur_codons++;
        cur_log_sum += log_w[codon];
      }
    }
  }
  *out_cnt = orf_count;
  *out_bp = total_bp;
  *out_cai = cai_sum;
}

int main(void) {
  const size_t contig_len = 400000;
  double log_w[64];
  build_log_cai_weights(log_w);
  uint8_t *fwd = gen_contig(contig_len, 0x0572a001ULL);
  uint8_t *rev = (uint8_t *)malloc(contig_len);

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 8; rep++) {
    for (size_t i = 0; i < contig_len; i++) rev[contig_len - 1 - i] = (uint8_t)(3u ^ fwd[i]);
    uint64_t c1 = 0, bp1 = 0, c2 = 0, bp2 = 0;
    double cai1 = 0.0, cai2 = 0.0;
    scan_three_frames(fwd, contig_len, log_w, &c1, &bp1, &cai1);
    scan_three_frames(rev, contig_len, log_w, &c2, &bp2, &cai2);
    uint64_t mix = (c1 + c2) ^ ((bp1 + bp2) << 16) ^ quantize(cai1 + cai2, 1000.0) ^ (uint64_t)rep;
    checksum = (checksum ^ mix) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0280_orf_finder_cai checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(fwd);
  free(rev);
  return 0;
}
