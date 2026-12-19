#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NUM_LOCI = 32768, DEPTH = 40, MAX_Q = 42 };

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

static void build_phred_logs(double *restrict lp_match, double *restrict lp_mism,
                             double *restrict lp_het) {
  const double ln10 = 2.302585092994046;
  for (size_t q = 0; q < MAX_Q; q++) {
    double eps = q < 2 ? 0.5 : exp(-(double)q * 0.1 * ln10);
    lp_match[q] = log(1.0 - eps);
    lp_mism[q] = log(eps / 3.0);
    lp_het[q] = log(0.5 * (1.0 - eps) + 0.5 * (eps / 3.0));
  }
}

static void gen_pileups(uint64_t seed, uint8_t *restrict ref_alt, uint16_t *restrict obs) {
  uint64_t rng = seed;
  for (size_t l = 0; l < NUM_LOCI; l++) {
    rng = splitmix64(rng);
    uint8_t rb = (uint8_t)(rng & 3ULL);
    uint8_t ab = (uint8_t)((rb + 1u + (uint8_t)((rng >> 2) % 3ULL)) & 3u);
    ref_alt[l] = (uint8_t)(rb | (ab << 2));
    uint64_t gt_r = (rng >> 8) % 10ULL;
    size_t true_gt = gt_r < 7 ? 0 : (gt_r < 9 ? 1 : 2);
    uint16_t *dst = obs + l * DEPTH;
    for (size_t d = 0; d < DEPTH; d++) {
      rng = splitmix64(rng);
      uint16_t strand = (uint16_t)((rng >> 20) & 1ULL);
      uint16_t q = (uint16_t)(12ULL + ((rng >> 10) % 28ULL));
      uint8_t call = true_gt == 0 ? rb : (true_gt == 2 ? ab : ((rng & 1ULL) == 0 ? rb : ab));
      if (((rng >> 2) & 63ULL) == 0) call = (uint8_t)((rng >> 16) & 3ULL);
      dst[d] = (uint16_t)((uint16_t)call | (q << 2) | (strand << 8));
    }
  }
}

static uint64_t call_variants(const uint8_t *restrict ref_alt, const uint16_t *restrict obs,
                              const double *restrict lp_match, const double *restrict lp_mism,
                              const double *restrict lp_het) {
  const double prior_aa = log(0.9801), prior_ab = log(0.0198), prior_bb = log(0.0001);
  const double inv_ln10 = 10.0 / 2.302585092994046;
  uint64_t n_hom_ref = 0, n_het = 0, n_hom_alt = 0;
  double gq_sum = 0.0;
  uint64_t h = 0xcbf29ce484222325ULL;

  for (size_t l = 0; l < NUM_LOCI; l++) {
    uint8_t ra = ref_alt[l];
    uint8_t rb = ra & 3u, ab = (ra >> 2) & 3u;
    double ll_aa = prior_aa, ll_ab = prior_ab, ll_bb = prior_bb;
    uint32_t alt_fwd = 0, alt_rev = 0;
    const uint16_t *ob = obs + l * DEPTH;
    for (size_t d = 0; d < DEPTH; d++) {
      uint16_t o = ob[d];
      uint8_t b = (uint8_t)(o & 3u);
      size_t q = (size_t)((o >> 2) & 63u);
      if (b == rb) {
        ll_aa += lp_match[q];
        ll_ab += lp_het[q];
        ll_bb += lp_mism[q];
      } else if (b == ab) {
        ll_aa += lp_mism[q];
        ll_ab += lp_het[q];
        ll_bb += lp_match[q];
        if (((o >> 8) & 1u) == 0) alt_fwd++;
        else alt_rev++;
      } else {
        double pm = lp_mism[q];
        ll_aa += pm;
        ll_ab += pm;
        ll_bb += pm;
      }
    }
    uint64_t best_gt = 0;
    double best_ll = ll_aa, second_ll = ll_ab;
    if (ll_ab > best_ll) { second_ll = best_ll; best_ll = ll_ab; best_gt = 1; }
    if (ll_bb > best_ll) { second_ll = best_ll; best_ll = ll_bb; best_gt = 2; }
    else if (ll_bb > second_ll) { second_ll = ll_bb; }
    double gq = (best_ll - second_ll) * inv_ln10;
    if (gq > 99.0) gq = 99.0;
    if (best_gt == 0) n_hom_ref++;
    else if (best_gt == 1) n_het++;
    else n_hom_alt++;
    gq_sum += gq;
    uint64_t sb_ok = (alt_fwd > 0 && alt_rev > 0) ? 1ULL : 0ULL;
    h = (h ^ best_gt ^ (sb_ok << 3) ^ (quantize(gq, 10.0) << 6)) * 0x100000001b3ULL;
  }
  return (h ^ n_hom_ref ^ (n_het << 16) ^ (n_hom_alt << 32) ^ quantize(gq_sum, 10.0)) * 0x100000001b3ULL;
}

int main(void) {
  double lp_match[MAX_Q], lp_mism[MAX_Q], lp_het[MAX_Q];
  build_phred_logs(lp_match, lp_mism, lp_het);
  uint8_t *ref_alt = (uint8_t *)malloc(NUM_LOCI);
  uint16_t *obs = (uint16_t *)malloc((size_t)NUM_LOCI * DEPTH * sizeof(uint16_t));
  gen_pileups(0x0575a001ULL, ref_alt, obs);

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 4; rep++) {
    uint64_t h = call_variants(ref_alt, obs, lp_match, lp_mism, lp_het);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0282_variant_pileup_genotype checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(ref_alt);
  free(obs);
  return 0;
}
