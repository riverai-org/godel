#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_LISTS 64
#define LIST_LEN 1024
#define N_DB 65536
#define N_QUERY 256
#define DIM 32
#define M_SUB 8
#define SUB_DIM 4
#define K_SUB 256
#define N_PROBE 8
#define TOP_K 16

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

static inline double u_sym(uint64_t r) {
  int64_t s = (int64_t)((r >> 16) & 0x7fffffffULL) - 1073741824LL;
  return (double)s * (1.0 / 1073741824.0);
}

static inline uint64_t quantize_1e4(double x) {
  const double MAGIC_ROUND = 6755399441055744.0;
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = x * 10000.0 + MAGIC_ROUND;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return bits - MAGIC_BITS;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static void select_probes(const double *restrict coarse, const double *restrict q,
                          size_t *restrict probes, double *restrict pdists) {
  for (size_t p = 0; p < N_PROBE; p++) { probes[p] = 0; pdists[p] = 1e30; }
  for (size_t c = 0; c < N_LISTS; c++) {
    const double *restrict cc = coarse + c * DIM;
    double d = 0.0;
    for (size_t k = 0; k < DIM; k++) { double diff = q[k] - cc[k]; d += diff * diff; }
    if (d + 1e-12 < pdists[N_PROBE - 1]) {
      size_t pos = N_PROBE - 1;
      while (pos > 0 && pdists[pos - 1] > d + 1e-12) {
        pdists[pos] = pdists[pos - 1];
        probes[pos] = probes[pos - 1];
        pos--;
      }
      pdists[pos] = d;
      probes[pos] = c;
    }
  }
}

static void build_lut(const double *restrict coarse, const double *restrict codebook,
                      const double *restrict q, size_t list_id, double *restrict lut) {
  const double *restrict cc = coarse + list_id * DIM;
  for (size_t m = 0; m < M_SUB; m++) {
    size_t s_off = m * SUB_DIM;
    double r0 = q[s_off] - cc[s_off];
    double r1 = q[s_off + 1] - cc[s_off + 1];
    double r2 = q[s_off + 2] - cc[s_off + 2];
    double r3 = q[s_off + 3] - cc[s_off + 3];
    const double *restrict cb = codebook + m * K_SUB * SUB_DIM;
    double *restrict lm = lut + m * K_SUB;
    for (size_t k = 0; k < K_SUB; k++) {
      const double *restrict ck = cb + k * SUB_DIM;
      double d0 = r0 - ck[0], d1 = r1 - ck[1], d2 = r2 - ck[2], d3 = r3 - ck[3];
      lm[k] = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    }
  }
}

static void scan_list(const uint8_t *restrict codes, const uint32_t *restrict ids,
                      size_t list_id, const double *restrict lut,
                      uint32_t *restrict top_id, double *restrict top_d) {
  size_t start = list_id * LIST_LEN, end = start + LIST_LEN;
  double worst = top_d[TOP_K - 1];
  for (size_t i = start; i < end; i++) {
    const uint8_t *restrict c = codes + i * M_SUB;
    double dist = lut[c[0]] + lut[K_SUB + c[1]] + lut[2 * K_SUB + c[2]] +
                  lut[3 * K_SUB + c[3]] + lut[4 * K_SUB + c[4]] +
                  lut[5 * K_SUB + c[5]] + lut[6 * K_SUB + c[6]] + lut[7 * K_SUB + c[7]];
    if (dist + 1e-12 < worst) {
      size_t pos = TOP_K - 1;
      while (pos > 0 && top_d[pos - 1] > dist + 1e-12) {
        top_d[pos] = top_d[pos - 1];
        top_id[pos] = top_id[pos - 1];
        pos--;
      }
      top_d[pos] = dist;
      top_id[pos] = ids[i];
      worst = top_d[TOP_K - 1];
    }
  }
}

int main(void) {
  double *coarse = (double *)malloc(N_LISTS * DIM * sizeof(double));
  double *codebook = (double *)malloc(M_SUB * K_SUB * SUB_DIM * sizeof(double));
  uint8_t *codes = (uint8_t *)malloc(N_DB * M_SUB);
  uint32_t *ids = (uint32_t *)malloc(N_DB * sizeof(uint32_t));
  double *queries = (double *)malloc(N_QUERY * DIM * sizeof(double));

  uint64_t rng = 0x0612505011223344ULL;
  for (size_t i = 0; i < N_LISTS * DIM; i++) { rng = splitmix64(rng); coarse[i] = u_sym(rng) * 2.0; }
  for (size_t i = 0; i < M_SUB * K_SUB * SUB_DIM; i++) { rng = splitmix64(rng); codebook[i] = u_sym(rng); }
  for (size_t i = 0; i < N_DB; i++) {
    ids[i] = (uint32_t)i;
    for (size_t m = 0; m < M_SUB; m++) { rng = splitmix64(rng); codes[i * M_SUB + m] = (uint8_t)(rng & 255ULL); }
  }
  rng = 0x0612998877665544ULL;
  for (size_t i = 0; i < N_QUERY * DIM; i++) { rng = splitmix64(rng); queries[i] = u_sym(rng) * 2.0; }

  size_t probes[N_PROBE];
  double pdists[N_PROBE], lut[M_SUB * K_SUB], top_d[TOP_K];
  uint32_t top_id[TOP_K];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  double total_d = 0.0;
  for (size_t q = 0; q < N_QUERY; q++) {
    select_probes(coarse, queries + q * DIM, probes, pdists);
    for (size_t k = 0; k < TOP_K; k++) { top_id[k] = 0; top_d[k] = 1e30; }
    for (size_t p = 0; p < N_PROBE; p++) {
      build_lut(coarse, codebook, queries + q * DIM, probes[p], lut);
      scan_list(codes, ids, probes[p], lut, top_id, top_d);
    }
    for (size_t k = 0; k < TOP_K; k++) {
      checksum = fnv_mix(checksum, (uint64_t)top_id[k]);
      total_d += top_d[k];
    }
  }
  uint64_t t1 = clock_ns();
  checksum = fnv_mix(checksum, quantize_1e4(total_d));
  printf("RESULT b0302_ivf_pq_adc_search checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(coarse); free(codebook); free(codes); free(ids); free(queries);
  return 0;
}
