#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_SAMPLES 1024
#define N_FEAT 16
#define N_TREES 24
#define M_TRY 4
#define MAX_NODES 128
#define N_THRESH 15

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static inline double gini3(size_t c0, size_t c1, size_t c2, size_t total) {
  double inv = 1.0 / (double)total;
  double p0 = (double)c0 * inv, p1 = (double)c1 * inv, p2 = (double)c2 * inv;
  return 1.0 - (p0 * p0 + p1 * p1 + p2 * p2);
}

typedef struct {
  uint16_t feat[MAX_NODES];
  double thresh[MAX_NODES];
  uint16_t left[MAX_NODES];
  uint16_t right[MAX_NODES];
  uint8_t label[MAX_NODES];
  size_t count;
} RfTree;

static uint8_t predict_rf(const RfTree *restrict t, const double *restrict x, size_t row) {
  size_t node = 0;
  const double *restrict xr = x + row * N_FEAT;
  for (size_t d = 0; d < 12; d++) {
    size_t lc = t->left[node];
    if (lc == 0) return t->label[node];
    node = xr[t->feat[node]] <= t->thresh[node] ? lc : (size_t)t->right[node];
  }
  return t->label[node];
}

static uint64_t build_bootstrap_tree(const double *restrict x, const uint8_t *restrict y,
                                     RfTree *restrict tree, size_t *restrict bag,
                                     size_t *restrict tmp, uint8_t *restrict in_bag,
                                     uint64_t seed) {
  uint64_t rng = seed;
  memset(in_bag, 0, N_SAMPLES);
  for (size_t i = 0; i < N_SAMPLES; i++) {
    rng = splitmix64(rng);
    size_t pick = (size_t)(rng % N_SAMPLES);
    bag[i] = pick;
    in_bag[pick] = 1;
  }
  tree->count = 1;
  size_t st_node[64], st_lo[64], st_hi[64], st_dep[64];
  st_node[0] = 0; st_lo[0] = 0; st_hi[0] = N_SAMPLES; st_dep[0] = 0;
  size_t sp = 1;
  uint64_t sig = 0xcbf29ce484222325ULL;
  while (sp > 0) {
    sp--;
    size_t nid = st_node[sp], lo = st_lo[sp], hi = st_hi[sp], dep = st_dep[sp];
    size_t len = hi - lo;
    size_t tc0 = 0, tc1 = 0, tc2 = 0;
    for (size_t p = lo; p < hi; p++) {
      uint8_t c = y[bag[p]];
      if (c == 0) tc0++; else if (c == 1) tc1++; else tc2++;
    }
    tree->label[nid] = (tc0 >= tc1 && tc0 >= tc2) ? 0 : (tc1 >= tc2 ? 1 : 2);
    tree->left[nid] = 0;
    tree->right[nid] = 0;
    double p_imp = gini3(tc0, tc1, tc2, len);
    if (dep >= 6 || len < 16 || p_imp <= 1e-8 || tree->count + 2 >= MAX_NODES) continue;
    double best_gain = 0.0, best_thr = 0.0;
    size_t best_feat = 0;
    double inv_len = 1.0 / (double)len;
    for (size_t m = 0; m < M_TRY; m++) {
      rng = splitmix64(rng);
      size_t f = (size_t)(rng % N_FEAT);
      double mn = x[bag[lo] * N_FEAT + f], mx = mn;
      for (size_t p = lo + 1; p < hi; p++) {
        double v = x[bag[p] * N_FEAT + f];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      if (mx - mn <= 1e-9) continue;
      double step = (mx - mn) / (double)(N_THRESH + 1);
      for (size_t t = 1; t <= N_THRESH; t++) {
        double thr = mn + step * (double)t;
        size_t lc0 = 0, lc1 = 0, lc2 = 0;
        for (size_t p = lo; p < hi; p++) {
          size_t r = bag[p];
          if (x[r * N_FEAT + f] <= thr) {
            uint8_t c = y[r];
            if (c == 0) lc0++; else if (c == 1) lc1++; else lc2++;
          }
        }
        size_t l_sz = lc0 + lc1 + lc2, r_sz = len - l_sz;
        if (l_sz >= 5 && r_sz >= 5) {
          double li = gini3(lc0, lc1, lc2, l_sz);
          double ri = gini3(tc0 - lc0, tc1 - lc1, tc2 - lc2, r_sz);
          double gain = p_imp - ((double)l_sz * li + (double)r_sz * ri) * inv_len;
          if (gain > best_gain + 1e-12) {
            best_gain = gain;
            best_feat = f;
            best_thr = thr;
          }
        }
      }
    }
    if (best_gain <= 1e-6) continue;
    size_t l_cnt = 0;
    for (size_t p = lo; p < hi; p++) {
      size_t r = bag[p];
      if (x[r * N_FEAT + best_feat] <= best_thr) tmp[l_cnt++] = r;
    }
    size_t r_pos = l_cnt;
    for (size_t p = lo; p < hi; p++) {
      size_t r = bag[p];
      if (x[r * N_FEAT + best_feat] > best_thr) tmp[r_pos++] = r;
    }
    memcpy(bag + lo, tmp, len * sizeof(size_t));
    size_t lc_id = tree->count, rc_id = tree->count + 1;
    tree->count += 2;
    tree->feat[nid] = (uint16_t)best_feat;
    tree->thresh[nid] = best_thr;
    tree->left[nid] = (uint16_t)lc_id;
    tree->right[nid] = (uint16_t)rc_id;
    sig = fnv_mix(sig, ((uint64_t)best_feat << 12) ^ (uint64_t)l_cnt);
    st_node[sp] = rc_id; st_lo[sp] = lo + l_cnt; st_hi[sp] = hi; st_dep[sp] = dep + 1; sp++;
    st_node[sp] = lc_id; st_lo[sp] = lo; st_hi[sp] = lo + l_cnt; st_dep[sp] = dep + 1; sp++;
  }
  return sig;
}

int main(void) {
  double *x = (double *)malloc(N_SAMPLES * N_FEAT * sizeof(double));
  uint8_t *y = (uint8_t *)malloc(N_SAMPLES * sizeof(uint8_t));
  uint32_t *votes = (uint32_t *)calloc(N_SAMPLES * 3, sizeof(uint32_t));
  size_t *bag = (size_t *)malloc(N_SAMPLES * sizeof(size_t));
  size_t *tmp = (size_t *)malloc(N_SAMPLES * sizeof(size_t));
  uint8_t *in_bag = (uint8_t *)malloc(N_SAMPLES);

  uint64_t rng = 0x0604aa55bb66cc77ULL;
  for (size_t i = 0; i < N_SAMPLES; i++) {
    for (size_t f = 0; f < N_FEAT; f++) {
      rng = splitmix64(rng);
      x[i * N_FEAT + f] = u_sym(rng);
    }
    const double *b = x + i * N_FEAT;
    double s0 = 1.1 * b[0] - 0.8 * b[1] + 0.5 * b[2];
    double s1 = -0.7 * b[3] + 0.9 * b[4] - 0.4 * b[5];
    double s2 = 0.6 * b[6] + 0.6 * b[7] - 0.9 * b[8];
    y[i] = (s0 >= s1 && s0 >= s2) ? 0 : (s1 >= s2 ? 1 : 2);
  }
  RfTree tree;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t t = 0; t < N_TREES; t++) {
    uint64_t seed = 0x0604100000000000ULL + (uint64_t)t * 0x9e3779b97f4a7c15ULL;
    uint64_t sig = build_bootstrap_tree(x, y, &tree, bag, tmp, in_bag, seed);
    checksum = fnv_mix(checksum, sig);
    for (size_t i = 0; i < N_SAMPLES; i++) {
      if (!in_bag[i]) {
        uint8_t p = predict_rf(&tree, x, i);
        votes[i * 3 + p]++;
      }
    }
  }
  uint64_t oob_correct = 0;
  for (size_t i = 0; i < N_SAMPLES; i++) {
    uint32_t v0 = votes[i * 3], v1 = votes[i * 3 + 1], v2 = votes[i * 3 + 2];
    uint8_t pred = (v0 >= v1 && v0 >= v2) ? 0 : (v1 >= v2 ? 1 : 2);
    if (pred == y[i]) oob_correct++;
    checksum = fnv_mix(checksum, (uint64_t)pred);
  }
  uint64_t t1 = clock_ns();
  checksum = fnv_mix(checksum, oob_correct);
  printf("RESULT b0297_random_forest_oob checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x); free(y); free(votes); free(bag); free(tmp); free(in_bag);
  return 0;
}
