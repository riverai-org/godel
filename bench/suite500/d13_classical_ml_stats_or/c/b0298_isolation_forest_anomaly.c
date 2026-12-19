#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_POINTS 4096
#define DIM 8
#define N_TREES 128
#define SUBSAMPLE 256
#define MAX_DEPTH 8
#define MAX_NODES 512
#define EULER_GAMMA 0.5772156649015329
#define LN2 0.6931471805599453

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

static inline double u01(uint64_t r) {
  return (double)((r >> 16) & 0x7fffffffULL) * (1.0 / 2147483648.0);
}

static inline uint64_t quantize_1e5(double x) {
  const double MAGIC_ROUND = 6755399441055744.0;
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = x * 100000.0 + MAGIC_ROUND;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return bits - MAGIC_BITS;
}

static inline double c_factor(size_t n) {
  if (n <= 1) return 0.0;
  if (n == 2) return 1.0;
  double nf = (double)n;
  return 2.0 * (log(nf - 1.0) + EULER_GAMMA) - 2.0 * (nf - 1.0) / nf;
}

typedef struct {
  uint16_t feat[MAX_NODES];
  double split[MAX_NODES];
  uint16_t left[MAX_NODES];
  uint16_t right[MAX_NODES];
  uint16_t leaf_size[MAX_NODES];
  size_t count;
} IsoTree;

static double path_len(const IsoTree *restrict t, const double *restrict x, size_t row) {
  size_t node = 0;
  const double *restrict xr = x + row * DIM;
  size_t depth = 0;
  for (size_t step = 0; step < 16; step++) {
    size_t lc = t->left[node];
    if (lc == 0) return (double)depth + c_factor(t->leaf_size[node]);
    node = xr[t->feat[node]] < t->split[node] ? lc : (size_t)t->right[node];
    depth++;
  }
  return (double)depth;
}

static void build_iso_tree(const double *restrict x, IsoTree *restrict tree,
                           size_t *restrict sub, size_t *restrict tmp, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < SUBSAMPLE; i++) {
    rng = splitmix64(rng);
    sub[i] = (size_t)(rng % N_POINTS);
  }
  tree->count = 1;
  size_t st_node[128], st_lo[128], st_hi[128], st_dep[128];
  st_node[0] = 0; st_lo[0] = 0; st_hi[0] = SUBSAMPLE; st_dep[0] = 0;
  size_t sp = 1;
  while (sp > 0) {
    sp--;
    size_t nid = st_node[sp], lo = st_lo[sp], hi = st_hi[sp], dep = st_dep[sp];
    size_t len = hi - lo;
    tree->left[nid] = 0;
    tree->right[nid] = 0;
    tree->leaf_size[nid] = (uint16_t)len;
    if (dep >= MAX_DEPTH || len <= 1 || tree->count + 2 >= MAX_NODES) continue;
    rng = splitmix64(rng);
    size_t f = (size_t)(rng % DIM);
    double mn = x[sub[lo] * DIM + f], mx = mn;
    for (size_t p = lo + 1; p < hi; p++) {
      double v = x[sub[p] * DIM + f];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    if (mx - mn <= 1e-12) continue;
    rng = splitmix64(rng);
    double sp_val = mn + u01(rng) * (mx - mn);
    size_t l_cnt = 0;
    for (size_t p = lo; p < hi; p++) {
      size_t r = sub[p];
      if (x[r * DIM + f] < sp_val) tmp[l_cnt++] = r;
    }
    size_t r_pos = l_cnt;
    for (size_t p = lo; p < hi; p++) {
      size_t r = sub[p];
      if (x[r * DIM + f] >= sp_val) tmp[r_pos++] = r;
    }
    memcpy(sub + lo, tmp, len * sizeof(size_t));
    size_t lc_id = tree->count, rc_id = tree->count + 1;
    tree->count += 2;
    tree->feat[nid] = (uint16_t)f;
    tree->split[nid] = sp_val;
    tree->left[nid] = (uint16_t)lc_id;
    tree->right[nid] = (uint16_t)rc_id;
    st_node[sp] = rc_id; st_lo[sp] = lo + l_cnt; st_hi[sp] = hi; st_dep[sp] = dep + 1; sp++;
    st_node[sp] = lc_id; st_lo[sp] = lo; st_hi[sp] = lo + l_cnt; st_dep[sp] = dep + 1; sp++;
  }
}

int main(void) {
  double *x = (double *)malloc(N_POINTS * DIM * sizeof(double));
  double *path_sum = (double *)calloc(N_POINTS, sizeof(double));
  size_t *sub = (size_t *)malloc(SUBSAMPLE * sizeof(size_t));
  size_t *tmp = (size_t *)malloc(SUBSAMPLE * sizeof(size_t));

  uint64_t rng = 0x0605150f00112233ULL;
  for (size_t i = 0; i < N_POINTS; i++) {
    double scale = (i % 20 == 0) ? 5.5 : 1.0;
    for (size_t d = 0; d < DIM; d++) {
      double s = 0.0;
      for (size_t k = 0; k < 4; k++) {
        rng = splitmix64(rng);
        s += u01(rng);
      }
      x[i * DIM + d] = (s - 2.0) * scale;
    }
  }
  IsoTree tree;
  uint64_t t0 = clock_ns();
  for (size_t t = 0; t < N_TREES; t++) {
    uint64_t seed = 0x0605aa0000000000ULL + (uint64_t)t * 0x9e3779b97f4a7c15ULL;
    build_iso_tree(x, &tree, sub, tmp, seed);
    for (size_t i = 0; i < N_POINTS; i++) {
      path_sum[i] += path_len(&tree, x, i);
    }
  }
  double cn = c_factor(SUBSAMPLE);
  double inv_t = 1.0 / (double)N_TREES;
  double score_sum = 0.0;
  uint64_t anomaly_cnt = 0, true_pos = 0;
  for (size_t i = 0; i < N_POINTS; i++) {
    double eh = path_sum[i] * inv_t;
    double score = exp(-LN2 * (eh / cn));
    score_sum += score;
    if (score > 0.58) {
      anomaly_cnt++;
      if (i % 20 == 0) true_pos++;
    }
  }
  uint64_t t1 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = (checksum ^ anomaly_cnt) * 0x100000001b3ULL;
  checksum = (checksum ^ true_pos) * 0x100000001b3ULL;
  checksum = (checksum ^ quantize_1e5(score_sum)) * 0x100000001b3ULL;
  printf("RESULT b0298_isolation_forest_anomaly checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x); free(path_sum); free(sub); free(tmp);
  return 0;
}
