#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_LEAVES = 64, N_NODES = 127, N_SITES = 1024 };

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

typedef struct {
  uint16_t left, right;
  double blen_l, blen_r;
} PhyloNode;

static void fill_trans_mat(int is_hky, double kappa, double t, const double *restrict pi,
                           double *restrict out) {
  if (!is_hky) {
    double e = exp((-4.0 / 3.0) * t);
    double same = 0.25 + 0.75 * e, diff = 0.25 - 0.25 * e;
    for (size_t i = 0; i < 4; i++) {
      for (size_t j = 0; j < 4; j++) out[i * 4 + j] = (i == j) ? same : diff;
    }
  } else {
    double pi_r = pi[0] + pi[1], pi_y = pi[2] + pi[3];
    double beta = 1.0 / (2.0 * (pi_r * pi_y + kappa * (pi[0] * pi[1] + pi[2] * pi[3])));
    double e2 = exp(-beta * t);
    double e_r = exp(-beta * (pi_y + kappa * pi_r) * t);
    double e_y = exp(-beta * (pi_r + kappa * pi_y) * t);
    for (size_t i = 0; i < 4; i++) {
      int i_pur = i < 2;
      double pi_cls = i_pur ? pi_r : pi_y;
      double e_cls = i_pur ? e_r : e_y;
      for (size_t j = 0; j < 4; j++) {
        int j_pur = j < 2;
        double pj = pi[j];
        if (i == j) out[i * 4 + j] = pj + pj * ((1.0 - pi_cls) / pi_cls) * e2 + ((pi_cls - pj) / pi_cls) * e_cls;
        else if (i_pur == j_pur) out[i * 4 + j] = pj + pj * ((1.0 - pi_cls) / pi_cls) * e2 - (pj / pi_cls) * e_cls;
        else out[i * 4 + j] = pj * (1.0 - e2);
      }
    }
  }
}

static void build_tree(uint64_t seed, PhyloNode *restrict nodes) {
  uint16_t active[N_LEAVES];
  for (size_t i = 0; i < N_LEAVES; i++) {
    nodes[i] = (PhyloNode){0, 0, 0.0, 0.0};
    active[i] = (uint16_t)i;
  }
  uint64_t rng = seed;
  size_t rem = N_LEAVES, nlen = N_LEAVES;
  for (size_t step = 0; step < N_LEAVES - 1; step++) {
    rng = splitmix64(rng);
    size_t i1 = (size_t)(rng % (uint64_t)rem);
    rng = splitmix64(rng);
    size_t i2 = (size_t)(rng % (uint64_t)(rem - 1));
    if (i2 >= i1) i2++;
    rng = splitmix64(rng);
    double bl = 0.02 + (double)(rng & 255ULL) * 0.0008;
    double br = 0.02 + (double)((rng >> 8) & 255ULL) * 0.0008;
    uint16_t nid = (uint16_t)nlen;
    nodes[nlen++] = (PhyloNode){active[i1], active[i2], bl, br};
    active[i1] = nid;
    active[i2] = active[rem - 1];
    rem--;
  }
}

static uint8_t *gen_alignment(const PhyloNode *restrict nodes, uint64_t seed) {
  uint8_t *all = (uint8_t *)malloc(N_NODES * N_SITES);
  uint64_t rng = seed;
  size_t root = N_NODES - 1;
  for (size_t s = 0; s < N_SITES; s++) {
    rng = splitmix64(rng);
    all[root * N_SITES + s] = (uint8_t)(rng & 3ULL);
  }
  for (size_t idx = 0; idx < N_LEAVES - 1; idx++) {
    size_t u = N_NODES - 1 - idx;
    PhyloNode nd = nodes[u];
    const uint8_t *up = all + u * N_SITES;
    uint8_t *lp = all + (size_t)nd.left * N_SITES;
    uint8_t *rp = all + (size_t)nd.right * N_SITES;
    for (size_t s = 0; s < N_SITES; s++) {
      uint8_t pb = up[s];
      rng = splitmix64(rng);
      lp[s] = (rng & 15ULL) == 0 ? (uint8_t)((rng >> 8) & 3ULL) : pb;
      rp[s] = ((rng >> 16) & 15ULL) == 0 ? (uint8_t)((rng >> 24) & 3ULL) : pb;
    }
  }
  uint8_t *leaves = (uint8_t *)malloc(N_LEAVES * N_SITES);
  memcpy(leaves, all, N_LEAVES * N_SITES);
  free(all);
  return leaves;
}

static double log_likelihood(const PhyloNode *restrict nodes, const double *restrict pi,
                             int is_hky, double kappa, const uint8_t *restrict leaves,
                             double *restrict p_l, double *restrict p_r, double *restrict clv) {
  double pi_use[4] = {0.25, 0.25, 0.25, 0.25};
  if (is_hky) memcpy(pi_use, pi, 4 * sizeof(double));
  for (size_t u = N_LEAVES; u < N_NODES; u++) {
    fill_trans_mat(is_hky, kappa, nodes[u].blen_l, pi, p_l + u * 16);
    fill_trans_mat(is_hky, kappa, nodes[u].blen_r, pi, p_r + u * 16);
  }
  double total_ll = 0.0;
  const size_t root = N_NODES - 1;
  for (size_t s = 0; s < N_SITES; s++) {
    for (size_t l = 0; l < N_LEAVES; l++) {
      size_t sym = leaves[l * N_SITES + s];
      double *c = clv + l * 4;
      c[0] = sym == 0 ? 1.0 : 0.0;
      c[1] = sym == 1 ? 1.0 : 0.0;
      c[2] = sym == 2 ? 1.0 : 0.0;
      c[3] = sym == 3 ? 1.0 : 0.0;
    }
    double log_scale = 0.0;
    for (size_t u = N_LEAVES; u < N_NODES; u++) {
      const double *lc = clv + (size_t)nodes[u].left * 4;
      const double *rc = clv + (size_t)nodes[u].right * 4;
      double *uc = clv + u * 4;
      const double *ml = p_l + u * 16;
      const double *mr = p_r + u * 16;
      double max_v = 0.0;
      for (size_t a = 0; a < 4; a++) {
        const double *rl = ml + a * 4, *rr = mr + a * 4;
        double sl = rl[0] * lc[0] + rl[1] * lc[1] + rl[2] * lc[2] + rl[3] * lc[3];
        double sr = rr[0] * rc[0] + rr[1] * rc[1] + rr[2] * rc[2] + rr[3] * rc[3];
        double v = sl * sr;
        uc[a] = v;
        if (v > max_v) max_v = v;
      }
      if (max_v > 0.0 && max_v < 1.0e-12) {
        double inv = 1.0 / max_v;
        uc[0] *= inv; uc[1] *= inv; uc[2] *= inv; uc[3] *= inv;
        log_scale += log(max_v);
      }
    }
    const double *rc = clv + root * 4;
    double site_l = rc[0] * pi_use[0] + rc[1] * pi_use[1] + rc[2] * pi_use[2] + rc[3] * pi_use[3];
    total_ll += (site_l > 0.0 ? log(site_l) : -1000.0) + log_scale;
  }
  return total_ll;
}

int main(void) {
  PhyloNode nodes[N_NODES];
  build_tree(0x0582a001ULL, nodes);
  double pi[4] = {0.30, 0.20, 0.22, 0.28};
  uint8_t *leaves = gen_alignment(nodes, 0x0582b001ULL);
  double *p_l = (double *)malloc(N_NODES * 16 * sizeof(double));
  double *p_r = (double *)malloc(N_NODES * 16 * sizeof(double));
  double clv[N_NODES * 4];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t k = 0; k < 4; k++) {
    double ll_jc = log_likelihood(nodes, pi, 0, 1.0, leaves, p_l, p_r, clv);
    double kappa = 1.5 + (double)k * 0.75;
    double ll_hky = log_likelihood(nodes, pi, 1, kappa, leaves, p_l, p_r, clv);
    checksum = (checksum ^ quantize(ll_jc, 100.0) ^ (quantize(ll_hky, 100.0) << 16)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0284_felsenstein_pruning_lh checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(leaves);
  free(p_l);
  free(p_r);
  return 0;
}
