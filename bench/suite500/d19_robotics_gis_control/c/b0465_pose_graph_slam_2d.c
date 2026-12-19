#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_POSES = 64, DIM = 192, D2 = 36864 };
static const double TWO_PI = 6.283185307179586;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline double f64_of_bits(uint64_t b) {
  double d;
  memcpy(&d, &b, sizeof(d));
  return d;
}

static inline uint64_t f64_to_bits(double d) {
  uint64_t b;
  memcpy(&b, &d, sizeof(b));
  return b;
}

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = x + f64_of_bits(mb);
  return (int64_t)(f64_to_bits(sh) - mb);
}

static inline uint64_t quantize(double v, double scale) {
  return (uint64_t)round_nearest_i64(v * scale);
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline double wrap_angle(double a) {
  int64_t k = round_nearest_i64(a / TWO_PI);
  return a - (double)k * TWO_PI;
}

typedef struct {
  double x, y, th;
} Pose2;

typedef struct {
  size_t i, j;
  double dx, dy, dth, w_xy, w_th;
} Edge2;

static double assemble_system(const Pose2 *restrict poses, const Edge2 *restrict edges,
                              size_t n_edges, double *restrict h_mat, double *restrict b_vec,
                              size_t dim) {
  memset(h_mat, 0, dim * dim * sizeof(double));
  memset(b_vec, 0, dim * sizeof(double));
  h_mat[0 * dim + 0] = 1.0e6;
  h_mat[1 * dim + 1] = 1.0e6;
  h_mat[2 * dim + 2] = 1.0e6;
  double chi2 = 0.0;
  for (size_t ei = 0; ei < n_edges; ei++) {
    Edge2 e = edges[ei];
    Pose2 pi = poses[e.i], pj = poses[e.j];
    double ci = cos(pi.th), si = sin(pi.th);
    double tx = pj.x - pi.x, ty = pj.y - pi.y;
    double rx = ci * tx + si * ty - e.dx;
    double ry = -si * tx + ci * ty - e.dy;
    double rth = wrap_angle(pj.th - pi.th - e.dth);
    chi2 += e.w_xy * (rx * rx + ry * ry) + e.w_th * rth * rth;
    double a_m[9] = {-ci, -si, -si * tx + ci * ty, si, -ci, -ci * tx - si * ty, 0.0, 0.0, -1.0};
    double b_m[9] = {ci, si, 0.0, -si, ci, 0.0, 0.0, 0.0, 1.0};
    double err[3] = {rx, ry, rth};
    double wv[3] = {e.w_xy, e.w_xy, e.w_th};
    size_t bi = e.i * 3, bj = e.j * 3;
    for (size_t r = 0; r < 3; r++) {
      double gi = 0.0, gj = 0.0;
      for (size_t k = 0; k < 3; k++) {
        gi += a_m[k * 3 + r] * wv[k] * err[k];
        gj += b_m[k * 3 + r] * wv[k] * err[k];
      }
      b_vec[bi + r] -= gi;
      b_vec[bj + r] -= gj;
      for (size_t c = 0; c < 3; c++) {
        double hii = 0.0, hjj = 0.0, hij = 0.0;
        for (size_t k = 0; k < 3; k++) {
          double wk = wv[k];
          hii += a_m[k * 3 + r] * wk * a_m[k * 3 + c];
          hjj += b_m[k * 3 + r] * wk * b_m[k * 3 + c];
          hij += a_m[k * 3 + r] * wk * b_m[k * 3 + c];
        }
        h_mat[(bi + r) * dim + (bi + c)] += hii;
        h_mat[(bj + r) * dim + (bj + c)] += hjj;
        h_mat[(bi + r) * dim + (bj + c)] += hij;
        h_mat[(bj + c) * dim + (bi + r)] += hij;
      }
    }
  }
  for (size_t k = 0; k < dim; k++) h_mat[k * dim + k] += 1.0e-5;
  return chi2;
}

static void cholesky_solve(double *restrict l, const double *restrict b, double *restrict y,
                           double *restrict x, size_t n) {
  for (size_t i = 0; i < n; i++) {
    size_t ri = i * n;
    for (size_t j = 0; j < i; j++) {
      size_t rj = j * n;
      double dot = 0.0;
      for (size_t k = 0; k < j; k++) dot += l[ri + k] * l[rj + k];
      l[ri + j] = (l[ri + j] - dot) / l[rj + j];
    }
    double dsum = 0.0;
    for (size_t k = 0; k < i; k++) dsum += l[ri + k] * l[ri + k];
    double rem = l[ri + i] - dsum;
    l[ri + i] = rem > 1.0e-12 ? sqrt(rem) : 1.0e-6;
  }
  for (size_t i = 0; i < n; i++) {
    size_t ri = i * n;
    double s = 0.0;
    for (size_t k = 0; k < i; k++) s += l[ri + k] * y[k];
    y[i] = (b[i] - s) / l[ri + i];
  }
  for (size_t step = 0; step < n; step++) {
    size_t i = n - 1 - step;
    double s = y[i];
    for (size_t k = i + 1; k < n; k++) s -= l[k * n + i] * x[k];
    x[i] = s / l[i * n + i];
  }
}

static uint64_t run_slam_bench(size_t rounds) {
  Pose2 truth[N_POSES], poses[N_POSES];
  Edge2 edges[N_POSES + 16];
  size_t n_edges = 0;
  double *restrict h_mat = (double *)malloc(D2 * sizeof(double));
  double b_vec[DIM], y_vec[DIM], dx[DIM];
  for (size_t i = 0; i < N_POSES; i++) {
    double a = ((double)(int64_t)i * TWO_PI) / (double)(int64_t)N_POSES;
    truth[i] = (Pose2){10.0 * cos(a), 10.0 * sin(a), wrap_angle(a + 1.5707963267948966)};
  }
  for (size_t i = 0; i + 1 < N_POSES; i++) {
    Pose2 pi = truth[i], pj = truth[i + 1];
    double ci = cos(pi.th), si = sin(pi.th);
    double lx = ci * (pj.x - pi.x) + si * (pj.y - pi.y);
    double ly = -si * (pj.x - pi.x) + ci * (pj.y - pi.y);
    edges[n_edges++] = (Edge2){i, i + 1, lx, ly, wrap_angle(pj.th - pi.th), 100.0, 200.0};
  }
  for (size_t lp = 0; lp < 8; lp++) {
    size_t i = lp * 4, j = (i + 32) % N_POSES;
    Pose2 pi = truth[i], pj = truth[j];
    double ci = cos(pi.th), si = sin(pi.th);
    double lx = ci * (pj.x - pi.x) + si * (pj.y - pi.y);
    double ly = -si * (pj.x - pi.x) + ci * (pj.y - pi.y);
    edges[n_edges++] = (Edge2){i, j, lx, ly, wrap_angle(pj.th - pi.th), 150.0, 300.0};
  }
  uint64_t h = FNV_OFFSET;
  for (size_t r = 0; r < rounds; r++) {
    double amp = 0.08 + (double)(int64_t)r * 0.015;
    for (size_t i = 0; i < N_POSES; i++) {
      double drift = amp * (double)(int64_t)i * 0.05;
      poses[i] = (Pose2){
          truth[i].x + (i == 0 ? 0.0 : drift * sin((double)(int64_t)i * 0.3)),
          truth[i].y + (i == 0 ? 0.0 : drift * cos((double)(int64_t)i * 0.25)),
          wrap_angle(truth[i].th + (i == 0 ? 0.0 : 0.008 * drift)),
      };
    }
    double chi2 = 0.0;
    for (size_t it = 0; it < 5; it++) {
      chi2 = assemble_system(poses, edges, n_edges, h_mat, b_vec, DIM);
      cholesky_solve(h_mat, b_vec, y_vec, dx, DIM);
      for (size_t i = 0; i < N_POSES; i++) {
        poses[i].x += dx[i * 3];
        poses[i].y += dx[i * 3 + 1];
        poses[i].th = wrap_angle(poses[i].th + dx[i * 3 + 2]);
      }
    }
    h = fnv_u64(h, quantize(chi2, 1000.0));
    for (size_t i = 0; i < N_POSES; i += 8) {
      h = fnv_u64(h, quantize(poses[i].x, 1000.0) ^ quantize(poses[i].y, 1000.0));
    }
  }
  free(h_mat);
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_slam_bench(5);
  uint64_t t1 = clock_ns();
  printf("RESULT b0465_pose_graph_slam_2d checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
