#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_CORR = 512, TRIALS = 800, SCENES = 4 };
static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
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

static inline uint64_t q_i64(double v, double scale) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v * scale + f64_of_bits(mb);
  return (uint64_t)(int64_t)(f64_to_bits(sh) - mb);
}

typedef struct {
  double x1, y1, x2, y2;
} Corr;

typedef struct {
  double h00, h01, h02, h10, h11, h12, h20, h21, h22;
} Homography;

static bool h_invert(Homography h, Homography *out) {
  double c00 = h.h11 * h.h22 - h.h12 * h.h21;
  double c01 = h.h12 * h.h20 - h.h10 * h.h22;
  double c02 = h.h10 * h.h21 - h.h11 * h.h20;
  double det = h.h00 * c00 + h.h01 * c01 + h.h02 * c02;
  if (fabs(det) < 1e-12) return false;
  double id = 1.0 / det;
  *out = (Homography){c00 * id, (h.h02 * h.h21 - h.h01 * h.h22) * id,
                      (h.h01 * h.h12 - h.h02 * h.h11) * id, c01 * id,
                      (h.h00 * h.h22 - h.h02 * h.h20) * id, (h.h02 * h.h10 - h.h00 * h.h12) * id,
                      c02 * id, (h.h01 * h.h20 - h.h00 * h.h21) * id,
                      (h.h00 * h.h11 - h.h01 * h.h10) * id};
  return true;
}

static bool solve_4pt(Corr c0, Corr c1, Corr c2, Corr c3, Homography *out) {
  Corr pts[4] = {c0, c1, c2, c3};
  double aug[72];
  for (size_t i = 0; i < 4; i++) {
    Corr p = pts[i];
    double *r0 = &aug[(2U * i) * 9U], *r1 = r0 + 9U;
    r0[0] = p.x1; r0[1] = p.y1; r0[2] = 1.0; r0[3] = r0[4] = r0[5] = 0.0;
    r0[6] = -p.x2 * p.x1; r0[7] = -p.x2 * p.y1; r0[8] = p.x2;
    r1[0] = r1[1] = r1[2] = 0.0; r1[3] = p.x1; r1[4] = p.y1; r1[5] = 1.0;
    r1[6] = -p.y2 * p.x1; r1[7] = -p.y2 * p.y1; r1[8] = p.y2;
  }
  for (size_t col = 0; col < 8; col++) {
    size_t piv = col;
    double mv = fabs(aug[col * 9U + col]);
    for (size_t r = col + 1U; r < 8; r++) {
      double v = fabs(aug[r * 9U + col]);
      if (v > mv) {
        mv = v;
        piv = r;
      }
    }
    if (mv < 1e-10) return false;
    if (piv != col) {
      for (size_t j = col; j < 9; j++) {
        double t = aug[col * 9U + j];
        aug[col * 9U + j] = aug[piv * 9U + j];
        aug[piv * 9U + j] = t;
      }
    }
    double id = 1.0 / aug[col * 9U + col];
    for (size_t j = col; j < 9; j++) aug[col * 9U + j] *= id;
    for (size_t r = 0; r < 8; r++) {
      if (r != col) {
        double fac = aug[r * 9U + col];
        if (fabs(fac) > 1e-15) {
          for (size_t j = col; j < 9; j++) aug[r * 9U + j] -= fac * aug[col * 9U + j];
        }
      }
    }
  }
  *out = (Homography){aug[8], aug[17], aug[26], aug[35], aug[44], aug[53], aug[62], aug[71], 1.0};
  return true;
}

int main(void) {
  uint64_t t0 = clock_ns();
  Corr corrs[N_CORR];
  uint64_t h = FNV_OFFSET;
  for (size_t s = 0; s < SCENES; s++) {
    double sf = (double)s * 0.05;
    Homography gt = {1.08 + sf, -0.14, 24.5 - sf * 10.0, 0.17, 0.96 - sf, -13.2, 0.0004, -0.0003,
                     1.0};
    uint64_t rng = 0xabcdef1234567890ULL ^ ((uint64_t)s * 997ULL);
    for (size_t i = 0; i < N_CORR; i++) {
      rng = splitmix64(rng);
      double x1 = (double)((int64_t)(rng % 50000ULL) - 25000) * 0.01;
      rng = splitmix64(rng);
      double y1 = (double)((int64_t)(rng % 50000ULL) - 25000) * 0.01;
      if ((i % 5U) < 3U) {
        double w = gt.h20 * x1 + gt.h21 * y1 + gt.h22;
        rng = splitmix64(rng);
        double nx = (double)((int64_t)(rng & 255ULL) - 128) * 0.004;
        rng = splitmix64(rng);
        double ny = (double)((int64_t)(rng & 255ULL) - 128) * 0.004;
        corrs[i] = (Corr){x1, y1, (gt.h00 * x1 + gt.h01 * y1 + gt.h02) / w + nx,
                          (gt.h10 * x1 + gt.h11 * y1 + gt.h12) / w + ny};
      } else {
        rng = splitmix64(rng);
        double x2 = (double)((int64_t)(rng % 60000ULL) - 30000) * 0.01;
        rng = splitmix64(rng);
        double y2 = (double)((int64_t)(rng % 60000ULL) - 30000) * 0.01;
        corrs[i] = (Corr){x1, y1, x2, y2};
      }
    }
    rng = 0x5555aaaa3333ccccULL + (uint64_t)s;
    size_t best_inl = 0;
    double best_err = 1e30;
    Homography bh = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (size_t tr = 0; tr < TRIALS; tr++) {
      rng = splitmix64(rng);
      size_t i0 = (size_t)(rng % N_CORR);
      rng = splitmix64(rng);
      size_t i1 = (size_t)(rng % N_CORR);
      rng = splitmix64(rng);
      size_t i2 = (size_t)(rng % N_CORR);
      rng = splitmix64(rng);
      size_t i3 = (size_t)(rng % N_CORR);
      if (i0 == i1 || i0 == i2 || i0 == i3 || i1 == i2 || i1 == i3 || i2 == i3) continue;
      Homography cand, inv_c;
      if (!solve_4pt(corrs[i0], corrs[i1], corrs[i2], corrs[i3], &cand)) continue;
      if (!h_invert(cand, &inv_c)) continue;
      size_t inl = 0;
      double esum = 0.0;
      for (size_t i = 0; i < N_CORR; i++) {
        Corr c = corrs[i];
        double w2 = cand.h20 * c.x1 + cand.h21 * c.y1 + cand.h22;
        double w1 = inv_c.h20 * c.x2 + inv_c.h21 * c.y2 + inv_c.h22;
        if (fabs(w2) > 1e-8 && fabs(w1) > 1e-8) {
          double px2 = (cand.h00 * c.x1 + cand.h01 * c.y1 + cand.h02) / w2;
          double py2 = (cand.h10 * c.x1 + cand.h11 * c.y1 + cand.h12) / w2;
          double px1 = (inv_c.h00 * c.x2 + inv_c.h01 * c.y2 + inv_c.h02) / w1;
          double py1 = (inv_c.h10 * c.x2 + inv_c.h11 * c.y2 + inv_c.h12) / w1;
          double d2 = (px2 - c.x2) * (px2 - c.x2) + (py2 - c.y2) * (py2 - c.y2) +
                      (px1 - c.x1) * (px1 - c.x1) + (py1 - c.y1) * (py1 - c.y1);
          if (d2 < 4.0) {
            inl++;
            esum += d2;
          }
        }
      }
      if (inl > best_inl || (inl == best_inl && esum < best_err)) {
        best_inl = inl;
        best_err = esum;
        bh = cand;
      }
    }
    h = (h ^ (uint64_t)best_inl ^ q_i64(bh.h00 + bh.h11, 100.0) ^ q_i64(bh.h02 + bh.h12, 10.0)) *
        FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0239_ransac_homography checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
