#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static const double SQRT3 = 1.7320508075688772;
static const double INV_SQRT3 = 0.5773502691896257;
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

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double rand_u01(uint64_t rng) {
  return (double)(int64_t)((rng >> 11) & 1048575ULL) * 0.00000095367431640625;
}

static inline int64_t i64_abs(int64_t a) { return a < 0 ? -a : a; }

typedef struct {
  int64_t q, r;
} Hex;

static inline int64_t hex_dist(Hex a, Hex b) {
  int64_t dq = a.q - b.q, dr = a.r - b.r, ds = -dq - dr;
  return (i64_abs(dq) + i64_abs(dr) + i64_abs(ds)) / 2;
}

static inline uint64_t hex_hash(Hex h) {
  return ((uint64_t)h.q * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)h.r * 0xbf58476d1ce4e5b9ULL);
}

static inline Hex xy_to_hex(double x, double y, double inv_size) {
  double fq = (INV_SQRT3 * x - 0.3333333333333333 * y) * inv_size;
  double fr = (0.6666666666666666 * y) * inv_size;
  double fs = -fq - fr;
  int64_t rq = round_nearest_i64(fq);
  int64_t rr = round_nearest_i64(fr);
  int64_t rs = round_nearest_i64(fs);
  double dq = fabs((double)rq - fq);
  double dr = fabs((double)rr - fr);
  double ds = fabs((double)rs - fs);
  if (dq > dr && dq > ds) rq = -rr - rs;
  else if (dr > ds) rr = -rq - rs;
  return (Hex){rq, rr};
}

static void hex_kring_hash(Hex center, int64_t radius, const int64_t *restrict dq,
                           const int64_t *restrict dr, uint64_t *restrict cnt_out,
                           uint64_t *restrict acc_out) {
  uint64_t acc = hex_hash(center);
  uint64_t cnt = 1ULL;
  for (int64_t ring = 1; ring <= radius; ring++) {
    Hex cur = {center.q + dq[4] * ring, center.r + dr[4] * ring};
    for (size_t side = 0; side < 6; side++) {
      for (int64_t step = 0; step < ring; step++) {
        acc ^= hex_hash(cur) + (uint64_t)hex_dist(cur, center);
        cnt++;
        cur.q += dq[side];
        cur.r += dr[side];
      }
    }
  }
  *cnt_out = cnt;
  *acc_out = acc;
}

static inline bool point_in_poly(double px, double py, const double *restrict vx,
                                 const double *restrict vy, size_t nv) {
  bool inside = false;
  size_t j = nv - 1;
  for (size_t i = 0; i < nv; i++) {
    double yi = vy[i], yj = vy[j];
    if ((yi > py) != (yj > py)) {
      double x_int = vx[i] + ((py - yi) * (vx[j] - vx[i])) / (yj - yi);
      if (px < x_int) inside = !inside;
    }
    j = i;
  }
  return inside;
}

static void hex_polyfill(const double *restrict vx, const double *restrict vy, size_t nv,
                         double hex_size, uint64_t *restrict cnt_out, uint64_t *restrict xor_out) {
  double inv_s = 1.0 / hex_size;
  int64_t q_min = 1000000, q_max = -1000000, r_min = 1000000, r_max = -1000000;
  for (size_t i = 0; i < nv; i++) {
    Hex hx = xy_to_hex(vx[i], vy[i], inv_s);
    if (hx.q < q_min) q_min = hx.q;
    if (hx.q > q_max) q_max = hx.q;
    if (hx.r < r_min) r_min = hx.r;
    if (hx.r > r_max) r_max = hx.r;
  }
  uint64_t count = 0, xacc = 0;
  for (int64_t r = r_min - 1; r <= r_max + 1; r++) {
    for (int64_t q = q_min - 1; q <= q_max + 1; q++) {
      double cx = hex_size * (SQRT3 * (double)q + 0.5 * SQRT3 * (double)r);
      double cy = hex_size * (1.5 * (double)r);
      if (point_in_poly(cx, cy, vx, vy, nv)) {
        count++;
        xacc ^= hex_hash((Hex){q, r});
      }
    }
  }
  *cnt_out = count;
  *xor_out = xacc;
}

static uint64_t run_hex_bench(size_t n_polys) {
  static const int64_t dq[6] = {1, 1, 0, -1, -1, 0};
  static const int64_t dr[6] = {0, -1, -1, 0, 1, 1};
  double vx[10], vy[10];
  uint64_t rng = 0x91204e8000000012ULL;
  uint64_t h = FNV_OFFSET;
  const double hex_size = 1.8;
  const double inv_s = 1.0 / hex_size;
  for (size_t p = 0; p < n_polys; p++) {
    rng = splitmix64(rng);
    double cx = (rand_u01(rng) - 0.5) * 400.0;
    rng = splitmix64(rng);
    double cy = (rand_u01(rng) - 0.5) * 400.0;
    rng = splitmix64(rng);
    double base_r = 24.0 + rand_u01(rng) * 18.0;
    rng = splitmix64(rng);
    double rot = rand_u01(rng) * 6.283185307179586;
    size_t nv = 7 + (p % 3);
    for (size_t k = 0; k < nv; k++) {
      rng = splitmix64(rng);
      double ang = rot + ((double)(int64_t)k * 6.283185307179586) / (double)(int64_t)nv;
      double rad = base_r * (0.65 + 0.55 * rand_u01(rng));
      vx[k] = cx + rad * cos(ang);
      vy[k] = cy + rad * sin(ang);
    }
    uint64_t p_cnt = 0, p_xor = 0, k_cnt = 0, k_xor = 0;
    hex_polyfill(vx, vy, nv, hex_size, &p_cnt, &p_xor);
    Hex c_hex = xy_to_hex(cx, cy, inv_s);
    hex_kring_hash(c_hex, 8, dq, dr, &k_cnt, &k_xor);
    h = fnv_u64(h, p_cnt ^ k_cnt);
    h = fnv_u64(h, p_xor ^ k_xor);
  }
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_hex_bench(2000);
  uint64_t t1 = clock_ns();
  printf("RESULT b0456_hex_grid_kring_polyfill checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
