#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const double R_EARTH_M = 6371008.8;
static const double DEG_TO_RAD = 0.017453292519943295;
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

static inline int64_t floor_i64(double x) {
  int64_t k = round_nearest_i64(x);
  return (double)k > x ? k - 1 : k;
}

static inline uint64_t quantize(double v, double scale) {
  return (uint64_t)round_nearest_i64(v * scale);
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

typedef struct {
  double lat, lon, cos_lat;
} GeoPt;

static inline double haversine_m(GeoPt a, GeoPt b) {
  double dlat = b.lat - a.lat;
  double dlon = b.lon - a.lon;
  double sh = sin(0.5 * dlat);
  double sl = sin(0.5 * dlon);
  double h = sh * sh + a.cos_lat * b.cos_lat * sl * sl;
  double hc = h > 1.0 ? 1.0 : (h < 0.0 ? 0.0 : h);
  return 2.0 * R_EARTH_M * atan2(sqrt(hc), sqrt(1.0 - hc));
}

static inline double equirect_m(GeoPt a, GeoPt b) {
  double x = (b.lon - a.lon) * 0.5 * (a.cos_lat + b.cos_lat);
  double y = b.lat - a.lat;
  return R_EARTH_M * sqrt(x * x + y * y);
}

static uint64_t spatial_grid_join(size_t n_pts, size_t grid_w, size_t grid_h, double radius_m,
                                  size_t rounds) {
  const double lat_min = 34.0 * DEG_TO_RAD;
  const double lat_max = 42.0 * DEG_TO_RAD;
  const double lon_min = -124.0 * DEG_TO_RAD;
  const double lon_max = -114.0 * DEG_TO_RAD;
  const double inv_dlat = (double)(int64_t)grid_h / (lat_max - lat_min);
  const double inv_dlon = (double)(int64_t)grid_w / (lon_max - lon_min);
  const size_t cells = grid_w * grid_h;
  GeoPt *restrict pts = (GeoPt *)malloc(n_pts * sizeof(GeoPt));
  size_t *restrict cell_id = (size_t *)malloc(n_pts * sizeof(size_t));
  size_t *restrict counts = (size_t *)malloc(cells * sizeof(size_t));
  size_t *restrict offsets = (size_t *)malloc((cells + 1) * sizeof(size_t));
  size_t *restrict cursor = (size_t *)malloc(cells * sizeof(size_t));
  size_t *restrict order = (size_t *)malloc(n_pts * sizeof(size_t));
  uint64_t rng = 0x90609e0671d00006ULL;
  uint64_t h = FNV_OFFSET;
  const double eq_thresh = radius_m * 1.03;
  for (size_t r = 0; r < rounds; r++) {
    memset(counts, 0, cells * sizeof(size_t));
    for (size_t i = 0; i < n_pts; i++) {
      rng = splitmix64(rng);
      double lat = lat_min + rand_u01(rng) * (lat_max - lat_min);
      rng = splitmix64(rng);
      double lon = lon_min + rand_u01(rng) * (lon_max - lon_min);
      pts[i].lat = lat;
      pts[i].lon = lon;
      pts[i].cos_lat = cos(lat);
      int64_t cy = floor_i64((lat - lat_min) * inv_dlat + 1.0e-9);
      int64_t cx = floor_i64((lon - lon_min) * inv_dlon + 1.0e-9);
      if (cy < 0) cy = 0;
      else if (cy >= (int64_t)grid_h) cy = (int64_t)grid_h - 1;
      if (cx < 0) cx = 0;
      else if (cx >= (int64_t)grid_w) cx = (int64_t)grid_w - 1;
      size_t cid = (size_t)cy * grid_w + (size_t)cx;
      cell_id[i] = cid;
      counts[cid]++;
    }
    size_t sum = 0;
    for (size_t c = 0; c < cells; c++) {
      offsets[c] = sum;
      cursor[c] = sum;
      sum += counts[c];
    }
    offsets[cells] = sum;
    for (size_t i = 0; i < n_pts; i++) {
      size_t cid = cell_id[i];
      order[cursor[cid]++] = i;
    }
    uint64_t pair_count = 0;
    double dist_sum = 0.0;
    double eq_diff_sum = 0.0;
    for (size_t cy = 0; cy < grid_h; cy++) {
      size_t y_lo = cy > 0 ? cy - 1 : 0;
      size_t y_hi = cy + 1 < grid_h ? cy + 1 : grid_h - 1;
      for (size_t cx = 0; cx < grid_w; cx++) {
        size_t x_lo = cx > 0 ? cx - 1 : 0;
        size_t x_hi = cx + 1 < grid_w ? cx + 1 : grid_w - 1;
        size_t c0 = cy * grid_w + cx;
        size_t s0 = offsets[c0], e0 = offsets[c0 + 1];
        for (size_t idx0 = s0; idx0 < e0; idx0++) {
          size_t i = order[idx0];
          GeoPt pi = pts[i];
          for (size_t ny = y_lo; ny <= y_hi; ny++) {
            for (size_t nx = x_lo; nx <= x_hi; nx++) {
              size_t c1 = ny * grid_w + nx;
              if (c1 < c0) continue;
              size_t s1 = offsets[c1], e1 = offsets[c1 + 1];
              size_t start1 = (c1 == c0) ? idx0 + 1 : s1;
              for (size_t idx1 = start1; idx1 < e1; idx1++) {
                size_t j = order[idx1];
                GeoPt pj = pts[j];
                double deq = equirect_m(pi, pj);
                if (deq <= eq_thresh) {
                  double dh = haversine_m(pi, pj);
                  if (dh <= radius_m) {
                    pair_count++;
                    dist_sum += dh;
                    eq_diff_sum += fabs(dh - deq);
                  }
                }
              }
            }
          }
        }
      }
    }
    h = fnv_u64(h, pair_count);
    h = fnv_u64(h, quantize(dist_sum * 0.001, 10.0));
    h = fnv_u64(h, quantize(eq_diff_sum, 10.0));
  }
  free(pts);
  free(cell_id);
  free(counts);
  free(offsets);
  free(cursor);
  free(order);
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = spatial_grid_join(6000, 64, 64, 18000.0, 5);
  uint64_t t1 = clock_ns();
  printf("RESULT b0454_haversine_grid_join checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
