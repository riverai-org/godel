#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_PTS 8192
#define GRID 16
#define N_CELLS 4096
#define DOMAIN 16.0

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static inline size_t clamp_coord(double v, double inv_cell) {
  const double MAGIC_ROUND = 6755399441055744.0;
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = (v * inv_cell - 0.5) + MAGIC_ROUND;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  int64_t k = (int64_t)(bits - MAGIC_BITS);
  if (k < 0) return 0;
  if (k >= GRID) return GRID - 1;
  return (size_t)k;
}

typedef struct {
  double *px, *py, *pz;
  uint32_t *cell_ptr, *cell_pts;
  uint8_t *pt_cx, *pt_cy, *pt_cz;
} GridIndex;

static size_t range_query(const GridIndex *restrict g, size_t idx, double eps2,
                          uint32_t *restrict out) {
  double x0 = g->px[idx], y0 = g->py[idx], z0 = g->pz[idx];
  size_t cx = g->pt_cx[idx], cy = g->pt_cy[idx], cz = g->pt_cz[idx];
  size_t x_lo = cx > 0 ? cx - 1 : 0, x_hi = cx + 1 < GRID ? cx + 1 : GRID - 1;
  size_t y_lo = cy > 0 ? cy - 1 : 0, y_hi = cy + 1 < GRID ? cy + 1 : GRID - 1;
  size_t z_lo = cz > 0 ? cz - 1 : 0, z_hi = cz + 1 < GRID ? cz + 1 : GRID - 1;
  size_t cnt = 0;
  for (size_t gx = x_lo; gx <= x_hi; gx++) {
    for (size_t gy = y_lo; gy <= y_hi; gy++) {
      for (size_t gz = z_lo; gz <= z_hi; gz++) {
        size_t cid = (gx * GRID + gy) * GRID + gz;
        size_t lo = g->cell_ptr[cid], hi = g->cell_ptr[cid + 1];
        for (size_t p = lo; p < hi; p++) {
          size_t j = g->cell_pts[p];
          double dx = x0 - g->px[j], dy = y0 - g->py[j], dz = z0 - g->pz[j];
          if (dx * dx + dy * dy + dz * dz <= eps2) out[cnt++] = (uint32_t)j;
        }
      }
    }
  }
  return cnt;
}

static uint64_t run_dbscan(const GridIndex *restrict g, double eps, size_t min_pts,
                           int32_t *restrict label, uint32_t *restrict queue,
                           uint32_t *restrict nbrs, uint32_t *restrict sub_nbrs) {
  double eps2 = eps * eps;
  for (size_t i = 0; i < N_PTS; i++) label[i] = -1;
  int32_t cluster_id = 0;
  uint64_t core_cnt = 0, noise_cnt = 0;
  for (size_t i = 0; i < N_PTS; i++) {
    if (label[i] != -1) continue;
    size_t n_cnt = range_query(g, i, eps2, nbrs);
    if (n_cnt < min_pts) {
      label[i] = 0;
      noise_cnt++;
      continue;
    }
    cluster_id++;
    core_cnt++;
    label[i] = cluster_id;
    size_t q_head = 0, q_tail = 0;
    for (size_t k = 0; k < n_cnt; k++) {
      size_t nb = nbrs[k];
      if (nb != i && label[nb] <= 0) {
        if (label[nb] == 0) noise_cnt--;
        label[nb] = cluster_id;
        queue[q_tail++] = (uint32_t)nb;
      }
    }
    while (q_head < q_tail) {
      size_t cur = queue[q_head++];
      size_t sn = range_query(g, cur, eps2, sub_nbrs);
      if (sn >= min_pts) {
        core_cnt++;
        for (size_t k = 0; k < sn; k++) {
          size_t nb = sub_nbrs[k];
          if (label[nb] <= 0) {
            if (label[nb] == 0) noise_cnt--;
            label[nb] = cluster_id;
            queue[q_tail++] = (uint32_t)nb;
          }
        }
      }
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  h = fnv_mix(h, (uint64_t)(int64_t)cluster_id);
  h = fnv_mix(h, core_cnt);
  h = fnv_mix(h, noise_cnt);
  for (size_t i = 0; i < N_PTS; i++) h = fnv_mix(h, (uint64_t)(int64_t)label[i]);
  return h;
}

int main(void) {
  GridIndex g;
  g.px = (double *)malloc(N_PTS * sizeof(double));
  g.py = (double *)malloc(N_PTS * sizeof(double));
  g.pz = (double *)malloc(N_PTS * sizeof(double));
  g.pt_cx = (uint8_t *)malloc(N_PTS);
  g.pt_cy = (uint8_t *)malloc(N_PTS);
  g.pt_cz = (uint8_t *)malloc(N_PTS);
  g.cell_ptr = (uint32_t *)calloc(N_CELLS + 1, sizeof(uint32_t));
  g.cell_pts = (uint32_t *)malloc(N_PTS * sizeof(uint32_t));

  uint64_t rng = 0x0609db5c00112233ULL;
  for (size_t i = 0; i < N_PTS; i++) {
    if (i % 10 == 0) {
      rng = splitmix64(rng); g.px[i] = u01(rng) * DOMAIN;
      rng = splitmix64(rng); g.py[i] = u01(rng) * DOMAIN;
      rng = splitmix64(rng); g.pz[i] = u01(rng) * DOMAIN;
    } else {
      size_t cl = i % 16;
      double cx = 2.0 + (double)((cl & 3) * 4);
      double cy = 2.0 + (double)(((cl >> 2) & 1) * 8);
      double cz = 3.0 + (double)((cl >> 3) * 9);
      rng = splitmix64(rng); double dx = u01(rng);
      rng = splitmix64(rng); double dy = u01(rng);
      rng = splitmix64(rng); double dz = u01(rng);
      double x0 = cx + (dx - 0.5) * 2.1;
      double y0 = cy + (dy - 0.5) * 2.1;
      double z0 = cz + (dz - 0.5) * 2.1;
      g.px[i] = x0 < 0.01 ? 0.01 : (x0 > 15.99 ? 15.99 : x0);
      g.py[i] = y0 < 0.01 ? 0.01 : (y0 > 15.99 ? 15.99 : y0);
      g.pz[i] = z0 < 0.01 ? 0.01 : (z0 > 15.99 ? 15.99 : z0);
    }
  }
  uint32_t *cell_cnt = (uint32_t *)calloc(N_CELLS, sizeof(uint32_t));
  double inv_cell = (double)GRID / DOMAIN;
  for (size_t i = 0; i < N_PTS; i++) {
    size_t cx = clamp_coord(g.px[i], inv_cell);
    size_t cy = clamp_coord(g.py[i], inv_cell);
    size_t cz = clamp_coord(g.pz[i], inv_cell);
    g.pt_cx[i] = (uint8_t)cx; g.pt_cy[i] = (uint8_t)cy; g.pt_cz[i] = (uint8_t)cz;
    cell_cnt[(cx * GRID + cy) * GRID + cz]++;
  }
  for (size_t c = 0; c < N_CELLS; c++) g.cell_ptr[c + 1] = g.cell_ptr[c] + cell_cnt[c];
  uint32_t *cur = (uint32_t *)malloc(N_CELLS * sizeof(uint32_t));
  memcpy(cur, g.cell_ptr, N_CELLS * sizeof(uint32_t));
  for (size_t i = 0; i < N_PTS; i++) {
    size_t cid = ((size_t)g.pt_cx[i] * GRID + g.pt_cy[i]) * GRID + g.pt_cz[i];
    g.cell_pts[cur[cid]++] = (uint32_t)i;
  }
  free(cell_cnt); free(cur);

  int32_t *label = (int32_t *)malloc(N_PTS * sizeof(int32_t));
  uint32_t *queue = (uint32_t *)malloc(N_PTS * sizeof(uint32_t));
  uint32_t *nbrs = (uint32_t *)malloc(N_PTS * sizeof(uint32_t));
  uint32_t *sub_nbrs = (uint32_t *)malloc(N_PTS * sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, run_dbscan(&g, 0.55, 8, label, queue, nbrs, sub_nbrs));
  checksum = fnv_mix(checksum, run_dbscan(&g, 0.72, 10, label, queue, nbrs, sub_nbrs));
  checksum = fnv_mix(checksum, run_dbscan(&g, 0.88, 12, label, queue, nbrs, sub_nbrs));
  uint64_t t1 = clock_ns();

  printf("RESULT b0300_dbscan_spatial_grid checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g.px); free(g.py); free(g.pz); free(g.pt_cx); free(g.pt_cy); free(g.pt_cz);
  free(g.cell_ptr); free(g.cell_pts); free(label); free(queue); free(nbrs); free(sub_nbrs);
  return 0;
}
