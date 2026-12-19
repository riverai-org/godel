#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 Domain 08 (`b0185_pentomino_nrook_dlx`): Pentomino 6x10 tiling exact cover and
   toroidal N-queens / N-rooks Knuth Algorithm X Dancing Links (DLX) solver. */

enum {
  MAX_COLS = 128,
  MAX_NODES = 20480
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static size_t dlx_init_sec(size_t n_primary, size_t n_total, uint32_t *restrict l,
                           uint32_t *restrict r, uint32_t *restrict u, uint32_t *restrict d,
                           uint32_t *restrict col, uint32_t *restrict col_sz) {
  for (size_t c = 0; c <= n_primary; c++) {
    l[c] = (uint32_t)(c == 0 ? n_primary : c - 1);
    r[c] = (uint32_t)(c == n_primary ? 0 : c + 1);
    u[c] = (uint32_t)c;
    d[c] = (uint32_t)c;
    col[c] = (uint32_t)c;
    col_sz[c] = 0;
  }
  for (size_t c = n_primary + 1; c <= n_total; c++) {
    l[c] = (uint32_t)c;
    r[c] = (uint32_t)c;
    u[c] = (uint32_t)c;
    d[c] = (uint32_t)c;
    col[c] = (uint32_t)c;
    col_sz[c] = 0;
  }
  return n_total + 1;
}

static size_t dlx_add_row(const size_t *restrict cols, size_t k, uint32_t *restrict l,
                          uint32_t *restrict r, uint32_t *restrict u, uint32_t *restrict d,
                          uint32_t *restrict col, uint32_t *restrict col_sz, size_t nsz0) {
  for (size_t i = 0; i < k; i++) {
    size_t idx = nsz0 + i;
    size_t prev = nsz0 + (i == 0 ? k - 1 : i - 1);
    size_t next = nsz0 + (i + 1 == k ? 0 : i + 1);
    size_t c = cols[i];
    l[idx] = (uint32_t)prev;
    r[idx] = (uint32_t)next;
    col[idx] = (uint32_t)c;
    u[idx] = u[c];
    d[idx] = (uint32_t)c;
    d[u[c]] = (uint32_t)idx;
    u[c] = (uint32_t)idx;
    col_sz[c]++;
  }
  return nsz0 + k;
}

static inline void dlx_cover(size_t c, uint32_t *restrict l, uint32_t *restrict r,
                             uint32_t *restrict u, uint32_t *restrict d,
                             const uint32_t *restrict col, uint32_t *restrict col_sz) {
  l[r[c]] = l[c];
  r[l[c]] = r[c];
  for (size_t i = d[c]; i != c; i = d[i]) {
    for (size_t j = r[i]; j != i; j = r[j]) {
      u[d[j]] = u[j];
      d[u[j]] = d[j];
      col_sz[col[j]]--;
    }
  }
}

static inline void dlx_uncover(size_t c, uint32_t *restrict l, uint32_t *restrict r,
                               uint32_t *restrict u, uint32_t *restrict d,
                               const uint32_t *restrict col, uint32_t *restrict col_sz) {
  for (size_t i = u[c]; i != c; i = u[i]) {
    for (size_t j = l[i]; j != i; j = l[j]) {
      col_sz[col[j]]++;
      u[d[j]] = (uint32_t)j;
      d[u[j]] = (uint32_t)j;
    }
  }
  l[r[c]] = (uint32_t)c;
  r[l[c]] = (uint32_t)c;
}

static void dlx_count(size_t depth, size_t max_depth, uint64_t sol_limit, uint64_t *restrict found,
                      uint64_t *restrict nodes, uint32_t *restrict l, uint32_t *restrict r,
                      uint32_t *restrict u, uint32_t *restrict d, const uint32_t *restrict col,
                      uint32_t *restrict col_sz) {
  size_t first = r[0];
  if (first == 0) {
    (*found)++;
    (*nodes)++;
    return;
  }
  size_t best_c = first;
  uint32_t best_sz = col_sz[first];
  for (size_t cur = r[first]; cur != 0 && best_sz > 1U; cur = r[cur]) {
    if (col_sz[cur] < best_sz) {
      best_sz = col_sz[cur];
      best_c = cur;
    }
  }
  (*nodes)++;
  if (best_sz == 0U) return;

  dlx_cover(best_c, l, r, u, d, col, col_sz);
  if (depth < max_depth) {
    for (size_t row_n = d[best_c]; row_n != best_c && *found < sol_limit; row_n = d[row_n]) {
      for (size_t j = r[row_n]; j != row_n; j = r[j]) dlx_cover(col[j], l, r, u, d, col, col_sz);
      dlx_count(depth + 1, max_depth, sol_limit, found, nodes, l, r, u, d, col, col_sz);
      for (size_t k = l[row_n]; k != row_n; k = l[k]) dlx_uncover(col[k], l, r, u, d, col, col_sz);
    }
  }
  dlx_uncover(best_c, l, r, u, d, col, col_sz);
}

static void build_pentomino_6x10(uint32_t *restrict l, uint32_t *restrict r, uint32_t *restrict u,
                                 uint32_t *restrict d, uint32_t *restrict col,
                                 uint32_t *restrict col_sz) {
  static const int32_t pr[60] = {
      0, 0, 1, 1, 2,  0, 0, 0, 0, 0,  0, 1, 2, 3, 3,  0, 1, 1, 2, 3,
      0, 0, 1, 1, 2,  0, 0, 0, 1, 2,  0, 0, 1, 1, 1,  0, 1, 2, 2, 2,
      0, 1, 1, 2, 2,  0, 1, 1, 1, 2,  0, 1, 1, 2, 3,  0, 0, 1, 2, 2,
  };
  static const int32_t pc[60] = {
      1, 2, 0, 1, 1,  0, 1, 2, 3, 4,  0, 0, 0, 0, 1,  1, 0, 1, 0, 0,
      0, 1, 0, 1, 0,  0, 1, 2, 1, 1,  0, 2, 0, 1, 2,  0, 0, 0, 1, 2,
      0, 0, 1, 1, 2,  1, 0, 1, 2, 1,  1, 0, 1, 1, 1,  0, 1, 1, 1, 2,
  };
  const int32_t rows = 6, cols = 10;
  size_t nsz = dlx_init_sec(72, 72, l, r, u, d, col, col_sz);
  size_t row_cols[8];
  int32_t or_r[5], or_c[5];
  uint64_t seen_or[8];

  for (size_t p = 0; p < 12; p++) {
    size_t n_seen = 0;
    for (size_t orient = 0; orient < 8; orient++) {
      bool flip = (orient >> 2) != 0;
      size_t rot = orient & 3U;
      int32_t min_r = 100, min_c = 100;
      for (size_t k = 0; k < 5; k++) {
        int32_t rr = pr[p * 5 + k];
        int32_t cc = flip ? -pc[p * 5 + k] : pc[p * 5 + k];
        for (size_t rt = 0; rt < rot; rt++) {
          int32_t nr = cc, nc = -rr;
          rr = nr;
          cc = nc;
        }
        or_r[k] = rr;
        or_c[k] = cc;
        if (rr < min_r) min_r = rr;
        if (cc < min_c) min_c = cc;
      }
      uint64_t sig = 0;
      int32_t max_r = 0, max_c = 0;
      for (size_t k = 0; k < 5; k++) {
        int32_t nr = or_r[k] - min_r, nc = or_c[k] - min_c;
        or_r[k] = nr;
        or_c[k] = nc;
        if (nr > max_r) max_r = nr;
        if (nc > max_c) max_c = nc;
        sig |= 1ULL << (nr * 5 + nc);
      }
      bool dup = false;
      for (size_t s = 0; s < n_seen; s++) {
        if (seen_or[s] == sig) {
          dup = true;
          break;
        }
      }
      if (dup) continue;
      seen_or[n_seen++] = sig;
      int32_t r_lim = (p == 9) ? 2 : (rows - max_r);
      int32_t c_lim = (p == 9) ? 4 : (cols - max_c);
      for (int32_t br = 0; br < r_lim; br++) {
        for (int32_t bc = 0; bc < c_lim; bc++) {
          row_cols[0] = 1 + p;
          for (size_t k = 0; k < 5; k++) {
            row_cols[1 + k] = 13 + (size_t)((br + or_r[k]) * cols + (bc + or_c[k]));
          }
          nsz = dlx_add_row(row_cols, 6, l, r, u, d, col, col_sz, nsz);
        }
      }
    }
  }
}

static void solve_torus_nqueens(size_t n, uint32_t *restrict l, uint32_t *restrict r,
                                uint32_t *restrict u, uint32_t *restrict d, uint32_t *restrict col,
                                uint32_t *restrict col_sz, uint64_t *restrict out_sols,
                                uint64_t *restrict out_nodes) {
  size_t nsz = dlx_init_sec(4 * n, 4 * n, l, r, u, d, col, col_sz);
  size_t row_cols[4];
  for (size_t rr = 0; rr < n; rr++) {
    for (size_t cc = 0; cc < n; cc++) {
      row_cols[0] = 1 + rr;
      row_cols[1] = 1 + n + cc;
      row_cols[2] = 1 + 2 * n + ((rr + cc) % n);
      row_cols[3] = 1 + 3 * n + ((rr + n - cc) % n);
      nsz = dlx_add_row(row_cols, 4, l, r, u, d, col, col_sz, nsz);
    }
  }
  uint64_t found = 0, nodes = 0;
  dlx_count(0, n, 1000000ULL, &found, &nodes, l, r, u, d, col, col_sz);
  *out_sols = found;
  *out_nodes = nodes;
}

int main(void) {
  uint32_t *l = (uint32_t *)calloc(MAX_NODES, sizeof(uint32_t));
  uint32_t *r = (uint32_t *)calloc(MAX_NODES, sizeof(uint32_t));
  uint32_t *u = (uint32_t *)calloc(MAX_NODES, sizeof(uint32_t));
  uint32_t *d = (uint32_t *)calloc(MAX_NODES, sizeof(uint32_t));
  uint32_t *col = (uint32_t *)calloc(MAX_NODES, sizeof(uint32_t));
  uint32_t *col_sz = (uint32_t *)calloc(MAX_COLS, sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;

  build_pentomino_6x10(l, r, u, d, col, col_sz);
  uint64_t p_sols = 0, p_nodes = 0;
  dlx_count(0, 12, 20ULL, &p_sols, &p_nodes, l, r, u, d, col, col_sz);
  checksum = fnv_mix(fnv_mix(checksum, p_sols), p_nodes);

  uint64_t s7 = 0, n7 = 0, s11 = 0, n11 = 0, s13 = 0, n13 = 0;
  solve_torus_nqueens(7, l, r, u, d, col, col_sz, &s7, &n7);
  solve_torus_nqueens(11, l, r, u, d, col, col_sz, &s11, &n11);
  solve_torus_nqueens(13, l, r, u, d, col, col_sz, &s13, &n13);
  checksum = fnv_mix(fnv_mix(checksum, s7), n7);
  checksum = fnv_mix(fnv_mix(checksum, s11), n11);
  checksum = fnv_mix(fnv_mix(checksum, s13), n13);
  uint64_t t1 = clock_ns();

  printf("RESULT b0185_pentomino_nrook_dlx checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(l);
  free(r);
  free(u);
  free(d);
  free(col);
  free(col_sz);
  return 0;
}
