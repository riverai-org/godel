#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 08 (`b0184_sudoku_dlx_exact_cover`): Knuth Algorithm X Dancing Links (DLX)
   exact-cover solver on classic hard 9x9 Sudokus and 16x16 Hexadoku grids. */

enum {
  MAX_COLS = 1025,
  MAX_NODES = 20480,
  ROUNDS = 24
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static size_t dlx_init(size_t ncols, uint32_t *restrict l, uint32_t *restrict r,
                       uint32_t *restrict u, uint32_t *restrict d, uint32_t *restrict col,
                       uint32_t *restrict col_sz) {
  for (size_t c = 0; c <= ncols; c++) {
    l[c] = (uint32_t)(c == 0 ? ncols : c - 1);
    r[c] = (uint32_t)(c == ncols ? 0 : c + 1);
    u[c] = (uint32_t)c;
    d[c] = (uint32_t)c;
    col[c] = (uint32_t)c;
    col_sz[c] = 0U;
  }
  return ncols + 1;
}

static size_t dlx_add_row4(uint32_t rtag, size_t c0, size_t c1, size_t c2, size_t c3,
                           uint32_t *restrict l, uint32_t *restrict r, uint32_t *restrict u,
                           uint32_t *restrict d, uint32_t *restrict col, uint32_t *restrict row_id,
                           uint32_t *restrict col_sz, size_t nsz0) {
  size_t ns[4] = {nsz0, nsz0 + 1, nsz0 + 2, nsz0 + 3};
  size_t cs[4] = {c0, c1, c2, c3};
  for (size_t k = 0; k < 4; k++) {
    size_t idx = ns[k], c = cs[k];
    r[idx] = (uint32_t)ns[(k + 1) & 3U];
    l[idx] = (uint32_t)ns[(k + 3) & 3U];
    col[idx] = (uint32_t)c;
    row_id[idx] = rtag;
    u[idx] = u[c];
    d[idx] = (uint32_t)c;
    d[u[c]] = (uint32_t)idx;
    u[c] = (uint32_t)idx;
    col_sz[c]++;
  }
  return nsz0 + 4;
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

static bool dlx_search(size_t depth, size_t max_depth, uint32_t *restrict l, uint32_t *restrict r,
                       uint32_t *restrict u, uint32_t *restrict d, const uint32_t *restrict col,
                       const uint32_t *restrict row_id, uint32_t *restrict col_sz,
                       uint32_t *restrict sol, uint64_t *restrict out_nodes) {
  size_t first = r[0];
  if (first == 0) {
    *out_nodes = 1ULL;
    return true;
  }
  size_t best_c = first;
  uint32_t best_sz = col_sz[first];
  for (size_t cur = r[first]; cur != 0 && best_sz > 1U; cur = r[cur]) {
    if (col_sz[cur] < best_sz) {
      best_sz = col_sz[cur];
      best_c = cur;
    }
  }
  if (best_sz == 0U) {
    *out_nodes = 1ULL;
    return false;
  }

  uint64_t nodes = 1ULL;
  dlx_cover(best_c, l, r, u, d, col, col_sz);
  bool found = false;
  if (depth < max_depth) {
    for (size_t row_n = d[best_c]; row_n != best_c; row_n = d[row_n]) {
      sol[depth] = row_id[row_n];
      for (size_t j = r[row_n]; j != row_n; j = r[j]) dlx_cover(col[j], l, r, u, d, col, col_sz);
      uint64_t sub = 0;
      bool ok = dlx_search(depth + 1, max_depth, l, r, u, d, col, row_id, col_sz, sol, &sub);
      nodes += sub;
      if (ok) {
        found = true;
        break;
      }
      for (size_t k = l[row_n]; k != row_n; k = l[k]) dlx_uncover(col[k], l, r, u, d, col, col_sz);
    }
  }
  dlx_uncover(best_c, l, r, u, d, col, col_sz);
  *out_nodes = nodes;
  return found;
}

static void solve_sudoku_dlx(size_t n, size_t box_n, const uint8_t *restrict clues,
                             uint32_t *restrict l, uint32_t *restrict r, uint32_t *restrict u,
                             uint32_t *restrict d, uint32_t *restrict col,
                             uint32_t *restrict row_id, uint32_t *restrict col_sz,
                             uint32_t *restrict sol, uint8_t *restrict grid,
                             uint64_t *restrict out_h, uint64_t *restrict out_nodes) {
  size_t n2 = n * n;
  size_t nsz = dlx_init(4 * n2, l, r, u, d, col, col_sz);
  for (size_t rr = 0; rr < n; rr++) {
    for (size_t cc = 0; cc < n; cc++) {
      size_t clue = clues[rr * n + cc];
      size_t d_lo = clue == 0 ? 0 : clue - 1;
      size_t d_hi = clue == 0 ? n : clue;
      size_t b = (rr / box_n) * box_n + (cc / box_n);
      for (size_t dg = d_lo; dg < d_hi; dg++) {
        size_t c0 = 1 + rr * n + cc;
        size_t c1 = 1 + n2 + rr * n + dg;
        size_t c2 = 1 + 2 * n2 + cc * n + dg;
        size_t c3 = 1 + 3 * n2 + b * n + dg;
        uint32_t tag = (uint32_t)((rr * n + cc) * n + dg);
        nsz = dlx_add_row4(tag, c0, c1, c2, c3, l, r, u, d, col, row_id, col_sz, nsz);
      }
    }
  }
  uint64_t nodes = 0;
  bool ok = dlx_search(0, n2, l, r, u, d, col, row_id, col_sz, sol, &nodes);
  *out_nodes = nodes;
  if (!ok) {
    *out_h = 0;
    return;
  }
  for (size_t k = 0; k < n2; k++) {
    size_t tag = sol[k];
    grid[tag / n] = (uint8_t)((tag % n) + 1);
  }
  uint64_t h = FNV_OFFSET;
  for (size_t i = 0; i < n2; i++) h = fnv_mix(h, grid[i]);
  *out_h = h;
}

static void load_hard_9x9(size_t which, uint8_t *restrict clues) {
  memset(clues, 0, 81);
  if (which == 0) {
    clues[0] = 8; clues[11] = 3; clues[12] = 6; clues[19] = 7; clues[22] = 9;
    clues[24] = 2; clues[28] = 5; clues[32] = 7; clues[40] = 4; clues[41] = 5;
    clues[42] = 7; clues[48] = 1; clues[52] = 3; clues[56] = 1; clues[61] = 6;
    clues[62] = 8; clues[65] = 8; clues[66] = 5; clues[70] = 1; clues[73] = 9;
    clues[78] = 4;
  } else if (which == 1) {
    clues[0] = 1; clues[5] = 7; clues[7] = 9; clues[10] = 3; clues[13] = 2;
    clues[17] = 8; clues[20] = 9; clues[21] = 6; clues[24] = 5; clues[29] = 5;
    clues[30] = 3; clues[33] = 9; clues[37] = 1; clues[40] = 8; clues[44] = 2;
    clues[45] = 6; clues[50] = 4; clues[54] = 3; clues[61] = 1; clues[64] = 4;
    clues[71] = 7; clues[74] = 7; clues[78] = 3;
  } else if (which == 2) {
    clues[7] = 3; clues[8] = 9; clues[13] = 1; clues[16] = 5; clues[20] = 3;
    clues[22] = 5; clues[24] = 8; clues[29] = 8; clues[31] = 9; clues[35] = 6;
    clues[37] = 7; clues[42] = 2; clues[45] = 1; clues[48] = 4; clues[56] = 9;
    clues[58] = 8; clues[61] = 5; clues[64] = 2; clues[69] = 6; clues[72] = 4;
    clues[75] = 7;
  } else {
    clues[3] = 8; clues[5] = 1; clues[16] = 4; clues[17] = 3; clues[18] = 5;
    clues[31] = 7; clues[33] = 8; clues[42] = 1; clues[46] = 2; clues[49] = 3;
    clues[54] = 6; clues[61] = 7; clues[62] = 5; clues[65] = 3; clues[66] = 4;
    clues[75] = 2; clues[78] = 6;
  }
}

static void load_hexadoku_16x16(size_t variant, uint8_t *restrict clues) {
  for (size_t r = 0; r < 16; r++) {
    for (size_t c = 0; c < 16; c++) {
      uint8_t val = (uint8_t)(((r * 4 + (r / 4) + c + variant) % 16) + 1);
      bool keep = ((r * 17 + c * 31 + variant * 13) % 11) < 5;
      clues[r * 16 + c] = keep ? val : 0U;
    }
  }
}

int main(void) {
  uint32_t *l = (uint32_t *)calloc(MAX_NODES, sizeof(uint32_t));
  uint32_t *r = (uint32_t *)calloc(MAX_NODES, sizeof(uint32_t));
  uint32_t *u = (uint32_t *)calloc(MAX_NODES, sizeof(uint32_t));
  uint32_t *d = (uint32_t *)calloc(MAX_NODES, sizeof(uint32_t));
  uint32_t *col = (uint32_t *)calloc(MAX_NODES, sizeof(uint32_t));
  uint32_t *row_id = (uint32_t *)calloc(MAX_NODES, sizeof(uint32_t));
  uint32_t *col_sz = (uint32_t *)calloc(MAX_COLS, sizeof(uint32_t));
  uint32_t *sol = (uint32_t *)calloc(256, sizeof(uint32_t));
  uint8_t *clues = (uint8_t *)calloc(256, sizeof(uint8_t));
  uint8_t *grid = (uint8_t *)calloc(256, sizeof(uint8_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    for (size_t w = 0; w < 4; w++) {
      load_hard_9x9(w, clues);
      uint64_t gh = 0, nd = 0;
      solve_sudoku_dlx(9, 3, clues, l, r, u, d, col, row_id, col_sz, sol, grid, &gh, &nd);
      checksum = fnv_mix(fnv_mix(checksum, gh), nd);
    }
    load_hexadoku_16x16(rd, clues);
    uint64_t hh = 0, hnd = 0;
    solve_sudoku_dlx(16, 4, clues, l, r, u, d, col, row_id, col_sz, sol, grid, &hh, &hnd);
    checksum = fnv_mix(fnv_mix(checksum, hh), hnd);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0184_sudoku_dlx_exact_cover checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(l);
  free(r);
  free(u);
  free(d);
  free(col);
  free(row_id);
  free(col_sz);
  free(sol);
  free(clues);
  free(grid);
  return 0;
}
