#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 65536, BM_WORDS = 1024, NUM_SOURCES = 16 };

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

static inline bool bm_get(const uint64_t *restrict bm, size_t v) {
  return ((bm[v >> 6] >> (v & 63U)) & 1ULL) != 0ULL;
}

static inline void bm_set(uint64_t *restrict bm, size_t v) {
  bm[v >> 6] |= (1ULL << (v & 63U));
}

static size_t topdown_level(const size_t *restrict row_ptr,
                            const uint32_t *restrict col_idx,
                            const uint32_t *restrict cur_q, size_t cur_len,
                            int32_t level, int32_t *restrict depth,
                            uint32_t *restrict next_q,
                            uint64_t *restrict next_bm) {
  size_t nlen = 0;
  for (size_t qi = 0; qi < cur_len; qi++) {
    size_t u = (size_t)cur_q[qi];
    size_t lo = row_ptr[u], hi = row_ptr[u + 1];
    for (size_t e = lo; e < hi; e++) {
      size_t v = (size_t)col_idx[e];
      if (depth[v] < 0) {
        depth[v] = level;
        bm_set(next_bm, v);
        next_q[nlen++] = (uint32_t)v;
      }
    }
  }
  return nlen;
}

static size_t bottomup_level(const size_t *restrict in_row,
                             const uint32_t *restrict in_col,
                             const uint64_t *restrict cur_bm, int32_t level,
                             int32_t *restrict depth,
                             uint32_t *restrict next_q,
                             uint64_t *restrict next_bm) {
  size_t nlen = 0;
  for (size_t v = 0; v < N; v++) {
    if (depth[v] < 0) {
      size_t lo = in_row[v], hi = in_row[v + 1];
      for (size_t e = lo; e < hi; e++) {
        if (bm_get(cur_bm, (size_t)in_col[e])) {
          depth[v] = level;
          bm_set(next_bm, v);
          next_q[nlen++] = (uint32_t)v;
          break;
        }
      }
    }
  }
  return nlen;
}

static uint64_t do_bfs(const size_t *restrict row_ptr,
                       const uint32_t *restrict col_idx,
                       const size_t *restrict in_row,
                       const uint32_t *restrict in_col,
                       int32_t *restrict depth, uint32_t *restrict qa,
                       uint32_t *restrict qb, uint64_t *restrict bma,
                       uint64_t *restrict bmb, size_t src) {
  for (size_t i = 0; i < N; i++) depth[i] = -1;
  memset(bma, 0, BM_WORDS * sizeof(uint64_t));
  depth[src] = 0;
  qa[0] = (uint32_t)src;
  bm_set(bma, src);
  size_t flen = 1;
  bool use_b = false;
  int32_t lvl = 1;
  for (size_t step = 0; flen > 0 && step < 64; step++) {
    if (!use_b) {
      memset(bmb, 0, BM_WORDS * sizeof(uint64_t));
      flen = (flen > 4096) ? bottomup_level(in_row, in_col, bma, lvl, depth, qb, bmb)
                           : topdown_level(row_ptr, col_idx, qa, flen, lvl, depth, qb, bmb);
    } else {
      memset(bma, 0, BM_WORDS * sizeof(uint64_t));
      flen = (flen > 4096) ? bottomup_level(in_row, in_col, bmb, lvl, depth, qa, bma)
                           : topdown_level(row_ptr, col_idx, qb, flen, lvl, depth, qa, bma);
    }
    use_b = !use_b;
    lvl++;
  }
  uint64_t acc = 0;
  for (size_t i = 0; i < N; i++) {
    acc += (uint64_t)(int64_t)(depth[i] + 2) * ((uint64_t)i + 1ULL);
  }
  return acc;
}

int main(void) {
  size_t *row_ptr = (size_t *)calloc(N + 1, sizeof(size_t));
  size_t *in_deg = (size_t *)calloc(N, sizeof(size_t));
  uint64_t rng = 0x08beef0011223344ULL;
  size_t total_edges = 0;
  for (size_t u = 0; u < N; u++) {
    row_ptr[u] = total_edges;
    rng = splitmix64(rng);
    total_edges += (u % 256 == 0) ? 48 : (size_t)(rng % 9ULL) + 6;
  }
  row_ptr[N] = total_edges;
  uint32_t *col_idx = (uint32_t *)calloc(total_edges, sizeof(uint32_t));
  for (size_t u = 0; u < N; u++) {
    size_t lo = row_ptr[u], hi = row_ptr[u + 1];
    for (size_t e = lo; e < hi; e++) {
      rng = splitmix64(rng);
      size_t v;
      if (e == lo) v = (u + 1) % N;
      else if ((rng & 3ULL) == 0ULL) v = (size_t)((rng >> 2) % 4096ULL);
      else v = (size_t)((rng >> 2) % (uint64_t)N);
      col_idx[e] = (uint32_t)v;
      in_deg[v]++;
    }
  }
  size_t *in_row = (size_t *)calloc(N + 1, sizeof(size_t));
  size_t *cur_pos = (size_t *)calloc(N, sizeof(size_t));
  size_t off = 0;
  for (size_t v = 0; v < N; v++) { in_row[v] = off; cur_pos[v] = off; off += in_deg[v]; }
  in_row[N] = off;
  uint32_t *in_col = (uint32_t *)calloc(off, sizeof(uint32_t));
  for (size_t u = 0; u < N; u++) {
    for (size_t e = row_ptr[u]; e < row_ptr[u + 1]; e++) {
      size_t v = (size_t)col_idx[e];
      in_col[cur_pos[v]++] = (uint32_t)u;
    }
  }
  int32_t *depth = (int32_t *)calloc(N, sizeof(int32_t));
  uint32_t *qa = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint32_t *qb = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint64_t bma[BM_WORDS], bmb[BM_WORDS];
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t s = 0; s < NUM_SOURCES; s++) {
    size_t src = (s * 4093) % N;
    uint64_t acc = do_bfs(row_ptr, col_idx, in_row, in_col, depth, qa, qb, bma, bmb, src);
    h = (h ^ acc) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0018_direction_opt_bfs checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(row_ptr); free(in_deg); free(col_idx); free(in_row); free(cur_pos);
  free(in_col); free(depth); free(qa); free(qb);
  return 0;
}
