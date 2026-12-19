#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const uint64_t INF = 0x3fffffffffffffffULL;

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

typedef struct {
  size_t n;
  size_t m;
  uint32_t *f_ptr, *f_col, *f_w;
  uint32_t *r_ptr, *r_col, *r_w;
} BidirCsr;

static BidirCsr build_spatial(size_t rows, size_t cols, uint64_t seed) {
  size_t n = rows * cols;
  size_t cap = n * 6;
  uint32_t *eu = (uint32_t *)malloc(cap * sizeof(uint32_t));
  uint32_t *ev = (uint32_t *)malloc(cap * sizeof(uint32_t));
  uint32_t *ew = (uint32_t *)malloc(cap * sizeof(uint32_t));
  uint32_t *fdeg = (uint32_t *)calloc(n, sizeof(uint32_t));
  uint32_t *rdeg = (uint32_t *)calloc(n, sizeof(uint32_t));
  size_t elen = 0;
  uint64_t rng = seed;
  for (size_t r = 0; r < rows; r++) {
    for (size_t c = 0; c < cols; c++) {
      size_t u = r * cols + c;
      if (c + 1 < cols) {
        rng = splitmix64(rng);
        uint32_t w1 = (uint32_t)((rng & 31ULL) + 20ULL);
        uint32_t w2 = (uint32_t)(((rng >> 8) & 31ULL) + 20ULL);
        eu[elen] = (uint32_t)u; ev[elen] = (uint32_t)(u + 1); ew[elen++] = w1;
        fdeg[u]++; rdeg[u + 1]++;
        eu[elen] = (uint32_t)(u + 1); ev[elen] = (uint32_t)u; ew[elen++] = w2;
        fdeg[u + 1]++; rdeg[u]++;
      }
      if (r + 1 < rows) {
        rng = splitmix64(rng);
        uint32_t w1 = (uint32_t)((rng & 31ULL) + 20ULL);
        uint32_t w2 = (uint32_t)(((rng >> 8) & 31ULL) + 20ULL);
        eu[elen] = (uint32_t)u; ev[elen] = (uint32_t)(u + cols); ew[elen++] = w1;
        fdeg[u]++; rdeg[u + cols]++;
        eu[elen] = (uint32_t)(u + cols); ev[elen] = (uint32_t)u; ew[elen++] = w2;
        fdeg[u + cols]++; rdeg[u]++;
      }
      if ((r & 3) == 0 && (c & 3) == 0) {
        rng = splitmix64(rng);
        size_t dr = (size_t)(rng & 15ULL) + 1;
        size_t dc = (size_t)((rng >> 4) & 15ULL) + 1;
        size_t nr = (r + dr < rows) ? (r + dr) : (rows - 1);
        size_t nc = (c + dc < cols) ? (c + dc) : (cols - 1);
        size_t v = nr * cols + nc;
        if (v != u) {
          uint32_t manh = (uint32_t)((nr - r) + (nc - c));
          uint32_t w = manh * 16U + (uint32_t)((rng >> 12) & 15ULL) + 8U;
          eu[elen] = (uint32_t)u; ev[elen] = (uint32_t)v; ew[elen++] = w;
          fdeg[u]++; rdeg[v]++;
          eu[elen] = (uint32_t)v; ev[elen] = (uint32_t)u; ew[elen++] = w + 3U;
          fdeg[v]++; rdeg[u]++;
        }
      }
    }
  }
  uint32_t *f_ptr = (uint32_t *)calloc(n + 1, sizeof(uint32_t));
  uint32_t *r_ptr = (uint32_t *)calloc(n + 1, sizeof(uint32_t));
  for (size_t i = 0; i < n; i++) {
    f_ptr[i + 1] = f_ptr[i] + fdeg[i];
    r_ptr[i + 1] = r_ptr[i] + rdeg[i];
  }
  size_t m = f_ptr[n];
  uint32_t *f_col = (uint32_t *)malloc(m * sizeof(uint32_t));
  uint32_t *f_w = (uint32_t *)malloc(m * sizeof(uint32_t));
  uint32_t *r_col = (uint32_t *)malloc(m * sizeof(uint32_t));
  uint32_t *r_w = (uint32_t *)malloc(m * sizeof(uint32_t));
  uint32_t *fc = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *rc = (uint32_t *)malloc(n * sizeof(uint32_t));
  for (size_t i = 0; i < n; i++) { fc[i] = f_ptr[i]; rc[i] = r_ptr[i]; }
  for (size_t e = 0; e < elen; e++) {
    size_t u = eu[e], v = ev[e];
    uint32_t w = ew[e];
    size_t fp = fc[u]++;
    f_col[fp] = (uint32_t)v; f_w[fp] = w;
    size_t rp = rc[v]++;
    r_col[rp] = (uint32_t)u; r_w[rp] = w;
  }
  free(eu); free(ev); free(ew); free(fdeg); free(rdeg); free(fc); free(rc);
  BidirCsr g = {n, m, f_ptr, f_col, f_w, r_ptr, r_col, r_w};
  return g;
}

typedef struct { uint64_t *keys; uint32_t *vals; size_t len; } Heap;

static inline void hpush(Heap *restrict h, uint64_t k, uint32_t v) {
  uint64_t *restrict keys = h->keys;
  uint32_t *restrict vals = h->vals;
  size_t i = h->len++;
  while (i > 0) {
    size_t p = (i - 1) >> 1;
    if (keys[p] <= k) break;
    keys[i] = keys[p]; vals[i] = vals[p]; i = p;
  }
  keys[i] = k; vals[i] = v;
}

static inline void hpop(Heap *restrict h, uint64_t *restrict ok, uint32_t *restrict ov) {
  uint64_t *restrict keys = h->keys;
  uint32_t *restrict vals = h->vals;
  *ok = keys[0]; *ov = vals[0];
  size_t last = --h->len;
  if (last > 0) {
    uint64_t lk = keys[last];
    uint32_t lv = vals[last];
    size_t i = 0;
    for (;;) {
      size_t l = (i << 1) + 1;
      if (l >= last) break;
      size_t r = l + 1;
      size_t best = (r < last && keys[r] < keys[l]) ? r : l;
      if (lk <= keys[best]) break;
      keys[i] = keys[best]; vals[i] = vals[best]; i = best;
    }
    keys[i] = lk; vals[i] = lv;
  }
}

static uint64_t bidir_query(const BidirCsr *restrict g, size_t s, size_t t,
                            uint64_t *restrict df, uint64_t *restrict db,
                            uint32_t *restrict sf, uint32_t *restrict sb,
                            Heap *restrict hf, Heap *restrict hb,
                            uint32_t *restrict ep_p, uint64_t *restrict out_settled) {
  if (s == t) { *out_settled = 1; return 0; }
  uint32_t ep = ++(*ep_p);
  hf->len = 0; hb->len = 0;
  df[s] = 0; sf[s] = ep;
  db[t] = 0; sb[t] = ep;
  hpush(hf, 0, (uint32_t)s);
  hpush(hb, 0, (uint32_t)t);
  uint64_t mu = INF, settled = 0;
  const uint32_t *restrict f_ptr = g->f_ptr, *restrict f_col = g->f_col, *restrict f_w = g->f_w;
  const uint32_t *restrict r_ptr = g->r_ptr, *restrict r_col = g->r_col, *restrict r_w = g->r_w;
  while (hf->len > 0 && hb->len > 0) {
    if (hf->keys[0] + hb->keys[0] >= mu) break;
    if (hf->keys[0] <= hb->keys[0]) {
      uint64_t d; uint32_t u32;
      hpop(hf, &d, &u32);
      size_t u = u32;
      if (sf[u] != ep || d != df[u]) continue;
      settled++;
      for (size_t e = f_ptr[u], hi = f_ptr[u + 1]; e < hi; e++) {
        size_t v = f_col[e];
        uint64_t nd = d + (uint64_t)f_w[e];
        uint64_t old_d = (sf[v] == ep) ? df[v] : INF;
        if (nd < old_d) {
          sf[v] = ep; df[v] = nd;
          hpush(hf, nd, (uint32_t)v);
          if (sb[v] == ep) {
            uint64_t cand = nd + db[v];
            if (cand < mu) mu = cand;
          }
        }
      }
    } else {
      uint64_t d; uint32_t u32;
      hpop(hb, &d, &u32);
      size_t u = u32;
      if (sb[u] != ep || d != db[u]) continue;
      settled++;
      for (size_t e = r_ptr[u], hi = r_ptr[u + 1]; e < hi; e++) {
        size_t v = r_col[e];
        uint64_t nd = d + (uint64_t)r_w[e];
        uint64_t old_d = (sb[v] == ep) ? db[v] : INF;
        if (nd < old_d) {
          sb[v] = ep; db[v] = nd;
          hpush(hb, nd, (uint32_t)v);
          if (sf[v] == ep) {
            uint64_t cand = df[v] + nd;
            if (cand < mu) mu = cand;
          }
        }
      }
    }
  }
  *out_settled = settled;
  return mu;
}

int main(void) {
  BidirCsr g = build_spatial(200, 200, 0x0306b1d10006ULL);
  size_t cap = g.m + g.n + 16;
  uint64_t *df = (uint64_t *)malloc(g.n * sizeof(uint64_t));
  uint64_t *db = (uint64_t *)malloc(g.n * sizeof(uint64_t));
  uint32_t *sf = (uint32_t *)calloc(g.n, sizeof(uint32_t));
  uint32_t *sb = (uint32_t *)calloc(g.n, sizeof(uint32_t));
  Heap hf = {(uint64_t *)malloc(cap * sizeof(uint64_t)), (uint32_t *)malloc(cap * sizeof(uint32_t)), 0};
  Heap hb = {(uint64_t *)malloc(cap * sizeof(uint64_t)), (uint32_t *)malloc(cap * sizeof(uint32_t)), 0};
  uint32_t qs[48], qt[48];
  uint64_t rng = 0x9988776655443322ULL;
  for (size_t i = 0; i < 48; i++) {
    rng = splitmix64(rng); qs[i] = (uint32_t)(rng % (uint64_t)g.n);
    rng = splitmix64(rng); qt[i] = (uint32_t)(rng % (uint64_t)g.n);
  }
  uint32_t epoch = 0;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < 48; i++) {
    uint64_t settled = 0;
    uint64_t d = bidir_query(&g, qs[i], qt[i], df, db, sf, sb, &hf, &hb, &epoch, &settled);
    checksum = (checksum ^ d ^ (settled * 0x9e3779b97f4a7c15ULL)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0154_bidir_dijkstra_p2p checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(g.f_ptr); free(g.f_col); free(g.f_w);
  free(g.r_ptr); free(g.r_col); free(g.r_w);
  free(df); free(db); free(sf); free(sb);
  free(hf.keys); free(hf.vals); free(hb.keys); free(hb.vals);
  return 0;
}
