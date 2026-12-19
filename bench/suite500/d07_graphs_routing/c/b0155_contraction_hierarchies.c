#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const uint32_t INF = 0x3fffffffU;
static const uint32_t NONE = 0xffffffffU;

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
  uint32_t *head, *to, *w, *nxt;
  size_t ecnt, cap;
} AdjList;

static AdjList adj_new(size_t n, size_t cap) {
  AdjList a;
  a.head = (uint32_t *)malloc(n * sizeof(uint32_t));
  for (size_t i = 0; i < n; i++) a.head[i] = NONE;
  a.to = (uint32_t *)malloc(cap * sizeof(uint32_t));
  a.w = (uint32_t *)malloc(cap * sizeof(uint32_t));
  a.nxt = (uint32_t *)malloc(cap * sizeof(uint32_t));
  a.ecnt = 0;
  a.cap = cap;
  return a;
}

static inline bool adj_add_or_relax(AdjList *restrict a, size_t u, size_t v, uint32_t weight) {
  for (uint32_t e = a->head[u]; e != NONE; e = a->nxt[e]) {
    if (a->to[e] == v) {
      if (weight < a->w[e]) a->w[e] = weight;
      return false;
    }
  }
  if (a->ecnt >= a->cap) return false;
  size_t idx = a->ecnt++;
  a->to[idx] = (uint32_t)v;
  a->w[idx] = weight;
  a->nxt[idx] = a->head[u];
  a->head[u] = (uint32_t)idx;
  return true;
}

typedef struct { uint32_t *keys, *vals; size_t len; } Heap32;

static inline void h32_push(Heap32 *restrict h, uint32_t k, uint32_t v) {
  uint32_t *restrict keys = h->keys, *restrict vals = h->vals;
  size_t i = h->len++;
  while (i > 0) {
    size_t p = (i - 1) >> 1;
    if (keys[p] <= k) break;
    keys[i] = keys[p]; vals[i] = vals[p]; i = p;
  }
  keys[i] = k; vals[i] = v;
}

static inline void h32_pop(Heap32 *restrict h, uint32_t *restrict ok, uint32_t *restrict ov) {
  uint32_t *restrict keys = h->keys, *restrict vals = h->vals;
  *ok = keys[0]; *ov = vals[0];
  size_t last = --h->len;
  if (last > 0) {
    uint32_t lk = keys[last], lv = vals[last];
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

static void witness_search(const AdjList *restrict fwd, const uint8_t *restrict contracted,
                           size_t src, size_t skip, uint32_t max_d, uint32_t *restrict wdist,
                           uint32_t *restrict wstamp, uint8_t *restrict whops,
                           uint32_t *restrict wepoch_p, Heap32 *restrict wheap) {
  uint32_t ep = ++(*wepoch_p);
  wheap->len = 0;
  wstamp[src] = ep; wdist[src] = 0; whops[src] = 0;
  h32_push(wheap, 0, (uint32_t)src);
  for (size_t step = 0; step < 96 && wheap->len > 0; step++) {
    uint32_t d, u32;
    h32_pop(wheap, &d, &u32);
    if (d > max_d) break;
    size_t u = u32;
    if (wstamp[u] != ep || d != wdist[u]) continue;
    uint8_t hops = whops[u];
    if (hops >= 4) continue;
    for (uint32_t e = fwd->head[u]; e != NONE; e = fwd->nxt[e]) {
      size_t v = fwd->to[e];
      if (v != skip && !contracted[v]) {
        uint32_t nd = d + fwd->w[e];
        if (nd <= max_d) {
          uint32_t old_d = (wstamp[v] == ep) ? wdist[v] : INF;
          if (nd < old_d) {
            wstamp[v] = ep; wdist[v] = nd; whops[v] = (uint8_t)(hops + 1);
            if (wheap->len < 4090) h32_push(wheap, nd, (uint32_t)v);
          }
        }
      }
    }
  }
}

static uint64_t ch_preprocess(size_t n, AdjList *restrict fwd, AdjList *restrict rev,
                              uint32_t *restrict rank, uint8_t *restrict contracted,
                              uint32_t *restrict wdist, uint32_t *restrict wstamp,
                              uint8_t *restrict whops, uint32_t *restrict wepoch_p,
                              Heap32 *restrict wheap) {
  size_t pq_cap = n * 32 + 16;
  Heap32 pq = {(uint32_t *)malloc(pq_cap * sizeof(uint32_t)),
               (uint32_t *)malloc(pq_cap * sizeof(uint32_t)), 0};
  uint32_t *deg = (uint32_t *)calloc(n, sizeof(uint32_t));
  uint32_t *c_nbr = (uint32_t *)calloc(n, sizeof(uint32_t));
  uint32_t *cur_pri = (uint32_t *)calloc(n, sizeof(uint32_t));
  for (size_t i = 0; i < n; i++) {
    uint32_t cnt = 0;
    for (uint32_t e = fwd->head[i]; e != NONE; e = fwd->nxt[e]) cnt++;
    deg[i] = cnt;
    uint32_t pri = (cnt << 16) | ((uint32_t)i & 0xffffU);
    cur_pri[i] = pri;
    h32_push(&pq, pri, (uint32_t)i);
  }
  uint64_t shortcuts = 0;
  uint32_t cur_rank = 0;
  uint32_t in_nodes[256], in_ws[256], out_nodes[256], out_ws[256];
  while (pq.len > 0 && cur_rank < n) {
    uint32_t pk, v32;
    h32_pop(&pq, &pk, &v32);
    size_t v = v32;
    if (contracted[v] || pk != cur_pri[v]) continue;
    contracted[v] = 1;
    rank[v] = cur_rank++;
    size_t nin = 0;
    for (uint32_t e = rev->head[v]; e != NONE && nin < 256; e = rev->nxt[e]) {
      size_t u = rev->to[e];
      if (!contracted[u]) { in_nodes[nin] = (uint32_t)u; in_ws[nin++] = rev->w[e]; }
    }
    size_t nout = 0;
    uint32_t max_out = 0;
    for (uint32_t e = fwd->head[v]; e != NONE && nout < 256; e = fwd->nxt[e]) {
      size_t wn = fwd->to[e];
      if (!contracted[wn]) {
        uint32_t ww = fwd->w[e];
        out_nodes[nout] = (uint32_t)wn; out_ws[nout++] = ww;
        if (ww > max_out) max_out = ww;
      }
    }
    for (size_t i = 0; i < nin; i++) {
      size_t u = in_nodes[i];
      uint32_t wu = in_ws[i];
      witness_search(fwd, contracted, u, v, wu + max_out, wdist, wstamp, whops, wepoch_p, wheap);
      uint32_t ep = *wepoch_p;
      for (size_t j = 0; j < nout; j++) {
        size_t wn = out_nodes[j];
        if (u == wn) continue;
        uint32_t cand = wu + out_ws[j];
        uint32_t wd = (wstamp[wn] == ep) ? wdist[wn] : INF;
        if (wd > cand) {
          if (adj_add_or_relax(fwd, u, wn, cand)) {
            adj_add_or_relax(rev, wn, u, cand);
            shortcuts++;
          } else {
            adj_add_or_relax(rev, wn, u, cand);
          }
        }
      }
      c_nbr[u]++;
      uint32_t np = ((deg[u] + c_nbr[u] * 2U) << 16) | ((uint32_t)u & 0xffffU);
      if (np != cur_pri[u] && pq.len + 2 < pq_cap) { cur_pri[u] = np; h32_push(&pq, np, (uint32_t)u); }
    }
    for (size_t j = 0; j < nout; j++) {
      size_t wn = out_nodes[j];
      c_nbr[wn]++;
      uint32_t np = ((deg[wn] + c_nbr[wn] * 2U) << 16) | ((uint32_t)wn & 0xffffU);
      if (np != cur_pri[wn] && pq.len + 2 < pq_cap) { cur_pri[wn] = np; h32_push(&pq, np, (uint32_t)wn); }
    }
  }
  free(deg); free(c_nbr); free(cur_pri);
  free(pq.keys); free(pq.vals);
  return shortcuts;
}

static uint32_t ch_query(const AdjList *restrict fwd, const AdjList *restrict rev,
                         const uint32_t *restrict rank, size_t s, size_t t,
                         uint32_t *restrict df, uint32_t *restrict db, uint32_t *restrict sf,
                         uint32_t *restrict sb, uint32_t *restrict qep_p,
                         Heap32 *restrict hf, Heap32 *restrict hb) {
  if (s == t) return 0;
  uint32_t ep = ++(*qep_p);
  hf->len = 0; hb->len = 0;
  sf[s] = ep; df[s] = 0; sb[t] = ep; db[t] = 0;
  h32_push(hf, 0, (uint32_t)s);
  h32_push(hb, 0, (uint32_t)t);
  uint32_t best = INF;
  while (hf->len > 0 || hb->len > 0) {
    bool do_fwd = (hf->len == 0) ? false : (hb->len == 0 ? true : hf->keys[0] <= hb->keys[0]);
    if (do_fwd) {
      uint32_t d, u32;
      h32_pop(hf, &d, &u32);
      if (d >= best) { hf->len = 0; continue; }
      size_t u = u32;
      if (sf[u] != ep || d != df[u]) continue;
      if (sb[u] == ep && d + db[u] < best) best = d + db[u];
      uint32_t ru = rank[u];
      for (uint32_t e = fwd->head[u]; e != NONE; e = fwd->nxt[e]) {
        size_t v = fwd->to[e];
        if (rank[v] > ru) {
          uint32_t nd = d + fwd->w[e];
          uint32_t old_d = (sf[v] == ep) ? df[v] : INF;
          if (nd < old_d) { sf[v] = ep; df[v] = nd; h32_push(hf, nd, (uint32_t)v); }
        }
      }
    } else {
      uint32_t d, u32;
      h32_pop(hb, &d, &u32);
      if (d >= best) { hb->len = 0; continue; }
      size_t u = u32;
      if (sb[u] != ep || d != db[u]) continue;
      if (sf[u] == ep && d + df[u] < best) best = d + df[u];
      uint32_t ru = rank[u];
      for (uint32_t e = rev->head[u]; e != NONE; e = rev->nxt[e]) {
        size_t v = rev->to[e];
        if (rank[v] > ru) {
          uint32_t nd = d + rev->w[e];
          uint32_t old_d = (sb[v] == ep) ? db[v] : INF;
          if (nd < old_d) { sb[v] = ep; db[v] = nd; h32_push(hb, nd, (uint32_t)v); }
        }
      }
    }
  }
  return best;
}

int main(void) {
  size_t rows = 26, cols = 26, n = rows * cols, ecap = n * 64 + 8192;
  AdjList fwd = adj_new(n, ecap), rev = adj_new(n, ecap);
  uint64_t rng = 0x0308c4000008ULL;
  for (size_t r = 0; r < rows; r++) {
    for (size_t c = 0; c < cols; c++) {
      size_t u = r * cols + c;
      if (c + 1 < cols) {
        rng = splitmix64(rng);
        uint32_t w1 = (uint32_t)((rng & 31ULL) + 10ULL);
        uint32_t w2 = (uint32_t)(((rng >> 8) & 31ULL) + 10ULL);
        adj_add_or_relax(&fwd, u, u + 1, w1); adj_add_or_relax(&rev, u + 1, u, w1);
        adj_add_or_relax(&fwd, u + 1, u, w2); adj_add_or_relax(&rev, u, u + 1, w2);
      }
      if (r + 1 < rows) {
        rng = splitmix64(rng);
        uint32_t w1 = (uint32_t)((rng & 31ULL) + 10ULL);
        uint32_t w2 = (uint32_t)(((rng >> 8) & 31ULL) + 10ULL);
        adj_add_or_relax(&fwd, u, u + cols, w1); adj_add_or_relax(&rev, u + cols, u, w1);
        adj_add_or_relax(&fwd, u + cols, u, w2); adj_add_or_relax(&rev, u, u + cols, w2);
      }
    }
  }
  uint32_t qs[512], qt[512];
  rng = 0x5544332211009988ULL;
  for (size_t i = 0; i < 512; i++) {
    rng = splitmix64(rng); qs[i] = (uint32_t)(rng % (uint64_t)n);
    rng = splitmix64(rng); qt[i] = (uint32_t)(rng % (uint64_t)n);
  }
  uint32_t *rank = (uint32_t *)calloc(n, sizeof(uint32_t));
  uint8_t *contracted = (uint8_t *)calloc(n, sizeof(uint8_t));
  uint32_t *wdist = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *wstamp = (uint32_t *)calloc(n, sizeof(uint32_t));
  uint8_t *whops = (uint8_t *)calloc(n, sizeof(uint8_t));
  uint32_t *df = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *db = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *sf = (uint32_t *)calloc(n, sizeof(uint32_t));
  uint32_t *sb = (uint32_t *)calloc(n, sizeof(uint32_t));
  Heap32 wheap = {(uint32_t *)malloc(4096 * sizeof(uint32_t)),
                  (uint32_t *)malloc(4096 * sizeof(uint32_t)), 0};
  Heap32 hf = {(uint32_t *)malloc(ecap * sizeof(uint32_t)),
               (uint32_t *)malloc(ecap * sizeof(uint32_t)), 0};
  Heap32 hb = {(uint32_t *)malloc(ecap * sizeof(uint32_t)),
               (uint32_t *)malloc(ecap * sizeof(uint32_t)), 0};
  uint32_t wepoch = 0, qepoch = 0;
  uint64_t t0 = clock_ns();
  uint64_t sc = ch_preprocess(n, &fwd, &rev, rank, contracted, wdist, wstamp, whops, &wepoch, &wheap);
  uint64_t checksum = (0xcbf29ce484222325ULL ^ sc) * 0x100000001b3ULL;
  for (size_t i = 0; i < 512; i++) {
    uint32_t d = ch_query(&fwd, &rev, rank, qs[i], qt[i], df, db, sf, sb, &qepoch, &hf, &hb);
    checksum = (checksum ^ (uint64_t)d) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0155_contraction_hierarchies checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(fwd.head); free(fwd.to); free(fwd.w); free(fwd.nxt);
  free(rev.head); free(rev.to); free(rev.w); free(rev.nxt);
  free(rank); free(contracted); free(wdist); free(wstamp); free(whops);
  free(df); free(db); free(sf); free(sb);
  free(wheap.keys); free(wheap.vals); free(hf.keys); free(hf.vals); free(hb.keys); free(hb.vals);
  return 0;
}
