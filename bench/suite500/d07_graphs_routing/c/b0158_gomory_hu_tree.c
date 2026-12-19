#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const uint32_t NONE = 0xffffffffU;
static const int32_t INF_CAP = 0x3fffffff;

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
  size_t n, ecnt;
  uint32_t *head, *to, *nxt, *it, *q, *st_u, *st_e, *par, *thead, *tto, *tnxt;
  int32_t *cap, *init_cap, *level, *st_f, *par_w, *tw, *min_cut;
} GhNet;

static inline void add_undir(GhNet *restrict net, size_t u, size_t v, int32_t c) {
  size_t e0 = net->ecnt;
  net->to[e0] = (uint32_t)v; net->cap[e0] = c; net->init_cap[e0] = c;
  net->nxt[e0] = net->head[u]; net->head[u] = (uint32_t)e0;
  size_t e1 = e0 + 1;
  net->to[e1] = (uint32_t)u; net->cap[e1] = c; net->init_cap[e1] = c;
  net->nxt[e1] = net->head[v]; net->head[v] = (uint32_t)e1;
  net->ecnt = e0 + 2;
}

static GhNet build_gh(size_t n, uint64_t seed) {
  size_t max_e = n * 16 + 128;
  GhNet net = {0};
  net.n = n;
  net.head = (uint32_t *)malloc(n * sizeof(uint32_t));
  for (size_t i = 0; i < n; i++) net.head[i] = NONE;
  net.to = (uint32_t *)malloc(max_e * sizeof(uint32_t));
  net.nxt = (uint32_t *)malloc(max_e * sizeof(uint32_t));
  net.cap = (int32_t *)malloc(max_e * sizeof(int32_t));
  net.init_cap = (int32_t *)malloc(max_e * sizeof(int32_t));
  net.level = (int32_t *)malloc(n * sizeof(int32_t));
  net.it = (uint32_t *)malloc(n * sizeof(uint32_t));
  net.q = (uint32_t *)malloc(n * sizeof(uint32_t));
  net.st_u = (uint32_t *)malloc((n + 2) * sizeof(uint32_t));
  net.st_e = (uint32_t *)malloc((n + 2) * sizeof(uint32_t));
  net.st_f = (int32_t *)malloc((n + 2) * sizeof(int32_t));
  net.par = (uint32_t *)malloc(n * sizeof(uint32_t));
  net.par_w = (int32_t *)malloc(n * sizeof(int32_t));
  net.thead = (uint32_t *)malloc(n * sizeof(uint32_t));
  net.tto = (uint32_t *)malloc(n * 2 * sizeof(uint32_t));
  net.tnxt = (uint32_t *)malloc(n * 2 * sizeof(uint32_t));
  net.tw = (int32_t *)malloc(n * 2 * sizeof(int32_t));
  net.min_cut = (int32_t *)malloc(n * sizeof(int32_t));
  uint64_t rng = seed;
  for (size_t u = 0; u < n; u++) {
    rng = splitmix64(rng);
    add_undir(&net, u, (u + 1) % n, (int32_t)(rng & 63ULL) + 12);
    for (size_t k = 0; k < 4; k++) {
      rng = splitmix64(rng);
      bool same_cl = (rng & 3ULL) != 0ULL;
      size_t cl = u / 16;
      size_t v = (same_cl && cl * 16 + 16 <= n)
                     ? (cl * 16 + (size_t)((rng >> 4) & 15ULL))
                     : ((size_t)(rng >> 4) % n);
      if (v != u) add_undir(&net, u, v, (int32_t)((rng >> 18) & 47ULL) + 5);
    }
  }
  return net;
}

static bool bfs_level(GhNet *restrict net, size_t s, size_t t) {
  size_t n = net->n;
  int32_t *restrict level = net->level;
  uint32_t *restrict q = net->q;
  const uint32_t *restrict head = net->head, *restrict to = net->to, *restrict nxt = net->nxt;
  const int32_t *restrict cap = net->cap;
  for (size_t i = 0; i < n; i++) level[i] = -1;
  level[s] = 0; q[0] = (uint32_t)s;
  size_t qh = 0, qt = 1;
  while (qh < qt) {
    size_t u = q[qh++];
    int32_t nl = level[u] + 1;
    for (uint32_t e = head[u]; e != NONE; e = nxt[e]) {
      if (cap[e] > 0) {
        size_t v = to[e];
        if (level[v] < 0) { level[v] = nl; q[qt++] = (uint32_t)v; }
      }
    }
  }
  return level[t] >= 0;
}

static int32_t augment_one(GhNet *restrict net, size_t s, size_t t) {
  const uint32_t *restrict to = net->to, *restrict nxt = net->nxt;
  int32_t *restrict cap = net->cap, *restrict level = net->level, *restrict st_f = net->st_f;
  uint32_t *restrict it = net->it, *restrict st_u = net->st_u, *restrict st_e = net->st_e;
  size_t top = 0;
  st_u[0] = (uint32_t)s; st_f[0] = INF_CAP;
  for (;;) {
    size_t u = st_u[top];
    if (u == t) {
      int32_t pushed = st_f[top];
      for (size_t k = 0; k < top; k++) {
        uint32_t ei = st_e[k];
        cap[ei] -= pushed; cap[ei ^ 1] += pushed;
      }
      return pushed;
    }
    int32_t want = level[u] + 1;
    uint32_t e = it[u];
    bool adv = false;
    while (e != NONE) {
      size_t v = to[e];
      if (cap[e] > 0 && level[v] == want) {
        it[u] = e; st_e[top] = e;
        int32_t cf = st_f[top];
        top++;
        st_u[top] = (uint32_t)v;
        st_f[top] = (cap[e] < cf) ? cap[e] : cf;
        adv = true;
        break;
      }
      e = nxt[e];
    }
    if (!adv) {
      it[u] = NONE; level[u] = -1;
      if (top == 0) return 0;
      top--;
      it[st_u[top]] = nxt[st_e[top]];
    }
  }
}

static int32_t st_min_cut(GhNet *restrict net, size_t s, size_t t) {
  for (size_t e = 0; e < net->ecnt; e++) net->cap[e] = net->init_cap[e];
  int32_t flow = 0;
  while (bfs_level(net, s, t)) {
    for (size_t i = 0; i < net->n; i++) net->it[i] = net->head[i];
    for (;;) {
      int32_t f = augment_one(net, s, t);
      if (f == 0) break;
      flow += f;
    }
  }
  return flow;
}

static uint64_t build_tree_and_hash(GhNet *restrict net) {
  size_t n = net->n;
  for (size_t i = 0; i < n; i++) { net->par[i] = 0; net->par_w[i] = 0; net->thead[i] = NONE; }
  for (size_t s = 1; s < n; s++) {
    size_t t = net->par[s];
    net->par_w[s] = st_min_cut(net, s, t);
    for (size_t v = s + 1; v < n; v++) {
      if (net->level[v] >= 0 && net->par[v] == t) net->par[v] = (uint32_t)s;
    }
  }
  size_t tecnt = 0;
  for (size_t s = 1; s < n; s++) {
    size_t p = net->par[s];
    int32_t w = net->par_w[s];
    net->tto[tecnt] = (uint32_t)p; net->tw[tecnt] = w; net->tnxt[tecnt] = net->thead[s];
    net->thead[s] = (uint32_t)(tecnt++);
    net->tto[tecnt] = (uint32_t)s; net->tw[tecnt] = w; net->tnxt[tecnt] = net->thead[p];
    net->thead[p] = (uint32_t)(tecnt++);
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t src = 0; src < n; src++) {
    for (size_t i = 0; i < n; i++) net->min_cut[i] = -1;
    net->min_cut[src] = INF_CAP;
    net->q[0] = (uint32_t)src;
    size_t qh = 0, qt = 1;
    while (qh < qt) {
      size_t u = net->q[qh++];
      int32_t mu = net->min_cut[u];
      for (uint32_t e = net->thead[u]; e != NONE; e = net->tnxt[e]) {
        size_t v = net->tto[e];
        if (net->min_cut[v] < 0) {
          int32_t ew = net->tw[e];
          net->min_cut[v] = (ew < mu) ? ew : mu;
          net->q[qt++] = (uint32_t)v;
        }
      }
    }
    uint64_t row_h = 0;
    for (size_t j = src + 1; j < n; j++) row_h += (uint64_t)net->min_cut[j] * (uint64_t)(j + 1);
    acc = (acc ^ row_h) * 0x100000001b3ULL;
  }
  return acc;
}

int main(void) {
  GhNet net = build_gh(144, 0x031460a00014ULL);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 3; r++) {
    if (r > 0) {
      for (size_t e = 0; e < net.ecnt; e++) net.init_cap[e] += (int32_t)(e & 3);
    }
    uint64_t h = build_tree_and_hash(&net);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0158_gomory_hu_tree checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(net.head); free(net.to); free(net.nxt); free(net.cap); free(net.init_cap);
  free(net.level); free(net.it); free(net.q); free(net.st_u); free(net.st_e); free(net.st_f);
  free(net.par); free(net.par_w); free(net.thead); free(net.tto); free(net.tnxt);
  free(net.tw); free(net.min_cut);
  return 0;
}
