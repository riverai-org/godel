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
  int32_t max_cap;
  uint32_t *head, *to, *nxt, *par_v, *par_e, *vis, *q;
  int32_t *cap, *init_cap;
  uint32_t epoch;
} CapScaleNet;

static inline void add_edge(CapScaleNet *restrict net, size_t u, size_t v, int32_t c) {
  if (c > net->max_cap) net->max_cap = c;
  size_t e0 = net->ecnt;
  net->to[e0] = (uint32_t)v; net->cap[e0] = c; net->init_cap[e0] = c;
  net->nxt[e0] = net->head[u]; net->head[u] = (uint32_t)e0;
  size_t e1 = e0 + 1;
  net->to[e1] = (uint32_t)u; net->cap[e1] = 0; net->init_cap[e1] = 0;
  net->nxt[e1] = net->head[v]; net->head[v] = (uint32_t)e1;
  net->ecnt = e0 + 2;
}

static CapScaleNet build_wide(size_t layers, size_t width, uint64_t seed) {
  size_t n = layers * width + 2, src = 0, sink = n - 1;
  size_t max_e = (width * 2 + layers * width * 6) * 2 + 64;
  CapScaleNet net = {0};
  net.n = n; net.max_cap = 1;
  net.head = (uint32_t *)malloc(n * sizeof(uint32_t));
  for (size_t i = 0; i < n; i++) net.head[i] = NONE;
  net.to = (uint32_t *)malloc(max_e * sizeof(uint32_t));
  net.nxt = (uint32_t *)malloc(max_e * sizeof(uint32_t));
  net.cap = (int32_t *)malloc(max_e * sizeof(int32_t));
  net.init_cap = (int32_t *)malloc(max_e * sizeof(int32_t));
  net.par_v = (uint32_t *)malloc(n * sizeof(uint32_t));
  net.par_e = (uint32_t *)malloc(n * sizeof(uint32_t));
  net.vis = (uint32_t *)calloc(n, sizeof(uint32_t));
  net.q = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint64_t rng = seed;
  for (size_t j = 0; j < width; j++) {
    rng = splitmix64(rng); add_edge(&net, src, 1 + j, (int32_t)(rng & 4095ULL) + 256);
    rng = splitmix64(rng); add_edge(&net, 1 + (layers - 1) * width + j, sink, (int32_t)(rng & 4095ULL) + 256);
  }
  for (size_t l = 0; l + 1 < layers; l++) {
    size_t b0 = 1 + l * width, b1 = 1 + (l + 1) * width;
    for (size_t j = 0; j < width; j++) {
      size_t u = b0 + j;
      for (size_t k = 0; k < 4; k++) {
        rng = splitmix64(rng);
        size_t dj = (k == 0) ? j : (size_t)(rng % (uint64_t)width);
        int shift = (int)((rng >> 28) & 3ULL);
        int32_t c = ((int32_t)((rng >> 12) & 255ULL) + 16) << shift;
        add_edge(&net, u, b1 + dj, c);
      }
      if (j + 1 < width) {
        rng = splitmix64(rng);
        add_edge(&net, u, b0 + j + 1, (int32_t)((rng >> 8) & 511ULL) + 32);
      }
    }
  }
  return net;
}

static int32_t bfs_delta(CapScaleNet *restrict net, size_t s, size_t t, int32_t delta) {
  uint32_t ep = ++net->epoch;
  uint32_t *restrict vis = net->vis, *restrict q = net->q;
  uint32_t *restrict par_v = net->par_v, *restrict par_e = net->par_e;
  const uint32_t *restrict head = net->head, *restrict to = net->to, *restrict nxt = net->nxt;
  int32_t *restrict cap = net->cap;
  vis[s] = ep; q[0] = (uint32_t)s;
  size_t qh = 0, qt = 1;
  bool found = false;
  while (qh < qt && !found) {
    size_t u = q[qh++];
    for (uint32_t e = head[u]; e != NONE; e = nxt[e]) {
      if (cap[e] >= delta) {
        size_t v = to[e];
        if (vis[v] != ep) {
          vis[v] = ep; par_v[v] = (uint32_t)u; par_e[v] = e;
          if (v == t) { found = true; break; }
          q[qt++] = (uint32_t)v;
        }
      }
    }
  }
  if (!found) return 0;
  int32_t bn = INF_CAP;
  for (size_t cur = t; cur != s; cur = par_v[cur]) {
    int32_t c = cap[par_e[cur]];
    if (c < bn) bn = c;
  }
  for (size_t cur = t; cur != s; cur = par_v[cur]) {
    uint32_t ei = par_e[cur];
    cap[ei] -= bn;
    cap[ei ^ 1] += bn;
  }
  return bn;
}

int main(void) {
  CapScaleNet net = build_wide(16, 36, 0x0312ecab0012ULL);
  size_t s = 0, t = net.n - 1;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 2; r++) {
    int32_t bump = (int32_t)r * 19;
    for (size_t e = 0; e < net.ecnt; e++) {
      int32_t ic = net.init_cap[e];
      net.cap[e] = (ic > 0) ? (ic + (((int32_t)e & 3) * bump)) : 0;
    }
    int32_t delta = 1;
    while ((delta << 1) <= net.max_cap) delta <<= 1;
    uint64_t flow = 0, augs = 0;
    while (delta > 0) {
      for (;;) {
        int32_t f = bfs_delta(&net, s, t, delta);
        if (f == 0) break;
        flow += (uint64_t)f;
        augs++;
      }
      delta >>= 1;
    }
    checksum = (checksum ^ flow ^ (augs << 36)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0157_edmonds_karp_cap_scale checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(net.head); free(net.to); free(net.nxt); free(net.cap); free(net.init_cap);
  free(net.par_v); free(net.par_e); free(net.vis); free(net.q);
  return 0;
}
