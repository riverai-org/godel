#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 Domain 08 (`b0191_mcmf_ssp_dijkstra`): Successive Shortest Path Min-Cost Max-Flow
   solver using Johnson node potentials and a binary min-heap Dijkstra augmenting path finder. */

enum {
  NV = 128,
  MAX_EDGES = 2048,
  HEAP_CAP = 4096,
  INSTANCES = 24
};

static const int64_t INF_D = 1000000000000LL;
static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

typedef struct {
  uint16_t to;
  uint16_t rev;
  int32_t cap;
  int32_t cost;
  int32_t next;
} FlowEdge;

typedef struct {
  int64_t dist;
  uint16_t node;
} HeapEntry;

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline size_t add_flow_edge(size_t u, size_t v, int32_t cap, int32_t cost,
                                   int32_t *restrict head, FlowEdge *restrict edges, size_t ne) {
  size_t e_fwd = ne, e_rev = ne + 1;
  edges[e_fwd] = (FlowEdge){(uint16_t)v, (uint16_t)e_rev, cap, cost, head[u]};
  head[u] = (int32_t)e_fwd;
  edges[e_rev] = (FlowEdge){(uint16_t)u, (uint16_t)e_fwd, 0, -cost, head[v]};
  head[v] = (int32_t)e_rev;
  return ne + 2;
}

static size_t build_network(uint64_t seed, int32_t *restrict head, FlowEdge *restrict edges) {
  uint64_t rng = seed;
  for (size_t u = 0; u < NV; u++) head[u] = -1;
  size_t ne = 0;
  for (size_t u = 0; u < NV - 1; u++) {
    size_t fanout = (u == 0) ? 8 : 5;
    for (size_t k = 0; k < fanout && ne + 2 <= MAX_EDGES; k++) {
      rng = splitmix64(rng);
      size_t jump = 1 + (size_t)(rng % 16ULL);
      size_t v = (u + jump < NV) ? (u + jump) : (NV - 1);
      rng = splitmix64(rng);
      int32_t cap = 3 + (int32_t)(rng % 20ULL);
      rng = splitmix64(rng);
      int32_t cost = 1 + (int32_t)(rng % 60ULL);
      ne = add_flow_edge(u, v, cap, cost, head, edges, ne);
    }
  }
  return ne;
}

static inline size_t heap_push(HeapEntry *restrict heap, size_t hlen, HeapEntry entry) {
  size_t i = hlen;
  heap[i] = entry;
  while (i > 0) {
    size_t p = (i - 1) >> 1;
    if (heap[i].dist < heap[p].dist) {
      HeapEntry tmp = heap[p];
      heap[p] = heap[i];
      heap[i] = tmp;
      i = p;
    } else {
      break;
    }
  }
  return hlen + 1;
}

static inline HeapEntry heap_pop(HeapEntry *restrict heap, size_t *restrict io_hlen) {
  HeapEntry top = heap[0];
  size_t hlen = --(*io_hlen);
  heap[0] = heap[hlen];
  size_t i = 0;
  for (;;) {
    size_t l = (i << 1) + 1;
    if (l >= hlen) break;
    size_t best = l, r = l + 1;
    if (r < hlen && heap[r].dist < heap[l].dist) best = r;
    if (heap[best].dist < heap[i].dist) {
      HeapEntry tmp = heap[i];
      heap[i] = heap[best];
      heap[best] = tmp;
      i = best;
    } else {
      break;
    }
  }
  return top;
}

static void solve_mcmf_ssp(const int32_t *restrict head, FlowEdge *restrict edges,
                           int64_t *restrict pot, int64_t *restrict dist, int32_t *restrict prev_v,
                           int32_t *restrict prev_e, HeapEntry *restrict heap,
                           int64_t *restrict out_flow, int64_t *restrict out_cost) {
  const size_t src = 0, sink = NV - 1;
  for (size_t u = 0; u < NV; u++) pot[u] = 0;
  int64_t total_flow = 0, total_cost = 0;

  for (size_t aug = 0; aug < 2048; aug++) {
    for (size_t u = 0; u < NV; u++) {
      dist[u] = INF_D;
      prev_v[u] = -1;
      prev_e[u] = -1;
    }
    dist[src] = 0;
    size_t hlen = heap_push(heap, 0, (HeapEntry){0, (uint16_t)src});

    while (hlen > 0) {
      HeapEntry cur = heap_pop(heap, &hlen);
      size_t u = cur.node;
      if (cur.dist != dist[u]) continue;
      for (int32_t ei = head[u]; ei >= 0; ei = edges[ei].next) {
        FlowEdge ed = edges[ei];
        if (ed.cap > 0) {
          size_t v = ed.to;
          int64_t nd = cur.dist + (int64_t)ed.cost + pot[u] - pot[v];
          if (nd < dist[v]) {
            dist[v] = nd;
            prev_v[v] = (int32_t)u;
            prev_e[v] = ei;
            if (hlen < HEAP_CAP) hlen = heap_push(heap, hlen, (HeapEntry){nd, (uint16_t)v});
          }
        }
      }
    }
    if (dist[sink] >= INF_D) break;
    for (size_t u = 0; u < NV; u++) {
      if (dist[u] < INF_D) pot[u] += dist[u];
    }
    int32_t push_f = 1000000000;
    for (size_t cur = sink; cur != src; cur = (size_t)prev_v[cur]) {
      int32_t cap = edges[prev_e[cur]].cap;
      if (cap < push_f) push_f = cap;
    }
    for (size_t cur = sink; cur != src; cur = (size_t)prev_v[cur]) {
      size_t pe = (size_t)prev_e[cur];
      size_t re = edges[pe].rev;
      edges[pe].cap -= push_f;
      edges[re].cap += push_f;
    }
    total_flow += push_f;
    total_cost += (int64_t)push_f * pot[sink];
  }
  *out_flow = total_flow;
  *out_cost = total_cost;
}

int main(void) {
  int32_t *head = (int32_t *)calloc(NV, sizeof(int32_t));
  FlowEdge *edges = (FlowEdge *)calloc(MAX_EDGES, sizeof(FlowEdge));
  int64_t *pot = (int64_t *)calloc(NV, sizeof(int64_t));
  int64_t *dist = (int64_t *)calloc(NV, sizeof(int64_t));
  int32_t *prev_v = (int32_t *)calloc(NV, sizeof(int32_t));
  int32_t *prev_e = (int32_t *)calloc(NV, sizeof(int32_t));
  HeapEntry *heap = (HeapEntry *)calloc(HEAP_CAP, sizeof(HeapEntry));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t seed = splitmix64(0x3770deadbeefcafeULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    size_t ne = build_network(seed, head, edges);
    int64_t flow = 0, cost = 0;
    solve_mcmf_ssp(head, edges, pot, dist, prev_v, prev_e, heap, &flow, &cost);
    uint64_t ph = FNV_OFFSET;
    for (size_t u = 0; u < NV; u++) ph = fnv_mix(ph, (uint64_t)pot[u]);
    checksum =
        fnv_mix(fnv_mix(fnv_mix(fnv_mix(checksum, ne), (uint64_t)flow), (uint64_t)cost), ph);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0191_mcmf_ssp_dijkstra checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(head);
  free(edges);
  free(pot);
  free(dist);
  free(prev_v);
  free(prev_e);
  free(heap);
  return 0;
}
