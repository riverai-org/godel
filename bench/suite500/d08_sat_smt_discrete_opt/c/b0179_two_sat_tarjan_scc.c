#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 Domain 08 (`b0179_two_sat_tarjan_scc`): 2-SAT implication graph iterative Tarjan
   SCC solver with topological model extraction and full clause verification. */

enum {
  NVARS = 4096,
  NLITS = 8192,
  NCLAUSES = 12288,
  NEDGES = 24576,
  INSTANCES = 30
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

static void build_implication_graph(uint64_t seed, bool planted_mode, uint32_t *restrict cl_a,
                                    uint32_t *restrict cl_b, size_t *restrict deg,
                                    size_t *restrict adj_off, uint32_t *restrict adj_to) {
  uint64_t rng = seed;
  uint32_t planted[NVARS];
  for (size_t v = 0; v < NVARS; v++) {
    rng = splitmix64(rng);
    planted[v] = (uint32_t)(rng & 1ULL);
  }
  for (size_t u = 0; u < NLITS; u++) deg[u] = 0;
  for (size_t c = 0; c < NCLAUSES; c++) {
    rng = splitmix64(rng);
    uint32_t v0 = (uint32_t)(rng % NVARS);
    rng = splitmix64(rng);
    uint32_t v1 = (uint32_t)(rng % NVARS);
    if (v1 == v0) v1 = (v1 + 1U) % NVARS;
    rng = splitmix64(rng);
    uint32_t s0 = (uint32_t)(rng & 1ULL);
    uint32_t s1 = (uint32_t)((rng >> 1) & 1ULL);
    if (planted_mode) {
      bool ok0 = planted[v0] != s0;
      bool ok1 = planted[v1] != s1;
      if (!ok0 && !ok1) {
        if (((rng >> 2) & 1ULL) == 0ULL) s0 ^= 1U;
        else s1 ^= 1U;
      }
    }
    uint32_t la = (v0 << 1) | s0;
    uint32_t lb = (v1 << 1) | s1;
    cl_a[c] = la;
    cl_b[c] = lb;
    deg[la ^ 1U]++;
    deg[lb ^ 1U]++;
  }
  size_t sum = 0;
  for (size_t u = 0; u < NLITS; u++) {
    adj_off[u] = sum;
    sum += deg[u];
    deg[u] = 0;
  }
  adj_off[NLITS] = sum;
  for (size_t c = 0; c < NCLAUSES; c++) {
    size_t na = cl_a[c] ^ 1U;
    size_t nb = cl_b[c] ^ 1U;
    adj_to[adj_off[na] + deg[na]++] = cl_b[c];
    adj_to[adj_off[nb] + deg[nb]++] = cl_a[c];
  }
}

static uint32_t tarjan_scc(const size_t *restrict adj_off, const uint32_t *restrict adj_to,
                           uint32_t *restrict disc, uint32_t *restrict low, uint32_t *restrict comp,
                           uint8_t *restrict on_stk, uint32_t *restrict tarjan_stk,
                           uint32_t *restrict dfs_node, size_t *restrict dfs_edge) {
  for (size_t u = 0; u < NLITS; u++) {
    disc[u] = 0;
    low[u] = 0;
    comp[u] = 0;
    on_stk[u] = 0;
  }
  uint32_t timer = 0, ncomp = 0;
  size_t ttop = 0;

  for (size_t root = 0; root < NLITS; root++) {
    if (disc[root] != 0U) continue;
    size_t dtop = 0;
    timer++;
    disc[root] = timer;
    low[root] = timer;
    tarjan_stk[ttop++] = (uint32_t)root;
    on_stk[root] = 1;
    dfs_node[dtop] = (uint32_t)root;
    dfs_edge[dtop] = adj_off[root];
    dtop++;

    while (dtop > 0) {
      size_t u = dfs_node[dtop - 1];
      size_t ei = dfs_edge[dtop - 1];
      if (ei < adj_off[u + 1]) {
        dfs_edge[dtop - 1] = ei + 1;
        size_t w = adj_to[ei];
        if (disc[w] == 0U) {
          timer++;
          disc[w] = timer;
          low[w] = timer;
          tarjan_stk[ttop++] = (uint32_t)w;
          on_stk[w] = 1;
          dfs_node[dtop] = (uint32_t)w;
          dfs_edge[dtop] = adj_off[w];
          dtop++;
        } else if (on_stk[w] != 0U && disc[w] < low[u]) {
          low[u] = disc[w];
        }
      } else {
        dtop--;
        if (dtop > 0) {
          size_t p = dfs_node[dtop - 1];
          if (low[u] < low[p]) low[p] = low[u];
        }
        if (low[u] == disc[u]) {
          ncomp++;
          for (;;) {
            size_t x = tarjan_stk[--ttop];
            on_stk[x] = 0;
            comp[x] = ncomp;
            if (x == u) break;
          }
        }
      }
    }
  }
  return ncomp;
}

static void extract_and_verify(const uint32_t *restrict cl_a, const uint32_t *restrict cl_b,
                               const uint32_t *restrict comp, uint8_t *restrict val,
                               uint64_t *restrict out_sat, uint64_t *restrict out_mh) {
  for (size_t v = 0; v < NVARS; v++) {
    uint32_t cp = comp[v * 2], cn = comp[v * 2 + 1];
    if (cp == cn) {
      *out_sat = 0;
      *out_mh = FNV_OFFSET;
      return;
    }
    val[v] = cp < cn ? 1U : 0U;
  }
  uint64_t ok = 1ULL;
  for (size_t c = 0; c < NCLAUSES; c++) {
    uint32_t la = cl_a[c], lb = cl_b[c];
    bool oka = val[la >> 1] != (uint8_t)(la & 1U);
    bool okb = val[lb >> 1] != (uint8_t)(lb & 1U);
    if (!oka && !okb) ok = 0ULL;
  }
  uint64_t mh = FNV_OFFSET;
  for (size_t i = 0; i < NVARS; i += 64) {
    uint64_t word = 0;
    for (size_t bit = 0; bit < 64; bit++) {
      if (val[i + bit] != 0U) word |= (1ULL << bit);
    }
    mh = fnv_mix(mh, word);
  }
  *out_sat = ok;
  *out_mh = mh;
}

int main(void) {
  uint32_t *cl_a = (uint32_t *)calloc(NCLAUSES, sizeof(uint32_t));
  uint32_t *cl_b = (uint32_t *)calloc(NCLAUSES, sizeof(uint32_t));
  size_t *deg = (size_t *)calloc(NLITS, sizeof(size_t));
  size_t *adj_off = (size_t *)calloc(NLITS + 1, sizeof(size_t));
  uint32_t *adj_to = (uint32_t *)calloc(NEDGES, sizeof(uint32_t));
  uint32_t *disc = (uint32_t *)calloc(NLITS, sizeof(uint32_t));
  uint32_t *low = (uint32_t *)calloc(NLITS, sizeof(uint32_t));
  uint32_t *comp = (uint32_t *)calloc(NLITS, sizeof(uint32_t));
  uint8_t *on_stk = (uint8_t *)calloc(NLITS, sizeof(uint8_t));
  uint32_t *tarjan_stk = (uint32_t *)calloc(NLITS, sizeof(uint32_t));
  uint32_t *dfs_node = (uint32_t *)calloc(NLITS, sizeof(uint32_t));
  size_t *dfs_edge = (size_t *)calloc(NLITS, sizeof(size_t));
  uint8_t *val = (uint8_t *)calloc(NVARS, sizeof(uint8_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t seed = splitmix64(0x3540aabbccddeeffULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    bool planted_mode = (inst % 3) != 2;
    build_implication_graph(seed, planted_mode, cl_a, cl_b, deg, adj_off, adj_to);
    uint32_t ncomp = tarjan_scc(adj_off, adj_to, disc, low, comp, on_stk, tarjan_stk, dfs_node,
                                dfs_edge);
    uint64_t sat = 0, mh = 0;
    extract_and_verify(cl_a, cl_b, comp, val, &sat, &mh);
    checksum = fnv_mix(fnv_mix(fnv_mix(checksum, (uint64_t)ncomp), sat), mh);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0179_two_sat_tarjan_scc checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(cl_a);
  free(cl_b);
  free(deg);
  free(adj_off);
  free(adj_to);
  free(disc);
  free(low);
  free(comp);
  free(on_stk);
  free(tarjan_stk);
  free(dfs_node);
  free(dfs_edge);
  free(val);
  return 0;
}
