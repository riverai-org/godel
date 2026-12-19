#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 08 (`b0189_cvrp_clarke_wright`): Capacitated Vehicle Routing Problem (CVRP)
   solver using Clarke-Wright parallel savings, intra-route 2-opt, and inter-route relocate. */

enum {
  NCUST = 100,
  NNODES = 101,
  VEH_CAP = 120,
  MAX_SAV = 4950,
  INSTANCES = 36
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

typedef struct {
  int32_t val;
  uint8_t i;
  uint8_t j;
} Saving;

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

static inline int32_t isqrt_u64(uint64_t x) {
  uint64_t r = 0, bit = 1ULL << 30, n = x;
  while (bit > n) bit >>= 2;
  while (bit != 0ULL) {
    if (n >= r + bit) {
      n -= r + bit;
      r = (r >> 1) + bit;
    } else {
      r >>= 1;
    }
    bit >>= 2;
  }
  return (int32_t)r;
}

static void gen_cvrp(uint64_t seed, int32_t *restrict cx, int32_t *restrict cy,
                     int32_t *restrict dem, int32_t *restrict dist) {
  uint64_t rng = seed;
  cx[0] = 500;
  cy[0] = 500;
  dem[0] = 0;
  for (size_t i = 1; i < NNODES; i++) {
    rng = splitmix64(rng);
    cx[i] = (int32_t)(rng % 1000ULL);
    rng = splitmix64(rng);
    cy[i] = (int32_t)(rng % 1000ULL);
    rng = splitmix64(rng);
    dem[i] = 5 + (int32_t)(rng % 26ULL);
  }
  for (size_t i = 0; i < NNODES; i++) {
    dist[i * NNODES + i] = 0;
    for (size_t j = i + 1; j < NNODES; j++) {
      int64_t dx = cx[i] - cx[j], dy = cy[i] - cy[j];
      int32_t d = isqrt_u64((uint64_t)(dx * dx + dy * dy));
      dist[i * NNODES + j] = d;
      dist[j * NNODES + i] = d;
    }
  }
}

static void sort_savings(Saving *restrict a, Saving *restrict tmp, size_t n) {
  for (size_t width = 1; width < n; width <<= 1) {
    for (size_t left = 0; left < n; left += width << 1) {
      size_t mid = left + width < n ? left + width : n;
      size_t right = left + (width << 1) < n ? left + (width << 1) : n;
      size_t i = left, j = mid, k = left;
      while (i < mid && j < right) {
        Saving sa = a[i], sb = a[j];
        if (sa.val > sb.val ||
            (sa.val == sb.val && (sa.i < sb.i || (sa.i == sb.i && sa.j < sb.j)))) {
          tmp[k++] = sa;
          i++;
        } else {
          tmp[k++] = sb;
          j++;
        }
      }
      while (i < mid) tmp[k++] = a[i++];
      while (j < right) tmp[k++] = a[j++];
      memcpy(a + left, tmp + left, (right - left) * sizeof(Saving));
    }
  }
}

static inline void reverse_route(uint8_t *restrict rt_nodes, size_t r, size_t lo, size_t hi) {
  uint8_t *restrict row = rt_nodes + r * NCUST;
  while (lo < hi) {
    uint8_t t = row[lo];
    row[lo++] = row[hi];
    row[hi--] = t;
  }
}

static void clarke_wright(const int32_t *restrict dist, const int32_t *restrict dem,
                          Saving *restrict sav, Saving *restrict sav_tmp, size_t *restrict cust_rt,
                          uint8_t *restrict rt_nodes, size_t *restrict rt_len,
                          int32_t *restrict rt_load) {
  size_t nsav = 0;
  for (size_t i = 1; i < NNODES; i++) {
    for (size_t j = i + 1; j < NNODES; j++) {
      int32_t s = dist[i] + dist[j] - dist[i * NNODES + j];
      sav[nsav++] = (Saving){s, (uint8_t)i, (uint8_t)j};
    }
  }
  sort_savings(sav, sav_tmp, nsav);

  for (size_t c = 0; c < NCUST; c++) {
    cust_rt[c + 1] = c;
    rt_nodes[c * NCUST] = (uint8_t)(c + 1);
    rt_len[c] = 1;
    rt_load[c] = dem[c + 1];
  }

  for (size_t k = 0; k < nsav; k++) {
    size_t ci = sav[k].i, cj = sav[k].j;
    size_t ri = cust_rt[ci], rj = cust_rt[cj];
    if (ri == rj || rt_load[ri] + rt_load[rj] > VEH_CAP) continue;
    size_t li = rt_len[ri], lj = rt_len[rj];
    if (li == 0 || lj == 0) continue;
    bool i_first = rt_nodes[ri * NCUST] == ci;
    bool i_last = rt_nodes[ri * NCUST + li - 1] == ci;
    bool j_first = rt_nodes[rj * NCUST] == cj;
    bool j_last = rt_nodes[rj * NCUST + lj - 1] == cj;
    if (!(i_first || i_last) || !(j_first || j_last)) continue;
    if (i_first && !i_last) reverse_route(rt_nodes, ri, 0, li - 1);
    if (j_last && !j_first) reverse_route(rt_nodes, rj, 0, lj - 1);
    for (size_t p = 0; p < lj; p++) {
      uint8_t node = rt_nodes[rj * NCUST + p];
      rt_nodes[ri * NCUST + li + p] = node;
      cust_rt[node] = ri;
    }
    rt_len[ri] = li + lj;
    rt_load[ri] += rt_load[rj];
    rt_len[rj] = 0;
    rt_load[rj] = 0;
  }
}

static void optimize_routes(const int32_t *restrict dist, const int32_t *restrict dem,
                            uint8_t *restrict rt_nodes, size_t *restrict rt_len,
                            int32_t *restrict rt_load, int32_t *restrict out_cost,
                            uint64_t *restrict out_rh) {
  for (size_t r = 0; r < NCUST; r++) {
    size_t len = rt_len[r];
    if (len < 3) continue;
    uint8_t *restrict row = rt_nodes + r * NCUST;
    for (size_t pass = 0; pass < 32; pass++) {
      bool imp = false;
      for (size_t i = 0; i + 1 < len; i++) {
        size_t a = i == 0 ? 0 : row[i - 1];
        size_t b = row[i];
        for (size_t j = i + 1; j < len; j++) {
          size_t c = row[j];
          size_t d = (j + 1 == len) ? 0 : row[j + 1];
          int32_t gain = dist[a * NNODES + b] + dist[c * NNODES + d] -
                         (dist[a * NNODES + c] + dist[b * NNODES + d]);
          if (gain > 0) {
            reverse_route(rt_nodes, r, i, j);
            imp = true;
            break;
          }
        }
      }
      if (!imp) break;
    }
  }

  for (size_t pass = 0; pass < 8; pass++) {
    bool imp = false;
    for (size_t r1 = 0; r1 < NCUST; r1++) {
      size_t l1 = rt_len[r1];
      if (l1 == 0) continue;
      for (size_t p1 = 0; p1 < l1; p1++) {
        size_t u = rt_nodes[r1 * NCUST + p1];
        int32_t du = dem[u];
        size_t prev1 = p1 == 0 ? 0 : rt_nodes[r1 * NCUST + p1 - 1];
        size_t next1 = (p1 + 1 == l1) ? 0 : rt_nodes[r1 * NCUST + p1 + 1];
        int32_t rem_delta =
            dist[prev1 * NNODES + next1] - dist[prev1 * NNODES + u] - dist[u * NNODES + next1];
        size_t best_r2 = NCUST, best_p2 = 0;
        int32_t best_gain = 0;
        for (size_t r2 = 0; r2 < NCUST; r2++) {
          size_t l2 = rt_len[r2];
          if (r2 == r1 || l2 == 0 || rt_load[r2] + du > VEH_CAP) continue;
          for (size_t p2 = 0; p2 <= l2; p2++) {
            size_t prev2 = p2 == 0 ? 0 : rt_nodes[r2 * NCUST + p2 - 1];
            size_t next2 = (p2 == l2) ? 0 : rt_nodes[r2 * NCUST + p2];
            int32_t ins_delta =
                dist[prev2 * NNODES + u] + dist[u * NNODES + next2] - dist[prev2 * NNODES + next2];
            int32_t gain = -(rem_delta + ins_delta);
            if (gain > best_gain) {
              best_gain = gain;
              best_r2 = r2;
              best_p2 = p2;
            }
          }
        }
        if (best_r2 < NCUST) {
          for (size_t k = p1; k + 1 < l1; k++) rt_nodes[r1 * NCUST + k] = rt_nodes[r1 * NCUST + k + 1];
          rt_len[r1] = l1 - 1;
          rt_load[r1] -= du;
          size_t l2 = rt_len[best_r2];
          for (size_t k = l2; k > best_p2; k--) {
            rt_nodes[best_r2 * NCUST + k] = rt_nodes[best_r2 * NCUST + k - 1];
          }
          rt_nodes[best_r2 * NCUST + best_p2] = (uint8_t)u;
          rt_len[best_r2] = l2 + 1;
          rt_load[best_r2] += du;
          imp = true;
          break;
        }
      }
    }
    if (!imp) break;
  }

  int32_t total_cost = 0;
  uint64_t rh = FNV_OFFSET;
  for (size_t r = 0; r < NCUST; r++) {
    size_t len = rt_len[r];
    if (len == 0) continue;
    const uint8_t *restrict row = rt_nodes + r * NCUST;
    size_t prev = 0;
    for (size_t k = 0; k < len; k++) {
      size_t cur = row[k];
      total_cost += dist[prev * NNODES + cur];
      rh = fnv_mix(rh, cur);
      prev = cur;
    }
    total_cost += dist[prev * NNODES];
  }
  *out_cost = total_cost;
  *out_rh = rh;
}

int main(void) {
  int32_t *cx = (int32_t *)calloc(NNODES, sizeof(int32_t));
  int32_t *cy = (int32_t *)calloc(NNODES, sizeof(int32_t));
  int32_t *dem = (int32_t *)calloc(NNODES, sizeof(int32_t));
  int32_t *dist = (int32_t *)calloc(NNODES * NNODES, sizeof(int32_t));
  Saving *sav = (Saving *)calloc(MAX_SAV, sizeof(Saving));
  Saving *sav_tmp = (Saving *)calloc(MAX_SAV, sizeof(Saving));
  size_t *cust_rt = (size_t *)calloc(NNODES, sizeof(size_t));
  uint8_t *rt_nodes = (uint8_t *)calloc(NCUST * NCUST, sizeof(uint8_t));
  size_t *rt_len = (size_t *)calloc(NCUST, sizeof(size_t));
  int32_t *rt_load = (int32_t *)calloc(NCUST, sizeof(int32_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t seed = splitmix64(0x3740334455667788ULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    gen_cvrp(seed, cx, cy, dem, dist);
    clarke_wright(dist, dem, sav, sav_tmp, cust_rt, rt_nodes, rt_len, rt_load);
    int32_t cost = 0;
    uint64_t rh = 0;
    optimize_routes(dist, dem, rt_nodes, rt_len, rt_load, &cost, &rh);
    checksum = fnv_mix(fnv_mix(checksum, (uint64_t)cost), rh);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0189_cvrp_clarke_wright checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(cx);
  free(cy);
  free(dem);
  free(dist);
  free(sav);
  free(sav_tmp);
  free(cust_rt);
  free(rt_nodes);
  free(rt_len);
  free(rt_load);
  return 0;
}
