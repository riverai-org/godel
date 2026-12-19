#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define K_NN 16
#define INF 1.0e30

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double mf;
  memcpy(&mf, &mb, sizeof(mf));
  double sh = x + mf;
  uint64_t sb;
  memcpy(&sb, &sh, sizeof(sb));
  return (int64_t)(sb - mb);
}

static inline double rand_sym(uint64_t rng) {
  return (double)((rng >> 11) & 65535ULL) * 0.000030517578125 - 1.0;
}

typedef struct { double x, y, z, flux; } Photon;
typedef struct { double split_val; uint8_t axis; int32_t left, right; uint32_t first, count; } KdNode;

static inline double p_coord(Photon p, size_t ax) { return ax == 0 ? p.x : (ax == 1 ? p.y : p.z); }

static size_t build_kdtree(Photon *restrict photons, size_t n, KdNode *restrict nodes) {
  nodes[0] = (KdNode){0.0, 0, -1, -1, 0, (uint32_t)n};
  size_t nnodes = 1, work[128], wp = 1;
  work[0] = 0;
  while (wp > 0) {
    size_t ni = work[--wp];
    KdNode nd = nodes[ni];
    size_t count = nd.count;
    if (count <= 16) continue;
    size_t first = nd.first;
    double minx = INF, maxx = -INF, miny = INF, maxy = -INF, minz = INF, maxz = -INF;
    for (size_t i = first; i < first + count; i++) {
      Photon p = photons[i];
      if (p.x < minx) minx = p.x; if (p.x > maxx) maxx = p.x;
      if (p.y < miny) miny = p.y; if (p.y > maxy) maxy = p.y;
      if (p.z < minz) minz = p.z; if (p.z > maxz) maxz = p.z;
    }
    double sx = maxx - minx, sy = maxy - miny, sz = maxz - minz;
    size_t ax = (sx >= sy && sx >= sz) ? 0 : (sy >= sz ? 1 : 2);
    double pivot = ax == 0 ? 0.5 * (minx + maxx) : (ax == 1 ? 0.5 * (miny + maxy) : 0.5 * (minz + maxz));
    size_t i = first, j = first + count - 1;
    while (i <= j) {
      if (p_coord(photons[i], ax) < pivot) i++;
      else {
        Photon tmp = photons[i]; photons[i] = photons[j]; photons[j] = tmp;
        if (j == 0) break;
        j--;
      }
    }
    size_t lcnt = i - first;
    if (lcnt == 0 || lcnt == count) continue;
    size_t li = nnodes;
    nodes[li] = (KdNode){0.0, 0, -1, -1, (uint32_t)first, (uint32_t)lcnt};
    nodes[li + 1] = (KdNode){0.0, 0, -1, -1, (uint32_t)i, (uint32_t)(count - lcnt)};
    nnodes += 2;
    nodes[ni] = (KdNode){pivot, (uint8_t)ax, (int32_t)li, (int32_t)(li + 1), nd.first, 0};
    work[wp++] = li + 1;
    work[wp++] = li;
  }
  return nnodes;
}

static double query_knn(const Photon *restrict photons, const KdNode *restrict nodes, double qx, double qy, double qz) {
  double hd2[K_NN], hflux[K_NN];
  for (size_t i = 0; i < K_NN; i++) { hd2[i] = INF; hflux[i] = 0.0; }
  size_t worst = 0, stack[64], sp = 1;
  double max_d2 = INF;
  stack[0] = 0;
  while (sp > 0) {
    KdNode nd = nodes[stack[--sp]];
    if (nd.count > 0) {
      for (size_t i = nd.first; i < nd.first + nd.count; i++) {
        Photon p = photons[i];
        double dx = p.x - qx, dy = p.y - qy, dz = p.z - qz;
        double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < max_d2) {
          hd2[worst] = d2; hflux[worst] = p.flux;
          size_t wi = 0; double wd = hd2[0];
          for (size_t k = 1; k < K_NN; k++) if (hd2[k] > wd) { wd = hd2[k]; wi = k; }
          worst = wi; max_d2 = wd;
        }
      }
    } else {
      double qv = nd.axis == 0 ? qx : (nd.axis == 1 ? qy : qz);
      double diff = qv - nd.split_val;
      size_t near = (size_t)(diff <= 0.0 ? nd.left : nd.right);
      size_t far = (size_t)(diff <= 0.0 ? nd.right : nd.left);
      if (diff * diff < max_d2 && sp < 64) stack[sp++] = far;
      if (sp < 64) stack[sp++] = near;
    }
  }
  double flux_sum = 0.0;
  for (size_t k = 0; k < K_NN; k++) {
    double w = 1.0 - hd2[k] / (max_d2 + 1.0e-9);
    if (w > 0.0) flux_sum += hflux[k] * w;
  }
  return flux_sum / (3.141592653589793 * max_d2 + 1.0e-6);
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t np = 16384;
  Photon *photons = (Photon *)malloc(np * sizeof(Photon));
  KdNode *nodes = (KdNode *)malloc(np * 2 * sizeof(KdNode));
  uint64_t rng = 0xb05484d7ULL;
  for (size_t i = 0; i < np; i++) {
    rng = splitmix64(rng); double x = rand_sym(rng) * 10.0;
    rng = splitmix64(rng); double y = rand_sym(rng) * 10.0;
    rng = splitmix64(rng); double z = rand_sym(rng) * 10.0;
    rng = splitmix64(rng); double f = 0.5 + (rand_sym(rng) + 1.0) * 0.5;
    photons[i] = (Photon){x, y, z, f};
  }
  size_t nnodes = build_kdtree(photons, np, nodes);
  rng = 0xb0548909ULL;
  double rad_sum = 0.0;
  for (size_t q = 0; q < 8192; q++) {
    rng = splitmix64(rng); double qx = rand_sym(rng) * 9.0;
    rng = splitmix64(rng); double qy = rand_sym(rng) * 9.0;
    rng = splitmix64(rng); double qz = rand_sym(rng) * 9.0;
    rad_sum += query_knn(photons, nodes, qx, qy, qz);
  }
  uint64_t qr = (uint64_t)round_nearest_i64(rad_sum * 100.0);
  uint64_t checksum = ((uint64_t)nnodes * 0x9e3779b97f4a7c15ULL) ^ qr;
  uint64_t t1 = clock_ns();
  printf("RESULT b0274_kdtree_photon_knn checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(photons); free(nodes);
  return 0;
}
