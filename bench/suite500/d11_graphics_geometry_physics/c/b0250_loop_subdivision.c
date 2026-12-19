#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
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

static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y, z; } Vec3;
typedef struct { uint32_t a, b, c; } TriIdx;
typedef struct { uint64_t key; uint32_t odd_v, opp0, opp1, cnt; } EdgeSlot;
typedef struct { Vec3 *verts; TriIdx *tris; size_t nv, nt; } TriMesh;

static inline Vec3 v3_add(Vec3 a, Vec3 b) { return (Vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 v3_scale(Vec3 a, double s) { return (Vec3){a.x * s, a.y * s, a.z * s}; }

static inline uint64_t edge_key(uint32_t u, uint32_t v) {
  uint32_t lo = u < v ? u : v, hi = u < v ? v : u;
  return ((uint64_t)lo << 32) | (uint64_t)hi | (1ULL << 63);
}

static inline size_t hash_u64(uint64_t k) {
  uint64_t z = k * 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  return (size_t)(z ^ (z >> 27));
}

static TriMesh build_octahedron(void) {
  Vec3 *v = (Vec3 *)malloc(6 * sizeof(Vec3));
  TriIdx *t = (TriIdx *)malloc(8 * sizeof(TriIdx));
  v[0] = (Vec3){1.0, 0.0, 0.0}; v[1] = (Vec3){-1.0, 0.0, 0.0};
  v[2] = (Vec3){0.0, 1.2, 0.0}; v[3] = (Vec3){0.0, -1.2, 0.0};
  v[4] = (Vec3){0.0, 0.0, 1.1}; v[5] = (Vec3){0.0, 0.0, -1.1};
  const TriIdx init[8] = {{0,2,4},{2,1,4},{1,3,4},{3,0,4},{2,0,5},{1,2,5},{3,1,5},{0,3,5}};
  memcpy(t, init, sizeof(init));
  return (TriMesh){v, t, 6, 8};
}

static uint32_t find_or_insert_edge(EdgeSlot *restrict table, size_t mask,
                                    uint32_t u, uint32_t v, uint32_t opp,
                                    uint32_t *restrict next_vid) {
  uint64_t k = edge_key(u, v);
  size_t idx = hash_u64(k) & mask;
  while (table[idx].key != 0 && table[idx].key != k) idx = (idx + 1) & mask;
  if (table[idx].key == 0) {
    uint32_t vid = (*next_vid)++;
    table[idx] = (EdgeSlot){k, vid, opp, 0, 1};
    return vid;
  }
  table[idx].opp1 = opp;
  table[idx].cnt++;
  return table[idx].odd_v;
}

static TriMesh loop_subdivide(const TriMesh *restrict mesh) {
  size_t nv = mesh->nv, nt = mesh->nt;
  size_t cap = 64;
  while (cap < nt * 6) cap *= 2;
  size_t mask = cap - 1;
  EdgeSlot *table = (EdgeSlot *)calloc(cap, sizeof(EdgeSlot));
  TriIdx *new_tris = (TriIdx *)malloc(nt * 4 * sizeof(TriIdx));
  uint32_t next_vid = (uint32_t)nv;
  for (size_t i = 0; i < nt; i++) {
    TriIdx tri = mesh->tris[i];
    uint32_t eab = find_or_insert_edge(table, mask, tri.a, tri.b, tri.c, &next_vid);
    uint32_t ebc = find_or_insert_edge(table, mask, tri.b, tri.c, tri.a, &next_vid);
    uint32_t eca = find_or_insert_edge(table, mask, tri.c, tri.a, tri.b, &next_vid);
    new_tris[i * 4 + 0] = (TriIdx){tri.a, eab, eca};
    new_tris[i * 4 + 1] = (TriIdx){tri.b, ebc, eab};
    new_tris[i * 4 + 2] = (TriIdx){tri.c, eca, ebc};
    new_tris[i * 4 + 3] = (TriIdx){eab, ebc, eca};
  }
  size_t total_v = (size_t)next_vid;
  Vec3 *out_v = (Vec3 *)calloc(total_v, sizeof(Vec3));
  Vec3 *nbr_sum = (Vec3 *)calloc(nv, sizeof(Vec3));
  uint32_t *valence = (uint32_t *)calloc(nv, sizeof(uint32_t));
  for (size_t i = 0; i < cap; i++) {
    EdgeSlot sl = table[i];
    if (sl.key != 0) {
      uint64_t clean = sl.key & 0x7fffffffffffffffULL;
      size_t u = (size_t)(clean >> 32), v = (size_t)(clean & 0xffffffffULL);
      Vec3 pu = mesh->verts[u], pv = mesh->verts[v];
      nbr_sum[u] = v3_add(nbr_sum[u], pv); valence[u]++;
      nbr_sum[v] = v3_add(nbr_sum[v], pu); valence[v]++;
      if (sl.cnt >= 2) {
        Vec3 p0 = mesh->verts[sl.opp0], p1 = mesh->verts[sl.opp1];
        out_v[sl.odd_v] = v3_add(v3_scale(v3_add(pu, pv), 0.375), v3_scale(v3_add(p0, p1), 0.125));
      } else {
        out_v[sl.odd_v] = v3_scale(v3_add(pu, pv), 0.5);
      }
    }
  }
  for (size_t i = 0; i < nv; i++) {
    uint32_t n = valence[i];
    double beta = (n == 3) ? 0.1875 : fdiv_d(3.0, 8.0 * (double)n);
    double w_self = 1.0 - (double)n * beta;
    out_v[i] = v3_add(v3_scale(mesh->verts[i], w_self), v3_scale(nbr_sum[i], beta));
  }
  free(table); free(nbr_sum); free(valence);
  return (TriMesh){out_v, new_tris, total_v, nt * 4};
}

static uint64_t mesh_digest(const TriMesh *restrict m) {
  double sx = 0.0, sy = 0.0, sz = 0.0;
  for (size_t i = 0; i < m->nv; i++) {
    Vec3 v = m->verts[i];
    sx += v.x * v.x; sy += v.y * v.y; sz += v.z * v.z;
  }
  uint64_t qx = (uint64_t)round_nearest_i64(sx * 1000.0);
  uint64_t qy = (uint64_t)round_nearest_i64(sy * 1000.0);
  uint64_t qz = (uint64_t)round_nearest_i64(sz * 1000.0);
  return ((uint64_t)m->nv * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)m->nt * 131ULL) ^ qx ^ (qy << 16) ^ (qz << 32);
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 3; rep++) {
    TriMesh m = build_octahedron();
    for (size_t lvl = 0; lvl < 6; lvl++) {
      TriMesh next = loop_subdivide(&m);
      free(m.verts); free(m.tris);
      m = next;
    }
    checksum = (checksum ^ mesh_digest(&m)) * 0x100000001b3ULL;
    free(m.verts); free(m.tris);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0250_loop_subdivision checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
