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
typedef struct { uint32_t a, b, c, d; } Quad;
typedef struct { uint64_t key; uint32_t vid, f0, f1, cnt; } EdgeSlot;
typedef struct { Vec3 *verts; Quad *quads; size_t nv, nf; } QuadMesh;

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

static QuadMesh build_cube(void) {
  Vec3 *v = (Vec3 *)malloc(8 * sizeof(Vec3));
  Quad *q = (Quad *)malloc(6 * sizeof(Quad));
  v[0]=(Vec3){-1.0,-1.0,-1.0}; v[1]=(Vec3){1.1,-1.0,-1.0}; v[2]=(Vec3){1.1,1.2,-1.0}; v[3]=(Vec3){-1.0,1.2,-1.0};
  v[4]=(Vec3){-1.0,-1.0,1.0};  v[5]=(Vec3){1.1,-1.0,1.0};  v[6]=(Vec3){1.1,1.2,1.0};  v[7]=(Vec3){-1.0,1.2,1.0};
  const Quad init[6] = {{0,3,2,1},{4,5,6,7},{0,1,5,4},{2,3,7,6},{1,2,6,5},{3,0,4,7}};
  memcpy(q, init, sizeof(init));
  return (QuadMesh){v, q, 8, 6};
}

static uint32_t edge_lookup(EdgeSlot *restrict table, size_t mask, uint32_t u, uint32_t v,
                            uint32_t fid, uint32_t *restrict next_vid) {
  uint64_t k = edge_key(u, v);
  size_t idx = hash_u64(k) & mask;
  while (table[idx].key != 0 && table[idx].key != k) idx = (idx + 1) & mask;
  if (table[idx].key == 0) {
    uint32_t vid = (*next_vid)++;
    table[idx] = (EdgeSlot){k, vid, fid, 0, 1};
    return vid;
  }
  table[idx].f1 = fid;
  table[idx].cnt++;
  return table[idx].vid;
}

static QuadMesh catmull_clark(const QuadMesh *restrict mesh) {
  size_t nv = mesh->nv, nf = mesh->nf;
  size_t cap = 64;
  while (cap < nf * 8) cap *= 2;
  size_t mask = cap - 1;
  EdgeSlot *table = (EdgeSlot *)calloc(cap, sizeof(EdgeSlot));
  Vec3 *face_pts = (Vec3 *)malloc(nf * sizeof(Vec3));
  Vec3 *face_sum = (Vec3 *)calloc(nv, sizeof(Vec3));
  uint32_t *face_cnt = (uint32_t *)calloc(nv, sizeof(uint32_t));
  Quad *new_quads = (Quad *)malloc(nf * 4 * sizeof(Quad));
  uint32_t next_vid = (uint32_t)(nv + nf);
  for (size_t fi = 0; fi < nf; fi++) {
    Quad q = mesh->quads[fi];
    Vec3 fp = v3_scale(v3_add(v3_add(mesh->verts[q.a], mesh->verts[q.b]),
                              v3_add(mesh->verts[q.c], mesh->verts[q.d])), 0.25);
    face_pts[fi] = fp;
    face_sum[q.a] = v3_add(face_sum[q.a], fp); face_cnt[q.a]++;
    face_sum[q.b] = v3_add(face_sum[q.b], fp); face_cnt[q.b]++;
    face_sum[q.c] = v3_add(face_sum[q.c], fp); face_cnt[q.c]++;
    face_sum[q.d] = v3_add(face_sum[q.d], fp); face_cnt[q.d]++;
    uint32_t fvid = (uint32_t)(nv + fi);
    uint32_t eab = edge_lookup(table, mask, q.a, q.b, (uint32_t)fi, &next_vid);
    uint32_t ebc = edge_lookup(table, mask, q.b, q.c, (uint32_t)fi, &next_vid);
    uint32_t ecd = edge_lookup(table, mask, q.c, q.d, (uint32_t)fi, &next_vid);
    uint32_t eda = edge_lookup(table, mask, q.d, q.a, (uint32_t)fi, &next_vid);
    new_quads[fi * 4 + 0] = (Quad){q.a, eab, fvid, eda};
    new_quads[fi * 4 + 1] = (Quad){q.b, ebc, fvid, eab};
    new_quads[fi * 4 + 2] = (Quad){q.c, ecd, fvid, ebc};
    new_quads[fi * 4 + 3] = (Quad){q.d, eda, fvid, ecd};
  }
  size_t total_v = (size_t)next_vid;
  Vec3 *out_v = (Vec3 *)calloc(total_v, sizeof(Vec3));
  memcpy(out_v + nv, face_pts, nf * sizeof(Vec3));
  Vec3 *edge_mid_sum = (Vec3 *)calloc(nv, sizeof(Vec3));
  uint32_t *edge_cnt = (uint32_t *)calloc(nv, sizeof(uint32_t));
  for (size_t i = 0; i < cap; i++) {
    EdgeSlot sl = table[i];
    if (sl.key != 0) {
      uint64_t clean = sl.key & 0x7fffffffffffffffULL;
      size_t u = (size_t)(clean >> 32), v = (size_t)(clean & 0xffffffffULL);
      Vec3 mid = v3_scale(v3_add(mesh->verts[u], mesh->verts[v]), 0.5);
      edge_mid_sum[u] = v3_add(edge_mid_sum[u], mid); edge_cnt[u]++;
      edge_mid_sum[v] = v3_add(edge_mid_sum[v], mid); edge_cnt[v]++;
      if (sl.cnt >= 2) {
        out_v[sl.vid] = v3_scale(v3_add(v3_add(mesh->verts[u], mesh->verts[v]),
                                        v3_add(face_pts[sl.f0], face_pts[sl.f1])), 0.25);
      } else {
        out_v[sl.vid] = mid;
      }
    }
  }
  for (size_t i = 0; i < nv; i++) {
    double n = (double)edge_cnt[i];
    double inv_n = fdiv_d(1.0, n);
    Vec3 f_avg = v3_scale(face_sum[i], fdiv_d(1.0, (double)face_cnt[i]));
    Vec3 r_avg = v3_scale(edge_mid_sum[i], inv_n);
    out_v[i] = v3_scale(v3_add(v3_add(f_avg, v3_scale(r_avg, 2.0)), v3_scale(mesh->verts[i], n - 3.0)), inv_n);
  }
  free(table); free(face_pts); free(face_sum); free(face_cnt); free(edge_mid_sum); free(edge_cnt);
  return (QuadMesh){out_v, new_quads, total_v, nf * 4};
}

static uint64_t digest(const QuadMesh *restrict m) {
  double sx = 0.0, sy = 0.0, sz = 0.0;
  for (size_t i = 0; i < m->nv; i++) {
    Vec3 v = m->verts[i];
    sx += v.x * v.x; sy += v.y * v.y; sz += v.z * v.z;
  }
  uint64_t qx = (uint64_t)round_nearest_i64(sx * 1000.0);
  uint64_t qy = (uint64_t)round_nearest_i64(sy * 1000.0);
  uint64_t qz = (uint64_t)round_nearest_i64(sz * 1000.0);
  return ((uint64_t)m->nv * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)m->nf * 131ULL) ^ qx ^ (qy << 16) ^ (qz << 32);
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 3; rep++) {
    QuadMesh m = build_cube();
    for (size_t lvl = 0; lvl < 6; lvl++) {
      QuadMesh next = catmull_clark(&m);
      free(m.verts); free(m.quads);
      m = next;
    }
    checksum = (checksum ^ digest(&m)) * 0x100000001b3ULL;
    free(m.verts); free(m.quads);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0251_catmull_clark_subdiv checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
