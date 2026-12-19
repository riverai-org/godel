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

static inline double fabs_d(double a) { return a < 0.0 ? -a : a; }

typedef struct { double x, y, z; } Vec3;
typedef struct { double m0, m1, m2, m3, m4, m5, m6, m7, m8, m9; } SymMat;
typedef struct { double cost; uint32_t u, v, ver_u, ver_v; Vec3 pos; } Collapse;

static inline Vec3 v3_add(Vec3 a, Vec3 b) { return (Vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 v3_scale(Vec3 a, double s) { return (Vec3){a.x * s, a.y * s, a.z * s}; }
static inline double v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 v3_cross(Vec3 a, Vec3 b) {
  return (Vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

static inline SymMat sym_plane(double a, double b, double c, double d) {
  return (SymMat){a*a, a*b, a*c, a*d, b*b, b*c, b*d, c*c, c*d, d*d};
}
static inline SymMat sym_add(SymMat a, SymMat b) {
  return (SymMat){a.m0+b.m0, a.m1+b.m1, a.m2+b.m2, a.m3+b.m3, a.m4+b.m4,
                  a.m5+b.m5, a.m6+b.m6, a.m7+b.m7, a.m8+b.m8, a.m9+b.m9};
}
static inline double sym_eval(SymMat q, Vec3 p) {
  double x = p.x, y = p.y, z = p.z;
  return q.m0*x*x + 2.0*q.m1*x*y + 2.0*q.m2*x*z + 2.0*q.m3*x +
         q.m4*y*y + 2.0*q.m5*y*z + 2.0*q.m6*y + q.m7*z*z + 2.0*q.m8*z + q.m9;
}

static void sym_solve(SymMat q, Vec3 p0, Vec3 p1, Vec3 *restrict out_p, double *restrict out_c) {
  double det = q.m0 * (q.m4 * q.m7 - q.m5 * q.m5) -
               q.m1 * (q.m1 * q.m7 - q.m5 * q.m2) +
               q.m2 * (q.m1 * q.m5 - q.m4 * q.m2);
  if (fabs_d(det) > 1.0e-8) {
    double inv = 1.0 / det;
    double rx = -q.m3, ry = -q.m6, rz = -q.m8;
    Vec3 p = {
        (rx * (q.m4 * q.m7 - q.m5 * q.m5) - q.m1 * (ry * q.m7 - q.m5 * rz) + q.m2 * (ry * q.m5 - q.m4 * rz)) * inv,
        (q.m0 * (ry * q.m7 - q.m5 * rz) - rx * (q.m1 * q.m7 - q.m5 * q.m2) + q.m2 * (q.m1 * rz - ry * q.m2)) * inv,
        (q.m0 * (q.m4 * rz - ry * q.m5) - q.m1 * (q.m1 * rz - ry * q.m2) + rx * (q.m1 * q.m5 - q.m4 * q.m2)) * inv,
    };
    double e = sym_eval(q, p);
    *out_p = p; *out_c = e < 0.0 ? 0.0 : e;
    return;
  }
  Vec3 mid = v3_scale(v3_add(p0, p1), 0.5);
  double e0 = sym_eval(q, p0), e1 = sym_eval(q, p1), em = sym_eval(q, mid);
  if (em <= e0 && em <= e1) { *out_p = mid; *out_c = em < 0.0 ? 0.0 : em; }
  else if (e0 <= e1) { *out_p = p0; *out_c = e0 < 0.0 ? 0.0 : e0; }
  else { *out_p = p1; *out_c = e1 < 0.0 ? 0.0 : e1; }
}

typedef struct { Collapse *data; size_t len, cap; } MinHeap;

static void heap_push(MinHeap *restrict h, Collapse item) {
  if (h->len == h->cap) {
    h->cap = h->cap ? h->cap * 2 : 1024;
    h->data = (Collapse *)realloc(h->data, h->cap * sizeof(Collapse));
  }
  size_t i = h->len++;
  while (i > 0) {
    size_t p = (i - 1) >> 1;
    if (h->data[p].cost <= item.cost) break;
    h->data[i] = h->data[p];
    i = p;
  }
  h->data[i] = item;
}

static Collapse heap_pop(MinHeap *restrict h) {
  Collapse top = h->data[0];
  Collapse last = h->data[--h->len];
  size_t n = h->len;
  if (n > 0) {
    size_t i = 0;
    for (;;) {
      size_t l = i * 2 + 1;
      if (l >= n) break;
      size_t r = l + 1;
      size_t c = (r < n && h->data[r].cost < h->data[l].cost) ? r : l;
      if (last.cost <= h->data[c].cost) break;
      h->data[i] = h->data[c];
      i = c;
    }
    h->data[i] = last;
  }
  return top;
}

static uint32_t find_root(uint32_t *restrict parent, uint32_t x) {
  while (parent[x] != x) {
    uint32_t p = parent[x];
    parent[x] = parent[p];
    x = p;
  }
  return x;
}

static uint64_t simplify_torus(size_t nu, size_t nv, size_t target_collapses) {
  size_t n_verts = nu * nv;
  Vec3 *pos = (Vec3 *)malloc(n_verts * sizeof(Vec3));
  SymMat *q = (SymMat *)calloc(n_verts, sizeof(SymMat));
  double du = 6.283185307179586 / (double)nu, dv = 6.283185307179586 / (double)nv;
  for (size_t i = 0; i < nu; i++) {
    double u = (double)i * du, cu = cos(u), su = sin(u);
    for (size_t j = 0; j < nv; j++) {
      double v = (double)j * dv;
      double r = 2.0 + (0.65 + 0.08 * sin(u * 3.0 + v * 2.0)) * cos(v);
      pos[i * nv + j] = (Vec3){r * cu, 0.65 * sin(v), r * su};
    }
  }
  for (size_t i = 0; i < nu; i++) {
    size_t ni = (i + 1 < nu) ? i + 1 : 0;
    for (size_t j = 0; j < nv; j++) {
      size_t nj = (j + 1 < nv) ? j + 1 : 0;
      size_t tris[2][3] = {{i*nv+j, ni*nv+j, ni*nv+nj}, {i*nv+j, ni*nv+nj, i*nv+nj}};
      for (size_t tp = 0; tp < 2; tp++) {
        size_t a = tris[tp][0], b = tris[tp][1], c = tris[tp][2];
        Vec3 pa = pos[a];
        Vec3 nrm = v3_cross(v3_sub(pos[b], pa), v3_sub(pos[c], pa));
        double l = sqrt(v3_dot(nrm, nrm));
        if (l > 1.0e-12) {
          double inv = 1.0 / l;
          double nx = nrm.x * inv, ny = nrm.y * inv, nz = nrm.z * inv;
          double d = -(nx * pa.x + ny * pa.y + nz * pa.z);
          SymMat kp = sym_plane(nx, ny, nz, d);
          q[a] = sym_add(q[a], kp); q[b] = sym_add(q[b], kp); q[c] = sym_add(q[c], kp);
        }
      }
    }
  }
  MinHeap heap = {NULL, 0, 0};
  heap.cap = n_verts * 4;
  heap.data = (Collapse *)malloc(heap.cap * sizeof(Collapse));
  for (size_t i = 0; i < nu; i++) {
    size_t ni = (i + 1 < nu) ? i + 1 : 0;
    for (size_t j = 0; j < nv; j++) {
      size_t nj = (j + 1 < nv) ? j + 1 : 0;
      uint32_t v00 = (uint32_t)(i * nv + j);
      uint32_t nbrs[3] = {(uint32_t)(ni * nv + j), (uint32_t)(i * nv + nj), (uint32_t)(ni * nv + nj)};
      for (size_t k = 0; k < 3; k++) {
        uint32_t nb = nbrs[k];
        Vec3 opt; double cost;
        sym_solve(sym_add(q[v00], q[nb]), pos[v00], pos[nb], &opt, &cost);
        heap_push(&heap, (Collapse){cost, v00, nb, 0, 0, opt});
      }
    }
  }
  uint32_t *parent = (uint32_t *)malloc(n_verts * sizeof(uint32_t));
  uint32_t *ver = (uint32_t *)calloc(n_verts, sizeof(uint32_t));
  for (size_t i = 0; i < n_verts; i++) parent[i] = (uint32_t)i;
  size_t collapsed = 0;
  double err_sum = 0.0;
  while (heap.len > 0 && collapsed < target_collapses) {
    Collapse c = heap_pop(&heap);
    uint32_t ru = find_root(parent, c.u), rv = find_root(parent, c.v);
    if (ru == rv) continue;
    if (ver[ru] != c.ver_u || ver[rv] != c.ver_v) {
      Vec3 opt; double cost;
      sym_solve(sym_add(q[ru], q[rv]), pos[ru], pos[rv], &opt, &cost);
      heap_push(&heap, (Collapse){cost, ru, rv, ver[ru], ver[rv], opt});
      continue;
    }
    parent[rv] = ru;
    pos[ru] = c.pos;
    q[ru] = sym_add(q[ru], q[rv]);
    ver[ru]++;
    err_sum += c.cost;
    collapsed++;
  }
  double coord_sum = 0.0;
  for (size_t i = 0; i < n_verts; i++) {
    if (parent[i] == (uint32_t)i) {
      Vec3 p = pos[i];
      coord_sum += p.x * p.x + p.y * p.y + p.z * p.z;
    }
  }
  uint64_t qe = (uint64_t)round_nearest_i64(err_sum * 10000.0);
  uint64_t qc = (uint64_t)round_nearest_i64(coord_sum * 100.0);
  free(pos); free(q); free(heap.data); free(parent); free(ver);
  return ((uint64_t)collapsed * 0x9e3779b97f4a7c15ULL) ^ qe ^ (qc << 12);
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 4; rep++) {
    checksum = (checksum ^ simplify_torus(64, 48, 1800)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0252_qem_mesh_simplify checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
