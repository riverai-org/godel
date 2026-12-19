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

static inline double fmin_d(double a, double b) { return a < b ? a : b; }
static inline double fmax_d(double a, double b) { return a > b ? a : b; }
static inline double fclamp_d(double x, double lo, double hi) { return fmin_d(hi, fmax_d(lo, x)); }
static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y, vx, vy, omega, r, inv_m, inv_i; } RigidBody;
typedef struct { size_t a, b; double nx, ny, pen, kn, kt, bias, jn, jt; } Contact;

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t cols = 12, rows = 12, n = cols * rows, frames = 160;
  RigidBody *bodies = (RigidBody *)malloc(n * sizeof(RigidBody));
  Contact *contacts = (Contact *)malloc(n * 16 * sizeof(Contact));
  for (size_t r = 0; r < rows; r++) {
    for (size_t c = 0; c < cols; c++) {
      double rad = 0.45 + 0.05 * (double)((r + c) % 3);
      double mass = rad * rad * 3.14;
      bodies[r * cols + c] = (RigidBody){
          ((double)c - 5.5) * 1.08 + 0.12 * (double)(r % 2),
          0.6 + (double)r * 1.02,
          0.05 * ((double)(c % 3) - 1.0), 0.0, 0.0,
          rad, 1.0 / mass, fdiv_d(2.0, mass * rad * rad),
      };
    }
  }
  const double dt = 0.016666666666666666;
  const double baumgarte = 0.2 / dt;
  const double mu = 0.45;
  uint64_t tot_contacts = 0;
  for (size_t f = 0; f < frames; f++) {
    for (size_t i = 0; i < n; i++) { bodies[i].vy -= 9.81 * dt; bodies[i].omega *= 0.995; }
    size_t nc = 0;
    for (size_t i = 0; i < n; i++) {
      RigidBody a = bodies[i];
      for (size_t j = i + 1; j < n; j++) {
        RigidBody b = bodies[j];
        double dx = b.x - a.x, dy = b.y - a.y, rsum = a.r + b.r;
        double d2 = dx * dx + dy * dy;
        if (d2 < rsum * rsum && d2 > 1.0e-10) {
          double d = sqrt(d2), nx = dx / d, ny = dy / d, pen = rsum - d;
          double im = a.inv_m + b.inv_m;
          contacts[nc++] = (Contact){
              i, j, nx, ny, pen, fdiv_d(1.0, im),
              fdiv_d(1.0, im + a.r * a.r * a.inv_i + b.r * b.r * b.inv_i),
              baumgarte * fmax_d(0.0, pen - 0.005), 0.0, 0.0,
          };
        }
      }
    }
    tot_contacts += (uint64_t)nc;
    for (int iter = 0; iter < 14; iter++) {
      for (size_t ci = 0; ci < nc; ci++) {
        Contact *c = &contacts[ci];
        RigidBody *a = &bodies[c->a], *b = &bodies[c->b];
        double vn = (b->vx - a->vx) * c->nx + (b->vy - a->vy) * c->ny;
        double new_jn = fmax_d(0.0, c->jn + (-vn + c->bias) * c->kn);
        double imp_n = new_jn - c->jn;
        a->vx -= imp_n * c->nx * a->inv_m; a->vy -= imp_n * c->ny * a->inv_m;
        b->vx += imp_n * c->nx * b->inv_m; b->vy += imp_n * c->ny * b->inv_m;
        double tx = -c->ny, ty = c->nx;
        double vt = (b->vx - a->vx) * tx + (b->vy - a->vy) * ty - b->omega * b->r - a->omega * a->r;
        double max_f = mu * new_jn;
        double new_jt = fclamp_d(c->jt + (-vt) * c->kt, -max_f, max_f);
        double imp_t = new_jt - c->jt;
        a->vx -= imp_t * tx * a->inv_m; a->vy -= imp_t * ty * a->inv_m; a->omega += imp_t * a->r * a->inv_i;
        b->vx += imp_t * tx * b->inv_m; b->vy += imp_t * ty * b->inv_m; b->omega += imp_t * b->r * b->inv_i;
        c->jn = new_jn; c->jt = new_jt;
      }
      for (size_t i = 0; i < n; i++) {
        RigidBody *b = &bodies[i];
        if (b->y - b->r < 0.0) {
          double bias = baumgarte * (b->r - b->y);
          double jn = fmax_d(0.0, (-b->vy + bias) / b->inv_m);
          b->vy += jn * b->inv_m;
          double vt = b->vx + b->omega * b->r;
          double kt = fdiv_d(1.0, b->inv_m + b->r * b->r * b->inv_i);
          double jt = fclamp_d(-vt * kt, -mu * jn, mu * jn);
          b->vx += jt * b->inv_m; b->omega += jt * b->r * b->inv_i;
        }
        if (b->x - b->r < -7.0 && b->vx < 0.0) b->vx = -0.3 * b->vx;
        else if (b->x + b->r > 7.0 && b->vx > 0.0) b->vx = -0.3 * b->vx;
      }
    }
    for (size_t i = 0; i < n; i++) {
      bodies[i].x = fclamp_d(bodies[i].x + bodies[i].vx * dt, -7.0 + bodies[i].r, 7.0 - bodies[i].r);
      bodies[i].y = fmax_d(bodies[i].r, bodies[i].y + bodies[i].vy * dt);
    }
  }
  double energy = 0.0;
  for (size_t i = 0; i < n; i++) energy += bodies[i].y + 0.5 * (bodies[i].vx * bodies[i].vx + bodies[i].vy * bodies[i].vy);
  uint64_t qe = (uint64_t)round_nearest_i64(energy);
  uint64_t checksum = (tot_contacts * 0x9e3779b97f4a7c15ULL) ^ qe;
  uint64_t t1 = clock_ns();
  printf("RESULT b0259_sequential_impulse_solver checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(bodies); free(contacts);
  return 0;
}
