#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0499_elo_glicko2_trueskill`): Iterative tournament
   rating-system convergence benchmark updating Elo, Glicko-2 (Illinois
   volatility root-finder), and TrueSkill-lite over 512 players. */

#pragma STDC FP_CONTRACT OFF

enum { N_PLAYERS = 512, PERIODS = 40, GAMES_PER_PERIOD = 2048 };

static const double PI2 = 9.869604401089358;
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
static inline double dabs(double x) { return x < 0.0 ? -x : x; }

static inline int64_t quantize_1e5(double x) {
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double mr;
  memcpy(&mr, &MAGIC_BITS, sizeof(mr));
  double sh = x * 100000.0 + mr;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return (int64_t)(bits - MAGIC_BITS);
}

static double exp_exact(double x) {
  if (x > 8.0) x = 8.0;
  else if (x < -8.0) x = -8.0;
  double t = x * 0.0625, t2 = t * t;
  double num = 1.0 + 0.5 * t + (1.0 / 10.0) * t2 + (1.0 / 120.0) * t2 * t;
  double den = 1.0 - 0.5 * t + (1.0 / 10.0) * t2 - (1.0 / 120.0) * t2 * t;
  double r = num / den;
  r *= r; r *= r; r *= r; r *= r;
  return r;
}

static double ln_exact(double x) {
  int k = 0;
  for (int i = 0; i < 32; i++) {
    if (x >= 1.4142135623730951) { x *= 0.5; k++; }
    else if (x < 0.7071067811865476) { x *= 2.0; k--; }
    else break;
  }
  double y = (x - 1.0) / (x + 1.0), y2 = y * y;
  double poly = y * (2.0 + y2 * ((2.0 / 3.0) + y2 * ((2.0 / 5.0) + y2 * ((2.0 / 7.0) + y2 * (2.0 / 9.0)))));
  return poly + (double)k * 0.6931471805599453;
}

static inline double logistic(double x) { return 1.0 / (1.0 + exp_exact(-x)); }

typedef struct {
  double true_skill, elo, g_mu, g_phi, g_sig, ts_mu, ts_sig;
} Player;

static double glicko2_new_sigma(double phi, double sigma, double v, double delta) {
  const double tau = 0.5, tau2 = 0.25;
  double a = ln_exact(sigma * sigma), phi2 = phi * phi, d2 = delta * delta;
  double lo = a, hi;
  if (d2 > phi2 + v) {
    hi = ln_exact(d2 - phi2 - v);
  } else {
    size_t k = 1;
    double cand = a - tau;
    for (int it = 0; it < 16; it++) {
      double ex = exp_exact(cand), den = phi2 + v + ex;
      double f = (ex * (d2 - phi2 - v - ex)) / (2.0 * den * den) - (cand - a) / tau2;
      if (f >= 0.0) break;
      k++;
      cand = a - (double)k * tau;
    }
    hi = cand;
  }
  double ex_a = exp_exact(lo), den_a = phi2 + v + ex_a;
  double fa = (ex_a * (d2 - phi2 - v - ex_a)) / (2.0 * den_a * den_a);
  double ex_b = exp_exact(hi), den_b = phi2 + v + ex_b;
  double fb = (ex_b * (d2 - phi2 - v - ex_b)) / (2.0 * den_b * den_b) - (hi - a) / tau2;

  for (int it = 0; it < 16 && dabs(hi - lo) > 1.0e-6; it++) {
    double denom = fb - fa;
    if (dabs(denom) < 1.0e-14) break;
    double c = lo + (lo - hi) * fa / denom;
    double ex_c = exp_exact(c), den_c = phi2 + v + ex_c;
    double fc = (ex_c * (d2 - phi2 - v - ex_c)) / (2.0 * den_c * den_c) - (c - a) / tau2;
    if (fc * fb <= 0.0) { lo = hi; fa = fb; }
    else fa *= 0.5;
    hi = c;
    fb = fc;
  }
  return exp_exact(0.5 * lo);
}

int main(void) {
  uint64_t t0 = clock_ns();
  Player players[N_PLAYERS];
  uint64_t rng = 0x997e10911c402001ULL;
  for (size_t i = 0; i < N_PLAYERS; i++) {
    rng = splitmix64(rng);
    double sk = ((double)i / (double)N_PLAYERS - 0.5) * 800.0 + ((double)(rng & 1023ULL) - 512.0) * 0.25;
    players[i] = (Player){1500.0 + sk, 1500.0, 0.0, 350.0 / 173.7178, 0.06, 25.0, 25.0 / 3.0};
  }

  double g_inv_v[N_PLAYERS], g_delta[N_PLAYERS];
  const double ts_beta2 = (25.0 / 6.0) * (25.0 / 6.0);
  const double ts_tau2 = (25.0 / 300.0) * (25.0 / 300.0);

  for (size_t per = 0; per < PERIODS; per++) {
    memset(g_inv_v, 0, sizeof(g_inv_v));
    memset(g_delta, 0, sizeof(g_delta));
    for (size_t gm = 0; gm < GAMES_PER_PERIOD; gm++) {
      rng = splitmix64(rng);
      size_t a = (size_t)rng & (N_PLAYERS - 1);
      size_t b = (size_t)(rng >> 12) & (N_PLAYERS - 1);
      if (a == b) continue;
      Player pa = players[a], pb = players[b];
      double p_true = logistic((pa.true_skill - pb.true_skill) * 0.005756462732485115);
      rng = splitmix64(rng);
      double score_a = ((double)(rng & 0xffffULL) / 65536.0 < p_true) ? 1.0 : 0.0;
      double score_b = 1.0 - score_a;

      double e_elo = logistic((pa.elo - pb.elo) * 0.005756462732485115);
      players[a].elo = pa.elo + 24.0 * (score_a - e_elo);
      players[b].elo = pb.elo + 24.0 * (score_b - (1.0 - e_elo));

      double g_b = 1.0 / sqrt(1.0 + 3.0 * pb.g_phi * pb.g_phi / PI2);
      double e_a = logistic(g_b * (pa.g_mu - pb.g_mu));
      g_inv_v[a] += g_b * g_b * e_a * (1.0 - e_a);
      g_delta[a] += g_b * (score_a - e_a);

      double g_a = 1.0 / sqrt(1.0 + 3.0 * pa.g_phi * pa.g_phi / PI2);
      double e_b = logistic(g_a * (pb.g_mu - pa.g_mu));
      g_inv_v[b] += g_a * g_a * e_b * (1.0 - e_b);
      g_delta[b] += g_a * (score_b - e_b);

      double sa2 = pa.ts_sig * pa.ts_sig + ts_tau2, sb2 = pb.ts_sig * pb.ts_sig + ts_tau2;
      double c = sqrt(2.0 * ts_beta2 + sa2 + sb2);
      size_t wi = score_a > 0.5 ? a : b, li = score_a > 0.5 ? b : a;
      double dw = (players[wi].ts_mu - players[li].ts_mu) / c;
      double vt = 1.702 * (1.0 - logistic(1.702 * dw));
      double wt = vt * (vt + dw);
      double sw2 = wi == a ? sa2 : sb2, sl2 = li == a ? sa2 : sb2;
      players[wi].ts_mu += (sw2 / c) * vt;
      players[li].ts_mu -= (sl2 / c) * vt;
      double nw = sw2 * (1.0 - (sw2 / (c * c)) * wt);
      double nl = sl2 * (1.0 - (sl2 / (c * c)) * wt);
      players[wi].ts_sig = sqrt(nw > 0.25 ? nw : 0.25);
      players[li].ts_sig = sqrt(nl > 0.25 ? nl : 0.25);
    }
    for (size_t i = 0; i < N_PLAYERS; i++) {
      Player *p = &players[i];
      if (g_inv_v[i] > 1.0e-12) {
        double v = 1.0 / g_inv_v[i], delta = v * g_delta[i];
        double nsig = glicko2_new_sigma(p->g_phi, p->g_sig, v, delta);
        double phi_star = sqrt(p->g_phi * p->g_phi + nsig * nsig);
        double nphi = 1.0 / sqrt(1.0 / (phi_star * phi_star) + g_inv_v[i]);
        p->g_mu += nphi * nphi * g_delta[i];
        p->g_phi = nphi;
        p->g_sig = nsig;
      } else {
        p->g_phi = sqrt(p->g_phi * p->g_phi + p->g_sig * p->g_sig);
      }
    }
  }

  uint64_t checksum = FNV_OFFSET;
  for (size_t i = 0; i < N_PLAYERS; i++) {
    checksum = fnv_mix(checksum, (uint64_t)quantize_1e5(players[i].elo));
    checksum = fnv_mix(checksum, (uint64_t)quantize_1e5(players[i].g_mu * 173.7178 + 1500.0));
    checksum = fnv_mix(checksum, (uint64_t)quantize_1e5(players[i].ts_mu));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0499_elo_glicko2_trueskill checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
