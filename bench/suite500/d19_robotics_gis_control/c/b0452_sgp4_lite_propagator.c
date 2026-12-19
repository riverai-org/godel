#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static const double XKE = 0.07436691613317341;
static const double XKMPER = 6378.137;
static const double CK2 = 0.5 * 0.00108262998905;
static const double CK4 = -0.375 * -0.00000161098761;
static const double A3OVK2 = -(-0.00000253215306) / (0.5 * 0.00108262998905);
static const double TWO_PI = 6.283185307179586;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline double f64_of_bits(uint64_t b) {
  double d;
  memcpy(&d, &b, sizeof(d));
  return d;
}

static inline uint64_t f64_to_bits(double d) {
  uint64_t b;
  memcpy(&b, &d, sizeof(b));
  return b;
}

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = x + f64_of_bits(mb);
  return (int64_t)(f64_to_bits(sh) - mb);
}

static inline uint64_t quantize(double v, double scale) {
  return (uint64_t)round_nearest_i64(v * scale);
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double rand_u01(uint64_t rng) {
  return (double)(int64_t)((rng >> 11) & 1048575ULL) * 0.00000095367431640625;
}

static inline double fpow_pos(double x, double y) {
  return x > 0.0 ? exp(y * log(x)) : 0.0;
}

typedef struct {
  double no, ecco, inclo, nodeo, argpo, mo, bstar;
  double aodp, mdot, argpdot, nodedot, c1, c4;
  double cosio, sinio, xlcof, aycof;
} TleSat;

typedef struct {
  double x, y, z, vx, vy, vz;
} PvTeme;

static TleSat init_sgp4(double no_in, double ecco, double inclo, double nodeo, double argpo,
                        double mo, double bstar) {
  double a1 = fpow_pos(XKE / no_in, 0.6666666666666666);
  double cosio = cos(inclo);
  double sinio = sin(inclo);
  double theta2 = cosio * cosio;
  double x3thm1 = 3.0 * theta2 - 1.0;
  double eosq = ecco * ecco;
  double betao2 = 1.0 - eosq;
  double betao = sqrt(betao2);
  double del1 = 1.5 * CK2 * x3thm1 / (a1 * a1 * betao * betao2);
  double ao = a1 * (1.0 - del1 * (0.3333333333333333 + del1 * (1.0 + 1.654320987654321 * del1)));
  double delo = 1.5 * CK2 * x3thm1 / (ao * ao * betao * betao2);
  double xnodp = no_in / (1.0 + delo);
  double aodp = ao / (1.0 - delo);
  double pinvsq = 1.0 / (aodp * aodp * betao2 * betao2);
  double temp1 = 3.0 * CK2 * pinvsq * xnodp;
  double temp2 = temp1 * CK2 * pinvsq;
  double temp3 = 1.25 * CK4 * pinvsq * pinvsq * xnodp;
  double mdot = xnodp + 0.5 * temp1 * betao * x3thm1 +
                0.0625 * temp2 * betao * (13.0 - 78.0 * theta2 + 137.0 * theta2 * theta2);
  double x1m5th = 1.0 - 5.0 * theta2;
  double argpdot = -0.5 * temp1 * x1m5th +
                   0.0625 * temp2 * (7.0 - 114.0 * theta2 + 395.0 * theta2 * theta2) +
                   temp3 * (3.0 - 36.0 * theta2 + 49.0 * theta2 * theta2);
  double xhdot1 = -temp1 * cosio;
  double nodedot =
      xhdot1 + (0.5 * temp2 * (4.0 - 19.0 * theta2) + 2.0 * temp3 * (3.0 - 7.0 * theta2)) * cosio;
  double s_four = 1.01222928;
  double qoms24 = 1.88027916e-9;
  double tsi = 1.0 / (aodp - s_four);
  double eta = aodp * ecco * tsi;
  double etasq = eta * eta;
  double eeta = ecco * eta;
  double psisq = fabs(1.0 - etasq);
  double coef = qoms24 * fpow_pos(tsi, 4.0);
  double coef1 = coef / fpow_pos(psisq, 3.5);
  double c2 = coef1 * xnodp *
              (aodp * (1.0 + 1.5 * etasq + eeta * (4.0 + etasq)) +
               0.75 * CK2 * (tsi / psisq) * x3thm1 * (8.0 + 3.0 * etasq * (8.0 + etasq)));
  double c1 = bstar * c2;
  double c4 = 2.0 * xnodp * coef1 * aodp * betao2 *
              (eta * (2.0 + 0.5 * etasq) + ecco * (0.5 + 2.0 * etasq) -
               (2.0 * CK2 * tsi / (aodp * psisq)) *
                   (-3.0 * x3thm1 * (1.0 - 2.0 * eeta + etasq * (1.5 - 0.5 * eeta)) +
                    0.75 * (1.0 - theta2) * (2.0 * etasq - eeta * (1.0 + etasq)) *
                        cos(2.0 * argpo)));
  double xlcof = 0.125 * A3OVK2 * sinio * (3.0 + 5.0 * cosio) / (1.0 + cosio);
  double aycof = 0.25 * A3OVK2 * sinio;
  TleSat out = {xnodp, ecco, inclo, nodeo, argpo, mo, bstar, aodp, mdot,
                argpdot, nodedot, c1, c4, cosio, sinio, xlcof, aycof};
  return out;
}

static PvTeme propagate_sgp4(TleSat sat, double tsince) {
  double xmdf = sat.mo + sat.mdot * tsince;
  double argpdf = sat.argpo + sat.argpdot * tsince;
  double nodedf = sat.nodeo + sat.nodedot * tsince;
  double tsq = tsince * tsince;
  double xnode = nodedf + 3.5 * sat.aodp * sat.nodedot * sat.c1 * tsq * 0.001;
  double tempa = 1.0 - sat.c1 * tsince;
  double tempe = sat.bstar * sat.c4 * tsince;
  double templ = 1.5 * sat.c1 * tsq;
  double a = sat.aodp * tempa * tempa;
  double e_raw = sat.ecco - tempe;
  double e = e_raw < 1.0e-6 ? 1.0e-6 : (e_raw > 0.95 ? 0.95 : e_raw);
  double xl = xmdf + argpdf + xnode + sat.no * templ;
  double xn = XKE / fpow_pos(a, 1.5);
  double axn = e * cos(argpdf);
  double temp = 1.0 / (a * (1.0 - e * e));
  double xll = temp * sat.xlcof * axn;
  double aynl = temp * sat.aycof;
  double xlt = xl + xll;
  double ayn = e * sin(argpdf) + aynl;
  double u_raw = xlt - xnode;
  int64_t k = round_nearest_i64(u_raw / TWO_PI);
  double u = u_raw - (double)k * TWO_PI;
  double eo1 = u;
  for (size_t it = 0; it < 8; it++) {
    double sineo1 = sin(eo1);
    double coseo1 = cos(eo1);
    double f = u - ayn * coseo1 + axn * sineo1 - eo1;
    double fp = 1.0 - ayn * sineo1 - axn * coseo1;
    double step = f / fp;
    eo1 += step;
    if (fabs(step) < 1.0e-12) break;
  }
  double sineo1 = sin(eo1);
  double coseo1 = cos(eo1);
  double ecose = axn * coseo1 + ayn * sineo1;
  double esine = axn * sineo1 - ayn * coseo1;
  double el2 = axn * axn + ayn * ayn;
  double pl = a * (1.0 - el2);
  double r = a * (1.0 - ecose);
  double rdot = XKE * sqrt(a) * esine / r;
  double rfdot = XKE * sqrt(pl) / r;
  double betal = sqrt(1.0 - el2);
  double temp_b = esine / (1.0 + betal);
  double cosu = (a / r) * (coseo1 - axn + ayn * temp_b);
  double sinu = (a / r) * (sineo1 - ayn - axn * temp_b);
  double sin2u = 2.0 * sinu * cosu;
  double cos2u = 2.0 * cosu * cosu - 1.0;
  double temp1 = CK2 / pl;
  double temp2 = temp1 / pl;
  double x1mth2 = 1.0 - sat.cosio * sat.cosio;
  double rk = r * (1.0 - 1.5 * temp2 * betal * (3.0 * sat.cosio * sat.cosio - 1.0)) +
              0.5 * temp1 * x1mth2 * cos2u;
  double uk_corr = -0.25 * temp2 * (7.0 * sat.cosio * sat.cosio - 1.0) * sin2u;
  double xnodek = xnode + 1.5 * temp2 * sat.cosio * sin2u;
  double xinck = sat.inclo + 1.5 * temp2 * sat.cosio * sat.sinio * cos2u;
  double rdotk = rdot - xn * temp1 * x1mth2 * sin2u;
  double rfdotk = rfdot + xn * temp1 * (x1mth2 * cos2u + 1.5 * (3.0 * sat.cosio * sat.cosio - 1.0));
  double cuk = cosu - sinu * uk_corr;
  double suk = sinu + cosu * uk_corr;
  double sinik = sin(xinck), cosik = cos(xinck);
  double sinnok = sin(xnodek), cosnok = cos(xnodek);
  double mx = -sinnok * cosik;
  double my = cosnok * cosik;
  double ux = mx * suk + cosnok * cuk;
  double uy = my * suk + sinnok * cuk;
  double uz = sinik * suk;
  double vx_u = mx * cuk - cosnok * suk;
  double vy_u = my * cuk - sinnok * suk;
  double vz_u = sinik * cuk;
  double vkm = XKMPER / 60.0;
  PvTeme out = {rk * ux * XKMPER, rk * uy * XKMPER, rk * uz * XKMPER,
                (rdotk * ux + rfdotk * vx_u) * vkm, (rdotk * uy + rfdotk * vy_u) * vkm,
                (rdotk * uz + rfdotk * vz_u) * vkm};
  return out;
}

static uint64_t run_constellation(size_t sats, size_t epochs) {
  uint64_t rng = 0x9020594010000002ULL;
  uint64_t h = FNV_OFFSET;
  double tot_x = 0.0, tot_y = 0.0, tot_z = 0.0, tot_vx = 0.0;
  for (size_t s = 0; s < sats; s++) {
    rng = splitmix64(rng);
    double no = 0.045 + rand_u01(rng) * 0.025;
    rng = splitmix64(rng);
    double ecc = 0.0005 + rand_u01(rng) * 0.08;
    rng = splitmix64(rng);
    double inc = 0.35 + rand_u01(rng) * 1.4;
    rng = splitmix64(rng);
    double raan = rand_u01(rng) * TWO_PI;
    rng = splitmix64(rng);
    double argp = rand_u01(rng) * TWO_PI;
    rng = splitmix64(rng);
    double mo = rand_u01(rng) * TWO_PI;
    rng = splitmix64(rng);
    double bstar = 0.00001 + rand_u01(rng) * 0.0004;
    TleSat sat = init_sgp4(no, ecc, inc, raan, argp, mo, bstar);
    double sx = 0.0, sy = 0.0, sz = 0.0, svx = 0.0;
    for (size_t e = 0; e < epochs; e++) {
      double tsince = (double)(int64_t)e * 12.5;
      PvTeme pv = propagate_sgp4(sat, tsince);
      sx += pv.x;
      sy += pv.y;
      sz += pv.z;
      svx += pv.vx;
    }
    tot_x += sx;
    tot_y += sy;
    tot_z += sz;
    tot_vx += svx;
  }
  h = fnv_u64(h, quantize(tot_x, 0.01));
  h = fnv_u64(h, quantize(tot_y, 0.01));
  h = fnv_u64(h, quantize(tot_z, 0.01));
  h = fnv_u64(h, quantize(tot_vx, 1.0));
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_constellation(480, 120);
  uint64_t t1 = clock_ns();
  printf("RESULT b0452_sgp4_lite_propagator checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
