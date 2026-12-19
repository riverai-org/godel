#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static const double WGS84_A = 6378137.0;
static const double WGS84_F = 0.0033528106647474805;
static const double WGS84_B = 6356752.314245179;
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

typedef struct {
  double dist_m, az1, az2;
} InvGeo;

typedef struct {
  double lat2, lon2, az2;
} DirGeo;

static InvGeo vincenty_inverse(double lat1, double lon1, double lat2, double lon2) {
  double u1 = atan((1.0 - WGS84_F) * (sin(lat1) / cos(lat1)));
  double u2 = atan((1.0 - WGS84_F) * (sin(lat2) / cos(lat2)));
  double sin_u1 = sin(u1), cos_u1 = cos(u1);
  double sin_u2 = sin(u2), cos_u2 = cos(u2);
  double l_diff = lon2 - lon1;
  double lam = l_diff;
  double sin_sig = 0.0, cos_sig = 1.0, sig = 0.0;
  double cos_sq_alpha = 1.0, cos2_sig_m = 0.0;
  for (size_t it = 0; it < 48; it++) {
    double sin_l = sin(lam), cos_l = cos(lam);
    double t1 = cos_u2 * sin_l;
    double t2 = cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_l;
    sin_sig = sqrt(t1 * t1 + t2 * t2);
    if (sin_sig < 1.0e-15) {
      InvGeo z = {0.0, 0.0, 0.0};
      return z;
    }
    cos_sig = sin_u1 * sin_u2 + cos_u1 * cos_u2 * cos_l;
    sig = atan2(sin_sig, cos_sig);
    double sin_alpha = (cos_u1 * cos_u2 * sin_l) / sin_sig;
    cos_sq_alpha = 1.0 - sin_alpha * sin_alpha;
    cos2_sig_m = cos_sq_alpha > 1.0e-12 ? cos_sig - (2.0 * sin_u1 * sin_u2) / cos_sq_alpha : 0.0;
    double c_fac = 0.0625 * WGS84_F * cos_sq_alpha * (4.0 + WGS84_F * (4.0 - 3.0 * cos_sq_alpha));
    double lam_prev = lam;
    lam = l_diff + (1.0 - c_fac) * WGS84_F * sin_alpha *
                       (sig + c_fac * sin_sig *
                                  (cos2_sig_m + c_fac * cos_sig * (-1.0 + 2.0 * cos2_sig_m * cos2_sig_m)));
    if (fabs(lam - lam_prev) < 1.0e-12) break;
  }
  double u_sq = cos_sq_alpha * ((WGS84_A * WGS84_A - WGS84_B * WGS84_B) / (WGS84_B * WGS84_B));
  double a_c = 1.0 + (u_sq / 16384.0) * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)));
  double b_c = (u_sq / 1024.0) * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)));
  double dsig = b_c * sin_sig *
                (cos2_sig_m +
                 0.25 * b_c *
                     (cos_sig * (-1.0 + 2.0 * cos2_sig_m * cos2_sig_m) -
                      (b_c / 6.0) * cos2_sig_m * (-3.0 + 4.0 * sin_sig * sin_sig) *
                          (-3.0 + 4.0 * cos2_sig_m * cos2_sig_m)));
  double dist = WGS84_B * a_c * (sig - dsig);
  double sin_l = sin(lam), cos_l = cos(lam);
  double az1 = atan2(cos_u2 * sin_l, cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_l);
  double az2 = atan2(cos_u1 * sin_l, -sin_u1 * cos_u2 + cos_u1 * sin_u2 * cos_l);
  InvGeo out = {dist, az1, az2};
  return out;
}

static DirGeo vincenty_direct(double lat1, double lon1, double az1, double dist_m) {
  double sin_a1 = sin(az1), cos_a1 = cos(az1);
  double tan_u1 = (1.0 - WGS84_F) * (sin(lat1) / cos(lat1));
  double cos_u1 = 1.0 / sqrt(1.0 + tan_u1 * tan_u1);
  double sin_u1 = tan_u1 * cos_u1;
  double sig1 = atan2(tan_u1, cos_a1);
  double sin_alpha = cos_u1 * sin_a1;
  double cos_sq_alpha = 1.0 - sin_alpha * sin_alpha;
  double u_sq = cos_sq_alpha * ((WGS84_A * WGS84_A - WGS84_B * WGS84_B) / (WGS84_B * WGS84_B));
  double a_c = 1.0 + (u_sq / 16384.0) * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)));
  double b_c = (u_sq / 1024.0) * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)));
  double sig = dist_m / (WGS84_B * a_c);
  double cos2_sig_m = 0.0, sin_sig = 0.0, cos_sig = 1.0;
  for (size_t it = 0; it < 24; it++) {
    cos2_sig_m = cos(2.0 * sig1 + sig);
    sin_sig = sin(sig);
    cos_sig = cos(sig);
    double dsig = b_c * sin_sig *
                  (cos2_sig_m +
                   0.25 * b_c *
                       (cos_sig * (-1.0 + 2.0 * cos2_sig_m * cos2_sig_m) -
                        (b_c / 6.0) * cos2_sig_m * (-3.0 + 4.0 * sin_sig * sin_sig) *
                            (-3.0 + 4.0 * cos2_sig_m * cos2_sig_m)));
    double sig_prev = sig;
    sig = dist_m / (WGS84_B * a_c) + dsig;
    if (fabs(sig - sig_prev) < 1.0e-12) break;
  }
  double tmp = sin_u1 * sin_sig - cos_u1 * cos_sig * cos_a1;
  double lat2 = atan2(sin_u1 * cos_sig + cos_u1 * sin_sig * cos_a1,
                      (1.0 - WGS84_F) * sqrt(sin_alpha * sin_alpha + tmp * tmp));
  double lam = atan2(sin_sig * sin_a1, cos_u1 * cos_sig - sin_u1 * sin_sig * cos_a1);
  double c_fac = 0.0625 * WGS84_F * cos_sq_alpha * (4.0 + WGS84_F * (4.0 - 3.0 * cos_sq_alpha));
  double l_corr = lam - (1.0 - c_fac) * WGS84_F * sin_alpha *
                            (sig + c_fac * sin_sig *
                                       (cos2_sig_m + c_fac * cos_sig * (-1.0 + 2.0 * cos2_sig_m * cos2_sig_m)));
  double az2 = atan2(sin_alpha, -tmp);
  DirGeo out = {lat2, lon1 + l_corr, az2};
  return out;
}

static uint64_t run_geodesics(size_t pairs) {
  uint64_t rng = 0x905084e0de51c005ULL;
  uint64_t h = FNV_OFFSET;
  for (size_t i = 0; i < pairs; i++) {
    rng = splitmix64(rng);
    double lat1 = (rand_u01(rng) - 0.5) * 2.7;
    rng = splitmix64(rng);
    double lon1 = (rand_u01(rng) - 0.5) * 5.8;
    rng = splitmix64(rng);
    double lat2 = (rand_u01(rng) - 0.5) * 2.7;
    rng = splitmix64(rng);
    double dlon = (rand_u01(rng) - 0.5) * 4.4;
    double lon2 = lon1 + dlon;
    InvGeo inv = vincenty_inverse(lat1, lon1, lat2, lon2);
    DirGeo dir = vincenty_direct(lat1, lon1, inv.az1, inv.dist_m);
    double err = fabs(dir.lat2 - lat2);
    h = fnv_u64(h, quantize(inv.dist_m, 10.0));
    h = fnv_u64(h, quantize(inv.az1, 10000.0));
    h = fnv_u64(h, quantize(dir.lon2, 10000.0));
    h = fnv_u64(h, quantize(err, 1.0e8));
  }
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_geodesics(14000);
  uint64_t t1 = clock_ns();
  printf("RESULT b0453_wgs84_vincenty_geodesic checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
