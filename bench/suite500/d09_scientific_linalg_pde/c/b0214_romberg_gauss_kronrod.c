#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { CASES = 512 };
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

static inline uint64_t quantize_e6(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  double sh = v * 1000000.0 + f64_of_bits(magic_bits);
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

typedef struct { double freq, sharp, shift; } Integrand;

static inline double eval_ig(Integrand f, double x) {
  double dx = x - f.shift;
  double lorentz = 1.0 / (1.0 + f.sharp * dx * dx);
  double osc = cos(f.freq * x) + 0.5 * sin(0.5 * f.freq * x);
  return (0.6 + 0.4 * osc) * lorentz + exp(-0.8 * x * x);
}

static double romberg_integrate(Integrand f, double a, double b, size_t max_k) {
  double rprev[12], rcur[12];
  double h = b - a;
  rprev[0] = 0.5 * h * (eval_ig(f, a) + eval_ig(f, b));
  size_t panels = 1;
  double best = rprev[0];
  for (size_t k = 1; k < max_k; k++) {
    h *= 0.5;
    double sum = 0.0;
    for (size_t i = 0; i < panels; i++) sum += eval_ig(f, a + (double)(2 * i + 1) * h);
    rcur[0] = 0.5 * rprev[0] + h * sum;
    double p4 = 4.0;
    for (size_t m = 1; m <= k; m++) {
      rcur[m] = rcur[m - 1] + (rcur[m - 1] - rprev[m - 1]) / (p4 - 1.0);
      p4 *= 4.0;
    }
    best = rcur[k];
    for (size_t m = 0; m <= k; m++) rprev[m] = rcur[m];
    panels *= 2;
  }
  return best;
}

static const double XGK[8] = {
    0.99145537112081263921, 0.94910791234275852453, 0.86486442335976907279,
    0.74153118559939443986, 0.58608723546769113029, 0.40584515137739716691,
    0.20778495500789846760, 0.0};
static const double WGK[8] = {
    0.02293532201052922496, 0.06309209262997855329, 0.10479001032225018384,
    0.14065325971552591875, 0.16900472663926790283, 0.19035057806478540991,
    0.20443294007529889241, 0.20948214108472782801};
static const double WG[4] = {
    0.12948496616886969327, 0.27970539148927666790,
    0.38183005050511894495, 0.41795918367346938776};

static double gk15_adaptive(Integrand f, double a0, double b0, double tol) {
  double sa[64], sb[64];
  sa[0] = a0; sb[0] = b0;
  size_t sp = 1;
  double total = 0.0;
  for (size_t iter = 0; iter < 512 && sp > 0; iter++) {
    sp--;
    double a = sa[sp], b = sb[sp];
    double mid = 0.5 * (a + b), half = 0.5 * (b - a);
    double fc = eval_ig(f, mid);
    double rk = WGK[7] * fc, rg = WG[3] * fc;
    for (size_t j = 0; j < 7; j++) {
      double dx = half * XGK[j];
      double fs = eval_ig(f, mid - dx) + eval_ig(f, mid + dx);
      rk += WGK[j] * fs;
      if ((j & 1) == 1) rg += WG[j / 2] * fs;
    }
    double vk = rk * half, err = fabs(vk - rg * half);
    double ltol = tol * (b - a) / (b0 - a0);
    if (err <= ltol || (b - a) < 1.0e-7 || sp + 2 > 64) {
      total += vk;
    } else {
      sa[sp] = a; sb[sp] = mid;
      sa[sp + 1] = mid; sb[sp + 1] = b;
      sp += 2;
    }
  }
  return total;
}

int main(void) {
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t c = 0; c < CASES; c++) {
    double f = (double)c / (double)CASES;
    Integrand ig = {6.0 + 18.0 * f, 12.0 + 48.0 * f, 0.25 + 1.5 * f};
    h = fnv_u64(h, quantize_e6(romberg_integrate(ig, 0.0, 2.0, 10)));
    h = fnv_u64(h, quantize_e6(gk15_adaptive(ig, 0.0, 2.0, 1.0e-10)));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0214_romberg_gauss_kronrod checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
