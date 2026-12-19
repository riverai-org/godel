#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { MONTHS = 360, POOLS = 800 };
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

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

static inline uint64_t quantize_e4(double v) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v * 10000.0 + f64_of_bits(mb);
  return f64_to_bits(sh) - mb;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double u01(uint64_t r) {
  return (double)(int64_t)((r >> 16) & 0x3fffffffULL) * 9.313225746154785e-10;
}

typedef struct {
  double orig_bal, bal, coupon_m, pv, wal_num, shortfall;
} TrancheState;

typedef struct {
  double pv_a1, pv_a2, pv_mezz, wal_a1, wal_mezz, excess_pv;
} MbsSummary;

static MbsSummary run_mbs_waterfall(double orig_pool, double wac, double serv_fee, double psa_mult,
                                    double cdr_annual, double severity, double disc_y) {
  double r_m = wac / 12.0;
  double net_m = (wac - serv_fee) / 12.0;
  double df_step = 1.0 / (1.0 + disc_y / 12.0);
  double mdr = 1.0 - exp(log(1.0 - cdr_annual) / 12.0);
  TrancheState tr[4] = {
      {orig_pool * 0.50, orig_pool * 0.50, (wac - 0.012) / 12.0, 0.0, 0.0, 0.0},
      {orig_pool * 0.28, orig_pool * 0.28, (wac - 0.007) / 12.0, 0.0, 0.0, 0.0},
      {orig_pool * 0.14, orig_pool * 0.14, (wac + 0.004) / 12.0, 0.0, 0.0, 0.0},
      {orig_pool * 0.08, orig_pool * 0.08, (wac + 0.018) / 12.0, 0.0, 0.0, 0.0},
  };
  double pool_bal = orig_pool, df = 1.0, excess_pv = 0.0;
  double ln_1pr = log(1.0 + r_m);
  for (size_t m = 1; m <= MONTHS; m++) {
    df *= df_step;
    if (pool_bal <= 1e-4) break;
    size_t rem = MONTHS + 1 - m;
    double pow_neg = exp(-(double)rem * ln_1pr);
    double sched_pmt = pool_bal * (r_m / (1.0 - pow_neg));
    double gross_int = pool_bal * r_m;
    double net_int = pool_bal * net_m;
    double sched_prin = fmin(fmax(sched_pmt - gross_int, 0.0), pool_bal);
    double bal_after = pool_bal - sched_prin;
    double ramp = (m < 30) ? ((double)m / 30.0) : 1.0;
    double cpr = fmin(0.06 * ramp * psa_mult, 0.85);
    double smm = 1.0 - exp(log(1.0 - cpr) / 12.0);
    double prepay = bal_after * smm;
    double def_amt = (bal_after - prepay) * mdr;
    double loss = def_amt * severity;
    double recov = def_amt - loss;
    pool_bal = fmax(bal_after - prepay - def_amt, 0.0);

    double avail_int = net_int, avail_prin = sched_prin + prepay + recov;
    double yr_m = (double)m / 12.0;
    for (size_t k = 0; k < 4; k++) {
      double due = tr[k].bal * tr[k].coupon_m;
      double paid = fmin(avail_int, due);
      avail_int -= paid;
      tr[k].pv += paid * df;
      tr[k].shortfall += (due - paid);
    }
    excess_pv += avail_int * df;
    for (size_t k = 0; k < 4; k++) {
      double pay_p = fmin(avail_prin, tr[k].bal);
      avail_prin -= pay_p;
      tr[k].bal -= pay_p;
      tr[k].pv += pay_p * df;
      tr[k].wal_num += pay_p * yr_m;
    }
    double rem_loss = loss;
    for (size_t rev = 0; rev < 4; rev++) {
      size_t k = 3 - rev;
      double wd = fmin(rem_loss, tr[k].bal);
      tr[k].bal -= wd;
      rem_loss -= wd;
    }
  }
  return (MbsSummary){tr[0].pv, tr[1].pv, tr[2].pv, tr[0].wal_num / tr[0].orig_bal,
                      tr[2].wal_num / tr[2].orig_bal, excess_pv};
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t rng = 0x849ab50000000001ULL;
  uint64_t h = FNV_OFFSET;
  for (size_t p = 0; p < POOLS; p++) {
    rng = splitmix64(rng);
    double u0 = u01(rng);
    rng = splitmix64(rng);
    double u1 = u01(rng);
    double wac = 0.042 + u0 * 0.038;
    double psa = 0.75 + u1 * 3.25;
    double cdr = 0.002 + u0 * 0.025;
    double sev = 0.25 + u1 * 0.35;
    double disc = 0.035 + (0.5 * u0 + 0.5 * u1) * 0.035;
    MbsSummary res = run_mbs_waterfall(1000.0, wac, 0.0025, psa, cdr, sev, disc);
    h = fnv_u64(h, quantize_e4(res.pv_a1));
    h = fnv_u64(h, quantize_e4(res.pv_a2));
    h = fnv_u64(h, quantize_e4(res.pv_mezz));
    h = fnv_u64(h, quantize_e4(res.wal_a1));
    h = fnv_u64(h, quantize_e4(res.wal_mezz));
    h = fnv_u64(h, quantize_e4(res.excess_pv));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0426_mbs_psa_waterfall checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
