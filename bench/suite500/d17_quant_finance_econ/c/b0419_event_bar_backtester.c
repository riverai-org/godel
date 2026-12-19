#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BARS = 1024, SYMBOLS = 160 };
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
  double open, high, low, close, volume;
} Bar;

typedef struct {
  double final_equity, sharpe, sortino, max_dd;
  uint64_t trades;
} BacktestStats;

static void generate_bars(Bar *restrict bars, size_t n, double drift, double vol, uint64_t seed) {
  uint64_t rng = seed;
  double px = 100.0;
  for (size_t t = 0; t < n; t++) {
    rng = splitmix64(rng);
    double r1 = (u01(rng) + u01(splitmix64(rng + 31ULL)) - 1.0) * vol;
    double open = px;
    double close = fmax(open * (1.0 + drift + r1), 5.0);
    rng = splitmix64(rng);
    double span = open * vol * (0.3 + u01(rng) * 0.9);
    double hi = fmax(open, close) + 0.5 * span;
    double lo = fmax(((open < close) ? open : close) - 0.5 * span, 2.0);
    double volume = 50000.0 + u01(splitmix64(rng + 7ULL)) * 200000.0;
    bars[t] = (Bar){open, hi, lo, close, volume};
    px = close;
  }
}

static BacktestStats run_strategy(const Bar *restrict bars, double *restrict daily_ret, size_t n,
                                  int strat) {
  double cash = 100000.0, pos = 0.0, peak_eq = 100000.0, max_dd = 0.0, prev_eq = 100000.0;
  double ema_fast = bars[0].close, ema_slow = bars[0].close, ema_tr = bars[0].high - bars[0].low;
  uint64_t trades = 0;
  for (size_t t = 0; t < n; t++) {
    Bar bar = bars[t];
    ema_fast = 0.18 * bar.close + 0.82 * ema_fast;
    ema_slow = 0.04 * bar.close + 0.96 * ema_slow;
    ema_tr = 0.10 * (bar.high - bar.low) + 0.90 * ema_tr;
    double eq = cash + pos * bar.close;
    double target_lev = 0.0;
    if (strat == 0) {
      target_lev = (ema_fast > ema_slow * 1.003)   ? 0.9
                   : (ema_fast < ema_slow * 0.997) ? -0.9
                                                   : 0.0;
    } else if (strat == 1) {
      double dev = (bar.close - ema_slow) / ((ema_tr > 0.05) ? ema_tr : 0.05);
      target_lev = (dev > 2.0)           ? -0.8
                   : (dev < -2.0)        ? 0.8
                   : (fabs(dev) < 0.4)   ? 0.0
                                         : (pos * bar.close / fmax(eq, 1.0));
    } else {
      target_lev = (bar.close > ema_fast + 0.9 * ema_tr)   ? 1.1
                   : (bar.close < ema_fast - 0.9 * ema_tr) ? -1.1
                                                           : 0.0;
    }
    double capped = (target_lev > 1.25) ? 1.25 : (target_lev < -1.25) ? -1.25 : target_lev;
    double target_pos = (eq > 10000.0) ? ((capped * eq) / bar.close) : 0.0;
    double delta = target_pos - pos;
    if (fabs(delta * bar.close) > 1500.0) {
      double part = fabs(delta) / bar.volume;
      double slip_bps = 0.0002 + 0.004 * sqrt(part);
      double exec_px = (delta > 0.0) ? (bar.close * (1.0 + slip_bps)) : (bar.close * (1.0 - slip_bps));
      double comm = fabs(delta) * 0.005;
      cash -= delta * exec_px + comm;
      pos = target_pos;
      trades++;
    }
    double new_eq = cash + pos * bar.close;
    daily_ret[t] = (new_eq - prev_eq) / ((prev_eq > 1.0) ? prev_eq : 1.0);
    prev_eq = new_eq;
    if (new_eq > peak_eq) peak_eq = new_eq;
    double dd = (peak_eq - new_eq) / peak_eq;
    if (dd > max_dd) max_dd = dd;
  }
  double nf = (double)n, sum_r = 0.0;
  for (size_t t = 0; t < n; t++) sum_r += daily_ret[t];
  double mean_r = sum_r / nf;
  double var_sum = 0.0, down_sum = 0.0;
  for (size_t t = 0; t < n; t++) {
    double x = daily_ret[t], d = x - mean_r;
    var_sum += d * d;
    if (x < 0.0) down_sum += x * x;
  }
  double sd = sqrt(var_sum / nf), dsd = sqrt(down_sum / nf);
  const double ann = 15.874507866387544;
  double sharpe = (sd > 1e-12) ? ((mean_r / sd) * ann) : 0.0;
  double sortino = (dsd > 1e-12) ? ((mean_r / dsd) * ann) : 0.0;
  return (BacktestStats){prev_eq, sharpe, sortino, max_dd, trades};
}

int main(void) {
  Bar *bars = (Bar *)malloc(sizeof(Bar) * BARS);
  double *daily_ret = (double *)malloc(sizeof(double) * BARS);

  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t s = 0; s < SYMBOLS; s++) {
    double drift = -0.0001 + (double)(s & 7) * 0.00008;
    double vol = 0.010 + (double)((s >> 3) & 7) * 0.004;
    generate_bars(bars, BARS, drift, vol,
                  0x835ba70000000001ULL + (uint64_t)s * 0x9e3779b97f4a7c15ULL);
    for (int st = 0; st < 3; st++) {
      BacktestStats res = run_strategy(bars, daily_ret, BARS, st);
      h = fnv_u64(h, quantize_e4(res.final_equity * 1e-3));
      h = fnv_u64(h, quantize_e4(res.sharpe));
      h = fnv_u64(h, quantize_e4(res.sortino));
      h = fnv_u64(h, quantize_e4(res.max_dd * 100.0));
      h = fnv_u64(h, res.trades);
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0419_event_bar_backtester checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(bars);
  free(daily_ret);
  return 0;
}
