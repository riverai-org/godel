#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { N_STEPS = 120, MAX_W = 121, SWAPTIONS = 64 };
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

static inline int64_t round_near_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = x + f64_of_bits(mb);
  return (int64_t)(f64_to_bits(sh) - mb);
}

static inline uint64_t quantize_e5(double v) { return (uint64_t)round_near_i64(v * 100000.0); }

static inline double mkt_df(double t, double r_short, double slope) {
  double y = r_short + slope * (1.0 - exp(-0.25 * t));
  return exp(-y * t);
}

static inline void hw_probs(int64_t j, double a_dt, int64_t j_max, int64_t *mid_j, double *pd,
                            double *pm, double *pu) {
  double x = a_dt * (double)j;
  if (j >= j_max) {
    *pu = 7.0 / 6.0 + 0.5 * (x * x - 3.0 * x);
    *pm = -1.0 / 3.0 - x * x + 2.0 * x;
    *pd = 1.0 / 6.0 + 0.5 * (x * x - x);
    *mid_j = j - 1;
  } else if (j <= -j_max) {
    *pu = 1.0 / 6.0 + 0.5 * (x * x + x);
    *pm = -1.0 / 3.0 - x * x - 2.0 * x;
    *pd = 7.0 / 6.0 + 0.5 * (x * x + 3.0 * x);
    *mid_j = j + 1;
  } else {
    *pu = 1.0 / 6.0 + 0.5 * (x * x - x);
    *pm = 2.0 / 3.0 - x * x;
    *pd = 1.0 / 6.0 + 0.5 * (x * x + x);
    *mid_j = j;
  }
}

typedef struct {
  double eu_payer, berm_payer, df_err;
} SwaptionOut;

static SwaptionOut price_hw_swaption(double a, double sigma, double r_short, double slope,
                                     double strike, double t_final, size_t n) {
  double q_cur[MAX_W], q_nxt[MAX_W], alpha[N_STEPS + 1];
  double v_eu[MAX_W], v_bm[MAX_W], tmp_eu[MAX_W], tmp_bm[MAX_W];
  double dt = t_final / (double)n;
  double dr = sigma * sqrt(3.0 * dt);
  double a_dt = a * dt;
  int64_t j_max = round_near_i64(0.184 / a_dt + 0.5);
  if (j_max < 2) j_max = 2;
  if (j_max > 55) j_max = 55;
  const int64_t center = 60;

  memset(q_cur, 0, sizeof(q_cur));
  memset(q_nxt, 0, sizeof(q_nxt));
  q_cur[center] = 1.0;

  for (size_t m = 0; m < n; m++) {
    int64_t lim = ((int64_t)m < j_max) ? (int64_t)m : j_max;
    size_t lo = (size_t)(center - lim), hi = (size_t)(center + lim);
    double sum_q = 0.0;
    for (size_t idx = lo; idx <= hi; idx++) {
      int64_t j = (int64_t)idx - center;
      sum_q += q_cur[idx] * exp(-(double)j * dr * dt);
    }
    double p_target = mkt_df((double)(m + 1) * dt, r_short, slope);
    double am = log(sum_q / p_target) / dt;
    alpha[m] = am;
    int64_t lim_nxt = ((int64_t)(m + 1) < j_max) ? (int64_t)(m + 1) : j_max;
    for (size_t idx = (size_t)(center - lim_nxt); idx <= (size_t)(center + lim_nxt); idx++) {
      q_nxt[idx] = 0.0;
    }
    for (size_t idx = lo; idx <= hi; idx++) {
      double qv = q_cur[idx];
      if (qv != 0.0) {
        int64_t j = (int64_t)idx - center;
        double r_node = am + (double)j * dr;
        double d_q = qv * exp(-r_node * dt);
        int64_t mid_j;
        double pd, pm, pu;
        hw_probs(j, a_dt, j_max, &mid_j, &pd, &pm, &pu);
        size_t mid_idx = (size_t)(center + mid_j);
        if (mid_idx >= 1 && mid_idx + 1 < MAX_W) {
          q_nxt[mid_idx - 1] += d_q * pd;
          q_nxt[mid_idx] += d_q * pm;
          q_nxt[mid_idx + 1] += d_q * pu;
        }
      }
    }
    for (size_t idx = (size_t)(center - lim_nxt); idx <= (size_t)(center + lim_nxt); idx++) {
      q_cur[idx] = q_nxt[idx];
    }
  }
  double df_tree = 0.0;
  for (size_t k = 0; k < MAX_W; k++) {
    df_tree += q_cur[k];
    v_eu[k] = 0.0;
    v_bm[k] = 0.0;
  }
  double df_err = fabs(df_tree - mkt_df(t_final, r_short, slope));
  size_t ex_start = n / 4;
  size_t cpn_step = n / 10;
  for (size_t rev = 0; rev < n; rev++) {
    size_t m = n - 1 - rev;
    int64_t lim = ((int64_t)m < j_max) ? (int64_t)m : j_max;
    size_t lo = (size_t)(center - lim), hi = (size_t)(center + lim);
    double am = alpha[m];
    bool is_cpn = (m >= ex_start) && (cpn_step > 0) && ((m % cpn_step) == 0);
    for (size_t idx = lo; idx <= hi; idx++) {
      int64_t j = (int64_t)idx - center;
      double r_node = am + (double)j * dr;
      double disc = exp(-r_node * dt);
      int64_t mid_j;
      double pd, pm, pu;
      hw_probs(j, a_dt, j_max, &mid_j, &pd, &pm, &pu);
      size_t mid_idx = (size_t)(center + mid_j);
      double cont_eu = 0.0, cont_bm = 0.0;
      if (mid_idx >= 1 && mid_idx + 1 < MAX_W) {
        cont_eu = disc * (pd * v_eu[mid_idx - 1] + pm * v_eu[mid_idx] + pu * v_eu[mid_idx + 1]);
        cont_bm = disc * (pd * v_bm[mid_idx - 1] + pm * v_bm[mid_idx] + pu * v_bm[mid_idx + 1]);
      }
      if (m >= ex_start) {
        double cf = is_cpn ? (100.0 * (r_node - strike) * (double)cpn_step * dt) : 0.0;
        double swap_val = cont_eu + cf;
        tmp_eu[idx] = (m == ex_start) ? fmax(swap_val, 0.0) : swap_val;
        tmp_bm[idx] = is_cpn ? fmax(cont_bm, fmax(swap_val, 0.0)) : cont_bm;
      } else {
        tmp_eu[idx] = cont_eu;
        tmp_bm[idx] = cont_bm;
      }
    }
    for (size_t idx = lo; idx <= hi; idx++) {
      v_eu[idx] = tmp_eu[idx];
      v_bm[idx] = tmp_bm[idx];
    }
  }
  return (SwaptionOut){v_eu[center], v_bm[center], df_err};
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t i = 0; i < SWAPTIONS; i++) {
    double a = 0.05 + (double)(i & 7) * 0.025;
    double sigma = 0.008 + (double)((i >> 3) & 7) * 0.003;
    double r_short = 0.02 + (double)(i & 3) * 0.008;
    double slope = 0.01 + (double)(i & 5) * 0.004;
    double strike = 0.025 + (double)(i & 7) * 0.005;
    SwaptionOut res = price_hw_swaption(a, sigma, r_short, slope, strike, 5.0, N_STEPS);
    h = fnv_u64(h, quantize_e5(res.eu_payer));
    h = fnv_u64(h, quantize_e5(res.berm_payer));
    h = fnv_u64(h, quantize_e5(res.df_err * 1e6));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0412_hull_white_swaption checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
