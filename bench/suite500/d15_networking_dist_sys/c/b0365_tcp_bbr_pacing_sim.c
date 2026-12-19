#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  N_FLOWS = 64,
  BW_WIN = 10,
  N_STEPS = 524288,
  BBR_STARTUP = 0,
  BBR_DRAIN = 1,
  BBR_PROBE_BW = 2,
  BBR_PROBE_RTT = 3
};
static const uint64_t GAIN_UNIT = 256ULL;
static const uint64_t HIGH_GAIN = 739ULL;
static const uint64_t DRAIN_GAIN = 89ULL;
static const uint64_t PROBE_RTT_DURATION_US = 200000ULL;
static const uint64_t MIN_RTT_EXPIRY_US = 10000000ULL;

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

static inline uint64_t cycle_pacing_gain(size_t idx) {
  if (idx == 0) return 320ULL;
  if (idx == 1) return 192ULL;
  return GAIN_UNIT;
}

typedef struct {
  uint8_t mode;
  uint64_t bw_ring[BW_WIN];
  size_t bw_head;
  uint64_t btl_bw;
  uint64_t min_rtt_us;
  uint64_t min_rtt_stamp;
  uint64_t probe_rtt_done;
  uint64_t full_bw;
  uint8_t full_bw_cnt;
  size_t cycle_idx;
  uint64_t cycle_stamp;
  uint64_t pacing_gain;
  uint64_t cwnd_gain;
  uint64_t pacing_rate;
  uint64_t cwnd_bytes;
  uint64_t delivered;
  uint64_t round_cnt;
} BbrFlow;

static inline uint64_t on_ack(BbrFlow *restrict f, uint64_t now_us, uint64_t acked_bytes,
                              uint64_t rtt_us, uint64_t interval_us) {
  f->delivered += acked_bytes;
  f->round_cnt++;
  uint64_t denom = (interval_us > 0ULL) ? interval_us : 1ULL;
  uint64_t sample_bw = (acked_bytes * 1000ULL) / denom;
  f->bw_ring[f->bw_head] = sample_bw;
  f->bw_head = (f->bw_head + 1) % BW_WIN;
  uint64_t mx = 1ULL;
  for (size_t i = 0; i < BW_WIN; i++) {
    if (f->bw_ring[i] > mx) mx = f->bw_ring[i];
  }
  f->btl_bw = mx;

  bool expired = now_us > f->min_rtt_stamp + MIN_RTT_EXPIRY_US;
  if (rtt_us <= f->min_rtt_us || expired) {
    f->min_rtt_us = rtt_us;
    f->min_rtt_stamp = now_us;
  }
  if (expired && f->mode != BBR_PROBE_RTT) {
    f->mode = BBR_PROBE_RTT;
    f->pacing_gain = GAIN_UNIT;
    f->cwnd_gain = GAIN_UNIT;
    f->probe_rtt_done = now_us + PROBE_RTT_DURATION_US;
  }

  if (f->mode == BBR_STARTUP) {
    if (f->btl_bw >= ((f->full_bw * 5ULL) >> 2)) {
      f->full_bw = f->btl_bw;
      f->full_bw_cnt = 0;
    } else {
      f->full_bw_cnt++;
      if (f->full_bw_cnt >= 3) {
        f->mode = BBR_DRAIN;
        f->pacing_gain = DRAIN_GAIN;
        f->cwnd_gain = HIGH_GAIN;
      }
    }
  } else if (f->mode == BBR_DRAIN) {
    uint64_t bdp = (f->btl_bw * f->min_rtt_us) / 1000ULL;
    if (f->cwnd_bytes <= bdp + 5840ULL) {
      f->mode = BBR_PROBE_BW;
      f->cycle_idx = 0;
      f->cycle_stamp = now_us;
      f->pacing_gain = cycle_pacing_gain(0);
      f->cwnd_gain = 512ULL;
    }
  } else if (f->mode == BBR_PROBE_BW) {
    if (now_us >= f->cycle_stamp + f->min_rtt_us) {
      f->cycle_idx = (f->cycle_idx + 1) & 7;
      f->cycle_stamp = now_us;
      f->pacing_gain = cycle_pacing_gain(f->cycle_idx);
    }
  } else {
    if (now_us >= f->probe_rtt_done) {
      f->min_rtt_stamp = now_us;
      f->mode = BBR_PROBE_BW;
      f->cycle_stamp = now_us;
      f->pacing_gain = cycle_pacing_gain(f->cycle_idx);
      f->cwnd_gain = 512ULL;
    }
  }

  f->pacing_rate = (f->btl_bw * f->pacing_gain) >> 8;
  uint64_t bdp = (f->btl_bw * f->min_rtt_us) / 1000ULL;
  uint64_t target_cwnd = ((bdp * f->cwnd_gain) >> 8) + 4380ULL;
  if (f->mode == BBR_PROBE_RTT) f->cwnd_bytes = 5840ULL;
  else f->cwnd_bytes = (target_cwnd < 5840ULL) ? 5840ULL : target_cwnd;

  return f->pacing_rate ^ (f->cwnd_bytes << 12) ^ f->min_rtt_us;
}

int main(void) {
  BbrFlow *flows = (BbrFlow *)calloc(N_FLOWS, sizeof(BbrFlow));
  for (size_t i = 0; i < N_FLOWS; i++) {
    flows[i].mode = BBR_STARTUP;
    flows[i].btl_bw = 1000ULL;
    flows[i].min_rtt_us = 25000ULL;
    flows[i].pacing_gain = HIGH_GAIN;
    flows[i].cwnd_gain = HIGH_GAIN;
    flows[i].pacing_rate = 1000ULL;
    flows[i].cwnd_bytes = 14600ULL;
  }
  uint64_t rng = 0x72700727bb200727ULL;

  uint64_t t0 = clock_ns();
  uint64_t now_us = 100000ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < N_STEPS; step++) {
    rng = splitmix64(rng);
    now_us += 400ULL + (rng & 1023ULL);
    size_t fid = (size_t)(rng >> 12) & (N_FLOWS - 1);
    uint64_t regime_shift = (uint64_t)((step >> 15) & 3);
    uint64_t acked = 1460ULL * (1ULL + ((rng >> 20) & 15ULL));
    uint64_t rtt = 12000ULL + regime_shift * 4000ULL + ((rng >> 28) & 8191ULL);
    uint64_t dt = 800ULL + ((rng >> 40) & 4095ULL);
    uint64_t res = on_ack(&flows[fid], now_us, acked, rtt, dt);
    checksum = (checksum ^ res) * 0x100000001b3ULL;
  }
  uint64_t agg = 0;
  for (size_t i = 0; i < N_FLOWS; i++) {
    agg = (agg * 31ULL) ^ (flows[i].btl_bw + flows[i].min_rtt_us + (flows[i].cwnd_bytes >> 4));
  }
  checksum = (checksum ^ agg) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0365_tcp_bbr_pacing_sim checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(flows);
  return 0;
}
