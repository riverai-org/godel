#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  N_FLOWS = 64,
  N_STEPS = 1048576,
  CC_SLOW_START = 0,
  CC_CONG_AVOID = 1,
  CC_FAST_RECOVERY = 2
};
static const uint64_t MSS = 1460ULL;
static const uint64_t BETA_NUM = 717ULL;
static const uint64_t BETA_DEN = 1024ULL;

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

static inline uint64_t icbrt_u64(uint64_t n) {
  uint64_t lo = 0, hi = 2097152ULL;
  for (size_t b = 0; b < 22; b++) {
    uint64_t mid = lo + ((hi - lo) >> 1);
    if (mid * mid * mid <= n) lo = mid;
    else hi = mid;
  }
  return lo;
}

typedef struct {
  uint64_t cwnd;
  uint64_t ssthresh;
  uint64_t w_max;
  uint64_t w_last_max;
  uint64_t k_ticks;
  uint64_t epoch_start;
  uint64_t reno_cwnd;
  uint64_t snd_una;
  uint64_t snd_nxt;
  uint64_t recover_seq;
  uint64_t sack_mask;
  uint32_t dup_acks;
  uint8_t state;
  uint64_t acked_pkts;
  uint64_t retransmits;
} CubicFlow;

static inline void cubic_update(CubicFlow *restrict f, uint64_t now_ms) {
  if (f->epoch_start == 0ULL) {
    f->epoch_start = now_ms;
    f->k_ticks = (f->cwnd < f->w_max) ? icbrt_u64((f->w_max - f->cwnd) * 2560ULL) : 0ULL;
    f->reno_cwnd = f->cwnd;
  }
  uint64_t t_ticks = (now_ms - f->epoch_start) >> 4;
  uint64_t delta = (t_ticks >= f->k_ticks) ? (t_ticks - f->k_ticks) : (f->k_ticks - t_ticks);
  uint64_t delta3 = (delta * delta * delta) >> 12;
  uint64_t target;
  if (t_ticks >= f->k_ticks) target = f->w_max + delta3;
  else if (f->w_max > delta3) target = f->w_max - delta3;
  else target = 2ULL;

  uint64_t r_inc = (f->cwnd > 0ULL) ? (1ULL + (16ULL / f->cwnd)) : 1ULL;
  f->reno_cwnd += (r_inc >> 2);
  uint64_t want = (target > f->reno_cwnd) ? target : f->reno_cwnd;
  if (want > f->cwnd) {
    uint64_t step = (want - f->cwnd) / ((f->cwnd > 0ULL) ? f->cwnd : 1ULL);
    f->cwnd += (step > 0ULL) ? step : 1ULL;
  }
  if (f->cwnd > 65536ULL) f->cwnd = 65536ULL;
}

static inline void on_loss(CubicFlow *restrict f) {
  f->w_max = f->cwnd;
  if (f->w_max < f->w_last_max) {
    f->w_last_max = f->w_max;
    f->w_max = (f->w_max * 870ULL) >> 10;
  } else {
    f->w_last_max = f->w_max;
  }
  uint64_t next_ss = (f->cwnd * BETA_NUM) / BETA_DEN;
  f->ssthresh = (next_ss < 2ULL) ? 2ULL : next_ss;
  f->cwnd = f->ssthresh;
  f->epoch_start = 0ULL;
  f->recover_seq = f->snd_nxt;
  f->state = CC_FAST_RECOVERY;
  f->retransmits++;
}

static inline uint64_t step_event(CubicFlow *restrict f, uint64_t now_ms, uint64_t ev_rng) {
  uint64_t kind = ev_rng & 63ULL;
  if (kind == 0ULL) {
    uint64_t half = f->cwnd >> 1;
    f->ssthresh = (half < 2ULL) ? 2ULL : half;
    f->cwnd = 2ULL;
    f->epoch_start = 0ULL;
    f->sack_mask = 0ULL;
    f->dup_acks = 0U;
    f->state = CC_SLOW_START;
    f->retransmits++;
  } else if (kind <= 5ULL) {
    uint64_t off = 1ULL + ((ev_rng >> 8) & 15ULL);
    f->sack_mask |= (1ULL << off);
    f->dup_acks++;
    if (f->dup_acks == 3U && f->state != CC_FAST_RECOVERY) {
      on_loss(f);
    }
  } else {
    uint64_t adv = 1ULL + ((ev_rng >> 8) & 3ULL);
    f->snd_una += adv;
    f->sack_mask = (adv >= 64ULL) ? 0ULL : (f->sack_mask >> adv);
    for (size_t s = 0; s < 8 && (f->sack_mask & 1ULL); s++) {
      f->snd_una++;
      f->sack_mask >>= 1;
    }
    f->snd_nxt = f->snd_una + f->cwnd;
    f->acked_pkts += adv;
    f->dup_acks = 0U;
    if (f->state == CC_SLOW_START) {
      f->cwnd += adv;
      if (f->cwnd >= f->ssthresh) {
        f->state = CC_CONG_AVOID;
        f->epoch_start = 0ULL;
      }
    } else if (f->state == CC_CONG_AVOID) {
      cubic_update(f, now_ms);
    } else if (f->snd_una >= f->recover_seq) {
      f->state = CC_CONG_AVOID;
    }
  }
  return (f->cwnd * MSS) ^ f->sack_mask ^ f->snd_una;
}

int main(void) {
  CubicFlow flows[N_FLOWS];
  for (size_t i = 0; i < N_FLOWS; i++) {
    flows[i] = (CubicFlow){
      .cwnd = 10, .ssthresh = 65536, .w_max = 0, .w_last_max = 0,
      .k_ticks = 0, .epoch_start = 0, .reno_cwnd = 10,
      .snd_una = 1, .snd_nxt = 11, .recover_seq = 0,
      .sack_mask = 0, .dup_acks = 0, .state = CC_SLOW_START,
      .acked_pkts = 0, .retransmits = 0
    };
  }
  uint64_t rng = 0x72600726c0b1c726ULL;
  uint64_t t0 = clock_ns();
  uint64_t now_ms = 100ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < N_STEPS; i++) {
    rng = splitmix64(rng);
    now_ms += 1ULL + (rng & 7ULL);
    size_t fid = (size_t)(rng >> 12) & (N_FLOWS - 1);
    uint64_t out = step_event(&flows[fid], now_ms, rng >> 20);
    checksum = (checksum ^ out) * 0x100000001b3ULL;
  }
  uint64_t flow_fold = 0;
  for (size_t i = 0; i < N_FLOWS; i++) {
    flow_fold = (flow_fold * 31ULL) ^ (flows[i].cwnd + (flows[i].acked_pkts << 8) +
                                       (flows[i].retransmits << 24));
  }
  checksum = (checksum ^ flow_fold) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0364_tcp_cubic_sack_sim checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
