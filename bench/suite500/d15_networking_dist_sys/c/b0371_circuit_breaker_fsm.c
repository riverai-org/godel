#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  N_SERVICES = 256,
  WIN_SIZE = 32,
  WIN_MASK = 31,
  FAIL_THRESHOLD = 16,
  HALF_OPEN_PROBES = 4,
  N_CALLS = 2097152,
  CB_CLOSED = 0,
  CB_OPEN = 1,
  CB_HALF_OPEN = 2
};
static const uint64_t OPEN_COOLDOWN_MS = 2000ULL;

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

typedef struct {
  uint8_t state;
  uint32_t ring_bits;
  uint8_t ring_pos;
  uint8_t ring_cnt;
  uint16_t fail_cnt;
  uint64_t opened_at;
  uint16_t ho_ok;
  uint32_t trips;
  uint64_t short_circuits;
  uint64_t permitted;
} Breaker;

static inline void record_outcome(Breaker *restrict b, bool failed, uint64_t now_ms) {
  if (b->state == CB_CLOSED) {
    uint32_t bit = 1U << b->ring_pos;
    if (b->ring_cnt == WIN_SIZE && (b->ring_bits & bit) != 0U) b->fail_cnt--;
    if (failed) {
      b->ring_bits |= bit;
      b->fail_cnt++;
    } else {
      b->ring_bits &= ~bit;
    }
    b->ring_pos = (uint8_t)((b->ring_pos + 1) & WIN_MASK);
    if (b->ring_cnt < WIN_SIZE) b->ring_cnt++;
    if (b->ring_cnt >= 16 && b->fail_cnt >= FAIL_THRESHOLD) {
      b->state = CB_OPEN;
      b->opened_at = now_ms;
      b->trips++;
    }
  } else if (b->state == CB_HALF_OPEN) {
    if (failed) {
      b->state = CB_OPEN;
      b->opened_at = now_ms;
      b->ho_ok = 0;
      b->trips++;
    } else {
      b->ho_ok++;
      if (b->ho_ok >= HALF_OPEN_PROBES) {
        b->state = CB_CLOSED;
        b->ring_bits = 0;
        b->ring_pos = 0;
        b->ring_cnt = 0;
        b->fail_cnt = 0;
        b->ho_ok = 0;
      }
    }
  }
}

static inline uint64_t try_call(Breaker *restrict b, uint64_t now_ms, bool failed) {
  if (b->state == CB_OPEN) {
    if (now_ms >= b->opened_at + OPEN_COOLDOWN_MS) {
      b->state = CB_HALF_OPEN;
      b->ho_ok = 0;
      b->permitted++;
      record_outcome(b, failed, now_ms);
      return failed ? 2ULL : 3ULL;
    }
    b->short_circuits++;
    return 0ULL;
  }
  if (b->state == CB_HALF_OPEN) {
    b->permitted++;
    record_outcome(b, failed, now_ms);
    return failed ? 2ULL : 3ULL;
  }
  b->permitted++;
  record_outcome(b, failed, now_ms);
  return failed ? 1ULL : 4ULL;
}

int main(void) {
  Breaker breakers[N_SERVICES] = {0};
  uint64_t rng = 0x74500745cb000745ULL;

  uint64_t t0 = clock_ns();
  uint64_t now_ms = 1000ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < N_CALLS; i++) {
    rng = splitmix64(rng);
    now_ms += 1ULL + (rng & 3ULL);
    size_t svc = (size_t)(rng >> 8) & (N_SERVICES - 1);
    size_t wave = (i >> 15) & 15;
    bool brownout = (svc >> 4) == wave;
    uint64_t roll = (rng >> 16) & 63ULL;
    bool failed = brownout ? (roll < 48ULL) : (roll < 2ULL);
    uint64_t code = try_call(&breakers[svc], now_ms, failed);
    checksum = (checksum ^ (code + ((uint64_t)svc << 3))) * 0x100000001b3ULL;
  }
  uint64_t agg = 0, open_now = 0;
  for (size_t i = 0; i < N_SERVICES; i++) {
    agg = (agg * 31ULL) ^ ((uint64_t)breakers[i].trips + (breakers[i].short_circuits << 12) +
                           (breakers[i].permitted << 28));
    if (breakers[i].state == CB_OPEN) open_now++;
  }
  checksum = (checksum ^ agg ^ (open_now << 40)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0371_circuit_breaker_fsm checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
