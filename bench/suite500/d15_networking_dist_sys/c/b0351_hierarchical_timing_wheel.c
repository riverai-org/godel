#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  WHEEL_SIZE = 64,
  TOTAL_SLOTS = 256,
  MAX_TIMERS = 65536
};
static const uint64_t WHEEL_MASK = 63ULL;
static const uint32_t NONE_IDX = 0xffffffffU;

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
  uint64_t now;
  uint32_t head[TOTAL_SLOTS];
  uint32_t tail[TOTAL_SLOTS];
  uint64_t deadline[MAX_TIMERS];
  uint64_t payload[MAX_TIMERS];
  uint32_t prev[MAX_TIMERS];
  uint32_t next[MAX_TIMERS];
  uint16_t slot_of[MAX_TIMERS];
  uint8_t active[MAX_TIMERS];
  uint32_t free_stack[MAX_TIMERS];
  size_t free_top;
  uint64_t fired_acc;
  uint64_t fired_cnt;
  uint64_t canceled_cnt;
} TimingWheel;

static inline void link_slot(TimingWheel *restrict tw, uint32_t tid, size_t flat_slot) {
  tw->slot_of[tid] = (uint16_t)flat_slot;
  tw->next[tid] = NONE_IDX;
  uint32_t old_tail = tw->tail[flat_slot];
  tw->prev[tid] = old_tail;
  if (old_tail == NONE_IDX) {
    tw->head[flat_slot] = tid;
  } else {
    tw->next[old_tail] = tid;
  }
  tw->tail[flat_slot] = tid;
}

static inline size_t choose_slot(const TimingWheel *restrict tw, uint64_t dl) {
  uint64_t delta = (dl > tw->now) ? (dl - tw->now) : 0ULL;
  if (delta < 64ULL) return (size_t)(dl & WHEEL_MASK);
  if (delta < 4096ULL) return WHEEL_SIZE + (size_t)((dl >> 6) & WHEEL_MASK);
  if (delta < 262144ULL) return (2 * WHEEL_SIZE) + (size_t)((dl >> 12) & WHEEL_MASK);
  return (3 * WHEEL_SIZE) + (size_t)((dl >> 18) & WHEEL_MASK);
}

static inline uint32_t tw_schedule(TimingWheel *restrict tw, uint64_t delay, uint64_t pay) {
  if (tw->free_top == 0) return NONE_IDX;
  uint32_t tid = tw->free_stack[--tw->free_top];
  uint64_t dl = tw->now + delay;
  tw->deadline[tid] = dl;
  tw->payload[tid] = pay;
  tw->active[tid] = 1;
  link_slot(tw, tid, choose_slot(tw, dl));
  return tid;
}

static inline void tw_cancel(TimingWheel *restrict tw, uint32_t tid) {
  if (tid == NONE_IDX || !tw->active[tid]) return;
  size_t flat_slot = tw->slot_of[tid];
  uint32_t p = tw->prev[tid];
  uint32_t n = tw->next[tid];
  if (p == NONE_IDX) tw->head[flat_slot] = n;
  else tw->next[p] = n;
  if (n == NONE_IDX) tw->tail[flat_slot] = p;
  else tw->prev[n] = p;
  tw->active[tid] = 0;
  tw->free_stack[tw->free_top++] = tid;
  tw->canceled_cnt++;
}

static void cascade_level(TimingWheel *restrict tw, size_t level, size_t slot) {
  size_t flat = level * WHEEL_SIZE + slot;
  uint32_t cur = tw->head[flat];
  tw->head[flat] = NONE_IDX;
  tw->tail[flat] = NONE_IDX;
  while (cur != NONE_IDX) {
    uint32_t nxt = tw->next[cur];
    link_slot(tw, cur, choose_slot(tw, tw->deadline[cur]));
    cur = nxt;
  }
}

static inline void tw_tick(TimingWheel *restrict tw) {
  size_t slot0 = (size_t)(tw->now & WHEEL_MASK);
  if (slot0 == 0 && tw->now > 0) {
    size_t s1 = (size_t)((tw->now >> 6) & WHEEL_MASK);
    cascade_level(tw, 1, s1);
    if (s1 == 0) {
      size_t s2 = (size_t)((tw->now >> 12) & WHEEL_MASK);
      cascade_level(tw, 2, s2);
      if (s2 == 0) {
        size_t s3 = (size_t)((tw->now >> 18) & WHEEL_MASK);
        cascade_level(tw, 3, s3);
      }
    }
  }
  uint32_t cur = tw->head[slot0];
  tw->head[slot0] = NONE_IDX;
  tw->tail[slot0] = NONE_IDX;
  while (cur != NONE_IDX) {
    uint32_t nxt = tw->next[cur];
    tw->active[cur] = 0;
    tw->fired_acc = (tw->fired_acc * 31ULL) ^ (tw->payload[cur] + tw->now);
    tw->fired_cnt++;
    tw->free_stack[tw->free_top++] = cur;
    cur = nxt;
  }
  tw->now++;
}

int main(void) {
  TimingWheel *tw = (TimingWheel *)calloc(1, sizeof(TimingWheel));
  for (size_t i = 0; i < TOTAL_SLOTS; i++) {
    tw->head[i] = NONE_IDX;
    tw->tail[i] = NONE_IDX;
  }
  for (size_t i = 0; i < MAX_TIMERS; i++) {
    tw->free_stack[i] = (uint32_t)(MAX_TIMERS - 1 - i);
  }
  tw->free_top = MAX_TIMERS;

  uint32_t live_ring[4096];
  for (size_t i = 0; i < 4096; i++) live_ring[i] = NONE_IDX;
  size_t ring_pos = 0;
  uint64_t rng = 0x70700707dead0007ULL;

  uint64_t t0 = clock_ns();
  const size_t total_ticks = 262144;
  for (size_t tk = 0; tk < total_ticks; tk++) {
    for (size_t j = 0; j < 3; j++) {
      rng = splitmix64(rng);
      uint64_t tier = rng & 3ULL;
      uint64_t delay;
      if (tier == 0ULL) delay = 1ULL + ((rng >> 4) & 63ULL);
      else if (tier == 1ULL) delay = 64ULL + ((rng >> 4) & 1023ULL);
      else if (tier == 2ULL) delay = 1024ULL + ((rng >> 4) & 16383ULL);
      else delay = 16384ULL + ((rng >> 4) & 65535ULL);
      uint32_t tid = tw_schedule(tw, delay, rng);
      live_ring[ring_pos] = tid;
      ring_pos = (ring_pos + 1) & 4095;
    }
    rng = splitmix64(rng);
    size_t cidx = (size_t)rng & 4095;
    tw_cancel(tw, live_ring[cidx]);
    live_ring[cidx] = NONE_IDX;
    tw_tick(tw);
  }
  uint64_t checksum = (tw->fired_acc ^ (tw->fired_cnt * 0x9e3779b97f4a7c15ULL) ^
                       (tw->canceled_cnt << 17)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0351_hierarchical_timing_wheel checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(tw);
  return 0;
}
