#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0493_des_mmc_jackson_queue`): Discrete-event
   binary-heap priority-queue simulator for a 5-node open Jackson queueing
   network call center using exact integer microsecond timestamps. */

enum {
  NODES = 5,
  MAX_ARRIVALS = 120000,
  Q_CAP = 16384,
  Q_MASK = 16383,
  HEAP_CAP = 65536,
  EV_ARR = 0,
  EV_DEP = 1
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t exp_delay(uint64_t rng, uint64_t mean) {
  static const uint64_t lut[16] = {
      3158, 2197, 1726, 1409, 1170, 976, 813, 673,
      549, 439, 339, 248, 165, 88, 35, 12};
  return ((mean * lut[rng & 15ULL]) >> 10) + (((rng >> 4) & 63ULL) + 1ULL);
}

typedef struct {
  uint64_t time;
  uint8_t node, kind;
  uint32_t cust_id;
} Event;

typedef struct {
  Event *buf;
  size_t len;
} MinHeap;

static inline void heap_push(MinHeap *restrict h, Event ev) {
  size_t i = h->len++;
  h->buf[i] = ev;
  while (i > 0) {
    size_t p = (i - 1) >> 1;
    if (h->buf[p].time <= h->buf[i].time) break;
    Event tmp = h->buf[p];
    h->buf[p] = h->buf[i];
    h->buf[i] = tmp;
    i = p;
  }
}

static inline Event heap_pop(MinHeap *restrict h) {
  Event top = h->buf[0];
  Event last = h->buf[--h->len];
  if (h->len > 0) {
    h->buf[0] = last;
    size_t i = 0, n = h->len;
    for (;;) {
      size_t l = i * 2 + 1;
      if (l >= n) break;
      size_t r = l + 1;
      size_t sm = (r < n && h->buf[r].time < h->buf[l].time) ? r : l;
      if (h->buf[i].time <= h->buf[sm].time) break;
      Event tmp = h->buf[i];
      h->buf[i] = h->buf[sm];
      h->buf[sm] = tmp;
      i = sm;
    }
  }
  return top;
}

typedef struct {
  uint32_t servers, busy;
  uint64_t mean_svc, served, total_wait, max_q;
  size_t q_head, q_tail;
} Station;

int main(void) {
  uint64_t t0 = clock_ns();
  MinHeap heap = {malloc(HEAP_CAP * sizeof(Event)), 0};
  Station st[NODES] = {
      {6, 0, 420, 0, 0, 0, 0, 0},
      {4, 0, 600, 0, 0, 0, 0, 0},
      {5, 0, 550, 0, 0, 0, 0, 0},
      {3, 0, 700, 0, 0, 0, 0, 0},
      {2, 0, 850, 0, 0, 0, 0, 0},
  };
  uint64_t *q_ts = calloc(NODES * Q_CAP, sizeof(uint64_t));
  uint32_t *q_cid = calloc(NODES * Q_CAP, sizeof(uint32_t));

  uint64_t rng = 0x987de51ac4504001ULL, next_arr = 100ULL, completed = 0;
  size_t spawned = 1;
  heap_push(&heap, (Event){100ULL, 0, EV_ARR, 0});

  for (size_t step = 0; step < 800000 && heap.len > 0; step++) {
    Event ev = heap_pop(&heap);
    size_t ni = ev.node;
    if (ev.kind == EV_ARR) {
      if (ni == 0 && spawned < MAX_ARRIVALS) {
        rng = splitmix64(rng);
        next_arr += exp_delay(rng, 110ULL);
        heap_push(&heap, (Event){next_arr, 0, EV_ARR, (uint32_t)spawned});
        spawned++;
      }
      if (st[ni].busy < st[ni].servers) {
        st[ni].busy++;
        rng = splitmix64(rng);
        heap_push(&heap, (Event){ev.time + exp_delay(rng, st[ni].mean_svc), ev.node, EV_DEP, ev.cust_id});
      } else {
        size_t qlen = st[ni].q_tail - st[ni].q_head;
        if (qlen < Q_CAP - 1) {
          size_t slot = ni * Q_CAP + (st[ni].q_tail & Q_MASK);
          q_ts[slot] = ev.time;
          q_cid[slot] = ev.cust_id;
          st[ni].q_tail++;
          if ((uint64_t)(qlen + 1) > st[ni].max_q) st[ni].max_q = (uint64_t)(qlen + 1);
        }
      }
    } else {
      st[ni].served++;
      if (st[ni].q_head < st[ni].q_tail) {
        size_t slot = ni * Q_CAP + (st[ni].q_head & Q_MASK);
        uint64_t arr_t = q_ts[slot];
        uint32_t cid = q_cid[slot];
        st[ni].q_head++;
        st[ni].total_wait += (ev.time - arr_t);
        rng = splitmix64(rng);
        heap_push(&heap, (Event){ev.time + exp_delay(rng, st[ni].mean_svc), ev.node, EV_DEP, cid});
      } else {
        st[ni].busy--;
      }
      rng = splitmix64(rng);
      uint64_t p = rng % 100ULL;
      size_t dst = NODES;
      if (ni == 0) { if (p < 35) dst = 1; else if (p < 85) dst = 2; }
      else if (ni == 1) { if (p < 15) dst = 4; }
      else if (ni == 2) { if (p < 40) dst = 3; else if (p < 50) dst = 1; }
      else if (ni == 3) { if (p < 25) dst = 4; }
      if (dst < NODES) heap_push(&heap, (Event){ev.time + 5ULL, (uint8_t)dst, EV_ARR, ev.cust_id});
      else completed++;
    }
  }

  uint64_t checksum = fnv_mix(FNV_OFFSET, completed);
  for (size_t i = 0; i < NODES; i++) {
    checksum = fnv_mix(fnv_mix(fnv_mix(checksum, st[i].served), st[i].total_wait), st[i].max_q);
  }
  free(heap.buf);
  free(q_ts);
  free(q_cid);
  uint64_t t1 = clock_ns();
  printf("RESULT b0493_des_mmc_jackson_queue checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
