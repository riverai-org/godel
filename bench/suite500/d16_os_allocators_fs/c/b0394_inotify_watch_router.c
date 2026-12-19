#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0394_inotify_watch_router`): Linux `inotify` hierarchical prefix-watch router. */

enum {
  MAX_NODES = 1024,
  FANOUT = 16,
  MAX_WATCHES = 512,
  IN_CREATE = 1,
  IN_MODIFY = 2,
  IN_DELETE = 4,
  IN_MOVED_FROM = 8,
  IN_MOVED_TO = 16,
  ROUNDS = 56
};

static const uint32_t NIL = 0xffffffffU;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t x) {
  uint64_t z = x + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

typedef struct {
  uint32_t wd;
  uint32_t mask;
  uint8_t recursive;
  uint32_t next;
} WatchEntry;

typedef struct {
  uint32_t children[MAX_NODES * FANOUT];
  uint32_t watch_head[MAX_NODES];
  WatchEntry watches[MAX_WATCHES];
  size_t node_cnt;
  size_t watch_cnt;
  uint64_t delivered;
  uint64_t filtered;
  uint64_t event_hash;
} InotifyRouter;

static void inotify_reset(InotifyRouter *restrict r) {
  for (size_t i = 0; i < MAX_NODES * FANOUT; i++) r->children[i] = NIL;
  for (size_t i = 0; i < MAX_NODES; i++) r->watch_head[i] = NIL;
  r->node_cnt = 1;
  r->watch_cnt = 0;
  r->delivered = 0;
  r->filtered = 0;
  r->event_hash = 0xcbf29ce484222325ULL;
}

static size_t inotify_ensure_path(InotifyRouter *restrict r, const uint8_t *restrict segs, size_t depth) {
  size_t cur = 0;
  for (size_t i = 0; i < depth; i++) {
    size_t s = segs[i] & (FANOUT - 1);
    size_t slot = cur * FANOUT + s;
    if (r->children[slot] != NIL) {
      cur = r->children[slot];
    } else if (r->node_cnt < MAX_NODES) {
      size_t nid = r->node_cnt++;
      r->children[slot] = (uint32_t)nid;
      cur = nid;
    } else {
      return cur;
    }
  }
  return cur;
}

static void inotify_add_watch(InotifyRouter *restrict r, const uint8_t *restrict segs, size_t depth,
                              uint32_t mask, uint8_t recursive) {
  if (r->watch_cnt >= MAX_WATCHES) return;
  size_t node = inotify_ensure_path(r, segs, depth);
  size_t id = r->watch_cnt++;
  r->watches[id] = (WatchEntry){(uint32_t)(id + 1), mask, recursive, r->watch_head[node]};
  r->watch_head[node] = (uint32_t)id;
}

static void inotify_route(InotifyRouter *restrict r, const uint8_t *restrict segs, size_t depth,
                          uint32_t ev_mask, uint32_t cookie) {
  size_t cur = 0;
  for (size_t i = 0; i <= depth; i++) {
    bool is_exact = (i == depth);
    uint32_t wid = r->watch_head[cur];
    for (size_t steps = 0; steps < 16 && wid != NIL; steps++) {
      WatchEntry w = r->watches[wid];
      if ((is_exact || w.recursive == 1) && (w.mask & ev_mask) != 0U) {
        r->delivered++;
        uint64_t tag = ((uint64_t)w.wd << 32) ^ ((uint64_t)ev_mask << 16) ^ (uint64_t)cookie ^ (uint64_t)i;
        r->event_hash = (r->event_hash ^ tag) * 0x100000001b3ULL;
      } else {
        r->filtered++;
      }
      wid = w.next;
    }
    if (i == depth) break;
    uint32_t nxt = r->children[cur * FANOUT + (segs[i] & (FANOUT - 1))];
    if (nxt == NIL) break;
    cur = nxt;
  }
}

static uint64_t run_inotify_round(InotifyRouter *restrict r, uint64_t seed) {
  inotify_reset(r);
  uint64_t rng = seed;
  uint8_t segs[8];
  for (size_t i = 0; i < 240; i++) {
    rng = splitmix64(rng);
    size_t depth = ((size_t)rng & 3U) + 1;
    for (size_t k = 0; k < depth; k++) segs[k] = (uint8_t)((rng >> (k * 4 + 8)) & 15ULL);
    uint32_t mask = ((uint32_t)(rng >> 28) & 63U) | 1U;
    uint8_t rec = (uint8_t)((rng >> 36) & 1ULL);
    inotify_add_watch(r, segs, depth, mask, rec);
  }
  uint32_t cookie = 1;
  for (size_t step = 0; step < 8000; step++) {
    rng = splitmix64(rng);
    size_t depth = ((size_t)rng & 3U) + 2;
    for (size_t k = 0; k < depth; k++) segs[k] = (uint8_t)((rng >> (k * 4 + 8)) & 15ULL);
    uint32_t ev = 1U << (uint32_t)((rng >> 32) & 5ULL);
    if (ev == IN_MOVED_FROM) {
      inotify_route(r, segs, depth, IN_MOVED_FROM, cookie);
      segs[depth - 1] = (uint8_t)((segs[depth - 1] + 3U) & 15U);
      inotify_route(r, segs, depth, IN_MOVED_TO, cookie);
      cookie++;
    } else {
      inotify_route(r, segs, depth, ev, (uint32_t)step & 255U);
    }
  }
  uint64_t rec_cnt = 0;
  for (size_t i = 0; i < r->watch_cnt; i++) {
    if (r->watches[i].recursive == 1) rec_cnt++;
  }
  return r->event_hash ^ r->delivered ^ (r->filtered << 20) ^ (rec_cnt << 40);
}

int main(void) {
  InotifyRouter *router = (InotifyRouter *)calloc(1, sizeof(InotifyRouter));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7840123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_inotify_round(router, 0x78400001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0394_inotify_watch_router checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(router);
  return 0;
}
