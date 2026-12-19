#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  N_FRAMES = 1024, N_DISK_PAGES = 16384, N_REQS = 262144,
  A1IN_MAX = 256, A1OUT_MAX = 512, Q_NONE = 0, Q_A1IN = 1, Q_AM = 2
};
static const uint32_t NONE_F = 0xffffffffU;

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

static void run_clock_sweep(const uint16_t *restrict req_page, const uint8_t *restrict req_write,
                            uint32_t *restrict page_to_frame, uint32_t *restrict frame_page,
                            uint8_t *restrict usage, uint8_t *restrict dirty,
                            uint64_t *restrict out_h, uint64_t *restrict out_f) {
  memset(page_to_frame, 0xff, N_DISK_PAGES * sizeof(uint32_t));
  memset(frame_page, 0xff, N_FRAMES * sizeof(uint32_t));
  memset(usage, 0, N_FRAMES);
  memset(dirty, 0, N_FRAMES);
  size_t hand = 0;
  uint64_t hits = 0, flushes = 0;
  for (size_t i = 0; i < N_REQS; i++) {
    size_t pg = req_page[i];
    uint8_t wr = req_write[i];
    uint32_t f0 = page_to_frame[pg];
    if (f0 != NONE_F) {
      if (usage[f0] < 3) usage[f0]++;
      if (wr) dirty[f0] = 1;
      hits++;
      continue;
    }
    size_t victim = 0;
    for (;;) {
      if (frame_page[hand] == NONE_F || usage[hand] == 0) {
        victim = hand;
        hand = (hand + 1) & (N_FRAMES - 1);
        break;
      }
      usage[hand]--;
      hand = (hand + 1) & (N_FRAMES - 1);
    }
    uint32_t old_pg = frame_page[victim];
    if (old_pg != NONE_F) {
      if (dirty[victim]) flushes++;
      page_to_frame[old_pg] = NONE_F;
    }
    frame_page[victim] = (uint32_t)pg;
    page_to_frame[pg] = (uint32_t)victim;
    usage[victim] = 1;
    dirty[victim] = wr;
  }
  *out_h = hits;
  *out_f = flushes;
}

typedef struct {
  uint32_t page_to_frame[N_DISK_PAGES];
  uint32_t frame_page[N_FRAMES], prev[N_FRAMES], next[N_FRAMES];
  uint8_t in_queue[N_FRAMES], in_ghost[N_DISK_PAGES];
  uint32_t ghost_ring[A1OUT_MAX];
  uint32_t a1in_head, a1in_tail, am_head, am_tail;
  size_t a1in_len, am_len, free_top, ghost_pos;
} TwoQPool;

static inline void push_a1in(TwoQPool *restrict q, uint32_t f) {
  q->in_queue[f] = Q_A1IN;
  q->prev[f] = NONE_F;
  q->next[f] = q->a1in_head;
  if (q->a1in_head != NONE_F) q->prev[q->a1in_head] = f; else q->a1in_tail = f;
  q->a1in_head = f;
  q->a1in_len++;
}

static inline uint32_t pop_a1in_tail(TwoQPool *restrict q) {
  uint32_t f = q->a1in_tail, p = q->prev[f];
  q->a1in_tail = p;
  if (p != NONE_F) q->next[p] = NONE_F; else q->a1in_head = NONE_F;
  q->a1in_len--;
  return f;
}

static inline void push_am_head(TwoQPool *restrict q, uint32_t f) {
  q->in_queue[f] = Q_AM;
  q->prev[f] = NONE_F;
  q->next[f] = q->am_head;
  if (q->am_head != NONE_F) q->prev[q->am_head] = f; else q->am_tail = f;
  q->am_head = f;
  q->am_len++;
}

static inline void unlink_am(TwoQPool *restrict q, uint32_t f) {
  uint32_t p = q->prev[f], n = q->next[f];
  if (p != NONE_F) q->next[p] = n; else q->am_head = n;
  if (n != NONE_F) q->prev[n] = p; else q->am_tail = p;
  q->am_len--;
}

static inline void record_ghost(TwoQPool *restrict q, uint32_t pg) {
  uint32_t old = q->ghost_ring[q->ghost_pos];
  if (old != NONE_F) q->in_ghost[old] = 0;
  q->ghost_ring[q->ghost_pos] = pg;
  q->in_ghost[pg] = 1;
  q->ghost_pos = (q->ghost_pos + 1) & (A1OUT_MAX - 1);
}

static void run_twoq(TwoQPool *restrict q, const uint16_t *restrict req_page,
                     uint64_t *restrict out_h, uint64_t *restrict out_p) {
  memset(q->page_to_frame, 0xff, sizeof(q->page_to_frame));
  memset(q->frame_page, 0xff, sizeof(q->frame_page));
  memset(q->in_queue, Q_NONE, sizeof(q->in_queue));
  memset(q->in_ghost, 0, sizeof(q->in_ghost));
  memset(q->ghost_ring, 0xff, sizeof(q->ghost_ring));
  q->a1in_head = q->a1in_tail = q->am_head = q->am_tail = NONE_F;
  q->a1in_len = q->am_len = q->free_top = q->ghost_pos = 0;

  uint64_t hits = 0, promos = 0;
  for (size_t i = 0; i < N_REQS; i++) {
    size_t pg = req_page[i];
    uint32_t f0 = q->page_to_frame[pg];
    if (f0 != NONE_F) {
      hits++;
      if (q->in_queue[f0] == Q_AM && q->am_head != f0) { unlink_am(q, f0); push_am_head(q, f0); }
      continue;
    }
    uint32_t frame;
    if (q->free_top < N_FRAMES) {
      frame = (uint32_t)(q->free_top++);
    } else if (q->a1in_len > A1IN_MAX || q->am_tail == NONE_F) {
      frame = pop_a1in_tail(q);
      uint32_t old_pg = q->frame_page[frame];
      q->page_to_frame[old_pg] = NONE_F;
      record_ghost(q, old_pg);
    } else {
      frame = q->am_tail;
      unlink_am(q, frame);
      uint32_t old_pg = q->frame_page[frame];
      q->page_to_frame[old_pg] = NONE_F;
    }
    q->frame_page[frame] = (uint32_t)pg;
    q->page_to_frame[pg] = frame;
    if (q->in_ghost[pg]) {
      q->in_ghost[pg] = 0;
      push_am_head(q, frame);
      promos++;
    } else {
      push_a1in(q, frame);
    }
  }
  *out_h = hits;
  *out_p = promos;
}

int main(void) {
  uint16_t *req_page = (uint16_t *)malloc(N_REQS * sizeof(uint16_t));
  uint8_t *req_write = (uint8_t *)malloc(N_REQS);

  uint64_t rng = 0x74b0ff0074b0ff01ULL;
  size_t scan_cursor = 4096;
  for (size_t i = 0; i < N_REQS; i++) {
    rng = splitmix64(rng);
    uint64_t mode = rng & 15ULL;
    uint64_t pg;
    if (mode < 9ULL) pg = (rng >> 4) % 768ULL;
    else if (mode < 13ULL) {
      pg = (uint64_t)scan_cursor;
      scan_cursor = 4096 + ((scan_cursor - 4096 + 1) & 8191);
    } else pg = (rng >> 4) & (N_DISK_PAGES - 1);
    req_page[i] = (uint16_t)pg;
    req_write[i] = (((rng >> 24) & 7ULL) == 0ULL) ? 1U : 0U;
  }

  uint32_t page_to_frame[N_DISK_PAGES], frame_page[N_FRAMES];
  uint8_t usage[N_FRAMES], dirty[N_FRAMES];
  TwoQPool *twoq = (TwoQPool *)malloc(sizeof(TwoQPool));

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 3; round++) {
    req_page[round * 1024] = (uint16_t)((req_page[round * 1024] + 1U) & (N_DISK_PAGES - 1));
    uint64_t ch = 0, cf = 0, qh = 0, qp = 0;
    run_clock_sweep(req_page, req_write, page_to_frame, frame_page, usage, dirty, &ch, &cf);
    run_twoq(twoq, req_page, &qh, &qp);
    checksum = (checksum ^ ch ^ (cf << 12) ^ (qh << 24) ^ (qp << 36)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0038_buffer_pool_clock_2q checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(twoq); free(req_page); free(req_write);
  return 0;
}
