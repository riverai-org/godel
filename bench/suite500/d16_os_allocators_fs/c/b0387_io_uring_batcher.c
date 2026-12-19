#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0387_io_uring_batcher`): Linux `io_uring` SQ/CQ ring batcher simulator. */

enum {
  SQ_CAP = 512,
  SQ_MASK = 511,
  CQ_CAP = 1024,
  CQ_MASK = 1023,
  STORAGE_WORDS = 16384,
  STORAGE_MASK = 16383,
  IOSQE_IO_DRAIN = 2,
  IOSQE_IO_LINK = 4,
  OP_NOP = 0,
  OP_READ_FIXED = 1,
  OP_WRITE_FIXED = 2,
  OP_FSYNC = 3,
  ROUNDS = 44
};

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
  uint8_t opcode;
  uint8_t flags;
  uint32_t off;
  uint16_t len;
  uint64_t user_data;
  uint64_t val;
} Sqe;

typedef struct {
  uint64_t user_data;
  int32_t res;
  uint32_t flags;
} Cqe;

typedef struct {
  Sqe sq[SQ_CAP];
  Cqe cq[CQ_CAP];
  uint64_t storage[STORAGE_WORDS];
  uint32_t sq_head;
  uint32_t sq_tail;
  uint32_t cq_head;
  uint32_t cq_tail;
  uint64_t submitted;
  uint64_t completed;
  uint64_t canceled;
  uint64_t drains;
} IoUringSim;

static void uring_reset(IoUringSim *restrict r, uint64_t seed) {
  r->sq_head = 0;
  r->sq_tail = 0;
  r->cq_head = 0;
  r->cq_tail = 0;
  r->submitted = 0;
  r->completed = 0;
  r->canceled = 0;
  r->drains = 0;
  for (size_t i = 0; i < STORAGE_WORDS; i++) r->storage[i] = seed ^ ((uint64_t)i * 0x9e3779b9ULL);
}

static inline bool uring_push_sqe(IoUringSim *restrict r, Sqe sqe) {
  if ((uint32_t)(r->sq_tail - r->sq_head) >= SQ_CAP) return false;
  r->sq[r->sq_tail & SQ_MASK] = sqe;
  r->sq_tail++;
  r->submitted++;
  return true;
}

static inline void uring_push_cqe(IoUringSim *restrict r, uint64_t user_data, int32_t res,
                                  uint32_t flags) {
  if ((uint32_t)(r->cq_tail - r->cq_head) >= CQ_CAP) return;
  r->cq[r->cq_tail & CQ_MASK] = (Cqe){user_data, res, flags};
  r->cq_tail++;
  r->completed++;
}

static void uring_submit_and_exec(IoUringSim *restrict r) {
  bool link_failed = false;
  while (r->sq_head != r->sq_tail) {
    Sqe sqe = r->sq[r->sq_head & SQ_MASK];
    r->sq_head++;
    bool is_linked = (sqe.flags & IOSQE_IO_LINK) != 0;
    if ((sqe.flags & IOSQE_IO_DRAIN) != 0) r->drains++;
    if (link_failed) {
      uring_push_cqe(r, sqe.user_data, -125, 0);
      r->canceled++;
      if (!is_linked) link_failed = false;
      continue;
    }
    int32_t res = 0;
    uint32_t cflags = 0;
    if (sqe.opcode == OP_READ_FIXED) {
      size_t base = sqe.off & STORAGE_MASK;
      size_t n = sqe.len;
      if (n == 0) {
        res = -22;
      } else {
        uint64_t acc = 0;
        for (size_t k = 0; k < n; k++) acc = (acc * 31ULL) ^ r->storage[(base + k) & STORAGE_MASK];
        res = (int32_t)n;
        cflags = (uint32_t)acc;
      }
    } else if (sqe.opcode == OP_WRITE_FIXED) {
      size_t base = sqe.off & STORAGE_MASK;
      size_t n = sqe.len;
      if ((sqe.off & 63U) == 63U) {
        res = -5;
      } else {
        for (size_t k = 0; k < n; k++) {
          r->storage[(base + k) & STORAGE_MASK] = sqe.val + (uint64_t)k * 17ULL;
        }
        res = (int32_t)n;
        cflags = (uint32_t)(sqe.val >> 32);
      }
    } else if (sqe.opcode == OP_FSYNC) {
      size_t base = sqe.off & STORAGE_MASK;
      uint64_t s = r->storage[base] ^ r->storage[(base + 1) & STORAGE_MASK];
      res = 0;
      cflags = (uint32_t)s;
    }
    uring_push_cqe(r, sqe.user_data, res, cflags);
    if (is_linked && res < 0) link_failed = true;
    else if (!is_linked) link_failed = false;
  }
}

static uint64_t uring_reap(IoUringSim *restrict r) {
  uint64_t acc = 0xcbf29ce484222325ULL;
  while (r->cq_head != r->cq_tail) {
    Cqe c = r->cq[r->cq_head & CQ_MASK];
    r->cq_head++;
    uint64_t tag = c.user_data ^ (uint64_t)(uint32_t)c.res ^ ((uint64_t)c.flags << 32);
    acc = (acc ^ tag) * 0x100000001b3ULL;
  }
  return acc;
}

static uint64_t run_uring_round(IoUringSim *restrict ring, uint64_t seed) {
  uring_reset(ring, seed);
  uint64_t rng = seed;
  uint64_t hash = 0x517cc1b727220a95ULL;
  uint64_t uid = 1;
  for (size_t b = 0; b < 256; b++) {
    for (size_t j = 0; j < 64; j++) {
      rng = splitmix64(rng);
      uint64_t kind = rng & 7ULL;
      uint8_t op = (kind < 3ULL) ? OP_READ_FIXED
                 : (kind < 6ULL) ? OP_WRITE_FIXED
                 : (kind == 6ULL) ? OP_FSYNC
                                  : OP_NOP;
      uint8_t fl = ((j & 7U) == 3U) ? IOSQE_IO_LINK : (((j & 15U) == 15U) ? IOSQE_IO_DRAIN : 0);
      uint32_t off = (uint32_t)(rng >> 8) & STORAGE_MASK;
      uint16_t len = (uint16_t)(((uint16_t)(rng >> 24) & 15U) + 4U);
      (void)uring_push_sqe(ring, (Sqe){op, fl, off, len, uid++, rng});
    }
    uring_submit_and_exec(ring);
    hash = (hash ^ uring_reap(ring)) * 0x100000001b3ULL;
  }
  uint64_t store_fold = 0;
  for (size_t i = 0; i < 1024; i++) store_fold ^= ring->storage[i];
  return hash ^ store_fold ^ (ring->completed << 16) ^ (ring->canceled << 32) ^ (ring->drains << 48);
}

int main(void) {
  IoUringSim *ring = (IoUringSim *)calloc(1, sizeof(IoUringSim));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7740123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_uring_round(ring, 0x77400001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0387_io_uring_batcher checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(ring);
  return 0;
}
