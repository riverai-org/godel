#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { HT_CAP = 32768, HT_MASK = 32767, VLOG_CAP = 131072, VLOG_MASK = 131071, N_OPS = 131072 };
static const uint64_t EMPTY_K = 0xffffffffffffffffULL;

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

static inline size_t idx_hash(uint64_t k) {
  return (size_t)((k * 0x9e3779b97f4a7c15ULL) >> 49) & HT_MASK;
}

typedef struct { uint64_t key, vlog_seq; uint16_t vlen; } IdxSlot;
typedef struct { uint64_t key, seq, payload_hash; uint16_t vlen; } VLogRec;

typedef struct {
  IdxSlot *index;
  VLogRec *vlog;
  uint64_t head_seq, tail_seq, gc_copied, gc_dropped;
} WiscKey;

static void wk_reset(WiscKey *restrict wk) {
  for (size_t i = 0; i < HT_CAP; i++) wk->index[i] = (IdxSlot){EMPTY_K, 0, 0};
  wk->head_seq = wk->tail_seq = wk->gc_copied = wk->gc_dropped = 0;
}

static inline void index_set(WiscKey *restrict wk, uint64_t k, uint64_t seq, uint16_t vlen) {
  size_t slot = idx_hash(k);
  for (;;) {
    uint64_t sk = wk->index[slot].key;
    if (sk == k || sk == EMPTY_K) { wk->index[slot] = (IdxSlot){k, seq, vlen}; return; }
    slot = (slot + 1) & HT_MASK;
  }
}

static inline bool index_find(const WiscKey *restrict wk, uint64_t k, uint64_t *out_seq) {
  size_t slot = idx_hash(k);
  for (;;) {
    uint64_t sk = wk->index[slot].key;
    if (sk == EMPTY_K) return false;
    if (sk == k) { *out_seq = wk->index[slot].vlog_seq; return true; }
    slot = (slot + 1) & HT_MASK;
  }
}

static void wk_run_gc(WiscKey *restrict wk, size_t batch) {
  for (size_t i = 0; i < batch && wk->tail_seq < wk->head_seq; i++) {
    uint64_t tseq = wk->tail_seq++;
    VLogRec rec = wk->vlog[(size_t)tseq & VLOG_MASK];
    uint64_t live_seq = 0;
    if (index_find(wk, rec.key, &live_seq) && live_seq == rec.seq) {
      uint64_t nseq = wk->head_seq++;
      wk->vlog[(size_t)nseq & VLOG_MASK] = (VLogRec){rec.key, nseq, rec.payload_hash, rec.vlen};
      index_set(wk, rec.key, nseq, rec.vlen);
      wk->gc_copied++;
    } else {
      wk->gc_dropped++;
    }
  }
}

static inline void wk_put(WiscKey *restrict wk, uint64_t k, uint64_t ph, uint16_t vlen) {
  if ((wk->head_seq - wk->tail_seq) >= (uint64_t)(VLOG_CAP - 4096)) wk_run_gc(wk, 8192);
  uint64_t seq = wk->head_seq++;
  wk->vlog[(size_t)seq & VLOG_MASK] = (VLogRec){k, seq, ph, vlen};
  index_set(wk, k, seq, vlen);
}

static inline uint64_t wk_get(const WiscKey *restrict wk, uint64_t k) {
  uint64_t seq = 0;
  if (!index_find(wk, k, &seq) || seq < wk->tail_seq) return 0;
  VLogRec rec = wk->vlog[(size_t)seq & VLOG_MASK];
  return (rec.key == k) ? (rec.payload_hash ^ (uint64_t)rec.vlen) : 0ULL;
}

int main(void) {
  uint64_t *op_k = (uint64_t *)malloc(N_OPS * sizeof(uint64_t));
  uint64_t *op_v = (uint64_t *)malloc(N_OPS * sizeof(uint64_t));
  uint16_t *op_len = (uint16_t *)malloc(N_OPS * sizeof(uint16_t));

  uint64_t rng = 0x85a15c0085a15c01ULL;
  for (size_t i = 0; i < N_OPS; i++) {
    rng = splitmix64(rng); op_k[i] = (rng & 16383ULL) * 0x9e3779b9ULL;
    rng = splitmix64(rng); op_v[i] = rng;
    op_len[i] = (uint16_t)(64ULL + ((rng >> 48) & 1023ULL));
  }

  WiscKey wk = {
    .index = (IdxSlot *)malloc(HT_CAP * sizeof(IdxSlot)),
    .vlog = (VLogRec *)malloc(VLOG_CAP * sizeof(VLogRec)),
  };

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 10; round++) {
    wk_reset(&wk);
    uint64_t delta = (uint64_t)round * 71ULL;
    uint64_t get_acc = 0;
    for (size_t i = 0; i < N_OPS; i++) {
      wk_put(&wk, op_k[i], op_v[i] ^ delta, op_len[i]);
      if (i & 1) get_acc = (get_acc * 31ULL) ^ wk_get(&wk, op_k[(i * 7) & (N_OPS - 1)]);
    }
    wk_run_gc(&wk, 16384);
    checksum = (checksum ^ get_acc ^ wk.gc_copied ^ (wk.gc_dropped << 16)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0046_wisckey_vlog_gc checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(wk.index); free(wk.vlog); free(op_k); free(op_v); free(op_len);
  return 0;
}
