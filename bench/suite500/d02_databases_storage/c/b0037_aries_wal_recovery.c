#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  N_LOG = 65536, N_PAGES = 4096, N_TXNS = 2048,
  REC_UPDATE = 1, REC_COMMIT = 2, REC_ABORT = 3, REC_CLR = 4, REC_END = 5,
  TT_NONE = 0, TT_ACTIVE = 1, TT_COMMIT = 2
};
static const uint32_t NONE_LSN = 0xffffffffU;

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
  uint32_t lsn, prev_lsn, undo_next;
  uint16_t txn_id, page_id;
  uint8_t kind;
  uint64_t delta;
} LogRec;

static inline void sift_down_max(uint32_t *restrict heap, size_t hlen, size_t i) {
  for (;;) {
    size_t l = (i << 1) + 1;
    if (l >= hlen) break;
    size_t best = l, r = l + 1;
    if (r < hlen && heap[r] > heap[l]) best = r;
    if (heap[best] > heap[i]) {
      uint32_t tmp = heap[i]; heap[i] = heap[best]; heap[best] = tmp; i = best;
    } else break;
  }
}

static inline void sift_up_max(uint32_t *restrict heap, size_t i) {
  while (i > 0) {
    size_t p = (i - 1) >> 1;
    if (heap[i] > heap[p]) {
      uint32_t tmp = heap[p]; heap[p] = heap[i]; heap[i] = tmp; i = p;
    } else break;
  }
}

static void run_aries(const LogRec *restrict log, size_t ckpt_lsn,
                      uint32_t *restrict page_lsn, uint64_t *restrict page_val,
                      uint32_t *restrict dpt_rec_lsn, uint8_t *restrict tt_status,
                      uint32_t *restrict tt_last, uint32_t *restrict undo_heap,
                      uint64_t *restrict out_r, uint64_t *restrict out_u, uint64_t *restrict out_p) {
  memset(dpt_rec_lsn, 0xff, N_PAGES * sizeof(uint32_t));
  memset(tt_status, TT_NONE, N_TXNS);
  memset(tt_last, 0xff, N_TXNS * sizeof(uint32_t));

  for (size_t i = ckpt_lsn; i < N_LOG; i++) {
    LogRec rec = log[i];
    size_t tid = rec.txn_id;
    if (rec.kind == REC_END) {
      tt_status[tid] = TT_NONE;
      tt_last[tid] = NONE_LSN;
    } else {
      tt_last[tid] = rec.lsn;
      if (rec.kind == REC_COMMIT) tt_status[tid] = TT_COMMIT;
      else if (tt_status[tid] == TT_NONE) tt_status[tid] = TT_ACTIVE;
      if (rec.kind == REC_UPDATE || rec.kind == REC_CLR) {
        size_t pid = rec.page_id;
        if (dpt_rec_lsn[pid] == NONE_LSN) dpt_rec_lsn[pid] = rec.lsn;
      }
    }
  }

  uint32_t min_rec = NONE_LSN;
  for (size_t p = 0; p < N_PAGES; p++) if (dpt_rec_lsn[p] < min_rec) min_rec = dpt_rec_lsn[p];

  uint64_t redo_applied = 0;
  if (min_rec != NONE_LSN) {
    for (size_t i = min_rec; i < N_LOG; i++) {
      LogRec rec = log[i];
      if (rec.kind == REC_UPDATE || rec.kind == REC_CLR) {
        size_t pid = rec.page_id;
        uint32_t dpt_l = dpt_rec_lsn[pid];
        if (dpt_l != NONE_LSN && rec.lsn >= dpt_l && page_lsn[pid] < rec.lsn) {
          page_val[pid] += rec.delta;
          page_lsn[pid] = rec.lsn;
          redo_applied++;
        }
      }
    }
  }

  size_t hlen = 0;
  for (size_t t = 0; t < N_TXNS; t++) {
    if (tt_status[t] == TT_ACTIVE && tt_last[t] != NONE_LSN) {
      undo_heap[hlen] = tt_last[t];
      sift_up_max(undo_heap, hlen++);
    }
  }

  uint32_t clr_lsn = N_LOG;
  uint64_t undo_cnt = 0;
  while (hlen > 0) {
    uint32_t lsn = undo_heap[0];
    hlen--;
    if (hlen > 0) { undo_heap[0] = undo_heap[hlen]; sift_down_max(undo_heap, hlen, 0); }
    LogRec rec = log[lsn];
    uint32_t nxt = NONE_LSN;
    if (rec.kind == REC_UPDATE) {
      size_t pid = rec.page_id;
      page_val[pid] -= rec.delta;
      page_lsn[pid] = clr_lsn++;
      undo_cnt++;
      nxt = rec.prev_lsn;
    } else if (rec.kind == REC_CLR) {
      nxt = rec.undo_next;
    } else {
      nxt = rec.prev_lsn;
    }
    if (nxt != NONE_LSN) { undo_heap[hlen] = nxt; sift_up_max(undo_heap, hlen++); }
  }

  uint64_t psum = 0;
  for (size_t p = 0; p < N_PAGES; p++) psum += page_val[p] ^ ((uint64_t)page_lsn[p] * 31ULL);
  *out_r = redo_applied; *out_u = undo_cnt; *out_p = psum;
}

int main(void) {
  LogRec *log = (LogRec *)malloc(N_LOG * sizeof(LogRec));
  uint32_t last_lsn[N_TXNS];
  uint8_t closed[N_TXNS];
  memset(last_lsn, 0xff, sizeof(last_lsn));
  memset(closed, 0, sizeof(closed));

  uint64_t rng = 0x72a41e5072a41e01ULL;
  for (size_t i = 0; i < N_LOG; i++) {
    rng = splitmix64(rng);
    size_t tid = (size_t)(rng & (N_TXNS - 1));
    uint32_t prev = last_lsn[tid];
    if (closed[tid]) {
      closed[tid] = 0;
      uint16_t pid = (uint16_t)((rng >> 12) & (N_PAGES - 1));
      rng = splitmix64(rng);
      log[i] = (LogRec){(uint32_t)i, NONE_LSN, NONE_LSN, (uint16_t)tid, pid, REC_UPDATE, rng};
      last_lsn[tid] = (uint32_t)i;
    } else if (prev != NONE_LSN && ((rng >> 28) & 15ULL) == 0ULL) {
      log[i] = (LogRec){(uint32_t)i, prev, NONE_LSN, (uint16_t)tid, 0, REC_COMMIT, 0};
      last_lsn[tid] = (uint32_t)i;
      closed[tid] = 1;
    } else if (prev != NONE_LSN && ((rng >> 28) & 31ULL) == 1ULL) {
      log[i] = (LogRec){(uint32_t)i, prev, NONE_LSN, (uint16_t)tid, 0, REC_ABORT, 0};
      last_lsn[tid] = (uint32_t)i;
    } else {
      uint16_t pid = (uint16_t)((rng >> 12) & (N_PAGES - 1));
      rng = splitmix64(rng);
      log[i] = (LogRec){(uint32_t)i, prev, NONE_LSN, (uint16_t)tid, pid, REC_UPDATE, rng};
      last_lsn[tid] = (uint32_t)i;
    }
  }

  uint32_t page_lsn[N_PAGES], dpt_rec_lsn[N_PAGES], tt_last[N_TXNS], undo_heap[N_TXNS * 2];
  uint64_t page_val[N_PAGES];
  uint8_t tt_status[N_TXNS];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 16; round++) {
    size_t ckpt = (round * 1024) & 16383;
    for (size_t p = 0; p < N_PAGES; p++) {
      page_lsn[p] = ((p & 3) == 0) ? (uint32_t)(ckpt + 5000) : 0U;
      page_val[p] = ((uint64_t)p * 0x9e3779b9ULL) ^ (uint64_t)round;
    }
    uint64_t redos = 0, undos = 0, psum = 0;
    run_aries(log, ckpt, page_lsn, page_val, dpt_rec_lsn, tt_status, tt_last, undo_heap,
              &redos, &undos, &psum);
    checksum = (checksum ^ redos ^ (undos << 17) ^ psum) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0037_aries_wal_recovery checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(log);
  return 0;
}
