#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_TXNS = 512, N_RES = 256, MAX_REQ_NODES = 65536, MODE_S = 0, MODE_X = 1 };
static const uint32_t NONE_N = 0xffffffffU;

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
  uint32_t res_head[N_RES], res_tail[N_RES];
  uint16_t *req_txn, *req_res;
  uint8_t *req_mode, *req_granted;
  uint32_t *req_next, *req_txn_next;
  uint32_t txn_head[N_TXNS];
  uint16_t waiting_on[N_TXNS], dfs_stack[N_TXNS];
  uint32_t dfs_edge[N_TXNS];
  uint8_t is_waiting[N_TXNS], color[N_TXNS];
  size_t alloc_top;
  uint64_t grants, waits, deadlocks;
} LockMgr;

static void lm_reset(LockMgr *restrict lm) {
  memset(lm->res_head, 0xff, sizeof(lm->res_head));
  memset(lm->res_tail, 0xff, sizeof(lm->res_tail));
  memset(lm->txn_head, 0xff, sizeof(lm->txn_head));
  memset(lm->is_waiting, 0, sizeof(lm->is_waiting));
  lm->alloc_top = 0;
  lm->grants = lm->waits = lm->deadlocks = 0;
}

static bool lm_can_grant(const LockMgr *restrict lm, size_t res, uint16_t txn, uint8_t mode) {
  uint32_t cur = lm->res_head[res];
  for (size_t step = 0; step < 128 && cur != NONE_N; step++) {
    if (!lm->req_granted[cur]) return false;
    if (lm->req_txn[cur] != txn && (mode == MODE_X || lm->req_mode[cur] == MODE_X)) return false;
    cur = lm->req_next[cur];
  }
  return cur == NONE_N;
}

static void lm_acquire(LockMgr *restrict lm, size_t txn, size_t res, uint8_t mode) {
  if (lm->is_waiting[txn] || lm->alloc_top >= MAX_REQ_NODES) return;
  uint32_t cur = lm->res_head[res];
  for (size_t step = 0; step < 128 && cur != NONE_N; step++) {
    if (lm->req_txn[cur] == (uint16_t)txn && lm->req_granted[cur]) {
      if (lm->req_mode[cur] == MODE_X || mode == MODE_S) { lm->grants++; return; }
    }
    cur = lm->req_next[cur];
  }
  uint8_t granted = lm_can_grant(lm, res, (uint16_t)txn, mode) ? 1U : 0U;
  size_t id = lm->alloc_top++;
  lm->req_txn[id] = (uint16_t)txn;
  lm->req_res[id] = (uint16_t)res;
  lm->req_mode[id] = mode;
  lm->req_granted[id] = granted;
  lm->req_next[id] = NONE_N;
  uint32_t id32 = (uint32_t)id;
  if (lm->res_tail[res] == NONE_N) { lm->res_head[res] = lm->res_tail[res] = id32; }
  else { lm->req_next[lm->res_tail[res]] = id32; lm->res_tail[res] = id32; }
  lm->req_txn_next[id] = lm->txn_head[txn];
  lm->txn_head[txn] = id32;
  if (granted) lm->grants++;
  else { lm->is_waiting[txn] = 1; lm->waiting_on[txn] = (uint16_t)res; lm->waits++; }
}

static void lm_release_txn(LockMgr *restrict lm, size_t txn) {
  lm->is_waiting[txn] = 0;
  uint32_t tn = lm->txn_head[txn];
  lm->txn_head[txn] = NONE_N;
  for (size_t step = 0; step < 128 && tn != NONE_N; step++) {
    size_t res = lm->req_res[tn];
    uint32_t prev = NONE_N, cur = lm->res_head[res];
    for (size_t q = 0; q < 128 && cur != NONE_N; q++) {
      uint32_t nxt = lm->req_next[cur];
      if (lm->req_txn[cur] == (uint16_t)txn) {
        if (prev == NONE_N) lm->res_head[res] = nxt; else lm->req_next[prev] = nxt;
        if (nxt == NONE_N) lm->res_tail[res] = prev;
      } else prev = cur;
      cur = nxt;
    }
    uint32_t w = lm->res_head[res];
    bool has_x = false, has_s = false;
    for (size_t q = 0; q < 128 && w != NONE_N; q++) {
      if (lm->req_granted[w]) {
        if (lm->req_mode[w] == MODE_X) has_x = true; else has_s = true;
      } else if ((lm->req_mode[w] == MODE_S && !has_x) || (!has_x && !has_s)) {
        lm->req_granted[w] = 1;
        lm->is_waiting[lm->req_txn[w]] = 0;
        lm->grants++;
        if (lm->req_mode[w] == MODE_X) has_x = true; else has_s = true;
      } else break;
      w = lm->req_next[w];
    }
    tn = lm->req_txn_next[tn];
  }
}

static size_t lm_detect_deadlock(LockMgr *restrict lm) {
  memset(lm->color, 0, sizeof(lm->color));
  for (size_t start = 0; start < N_TXNS; start++) {
    if (!lm->is_waiting[start] || lm->color[start] != 0) continue;
    size_t sp = 1;
    lm->color[start] = 1;
    lm->dfs_stack[0] = (uint16_t)start;
    lm->dfs_edge[0] = lm->res_head[lm->waiting_on[start]];
    while (sp > 0) {
      size_t top = sp - 1;
      size_t u = lm->dfs_stack[top];
      uint32_t edge = lm->dfs_edge[top];
      bool advanced = false;
      for (size_t e = 0; e < 128 && edge != NONE_N; e++) {
        uint32_t nxt_e = lm->req_next[edge];
        if (!lm->req_granted[edge]) { edge = NONE_N; break; }
        size_t v = lm->req_txn[edge];
        edge = nxt_e;
        if (v == u) continue;
        if (lm->color[v] == 1) { lm->deadlocks++; return u > v ? u : v; }
        if (lm->color[v] == 0 && lm->is_waiting[v]) {
          lm->dfs_edge[top] = edge;
          lm->color[v] = 1;
          lm->dfs_stack[sp] = (uint16_t)v;
          lm->dfs_edge[sp] = lm->res_head[lm->waiting_on[v]];
          sp++;
          advanced = true;
          break;
        }
      }
      if (!advanced) { lm->color[u] = 2; sp--; }
    }
  }
  return N_TXNS;
}

int main(void) {
  const size_t n_ops = 16384;
  uint16_t *op_txn = (uint16_t *)malloc(n_ops * sizeof(uint16_t));
  uint16_t *op_res = (uint16_t *)malloc(n_ops * sizeof(uint16_t));
  uint8_t *op_mode = (uint8_t *)malloc(n_ops);

  uint64_t rng = 0x75dead10c0750001ULL;
  for (size_t i = 0; i < n_ops; i++) {
    rng = splitmix64(rng);
    op_txn[i] = (uint16_t)(rng & (N_TXNS - 1));
    op_res[i] = (uint16_t)((rng >> 12) & (N_RES - 1));
    uint64_t r = (rng >> 24) & 15ULL;
    op_mode[i] = (r < 6ULL) ? 0U : (r < 13ULL ? 1U : 2U);
  }

  LockMgr *lm = (LockMgr *)calloc(1, sizeof(LockMgr));
  lm->req_txn = (uint16_t *)malloc(MAX_REQ_NODES * sizeof(uint16_t));
  lm->req_res = (uint16_t *)malloc(MAX_REQ_NODES * sizeof(uint16_t));
  lm->req_mode = (uint8_t *)malloc(MAX_REQ_NODES);
  lm->req_granted = (uint8_t *)malloc(MAX_REQ_NODES);
  lm->req_next = (uint32_t *)malloc(MAX_REQ_NODES * sizeof(uint32_t));
  lm->req_txn_next = (uint32_t *)malloc(MAX_REQ_NODES * sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 10; round++) {
    lm_reset(lm);
    size_t tweak = (round * 13) & (N_RES - 1);
    uint64_t victims_sum = 0;
    for (size_t i = 0; i < n_ops; i++) {
      size_t t = op_txn[i];
      size_t r = ((size_t)op_res[i] ^ tweak) & (N_RES - 1);
      uint8_t m = op_mode[i];
      if (m == 2) lm_release_txn(lm, t);
      else lm_acquire(lm, t, r, m);
      if ((i & 63) == 63) {
        for (size_t res_i = 0; res_i < 4; res_i++) {
          size_t vic = lm_detect_deadlock(lm);
          if (vic == N_TXNS) break;
          victims_sum += (uint64_t)vic + 1ULL;
          lm_release_txn(lm, vic);
        }
      }
    }
    checksum = (checksum ^ lm->grants ^ (lm->waits << 13) ^ (lm->deadlocks << 26) ^ victims_sum) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0039_lock_deadlock_wfg checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(lm->req_txn); free(lm->req_res); free(lm->req_mode); free(lm->req_granted);
  free(lm->req_next); free(lm->req_txn_next); free(lm);
  free(op_txn); free(op_res); free(op_mode);
  return 0;
}
