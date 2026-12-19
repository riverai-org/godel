#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0385_rcu_grace_period`): Hierarchical RCU grace-period epoch tracker. */

enum {
  N_CPUS = 64,
  N_LEAVES = 8,
  MAX_CBS = 4096,
  OPS_PER_ROUND = 24000,
  ROUNDS = 70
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
  uint64_t target_gp;
  uint64_t payload;
  uint32_t next;
} RcuCb;

typedef struct {
  uint64_t gp_seq;
  bool gp_active;
  uint8_t root_qsmask;
  uint8_t leaf_qsmask[N_LEAVES];
  uint16_t cpu_in_reader[N_CPUS];
  RcuCb cbs[MAX_CBS];
  uint32_t free_stack[MAX_CBS];
  size_t free_top;
  uint32_t wait_head;
  uint32_t wait_tail;
  uint32_t nxt_head;
  uint32_t nxt_tail;
  uint64_t gp_completed;
  uint64_t cbs_reclaimed;
  uint64_t reclaim_hash;
} TreeRcu;

static void rcu_reset(TreeRcu *restrict r) {
  r->gp_seq = 1;
  r->gp_active = false;
  r->root_qsmask = 0;
  for (size_t i = 0; i < N_LEAVES; i++) r->leaf_qsmask[i] = 0;
  for (size_t i = 0; i < N_CPUS; i++) r->cpu_in_reader[i] = 0;
  r->free_top = MAX_CBS;
  for (size_t i = 0; i < MAX_CBS; i++) r->free_stack[i] = (uint32_t)(MAX_CBS - 1 - i);
  r->wait_head = NIL;
  r->wait_tail = NIL;
  r->nxt_head = NIL;
  r->nxt_tail = NIL;
  r->gp_completed = 0;
  r->cbs_reclaimed = 0;
  r->reclaim_hash = 0xcbf29ce484222325ULL;
}

static void rcu_start_gp(TreeRcu *restrict r) {
  if (r->gp_active || r->nxt_head == NIL) return;
  r->gp_seq++;
  r->gp_active = true;
  r->root_qsmask = 0xff;
  for (size_t l = 0; l < N_LEAVES; l++) r->leaf_qsmask[l] = 0xff;
  r->wait_head = r->nxt_head;
  r->wait_tail = r->nxt_tail;
  r->nxt_head = NIL;
  r->nxt_tail = NIL;
  uint32_t cur = r->wait_head;
  while (cur != NIL) {
    r->cbs[cur].target_gp = r->gp_seq;
    cur = r->cbs[cur].next;
  }
}

static void rcu_invoke_done(TreeRcu *restrict r) {
  uint32_t cur = r->wait_head;
  r->wait_head = NIL;
  r->wait_tail = NIL;
  while (cur != NIL) {
    uint32_t nxt = r->cbs[cur].next;
    r->reclaim_hash = (r->reclaim_hash ^ (r->cbs[cur].payload + r->cbs[cur].target_gp)) * 0x100000001b3ULL;
    r->cbs_reclaimed++;
    r->free_stack[r->free_top++] = cur;
    cur = nxt;
  }
}

static void rcu_report_qs(TreeRcu *restrict r, size_t cpu) {
  if (!r->gp_active || r->cpu_in_reader[cpu] > 0) return;
  size_t leaf = cpu >> 3;
  uint8_t bit = (uint8_t)(1U << (cpu & 7U));
  if ((r->leaf_qsmask[leaf] & bit) == 0U) return;
  r->leaf_qsmask[leaf] = (uint8_t)(r->leaf_qsmask[leaf] & (uint8_t)(~bit));
  if (r->leaf_qsmask[leaf] == 0U) {
    r->root_qsmask = (uint8_t)(r->root_qsmask & (uint8_t)(~(1U << leaf)));
    if (r->root_qsmask == 0U) {
      r->gp_active = false;
      r->gp_completed++;
      rcu_invoke_done(r);
      if (r->nxt_head != NIL) rcu_start_gp(r);
    }
  }
}

static void rcu_enqueue_cb(TreeRcu *restrict r, uint64_t payload) {
  if (r->free_top == 0) return;
  uint32_t id = r->free_stack[--r->free_top];
  r->cbs[id] = (RcuCb){0ULL, payload, NIL};
  if (r->nxt_tail == NIL) {
    r->nxt_head = id;
    r->nxt_tail = id;
  } else {
    r->cbs[r->nxt_tail].next = id;
    r->nxt_tail = id;
  }
  if (!r->gp_active) rcu_start_gp(r);
}

static uint64_t run_rcu_round(TreeRcu *restrict rcu, uint64_t seed) {
  rcu_reset(rcu);
  uint64_t rng = seed;
  for (size_t step = 0; step < OPS_PER_ROUND; step++) {
    rng = splitmix64(rng);
    size_t cpu = (size_t)rng & (N_CPUS - 1);
    uint64_t kind = (rng >> 8) & 7ULL;
    if (kind == 0ULL) {
      if (rcu->cpu_in_reader[cpu] < 16) rcu->cpu_in_reader[cpu]++;
    } else if (kind == 1ULL) {
      if (rcu->cpu_in_reader[cpu] > 0) {
        rcu->cpu_in_reader[cpu]--;
        if (rcu->cpu_in_reader[cpu] == 0) rcu_report_qs(rcu, cpu);
      }
    } else if (kind == 2ULL || kind == 3ULL) {
      rcu_enqueue_cb(rcu, rng ^ (uint64_t)step);
    } else {
      rcu_report_qs(rcu, cpu);
    }
    if ((step & 255U) == 255U) {
      for (size_t c = 0; c < N_CPUS; c++) {
        if (rcu->cpu_in_reader[c] > 0) rcu->cpu_in_reader[c] = 0;
        rcu_report_qs(rcu, c);
      }
    }
  }
  for (size_t c = 0; c < N_CPUS; c++) {
    rcu->cpu_in_reader[c] = 0;
    rcu_report_qs(rcu, c);
  }
  uint64_t readers_left = 0;
  for (size_t c = 0; c < N_CPUS; c++) {
    if (rcu->cpu_in_reader[c] > 0) readers_left++;
  }
  return rcu->reclaim_hash ^ rcu->gp_completed ^ (rcu->cbs_reclaimed << 16) ^
         (rcu->gp_seq << 36) ^ readers_left;
}

int main(void) {
  TreeRcu *rcu = (TreeRcu *)calloc(1, sizeof(TreeRcu));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7711223344556677ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_rcu_round(rcu, 0x77100001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0385_rcu_grace_period checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(rcu);
  return 0;
}
