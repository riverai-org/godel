#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_ACCEPTORS = 7, QUORUM = 4, N_PROPOSERS = 3, N_SLOTS = 1024 };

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

static inline uint32_t make_ballot(uint32_t round, size_t prop) {
  return (round << 4) | (uint32_t)prop;
}

typedef struct {
  uint32_t promised[N_ACCEPTORS * N_SLOTS];
  uint32_t acc_bal[N_ACCEPTORS * N_SLOTS];
  uint64_t acc_val[N_ACCEPTORS * N_SLOTS];
  uint8_t chosen[N_SLOTS];
  uint64_t chosen_val[N_SLOTS];
  uint32_t prop_round[N_PROPOSERS];
  uint32_t prop_prepared_bal[N_PROPOSERS];
  uint32_t alive_mask;
  uint64_t p1_ok;
  uint64_t p1_fail;
  uint64_t p2_ok;
  uint64_t p2_fail;
} MultiPaxosCluster;

static void pax_reset(MultiPaxosCluster *restrict p) {
  memset(p->promised, 0, sizeof(p->promised));
  memset(p->acc_bal, 0, sizeof(p->acc_bal));
  memset(p->acc_val, 0, sizeof(p->acc_val));
  memset(p->chosen, 0, sizeof(p->chosen));
  memset(p->chosen_val, 0, sizeof(p->chosen_val));
  for (size_t i = 0; i < N_PROPOSERS; i++) {
    p->prop_round[i] = 1;
    p->prop_prepared_bal[i] = 0;
  }
  p->alive_mask = 0x7fU;
}

static bool run_phase1(MultiPaxosCluster *restrict p, size_t prop, size_t slot,
                       uint64_t proposed_val, uint64_t *restrict out_val, uint32_t *restrict out_bal) {
  uint32_t bal = make_ballot(p->prop_round[prop], prop);
  size_t promises = 0;
  uint32_t highest_ab = 0;
  uint64_t adopted_val = proposed_val;
  uint32_t max_nack_bal = bal;
  for (size_t a = 0; a < N_ACCEPTORS; a++) {
    if (((p->alive_mask >> a) & 1U) == 0U) continue;
    size_t idx = a * N_SLOTS + slot;
    if (bal > p->promised[idx]) {
      p->promised[idx] = bal;
      promises++;
      if (p->acc_bal[idx] > highest_ab) {
        highest_ab = p->acc_bal[idx];
        adopted_val = p->acc_val[idx];
      }
    } else if (p->promised[idx] > max_nack_bal) {
      max_nack_bal = p->promised[idx];
    }
  }
  *out_val = adopted_val;
  *out_bal = bal;
  if (promises >= QUORUM) {
    p->prop_prepared_bal[prop] = bal;
    p->p1_ok++;
    return true;
  }
  p->prop_round[prop] = (max_nack_bal >> 4) + 1U;
  p->p1_fail++;
  return false;
}

static bool run_phase2(MultiPaxosCluster *restrict p, size_t prop, size_t slot,
                       uint32_t bal, uint64_t val) {
  size_t accepts = 0;
  uint32_t max_nack_bal = bal;
  for (size_t a = 0; a < N_ACCEPTORS; a++) {
    if (((p->alive_mask >> a) & 1U) == 0U) continue;
    size_t idx = a * N_SLOTS + slot;
    if (bal >= p->promised[idx]) {
      p->promised[idx] = bal;
      p->acc_bal[idx] = bal;
      p->acc_val[idx] = val;
      accepts++;
    } else if (p->promised[idx] > max_nack_bal) {
      max_nack_bal = p->promised[idx];
    }
  }
  if (accepts >= QUORUM) {
    p->chosen[slot] = 1;
    p->chosen_val[slot] = val;
    p->p2_ok++;
    return true;
  }
  p->prop_round[prop] = (max_nack_bal >> 4) + 1U;
  p->prop_prepared_bal[prop] = 0;
  p->p2_fail++;
  return false;
}

int main(void) {
  MultiPaxosCluster *pax = (MultiPaxosCluster *)calloc(1, sizeof(MultiPaxosCluster));
  uint64_t rng = 0x71100711beef1234ULL;

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t epoch = 0; epoch < 576; epoch++) {
    pax_reset(pax);
    size_t leader = epoch % N_PROPOSERS;
    for (size_t slot = 0; slot < N_SLOTS; slot++) {
      if ((slot & 31) == 15) {
        rng = splitmix64(rng);
        uint32_t d1 = (uint32_t)((rng & 7ULL) % N_ACCEPTORS);
        uint32_t d2 = (uint32_t)(((rng >> 4) & 7ULL) % N_ACCEPTORS);
        pax->alive_mask = 0x7fU & ~(1U << d1) & ~(1U << d2);
      } else if ((slot & 31) == 24) {
        pax->alive_mask = 0x7fU;
      }
      if ((slot & 15) == 0) {
        leader = (leader + 1) % N_PROPOSERS;
        pax->prop_round[leader]++;
      }

      for (size_t attempts = 0; !pax->chosen[slot] && attempts < 8; attempts++) {
        rng = splitmix64(rng);
        size_t prop = ((attempts & 1) == 0) ? leader : ((leader + 1) % N_PROPOSERS);
        uint64_t val = rng ^ ((uint64_t)slot << 16);
        if (prop == leader && pax->prop_prepared_bal[prop] != 0 && attempts == 0) {
          if (run_phase2(pax, prop, slot, pax->prop_prepared_bal[prop], val)) break;
        }
        uint64_t adopted = 0;
        uint32_t bal = 0;
        if (run_phase1(pax, prop, slot, val, &adopted, &bal)) {
          (void)run_phase2(pax, prop, slot, bal, adopted);
        }
      }
      checksum = (checksum ^ pax->chosen_val[slot] ^ ((uint64_t)slot << 8)) * 0x100000001b3ULL;
    }
  }
  uint64_t chosen_cnt = 0;
  for (size_t s = 0; s < N_SLOTS; s++) if (pax->chosen[s]) chosen_cnt++;
  checksum = (checksum ^ chosen_cnt ^ pax->p1_ok ^ (pax->p1_fail << 12) ^
              (pax->p2_ok << 24) ^ (pax->p2_fail << 36)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0354_multi_paxos_quorum checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(pax);
  return 0;
}
