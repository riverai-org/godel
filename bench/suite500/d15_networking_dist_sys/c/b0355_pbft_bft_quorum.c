#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_REP = 10, F_BYZ = 3, QUORUM_2F1 = 7, WIN_SIZE = 64, WIN_MASK = 63 };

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

static inline uint64_t digest_msg(uint32_t view, uint64_t seq, uint64_t req, size_t rep) {
  uint64_t h = req ^ ((uint64_t)view * 0x9e3779b97f4a7c15ULL) ^ (seq * 0xbf58476d1ce4e5b9ULL);
  h = (h ^ ((uint64_t)rep << 40)) * 0x94d049bb133111ebULL;
  return h ^ (h >> 31);
}

typedef struct {
  uint32_t view;
  uint32_t byz_mask;
  uint64_t pp_digest[N_REP * WIN_SIZE];
  uint16_t prep_mask[N_REP * WIN_SIZE];
  uint16_t commit_mask[N_REP * WIN_SIZE];
  uint64_t committed_digest[N_REP * WIN_SIZE];
  uint64_t state_hash[N_REP];
  uint64_t view_changes;
  uint64_t executed_ops;
  uint64_t equivocations_blocked;
} PbftNetwork;

static inline bool is_byz(const PbftNetwork *restrict n, size_t r) {
  return ((n->byz_mask >> r) & 1U) != 0U;
}

static bool run_consensus_slot(PbftNetwork *restrict n, uint64_t seq, uint64_t req_digest) {
  size_t slot = (size_t)seq & WIN_MASK;
  size_t primary = (size_t)n->view % N_REP;
  bool primary_byz = is_byz(n, primary);

  for (size_t r = 0; r < N_REP; r++) {
    size_t idx = r * WIN_SIZE + slot;
    n->prep_mask[idx] = (uint16_t)(1U << primary);
    n->commit_mask[idx] = 0;
    n->committed_digest[idx] = 0;
    if (primary_byz) {
      n->pp_digest[idx] = ((r & 1) == 0) ? req_digest : (req_digest ^ 0xdeadbeefULL);
    } else {
      n->pp_digest[idx] = req_digest;
    }
  }

  for (size_t src = 0; src < N_REP; src++) {
    if (src == primary) continue;
    uint64_t src_d = is_byz(n, src) ? (n->pp_digest[src * WIN_SIZE + slot] ^ 0x55aa55aaULL)
                                    : n->pp_digest[src * WIN_SIZE + slot];
    uint64_t mac = digest_msg(n->view, seq, src_d, src);
    uint16_t bit = (uint16_t)(1U << src);
    for (size_t dst = 0; dst < N_REP; dst++) {
      size_t didx = dst * WIN_SIZE + slot;
      uint64_t expect = digest_msg(n->view, seq, n->pp_digest[didx], src);
      if (mac == expect) n->prep_mask[didx] |= bit;
      else n->equivocations_blocked++;
    }
  }

  for (size_t src = 0; src < N_REP; src++) {
    size_t sidx = src * WIN_SIZE + slot;
    if ((size_t)__builtin_popcount((unsigned)n->prep_mask[sidx]) >= QUORUM_2F1 && !is_byz(n, src)) {
      uint64_t src_d = n->pp_digest[sidx];
      uint16_t bit = (uint16_t)(1U << src);
      for (size_t dst = 0; dst < N_REP; dst++) {
        size_t didx = dst * WIN_SIZE + slot;
        if (n->pp_digest[didx] == src_d) n->commit_mask[didx] |= bit;
      }
    }
  }

  size_t honest_committed = 0;
  for (size_t r = 0; r < N_REP; r++) {
    if (!is_byz(n, r)) {
      size_t ridx = r * WIN_SIZE + slot;
      if ((size_t)__builtin_popcount((unsigned)n->commit_mask[ridx]) >= QUORUM_2F1) {
        uint64_t d = n->pp_digest[ridx];
        n->committed_digest[ridx] = d;
        n->state_hash[r] = (n->state_hash[r] ^ d ^ seq) * 0x100000001b3ULL;
        honest_committed++;
      }
    }
  }

  if (honest_committed >= (N_REP - F_BYZ)) {
    n->executed_ops++;
    return true;
  }
  n->view++;
  n->view_changes++;
  return false;
}

int main(void) {
  PbftNetwork *net = (PbftNetwork *)calloc(1, sizeof(PbftNetwork));
  for (size_t r = 0; r < N_REP; r++) net->state_hash[r] = 0xcbf29ce484222325ULL;
  uint64_t rng = 0x71300713b7f01234ULL;

  uint64_t t0 = clock_ns();
  const size_t n_requests = 65536;
  uint64_t seq = 1;
  for (size_t i = 0; i < n_requests; i++) {
    if ((i & 1023) == 0) {
      uint32_t b0 = (uint32_t)((i >> 10) % N_REP);
      uint32_t b1 = (b0 + 3U) % N_REP;
      uint32_t b2 = (b0 + 7U) % N_REP;
      net->byz_mask = (1U << b0) | (1U << b1) | (1U << b2);
    }
    rng = splitmix64(rng);
    bool committed = run_consensus_slot(net, seq, rng);
    for (size_t retries = 0; !committed && retries < 4; retries++) {
      committed = run_consensus_slot(net, seq, rng);
    }
    seq++;
  }

  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < N_REP; r++) {
    checksum = (checksum ^ net->state_hash[r]) * 0x100000001b3ULL;
  }
  checksum = (checksum ^ net->executed_ops ^ (net->view_changes << 16) ^
              (net->equivocations_blocked << 28)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0355_pbft_bft_quorum checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(net);
  return 0;
}
