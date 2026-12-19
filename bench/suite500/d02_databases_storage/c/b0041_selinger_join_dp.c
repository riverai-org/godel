#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_REL = 12, N_MASKS = 4096 };
static const uint64_t INF_COST = 0x3fffffffffffffffULL;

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

static void solve_selinger(const uint64_t *restrict base_card, const uint16_t *restrict adj_mask,
                           const uint64_t *restrict sel_q10, uint64_t *restrict dp_cost,
                           uint64_t *restrict dp_card, uint16_t *restrict dp_split,
                           uint8_t *restrict dp_op, uint64_t *restrict out_best,
                           uint64_t *restrict out_ph) {
  for (size_t m = 0; m < N_MASKS; m++) {
    dp_cost[m] = INF_COST; dp_card[m] = 0; dp_split[m] = 0; dp_op[m] = 0;
  }
  for (size_t r = 0; r < N_REL; r++) {
    size_t m = (size_t)1 << r;
    dp_cost[m] = base_card[r]; dp_card[m] = base_card[r];
  }
  for (size_t s = 3; s < N_MASKS; s++) {
    if ((s & (s - 1)) == 0) continue;
    uint64_t best_cost = INF_COST, best_card = 1;
    uint16_t best_split = 0;
    uint8_t best_op = 0;
    size_t lsb = s & (0 - s);
    for (size_t sub = (s - 1) & s; sub > 0; sub = (sub - 1) & s) {
      if ((sub & lsb) == 0) continue;
      size_t other = s ^ sub;
      uint64_t cl = dp_cost[sub], cr = dp_cost[other];
      if (cl >= INF_COST || cr >= INF_COST) continue;
      bool connected = false;
      uint64_t sel_num = 1024;
      for (size_t u = 0; u < N_REL; u++) {
        if ((sub >> u) & 1) {
          size_t edges = (size_t)adj_mask[u] & other;
          if (edges) {
            connected = true;
            for (size_t v = 0; v < N_REL; v++) {
              if ((edges >> v) & 1) {
                sel_num = (sel_num * sel_q10[u * N_REL + v]) >> 10;
                if (sel_num == 0) sel_num = 1;
              }
            }
          }
        }
      }
      if (!connected) continue;
      uint64_t nl = dp_card[sub], nr = dp_card[other];
      uint64_t out_card = ((nl * nr) * sel_num) >> 10;
      if (out_card == 0) out_card = 1;
      uint64_t mn = nl < nr ? nl : nr, mx = nl > nr ? nl : nr;
      uint64_t c_hj = cl + cr + mn * 2ULL + mx + out_card;
      uint64_t c_nl = cl + cr + ((mn * mx) >> 3) + out_card;
      uint64_t c_sm = cl + cr + (nl + nr) * 3ULL + out_card;
      uint64_t cand_c = c_hj; uint8_t cand_op = 1;
      if (c_nl < cand_c) { cand_c = c_nl; cand_op = 2; }
      if (c_sm < cand_c) { cand_c = c_sm; cand_op = 3; }
      if (cand_c < best_cost) {
        best_cost = cand_c; best_card = out_card; best_split = (uint16_t)sub; best_op = cand_op;
      }
    }
    dp_cost[s] = best_cost; dp_card[s] = best_card; dp_split[s] = best_split; dp_op[s] = best_op;
  }
  uint64_t plan_h = 0xcbf29ce484222325ULL;
  for (size_t m = 1; m < N_MASKS; m++) {
    if (dp_cost[m] < INF_COST) {
      plan_h = (plan_h ^ dp_cost[m] ^ ((uint64_t)dp_split[m] << 16) ^ (uint64_t)dp_op[m]) * 0x100000001b3ULL;
    }
  }
  *out_best = dp_cost[N_MASKS - 1];
  *out_ph = plan_h;
}

int main(void) {
  uint64_t base_card[N_REL], sel_q10[N_REL * N_REL], dp_cost[N_MASKS], dp_card[N_MASKS];
  uint16_t adj_mask[N_REL], dp_split[N_MASKS];
  uint8_t dp_op[N_MASKS];

  uint64_t rng = 0x775e11a0775e1101ULL;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t q = 0; q < 16; q++) {
    for (size_t r = 0; r < N_REL; r++) {
      rng = splitmix64(rng);
      base_card[r] = 50ULL + (rng % 5000ULL);
      adj_mask[r] = 0;
    }
    for (size_t i = 0; i < N_REL * N_REL; i++) sel_q10[i] = 1024;
    for (size_t r = 0; r < N_REL - 1; r++) {
      rng = splitmix64(rng);
      uint64_t sel = 16ULL + (rng % 240ULL);
      adj_mask[r] |= (uint16_t)(1U << (r + 1));
      adj_mask[r + 1] |= (uint16_t)(1U << r);
      sel_q10[r * N_REL + r + 1] = sel;
      sel_q10[(r + 1) * N_REL + r] = sel;
    }
    for (size_t e = 0; e < 10; e++) {
      rng = splitmix64(rng);
      size_t u = (size_t)(rng % N_REL), v = (size_t)((rng >> 16) % N_REL);
      if (u != v) {
        uint64_t sel = 32ULL + ((rng >> 32) % 300ULL);
        adj_mask[u] |= (uint16_t)(1U << v);
        adj_mask[v] |= (uint16_t)(1U << u);
        sel_q10[u * N_REL + v] = sel;
        sel_q10[v * N_REL + u] = sel;
      }
    }
    uint64_t best = 0, ph = 0;
    solve_selinger(base_card, adj_mask, sel_q10, dp_cost, dp_card, dp_split, dp_op, &best, &ph);
    checksum = (checksum ^ best ^ ph ^ (uint64_t)q) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0041_selinger_join_dp checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
