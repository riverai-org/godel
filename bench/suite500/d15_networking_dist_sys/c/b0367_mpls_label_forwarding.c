#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  LABEL_SPACE = 4096,
  MAX_STACK = 8,
  N_PACKETS = 524288,
  OP_PUSH = 0,
  OP_SWAP = 1,
  OP_POP = 2,
  OP_SWAP_PUSH = 3,
  OP_DROP = 4
};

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

static inline uint32_t pack_shim(uint32_t label, uint8_t tc, bool bos, uint8_t ttl) {
  return ((label & 0xfffffU) << 12) | (((uint32_t)(tc & 7U)) << 9) |
         (bos ? 0x100U : 0U) | (uint32_t)ttl;
}

typedef struct {
  uint8_t op;
  uint32_t out_label;
  uint32_t push_label;
  uint16_t egress_port;
  bool php;
} LfibEntry;

typedef struct {
  LfibEntry lfib[LABEL_SPACE];
  uint32_t stack[MAX_STACK];
  size_t depth;
  uint64_t delivered;
  uint64_t ttl_expired;
  uint64_t php_pops;
} MplsRouter;

static inline uint64_t forward_packet(MplsRouter *restrict r, uint32_t init_label,
                                      uint8_t tc, uint8_t init_ttl) {
  r->stack[0] = pack_shim(init_label, tc, true, init_ttl);
  r->depth = 1;
  uint64_t path_hash = 0;
  for (size_t hop = 0; hop < 12; hop++) {
    if (r->depth == 0) {
      r->delivered++;
      return path_hash ^ 0x10000ULL;
    }
    uint32_t top = r->stack[r->depth - 1];
    uint8_t ttl = (uint8_t)(top & 0xffU);
    if (ttl <= 1) {
      r->ttl_expired++;
      return path_hash ^ 0xdead00ULL;
    }
    uint8_t nttl = (uint8_t)(ttl - 1);
    size_t lbl = ((top >> 12) & 0xfffffU) & (LABEL_SPACE - 1);
    LfibEntry ent = r->lfib[lbl];
    bool bos = ((top >> 8) & 1U) != 0U;
    uint8_t cur_tc = (uint8_t)((top >> 9) & 7U);
    path_hash = (path_hash * 31ULL) ^ (((uint64_t)ent.egress_port << 12) | (uint64_t)lbl);
    if (ent.op == OP_PUSH || ent.op == OP_SWAP_PUSH) {
      r->stack[r->depth - 1] = pack_shim(ent.out_label, cur_tc, bos, nttl);
      if (r->depth < MAX_STACK) {
        r->stack[r->depth++] = pack_shim(ent.push_label, cur_tc, false, nttl);
      }
    } else if (ent.op == OP_SWAP) {
      r->stack[r->depth - 1] = pack_shim(ent.out_label, cur_tc, bos, nttl);
    } else if (ent.op == OP_POP) {
      if (ent.php) r->php_pops++;
      r->depth--;
      if (r->depth > 0) {
        uint32_t under = r->stack[r->depth - 1];
        uint8_t ittl = (uint8_t)(under & 0xffU);
        uint8_t mttl = (nttl < ittl) ? nttl : ittl;
        r->stack[r->depth - 1] = pack_shim((under >> 12) & 0xfffffU, (uint8_t)((under >> 9) & 7U),
                                           ((under >> 8) & 1U) != 0U, mttl);
      }
    } else {
      return 0ULL;
    }
  }
  return path_hash;
}

int main(void) {
  MplsRouter *r = (MplsRouter *)calloc(1, sizeof(MplsRouter));
  uint64_t seed = 0x0736303112345678ULL;
  for (size_t lbl = 0; lbl < LABEL_SPACE; lbl++) {
    seed = splitmix64(seed);
    size_t tier = lbl >> 10;
    uint8_t op = (tier == 0) ? OP_PUSH : ((tier == 1) ? OP_SWAP_PUSH : ((tier == 2) ? OP_SWAP : OP_POP));
    size_t next_base = (tier < 3) ? ((tier + 1) << 10) : 0;
    r->lfib[lbl] = (LfibEntry){
      .op = op,
      .out_label = (uint32_t)(next_base + ((size_t)seed & 1023)),
      .push_label = (uint32_t)(3072 + ((size_t)(seed >> 12) & 1023)),
      .egress_port = (uint16_t)((seed >> 28) & 63ULL),
      .php = (tier == 3 && ((seed >> 24) & 1ULL) == 0ULL)
    };
  }

  uint64_t rng = 0x736007361f1b0736ULL;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < N_PACKETS; i++) {
    rng = splitmix64(rng);
    uint32_t init_lbl = (uint32_t)(rng & 3071ULL);
    uint8_t tc = (uint8_t)((rng >> 12) & 7ULL);
    uint8_t ttl = (((rng >> 16) & 63ULL) == 0ULL) ? 2 : 32;
    uint64_t h = forward_packet(r, init_lbl, tc, ttl);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t php_entries = 0;
  for (size_t i = 0; i < LABEL_SPACE; i++) if (r->lfib[i].php) php_entries++;
  checksum = (checksum ^ r->delivered ^ (r->ttl_expired << 16) ^
              (r->php_pops << 28) ^ php_entries) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0367_mpls_label_forwarding checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(r);
  return 0;
}
