#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { T_ID = 1, T_PLUS = 2, T_STAR = 3, T_LPAR = 4, T_RPAR = 5, T_MINUS = 6 };
enum { NT_S = 16, NT_E = 17, NT_P = 18 };
enum { MAX_LEN = 40, MAX_ITEMS_PER_COL = 512, HT_CAP = 1024, HT_MASK = 1023 };
static const uint32_t EMPTY32 = 0xffffffffU;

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

typedef struct { uint8_t lhs, rlen, r[3]; } Rule;

static inline uint32_t pack_item(uint8_t rule, uint8_t dot, uint8_t origin) {
  return ((uint32_t)rule << 16) | ((uint32_t)dot << 8) | (uint32_t)origin;
}

typedef struct {
  Rule rules[16];
  size_t n_rules;
  uint32_t items[(MAX_LEN + 1) * MAX_ITEMS_PER_COL];
  size_t col_len[MAX_LEN + 1];
  uint32_t ht[(MAX_LEN + 1) * HT_CAP];
  uint8_t tokens[MAX_LEN];
} EarleyParser;

static void ep_init(EarleyParser *restrict p) {
  p->n_rules = 0;
  p->rules[p->n_rules++] = (Rule){NT_S, 1, {NT_E, 0, 0}};
  p->rules[p->n_rules++] = (Rule){NT_E, 3, {NT_E, T_PLUS, NT_E}};
  p->rules[p->n_rules++] = (Rule){NT_E, 3, {NT_E, T_STAR, NT_E}};
  p->rules[p->n_rules++] = (Rule){NT_E, 3, {T_LPAR, NT_E, T_RPAR}};
  p->rules[p->n_rules++] = (Rule){NT_E, 2, {NT_P, T_ID, 0}};
  p->rules[p->n_rules++] = (Rule){NT_P, 0, {0, 0, 0}};
  p->rules[p->n_rules++] = (Rule){NT_P, 1, {T_MINUS, 0, 0}};
  p->rules[p->n_rules++] = (Rule){NT_E, 3, {NT_E, T_MINUS, NT_E}};
}

static inline void ep_push(EarleyParser *restrict p, size_t col, uint32_t item) {
  uint32_t *restrict ht = p->ht + col * HT_CAP;
  size_t slot = (size_t)(((uint64_t)item * 0x9e3779b97f4a7c15ULL) >> 54) & HT_MASK;
  for (;;) {
    uint32_t cur = ht[slot];
    if (cur == EMPTY32) {
      ht[slot] = item;
      size_t cl = p->col_len[col];
      if (cl < MAX_ITEMS_PER_COL) {
        p->items[col * MAX_ITEMS_PER_COL + cl] = item;
        p->col_len[col] = cl + 1;
      }
      return;
    }
    if (cur == item) return;
    slot = (slot + 1) & HT_MASK;
  }
}

static size_t ep_gen(EarleyParser *restrict p, uint64_t seed0) {
  uint64_t rng = seed0;
  size_t len = 0, open_parens = 0;
  for (size_t term = 0; term < 10 && len + 6 < MAX_LEN; term++) {
    rng = splitmix64(rng);
    if ((rng & 3ULL) == 0ULL && open_parens < 3) { p->tokens[len++] = T_LPAR; open_parens++; }
    if ((rng & 8ULL) != 0ULL) p->tokens[len++] = T_MINUS;
    p->tokens[len++] = T_ID;
    if (open_parens > 0 && (rng & 16ULL) != 0ULL) { p->tokens[len++] = T_RPAR; open_parens--; }
    uint64_t op = (rng >> 6) & 3ULL;
    p->tokens[len++] = op == 0 ? T_PLUS : (op == 1 ? T_STAR : T_MINUS);
  }
  p->tokens[len++] = T_ID;
  while (open_parens > 0 && len < MAX_LEN) { p->tokens[len++] = T_RPAR; open_parens--; }
  return len;
}

static uint64_t ep_parse(EarleyParser *restrict p, size_t n) {
  for (size_t col = 0; col <= n; col++) {
    p->col_len[col] = 0;
    memset(p->ht + col * HT_CAP, 0xff, HT_CAP * sizeof(uint32_t));
  }
  ep_push(p, 0, pack_item(0, 0, 0));
  uint64_t completions = 0;

  for (size_t col = 0; col <= n; col++) {
    size_t cbase = col * MAX_ITEMS_PER_COL;
    for (size_t idx = 0; idx < p->col_len[col]; idx++) {
      uint32_t it = p->items[cbase + idx];
      uint8_t r_id = (uint8_t)((it >> 16) & 255U);
      uint8_t dot = (uint8_t)((it >> 8) & 255U);
      uint8_t orig = (uint8_t)(it & 255U);
      Rule rl = p->rules[r_id];
      if (dot < rl.rlen) {
        uint8_t sym = rl.r[dot];
        if (sym >= 16) {
          for (size_t nr = 0; nr < p->n_rules; nr++) {
            if (p->rules[nr].lhs == sym) ep_push(p, col, pack_item((uint8_t)nr, 0, (uint8_t)col));
          }
          if (sym == NT_P) ep_push(p, col, pack_item(r_id, (uint8_t)(dot + 1), orig));
        } else if (col < n && sym == p->tokens[col]) {
          ep_push(p, col + 1, pack_item(r_id, (uint8_t)(dot + 1), orig));
        }
      } else {
        uint8_t lhs = rl.lhs;
        size_t obase = (size_t)orig * MAX_ITEMS_PER_COL;
        size_t olen = p->col_len[orig];
        for (size_t k = 0; k < olen; k++) {
          uint32_t oit = p->items[obase + k];
          uint8_t or_id = (uint8_t)((oit >> 16) & 255U);
          uint8_t odot = (uint8_t)((oit >> 8) & 255U);
          uint8_t oorig = (uint8_t)(oit & 255U);
          if (odot < p->rules[or_id].rlen && p->rules[or_id].r[odot] == lhs) {
            ep_push(p, col, pack_item(or_id, (uint8_t)(odot + 1), oorig));
            completions++;
          }
        }
      }
    }
  }
  uint64_t accepted = 0, total_items = 0;
  uint32_t goal = pack_item(0, 1, 0);
  size_t fbase = n * MAX_ITEMS_PER_COL;
  for (size_t k = 0; k < p->col_len[n]; k++) if (p->items[fbase + k] == goal) accepted = 1;
  for (size_t col = 0; col <= n; col++) total_items += (uint64_t)p->col_len[col];
  return (accepted << 48) ^ (total_items * 0x9e3779b97f4a7c15ULL) ^ (completions * 31ULL);
}

int main(void) {
  EarleyParser *ep = (EarleyParser *)calloc(1, sizeof(EarleyParser));
  ep_init(ep);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 1000; round++) {
    size_t n = ep_gen(ep, 0x276ea41e00000276ULL + (uint64_t)round * 0x517cc1b727220a95ULL);
    checksum = (checksum ^ ep_parse(ep, n)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0130_earley_chart_parser checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(ep);
  return 0;
}
