#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { T_EOF = 0, T_ID = 1, T_NUM = 2, T_PLUS = 3, T_MINUS = 4, T_STAR = 5, T_SLASH = 6, T_LPAR = 7, T_RPAR = 8, T_SEMI = 9, T_EQ = 10, N_TERM = 11 };
enum { NT_BASE = 16, NT_PROG = 16, NT_SLIST = 17, NT_STMT = 18, NT_EXPR = 19, NT_EXPRP = 20, NT_TERM = 21, NT_TERMP = 22, NT_FACT = 23, N_NT = 8 };
static const uint8_t NO_PROD = 255;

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

typedef struct { uint8_t lhs, rlen, s[4]; } Prod;

typedef struct {
  Prod prods[24];
  size_t n_prods;
  uint8_t nullable[N_NT];
  uint32_t first[N_NT], follow[N_NT];
  uint8_t table[N_NT * N_TERM];
  uint8_t stk[512], toks[2048];
} Ll1Engine;

static void ll1_init(Ll1Engine *restrict e) {
  e->n_prods = 0;
  e->prods[e->n_prods++] = (Prod){NT_PROG, 1, {NT_SLIST, 0, 0, 0}};
  e->prods[e->n_prods++] = (Prod){NT_SLIST, 2, {NT_STMT, NT_SLIST, 0, 0}};
  e->prods[e->n_prods++] = (Prod){NT_SLIST, 0, {0, 0, 0, 0}};
  e->prods[e->n_prods++] = (Prod){NT_STMT, 4, {T_ID, T_EQ, NT_EXPR, T_SEMI}};
  e->prods[e->n_prods++] = (Prod){NT_EXPR, 2, {NT_TERM, NT_EXPRP, 0, 0}};
  e->prods[e->n_prods++] = (Prod){NT_EXPRP, 3, {T_PLUS, NT_TERM, NT_EXPRP, 0}};
  e->prods[e->n_prods++] = (Prod){NT_EXPRP, 3, {T_MINUS, NT_TERM, NT_EXPRP, 0}};
  e->prods[e->n_prods++] = (Prod){NT_EXPRP, 0, {0, 0, 0, 0}};
  e->prods[e->n_prods++] = (Prod){NT_TERM, 2, {NT_FACT, NT_TERMP, 0, 0}};
  e->prods[e->n_prods++] = (Prod){NT_TERMP, 3, {T_STAR, NT_FACT, NT_TERMP, 0}};
  e->prods[e->n_prods++] = (Prod){NT_TERMP, 3, {T_SLASH, NT_FACT, NT_TERMP, 0}};
  e->prods[e->n_prods++] = (Prod){NT_TERMP, 0, {0, 0, 0, 0}};
  e->prods[e->n_prods++] = (Prod){NT_FACT, 3, {T_LPAR, NT_EXPR, T_RPAR, 0}};
  e->prods[e->n_prods++] = (Prod){NT_FACT, 1, {T_ID, 0, 0, 0}};
  e->prods[e->n_prods++] = (Prod){NT_FACT, 1, {T_NUM, 0, 0, 0}};
}

static uint64_t ll1_build_table(Ll1Engine *restrict e) {
  memset(e->nullable, 0, sizeof(e->nullable));
  memset(e->first, 0, sizeof(e->first));
  memset(e->follow, 0, sizeof(e->follow));
  e->follow[0] = 1U << T_EOF;

  for (size_t iter = 0; iter < 16; iter++) {
    bool changed = false;
    for (size_t pi = 0; pi < e->n_prods; pi++) {
      Prod p = e->prods[pi];
      size_t li = p.lhs - NT_BASE;
      bool all_null = true;
      for (size_t k = 0; k < p.rlen; k++) {
        uint8_t sym = p.s[k];
        if (sym < NT_BASE) {
          uint32_t bit = 1U << sym;
          if (!(e->first[li] & bit)) { e->first[li] |= bit; changed = true; }
          all_null = false;
          break;
        }
        size_t ni = sym - NT_BASE;
        uint32_t nf = e->first[li] | e->first[ni];
        if (nf != e->first[li]) { e->first[li] = nf; changed = true; }
        if (!e->nullable[ni]) { all_null = false; break; }
      }
      if (all_null && !e->nullable[li]) { e->nullable[li] = 1; changed = true; }
    }
    if (!changed) break;
  }

  for (size_t iter = 0; iter < 16; iter++) {
    bool changed = false;
    for (size_t pi = 0; pi < e->n_prods; pi++) {
      Prod p = e->prods[pi];
      size_t li = p.lhs - NT_BASE;
      uint32_t trailer = e->follow[li];
      for (size_t k = p.rlen; k-- > 0;) {
        uint8_t sym = p.s[k];
        if (sym < NT_BASE) {
          trailer = 1U << sym;
        } else {
          size_t ni = sym - NT_BASE;
          uint32_t nf = e->follow[ni] | trailer;
          if (nf != e->follow[ni]) { e->follow[ni] = nf; changed = true; }
          trailer = e->nullable[ni] ? (trailer | e->first[ni]) : e->first[ni];
        }
      }
    }
    if (!changed) break;
  }

  memset(e->table, NO_PROD, sizeof(e->table));
  for (size_t pi = 0; pi < e->n_prods; pi++) {
    Prod p = e->prods[pi];
    size_t li = p.lhs - NT_BASE;
    uint32_t predict = 0;
    bool rhs_null = true;
    for (size_t k = 0; k < p.rlen; k++) {
      uint8_t sym = p.s[k];
      if (sym < NT_BASE) { predict |= (1U << sym); rhs_null = false; break; }
      size_t ni = sym - NT_BASE;
      predict |= e->first[ni];
      if (!e->nullable[ni]) { rhs_null = false; break; }
    }
    if (rhs_null) predict |= e->follow[li];
    for (size_t t = 0; t < N_TERM; t++) {
      if (predict & (1U << t)) e->table[li * N_TERM + t] = (uint8_t)pi;
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < N_NT * N_TERM; i++) h = (h ^ ((uint64_t)e->table[i] + 1ULL)) * 0x100000001b3ULL;
  return h;
}

static size_t ll1_gen(Ll1Engine *restrict e, uint64_t seed0) {
  uint64_t rng = seed0;
  size_t len = 0;
  for (size_t stmt = 0; stmt < 48 && len + 32 < 2040; stmt++) {
    e->toks[len++] = T_ID;
    e->toks[len++] = T_EQ;
    size_t parens = 0, terms = 3 + (size_t)(rng & 3ULL);
    for (size_t t = 0; t < terms; t++) {
      rng = splitmix64(rng);
      if ((rng & 3ULL) == 0ULL && parens < 2) { e->toks[len++] = T_LPAR; parens++; }
      e->toks[len++] = ((rng & 4ULL) == 0ULL) ? T_ID : T_NUM;
      if (parens > 0 && (rng & 8ULL) != 0ULL) { e->toks[len++] = T_RPAR; parens--; }
      if (t + 1 < terms) e->toks[len++] = (uint8_t)(T_PLUS + ((rng >> 6) & 3ULL));
    }
    while (parens > 0) { e->toks[len++] = T_RPAR; parens--; }
    e->toks[len++] = T_SEMI;
  }
  e->toks[len++] = T_EOF;
  return len;
}

static uint64_t ll1_parse(Ll1Engine *restrict e, size_t n_toks) {
  size_t sp = 2, pos = 0;
  e->stk[0] = T_EOF; e->stk[1] = NT_PROG;
  uint64_t deriv = 0, h = 0x517cc1b727220a95ULL;
  while (sp > 0 && pos < n_toks) {
    uint8_t top = e->stk[--sp];
    uint8_t look = e->toks[pos];
    if (top < NT_BASE) {
      if (top == look) { pos++; h = (h ^ ((uint64_t)look + 3ULL)) * 0x100000001b3ULL; }
      else return h ^ 0xdeadbeefULL;
    } else {
      uint8_t pid = e->table[(size_t)(top - NT_BASE) * N_TERM + look];
      if (pid == NO_PROD) return h ^ 0xbadc0deULL;
      Prod p = e->prods[pid];
      deriv++;
      h = (h ^ ((uint64_t)pid * 31ULL)) * 0x100000001b3ULL;
      for (size_t k = p.rlen; k-- > 0;) e->stk[sp++] = p.s[k];
    }
  }
  return h ^ (deriv * 0x9e3779b97f4a7c15ULL) ^ (uint64_t)pos;
}

int main(void) {
  Ll1Engine *eng = (Ll1Engine *)calloc(1, sizeof(Ll1Engine));
  ll1_init(eng);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 2000; round++) {
    if ((round & 15) == 0) checksum ^= ll1_build_table(eng);
    size_t n = ll1_gen(eng, 0x2781110000000278ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL);
    checksum = (checksum ^ ll1_parse(eng, n)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0132_ll1_table_parser checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(eng);
  return 0;
}
