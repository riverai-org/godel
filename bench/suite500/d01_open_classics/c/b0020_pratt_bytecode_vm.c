#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  EXPRS = 120000, TOK_CAP = 64, CODE_CAP = 64, STACK_CAP = 64,
  TK_EOF = 0, TK_NUM = 1, TK_PLUS = 2, TK_MINUS = 3, TK_STAR = 4,
  TK_AMP = 5, TK_CARET = 6, TK_LPAREN = 7, TK_RPAREN = 8,
  BC_PUSH = 1, BC_NEG = 2, BC_ADD = 3, BC_SUB = 4, BC_MUL = 5, BC_AND = 6, BC_XOR = 7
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

static size_t lex_expr(const uint8_t *restrict src, size_t n,
                       uint8_t *restrict tk, int64_t *restrict tv) {
  size_t i = 0, cnt = 0;
  while (i < n && cnt + 1 < TOK_CAP) {
    uint8_t ch = src[i];
    if (ch == ' ') {
      i++;
    } else if (ch >= '0' && ch <= '9') {
      int64_t val = 0;
      while (i < n && src[i] >= '0' && src[i] <= '9') {
        val = val * 10 + (int64_t)(src[i] - '0');
        i++;
      }
      tk[cnt] = TK_NUM;
      tv[cnt++] = val;
    } else {
      uint8_t k = TK_EOF;
      if (ch == '+') k = TK_PLUS;
      else if (ch == '-') k = TK_MINUS;
      else if (ch == '*') k = TK_STAR;
      else if (ch == '&') k = TK_AMP;
      else if (ch == '^') k = TK_CARET;
      else if (ch == '(') k = TK_LPAREN;
      else if (ch == ')') k = TK_RPAREN;
      tk[cnt] = k;
      tv[cnt++] = 0;
      i++;
    }
  }
  tk[cnt] = TK_EOF;
  tv[cnt] = 0;
  return cnt;
}

static inline uint32_t bin_prec(uint8_t k) {
  if (k == TK_CARET) return 1;
  if (k == TK_AMP) return 2;
  if (k == TK_PLUS || k == TK_MINUS) return 3;
  if (k == TK_STAR) return 4;
  return 0;
}

static inline uint8_t bin_op(uint8_t k) {
  if (k == TK_PLUS) return BC_ADD;
  if (k == TK_MINUS) return BC_SUB;
  if (k == TK_STAR) return BC_MUL;
  if (k == TK_AMP) return BC_AND;
  return BC_XOR;
}

static void parse_expr(const uint8_t *restrict tk, const int64_t *restrict tv,
                       size_t *restrict pos_p, uint32_t min_prec, size_t fuel,
                       uint8_t *restrict bc_op, int64_t *restrict bc_arg,
                       size_t *restrict clen_p) {
  if (fuel == 0) return;
  uint8_t k0 = tk[*pos_p];
  if (k0 == TK_NUM) {
    if (*clen_p < CODE_CAP) {
      bc_op[*clen_p] = BC_PUSH;
      bc_arg[(*clen_p)++] = tv[*pos_p];
    }
    if (*pos_p + 1 < TOK_CAP) (*pos_p)++;
  } else if (k0 == TK_MINUS) {
    if (*pos_p + 1 < TOK_CAP) (*pos_p)++;
    parse_expr(tk, tv, pos_p, 5, fuel - 1, bc_op, bc_arg, clen_p);
    if (*clen_p < CODE_CAP) {
      bc_op[*clen_p] = BC_NEG;
      bc_arg[(*clen_p)++] = 0;
    }
  } else if (k0 == TK_LPAREN) {
    if (*pos_p + 1 < TOK_CAP) (*pos_p)++;
    parse_expr(tk, tv, pos_p, 1, fuel - 1, bc_op, bc_arg, clen_p);
    if (tk[*pos_p] == TK_RPAREN && *pos_p + 1 < TOK_CAP) (*pos_p)++;
  }
  for (size_t it = 0; it < TOK_CAP; it++) {
    uint8_t opk = tk[*pos_p];
    uint32_t prec = bin_prec(opk);
    if (prec < min_prec || prec == 0) return;
    if (*pos_p + 1 < TOK_CAP) (*pos_p)++;
    parse_expr(tk, tv, pos_p, prec + 1, fuel - 1, bc_op, bc_arg, clen_p);
    if (*clen_p < CODE_CAP) {
      bc_op[*clen_p] = bin_op(opk);
      bc_arg[(*clen_p)++] = 0;
    }
  }
}

static int64_t eval_bytecode(const uint8_t *restrict bc_op,
                             const int64_t *restrict bc_arg, size_t clen,
                             int64_t *restrict stk) {
  size_t sp = 0;
  for (size_t pc = 0; pc < clen; pc++) {
    uint8_t op = bc_op[pc];
    if (op == BC_PUSH) {
      if (sp < STACK_CAP) stk[sp++] = bc_arg[pc];
    } else if (op == BC_NEG) {
      if (sp > 0) stk[sp - 1] = (int64_t)(0ULL - (uint64_t)stk[sp - 1]);
    } else if (sp >= 2) {
      int64_t b = stk[sp - 1], a = stk[sp - 2];
      sp--;
      if (op == BC_ADD) stk[sp - 1] = (int64_t)((uint64_t)a + (uint64_t)b);
      else if (op == BC_SUB) stk[sp - 1] = (int64_t)((uint64_t)a - (uint64_t)b);
      else if (op == BC_MUL) stk[sp - 1] = (int64_t)((uint64_t)a * (uint64_t)b);
      else if (op == BC_AND) stk[sp - 1] = a & b;
      else stk[sp - 1] = a ^ b;
    }
  }
  return sp > 0 ? stk[sp - 1] : 0;
}

static size_t gen_expr_ascii(uint8_t *restrict buf, uint64_t seed) {
  const uint8_t ops[4] = {'+', '-', '*', '^'};
  uint64_t rng = seed;
  size_t p = 0;
  buf[p++] = '(';
  for (size_t term = 0; term < 6 && p + 8 <= 64; term++) {
    rng = splitmix64(rng);
    if (term == 3) {
      buf[p++] = ')';
      buf[p++] = ops[rng & 3ULL];
      buf[p++] = '(';
    } else if (term > 0) {
      buf[p++] = ops[rng & 3ULL];
    }
    if (((rng >> 2) & 7ULL) == 0ULL) buf[p++] = '-';
    buf[p++] = (uint8_t)('0' + ((rng >> 8) % 9ULL) + 1ULL);
    buf[p++] = (uint8_t)('0' + ((rng >> 16) % 10ULL));
  }
  if (p < 64) buf[p++] = ')';
  return p;
}

int main(void) {
  uint8_t buf[64], tk[TOK_CAP], bc_op[CODE_CAP];
  int64_t tv[TOK_CAP], bc_arg[CODE_CAP], stk[STACK_CAP];
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t i = 0; i < EXPRS; i++) {
    size_t n = gen_expr_ascii(buf, 0x38deadbeef000001ULL + (uint64_t)i * 0x9e3779b97f4a7c15ULL);
    lex_expr(buf, n, tk, tv);
    size_t pos = 0, clen = 0;
    parse_expr(tk, tv, &pos, 1, 32, bc_op, bc_arg, &clen);
    int64_t val = eval_bytecode(bc_op, bc_arg, clen, stk);
    h = (h ^ (uint64_t)val) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0020_pratt_bytecode_vm checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
