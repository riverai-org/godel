#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { EVALS = 50000 };

typedef enum {
  E_LIT, E_VAR, E_NEG, E_ADD, E_SUB, E_MUL, E_XOR
} ExprKind;

typedef struct Expr Expr;
struct Expr {
  ExprKind kind;
  int64_t val;
  Expr *l;
  Expr *r;
};

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static Expr *build_expr(uint32_t depth, uint64_t seed) {
  Expr *n = (Expr *)malloc(sizeof(Expr));
  n->l = NULL;
  n->r = NULL;
  if (depth == 0) {
    if ((seed & 1ULL) == 0ULL) {
      n->kind = E_LIT;
      n->val = (int64_t)((seed >> 1) % 31ULL) - 15;
    } else {
      n->kind = E_VAR;
      n->val = (int64_t)((seed >> 1) & 3ULL);
    }
    return n;
  }
  uint64_t s1 = seed * 6364136223846793005ULL + 1442695040888963407ULL;
  uint64_t s2 = s1 * 6364136223846793005ULL + 1442695040888963407ULL;
  uint64_t tag = (s2 >> 60) & 7ULL;
  if (tag == 0) {
    n->kind = E_NEG;
    n->l = build_expr(depth - 1, s1);
  } else if (tag == 1 || tag == 2) {
    n->kind = E_ADD;
    n->l = build_expr(depth - 1, s1);
    n->r = build_expr(depth - 1, s2);
  } else if (tag == 3 || tag == 4) {
    n->kind = E_SUB;
    n->l = build_expr(depth - 1, s1);
    n->r = build_expr(depth - 1, s2);
  } else if (tag == 5) {
    n->kind = E_MUL;
    n->l = build_expr(depth - 1, s1);
    n->r = build_expr(depth - 1, s2);
  } else {
    n->kind = E_XOR;
    n->l = build_expr(depth - 1, s1);
    n->r = build_expr(depth - 1, s2);
  }
  return n;
}

static int64_t eval_expr(const Expr *e, int64_t v0, int64_t v1, int64_t v2, int64_t v3) {
  switch (e->kind) {
    case E_LIT: return e->val;
    case E_VAR:
      if (e->val == 0) return v0;
      if (e->val == 1) return v1;
      if (e->val == 2) return v2;
      return v3;
    case E_NEG: return (int64_t)(0ULL - (uint64_t)eval_expr(e->l, v0, v1, v2, v3));
    case E_ADD:
      return (int64_t)((uint64_t)eval_expr(e->l, v0, v1, v2, v3) +
                       (uint64_t)eval_expr(e->r, v0, v1, v2, v3));
    case E_SUB:
      return (int64_t)((uint64_t)eval_expr(e->l, v0, v1, v2, v3) -
                       (uint64_t)eval_expr(e->r, v0, v1, v2, v3));
    case E_MUL:
      return (int64_t)((uint64_t)eval_expr(e->l, v0, v1, v2, v3) *
                       (uint64_t)eval_expr(e->r, v0, v1, v2, v3));
    case E_XOR:
      return eval_expr(e->l, v0, v1, v2, v3) ^ eval_expr(e->r, v0, v1, v2, v3);
  }
  return 0;
}

static void free_expr(Expr *e) {
  if (!e) return;
  free_expr(e->l);
  free_expr(e->r);
  free(e);
}

int main(void) {
  Expr *root = build_expr(8, 0x123456789abcdef1ULL);
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t i = 0; i < EVALS; i++) {
    int64_t x = (int64_t)i;
    int64_t res = eval_expr(root, x + 3, x * 5 - 7, x ^ 19, x * 3 + 11);
    h = (h ^ (uint64_t)res) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d12_recursive_ast_eval_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free_expr(root);
  return 0;
}
