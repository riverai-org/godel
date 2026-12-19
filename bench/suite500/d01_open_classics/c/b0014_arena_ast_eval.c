#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { EVALS = 50000, ARENA_CAP = 1024 };

typedef enum {
  E_LIT, E_VAR, E_NEG, E_ADD, E_SUB, E_MUL, E_XOR
} ExprKind;

typedef struct {
  ExprKind kind;
  int64_t val;
  uint32_t l;
  uint32_t r;
} ExprNode;

typedef struct {
  ExprNode nodes[ARENA_CAP];
  uint32_t len;
} ExprArena;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint32_t arena_alloc(ExprArena *restrict a, ExprNode nd) {
  uint32_t id = a->len++;
  a->nodes[id] = nd;
  return id;
}

static uint32_t build_expr_arena(ExprArena *restrict a, uint32_t depth, uint64_t seed) {
  if (depth == 0) {
    if ((seed & 1ULL) == 0ULL) {
      return arena_alloc(a, (ExprNode){E_LIT, (int64_t)((seed >> 1) % 31ULL) - 15, 0, 0});
    }
    return arena_alloc(a, (ExprNode){E_VAR, (int64_t)((seed >> 1) & 3ULL), 0, 0});
  }
  uint64_t s1 = seed * 6364136223846793005ULL + 1442695040888963407ULL;
  uint64_t s2 = s1 * 6364136223846793005ULL + 1442695040888963407ULL;
  uint64_t tag = (s2 >> 60) & 7ULL;
  if (tag == 0) {
    uint32_t c = build_expr_arena(a, depth - 1, s1);
    return arena_alloc(a, (ExprNode){E_NEG, 0, c, 0});
  }
  uint32_t l = build_expr_arena(a, depth - 1, s1);
  uint32_t r = build_expr_arena(a, depth - 1, s2);
  ExprKind k = (tag == 1 || tag == 2) ? E_ADD
             : ((tag == 3 || tag == 4) ? E_SUB : ((tag == 5) ? E_MUL : E_XOR));
  return arena_alloc(a, (ExprNode){k, 0, l, r});
}

static int64_t eval_arena(const ExprNode *restrict nodes, uint32_t id,
                          size_t fuel, int64_t v0, int64_t v1, int64_t v2,
                          int64_t v3) {
  if (fuel == 0) return 0;
  ExprNode nd = nodes[id];
  switch (nd.kind) {
    case E_LIT: return nd.val;
    case E_VAR:
      if (nd.val == 0) return v0;
      if (nd.val == 1) return v1;
      if (nd.val == 2) return v2;
      return v3;
    case E_NEG: return (int64_t)(0ULL - (uint64_t)eval_arena(nodes, nd.l, fuel - 1, v0, v1, v2, v3));
    case E_ADD:
      return (int64_t)((uint64_t)eval_arena(nodes, nd.l, fuel - 1, v0, v1, v2, v3) +
                       (uint64_t)eval_arena(nodes, nd.r, fuel - 1, v0, v1, v2, v3));
    case E_SUB:
      return (int64_t)((uint64_t)eval_arena(nodes, nd.l, fuel - 1, v0, v1, v2, v3) -
                       (uint64_t)eval_arena(nodes, nd.r, fuel - 1, v0, v1, v2, v3));
    case E_MUL:
      return (int64_t)((uint64_t)eval_arena(nodes, nd.l, fuel - 1, v0, v1, v2, v3) *
                       (uint64_t)eval_arena(nodes, nd.r, fuel - 1, v0, v1, v2, v3));
    case E_XOR:
      return eval_arena(nodes, nd.l, fuel - 1, v0, v1, v2, v3) ^
             eval_arena(nodes, nd.r, fuel - 1, v0, v1, v2, v3);
  }
  return 0;
}

int main(void) {
  ExprArena arena;
  arena.len = 0;
  uint32_t root = build_expr_arena(&arena, 8, 0x123456789abcdef1ULL);
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t i = 0; i < EVALS; i++) {
    int64_t x = (int64_t)i;
    int64_t res = eval_arena(arena.nodes, root, 16, x + 3, x * 5 - 7, x ^ 19, x * 3 + 11);
    h = (h ^ (uint64_t)res) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0014_arena_ast_eval checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
