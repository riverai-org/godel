#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static const uint32_t MIN_DEPTH = 4;
static const uint32_t MAX_DEPTH = 15;
static const uint32_t STRETCH_DEPTH = 16;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

typedef struct Node {
  struct Node *left;
  struct Node *right;
} Node;

static Node *make_tree(uint32_t depth) {
  Node *n = (Node *)malloc(sizeof(Node));
  if (depth == 0) {
    n->left = NULL;
    n->right = NULL;
  } else {
    n->left = make_tree(depth - 1);
    n->right = make_tree(depth - 1);
  }
  return n;
}

static uint64_t item_check(const Node *n) {
  if (n->left == NULL) return 1;
  return 1ULL + item_check(n->left) + item_check(n->right);
}

static void free_tree(Node *n) {
  if (n->left != NULL) {
    free_tree(n->left);
    free_tree(n->right);
  }
  free(n);
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) {
  return (h ^ v) * FNV_PRIME;
}

static uint64_t run_binary_trees(void) {
  uint64_t h = FNV_OFFSET;
  Node *stretch = make_tree(STRETCH_DEPTH);
  h = fnv_u64(h, item_check(stretch));
  free_tree(stretch);

  Node *long_lived = make_tree(MAX_DEPTH);
  for (uint32_t depth = MIN_DEPTH; depth <= MAX_DEPTH; depth += 2) {
    uint32_t shift = MAX_DEPTH - depth + MIN_DEPTH;
    uint64_t iterations = 1ULL << shift;
    uint64_t check = 0;
    for (uint64_t i = 0; i < iterations; i++) {
      Node *t = make_tree(depth);
      check += item_check(t);
      free_tree(t);
    }
    h = fnv_u64(h, check);
  }
  h = fnv_u64(h, item_check(long_lived));
  free_tree(long_lived);
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_binary_trees();
  uint64_t t1 = clock_ns();
  printf("RESULT b0006_binary_trees checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
