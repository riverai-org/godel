#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0377_perceus_rc_reuse`): Perceus reference-counting and in-place reuse simulator. */

enum {
  MAX_NODES = 32768,
  TREE_N = 2048,
  ROUNDS = 24
};

static const uint32_t NIL = 0xffffffffU;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t x) {
  uint64_t z = x + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

typedef struct {
  uint32_t rc;
  uint32_t key;
  uint64_t val;
  uint32_t left;
  uint32_t right;
} RcNode;

typedef struct {
  RcNode nodes[MAX_NODES];
  uint32_t free_stack[MAX_NODES];
  uint32_t drop_stack[MAX_NODES];
  size_t free_top;
  uint64_t reuse_hits;
  uint64_t fresh_allocs;
  uint64_t freed_nodes;
} PerceusHeap;

static void heap_reset(PerceusHeap *restrict h) {
  h->free_top = MAX_NODES;
  for (size_t i = 0; i < MAX_NODES; i++) {
    h->free_stack[i] = (uint32_t)(MAX_NODES - 1 - i);
    h->nodes[i].rc = 0;
  }
  h->reuse_hits = 0;
  h->fresh_allocs = 0;
  h->freed_nodes = 0;
}

static inline uint32_t heap_dup(PerceusHeap *restrict h, uint32_t id) {
  if (id != NIL) h->nodes[id].rc++;
  return id;
}

static inline uint32_t heap_alloc(PerceusHeap *restrict h, uint32_t token, uint32_t key,
                                  uint64_t val, uint32_t left, uint32_t right) {
  uint32_t id = token;
  if (id != NIL) {
    h->reuse_hits++;
  } else {
    if (h->free_top == 0) return NIL;
    id = h->free_stack[--h->free_top];
    h->fresh_allocs++;
  }
  h->nodes[id] = (RcNode){1U, key, val, left, right};
  return id;
}

static void heap_drop(PerceusHeap *restrict h, uint32_t root) {
  if (root == NIL) return;
  size_t sp = 0;
  h->drop_stack[sp++] = root;
  while (sp > 0) {
    uint32_t cur = h->drop_stack[--sp];
    uint32_t rc = h->nodes[cur].rc;
    if (rc > 1U) {
      h->nodes[cur].rc = rc - 1U;
    } else if (rc == 1U) {
      uint32_t l = h->nodes[cur].left;
      uint32_t r = h->nodes[cur].right;
      h->nodes[cur].rc = 0;
      h->free_stack[h->free_top++] = cur;
      h->freed_nodes++;
      if (l != NIL && sp < MAX_NODES) h->drop_stack[sp++] = l;
      if (r != NIL && sp < MAX_NODES) h->drop_stack[sp++] = r;
    }
  }
}

static inline uint32_t heap_drop_reuse(PerceusHeap *restrict h, uint32_t id, uint32_t *restrict lo,
                                       uint32_t *restrict ro) {
  uint32_t l = h->nodes[id].left;
  uint32_t r = h->nodes[id].right;
  *lo = l;
  *ro = r;
  if (h->nodes[id].rc == 1U) {
    return id;
  }
  heap_dup(h, l);
  heap_dup(h, r);
  h->nodes[id].rc--;
  return NIL;
}

static uint32_t heap_update_path(PerceusHeap *restrict h, uint32_t root, uint32_t target_key,
                                 uint64_t delta) {
  uint32_t path[64];
  uint8_t dirs[64];
  size_t depth = 0;
  uint32_t cur = root;
  while (cur != NIL && depth < 63) {
    path[depth] = cur;
    uint32_t k = h->nodes[cur].key;
    if (target_key == k) {
      dirs[depth++] = 2;
      break;
    } else if (target_key < k) {
      dirs[depth++] = 0;
      cur = h->nodes[cur].left;
    } else {
      dirs[depth++] = 1;
      cur = h->nodes[cur].right;
    }
  }
  if (depth == 0) return heap_alloc(h, NIL, target_key, delta, NIL, NIL);
  uint32_t rebuilt = cur;
  for (size_t i = depth; i > 0; i--) {
    uint32_t nid = path[i - 1];
    uint32_t k = h->nodes[nid].key;
    uint64_t v = h->nodes[nid].val;
    uint8_t d = dirs[i - 1];
    uint32_t l = NIL, r = NIL;
    uint32_t tok = heap_drop_reuse(h, nid, &l, &r);
    if (d == 2) {
      rebuilt = heap_alloc(h, tok, k, v ^ delta, l, r);
    } else if (d == 0) {
      uint32_t nl = (rebuilt == NIL && i == depth) ? heap_alloc(h, NIL, target_key, delta, NIL, NIL)
                                                   : rebuilt;
      rebuilt = heap_alloc(h, tok, k, v + 1ULL, nl, r);
    } else {
      uint32_t nr = (rebuilt == NIL && i == depth) ? heap_alloc(h, NIL, target_key, delta, NIL, NIL)
                                                   : rebuilt;
      rebuilt = heap_alloc(h, tok, k, v + 1ULL, l, nr);
    }
  }
  return rebuilt;
}

static uint64_t heap_fold_tree(const PerceusHeap *restrict h, uint32_t root,
                               uint32_t *restrict stack) {
  if (root == NIL) return 0;
  size_t sp = 0;
  stack[sp++] = root;
  uint64_t acc = 0xcbf29ce484222325ULL;
  while (sp > 0) {
    uint32_t c = stack[--sp];
    RcNode nd = h->nodes[c];
    acc = (acc ^ (nd.val + (uint64_t)nd.key + ((uint64_t)nd.rc << 32))) * 0x100000001b3ULL;
    if (nd.right != NIL) stack[sp++] = nd.right;
    if (nd.left != NIL) stack[sp++] = nd.left;
  }
  return acc;
}

static uint64_t run_perceus_round(PerceusHeap *restrict h, uint32_t *restrict stack, uint64_t seed) {
  heap_reset(h);
  uint64_t rng = seed;
  uint32_t root = NIL;
  for (size_t i = 0; i < TREE_N; i++) {
    rng = splitmix64(rng);
    uint32_t k = (uint32_t)(rng >> 16) & 0x3ffffU;
    root = heap_update_path(h, root, k, rng + (uint64_t)i);
  }
  uint32_t snap = NIL;
  uint64_t hash = 0x517cc1b727220a95ULL;
  for (size_t step = 0; step < 4000; step++) {
    rng = splitmix64(rng);
    if ((step & 255U) == 0U) {
      heap_drop(h, snap);
      snap = heap_dup(h, root);
    } else if ((step & 255U) == 128U) {
      heap_drop(h, snap);
      snap = NIL;
    }
    uint32_t k = (uint32_t)(rng >> 16) & 0x3ffffU;
    root = heap_update_path(h, root, k, rng);
    if ((step & 511U) == 511U) {
      hash = (hash ^ heap_fold_tree(h, root, stack)) * 0x100000001b3ULL;
    }
  }
  uint64_t fin = heap_fold_tree(h, root, stack);
  heap_drop(h, snap);
  heap_drop(h, root);
  return hash ^ fin ^ h->reuse_hits ^ (h->fresh_allocs << 16) ^ (h->freed_nodes << 32);
}

int main(void) {
  PerceusHeap *heap = (PerceusHeap *)calloc(1, sizeof(PerceusHeap));
  uint32_t *stack = (uint32_t *)malloc(MAX_NODES * sizeof(uint32_t));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x756f112233445566ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_perceus_round(heap, stack, 0x75600001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0377_perceus_rc_reuse checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(stack);
  free(heap);
  return 0;
}
