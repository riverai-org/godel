#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { ORDER = 32, HALF = 16, CHILD_STRIDE = 33 };
static const uint32_t NONE_NODE = 0xffffffffU;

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

typedef struct {
  uint8_t *is_leaf;
  uint16_t *nkeys;
  uint32_t *next_leaf;
  uint64_t *keys;
  uint64_t *vals;
  uint32_t *children;
  size_t node_count;
  uint32_t root;
} BPlusTree;

static BPlusTree bpt_new(size_t max_nodes) {
  BPlusTree t;
  t.is_leaf = (uint8_t *)calloc(max_nodes, sizeof(uint8_t));
  t.nkeys = (uint16_t *)calloc(max_nodes, sizeof(uint16_t));
  t.next_leaf = (uint32_t *)malloc(max_nodes * sizeof(uint32_t));
  t.keys = (uint64_t *)calloc(max_nodes * ORDER, sizeof(uint64_t));
  t.vals = (uint64_t *)calloc(max_nodes * ORDER, sizeof(uint64_t));
  t.children = (uint32_t *)malloc(max_nodes * CHILD_STRIDE * sizeof(uint32_t));
  for (size_t i = 0; i < max_nodes; i++) t.next_leaf[i] = NONE_NODE;
  for (size_t i = 0; i < max_nodes * CHILD_STRIDE; i++) t.children[i] = NONE_NODE;
  t.node_count = 1;
  t.root = 0;
  t.is_leaf[0] = 1;
  return t;
}

static void bpt_free(BPlusTree *t) {
  free(t->is_leaf);
  free(t->nkeys);
  free(t->next_leaf);
  free(t->keys);
  free(t->vals);
  free(t->children);
}

static inline void bpt_reset(BPlusTree *restrict t) {
  t->node_count = 1;
  t->root = 0;
  t->is_leaf[0] = 1;
  t->nkeys[0] = 0;
  t->next_leaf[0] = NONE_NODE;
}

static inline uint32_t bpt_alloc(BPlusTree *restrict t, uint8_t leaf) {
  size_t id = t->node_count++;
  t->is_leaf[id] = leaf;
  t->nkeys[id] = 0;
  t->next_leaf[id] = NONE_NODE;
  return (uint32_t)id;
}

static inline size_t lower_bound_node(const BPlusTree *restrict t, size_t node, uint64_t key) {
  const uint64_t *restrict ks = t->keys + node * ORDER;
  size_t lo = 0, hi = t->nkeys[node];
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1);
    if (ks[mid] < key) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

static inline size_t upper_bound_node(const BPlusTree *restrict t, size_t node, uint64_t key) {
  const uint64_t *restrict ks = t->keys + node * ORDER;
  size_t lo = 0, hi = t->nkeys[node];
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1);
    if (ks[mid] <= key) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

static void bpt_insert(BPlusTree *restrict t, uint64_t key, uint64_t val,
                       uint32_t *restrict path, size_t *restrict pos_stack) {
  size_t depth = 0;
  size_t cur = t->root;
  while (!t->is_leaf[cur]) {
    size_t pos = upper_bound_node(t, cur, key);
    path[depth] = (uint32_t)cur;
    pos_stack[depth] = pos;
    depth++;
    cur = t->children[cur * CHILD_STRIDE + pos];
  }

  size_t base = cur * ORDER;
  size_t n = t->nkeys[cur];
  size_t idx = lower_bound_node(t, cur, key);
  if (idx < n && t->keys[base + idx] == key) {
    t->vals[base + idx] = val;
    return;
  }

  if (n < ORDER) {
    for (size_t j = n; j > idx; j--) {
      t->keys[base + j] = t->keys[base + j - 1];
      t->vals[base + j] = t->vals[base + j - 1];
    }
    t->keys[base + idx] = key;
    t->vals[base + idx] = val;
    t->nkeys[cur] = (uint16_t)(n + 1);
    return;
  }

  uint32_t right_id = bpt_alloc(t, 1);
  size_t right = right_id;
  size_t rbase = right * ORDER;
  t->next_leaf[right] = t->next_leaf[cur];
  t->next_leaf[cur] = right_id;

  size_t wi = ORDER;
  size_t ri = ORDER;
  while (wi > HALF) {
    size_t dst_slot = wi - HALF;
    if (idx == ri) {
      t->keys[rbase + dst_slot] = key;
      t->vals[rbase + dst_slot] = val;
    } else {
      ri--;
      t->keys[rbase + dst_slot] = t->keys[base + ri];
      t->vals[rbase + dst_slot] = t->vals[base + ri];
    }
    wi--;
  }
  if (idx == ri) {
    t->keys[rbase] = key;
    t->vals[rbase] = val;
  } else {
    ri--;
    t->keys[rbase] = t->keys[base + ri];
    t->vals[rbase] = t->vals[base + ri];
  }
  if (idx < HALF) {
    for (size_t lj = HALF - 1; lj > idx; lj--) {
      t->keys[base + lj] = t->keys[base + lj - 1];
      t->vals[base + lj] = t->vals[base + lj - 1];
    }
    t->keys[base + idx] = key;
    t->vals[base + idx] = val;
  }
  t->nkeys[cur] = HALF;
  t->nkeys[right] = HALF + 1;

  uint64_t promo_key = t->keys[rbase];
  uint32_t promo_child = right_id;

  while (depth > 0) {
    depth--;
    size_t parent = path[depth];
    size_t ppos = pos_stack[depth];
    size_t pn = t->nkeys[parent];
    size_t pbase = parent * ORDER;
    size_t pcbase = parent * CHILD_STRIDE;

    if (pn < ORDER) {
      for (size_t j = pn; j > ppos; j--) {
        t->keys[pbase + j] = t->keys[pbase + j - 1];
        t->children[pcbase + j + 1] = t->children[pcbase + j];
      }
      t->keys[pbase + ppos] = promo_key;
      t->children[pcbase + ppos + 1] = promo_child;
      t->nkeys[parent] = (uint16_t)(pn + 1);
      return;
    }

    uint32_t rint_id = bpt_alloc(t, 0);
    size_t rint = rint_id;
    size_t ribase = rint * ORDER;
    size_t ricbase = rint * CHILD_STRIDE;

    uint64_t tmp_k[ORDER + 1];
    uint32_t tmp_c[CHILD_STRIDE + 1];
    for (size_t i = 0; i < ppos; i++) tmp_k[i] = t->keys[pbase + i];
    tmp_k[ppos] = promo_key;
    for (size_t i = ppos; i < ORDER; i++) tmp_k[i + 1] = t->keys[pbase + i];
    for (size_t i = 0; i <= ppos; i++) tmp_c[i] = t->children[pcbase + i];
    tmp_c[ppos + 1] = promo_child;
    for (size_t i = ppos + 1; i < CHILD_STRIDE; i++) tmp_c[i + 1] = t->children[pcbase + i];

    for (size_t i = 0; i < HALF; i++) {
      t->keys[pbase + i] = tmp_k[i];
      t->children[pcbase + i] = tmp_c[i];
    }
    t->children[pcbase + HALF] = tmp_c[HALF];
    t->nkeys[parent] = HALF;

    for (size_t i = 0; i < HALF; i++) {
      t->keys[ribase + i] = tmp_k[HALF + 1 + i];
      t->children[ricbase + i] = tmp_c[HALF + 1 + i];
    }
    t->children[ricbase + HALF] = tmp_c[CHILD_STRIDE];
    t->nkeys[rint] = HALF;

    promo_key = tmp_k[HALF];
    promo_child = rint_id;
  }

  uint32_t new_root_id = bpt_alloc(t, 0);
  size_t nr = new_root_id;
  t->keys[nr * ORDER] = promo_key;
  t->children[nr * CHILD_STRIDE] = t->root;
  t->children[nr * CHILD_STRIDE + 1] = promo_child;
  t->nkeys[nr] = 1;
  t->root = new_root_id;
}

static uint64_t bpt_get(const BPlusTree *restrict t, uint64_t key) {
  size_t cur = t->root;
  while (!t->is_leaf[cur]) {
    size_t pos = upper_bound_node(t, cur, key);
    cur = t->children[cur * CHILD_STRIDE + pos];
  }
  size_t idx = lower_bound_node(t, cur, key);
  size_t n = t->nkeys[cur];
  size_t base = cur * ORDER;
  if (idx < n && t->keys[base + idx] == key) return t->vals[base + idx];
  return 0;
}

static uint64_t bpt_range_scan(const BPlusTree *restrict t, uint64_t lo, uint64_t hi) {
  size_t cur = t->root;
  while (!t->is_leaf[cur]) {
    size_t pos = upper_bound_node(t, cur, lo);
    cur = t->children[cur * CHILD_STRIDE + pos];
  }
  size_t idx = lower_bound_node(t, cur, lo);
  uint64_t acc = 0, cnt = 0;
  while (cur != (size_t)NONE_NODE) {
    size_t n = t->nkeys[cur];
    size_t base = cur * ORDER;
    while (idx < n) {
      uint64_t k = t->keys[base + idx];
      if (k > hi) return acc ^ (cnt * 0x9e3779b97f4a7c15ULL);
      acc += (k ^ t->vals[base + idx]);
      cnt++;
      idx++;
    }
    cur = t->next_leaf[cur];
    idx = 0;
  }
  return acc ^ (cnt * 0x9e3779b97f4a7c15ULL);
}

int main(void) {
  const size_t n_ins = 65536;
  const size_t n_get = 65536;
  const size_t n_rng = 2048;
  const size_t max_nodes = 16384;

  uint64_t *ins_keys = (uint64_t *)malloc(n_ins * sizeof(uint64_t));
  uint64_t *ins_vals = (uint64_t *)malloc(n_ins * sizeof(uint64_t));
  uint64_t *get_keys = (uint64_t *)malloc(n_get * sizeof(uint64_t));
  uint64_t *rng_lo = (uint64_t *)malloc(n_rng * sizeof(uint64_t));
  uint64_t *rng_hi = (uint64_t *)malloc(n_rng * sizeof(uint64_t));

  uint64_t rng = 0x51a10051b7ee0051ULL;
  for (size_t i = 0; i < n_ins; i++) {
    rng = splitmix64(rng);
    ins_keys[i] = rng & 0x000fffffULL;
    rng = splitmix64(rng);
    ins_vals[i] = rng;
  }
  for (size_t i = 0; i < n_get; i++) {
    rng = splitmix64(rng);
    get_keys[i] = ((i & 1) == 0) ? ins_keys[(size_t)rng & (n_ins - 1)] : (rng & 0x000fffffULL);
  }
  for (size_t i = 0; i < n_rng; i++) {
    rng = splitmix64(rng);
    uint64_t lo = rng & 0x000f8000ULL;
    rng_lo[i] = lo;
    rng_hi[i] = lo + 4096ULL;
  }

  BPlusTree tree = bpt_new(max_nodes);
  uint32_t path[16];
  size_t pos_stack[16];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 2; round++) {
    bpt_reset(&tree);
    uint64_t delta = (uint64_t)round * 17ULL;
    for (size_t i = 0; i < n_ins; i++) {
      bpt_insert(&tree, ins_keys[i] ^ delta, ins_vals[i] + delta, path, pos_stack);
    }
    uint64_t gacc = 0;
    for (size_t i = 0; i < n_get; i++) {
      gacc = (gacc * 31ULL) ^ bpt_get(&tree, get_keys[i] ^ delta);
    }
    uint64_t racc = 0;
    for (size_t i = 0; i < n_rng; i++) {
      racc += bpt_range_scan(&tree, rng_lo[i], rng_hi[i]);
    }
    checksum = (checksum ^ gacc ^ racc ^ (uint64_t)tree.node_count) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0026_btree_range_scan checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  bpt_free(&tree);
  free(ins_keys);
  free(ins_vals);
  free(get_keys);
  free(rng_lo);
  free(rng_hi);
  return 0;
}
