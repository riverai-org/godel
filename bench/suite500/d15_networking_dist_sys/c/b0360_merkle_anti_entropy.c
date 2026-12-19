#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_LEAVES = 4096, BUCKET_KEYS = 4, TREE_SIZE = 8192 };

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

static inline uint64_t combine_hash(uint64_t left, uint64_t right) {
  uint64_t h = (left ^ 0x9e3779b97f4a7c15ULL) * 0xbf58476d1ce4e5b9ULL;
  h = (h ^ right) * 0x94d049bb133111ebULL;
  return h ^ (h >> 31);
}

typedef struct {
  uint64_t vals[N_LEAVES * BUCKET_KEYS];
  uint32_t vers[N_LEAVES * BUCKET_KEYS];
  uint64_t tree[TREE_SIZE];
} MerkleReplica;

static inline uint64_t hash_leaf(const MerkleReplica *restrict r, size_t leaf) {
  size_t base = leaf * BUCKET_KEYS;
  uint64_t h = 0xcbf29ce484222325ULL ^ (uint64_t)leaf;
  for (size_t k = 0; k < BUCKET_KEYS; k++) {
    h = (h ^ r->vals[base + k] ^ ((uint64_t)r->vers[base + k] << 32)) * 0x100000001b3ULL;
  }
  return h ^ (h >> 29);
}

static void rebuild_full(MerkleReplica *restrict r) {
  for (size_t l = 0; l < N_LEAVES; l++) {
    r->tree[N_LEAVES + l] = hash_leaf(r, l);
  }
  for (size_t idx = N_LEAVES - 1; idx > 0; idx--) {
    r->tree[idx] = combine_hash(r->tree[idx << 1], r->tree[(idx << 1) + 1]);
  }
}

static inline void update_leaf_path(MerkleReplica *restrict r, size_t leaf) {
  size_t idx = N_LEAVES + leaf;
  r->tree[idx] = hash_leaf(r, leaf);
  while (idx > 1) {
    idx >>= 1;
    r->tree[idx] = combine_hash(r->tree[idx << 1], r->tree[(idx << 1) + 1]);
  }
}

static inline void mutate_key(MerkleReplica *restrict r, size_t leaf, size_t sub,
                              uint64_t val, uint32_t ver) {
  size_t pos = leaf * BUCKET_KEYS + sub;
  if (ver >= r->vers[pos]) {
    r->vals[pos] = val;
    r->vers[pos] = ver;
    update_leaf_path(r, leaf);
  }
}

static void sync_replicas(MerkleReplica *restrict a, MerkleReplica *restrict b,
                          uint32_t *restrict stack, uint64_t *restrict out_vis,
                          uint64_t *restrict out_sync) {
  uint64_t vis = 0, synced = 0;
  if (a->tree[1] == b->tree[1]) {
    *out_vis = 1;
    *out_sync = 0;
    return;
  }
  size_t sp = 1;
  stack[0] = 1U;
  while (sp > 0) {
    size_t node = stack[--sp];
    vis++;
    if (a->tree[node] == b->tree[node]) continue;
    if (node >= N_LEAVES) {
      size_t leaf = node - N_LEAVES;
      size_t base = leaf * BUCKET_KEYS;
      for (size_t k = 0; k < BUCKET_KEYS; k++) {
        uint32_t va = a->vers[base + k], vb = b->vers[base + k];
        if (va > vb) {
          b->vers[base + k] = va;
          b->vals[base + k] = a->vals[base + k];
        } else if (vb > va) {
          a->vers[base + k] = vb;
          a->vals[base + k] = b->vals[base + k];
        } else if (a->vals[base + k] > b->vals[base + k]) {
          b->vals[base + k] = a->vals[base + k];
        } else {
          a->vals[base + k] = b->vals[base + k];
        }
      }
      update_leaf_path(a, leaf);
      update_leaf_path(b, leaf);
      synced++;
    } else {
      size_t lc = node << 1;
      size_t rc = lc + 1;
      if (a->tree[rc] != b->tree[rc]) stack[sp++] = (uint32_t)rc;
      if (a->tree[lc] != b->tree[lc]) stack[sp++] = (uint32_t)lc;
    }
  }
  *out_vis = vis;
  *out_sync = synced;
}

int main(void) {
  MerkleReplica *ra = (MerkleReplica *)calloc(1, sizeof(MerkleReplica));
  MerkleReplica *rb = (MerkleReplica *)calloc(1, sizeof(MerkleReplica));
  uint32_t stack[64];
  uint64_t rng = 0x72000720a1710720ULL;
  for (size_t i = 0; i < N_LEAVES * BUCKET_KEYS; i++) {
    rng = splitmix64(rng);
    ra->vals[i] = rng;
    rb->vals[i] = rng;
    ra->vers[i] = 1U;
    rb->vers[i] = 1U;
  }

  uint64_t t0 = clock_ns();
  rebuild_full(ra);
  rebuild_full(rb);
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t total_vis = 0, total_sync = 0;
  uint32_t ver = 2U;
  for (size_t round = 0; round < 2560; round++) {
    for (size_t w = 0; w < 24; w++) {
      rng = splitmix64(rng);
      size_t leaf = (size_t)rng & (N_LEAVES - 1);
      size_t sub = (size_t)(rng >> 12) & (BUCKET_KEYS - 1);
      ver++;
      if (((rng >> 16) & 1ULL) == 0ULL) mutate_key(ra, leaf, sub, rng, ver);
      else mutate_key(rb, leaf, sub, rng, ver);
    }
    if ((round & 63) == 63) {
      rebuild_full(ra);
      rebuild_full(rb);
    }
    uint64_t vis = 0, synced = 0;
    sync_replicas(ra, rb, stack, &vis, &synced);
    total_vis += vis;
    total_sync += synced;
    uint64_t converged = (ra->tree[1] == rb->tree[1]) ? 1ULL : 0ULL;
    checksum = (checksum ^ ra->tree[1] ^ (converged << 48) ^ vis ^ (synced << 16)) * 0x100000001b3ULL;
  }
  checksum = (checksum ^ total_vis ^ (total_sync << 20)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0360_merkle_anti_entropy checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(ra);
  free(rb);
  return 0;
}
