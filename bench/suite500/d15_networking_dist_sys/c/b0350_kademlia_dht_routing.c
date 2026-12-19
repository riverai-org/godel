#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  N_PEERS = 512,
  N_BUCKETS = 64,
  K_BUCKET = 8,
  ALPHA = 3,
  SHORTLIST_CAP = 16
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

static inline size_t bucket_index(uint64_t dist) {
  if (dist == 0ULL) return 0;
  return (size_t)(63 - __builtin_clzll(dist));
}

typedef struct {
  uint64_t *node_ids;
  uint16_t *buckets;
  uint8_t *bucket_len;
  uint16_t sl_peer[SHORTLIST_CAP];
  uint64_t sl_dist[SHORTLIST_CAP];
  uint8_t sl_queried[SHORTLIST_CAP];
  size_t sl_len;
} KadOverlay;

static void insert_contact(KadOverlay *restrict o, size_t owner, size_t contact) {
  if (owner == contact) return;
  uint64_t dist = o->node_ids[owner] ^ o->node_ids[contact];
  size_t b = bucket_index(dist);
  size_t bl_idx = owner * N_BUCKETS + b;
  size_t base = bl_idx * K_BUCKET;
  size_t len = o->bucket_len[bl_idx];
  uint16_t c16 = (uint16_t)contact;
  uint16_t *restrict bkt = o->buckets + base;
  for (size_t i = 0; i < len; i++) {
    if (bkt[i] == c16) {
      for (size_t j = i; j + 1 < len; j++) bkt[j] = bkt[j + 1];
      bkt[len - 1] = c16;
      return;
    }
  }
  if (len < K_BUCKET) {
    bkt[len] = c16;
    o->bucket_len[bl_idx] = (uint8_t)(len + 1);
  } else {
    if (((o->node_ids[bkt[0]] ^ o->node_ids[contact]) & 3ULL) == 0ULL) {
      for (size_t j = 0; j < K_BUCKET - 1; j++) bkt[j] = bkt[j + 1];
      bkt[K_BUCKET - 1] = c16;
    }
  }
}

static void add_to_shortlist(KadOverlay *restrict o, size_t peer, uint64_t target) {
  uint16_t p16 = (uint16_t)peer;
  for (size_t i = 0; i < o->sl_len; i++) {
    if (o->sl_peer[i] == p16) return;
  }
  uint64_t dist = o->node_ids[peer] ^ target;
  size_t pos = o->sl_len;
  if (pos == SHORTLIST_CAP) {
    if (dist >= o->sl_dist[SHORTLIST_CAP - 1]) return;
    pos = SHORTLIST_CAP - 1;
  } else {
    o->sl_len = pos + 1;
  }
  while (pos > 0 && dist < o->sl_dist[pos - 1]) {
    o->sl_peer[pos] = o->sl_peer[pos - 1];
    o->sl_dist[pos] = o->sl_dist[pos - 1];
    o->sl_queried[pos] = o->sl_queried[pos - 1];
    pos--;
  }
  o->sl_peer[pos] = p16;
  o->sl_dist[pos] = dist;
  o->sl_queried[pos] = 0;
}

static void probe_peer_table(KadOverlay *restrict o, size_t peer, uint64_t target) {
  uint64_t dist = o->node_ids[peer] ^ target;
  size_t b0 = bucket_index(dist);
  size_t added = 0;
  for (size_t delta = 0; delta < N_BUCKETS && added < K_BUCKET; delta++) {
    if (b0 + delta < N_BUCKETS) {
      size_t bl = peer * N_BUCKETS + (b0 + delta);
      size_t cnt = o->bucket_len[bl];
      const uint16_t *restrict bkt = o->buckets + bl * K_BUCKET;
      for (size_t s = 0; s < cnt; s++) {
        add_to_shortlist(o, bkt[s], target);
        added++;
      }
    }
    if (delta > 0 && delta <= b0 && added < K_BUCKET) {
      size_t bl = peer * N_BUCKETS + (b0 - delta);
      size_t cnt = o->bucket_len[bl];
      const uint16_t *restrict bkt = o->buckets + bl * K_BUCKET;
      for (size_t s = 0; s < cnt; s++) {
        add_to_shortlist(o, bkt[s], target);
        added++;
      }
    }
  }
}

static uint64_t iterative_lookup(KadOverlay *restrict o, size_t start_peer, uint64_t target) {
  o->sl_len = 0;
  add_to_shortlist(o, start_peer, target);
  uint64_t hops = 0;
  for (size_t round = 0; round < 10; round++) {
    size_t batch[ALPHA];
    size_t batch_n = 0;
    for (size_t i = 0; i < o->sl_len; i++) {
      if (!o->sl_queried[i]) {
        o->sl_queried[i] = 1;
        batch[batch_n++] = o->sl_peer[i];
        if (batch_n == ALPHA) break;
      }
    }
    if (batch_n == 0) break;
    hops += (uint64_t)batch_n;
    for (size_t k = 0; k < batch_n; k++) {
      probe_peer_table(o, batch[k], target);
    }
  }
  uint64_t res = hops;
  size_t lim = o->sl_len < K_BUCKET ? o->sl_len : K_BUCKET;
  for (size_t i = 0; i < lim; i++) {
    res = (res * 31ULL) ^ (o->sl_dist[i] + (uint64_t)o->sl_peer[i]);
  }
  return res;
}

int main(void) {
  KadOverlay o;
  o.node_ids = (uint64_t *)malloc(N_PEERS * sizeof(uint64_t));
  o.buckets = (uint16_t *)malloc(N_PEERS * N_BUCKETS * K_BUCKET * sizeof(uint16_t));
  o.bucket_len = (uint8_t *)calloc(N_PEERS * N_BUCKETS, sizeof(uint8_t));
  memset(o.buckets, 0xff, N_PEERS * N_BUCKETS * K_BUCKET * sizeof(uint16_t));
  o.sl_len = 0;

  uint64_t seed = 0x0703babe12345678ULL;
  for (size_t i = 0; i < N_PEERS; i++) {
    seed = splitmix64(seed);
    o.node_ids[i] = seed;
  }

  uint64_t rng = 0x70300703deadbeefULL;
  uint64_t t0 = clock_ns();
  for (size_t p = 0; p < N_PEERS; p++) {
    for (size_t j = 0; j < 40; j++) {
      rng = splitmix64(rng);
      size_t c = (size_t)rng & (N_PEERS - 1);
      insert_contact(&o, p, c);
    }
  }

  uint64_t checksum = 0xcbf29ce484222325ULL;
  const size_t n_lookups = 3500;
  for (size_t q = 0; q < n_lookups; q++) {
    rng = splitmix64(rng);
    size_t start = (size_t)rng & (N_PEERS - 1);
    rng = splitmix64(rng);
    uint64_t target = ((q & 3) == 0) ? o.node_ids[(size_t)rng & (N_PEERS - 1)] : rng;
    uint64_t h = iterative_lookup(&o, start, target);
    if (o.sl_len > 0) insert_contact(&o, start, o.sl_peer[0]);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0350_kademlia_dht_routing checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(o.node_ids);
  free(o.buckets);
  free(o.bucket_len);
  return 0;
}
