#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_KEYS = 2048, N_SLOTS = 1024, MAX_SIREAD = 131072, ST_ACTIVE = 0, ST_COMMIT = 1, ST_ABORT = 2 };
static const uint32_t NONE_L = 0xffffffffU;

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
  uint32_t siread_head[N_KEYS];
  uint16_t *sr_txn;
  uint32_t *sr_next;
  size_t sr_top;
  uint16_t last_writer[N_KEYS];
  uint32_t last_write_ts[N_KEYS];
  uint32_t txn_start[N_SLOTS], txn_commit[N_SLOTS];
  uint8_t txn_state[N_SLOTS], in_conflict[N_SLOTS], out_conflict[N_SLOTS];
  uint64_t rw_edges, ssi_aborts, commits;
} SsiTracker;

static void ssi_reset(SsiTracker *restrict s) {
  memset(s->siread_head, 0xff, sizeof(s->siread_head));
  for (size_t k = 0; k < N_KEYS; k++) { s->last_writer[k] = N_SLOTS; s->last_write_ts[k] = 0; }
  memset(s->txn_state, ST_ABORT, sizeof(s->txn_state));
  memset(s->in_conflict, 0, sizeof(s->in_conflict));
  memset(s->out_conflict, 0, sizeof(s->out_conflict));
  s->sr_top = 0;
  s->rw_edges = s->ssi_aborts = s->commits = 0;
}

static inline void ssi_begin(SsiTracker *restrict s, size_t slot, uint32_t ts) {
  s->txn_start[slot] = ts;
  s->txn_commit[slot] = 0xffffffffU;
  s->txn_state[slot] = ST_ACTIVE;
  s->in_conflict[slot] = 0;
  s->out_conflict[slot] = 0;
}

static inline void ssi_record_rw(SsiTracker *restrict s, size_t reader, size_t writer) {
  if (reader == writer || s->txn_state[reader] == ST_ABORT || s->txn_state[writer] == ST_ABORT) return;
  s->out_conflict[reader] = 1;
  s->in_conflict[writer] = 1;
  s->rw_edges++;
  if (s->in_conflict[reader] && s->txn_state[writer] == ST_COMMIT && s->txn_state[reader] == ST_ACTIVE) {
    s->txn_state[reader] = ST_ABORT;
    s->ssi_aborts++;
  }
}

static inline void ssi_on_read(SsiTracker *restrict s, size_t slot, size_t key) {
  if (s->txn_state[slot] != ST_ACTIVE) return;
  if (s->sr_top < MAX_SIREAD) {
    size_t id = s->sr_top++;
    s->sr_txn[id] = (uint16_t)slot;
    s->sr_next[id] = s->siread_head[key];
    s->siread_head[key] = (uint32_t)id;
  }
  size_t w = s->last_writer[key];
  if (w < N_SLOTS && w != slot && s->last_write_ts[key] > s->txn_start[slot]) ssi_record_rw(s, slot, w);
}

static inline void ssi_on_write(SsiTracker *restrict s, size_t slot, size_t key, uint32_t ts) {
  if (s->txn_state[slot] != ST_ACTIVE) return;
  s->last_writer[key] = (uint16_t)slot;
  s->last_write_ts[key] = ts;
  uint32_t cur = s->siread_head[key];
  for (size_t step = 0; step < 32 && cur != NONE_L; step++) {
    size_t r = s->sr_txn[cur];
    if (s->txn_state[r] != ST_ABORT && r != slot && s->txn_start[r] < ts) ssi_record_rw(s, r, slot);
    cur = s->sr_next[cur];
  }
}

static inline void ssi_on_commit(SsiTracker *restrict s, size_t slot, uint32_t ts) {
  if (s->txn_state[slot] != ST_ACTIVE) return;
  if (s->in_conflict[slot] && s->out_conflict[slot]) {
    s->txn_state[slot] = ST_ABORT;
    s->ssi_aborts++;
  } else {
    s->txn_state[slot] = ST_COMMIT;
    s->txn_commit[slot] = ts;
    s->commits++;
  }
}

int main(void) {
  const size_t n_events = 65536;
  uint16_t *ev_slot = (uint16_t *)malloc(n_events * sizeof(uint16_t));
  uint16_t *ev_key = (uint16_t *)malloc(n_events * sizeof(uint16_t));
  uint8_t *ev_kind = (uint8_t *)malloc(n_events);

  uint64_t rng = 0x7655155176551501ULL;
  for (size_t i = 0; i < n_events; i++) {
    rng = splitmix64(rng);
    ev_slot[i] = (uint16_t)(rng & (N_SLOTS - 1));
    ev_key[i] = (uint16_t)((rng >> 12) & (N_KEYS - 1));
    uint64_t r = (rng >> 24) & 15ULL;
    ev_kind[i] = (r < 2ULL) ? 0U : (r < 9ULL ? 1U : (r < 14ULL ? 2U : 3U));
  }

  SsiTracker *ssi = (SsiTracker *)calloc(1, sizeof(SsiTracker));
  ssi->sr_txn = (uint16_t *)malloc(MAX_SIREAD * sizeof(uint16_t));
  ssi->sr_next = (uint32_t *)malloc(MAX_SIREAD * sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 6; round++) {
    ssi_reset(ssi);
    size_t tweak = (round * 29) & (N_KEYS - 1);
    for (size_t t = 0; t < N_SLOTS; t++) ssi_begin(ssi, t, 1);
    uint32_t ts = 2;
    for (size_t i = 0; i < n_events; i++) {
      size_t s = ev_slot[i];
      size_t k = ((size_t)ev_key[i] ^ tweak) & (N_KEYS - 1);
      uint8_t kind = ev_kind[i];
      if (kind == 0) ssi_begin(ssi, s, ts);
      else if (kind == 1) ssi_on_read(ssi, s, k);
      else if (kind == 2) ssi_on_write(ssi, s, k, ts);
      else { ssi_on_commit(ssi, s, ts); ssi_begin(ssi, s, ts + 1U); }
      ts++;
    }
    checksum = (checksum ^ ssi->rw_edges ^ (ssi->ssi_aborts << 16) ^ (ssi->commits << 32)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0040_ssi_antidependency checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(ssi->sr_txn); free(ssi->sr_next); free(ssi);
  free(ev_slot); free(ev_key); free(ev_kind);
  return 0;
}
