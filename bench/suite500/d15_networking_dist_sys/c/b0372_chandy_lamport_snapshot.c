#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  N_NODES = 16,
  CHAN_CAP = 64,
  CHAN_MASK = 63,
  N_SNAPSHOTS = 256,
  MSG_TRANSFER = 0,
  MSG_MARKER = 1
};
static const uint64_t INIT_BAL = 100000ULL;
static const uint64_t TOTAL_SUPPLY = 1600000ULL;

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
  uint8_t kind;
  uint64_t amount;
} ChanMsg;

typedef struct {
  uint64_t balance[N_NODES];
  ChanMsg q_buf[N_NODES * N_NODES * CHAN_CAP];
  uint8_t q_head[N_NODES * N_NODES];
  uint8_t q_tail[N_NODES * N_NODES];
  bool snapped[N_NODES];
  uint64_t snap_bal[N_NODES];
  bool chan_recording[N_NODES * N_NODES];
  bool chan_closed[N_NODES * N_NODES];
  uint64_t chan_in_flight_sum[N_NODES * N_NODES];
  uint64_t invariants_ok;
  uint64_t markers_processed;
  uint64_t transfers_delivered;
} SnapshotSystem;

static inline bool enqueue_msg(SnapshotSystem *restrict s, size_t src, size_t dst, ChanMsg msg) {
  size_t ch = src * N_NODES + dst;
  size_t tail = s->q_tail[ch];
  size_t next_t = (tail + 1) & CHAN_MASK;
  if (next_t == s->q_head[ch]) return false;
  s->q_buf[ch * CHAN_CAP + tail] = msg;
  s->q_tail[ch] = (uint8_t)next_t;
  return true;
}

static void record_local_and_broadcast(SnapshotSystem *restrict s, size_t node) {
  s->snapped[node] = true;
  s->snap_bal[node] = s->balance[node];
  for (size_t src = 0; src < N_NODES; src++) {
    if (src != node) {
      size_t ch = src * N_NODES + node;
      if (!s->chan_closed[ch]) s->chan_recording[ch] = true;
    }
  }
  for (size_t dst = 0; dst < N_NODES; dst++) {
    if (dst != node) (void)enqueue_msg(s, node, dst, (ChanMsg){MSG_MARKER, 0});
  }
}

static inline bool deliver_one(SnapshotSystem *restrict s, size_t src, size_t dst) {
  size_t ch = src * N_NODES + dst;
  size_t head = s->q_head[ch];
  if (head == s->q_tail[ch]) return false;
  ChanMsg msg = s->q_buf[ch * CHAN_CAP + head];
  s->q_head[ch] = (uint8_t)((head + 1) & CHAN_MASK);
  if (msg.kind == MSG_TRANSFER) {
    if (s->chan_recording[ch]) s->chan_in_flight_sum[ch] += msg.amount;
    s->balance[dst] += msg.amount;
    s->transfers_delivered++;
  } else {
    s->markers_processed++;
    if (!s->snapped[dst]) {
      s->chan_closed[ch] = true;
      record_local_and_broadcast(s, dst);
    } else {
      s->chan_recording[ch] = false;
      s->chan_closed[ch] = true;
    }
  }
  return true;
}

static uint64_t run_snapshot_epoch(SnapshotSystem *restrict sys, size_t initiator, uint64_t *restrict rng_p) {
  uint64_t rng = *rng_p;
  memset(sys->snapped, 0, sizeof(sys->snapped));
  memset(sys->snap_bal, 0, sizeof(sys->snap_bal));
  memset(sys->chan_recording, 0, sizeof(sys->chan_recording));
  memset(sys->chan_closed, 0, sizeof(sys->chan_closed));
  memset(sys->chan_in_flight_sum, 0, sizeof(sys->chan_in_flight_sum));

  for (size_t pre = 0; pre < 96; pre++) {
    rng = splitmix64(rng);
    size_t s = (size_t)rng & (N_NODES - 1);
    size_t d = (size_t)(rng >> 8) & (N_NODES - 1);
    if (d == s) d = (s + 1) & (N_NODES - 1);
    uint64_t amt = 1ULL + ((rng >> 16) & 511ULL);
    if (sys->balance[s] >= amt && enqueue_msg(sys, s, d, (ChanMsg){MSG_TRANSFER, amt})) {
      sys->balance[s] -= amt;
    }
  }
  record_local_and_broadcast(sys, initiator);

  for (size_t step = 0; step < 4096; step++) {
    if (step < 300) {
      rng = splitmix64(rng);
      size_t s = (size_t)rng & (N_NODES - 1);
      size_t d = (size_t)(rng >> 8) & (N_NODES - 1);
      if (d == s) d = (s + 1) & (N_NODES - 1);
      uint64_t amt = 1ULL + ((rng >> 16) & 255ULL);
      if (sys->balance[s] >= amt && enqueue_msg(sys, s, d, (ChanMsg){MSG_TRANSFER, amt})) {
        sys->balance[s] -= amt;
      }
    }
    bool any = false;
    for (size_t s = 0; s < N_NODES; s++) {
      size_t start_d = (step + s) & (N_NODES - 1);
      for (size_t off = 0; off < N_NODES; off++) {
        size_t d = (start_d + off) & (N_NODES - 1);
        if (s != d && deliver_one(sys, s, d)) {
          any = true;
          break;
        }
      }
    }
    if (!any) break;
  }

  uint64_t node_sum = 0, chan_sum = 0;
  for (size_t i = 0; i < N_NODES; i++) node_sum += sys->snap_bal[i];
  for (size_t i = 0; i < N_NODES * N_NODES; i++) chan_sum += sys->chan_in_flight_sum[i];
  uint64_t total = node_sum + chan_sum;
  if (total == TOTAL_SUPPLY) sys->invariants_ok++;
  uint64_t snap_h = chan_sum;
  for (size_t i = 0; i < N_NODES; i++) snap_h = (snap_h * 31ULL) ^ sys->snap_bal[i];
  *rng_p = rng;
  return snap_h ^ total;
}

int main(void) {
  SnapshotSystem *sys = (SnapshotSystem *)calloc(1, sizeof(SnapshotSystem));
  for (size_t i = 0; i < N_NODES; i++) sys->balance[i] = INIT_BAL;
  uint64_t rng = 0x74800748c1a00748ULL;

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t ep = 0; ep < N_SNAPSHOTS; ep++) {
    uint64_t h = run_snapshot_epoch(sys, ep & (N_NODES - 1), &rng);
    checksum = (checksum ^ h ^ (uint64_t)ep) * 0x100000001b3ULL;
  }
  checksum = (checksum ^ sys->invariants_ok ^ (sys->markers_processed << 12) ^
              (sys->transfers_delivered << 28)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0372_chandy_lamport_snapshot checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(sys);
  return 0;
}
