#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { WIN_SIZE = 64, WIN_MASK = 63, N_LINKS = 16, N_TICKS = 24576, RTO_TICKS = 8 };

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
  bool bad_state;
  uint64_t snd_base;
  uint64_t snd_nxt;
  uint64_t rcv_base;
  bool snd_acked[WIN_SIZE];
  uint32_t snd_age[WIN_SIZE];
  bool rcv_got[WIN_SIZE];
  uint64_t rcv_hash[WIN_SIZE];
  uint64_t tx_frames;
  uint64_t retx_frames;
  uint64_t delivered;
  uint64_t bad_ticks;
  uint64_t stream_hash;
} SrArqLink;

static inline bool channel_drop(SrArqLink *restrict l, uint64_t r) {
  uint64_t roll = r & 255ULL;
  uint64_t drop_roll = (r >> 8) & 255ULL;
  if (!l->bad_state) {
    if (roll < 3ULL) l->bad_state = true;
    return drop_roll < 1ULL;
  }
  l->bad_ticks++;
  if (roll < 48ULL) l->bad_state = false;
  return drop_roll < 192ULL;
}

static inline void deliver_frame(SrArqLink *restrict l, uint64_t seq, uint64_t pay) {
  if (seq >= l->rcv_base && seq < l->rcv_base + WIN_SIZE) {
    size_t slot = (size_t)seq & WIN_MASK;
    l->rcv_got[slot] = true;
    l->rcv_hash[slot] = pay;
    for (size_t adv = 0; adv < WIN_SIZE; adv++) {
      size_t bs = (size_t)l->rcv_base & WIN_MASK;
      if (!l->rcv_got[bs]) break;
      l->rcv_got[bs] = false;
      l->stream_hash = (l->stream_hash ^ l->rcv_hash[bs] ^ l->rcv_base) * 0x100000001b3ULL;
      l->rcv_base++;
      l->delivered++;
    }
  }
}

static inline uint64_t link_tick(SrArqLink *restrict l, uint64_t rng) {
  size_t sent = 0;
  size_t inflight = (size_t)(l->snd_nxt - l->snd_base);
  for (size_t off = 0; off < inflight; off++) {
    uint64_t seq = l->snd_base + off;
    size_t slot = (size_t)seq & WIN_MASK;
    if (!l->snd_acked[slot]) {
      l->snd_age[slot]++;
      if (l->snd_age[slot] >= RTO_TICKS && sent < 4) {
        l->snd_age[slot] = 0;
        l->retx_frames++;
        l->tx_frames++;
        sent++;
        rng = splitmix64(rng);
        if (!channel_drop(l, rng)) {
          deliver_frame(l, seq, splitmix64(seq ^ 0x5a5a5a5a12345678ULL));
          if (((rng >> 20) & 31ULL) != 0ULL) l->snd_acked[slot] = true;
        }
      }
    }
  }
  while (sent < 4 && (l->snd_nxt - l->snd_base) < WIN_SIZE) {
    uint64_t seq = l->snd_nxt++;
    size_t slot = (size_t)seq & WIN_MASK;
    l->snd_acked[slot] = false;
    l->snd_age[slot] = 0;
    l->tx_frames++;
    sent++;
    rng = splitmix64(rng);
    if (!channel_drop(l, rng)) {
      deliver_frame(l, seq, splitmix64(seq ^ 0x5a5a5a5a12345678ULL));
      if (((rng >> 20) & 31ULL) != 0ULL) l->snd_acked[slot] = true;
    }
  }
  while (l->snd_base < l->snd_nxt) {
    size_t bs = (size_t)l->snd_base & WIN_MASK;
    if (!l->snd_acked[bs]) break;
    l->snd_acked[bs] = false;
    l->snd_base++;
  }
  return rng;
}

int main(void) {
  SrArqLink *links = (SrArqLink *)calloc(N_LINKS, sizeof(SrArqLink));
  for (size_t i = 0; i < N_LINKS; i++) links[i].stream_hash = 0xcbf29ce484222325ULL;
  uint64_t rng = 0x73900739a2a00739ULL;

  uint64_t t0 = clock_ns();
  for (size_t tk = 0; tk < N_TICKS; tk++) {
    for (size_t l = 0; l < N_LINKS; l++) rng = link_tick(&links[l], rng);
  }
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < N_LINKS; i++) {
    checksum = (checksum ^ links[i].stream_hash ^ links[i].delivered ^
                (links[i].retx_frames << 16) ^ (links[i].bad_ticks << 32)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0370_gilbert_elliott_sr_arq checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(links);
  return 0;
}
