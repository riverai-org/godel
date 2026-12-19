#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  TBL24_LEN = 16777216,
  MAX_TBL8_GROUPS = 4096,
  TBL8_LEN = 1048576,
  N_ROUTES = 6144,
  N_LOOKUPS = 1048576
};
static const uint16_t EXT_FLAG = 0x8000U;
static const uint16_t NH_MASK = 0x7fffU;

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
  uint16_t *tbl24;
  uint16_t *tbl8;
  size_t tbl8_used;
} Dir248Fib;

static uint16_t alloc_tbl8(Dir248Fib *restrict f, uint16_t base_nh) {
  size_t g = f->tbl8_used;
  if (g >= MAX_TBL8_GROUPS) return 0;
  f->tbl8_used = g + 1;
  uint16_t *restrict dst = f->tbl8 + g * 256;
  for (size_t i = 0; i < 256; i++) dst[i] = base_nh;
  return (uint16_t)(g | EXT_FLAG);
}

static void insert_route(Dir248Fib *restrict f, uint32_t ip, uint8_t plen, uint16_t nh) {
  uint16_t nh_clean = nh & NH_MASK;
  if (plen == 0) return;
  if (plen <= 24) {
    uint32_t shift = (uint32_t)(24 - plen);
    uint32_t mask = (shift == 0U) ? 0U : ((1U << shift) - 1U);
    size_t start = (size_t)((ip >> 8) & ~mask);
    size_t end = start + (size_t)(1U << shift);
    uint16_t *restrict t24 = f->tbl24;
    for (size_t idx = start; idx < end; idx++) {
      if ((t24[idx] & EXT_FLAG) == 0) t24[idx] = nh_clean;
    }
  } else {
    size_t idx24 = (size_t)(ip >> 8);
    uint16_t ent = f->tbl24[idx24];
    if ((ent & EXT_FLAG) == 0) {
      ent = alloc_tbl8(f, ent);
      if (ent == 0) return;
      f->tbl24[idx24] = ent;
    }
    size_t grp = ent & NH_MASK;
    uint32_t shift8 = (uint32_t)(32 - plen);
    uint32_t mask8 = (shift8 == 0U) ? 0U : ((1U << shift8) - 1U);
    size_t low8 = (size_t)((ip & 0xffU) & ~mask8);
    size_t cnt8 = (size_t)(1U << shift8);
    uint16_t *restrict dst = f->tbl8 + grp * 256 + low8;
    for (size_t j = 0; j < cnt8; j++) dst[j] = nh_clean;
  }
}

static inline uint16_t fib_lookup(const Dir248Fib *restrict f, uint32_t ip) {
  uint16_t ent = f->tbl24[ip >> 8];
  if ((ent & EXT_FLAG) == 0) return ent;
  size_t grp = ent & NH_MASK;
  return f->tbl8[(grp << 8) + (ip & 0xffU)];
}

int main(void) {
  uint32_t *r_ip = (uint32_t *)malloc(N_ROUTES * sizeof(uint32_t));
  uint8_t *r_len = (uint8_t *)malloc(N_ROUTES);
  uint16_t *r_nh = (uint16_t *)malloc(N_ROUTES * sizeof(uint16_t));
  uint32_t *pkts = (uint32_t *)malloc(N_LOOKUPS * sizeof(uint32_t));
  uint64_t rng = 0x72100721d1240721ULL;
  for (size_t i = 0; i < N_ROUTES; i++) {
    rng = splitmix64(rng);
    r_ip[i] = (uint32_t)rng;
    uint64_t p = ((i & 3) == 3) ? (25ULL + ((rng >> 32) & 7ULL)) : (12ULL + ((rng >> 32) % 13ULL));
    r_len[i] = (uint8_t)p;
    r_nh[i] = (uint16_t)(1ULL + ((rng >> 40) & 4095ULL));
  }
  for (size_t i = 0; i < N_LOOKUPS; i++) {
    rng = splitmix64(rng);
    if ((i & 1) == 0) {
      size_t ri = (size_t)(rng >> 16) % N_ROUTES;
      pkts[i] = (r_ip[ri] & 0xffffff00U) | ((uint32_t)rng & 0xffU);
    } else {
      pkts[i] = (uint32_t)rng;
    }
  }

  Dir248Fib fib;
  fib.tbl24 = (uint16_t *)calloc(TBL24_LEN, sizeof(uint16_t));
  fib.tbl8 = (uint16_t *)calloc(TBL8_LEN, sizeof(uint16_t));
  fib.tbl8_used = 0;

  uint64_t t0 = clock_ns();
  for (size_t plen = 12; plen <= 32; plen++) {
    uint8_t p8 = (uint8_t)plen;
    for (size_t i = 0; i < N_ROUTES; i++) {
      if (r_len[i] == p8) insert_route(&fib, r_ip[i], p8, r_nh[i]);
    }
  }
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t hits = 0;
  for (size_t i = 0; i < N_LOOKUPS; i++) {
    uint16_t nh = fib_lookup(&fib, pkts[i]);
    if (nh != 0) hits++;
    checksum = (checksum ^ ((uint64_t)nh + (uint64_t)i)) * 0x100000001b3ULL;
  }
  checksum = (checksum ^ hits ^ ((uint64_t)fib.tbl8_used << 24)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0361_ipv4_dir24_8_lpm checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(fib.tbl24);
  free(fib.tbl8);
  free(r_ip);
  free(r_len);
  free(r_nh);
  free(pkts);
  return 0;
}
