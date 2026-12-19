#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { PKT_SIZE = 64, POOL_N = 4096, CT_CAP = 8192, CT_MASK = 8191 };
static const uint32_t NAT_PUB_IP = 0xcb007101U;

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

static inline uint16_t rd16(const uint8_t *restrict b, size_t off) {
  return (uint16_t)(((uint16_t)b[off] << 8) | (uint16_t)b[off + 1]);
}

static inline uint32_t rd32(const uint8_t *restrict b, size_t off) {
  return ((uint32_t)b[off] << 24) | ((uint32_t)b[off + 1] << 16) |
         ((uint32_t)b[off + 2] << 8) | (uint32_t)b[off + 3];
}

static inline void wr16(uint8_t *restrict b, size_t off, uint16_t v) {
  b[off] = (uint8_t)(v >> 8);
  b[off + 1] = (uint8_t)(v & 0xffU);
}

static inline void wr32(uint8_t *restrict b, size_t off, uint32_t v) {
  b[off] = (uint8_t)(v >> 24);
  b[off + 1] = (uint8_t)((v >> 16) & 0xffU);
  b[off + 2] = (uint8_t)((v >> 8) & 0xffU);
  b[off + 3] = (uint8_t)(v & 0xffU);
}

static inline uint16_t inet_csum(const uint8_t *restrict b, size_t off, size_t len) {
  uint32_t sum = 0;
  size_t i = 0;
  while (i + 1 < len) {
    sum += rd16(b, off + i);
    i += 2;
  }
  if (i < len) sum += ((uint32_t)b[off + i] << 8);
  while (sum >> 16) sum = (sum & 0xffffU) + (sum >> 16);
  return (uint16_t)(~sum);
}

typedef struct {
  uint32_t k_src[CT_CAP];
  uint32_t k_dst[CT_CAP];
  uint64_t k_ports_proto[CT_CAP];
  uint16_t nat_port[CT_CAP];
  uint32_t pkt_cnt[CT_CAP];
  uint8_t used[CT_CAP];
  uint16_t next_port;
  uint64_t csum_ok;
  uint64_t translated;
} NatConntrack;

static inline uint16_t lookup_or_insert(NatConntrack *restrict ct, uint32_t src, uint32_t dst,
                                        uint16_t sp, uint16_t dp, uint8_t proto) {
  uint64_t pp = ((uint64_t)sp << 32) | ((uint64_t)dp << 16) | (uint64_t)proto;
  uint64_t h = ((((uint64_t)src << 32) | (uint64_t)dst) ^ pp) * 0x9e3779b97f4a7c15ULL;
  size_t slot = (size_t)(h >> 35) & CT_MASK;
  for (size_t p = 0; p < 32; p++) {
    if (!ct->used[slot]) {
      ct->used[slot] = 1;
      ct->k_src[slot] = src;
      ct->k_dst[slot] = dst;
      ct->k_ports_proto[slot] = pp;
      uint16_t np = ct->next_port;
      ct->next_port = (np >= 61000U) ? 32768U : (uint16_t)(np + 1U);
      ct->nat_port[slot] = np;
      ct->pkt_cnt[slot] = 1;
      return np;
    }
    if (ct->k_src[slot] == src && ct->k_dst[slot] == dst && ct->k_ports_proto[slot] == pp) {
      ct->pkt_cnt[slot]++;
      return ct->nat_port[slot];
    }
    slot = (slot + 1) & CT_MASK;
  }
  return 32768U;
}

static inline uint64_t process_frame(NatConntrack *restrict ct, uint8_t *restrict buf) {
  if (rd16(buf, 12) != 0x0800U) return 0ULL;
  size_t ip_off = 14;
  uint8_t ver_ihl = buf[ip_off];
  if ((ver_ihl >> 4) != 4) return 0ULL;
  size_t ihl = (size_t)(ver_ihl & 0x0fU) * 4;
  if (ihl < 20 || 14 + ihl + 8 > PKT_SIZE) return 0ULL;
  if (inet_csum(buf, ip_off, ihl) != 0) return 0ULL;
  ct->csum_ok++;
  uint8_t proto = buf[ip_off + 9];
  if (proto != 6 && proto != 17) return 0ULL;
  uint32_t src_ip = rd32(buf, ip_off + 12);
  uint32_t dst_ip = rd32(buf, ip_off + 16);
  size_t l4_off = ip_off + ihl;
  uint16_t src_port = rd16(buf, l4_off);
  uint16_t dst_port = rd16(buf, l4_off + 2);
  uint16_t mapped_port = lookup_or_insert(ct, src_ip, dst_ip, src_port, dst_port, proto);

  wr32(buf, ip_off + 12, NAT_PUB_IP);
  wr16(buf, l4_off, mapped_port);
  wr16(buf, ip_off + 10, 0);
  uint16_t new_ip_csum = inet_csum(buf, ip_off, ihl);
  wr16(buf, ip_off + 10, new_ip_csum);
  ct->translated++;

  uint64_t tag = ((uint64_t)mapped_port << 16) | (uint64_t)new_ip_csum;
  wr32(buf, ip_off + 12, src_ip);
  wr16(buf, l4_off, src_port);
  wr16(buf, ip_off + 10, 0);
  wr16(buf, ip_off + 10, inet_csum(buf, ip_off, ihl));
  return tag;
}

int main(void) {
  uint8_t *pkts = (uint8_t *)calloc(POOL_N * PKT_SIZE, 1);
  uint64_t rng = 0x725007251a700725ULL;
  for (size_t i = 0; i < POOL_N; i++) {
    rng = splitmix64(rng);
    uint8_t *p = pkts + i * PKT_SIZE;
    p[12] = 0x08; p[13] = 0x00;
    p[14] = 0x45; p[16] = 0; p[17] = 50; p[22] = 64;
    p[23] = ((rng & 1ULL) == 0ULL) ? 6 : 17;
    uint64_t flow = rng & 1023ULL;
    uint32_t sip = 0x0a000000U | ((uint32_t)flow + 1U);
    uint32_t dip = 0xc6336400U | ((uint32_t)(rng >> 16) & 0xffU);
    wr32(p, 26, sip);
    wr32(p, 30, dip);
    wr16(p, 24, 0);
    wr16(p, 24, inet_csum(p, 14, 20));
    wr16(p, 34, (uint16_t)(10000ULL + (flow & 511ULL)));
    wr16(p, 36, ((flow & 1ULL) == 0ULL) ? 443 : 53);
  }

  NatConntrack *ct = (NatConntrack *)calloc(1, sizeof(NatConntrack));
  ct->next_port = 32768U;

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 96; round++) {
    for (size_t i = 0; i < POOL_N; i++) {
      uint64_t tag = process_frame(ct, pkts + i * PKT_SIZE);
      checksum = (checksum ^ (tag + (uint64_t)round)) * 0x100000001b3ULL;
    }
  }
  uint64_t used_flows = 0;
  for (size_t i = 0; i < CT_CAP; i++) if (ct->used[i]) used_flows++;
  checksum = (checksum ^ ct->csum_ok ^ (ct->translated << 20) ^ used_flows) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0363_pkt_parser_nat_conntrack checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(ct);
  free(pkts);
  return 0;
}
