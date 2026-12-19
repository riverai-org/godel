#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  OP_LD_ABS_B = 0x30,
  OP_LD_ABS_H = 0x28,
  OP_LD_ABS_W = 0x20,
  OP_LD_IND_H = 0x48,
  OP_LDX_MSH_B = 0xb1,
  OP_LD_MEM = 0x60,
  OP_ST_MEM = 0x02,
  OP_ALU_ADD_K = 0x04,
  OP_ALU_AND_K = 0x54,
  OP_ALU_XOR_K = 0xa4,
  OP_ALU_RSH_K = 0x74,
  OP_JMP_JEQ_K = 0x15,
  OP_JMP_JGT_K = 0x25,
  OP_JMP_JSET_K = 0x45,
  OP_RET_K = 0x06,
  OP_RET_A = 0x16,
  PKT_SIZE = 64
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

typedef struct {
  uint16_t code[24];
  uint8_t jt[24];
  uint8_t jf[24];
  uint32_t k[24];
  size_t len;
} BpfProgram;

static void build_tcp_http_filter(BpfProgram *restrict p) {
  p->code[0] = OP_LD_ABS_H; p->k[0] = 12;
  p->code[1] = OP_JMP_JEQ_K; p->jt[1] = 0; p->jf[1] = 19; p->k[1] = 0x0800;
  p->code[2] = OP_LD_ABS_B; p->k[2] = 23;
  p->code[3] = OP_JMP_JEQ_K; p->jt[3] = 0; p->jf[3] = 17; p->k[3] = 6;
  p->code[4] = OP_LD_ABS_H; p->k[4] = 20;
  p->code[5] = OP_JMP_JSET_K; p->jt[5] = 15; p->jf[5] = 0; p->k[5] = 0x1fff;
  p->code[6] = OP_LD_ABS_W; p->k[6] = 26;
  p->code[7] = OP_ST_MEM; p->k[7] = 0;
  p->code[8] = OP_LDX_MSH_B; p->k[8] = 14;
  p->code[9] = OP_LD_IND_H; p->k[9] = 16;
  p->code[10] = OP_ST_MEM; p->k[10] = 1;
  p->code[11] = OP_JMP_JEQ_K; p->jt[11] = 2; p->jf[11] = 0; p->k[11] = 443;
  p->code[12] = OP_JMP_JEQ_K; p->jt[12] = 1; p->jf[12] = 0; p->k[12] = 80;
  p->code[13] = OP_JMP_JGT_K; p->jt[13] = 0; p->jf[13] = 7; p->k[13] = 1024;
  p->code[14] = OP_LD_IND_H; p->k[14] = 26;
  p->code[15] = OP_JMP_JSET_K; p->jt[15] = 0; p->jf[15] = 5; p->k[15] = 0x0012;
  p->code[16] = OP_LD_MEM; p->k[16] = 0;
  p->code[17] = OP_ALU_XOR_K; p->k[17] = 0x5a5a1234U;
  p->code[18] = OP_ALU_RSH_K; p->k[18] = 3;
  p->code[19] = OP_ALU_ADD_K; p->k[19] = 7;
  p->code[20] = OP_RET_A;
  p->code[21] = OP_RET_K; p->k[21] = 0;
  p->len = 22;
}

static bool bpf_verify(const BpfProgram *restrict p) {
  if (p->len == 0 || p->len > 64) return false;
  uint16_t mem_init = 0;
  for (size_t pc = 0; pc < p->len; pc++) {
    uint16_t op = p->code[pc];
    if (op == OP_ST_MEM) {
      if (p->k[pc] >= 16U) return false;
      mem_init |= (uint16_t)(1U << p->k[pc]);
    } else if (op == OP_LD_MEM) {
      if (p->k[pc] >= 16U || (mem_init & (uint16_t)(1U << p->k[pc])) == 0) return false;
    } else if (op == OP_JMP_JEQ_K || op == OP_JMP_JGT_K || op == OP_JMP_JSET_K) {
      if (pc + 1 + p->jt[pc] >= p->len || pc + 1 + p->jf[pc] >= p->len) return false;
    } else if (op == OP_ALU_RSH_K) {
      if (p->k[pc] >= 32U) return false;
    }
  }
  uint16_t last = p->code[p->len - 1];
  return last == OP_RET_K || last == OP_RET_A;
}

static inline uint32_t bpf_run(const BpfProgram *restrict p, const uint8_t *restrict pkt) {
  uint32_t acc_a = 0, reg_x = 0, mem0 = 0, mem1 = 0;
  size_t pc = 0;
  for (size_t step = 0; step < 32 && pc < p->len; step++) {
    uint16_t op = p->code[pc];
    uint32_t kv = p->k[pc];
    switch (op) {
      case OP_LD_ABS_B:
        if (kv >= PKT_SIZE) return 0;
        acc_a = pkt[kv];
        pc++;
        break;
      case OP_LD_ABS_H:
        if (kv + 1 >= PKT_SIZE) return 0;
        acc_a = ((uint32_t)pkt[kv] << 8) | (uint32_t)pkt[kv + 1];
        pc++;
        break;
      case OP_LD_ABS_W:
        if (kv + 3 >= PKT_SIZE) return 0;
        acc_a = ((uint32_t)pkt[kv] << 24) | ((uint32_t)pkt[kv + 1] << 16) |
                ((uint32_t)pkt[kv + 2] << 8) | (uint32_t)pkt[kv + 3];
        pc++;
        break;
      case OP_LDX_MSH_B:
        if (kv >= PKT_SIZE) return 0;
        reg_x = ((uint32_t)pkt[kv] & 0x0fU) << 2;
        pc++;
        break;
      case OP_LD_IND_H: {
        size_t off = (size_t)(reg_x + kv);
        if (off + 1 >= PKT_SIZE) return 0;
        acc_a = ((uint32_t)pkt[off] << 8) | (uint32_t)pkt[off + 1];
        pc++;
        break;
      }
      case OP_ST_MEM:
        if (kv == 0) mem0 = acc_a;
        else mem1 = acc_a;
        pc++;
        break;
      case OP_LD_MEM:
        acc_a = (kv == 0) ? mem0 : mem1;
        pc++;
        break;
      case OP_ALU_XOR_K: acc_a ^= kv; pc++; break;
      case OP_ALU_RSH_K: acc_a >>= kv; pc++; break;
      case OP_ALU_ADD_K: acc_a += kv; pc++; break;
      case OP_ALU_AND_K: acc_a &= kv; pc++; break;
      case OP_JMP_JEQ_K: pc += 1 + ((acc_a == kv) ? p->jt[pc] : p->jf[pc]); break;
      case OP_JMP_JGT_K: pc += 1 + ((acc_a > kv) ? p->jt[pc] : p->jf[pc]); break;
      case OP_JMP_JSET_K: pc += 1 + (((acc_a & kv) != 0) ? p->jt[pc] : p->jf[pc]); break;
      case OP_RET_A: return acc_a;
      default: return kv;
    }
  }
  return 0;
}

int main(void) {
  BpfProgram prog = {0};
  build_tcp_http_filter(&prog);
  const size_t pool_n = 4096;
  uint8_t *pkts = (uint8_t *)calloc(pool_n * PKT_SIZE, 1);
  uint64_t rng = 0x72400724b9f00724ULL;
  for (size_t i = 0; i < pool_n; i++) {
    rng = splitmix64(rng);
    uint8_t *p = pkts + i * PKT_SIZE;
    int is_ipv4 = (rng & 7ULL) != 0ULL;
    p[12] = is_ipv4 ? 0x08 : 0x86;
    p[13] = is_ipv4 ? 0x00 : 0xdd;
    p[14] = 0x45;
    p[20] = (((rng >> 4) & 31ULL) == 0ULL) ? 0x01 : 0x40;
    p[21] = 0;
    p[23] = (((rng >> 10) & 3ULL) != 0ULL) ? 6 : 17;
    p[26] = (uint8_t)((rng >> 16) & 0xffULL);
    p[27] = (uint8_t)((rng >> 24) & 0xffULL);
    p[28] = (uint8_t)((rng >> 32) & 0xffULL);
    p[29] = (uint8_t)((rng >> 40) & 0xffULL);
    uint64_t psel = (rng >> 48) & 3ULL;
    uint16_t dport = (psel == 0ULL) ? 443 : ((psel == 1ULL) ? 80 : ((psel == 2ULL) ? 8080 : 22));
    p[36] = (uint8_t)(dport >> 8);
    p[37] = (uint8_t)(dport & 0xff);
    p[46] = 0x50;
    p[47] = (((rng >> 52) & 3ULL) != 0ULL) ? 0x12 : 0x04;
  }

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t verified_ok = 0;
  for (size_t v = 0; v < 64; v++) {
    if (bpf_verify(&prog)) verified_ok++;
  }
  uint64_t accepted = 0;
  for (size_t round = 0; round < 64; round++) {
    for (size_t i = 0; i < pool_n; i++) {
      uint32_t ret = bpf_run(&prog, pkts + i * PKT_SIZE);
      if (ret != 0U) accepted++;
      checksum = (checksum ^ ((uint64_t)ret + (uint64_t)round)) * 0x100000001b3ULL;
    }
  }
  checksum = (checksum ^ accepted ^ (verified_ok << 32)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0362_cbpf_verifier_vm checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(pkts);
  return 0;
}
