#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { OP_ADD = 0, OP_SUB = 1, OP_AND = 2, OP_OR = 3, OP_XOR = 4, OP_SHR1 = 5, OP_SHL1 = 6, N_OPS = 7 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint8_t eval_op8(uint8_t op, uint8_t a, uint8_t b) {
  switch (op) {
    case OP_ADD: return (uint8_t)(a + b);
    case OP_SUB: return (uint8_t)(a - b);
    case OP_AND: return (uint8_t)(a & b);
    case OP_OR: return (uint8_t)(a | b);
    case OP_XOR: return (uint8_t)(a ^ b);
    case OP_SHR1: return (uint8_t)(a >> 1);
    default: return (uint8_t)(a << 1);
  }
}

static inline uint64_t eval_fp(uint8_t op, uint64_t fa, uint64_t fb) {
  if (op == OP_AND) return fa & fb;
  if (op == OP_OR) return fa | fb;
  if (op == OP_XOR) return fa ^ fb;
  if (op == OP_SHR1) return (fa >> 1) & 0x7f7f7f7f7f7f7f7fULL;
  if (op == OP_SHL1) return (fa << 1) & 0xfefefefefefefefeULL;
  uint64_t out = 0;
  for (size_t lane = 0; lane < 8; lane++) {
    uint64_t sh = lane * 8ULL;
    uint8_t a = (uint8_t)((fa >> sh) & 255ULL);
    uint8_t b = (uint8_t)((fb >> sh) & 255ULL);
    uint8_t r = (op == OP_ADD) ? (uint8_t)(a + b) : (uint8_t)(a - b);
    out |= ((uint64_t)r << sh);
  }
  return out;
}

static inline uint8_t eval_target(size_t tid, uint8_t x, uint8_t y) {
  switch (tid) {
    case 0: return (uint8_t)(x & (uint8_t)(x - 1));
    case 1: return (uint8_t)(x & (uint8_t)(0 - x));
    case 2: return (uint8_t)((x & y) + ((x ^ y) >> 1));
    case 3: return (uint8_t)(x | (uint8_t)(x + 1));
    case 4: return (uint8_t)((uint8_t)(x + 1) & (uint8_t)(x ^ 255));
    default: return (uint8_t)((x ^ y) & x);
  }
}

static bool verify_exh(size_t tid, uint32_t enc1, uint8_t op2, size_t a2, size_t b2) {
  uint8_t op1 = (uint8_t)((enc1 >> 8) & 15U);
  size_t a1 = (enc1 >> 4) & 15U, b1 = enc1 & 15U;
  for (size_t ix = 0; ix < 16; ix++) {
    uint8_t x = (uint8_t)((ix * 17) & 255);
    for (size_t iy = 0; iy < 4; iy++) {
      uint8_t y = (uint8_t)((ix * 7 + iy * 61) & 255);
      uint8_t regs[6] = {x, y, 0, 1, 255, 0};
      regs[5] = eval_op8(op1, regs[a1], regs[b1]);
      if (eval_op8(op2, regs[a2], regs[b2]) != eval_target(tid, x, y)) return false;
    }
  }
  return true;
}

static uint64_t search_round(const uint8_t *restrict tx, const uint8_t *restrict ty, uint8_t rot) {
  uint8_t rx[8], ry[8];
  uint64_t base[5] = {0, 0, 0, 0x0101010101010101ULL, 0xffffffffffffffffULL};
  for (size_t i = 0; i < 8; i++) {
    rx[i] = (uint8_t)(tx[i] + rot);
    ry[i] = (uint8_t)(ty[i] ^ rot);
    base[0] |= ((uint64_t)rx[i] << (i * 8));
    base[1] |= ((uint64_t)ry[i] << (i * 8));
  }
  uint64_t target_fp[6];
  uint64_t fp_xor = 0;
  for (size_t tid = 0; tid < 6; tid++) {
    uint64_t tfp = 0;
    for (size_t i = 0; i < 8; i++) tfp |= ((uint64_t)eval_target(tid, rx[i], ry[i]) << (i * 8));
    target_fp[tid] = tfp;
    fp_xor ^= tfp;
  }
  uint64_t d1_fp[512];
  uint32_t d1_enc[512];
  size_t d1_len = 0;
  for (size_t op1 = 0; op1 < N_OPS; op1++) {
    size_t bm = op1 >= 5 ? 1 : 5;
    for (size_t a1 = 0; a1 < 5; a1++) {
      for (size_t b1 = 0; b1 < bm; b1++) {
        d1_fp[d1_len] = eval_fp((uint8_t)op1, base[a1], base[b1]);
        d1_enc[d1_len] = (uint32_t)((op1 << 8) | (a1 << 4) | b1);
        d1_len++;
      }
    }
  }
  uint64_t hits = 0, h = 0xcbf29ce484222325ULL;
  for (size_t i1 = 0; i1 < d1_len; i1++) {
    uint64_t t1_fp = d1_fp[i1];
    uint32_t enc1 = d1_enc[i1];
    for (size_t op2 = 0; op2 < N_OPS; op2++) {
      size_t bm = op2 >= 5 ? 1 : 6;
      for (size_t a2 = 0; a2 < 6; a2++) {
        uint64_t fa = a2 < 5 ? base[a2] : t1_fp;
        for (size_t b2 = 0; b2 < bm; b2++) {
          if (a2 < 5 && b2 < 5) continue;
          uint64_t fb = b2 < 5 ? base[b2] : t1_fp;
          uint64_t fp2 = eval_fp((uint8_t)op2, fa, fb);
          for (size_t tid = 0; tid < 6; tid++) {
            if (fp2 == target_fp[tid] && verify_exh(tid, enc1, (uint8_t)op2, a2, b2)) {
              hits++;
              uint64_t sig = ((uint64_t)tid << 24) | ((uint64_t)enc1 << 12) | ((uint64_t)op2 << 6) | ((uint64_t)a2 << 3) | (uint64_t)b2;
              h = (h ^ sig) * 0x100000001b3ULL;
            }
          }
        }
      }
    }
  }
  return h ^ (hits * 0x9e3779b97f4a7c15ULL) ^ fp_xor;
}

int main(void) {
  const uint8_t tx[8] = {0, 1, 255, 128, 85, 170, 37, 194};
  const uint8_t ty[8] = {0, 255, 1, 127, 170, 85, 194, 37};
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 240; round++) {
    checksum = (checksum ^ search_round(tx, ty, (uint8_t)((round * 13) & 255))) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0135_peephole_superopt checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
