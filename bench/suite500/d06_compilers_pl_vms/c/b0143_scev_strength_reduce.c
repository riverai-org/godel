#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_LOOPS = 128, PER_LOOP = 64, NI = 8192 };
enum { IR_CONST = 0, IR_IV_PHI = 1, IR_ADD = 2, IR_SUB = 3, IR_MUL = 4, IR_SHL = 5, IR_NONAFF = 6 };
enum { SC_UNK = 0, SC_CONST = 1, SC_AFFINE = 2 };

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

typedef struct { uint8_t op; uint16_t a, b; int64_t imm0, imm1; } LoopOp;
typedef struct { uint8_t tag, reduced; int64_t base, step; } Scev;
typedef struct { LoopOp ops[NI]; Scev scevs[NI]; } ScevPass;

static void sc_build(ScevPass *restrict s, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t lp = 0; lp < N_LOOPS; lp++) {
    size_t base = lp * PER_LOOP;
    for (size_t k = 0; k < 4; k++) {
      rng = splitmix64(rng);
      s->ops[base + k] = (LoopOp){IR_CONST, 0, 0, (int64_t)(rng & 127ULL) + 1, 0};
    }
    for (size_t k = 4; k < 8; k++) {
      rng = splitmix64(rng);
      s->ops[base + k] = (LoopOp){IR_IV_PHI, 0, 0, (int64_t)(rng & 31ULL), (int64_t)((rng >> 8) & 15ULL) + 1};
    }
    for (size_t k = 8; k < PER_LOOP; k++) {
      rng = splitmix64(rng);
      uint64_t sel = rng & 15ULL;
      uint16_t a = (uint16_t)(base + ((size_t)(rng >> 8) % k));
      uint16_t b = (sel >= 8 && sel < 14) ? (uint16_t)(base + ((size_t)(rng >> 16) & 3U))
                                          : (uint16_t)(base + ((size_t)(rng >> 16) % k));
      uint8_t op = sel < 5 ? IR_ADD : (sel < 8 ? IR_SUB : (sel < 12 ? IR_MUL : (sel < 14 ? IR_SHL : IR_NONAFF)));
      s->ops[base + k] = (LoopOp){op, a, b, 0, 0};
    }
  }
}

static uint64_t sc_run(ScevPass *restrict s) {
  uint64_t red_muls = 0, aff_cnt = 0;
  const LoopOp *restrict ops = s->ops;
  Scev *restrict scevs = s->scevs;
  for (size_t i = 0; i < NI; i++) {
    LoopOp ins = ops[i];
    if (ins.op == IR_CONST) scevs[i] = (Scev){SC_CONST, 0, ins.imm0, 0};
    else if (ins.op == IR_IV_PHI) { scevs[i] = (Scev){SC_AFFINE, 0, ins.imm0, ins.imm1}; aff_cnt++; }
    else if (ins.op == IR_NONAFF) scevs[i] = (Scev){SC_UNK, 0, 0, 0};
    else {
      Scev sa = scevs[ins.a], sb = scevs[ins.b];
      if (sa.tag == SC_UNK || sb.tag == SC_UNK) scevs[i] = (Scev){SC_UNK, 0, 0, 0};
      else if (ins.op == IR_ADD) {
        uint8_t tag = (sa.tag == SC_CONST && sb.tag == SC_CONST) ? SC_CONST : SC_AFFINE;
        scevs[i] = (Scev){tag, 0, (int64_t)((uint64_t)sa.base + (uint64_t)sb.base), (int64_t)((uint64_t)sa.step + (uint64_t)sb.step)};
        if (tag == SC_AFFINE) aff_cnt++;
      } else if (ins.op == IR_SUB) {
        uint8_t tag = (sa.tag == SC_CONST && sb.tag == SC_CONST) ? SC_CONST : SC_AFFINE;
        scevs[i] = (Scev){tag, 0, (int64_t)((uint64_t)sa.base - (uint64_t)sb.base), (int64_t)((uint64_t)sa.step - (uint64_t)sb.step)};
        if (tag == SC_AFFINE) aff_cnt++;
      } else if (ins.op == IR_MUL) {
        if (sa.tag == SC_CONST && sb.tag == SC_CONST) {
          scevs[i] = (Scev){SC_CONST, 0, (int64_t)((uint64_t)sa.base * (uint64_t)sb.base), 0};
        } else if (sa.tag == SC_AFFINE && sb.tag == SC_CONST) {
          scevs[i] = (Scev){SC_AFFINE, 1, (int64_t)((uint64_t)sa.base * (uint64_t)sb.base), (int64_t)((uint64_t)sa.step * (uint64_t)sb.base)};
          red_muls++; aff_cnt++;
        } else if (sb.tag == SC_AFFINE && sa.tag == SC_CONST) {
          scevs[i] = (Scev){SC_AFFINE, 1, (int64_t)((uint64_t)sb.base * (uint64_t)sa.base), (int64_t)((uint64_t)sb.step * (uint64_t)sa.base)};
          red_muls++; aff_cnt++;
        } else scevs[i] = (Scev){SC_UNK, 0, 0, 0};
      } else {
        if (sb.tag == SC_CONST) {
          uint64_t sh = (uint64_t)sb.base & 7ULL;
          int64_t bsh = (int64_t)((uint64_t)sa.base << sh);
          int64_t ssh = (int64_t)((uint64_t)sa.step << sh);
          uint8_t red = sa.tag == SC_AFFINE ? 1 : 0;
          if (red) { red_muls++; aff_cnt++; }
          scevs[i] = (Scev){sa.tag, red, bsh, ssh};
        } else scevs[i] = (Scev){SC_UNK, 0, 0, 0};
      }
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < NI; i++) {
    Scev sc = scevs[i];
    uint64_t sig = ((uint64_t)sc.tag * 31ULL) ^ (uint64_t)sc.base ^ ((uint64_t)sc.step << 7) ^ (uint64_t)sc.reduced;
    h = (h ^ sig) * 0x100000001b3ULL;
  }
  return h ^ (red_muls * 0x9e3779b97f4a7c15ULL) ^ (aff_cnt << 12);
}

int main(void) {
  ScevPass *pass = (ScevPass *)calloc(1, sizeof(ScevPass));
  sc_build(pass, 0x2945ce0000000294ULL);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 320; round++) {
    if ((round & 15) == 0) {
      sc_build(pass, 0x2945ce0000000294ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL);
    }
    checksum = (checksum ^ sc_run(pass)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0143_scev_strength_reduce checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(pass);
  return 0;
}
