#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  BF_END = 0,
  BF_ADD = 1,
  BF_MOVE = 2,
  BF_JZ = 3,
  BF_JNZ = 4,
  BF_CLEAR = 5,
  BF_MUL_ADD = 6,
  BF_OUT = 7,
  TAPE_MASK = 4095
};

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

typedef struct {
  uint8_t *op;
  int32_t *arg;
  int32_t *aux;
  size_t len;
} BfIr;

static void compile_bf(const uint8_t *restrict src, size_t n, BfIr *restrict ir,
                       size_t *restrict bstack) {
  ir->len = 0;
  size_t bsp = 0;
  size_t i = 0;
  while (i < n) {
    uint8_t ch = src[i];
    if (ch == '+' || ch == '-') {
      int32_t delta = 0;
      while (i < n && (src[i] == '+' || src[i] == '-')) {
        delta += (src[i] == '+') ? 1 : -1;
        i++;
      }
      if (delta != 0) {
        size_t p = ir->len++;
        ir->op[p] = BF_ADD;
        ir->arg[p] = delta;
        ir->aux[p] = 0;
      }
    } else if (ch == '>' || ch == '<') {
      int32_t shift = 0;
      while (i < n && (src[i] == '>' || src[i] == '<')) {
        shift += (src[i] == '>') ? 1 : -1;
        i++;
      }
      if (shift != 0) {
        size_t p = ir->len++;
        ir->op[p] = BF_MOVE;
        ir->arg[p] = shift;
        ir->aux[p] = 0;
      }
    } else if (ch == '[') {
      bstack[bsp++] = ir->len;
      size_t p = ir->len++;
      ir->op[p] = BF_JZ;
      ir->arg[p] = 0;
      ir->aux[p] = 0;
      i++;
    } else if (ch == ']') {
      size_t open_idx = bstack[--bsp];
      size_t body_len = ir->len - open_idx - 1;
      if (body_len == 1 && ir->op[open_idx + 1] == BF_ADD && (ir->arg[open_idx + 1] & 1) != 0) {
        ir->len--;
        ir->op[open_idx] = BF_CLEAR;
        ir->arg[open_idx] = 0;
      } else if (body_len == 4 &&
                 ir->op[open_idx + 1] == BF_ADD &&
                 ir->arg[open_idx + 1] == -1 &&
                 ir->op[open_idx + 2] == BF_MOVE &&
                 ir->op[open_idx + 3] == BF_ADD &&
                 ir->op[open_idx + 4] == BF_MOVE &&
                 ir->arg[open_idx + 2] + ir->arg[open_idx + 4] == 0) {
        int32_t off = ir->arg[open_idx + 2];
        int32_t fac = ir->arg[open_idx + 3];
        ir->len -= 4;
        ir->op[open_idx] = BF_MUL_ADD;
        ir->arg[open_idx] = off;
        ir->aux[open_idx] = fac;
      } else {
        size_t close_idx = ir->len;
        ir->arg[open_idx] = (int32_t)(close_idx + 1);
        size_t p = ir->len++;
        ir->op[p] = BF_JNZ;
        ir->arg[p] = (int32_t)(open_idx + 1);
        ir->aux[p] = 0;
      }
      i++;
    } else if (ch == '.') {
      size_t p = ir->len++;
      ir->op[p] = BF_OUT;
      ir->arg[p] = 0;
      ir->aux[p] = 0;
      i++;
    } else {
      i++;
    }
  }
  size_t p = ir->len++;
  ir->op[p] = BF_END;
  ir->arg[p] = 0;
  ir->aux[p] = 0;
}

static uint64_t exec_bf(const BfIr *restrict ir, uint8_t *restrict tape, uint8_t seed_byte) {
  memset(tape, 0, TAPE_MASK + 1);
  tape[0] = seed_byte;
  const uint8_t *restrict ops = ir->op;
  const int32_t *restrict args = ir->arg;
  const int32_t *restrict aux = ir->aux;
  size_t ptr = 0;
  size_t pc = 0;
  uint64_t out_hash = 0xcbf29ce484222325ULL;
  for (;;) {
    uint8_t op = ops[pc];
    int32_t arg = args[pc];
    switch (op) {
      case BF_ADD: tape[ptr] = (uint8_t)(tape[ptr] + (uint8_t)arg); pc++; break;
      case BF_MOVE: ptr = (size_t)((int32_t)ptr + arg) & TAPE_MASK; pc++; break;
      case BF_JZ: pc = (tape[ptr] == 0) ? (size_t)arg : pc + 1; break;
      case BF_JNZ: pc = (tape[ptr] != 0) ? (size_t)arg : pc + 1; break;
      case BF_CLEAR: tape[ptr] = 0; pc++; break;
      case BF_MUL_ADD: {
        uint8_t v = tape[ptr];
        if (v != 0) {
          size_t dst = (size_t)((int32_t)ptr + arg) & TAPE_MASK;
          tape[dst] = (uint8_t)(tape[dst] + (uint8_t)(v * (uint8_t)aux[pc]));
          tape[ptr] = 0;
        }
        pc++;
        break;
      }
      case BF_OUT:
        out_hash = (out_hash ^ (uint64_t)tape[ptr]) * 0x100000001b3ULL;
        pc++;
        break;
      default: {
        uint64_t acc = out_hash;
        for (size_t k = 0; k < 64; k++) {
          acc = (acc ^ (uint64_t)tape[k]) * 0x9e3779b97f4a7c15ULL;
        }
        return acc;
      }
    }
  }
}

int main(void) {
  const char *src =
      "[->>>+++<<<]>>>[-<+++++>]<"
      "++++++[>++++++++++[>++++++++++<-]<-]>>"
      "[->+>+<<]>>[-<<+>>]<."
      "++++++[>++++++++[>++++++++++[->+>+<<]>[-<+>]>+<<<-]<-]"
      ">>>.[->++<]>.[->+++<]>.[-]<<<"
      "++++++++[>++++++++[>+++++++[->+>+<<]>>[-<<+>>]<<<-]<-]>>>.";
  size_t slen = strlen(src);
  BfIr ir;
  ir.op = (uint8_t *)malloc(256);
  ir.arg = (int32_t *)malloc(256 * sizeof(int32_t));
  ir.aux = (int32_t *)malloc(256 * sizeof(int32_t));
  ir.len = 0;
  size_t bstack[64];
  uint8_t *tape = (uint8_t *)malloc(TAPE_MASK + 1);

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 10; round++) {
    compile_bf((const uint8_t *)src, slen, &ir, bstack);
    uint64_t h = exec_bf(&ir, tape, (uint8_t)((round * 7 + 13) & 255));
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0124_bf_rle_interp checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(ir.op);
  free(ir.arg);
  free(ir.aux);
  free(tape);
  return 0;
}
