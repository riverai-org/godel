#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_PC = 128, MAX_STK = 16, N_LOC = 8 };
enum { TY_BOT = 0, TY_I32 = 1, TY_I64 = 2, TY_F64 = 3, TY_REF = 4, TY_TOP = 5 };
enum {
  BC_CONST_I32 = 0, BC_CONST_I64 = 1, BC_CONST_F64 = 2, BC_NEW_REF = 3,
  BC_ADD_I32 = 4, BC_ADD_I64 = 5, BC_ADD_F64 = 6, BC_DUP = 7, BC_POP = 8,
  BC_LOAD_LOC = 9, BC_STORE_LOC = 10, BC_IF_EQZ = 11, BC_GOTO = 12, BC_RET_I32 = 13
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

static inline uint8_t ty_join(uint8_t a, uint8_t b) {
  if (a == TY_BOT) return b;
  if (b == TY_BOT) return a;
  return a == b ? a : TY_TOP;
}

typedef struct { uint8_t op, arg; } BcInsn;

typedef struct {
  BcInsn code[MAX_PC];
  size_t n_code;
  uint8_t visited[MAX_PC], stk_h[MAX_PC], in_wl[MAX_PC];
  uint8_t stk_ty[MAX_PC * MAX_STK], loc_ty[MAX_PC * N_LOC];
  uint8_t wl[MAX_PC * 4], cur_stk[MAX_STK], cur_loc[N_LOC];
} BytecodeVerifier;

static void bv_build(BytecodeVerifier *restrict b, uint64_t seed0, bool bug) {
  uint64_t rng = seed0;
  size_t pc = 0;
  b->code[pc++] = (BcInsn){BC_CONST_I32, 0}; b->code[pc++] = (BcInsn){BC_STORE_LOC, 0};
  b->code[pc++] = (BcInsn){BC_CONST_I64, 0}; b->code[pc++] = (BcInsn){BC_STORE_LOC, 1};
  b->code[pc++] = (BcInsn){BC_CONST_F64, 0}; b->code[pc++] = (BcInsn){BC_STORE_LOC, 2};
  b->code[pc++] = (BcInsn){BC_NEW_REF, 0};   b->code[pc++] = (BcInsn){BC_STORE_LOC, 3};
  for (size_t g = 0; g < 8 && pc + 14 < MAX_PC; g++) {
    rng = splitmix64(rng);
    size_t hdr = pc;
    b->code[pc++] = (BcInsn){BC_LOAD_LOC, 0};
    size_t br_pc = pc++;
    b->code[br_pc] = (BcInsn){BC_IF_EQZ, 0};
    uint64_t kind = rng & 3ULL;
    if (kind == 0) {
      b->code[pc++] = (BcInsn){BC_LOAD_LOC, 0}; b->code[pc++] = (BcInsn){BC_CONST_I32, 1};
      b->code[pc++] = (BcInsn){BC_ADD_I32, 0}; b->code[pc++] = (BcInsn){BC_STORE_LOC, 0};
    } else if (kind == 1) {
      b->code[pc++] = (BcInsn){BC_LOAD_LOC, 1}; b->code[pc++] = (BcInsn){BC_CONST_I64, 1};
      b->code[pc++] = (BcInsn){(bug && g == 4) ? BC_ADD_I32 : BC_ADD_I64, 0};
      b->code[pc++] = (BcInsn){BC_STORE_LOC, 1};
    } else if (kind == 2) {
      b->code[pc++] = (BcInsn){BC_LOAD_LOC, 2}; b->code[pc++] = (BcInsn){BC_DUP, 0};
      b->code[pc++] = (BcInsn){BC_ADD_F64, 0}; b->code[pc++] = (BcInsn){BC_STORE_LOC, 2};
    } else {
      b->code[pc++] = (BcInsn){BC_LOAD_LOC, 3}; b->code[pc++] = (BcInsn){BC_DUP, 0};
      b->code[pc++] = (BcInsn){BC_POP, 0}; b->code[pc++] = (BcInsn){BC_STORE_LOC, 3};
    }
    if (g & 1U) b->code[pc++] = (BcInsn){BC_GOTO, (uint8_t)hdr};
    b->code[br_pc].arg = (uint8_t)pc;
  }
  b->code[pc++] = (BcInsn){BC_LOAD_LOC, 0};
  b->code[pc++] = (BcInsn){BC_RET_I32, 0};
  b->n_code = pc;
}

static bool bv_merge(BytecodeVerifier *restrict b, size_t tgt, size_t sp, size_t *restrict tail) {
  if (tgt >= b->n_code) return false;
  size_t sb = tgt * MAX_STK, lb = tgt * N_LOC;
  if (!b->visited[tgt]) {
    b->visited[tgt] = 1; b->stk_h[tgt] = (uint8_t)sp;
    memcpy(b->stk_ty + sb, b->cur_stk, sp);
    memcpy(b->loc_ty + lb, b->cur_loc, N_LOC);
    b->in_wl[tgt] = 1; b->wl[(*tail)++] = (uint8_t)tgt;
    return true;
  }
  if (b->stk_h[tgt] != sp) return false;
  bool ch = false;
  for (size_t i = 0; i < sp; i++) {
    uint8_t nt = ty_join(b->stk_ty[sb + i], b->cur_stk[i]);
    if (nt != b->stk_ty[sb + i]) { b->stk_ty[sb + i] = nt; ch = true; }
  }
  for (size_t l = 0; l < N_LOC; l++) {
    uint8_t nt = ty_join(b->loc_ty[lb + l], b->cur_loc[l]);
    if (nt != b->loc_ty[lb + l]) { b->loc_ty[lb + l] = nt; ch = true; }
  }
  if (ch && !b->in_wl[tgt]) { b->in_wl[tgt] = 1; b->wl[(*tail)++] = (uint8_t)tgt; }
  return true;
}

static uint64_t bv_verify(BytecodeVerifier *restrict b) {
  memset(b->visited, 0, b->n_code);
  memset(b->in_wl, 0, b->n_code);
  memset(b->stk_h, 0, b->n_code);
  memset(b->stk_ty, TY_BOT, b->n_code * MAX_STK);
  memset(b->loc_ty, TY_BOT, b->n_code * N_LOC);
  b->visited[0] = 1; b->in_wl[0] = 1; b->wl[0] = 0;
  size_t head = 0, tail = 1;
  uint64_t ok = 1, steps = 0;

  while (head < tail) {
    size_t pc = b->wl[head++];
    b->in_wl[pc] = 0;
    steps++;
    size_t sp = b->stk_h[pc];
    memcpy(b->cur_stk, b->stk_ty + pc * MAX_STK, sp);
    memcpy(b->cur_loc, b->loc_ty + pc * N_LOC, N_LOC);
    BcInsn ins = b->code[pc];
    bool ft = true;
    size_t jt = MAX_PC;
    if (ins.op <= BC_NEW_REF) {
      if (sp >= MAX_STK) { ok = 0; break; }
      b->cur_stk[sp++] = (uint8_t)(ins.op + 1);
    } else if (ins.op <= BC_ADD_F64) {
      uint8_t w = (uint8_t)(ins.op - 3);
      if (sp < 2 || b->cur_stk[sp - 1] != w || b->cur_stk[sp - 2] != w) { ok = 0; break; }
      sp--; b->cur_stk[sp - 1] = w;
    } else if (ins.op == BC_DUP) {
      if (sp == 0 || sp >= MAX_STK) { ok = 0; break; }
      b->cur_stk[sp] = b->cur_stk[sp - 1]; sp++;
    } else if (ins.op == BC_POP) {
      if (sp == 0) { ok = 0; break; }
      sp--;
    } else if (ins.op == BC_LOAD_LOC) {
      uint8_t lt = b->cur_loc[ins.arg];
      if (sp >= MAX_STK || lt == TY_BOT) { ok = 0; break; }
      b->cur_stk[sp++] = lt;
    } else if (ins.op == BC_STORE_LOC) {
      if (sp == 0) { ok = 0; break; }
      b->cur_loc[ins.arg] = b->cur_stk[--sp];
    } else if (ins.op == BC_IF_EQZ) {
      if (sp == 0 || b->cur_stk[sp - 1] != TY_I32) { ok = 0; break; }
      sp--; jt = ins.arg;
    } else if (ins.op == BC_GOTO) {
      ft = false; jt = ins.arg;
    } else {
      ft = false;
      if (sp == 0 || b->cur_stk[sp - 1] != TY_I32) { ok = 0; break; }
    }
    if (ft && !bv_merge(b, pc + 1, sp, &tail)) { ok = 0; break; }
    if (jt < MAX_PC && !bv_merge(b, jt, sp, &tail)) { ok = 0; break; }
  }
  uint64_t vc = 0;
  for (size_t i = 0; i < b->n_code; i++) if (b->visited[i]) vc++;
  return (ok << 48) ^ (steps * 0x9e3779b97f4a7c15ULL) ^ (vc * 31ULL);
}

int main(void) {
  BytecodeVerifier *bv = (BytecodeVerifier *)calloc(1, sizeof(BytecodeVerifier));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 9600; round++) {
    bv_build(bv, 0x298bc0ef00000298ULL + (uint64_t)round * 0x517cc1b727220a95ULL, (round & 7U) == 7U);
    checksum = (checksum ^ bv_verify(bv)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0147_bytecode_verifier checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(bv);
  return 0;
}
