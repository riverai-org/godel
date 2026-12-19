#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0398_dwarf_eh_cfa_unwind`): DWARF `.eh_frame` CFA bytecode stack unwinder. */

enum {
  N_FDES = 128,
  N_REGS = 16,
  BYTECODE_CAP = 8192,
  STACK_DEPTH = 8,
  DW_CFA_ADVANCE_LOC = 0x40,
  DW_CFA_OFFSET = 0x80,
  DW_CFA_NOP = 0x00,
  DW_CFA_ADVANCE_LOC1 = 0x02,
  DW_CFA_REMEMBER_STATE = 0x0a,
  DW_CFA_RESTORE_STATE = 0x0b,
  DW_CFA_DEF_CFA = 0x0c,
  DW_CFA_DEF_CFA_REG = 0x0d,
  DW_CFA_DEF_CFA_OFF = 0x0e,
  ROUNDS = 100
};

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t x) {
  uint64_t z = x + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline size_t encode_uleb128(uint8_t *restrict buf, size_t pos, uint64_t v) {
  for (int i = 0; i < 10; i++) {
    uint8_t b = (uint8_t)(v & 0x7fULL);
    v >>= 7;
    if (v != 0ULL) b |= 0x80U;
    buf[pos++] = b;
    if (v == 0ULL) break;
  }
  return pos;
}

static inline uint64_t decode_uleb128(const uint8_t *restrict buf, size_t *restrict pos_io,
                                      size_t end) {
  size_t pos = *pos_io;
  uint64_t res = 0, shift = 0;
  for (int i = 0; i < 10 && pos < end; i++) {
    uint8_t b = buf[pos++];
    res |= (uint64_t)(b & 0x7fU) << shift;
    if ((b & 0x80U) == 0) break;
    shift += 7;
  }
  *pos_io = pos;
  return res;
}

typedef struct {
  uint64_t pc_begin;
  uint32_t pc_range;
  uint32_t insns_off;
  uint16_t insns_len;
} FdeMeta;

typedef struct {
  uint8_t cfa_reg;
  int32_t cfa_off;
  int32_t reg_off[N_REGS];
} CfaRow;

typedef struct {
  FdeMeta fdes[N_FDES];
  uint8_t bytecode[BYTECODE_CAP];
  size_t bc_len;
  CfaRow state_stack[STACK_DEPTH];
  uint64_t unwound_frames;
} EhUnwinder;

static void eh_build(EhUnwinder *restrict u, uint64_t seed) {
  uint64_t rng = seed;
  uint64_t pc = 0x00401000ULL;
  size_t pos = 0;
  for (size_t f = 0; f < N_FDES; f++) {
    rng = splitmix64(rng);
    size_t start = pos;
    uint64_t frame_slots = (((rng >> 8) & 15ULL) + 4ULL) * 2ULL;
    u->bytecode[pos++] = DW_CFA_ADVANCE_LOC | 4U;
    u->bytecode[pos++] = DW_CFA_DEF_CFA;
    pos = encode_uleb128(u->bytecode, pos, 31ULL);
    pos = encode_uleb128(u->bytecode, pos, frame_slots * 8ULL);
    u->bytecode[pos++] = DW_CFA_OFFSET | 14U;
    pos = encode_uleb128(u->bytecode, pos, 2ULL);
    u->bytecode[pos++] = DW_CFA_OFFSET | 15U;
    pos = encode_uleb128(u->bytecode, pos, 1ULL);
    u->bytecode[pos++] = DW_CFA_ADVANCE_LOC | 8U;
    u->bytecode[pos++] = DW_CFA_DEF_CFA_REG;
    pos = encode_uleb128(u->bytecode, pos, 14ULL);
    uint8_t save_reg = (uint8_t)(((rng >> 16) & 7ULL) + 4ULL);
    u->bytecode[pos++] = (uint8_t)(DW_CFA_OFFSET | save_reg);
    pos = encode_uleb128(u->bytecode, pos, 3ULL);
    u->bytecode[pos++] = DW_CFA_REMEMBER_STATE;
    u->bytecode[pos++] = DW_CFA_ADVANCE_LOC1;
    u->bytecode[pos++] = 48;
    u->bytecode[pos++] = DW_CFA_DEF_CFA_OFF;
    pos = encode_uleb128(u->bytecode, pos, 0ULL);
    u->bytecode[pos++] = DW_CFA_ADVANCE_LOC | 16U;
    u->bytecode[pos++] = DW_CFA_RESTORE_STATE;
    u->bytecode[pos++] = DW_CFA_NOP;
    uint32_t range = 128U + ((uint32_t)(rng >> 24) & 127U);
    u->fdes[f] = (FdeMeta){pc, range, (uint32_t)start, (uint16_t)(pos - start)};
    pc += (uint64_t)range + 16ULL;
  }
  u->bc_len = pos;
  u->unwound_frames = 0;
}

static inline bool eh_find_fde(const EhUnwinder *restrict u, uint64_t pc, size_t *restrict out) {
  size_t lo = 0, hi = N_FDES;
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1);
    FdeMeta f = u->fdes[mid];
    if (pc < f.pc_begin) hi = mid;
    else if (pc >= f.pc_begin + (uint64_t)f.pc_range) lo = mid + 1;
    else { *out = mid; return true; }
  }
  return false;
}

static CfaRow eh_eval_cfa(EhUnwinder *restrict u, size_t fde_idx, uint64_t target_pc) {
  FdeMeta f = u->fdes[fde_idx];
  uint64_t cur_pc = f.pc_begin;
  CfaRow row = {31, 0, {0}};
  size_t sp = 0, pos = f.insns_off, end = pos + f.insns_len;
  while (pos < end && cur_pc <= target_pc) {
    uint8_t op = u->bytecode[pos++];
    uint8_t hi2 = op & 0xc0U;
    if (hi2 == DW_CFA_ADVANCE_LOC) {
      cur_pc += (uint64_t)(op & 0x3fU);
    } else if (hi2 == DW_CFA_OFFSET) {
      size_t reg = op & 0x3fU;
      uint64_t fact = decode_uleb128(u->bytecode, &pos, end);
      if (reg < N_REGS) row.reg_off[reg] = -(int32_t)((uint32_t)fact * 8U);
    } else if (op == DW_CFA_ADVANCE_LOC1 && pos < end) {
      cur_pc += (uint64_t)u->bytecode[pos++];
    } else if (op == DW_CFA_DEF_CFA) {
      row.cfa_reg = (uint8_t)decode_uleb128(u->bytecode, &pos, end);
      row.cfa_off = (int32_t)(uint32_t)decode_uleb128(u->bytecode, &pos, end);
    } else if (op == DW_CFA_DEF_CFA_REG) {
      row.cfa_reg = (uint8_t)decode_uleb128(u->bytecode, &pos, end);
    } else if (op == DW_CFA_DEF_CFA_OFF) {
      row.cfa_off = (int32_t)(uint32_t)decode_uleb128(u->bytecode, &pos, end);
    } else if (op == DW_CFA_REMEMBER_STATE && sp < STACK_DEPTH) {
      u->state_stack[sp++] = row;
    } else if (op == DW_CFA_RESTORE_STATE && sp > 0) {
      row = u->state_stack[--sp];
    }
  }
  u->unwound_frames++;
  return row;
}

static uint64_t run_dwarf_round(EhUnwinder *restrict u, uint64_t seed) {
  eh_build(u, seed);
  uint64_t rng = seed ^ 0x13579bdfULL;
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < 2400; step++) {
    rng = splitmix64(rng);
    size_t fidx = (size_t)rng & (N_FDES - 1);
    FdeMeta f = u->fdes[fidx];
    uint64_t pc = f.pc_begin + ((rng >> 10) % (uint64_t)f.pc_range);
    size_t found = 0;
    if (eh_find_fde(u, pc, &found)) {
      CfaRow row = eh_eval_cfa(u, found, pc);
      uint64_t reg_fold = 0;
      for (size_t i = 0; i < N_REGS; i++) reg_fold = (reg_fold * 31ULL) ^ (uint64_t)(uint32_t)row.reg_off[i];
      uint64_t tag = reg_fold ^ ((uint64_t)row.cfa_reg << 40) ^ (uint64_t)(uint32_t)row.cfa_off ^
                     (uint64_t)step;
      hash = (hash ^ tag) * 0x100000001b3ULL;
    }
  }
  return hash ^ (u->unwound_frames << 24) ^ (uint64_t)u->bc_len;
}

int main(void) {
  EhUnwinder *u = (EhUnwinder *)calloc(1, sizeof(EhUnwinder));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7920123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_dwarf_round(u, 0x79200001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0398_dwarf_eh_cfa_unwind checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(u);
  return 0;
}
