#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { NODES = 4096, INF_COST = 1000000 };
enum { IR_CONST = 0, IR_REG = 1, IR_ADD = 2, IR_SUB = 3, IR_MUL = 4, IR_SHL = 5, IR_LOAD = 6, IR_STORE = 7 };
enum { NT_REG = 0, NT_IMM = 1, NT_ADDR = 2, NT_STMT = 3 };
enum {
  R_MOVI = 1, R_REG_LEAF = 2, R_ADD_RR = 3, R_ADD_RI = 4, R_ADD_SHL = 5, R_MADD = 6,
  R_SUB_RR = 7, R_SUB_RI = 8, R_MUL_RR = 9, R_SHL_RR = 10, R_SHL_RI = 11, R_LDR_ADDR = 12,
  R_STR_ADDR = 13, R_ADDR_REG = 14, R_ADDR_DISP = 15, R_ADDR_IDX = 16, R_IMM_CONST = 17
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

typedef struct { uint8_t op; uint16_t lhs, rhs; uint32_t imm; } TreeNode;
typedef struct {
  TreeNode nodes[NODES];
  uint32_t cost[NODES * 4];
  uint8_t rule[NODES * 4];
  uint64_t emit_hash, emit_cnt;
} BursDp;

static void burs_build(BursDp *restrict dp, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t i = 0; i < NODES; i++) {
    rng = splitmix64(rng);
    if (i < 64 || (rng & 3ULL) == 0ULL) {
      if ((rng & 4ULL) == 0ULL) dp->nodes[i] = (TreeNode){IR_CONST, 0, 0, (uint32_t)((rng >> 8) & 1023ULL)};
      else dp->nodes[i] = (TreeNode){IR_REG, 0, 0, (uint32_t)((rng >> 8) & 31ULL)};
    } else {
      size_t win = i > 64 ? 64 : i;
      uint16_t l = (uint16_t)(i - 1 - ((size_t)(rng >> 8) % win));
      uint16_t r = (uint16_t)(i - 1 - ((size_t)(rng >> 16) % win));
      uint64_t sel = (rng >> 3) & 7ULL;
      uint8_t op = sel < 3 ? IR_ADD : (sel == 3 ? IR_SUB : (sel == 4 ? IR_MUL : (sel == 5 ? IR_SHL : (sel == 6 ? IR_LOAD : IR_STORE))));
      dp->nodes[i] = (TreeNode){op, l, r, 0};
    }
  }
}

static inline void burs_relax(BursDp *restrict dp, size_t id, size_t nt, uint32_t c, uint8_t r) {
  size_t idx = id * 4 + nt;
  if (c < dp->cost[idx]) { dp->cost[idx] = c; dp->rule[idx] = r; }
}

static void burs_label(BursDp *restrict dp) {
  const TreeNode *restrict nodes = dp->nodes;
  for (size_t i = 0; i < NODES; i++) {
    size_t base = i * 4;
    dp->cost[base] = dp->cost[base + 1] = dp->cost[base + 2] = dp->cost[base + 3] = INF_COST;
    dp->rule[base] = dp->rule[base + 1] = dp->rule[base + 2] = dp->rule[base + 3] = 0;
    TreeNode nd = nodes[i];
    size_t l = nd.lhs, r = nd.rhs;
    if (nd.op == IR_CONST) {
      burs_relax(dp, i, NT_IMM, 0, R_IMM_CONST);
      burs_relax(dp, i, NT_REG, 1, R_MOVI);
    } else if (nd.op == IR_REG) {
      burs_relax(dp, i, NT_REG, 0, R_REG_LEAF);
    } else if (nd.op == IR_ADD) {
      uint32_t cl = dp->cost[l * 4 + NT_REG], cr = dp->cost[r * 4 + NT_REG], ci = dp->cost[r * 4 + NT_IMM];
      burs_relax(dp, i, NT_REG, cl + cr + 2, R_ADD_RR);
      if (ci < INF_COST) {
        burs_relax(dp, i, NT_REG, cl + ci + 1, R_ADD_RI);
        burs_relax(dp, i, NT_ADDR, cl + ci, R_ADDR_DISP);
      }
      TreeNode rn = nodes[r];
      if (rn.op == IR_MUL) {
        burs_relax(dp, i, NT_REG, cl + dp->cost[rn.lhs * 4 + NT_REG] + dp->cost[rn.rhs * 4 + NT_REG] + 3, R_MADD);
      } else if (rn.op == IR_SHL) {
        uint32_t csh = dp->cost[rn.rhs * 4 + NT_IMM];
        if (csh < INF_COST) {
          uint32_t cy = dp->cost[rn.lhs * 4 + NT_REG];
          burs_relax(dp, i, NT_REG, cl + cy + csh + 2, R_ADD_SHL);
          burs_relax(dp, i, NT_ADDR, cl + cy + csh, R_ADDR_IDX);
        }
      }
    } else if (nd.op == IR_SUB) {
      uint32_t cl = dp->cost[l * 4 + NT_REG], cr = dp->cost[r * 4 + NT_REG], ci = dp->cost[r * 4 + NT_IMM];
      burs_relax(dp, i, NT_REG, cl + cr + 2, R_SUB_RR);
      if (ci < INF_COST) burs_relax(dp, i, NT_REG, cl + ci + 1, R_SUB_RI);
    } else if (nd.op == IR_MUL) {
      burs_relax(dp, i, NT_REG, dp->cost[l * 4 + NT_REG] + dp->cost[r * 4 + NT_REG] + 4, R_MUL_RR);
    } else if (nd.op == IR_SHL) {
      uint32_t cl = dp->cost[l * 4 + NT_REG], cr = dp->cost[r * 4 + NT_REG], ci = dp->cost[r * 4 + NT_IMM];
      burs_relax(dp, i, NT_REG, cl + cr + 2, R_SHL_RR);
      if (ci < INF_COST) burs_relax(dp, i, NT_REG, cl + ci + 1, R_SHL_RI);
    } else if (nd.op == IR_LOAD) {
      burs_relax(dp, i, NT_REG, dp->cost[l * 4 + NT_ADDR] + 3, R_LDR_ADDR);
    } else {
      uint32_t ca = dp->cost[l * 4 + NT_ADDR], cv = dp->cost[r * 4 + NT_REG];
      burs_relax(dp, i, NT_STMT, ca + cv + 3, R_STR_ADDR);
      burs_relax(dp, i, NT_REG, ca + cv + 4, R_STR_ADDR);
    }
    uint32_t cr = dp->cost[base + NT_REG];
    if (cr < INF_COST) burs_relax(dp, i, NT_ADDR, cr + 1, R_ADDR_REG);
  }
}

static void burs_emit(BursDp *restrict dp, size_t id, size_t nt, size_t depth) {
  if (depth == 0) return;
  uint8_t rl = dp->rule[id * 4 + nt];
  dp->emit_hash = (dp->emit_hash ^ ((uint64_t)rl * 31ULL) ^ (uint64_t)id) * 0x100000001b3ULL;
  dp->emit_cnt++;
  TreeNode nd = dp->nodes[id];
  size_t l = nd.lhs, r = nd.rhs;
  if (rl == R_ADD_RR || rl == R_SUB_RR || rl == R_MUL_RR || rl == R_SHL_RR) {
    burs_emit(dp, l, NT_REG, depth - 1); burs_emit(dp, r, NT_REG, depth - 1);
  } else if (rl == R_ADD_RI || rl == R_SUB_RI || rl == R_SHL_RI || rl == R_ADDR_DISP) {
    burs_emit(dp, l, NT_REG, depth - 1); burs_emit(dp, r, NT_IMM, depth - 1);
  } else if (rl == R_MADD) {
    TreeNode rn = dp->nodes[r];
    burs_emit(dp, l, NT_REG, depth - 1); burs_emit(dp, rn.lhs, NT_REG, depth - 1); burs_emit(dp, rn.rhs, NT_REG, depth - 1);
  } else if (rl == R_ADD_SHL || rl == R_ADDR_IDX) {
    TreeNode rn = dp->nodes[r];
    burs_emit(dp, l, NT_REG, depth - 1); burs_emit(dp, rn.lhs, NT_REG, depth - 1); burs_emit(dp, rn.rhs, NT_IMM, depth - 1);
  } else if (rl == R_LDR_ADDR) {
    burs_emit(dp, l, NT_ADDR, depth - 1);
  } else if (rl == R_STR_ADDR) {
    burs_emit(dp, l, NT_ADDR, depth - 1); burs_emit(dp, r, NT_REG, depth - 1);
  } else if (rl == R_ADDR_REG) {
    burs_emit(dp, id, NT_REG, depth - 1);
  }
}

static uint64_t burs_run(BursDp *restrict dp) {
  burs_label(dp);
  dp->emit_hash = 0xcbf29ce484222325ULL;
  dp->emit_cnt = 0;
  for (size_t r = NODES - 64; r < NODES; r++) {
    burs_emit(dp, r, dp->nodes[r].op == IR_STORE ? NT_STMT : NT_REG, 12);
  }
  uint64_t cost_acc = 0;
  for (size_t i = 0; i < NODES; i++) cost_acc += (uint64_t)dp->cost[i * 4 + NT_REG];
  return dp->emit_hash ^ (dp->emit_cnt * 0x9e3779b97f4a7c15ULL) ^ cost_acc;
}

int main(void) {
  BursDp *dp = (BursDp *)calloc(1, sizeof(BursDp));
  burs_build(dp, 0x270b000000000270ULL);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 640; round++) {
    if ((round & 15) == 0) {
      burs_build(dp, 0x270b000000000270ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL);
    }
    checksum = (checksum ^ burs_run(dp)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0127_burs_isel_dp checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(dp);
  return 0;
}
