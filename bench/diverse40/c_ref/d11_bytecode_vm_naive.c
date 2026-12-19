#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  OP_HALT = 0, OP_CONST = 1, OP_ADD = 2, OP_SUB = 3, OP_MUL = 4, OP_DIV = 5,
  OP_MOD = 6, OP_AND = 7, OP_OR = 8, OP_XOR = 9, OP_SHL = 10, OP_SHR = 11,
  OP_MOV = 12, OP_ADDI = 13, OP_LOAD = 14, OP_STORE = 15, OP_JMP = 16,
  OP_JZ = 17, OP_JNZ = 18, OP_JLT = 19, OP_JLE = 20, OP_PUSH = 21, OP_POP = 22,
  OP_MULADD = 23,
  MEM_SIZE = 1024, STACK_SIZE = 256, MAX_STEPS = 4000000
};

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint32_t enc(uint32_t op, uint32_t rd, uint32_t ra, uint32_t rb) {
  return op | ((rd & 15U) << 8) | ((ra & 15U) << 12) | ((rb & 65535U) << 16);
}

static int64_t vm_run(const uint32_t *restrict code, size_t code_len,
                      int64_t *restrict regs, int64_t *restrict mem,
                      int64_t *restrict stack, size_t max_steps) {
  size_t pc = 0, sp = 0;
  for (size_t step = 0; step < max_steps && pc < code_len; step++) {
    uint32_t ins = code[pc++];
    uint32_t op = ins & 255U;
    size_t rd = (ins >> 8) & 15U;
    size_t ra = (ins >> 12) & 15U;
    int64_t imm = (int64_t)(ins >> 16);
    size_t rb = (ins >> 16) & 15U;
    switch (op) {
      case OP_HALT: return regs[0];
      case OP_CONST: regs[rd] = imm; break;
      case OP_ADD: regs[rd] = (int64_t)((uint64_t)regs[ra] + (uint64_t)regs[rb]); break;
      case OP_SUB: regs[rd] = (int64_t)((uint64_t)regs[ra] - (uint64_t)regs[rb]); break;
      case OP_MUL: regs[rd] = (int64_t)((uint64_t)regs[ra] * (uint64_t)regs[rb]); break;
      case OP_DIV: {
        int64_t d = regs[rb];
        regs[rd] = (d != 0 && !(regs[ra] == INT64_MIN && d == -1)) ? regs[ra] / d : 0;
        break;
      }
      case OP_MOD: {
        int64_t d = regs[rb];
        regs[rd] = (d != 0 && !(regs[ra] == INT64_MIN && d == -1)) ? regs[ra] % d : 0;
        break;
      }
      case OP_AND: regs[rd] = regs[ra] & regs[rb]; break;
      case OP_OR: regs[rd] = regs[ra] | regs[rb]; break;
      case OP_XOR: regs[rd] = regs[ra] ^ regs[rb]; break;
      case OP_SHL: regs[rd] = (int64_t)((uint64_t)regs[ra] << ((uint64_t)regs[rb] & 63ULL)); break;
      case OP_SHR: regs[rd] = (int64_t)((uint64_t)regs[ra] >> ((uint64_t)regs[rb] & 63ULL)); break;
      case OP_MOV: regs[rd] = regs[ra]; break;
      case OP_ADDI: regs[rd] = (int64_t)((uint64_t)regs[ra] + (uint64_t)imm); break;
      case OP_LOAD: regs[rd] = mem[((uint64_t)regs[ra] + (uint64_t)imm) & (MEM_SIZE - 1)]; break;
      case OP_STORE: mem[((uint64_t)regs[ra] + (uint64_t)imm) & (MEM_SIZE - 1)] = regs[rd]; break;
      case OP_JMP: pc = (size_t)imm; break;
      case OP_JZ: if (regs[rd] == 0) pc = (size_t)imm; break;
      case OP_JNZ: if (regs[rd] != 0) pc = (size_t)imm; break;
      case OP_JLT: if (regs[rd] < regs[ra]) pc = (size_t)imm; break;
      case OP_JLE: if (regs[rd] <= regs[ra]) pc = (size_t)imm; break;
      case OP_PUSH: if (sp < STACK_SIZE) stack[sp++] = regs[rd]; break;
      case OP_POP: if (sp > 0) regs[rd] = stack[--sp]; break;
      case OP_MULADD:
        regs[rd] = (int64_t)((uint64_t)regs[rd] + (uint64_t)regs[ra] * (uint64_t)regs[rb]);
        break;
      default: return regs[0];
    }
  }
  return regs[0];
}

int main(void) {
  const uint32_t p1[] = {
    enc(OP_CONST, 0, 0, 0), enc(OP_CONST, 1, 0, 0), enc(OP_CONST, 2, 0, 12000),
    enc(OP_CONST, 6, 0, 50), enc(OP_CONST, 3, 0, 0), enc(OP_CONST, 4, 0, 1),
    enc(OP_CONST, 5, 0, 0), enc(OP_ADD, 7, 3, 4), enc(OP_MOV, 3, 4, 0),
    enc(OP_MOV, 4, 7, 0), enc(OP_ADDI, 5, 5, 1), enc(OP_JLT, 5, 6, 7),
    enc(OP_XOR, 0, 0, 4), enc(OP_ADD, 0, 0, 3), enc(OP_ADDI, 1, 1, 1),
    enc(OP_JLT, 1, 2, 4), enc(OP_HALT, 0, 0, 0)
  };
  const uint32_t p2[] = {
    enc(OP_CONST, 0, 0, 0), enc(OP_CONST, 1, 0, 0), enc(OP_CONST, 2, 0, 220),
    enc(OP_CONST, 4, 0, 1024), enc(OP_CONST, 6, 0, 1), enc(OP_CONST, 7, 0, 0),
    enc(OP_CONST, 3, 0, 0), enc(OP_STORE, 6, 3, 0), enc(OP_ADDI, 3, 3, 1),
    enc(OP_JLT, 3, 4, 7), enc(OP_CONST, 3, 0, 2), enc(OP_CONST, 9, 0, 32),
    enc(OP_LOAD, 8, 3, 0), enc(OP_JZ, 8, 0, 18), enc(OP_MUL, 5, 3, 3),
    enc(OP_STORE, 7, 5, 0), enc(OP_ADD, 5, 5, 3), enc(OP_JLT, 5, 4, 15),
    enc(OP_ADDI, 3, 3, 1), enc(OP_JLT, 3, 9, 12), enc(OP_CONST, 3, 0, 2),
    enc(OP_LOAD, 8, 3, 0), enc(OP_MULADD, 0, 8, 3), enc(OP_ADDI, 3, 3, 1),
    enc(OP_JLT, 3, 4, 21), enc(OP_ADDI, 1, 1, 1), enc(OP_JLT, 1, 2, 6),
    enc(OP_HALT, 0, 0, 0)
  };
  const uint32_t p3[] = {
    enc(OP_CONST, 0, 0, 0), enc(OP_CONST, 1, 0, 0), enc(OP_CONST, 2, 0, 220),
    enc(OP_CONST, 4, 0, 1024), enc(OP_CONST, 6, 0, 17), enc(OP_CONST, 7, 0, 3),
    enc(OP_CONST, 3, 0, 0), enc(OP_MUL, 5, 3, 6), enc(OP_ADD, 5, 5, 1),
    enc(OP_STORE, 5, 3, 0), enc(OP_ADDI, 3, 3, 1), enc(OP_JLT, 3, 4, 7),
    enc(OP_CONST, 3, 0, 0), enc(OP_LOAD, 5, 3, 0), enc(OP_PUSH, 5, 0, 0),
    enc(OP_POP, 8, 0, 0), enc(OP_SHR, 9, 8, 7), enc(OP_XOR, 8, 8, 9),
    enc(OP_ADD, 0, 0, 8), enc(OP_ADDI, 3, 3, 1), enc(OP_JLT, 3, 4, 13),
    enc(OP_ADDI, 1, 1, 1), enc(OP_JLT, 1, 2, 6), enc(OP_HALT, 0, 0, 0)
  };
  int64_t regs[16] = {0}, mem[MEM_SIZE] = {0}, stack[STACK_SIZE] = {0};
  uint64_t t0 = clock_ns();
  int64_t r1 = vm_run(p1, sizeof(p1) / sizeof(p1[0]), regs, mem, stack, MAX_STEPS);
  int64_t r2 = vm_run(p2, sizeof(p2) / sizeof(p2[0]), regs, mem, stack, MAX_STEPS);
  int64_t r3 = vm_run(p3, sizeof(p3) / sizeof(p3[0]), regs, mem, stack, MAX_STEPS);
  uint64_t t1 = clock_ns();
  uint64_t h = 0xcbf29ce484222325ULL;
  h = (h ^ (uint64_t)r1) * 0x100000001b3ULL;
  h = (h ^ (uint64_t)r2) * 0x100000001b3ULL;
  h = (h ^ (uint64_t)r3) * 0x100000001b3ULL;
  printf("RESULT d11_bytecode_vm_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
