#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 08 (`b0183_smt_bv8_bitblast_equiv`): Bit-blasted BV8 arithmetic equivalence
   checker using Tseitin CNF encoding of ripple-carry vs bitwise-identity adders and miter DPLL. */

enum {
  BITS = 8,
  MAX_VARS = 512,
  MAX_CLAUSES = 2048,
  MAX_LITS = 8192,
  ROUNDS = 16
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline int8_t lit_val(const int8_t *restrict assign, uint32_t lit) {
  int8_t a = assign[lit >> 1];
  if (a == 0) return 0;
  if (((lit & 1U) == 0U && a > 0) || ((lit & 1U) == 1U && a < 0)) return 1;
  return -1;
}

static inline void add_cl2(uint32_t l0, uint32_t l1, uint32_t *restrict lit_pool,
                           uint32_t *restrict cl_off, uint32_t *restrict cl_len,
                           size_t *restrict ncl, size_t *restrict pool) {
  cl_off[*ncl] = (uint32_t)*pool;
  cl_len[*ncl] = 2U;
  lit_pool[*pool] = l0;
  lit_pool[*pool + 1] = l1;
  (*ncl)++;
  *pool += 2;
}

static inline void add_cl3(uint32_t l0, uint32_t l1, uint32_t l2, uint32_t *restrict lit_pool,
                           uint32_t *restrict cl_off, uint32_t *restrict cl_len,
                           size_t *restrict ncl, size_t *restrict pool) {
  cl_off[*ncl] = (uint32_t)*pool;
  cl_len[*ncl] = 3U;
  lit_pool[*pool] = l0;
  lit_pool[*pool + 1] = l1;
  lit_pool[*pool + 2] = l2;
  (*ncl)++;
  *pool += 3;
}

static uint32_t emit_and(uint32_t a, uint32_t b, uint32_t *restrict lit_pool,
                         uint32_t *restrict cl_off, uint32_t *restrict cl_len,
                         size_t *restrict nvar, size_t *restrict ncl, size_t *restrict pool) {
  uint32_t o = (uint32_t)(*nvar) << 1;
  (*nvar)++;
  add_cl2(o ^ 1U, a, lit_pool, cl_off, cl_len, ncl, pool);
  add_cl2(o ^ 1U, b, lit_pool, cl_off, cl_len, ncl, pool);
  add_cl3(a ^ 1U, b ^ 1U, o, lit_pool, cl_off, cl_len, ncl, pool);
  return o;
}

static uint32_t emit_or(uint32_t a, uint32_t b, uint32_t *restrict lit_pool,
                        uint32_t *restrict cl_off, uint32_t *restrict cl_len, size_t *restrict nvar,
                        size_t *restrict ncl, size_t *restrict pool) {
  uint32_t o = (uint32_t)(*nvar) << 1;
  (*nvar)++;
  add_cl2(a ^ 1U, o, lit_pool, cl_off, cl_len, ncl, pool);
  add_cl2(b ^ 1U, o, lit_pool, cl_off, cl_len, ncl, pool);
  add_cl3(a, b, o ^ 1U, lit_pool, cl_off, cl_len, ncl, pool);
  return o;
}

static uint32_t emit_xor(uint32_t a, uint32_t b, uint32_t *restrict lit_pool,
                         uint32_t *restrict cl_off, uint32_t *restrict cl_len,
                         size_t *restrict nvar, size_t *restrict ncl, size_t *restrict pool) {
  uint32_t o = (uint32_t)(*nvar) << 1;
  (*nvar)++;
  add_cl3(a ^ 1U, b ^ 1U, o ^ 1U, lit_pool, cl_off, cl_len, ncl, pool);
  add_cl3(a, b, o ^ 1U, lit_pool, cl_off, cl_len, ncl, pool);
  add_cl3(a, b ^ 1U, o, lit_pool, cl_off, cl_len, ncl, pool);
  add_cl3(a ^ 1U, b, o, lit_pool, cl_off, cl_len, ncl, pool);
  return o;
}

static void blast_ripple_add(const uint32_t *restrict a_bits, const uint32_t *restrict b_bits,
                             uint32_t cin0, uint32_t *restrict sum_out, uint32_t *restrict lit_pool,
                             uint32_t *restrict cl_off, uint32_t *restrict cl_len,
                             size_t *restrict nvar, size_t *restrict ncl, size_t *restrict pool) {
  uint32_t carry = cin0;
  for (size_t i = 0; i < BITS; i++) {
    uint32_t p = emit_xor(a_bits[i], b_bits[i], lit_pool, cl_off, cl_len, nvar, ncl, pool);
    sum_out[i] = emit_xor(p, carry, lit_pool, cl_off, cl_len, nvar, ncl, pool);
    uint32_t g = emit_and(a_bits[i], b_bits[i], lit_pool, cl_off, cl_len, nvar, ncl, pool);
    uint32_t pc = emit_and(p, carry, lit_pool, cl_off, cl_len, nvar, ncl, pool);
    carry = emit_or(g, pc, lit_pool, cl_off, cl_len, nvar, ncl, pool);
  }
}

static void blast_identity_add(const uint32_t *restrict a_bits, const uint32_t *restrict b_bits,
                               uint32_t zero_lit, size_t bug_bit, uint32_t *restrict lhs,
                               uint32_t *restrict rhs, uint32_t *restrict sum_out,
                               uint32_t *restrict lit_pool, uint32_t *restrict cl_off,
                               uint32_t *restrict cl_len, size_t *restrict nvar,
                               size_t *restrict ncl, size_t *restrict pool) {
  rhs[0] = zero_lit;
  for (size_t i = 0; i < BITS; i++) {
    uint32_t x = emit_xor(a_bits[i], b_bits[i], lit_pool, cl_off, cl_len, nvar, ncl, pool);
    lhs[i] = (i == bug_bit) ? (x ^ 1U) : x;
    uint32_t an = emit_and(a_bits[i], b_bits[i], lit_pool, cl_off, cl_len, nvar, ncl, pool);
    if (i + 1 < BITS) rhs[i + 1] = an;
  }
  blast_ripple_add(lhs, rhs, zero_lit, sum_out, lit_pool, cl_off, cl_len, nvar, ncl, pool);
}

static bool miter_propagate(const uint32_t *restrict lit_pool, const uint32_t *restrict cl_off,
                            const uint32_t *restrict cl_len, size_t ncl, size_t nvar,
                            int8_t *restrict assign, uint32_t *restrict trail, size_t tbase,
                            size_t *restrict out_tlen) {
  size_t tlen = tbase;
  for (size_t round = 0; round <= nvar; round++) {
    bool changed = false;
    for (size_t c = 0; c < ncl; c++) {
      size_t off = cl_off[c], len = cl_len[c];
      bool sat = false;
      uint32_t unset_cnt = 0, last_lit = 0;
      for (size_t k = 0; k < len; k++) {
        uint32_t lit = lit_pool[off + k];
        int8_t lv = lit_val(assign, lit);
        if (lv == 1) {
          sat = true;
          break;
        }
        if (lv == 0) {
          unset_cnt++;
          last_lit = lit;
        }
      }
      if (!sat) {
        if (unset_cnt == 0U) {
          *out_tlen = tlen;
          return true;
        }
        if (unset_cnt == 1U) {
          size_t v = last_lit >> 1;
          assign[v] = (last_lit & 1U) == 0U ? 1 : -1;
          trail[tlen++] = (uint32_t)v;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  *out_tlen = tlen;
  return false;
}

static bool miter_dpll(size_t depth, const uint32_t *restrict lit_pool,
                       const uint32_t *restrict cl_off, const uint32_t *restrict cl_len, size_t ncl,
                       size_t nvar, int8_t *restrict assign, uint32_t *restrict trail,
                       size_t tbase) {
  size_t tlen = tbase;
  if (miter_propagate(lit_pool, cl_off, cl_len, ncl, nvar, assign, trail, tbase, &tlen)) {
    for (size_t p = tbase; p < tlen; p++) assign[trail[p]] = 0;
    return false;
  }
  size_t pick = 0;
  for (size_t v = 1; v < 1 + BITS * 2; v++) {
    if (assign[v] == 0) {
      pick = v;
      break;
    }
  }
  if (pick == 0) return true;
  if (depth < 17) {
    assign[pick] = 1;
    if (miter_dpll(depth + 1, lit_pool, cl_off, cl_len, ncl, nvar, assign, trail, tlen)) {
      return true;
    }
    assign[pick] = -1;
    if (miter_dpll(depth + 1, lit_pool, cl_off, cl_len, ncl, nvar, assign, trail, tlen)) {
      return true;
    }
    assign[pick] = 0;
  }
  for (size_t p = tbase; p < tlen; p++) assign[trail[p]] = 0;
  return false;
}

static void run_miter_check(size_t bug_bit, uint32_t *restrict a_bits, uint32_t *restrict b_bits,
                            uint32_t *restrict lhs, uint32_t *restrict rhs, uint32_t *restrict s1,
                            uint32_t *restrict s2, uint32_t *restrict lit_pool,
                            uint32_t *restrict cl_off, uint32_t *restrict cl_len,
                            int8_t *restrict assign, uint32_t *restrict trail,
                            uint64_t *restrict out_sat, uint64_t *restrict out_wit) {
  uint32_t zero_lit = 0U;
  for (size_t i = 0; i < BITS; i++) {
    a_bits[i] = (uint32_t)(1 + i) << 1;
    b_bits[i] = (uint32_t)(1 + BITS + i) << 1;
  }
  size_t nvar = 1 + BITS * 2, ncl = 0, pool = 0;
  cl_off[ncl] = (uint32_t)pool;
  cl_len[ncl++] = 1U;
  lit_pool[pool++] = 1U;

  blast_ripple_add(a_bits, b_bits, zero_lit, s1, lit_pool, cl_off, cl_len, &nvar, &ncl, &pool);
  blast_identity_add(a_bits, b_bits, zero_lit, bug_bit, lhs, rhs, s2, lit_pool, cl_off, cl_len,
                     &nvar, &ncl, &pool);
  for (size_t i = 0; i < BITS; i++) {
    lhs[i] = emit_xor(s1[i], s2[i], lit_pool, cl_off, cl_len, &nvar, &ncl, &pool);
  }
  cl_off[ncl] = (uint32_t)pool;
  cl_len[ncl++] = BITS;
  for (size_t i = 0; i < BITS; i++) lit_pool[pool + i] = lhs[i];
  pool += BITS;

  memset(assign, 0, nvar);
  size_t cube = (bug_bit == BITS) ? 0 : bug_bit;
  for (size_t hi = 5; hi < BITS; hi++) {
    assign[1 + hi] = ((cube >> (hi - 5)) & 1U) ? 1 : -1;
    assign[1 + BITS + hi] = (((cube + 3) >> (hi - 5)) & 1U) ? 1 : -1;
  }
  bool sat = miter_dpll(0, lit_pool, cl_off, cl_len, ncl, nvar, assign, trail, 0);
  if (sat) {
    uint64_t a_val = 0, b_val = 0;
    for (size_t i = 0; i < BITS; i++) {
      if (assign[1 + i] > 0) a_val |= (1ULL << i);
      if (assign[1 + BITS + i] > 0) b_val |= (1ULL << i);
    }
    *out_sat = 1ULL;
    *out_wit = (a_val << 8) | b_val;
  } else {
    *out_sat = 0ULL;
    *out_wit = ncl;
  }
}

int main(void) {
  uint32_t *a_bits = (uint32_t *)calloc(BITS, sizeof(uint32_t));
  uint32_t *b_bits = (uint32_t *)calloc(BITS, sizeof(uint32_t));
  uint32_t *lhs = (uint32_t *)calloc(BITS, sizeof(uint32_t));
  uint32_t *rhs = (uint32_t *)calloc(BITS, sizeof(uint32_t));
  uint32_t *s1 = (uint32_t *)calloc(BITS, sizeof(uint32_t));
  uint32_t *s2 = (uint32_t *)calloc(BITS, sizeof(uint32_t));
  uint32_t *lit_pool = (uint32_t *)calloc(MAX_LITS, sizeof(uint32_t));
  uint32_t *cl_off = (uint32_t *)calloc(MAX_CLAUSES, sizeof(uint32_t));
  uint32_t *cl_len = (uint32_t *)calloc(MAX_CLAUSES, sizeof(uint32_t));
  int8_t *assign = (int8_t *)calloc(MAX_VARS, sizeof(int8_t));
  uint32_t *trail = (uint32_t *)calloc(MAX_VARS * 2, sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t r = 0; r < ROUNDS; r++) {
    size_t bug_bit = (r & 1U) == 0U ? BITS : ((r >> 1) % BITS);
    uint64_t sat = 0, witness = 0;
    run_miter_check(bug_bit, a_bits, b_bits, lhs, rhs, s1, s2, lit_pool, cl_off, cl_len, assign,
                    trail, &sat, &witness);
    checksum = fnv_mix(fnv_mix(checksum, sat), witness);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0183_smt_bv8_bitblast_equiv checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(a_bits);
  free(b_bits);
  free(lhs);
  free(rhs);
  free(s1);
  free(s2);
  free(lit_pool);
  free(cl_off);
  free(cl_len);
  free(assign);
  free(trail);
  return 0;
}
