#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NB = 64, NV = 16 };
static const int64_t INF = 1000000000LL, NEG_INF = -1000000000LL;
enum { OP_CONST = 0, OP_ADD = 1, OP_SUB = 2, OP_INC = 3, OP_CLAMP_HI = 4, OP_CLAMP_LO = 5 };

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

typedef struct { int64_t lo, hi; } Interval;
typedef struct { uint8_t op, dst, s0, s1; int64_t imm; } AbsStmt;

static inline Interval iv_bot(void) { return (Interval){1, 0}; }
static inline bool iv_is_bot(Interval a) { return a.lo > a.hi; }
static inline int64_t iv_clamp(int64_t x) { return x < NEG_INF ? NEG_INF : (x > INF ? INF : x); }

static inline Interval iv_join(Interval a, Interval b) {
  if (iv_is_bot(a)) return b;
  if (iv_is_bot(b)) return a;
  return (Interval){a.lo < b.lo ? a.lo : b.lo, a.hi > b.hi ? a.hi : b.hi};
}
static inline Interval iv_widen(Interval o, Interval n) {
  if (iv_is_bot(o)) return n;
  if (iv_is_bot(n)) return o;
  return (Interval){n.lo < o.lo ? NEG_INF : o.lo, n.hi > o.hi ? INF : o.hi};
}
static inline Interval iv_narrow(Interval o, Interval n) {
  if (iv_is_bot(o) || iv_is_bot(n)) return iv_bot();
  int64_t lo = o.lo <= NEG_INF ? n.lo : (n.lo > o.lo ? n.lo : o.lo);
  int64_t hi = o.hi >= INF ? n.hi : (n.hi < o.hi ? n.hi : o.hi);
  return (Interval){lo, hi};
}

typedef struct {
  uint16_t succ0[NB], succ1[NB];
  uint8_t is_hdr[NB];
  AbsStmt stmts[NB * 4];
  Interval st_in[NB * NV], st_out[NB * NV];
} IntervalAI;

static void ai_build(IntervalAI *restrict a, uint64_t seed0) {
  uint64_t rng = seed0;
  memset(a->is_hdr, 0, sizeof(a->is_hdr));
  for (size_t b = 0; b < NB; b++) {
    a->succ0[b] = (uint16_t)(b + 1 < NB ? b + 1 : b);
    rng = splitmix64(rng);
    size_t alt;
    if ((b & 7U) == 6U && b >= 4) { alt = b - 4; a->is_hdr[alt] = 1; }
    else if (b + 2 < NB && (rng & 3ULL) == 0ULL) alt = b + 2;
    else alt = a->succ0[b];
    a->succ1[b] = (uint16_t)alt;
    for (size_t k = 0; k < 4; k++) {
      rng = splitmix64(rng);
      uint8_t d = (uint8_t)(rng & 15ULL), s0 = (uint8_t)((rng >> 6) & 15ULL), s1 = (uint8_t)((rng >> 12) & 15ULL);
      uint64_t sel = (rng >> 18) & 7ULL;
      uint8_t op = (b == 0 || sel == 0) ? OP_CONST : (sel < 3 ? OP_INC : (sel == 3 ? OP_ADD : (sel == 4 ? OP_SUB : (sel < 7 ? OP_CLAMP_HI : OP_CLAMP_LO))));
      int64_t imm = op == OP_INC ? (1 + (int64_t)((rng >> 24) & 3ULL))
                  : (op == OP_CLAMP_HI ? (16 + (int64_t)((rng >> 24) & 127ULL))
                  : (op == OP_CLAMP_LO ? 0 : (int64_t)((rng >> 24) & 31ULL)));
      a->stmts[b * 4 + k] = (AbsStmt){op, d, s0, s1, imm};
    }
  }
}

static void ai_transfer(IntervalAI *restrict a, size_t b) {
  size_t bv = b * NV;
  memcpy(a->st_out + bv, a->st_in + bv, NV * sizeof(Interval));
  for (size_t k = 0; k < 4; k++) {
    AbsStmt st = a->stmts[b * 4 + k];
    size_t di = bv + st.dst;
    Interval sa = a->st_out[bv + st.s0];
    if (st.op == OP_CONST) a->st_out[di] = (Interval){st.imm, st.imm};
    else if (st.op == OP_INC) { if (!iv_is_bot(sa)) a->st_out[di] = (Interval){iv_clamp(sa.lo + st.imm), iv_clamp(sa.hi + st.imm)}; }
    else if (st.op == OP_ADD) {
      Interval sb = a->st_out[bv + st.s1];
      if (!iv_is_bot(sa) && !iv_is_bot(sb)) a->st_out[di] = (Interval){iv_clamp(sa.lo + sb.lo), iv_clamp(sa.hi + sb.hi)};
    } else if (st.op == OP_SUB) {
      Interval sb = a->st_out[bv + st.s1];
      if (!iv_is_bot(sa) && !iv_is_bot(sb)) a->st_out[di] = (Interval){iv_clamp(sa.lo - sb.hi), iv_clamp(sa.hi - sb.lo)};
    } else if (st.op == OP_CLAMP_HI) {
      Interval c = a->st_out[di];
      if (!iv_is_bot(c)) { int64_t nh = c.hi > st.imm ? st.imm : c.hi; a->st_out[di] = c.lo <= nh ? (Interval){c.lo, nh} : iv_bot(); }
    } else {
      Interval c = a->st_out[di];
      if (!iv_is_bot(c)) { int64_t nl = c.lo < st.imm ? st.imm : c.lo; a->st_out[di] = nl <= c.hi ? (Interval){nl, c.hi} : iv_bot(); }
    }
  }
}

static uint64_t ai_run(IntervalAI *restrict a) {
  for (size_t i = 0; i < NB * NV; i++) { a->st_in[i] = iv_bot(); a->st_out[i] = iv_bot(); }
  for (size_t v = 0; v < NV; v++) a->st_in[v] = (Interval){0, 0};
  for (size_t iter = 0; iter < 24; iter++) {
    bool ch = false;
    for (size_t b = 0; b < NB; b++) {
      ai_transfer(a, b);
      size_t s0 = a->succ0[b], s1 = a->succ1[b];
      for (size_t w = 0; w < 2; w++) {
        size_t dst = w == 0 ? s0 : s1;
        if ((w == 1 && s1 == s0) || dst == b) continue;
        bool uw = iter >= 3 && a->is_hdr[dst];
        size_t sb = b * NV, db = dst * NV;
        for (size_t v = 0; v < NV; v++) {
          Interval ov = a->st_in[db + v];
          Interval j = iv_join(ov, a->st_out[sb + v]);
          Interval nv = uw ? iv_widen(ov, j) : j;
          if (nv.lo != ov.lo || nv.hi != ov.hi) { a->st_in[db + v] = nv; ch = true; }
        }
      }
    }
    if (!ch) break;
  }
  for (size_t nw = 0; nw < 4; nw++) {
    for (size_t b = 0; b < NB; b++) ai_transfer(a, b);
    for (size_t dst = 1; dst < NB; dst++) {
      size_t db = dst * NV;
      for (size_t v = 0; v < NV; v++) {
        Interval m = iv_bot();
        for (size_t src = 0; src < NB; src++) {
          if (a->succ0[src] == dst || a->succ1[src] == dst) m = iv_join(m, a->st_out[src * NV + v]);
        }
        if (!iv_is_bot(m)) a->st_in[db + v] = iv_narrow(a->st_in[db + v], m);
      }
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < NB * NV; i++) {
    h = (h ^ ((uint64_t)a->st_out[i].lo * 31ULL) ^ (uint64_t)a->st_out[i].hi) * 0x100000001b3ULL;
  }
  return h;
}

int main(void) {
  IntervalAI *ai = (IntervalAI *)calloc(1, sizeof(IntervalAI));
  ai_build(ai, 0x296a051000000296ULL);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 48; round++) {
    if ((round & 7) == 0) ai_build(ai, 0x296a051000000296ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL);
    checksum = (checksum ^ ai_run(ai)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0145_interval_absint checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(ai);
  return 0;
}
