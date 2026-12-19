#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_FNS = 256, MAX_EXPR = 2048, MAX_ANF = 4096 };
enum { E_INT = 0, E_PRIM = 1, E_CALL = 2, E_TAIL = 3 };
enum { A_LETVAL = 0, A_LETPRIM = 1, A_LETCALL = 2, A_TAILCALL = 3, A_JOIN = 4 };
static const uint16_t NONE16 = 0xffffU, CONT_UNK = 0xfffeU, CONT_MULTI = 0xfffdU;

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

typedef struct { uint8_t tag; uint16_t fn_id, a, b; } SrcNode;
typedef struct { uint8_t tag; uint16_t fn_id, dst, a, b; } AnfStmt;

typedef struct {
  SrcNode src[MAX_EXPR];
  size_t n_src, n_anf;
  AnfStmt anf[MAX_ANF];
  uint16_t cont_target[N_FNS], fn_root[N_FNS], next_tmp;
} AnfContify;

static uint16_t ac_build_expr(AnfContify *restrict s, size_t f, size_t depth, uint64_t *restrict rngp) {
  uint64_t rng = splitmix64(*rngp);
  *rngp = rng;
  if (depth == 0 || s->n_src + 4 >= MAX_EXPR) {
    size_t id = s->n_src++;
    s->src[id] = (SrcNode){E_INT, (uint16_t)f, (uint16_t)(rng & 255ULL), 0};
    return (uint16_t)id;
  }
  uint64_t sel = rng & 7ULL;
  if (sel < 4) {
    uint16_t l = ac_build_expr(s, f, depth - 1, rngp);
    uint16_t r = ac_build_expr(s, f, depth - 1, rngp);
    size_t id = s->n_src++;
    s->src[id] = (SrcNode){E_PRIM, (uint16_t)f, l, r};
    return (uint16_t)id;
  }
  size_t target = (f + 1 < N_FNS) ? (f + 1 + ((size_t)(rng >> 4) % ((N_FNS - 1 - f < 16) ? (N_FNS - 1 - f) : 16))) : f;
  uint16_t arg = ac_build_expr(s, f, depth - 1, rngp);
  size_t id = s->n_src++;
  s->src[id] = (SrcNode){sel >= 6 ? E_TAIL : E_CALL, (uint16_t)f, (uint16_t)target, arg};
  return (uint16_t)id;
}

static void ac_build_prog(AnfContify *restrict s, uint64_t seed0) {
  s->n_src = 0;
  uint64_t rng = seed0;
  for (size_t f = 0; f < N_FNS; f++) s->fn_root[f] = ac_build_expr(s, f, 2, &rng);
}

static inline void ac_emit(AnfContify *restrict s, uint8_t tag, uint16_t f, uint16_t dst, uint16_t a, uint16_t b) {
  if (s->n_anf < MAX_ANF) s->anf[s->n_anf++] = (AnfStmt){tag, f, dst, a, b};
}

static uint16_t ac_norm(AnfContify *restrict s, size_t id, bool is_tail, size_t depth) {
  if (depth == 0) return 0;
  SrcNode nd = s->src[id];
  if (nd.tag == E_INT) { uint16_t d = s->next_tmp++; ac_emit(s, A_LETVAL, nd.fn_id, d, nd.a, 0); return d; }
  if (nd.tag == E_PRIM) {
    uint16_t va = ac_norm(s, nd.a, false, depth - 1);
    uint16_t vb = ac_norm(s, nd.b, false, depth - 1);
    uint16_t d = s->next_tmp++;
    ac_emit(s, A_LETPRIM, nd.fn_id, d, va, vb);
    return d;
  }
  uint16_t varg = ac_norm(s, nd.b, false, depth - 1);
  uint16_t d = s->next_tmp++;
  ac_emit(s, (is_tail || nd.tag == E_TAIL) ? A_TAILCALL : A_LETCALL, nd.fn_id, d, nd.a, varg);
  return d;
}

static inline uint16_t meet_cont(uint16_t a, uint16_t b) {
  if (a == CONT_UNK) return b;
  if (b == CONT_UNK) return a;
  return a == b ? a : CONT_MULTI;
}

static uint64_t ac_run(AnfContify *restrict s) {
  s->n_anf = 0; s->next_tmp = 1;
  for (size_t f = 0; f < N_FNS; f++) ac_norm(s, s->fn_root[f], true, 16);
  for (size_t f = 0; f < N_FNS; f++) s->cont_target[f] = (f == 0) ? CONT_MULTI : CONT_UNK;
  for (size_t iter = 0; iter < 16; iter++) {
    bool ch = false;
    for (size_t i = 0; i < s->n_anf; i++) {
      AnfStmt st = s->anf[i];
      if (st.tag == A_LETCALL) {
        uint16_t nt = meet_cont(s->cont_target[st.a], st.fn_id);
        if (nt != s->cont_target[st.a]) { s->cont_target[st.a] = nt; ch = true; }
      } else if (st.tag == A_TAILCALL) {
        uint16_t src_t = s->cont_target[st.fn_id];
        uint16_t prop = (src_t == CONT_UNK) ? st.fn_id : src_t;
        uint16_t nt = meet_cont(s->cont_target[st.a], prop);
        if (nt != s->cont_target[st.a]) { s->cont_target[st.a] = nt; ch = true; }
      }
    }
    if (!ch) break;
  }
  uint64_t rewritten = 0;
  for (size_t i = 0; i < s->n_anf; i++) {
    AnfStmt st = s->anf[i];
    if (st.tag == A_LETCALL || st.tag == A_TAILCALL) {
      uint16_t ct = s->cont_target[st.a];
      if (ct < N_FNS && ct != NONE16) { s->anf[i].tag = A_JOIN; rewritten++; }
    }
  }
  uint64_t n_cont = 0;
  for (size_t f = 0; f < N_FNS; f++) if (s->cont_target[f] < N_FNS) n_cont++;
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < s->n_anf; i++) {
    AnfStmt st = s->anf[i];
    uint64_t sig = ((uint64_t)st.tag << 32) | ((uint64_t)st.dst << 16) | (uint64_t)st.a;
    h = (h ^ sig) * 0x100000001b3ULL;
  }
  return h ^ (n_cont * 0x9e3779b97f4a7c15ULL) ^ (rewritten * 31ULL);
}

int main(void) {
  AnfContify *pass = (AnfContify *)calloc(1, sizeof(AnfContify));
  ac_build_prog(pass, 0x291a0fc000000291ULL);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 1200; round++) {
    if ((round & 15) == 0) {
      ac_build_prog(pass, 0x291a0fc000000291ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL);
    }
    checksum = (checksum ^ ac_run(pass)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0140_anf_contify checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(pass);
  return 0;
}
