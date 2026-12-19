#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NB = 256, NVAR = 32, MAX_STMT = 2048, MAX_PHI = 4096 };
static const uint32_t NONE32 = 0xffffffffU;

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

typedef struct { uint16_t dst, src0, src1; uint32_t ssa_dst, ssa_s0, ssa_s1; } Stmt;
typedef struct { uint16_t blk, orig_var; uint32_t ssa_dst; uint64_t arg_hash; } PhiNode;

typedef struct {
  uint16_t succ0[NB], succ1[NB];
  uint32_t pred_off[NB + 1];
  uint16_t pred_to[NB * 4];
  uint32_t idom[NB], dom_head[NB], dom_next[NB];
  uint32_t df_off[NB + 1];
  uint16_t df_to[NB * 16];
  uint32_t stmt_off[NB + 1];
  Stmt stmts[MAX_STMT];
  uint32_t def_mask[NB];
  PhiNode phis[MAX_PHI];
  uint32_t phi_head[NB], phi_next[MAX_PHI];
  size_t phi_len;
  uint32_t ver_stk[NVAR * (NB + 8)];
  size_t ver_sp[NVAR];
  uint32_t next_ver;
} SsaBuilder;

static void ssa_build_cfg(SsaBuilder *restrict s, uint64_t seed0) {
  uint64_t rng = seed0;
  uint32_t pdeg[NB];
  memset(pdeg, 0, sizeof(pdeg));
  for (size_t b = 0; b < NB; b++) {
    if (b + 1 < NB) { s->succ0[b] = (uint16_t)(b + 1); pdeg[b + 1]++; }
    else s->succ0[b] = (uint16_t)b;
    rng = splitmix64(rng);
    size_t alt;
    if (b > 4 && (rng & 3ULL) == 0ULL) alt = b - 1 - ((size_t)(rng >> 4) & 3U);
    else if (b + 2 < NB) { size_t j = b + 2 + ((size_t)(rng >> 4) & 7U); alt = j < NB ? j : NB - 1; }
    else alt = b;
    s->succ1[b] = (uint16_t)alt;
    if (alt != b && alt != s->succ0[b]) pdeg[alt]++;
  }
  uint32_t sum = 0;
  for (size_t b = 0; b < NB; b++) { s->pred_off[b] = sum; sum += pdeg[b]; pdeg[b] = s->pred_off[b]; }
  s->pred_off[NB] = sum;
  for (size_t b = 0; b < NB; b++) {
    size_t s0 = s->succ0[b], s1 = s->succ1[b];
    if (s0 != b) s->pred_to[pdeg[s0]++] = (uint16_t)b;
    if (s1 != b && s1 != s0) s->pred_to[pdeg[s1]++] = (uint16_t)b;
  }
  size_t si = 0;
  for (size_t b = 0; b < NB; b++) {
    s->stmt_off[b] = (uint32_t)si;
    uint32_t mask = 0;
    for (size_t k = 0; k < 8; k++) {
      rng = splitmix64(rng);
      uint16_t d = (uint16_t)(rng & 31ULL);
      uint16_t a = (uint16_t)((rng >> 8) & 31ULL);
      uint16_t c = (uint16_t)((rng >> 16) & 31ULL);
      s->stmts[si++] = (Stmt){d, a, c, 0, 0, 0};
      mask |= (1U << d);
    }
    s->def_mask[b] = mask;
  }
  s->stmt_off[NB] = (uint32_t)si;
}

static inline uint32_t ssa_intersect(const SsaBuilder *restrict s, uint32_t f1, uint32_t f2) {
  while (f1 != f2) {
    if (f1 > f2) f1 = s->idom[f1];
    else f2 = s->idom[f2];
  }
  return f1;
}

static void ssa_compute_dom_df(SsaBuilder *restrict s) {
  for (size_t i = 0; i < NB; i++) { s->idom[i] = NONE32; s->dom_head[i] = NONE32; s->dom_next[i] = NONE32; }
  s->idom[0] = 0;
  for (size_t iter = 0; iter < 32; iter++) {
    bool changed = false;
    for (size_t b = 1; b < NB; b++) {
      uint32_t ps = s->pred_off[b], pe = s->pred_off[b + 1], new_idom = NONE32;
      for (uint32_t k = ps; k < pe; k++) {
        uint32_t p = s->pred_to[k];
        if (s->idom[p] != NONE32) new_idom = (new_idom == NONE32) ? p : ssa_intersect(s, p, new_idom);
      }
      if (new_idom != NONE32 && s->idom[b] != new_idom) { s->idom[b] = new_idom; changed = true; }
    }
    if (!changed) break;
  }
  for (size_t b = 1; b < NB; b++) {
    uint32_t p = s->idom[b];
    if (p < NB) { s->dom_next[b] = s->dom_head[p]; s->dom_head[p] = (uint32_t)b; }
  }
  uint32_t df_cnt[NB], seen_mark[NB], epoch = 1;
  memset(df_cnt, 0, sizeof(df_cnt));
  memset(seen_mark, 0, sizeof(seen_mark));
  for (size_t b = 0; b < NB; b++) {
    uint32_t ps = s->pred_off[b], pe = s->pred_off[b + 1];
    if (pe - ps >= 2) {
      epoch++;
      uint32_t stop = s->idom[b];
      for (uint32_t k = ps; k < pe; k++) {
        uint32_t r = s->pred_to[k];
        while (r != stop && r != NONE32) {
          if (seen_mark[r] != epoch) { seen_mark[r] = epoch; df_cnt[r]++; }
          if (r == 0) break;
          r = s->idom[r];
        }
      }
    }
  }
  uint32_t off = 0;
  for (size_t i = 0; i < NB; i++) { s->df_off[i] = off; off += df_cnt[i]; df_cnt[i] = s->df_off[i]; }
  s->df_off[NB] = off;
  for (size_t b = 0; b < NB; b++) {
    uint32_t ps = s->pred_off[b], pe = s->pred_off[b + 1];
    if (pe - ps >= 2) {
      epoch++;
      uint32_t stop = s->idom[b];
      for (uint32_t k = ps; k < pe; k++) {
        uint32_t r = s->pred_to[k];
        while (r != stop && r != NONE32) {
          if (seen_mark[r] != epoch) { seen_mark[r] = epoch; s->df_to[df_cnt[r]++] = (uint16_t)b; }
          if (r == 0) break;
          r = s->idom[r];
        }
      }
    }
  }
}

static void ssa_place_phis(SsaBuilder *restrict s) {
  s->phi_len = 0;
  for (size_t i = 0; i < NB; i++) s->phi_head[i] = NONE32;
  uint32_t has_phi[NB], ever_wl[NB];
  uint16_t wl[NB];
  memset(has_phi, 0, sizeof(has_phi));
  memset(ever_wl, 0, sizeof(ever_wl));
  for (size_t v = 0; v < NVAR; v++) {
    uint32_t vbit = 1U << v, mark = (uint32_t)(v + 1);
    size_t wl_len = 0;
    for (size_t b = 0; b < NB; b++) {
      if (s->def_mask[b] & vbit) { ever_wl[b] = mark; wl[wl_len++] = (uint16_t)b; }
    }
    for (size_t head = 0; head < wl_len; head++) {
      size_t x = wl[head];
      for (uint32_t k = s->df_off[x]; k < s->df_off[x + 1]; k++) {
        size_t y = s->df_to[k];
        if (has_phi[y] != mark && s->phi_len < MAX_PHI) {
          has_phi[y] = mark;
          size_t pid = s->phi_len++;
          s->phis[pid] = (PhiNode){(uint16_t)y, (uint16_t)v, 0, 0};
          s->phi_next[pid] = s->phi_head[y];
          s->phi_head[y] = (uint32_t)pid;
          if (ever_wl[y] != mark && wl_len < NB) { ever_wl[y] = mark; wl[wl_len++] = (uint16_t)y; }
        }
      }
    }
  }
}

static inline void push_ver(SsaBuilder *restrict s, size_t v, uint32_t ver) {
  s->ver_stk[v * (NB + 8) + s->ver_sp[v]++] = ver;
}
static inline uint32_t top_ver(const SsaBuilder *restrict s, size_t v) {
  size_t sp = s->ver_sp[v];
  return sp == 0 ? 0 : s->ver_stk[v * (NB + 8) + sp - 1];
}

static void ssa_rename_block(SsaBuilder *restrict s, size_t b) {
  for (uint32_t pid = s->phi_head[b]; pid != NONE32; pid = s->phi_next[pid]) {
    size_t v = s->phis[pid].orig_var;
    uint32_t nv = s->next_ver++;
    s->phis[pid].ssa_dst = nv;
    push_ver(s, v, nv);
  }
  uint32_t ss = s->stmt_off[b], se = s->stmt_off[b + 1];
  for (uint32_t si = ss; si < se; si++) {
    uint32_t v0 = top_ver(s, s->stmts[si].src0);
    uint32_t v1 = top_ver(s, s->stmts[si].src1);
    uint32_t nv = s->next_ver++;
    s->stmts[si].ssa_s0 = v0;
    s->stmts[si].ssa_s1 = v1;
    s->stmts[si].ssa_dst = nv;
    push_ver(s, s->stmts[si].dst, nv);
  }
  size_t s0 = s->succ0[b], s1 = s->succ1[b];
  for (size_t which = 0; which < 2; which++) {
    size_t succ = which == 0 ? s0 : s1;
    if ((which == 1 && s1 == s0) || succ == b) continue;
    for (uint32_t spid = s->phi_head[succ]; spid != NONE32; spid = s->phi_next[spid]) {
      uint32_t tv = top_ver(s, s->phis[spid].orig_var);
      s->phis[spid].arg_hash = (s->phis[spid].arg_hash * 31ULL) ^ ((uint64_t)tv + 1ULL);
    }
  }
  for (uint32_t ch = s->dom_head[b]; ch != NONE32; ch = s->dom_next[ch]) {
    ssa_rename_block(s, ch);
  }
  for (uint32_t si = ss; si < se; si++) s->ver_sp[s->stmts[si].dst]--;
  for (uint32_t pid = s->phi_head[b]; pid != NONE32; pid = s->phi_next[pid]) {
    s->ver_sp[s->phis[pid].orig_var]--;
  }
}

static uint64_t ssa_run_pass(SsaBuilder *restrict s) {
  ssa_compute_dom_df(s);
  ssa_place_phis(s);
  for (size_t v = 0; v < NVAR; v++) { s->ver_sp[v] = 0; push_ver(s, v, (uint32_t)(v + 1)); }
  s->next_ver = NVAR + 1;
  ssa_rename_block(s, 0);
  uint64_t h = (uint64_t)s->phi_len * 0x9e3779b97f4a7c15ULL;
  for (size_t i = 0; i < s->phi_len; i++) {
    h = (h ^ ((uint64_t)s->phis[i].ssa_dst * 17ULL) ^ s->phis[i].arg_hash) * 0x100000001b3ULL;
  }
  for (size_t i = 0; i < MAX_STMT; i++) {
    Stmt st = s->stmts[i];
    h = (h ^ ((uint64_t)st.ssa_dst ^ ((uint64_t)st.ssa_s0 << 11) ^ ((uint64_t)st.ssa_s1 << 23))) * 0x100000001b3ULL;
  }
  return h;
}

int main(void) {
  SsaBuilder *ssa = (SsaBuilder *)calloc(1, sizeof(SsaBuilder));
  ssa_build_cfg(ssa, 0x26155a0000000261ULL);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 160; round++) {
    if ((round & 15) == 0) {
      ssa_build_cfg(ssa, 0x26155a0000000261ULL + (uint64_t)round * 0x517cc1b727220a95ULL);
    }
    checksum = (checksum ^ ssa_run_pass(ssa)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0125_cytron_ssa_rename checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(ssa);
  return 0;
}
