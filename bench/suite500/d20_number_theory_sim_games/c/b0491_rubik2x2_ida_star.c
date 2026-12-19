#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0491_rubik2x2_ida_star`): Rubik's 2x2x2 cube optimal
   IDA* solver using factored corner-permutation (7! = 5040) and
   corner-orientation (3^6 = 729) coordinate move tables + exact BFS pruning
   tables across scrambled cubes (HTM metric, up to God's number 11). */

enum { N_PERM = 5040, N_ORI = 729, N_MOVES = 9, SCRAMBLES = 80 };

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

typedef struct {
  uint8_t perm[7];
  uint8_t ori[7];
} Cube2;

static size_t encode_perm(const Cube2 *c) {
  size_t code = 0;
  for (size_t i = 0; i < 7; i++) {
    size_t smaller = 0;
    for (size_t j = i + 1; j < 7; j++) {
      if (c->perm[j] < c->perm[i]) smaller++;
    }
    code = code * (7 - i) + smaller;
  }
  return code;
}

static void decode_perm(size_t code, uint8_t perm[7]) {
  size_t lehmer[7];
  for (size_t i = 7; i > 0;) {
    i--;
    size_t base = 7 - i;
    lehmer[i] = code % base;
    code /= base;
  }
  uint8_t avail[7] = {0, 1, 2, 3, 4, 5, 6};
  for (size_t k = 0; k < 7; k++) {
    size_t idx = lehmer[k];
    perm[k] = avail[idx];
    for (size_t m = idx; m < 6 - k; m++) avail[m] = avail[m + 1];
  }
}

static size_t encode_ori(const Cube2 *c) {
  size_t code = 0;
  for (size_t i = 0; i < 6; i++) code = code * 3 + c->ori[i];
  return code;
}

static void decode_ori(size_t code, uint8_t ori[7]) {
  uint8_t sum = 0;
  for (size_t i = 6; i > 0;) {
    i--;
    ori[i] = (uint8_t)(code % 3);
    sum += ori[i];
    code /= 3;
  }
  ori[6] = (uint8_t)((3 - (sum % 3)) % 3);
}

static Cube2 apply_qt(Cube2 r, size_t face) {
  if (face == 0) {
    uint8_t tp = r.perm[3], to = r.ori[3];
    r.perm[3] = r.perm[2]; r.perm[2] = r.perm[1]; r.perm[1] = r.perm[0]; r.perm[0] = tp;
    r.ori[3] = r.ori[2]; r.ori[2] = r.ori[1]; r.ori[1] = r.ori[0]; r.ori[0] = to;
  } else if (face == 1) {
    uint8_t p1 = r.perm[1], o1 = r.ori[1];
    r.perm[1] = r.perm[2]; r.ori[1] = (uint8_t)((r.ori[2] + 2) % 3);
    r.perm[2] = r.perm[6]; r.ori[2] = (uint8_t)((r.ori[6] + 1) % 3);
    r.perm[6] = r.perm[5]; r.ori[6] = (uint8_t)((r.ori[5] + 2) % 3);
    r.perm[5] = p1;        r.ori[5] = (uint8_t)((o1 + 1) % 3);
  } else {
    uint8_t p3 = r.perm[3], o3 = r.ori[3];
    r.perm[3] = r.perm[4]; r.ori[3] = (uint8_t)((r.ori[4] + 1) % 3);
    r.perm[4] = r.perm[5]; r.ori[4] = (uint8_t)((r.ori[5] + 2) % 3);
    r.perm[5] = r.perm[2]; r.ori[5] = (uint8_t)((r.ori[2] + 1) % 3);
    r.perm[2] = p3;        r.ori[2] = (uint8_t)((o3 + 2) % 3);
  }
  return r;
}

typedef struct {
  uint16_t perm_mv[N_PERM * N_MOVES];
  uint16_t ori_mv[N_ORI * N_MOVES];
  uint8_t dist_perm[N_PERM];
  uint8_t dist_ori[N_ORI];
  uint64_t nodes;
} RubikSolver;

static void rubik_init(RubikSolver *restrict s) {
  for (size_t p = 0; p < N_PERM; p++) {
    Cube2 base;
    decode_perm(p, base.perm);
    memset(base.ori, 0, 7);
    for (size_t f = 0; f < 3; f++) {
      Cube2 c1 = apply_qt(base, f), c2 = apply_qt(c1, f), c3 = apply_qt(c2, f);
      s->perm_mv[p * N_MOVES + f * 3] = (uint16_t)encode_perm(&c1);
      s->perm_mv[p * N_MOVES + f * 3 + 1] = (uint16_t)encode_perm(&c2);
      s->perm_mv[p * N_MOVES + f * 3 + 2] = (uint16_t)encode_perm(&c3);
    }
  }
  for (size_t o = 0; o < N_ORI; o++) {
    Cube2 base = {{0, 1, 2, 3, 4, 5, 6}, {0}};
    decode_ori(o, base.ori);
    for (size_t f = 0; f < 3; f++) {
      Cube2 c1 = apply_qt(base, f), c2 = apply_qt(c1, f), c3 = apply_qt(c2, f);
      s->ori_mv[o * N_MOVES + f * 3] = (uint16_t)encode_ori(&c1);
      s->ori_mv[o * N_MOVES + f * 3 + 1] = (uint16_t)encode_ori(&c2);
      s->ori_mv[o * N_MOVES + f * 3 + 2] = (uint16_t)encode_ori(&c3);
    }
  }
  uint16_t q[N_PERM];
  memset(s->dist_perm, 255, N_PERM);
  s->dist_perm[0] = 0;
  q[0] = 0;
  for (size_t head = 0, tail = 1; head < tail;) {
    size_t cur = q[head++];
    uint8_t nd = (uint8_t)(s->dist_perm[cur] + 1);
    for (size_t m = 0; m < N_MOVES; m++) {
      size_t nxt = s->perm_mv[cur * N_MOVES + m];
      if (s->dist_perm[nxt] == 255) {
        s->dist_perm[nxt] = nd;
        q[tail++] = (uint16_t)nxt;
      }
    }
  }
  memset(s->dist_ori, 255, N_ORI);
  s->dist_ori[0] = 0;
  q[0] = 0;
  for (size_t head = 0, tail = 1; head < tail;) {
    size_t cur = q[head++];
    uint8_t nd = (uint8_t)(s->dist_ori[cur] + 1);
    for (size_t m = 0; m < N_MOVES; m++) {
      size_t nxt = s->ori_mv[cur * N_MOVES + m];
      if (s->dist_ori[nxt] == 255) {
        s->dist_ori[nxt] = nd;
        q[tail++] = (uint16_t)nxt;
      }
    }
  }
  s->nodes = 0;
}

static bool rubik_dfs(RubikSolver *restrict s, size_t p, size_t o, size_t last_face, size_t rem,
                      uint8_t *restrict path) {
  s->nodes++;
  size_t dp = s->dist_perm[p], do_ = s->dist_ori[o];
  size_t h = dp > do_ ? dp : do_;
  if (h == 0) return true;
  if (h > rem || rem == 0) return false;
  for (size_t m = 0; m < N_MOVES; m++) {
    size_t face = m / 3;
    if (face == last_face) continue;
    path[rem] = (uint8_t)m;
    if (rubik_dfs(s, s->perm_mv[p * N_MOVES + m], s->ori_mv[o * N_MOVES + m], face, rem - 1, path))
      return true;
  }
  return false;
}

static size_t rubik_solve(RubikSolver *restrict s, size_t p, size_t o, uint64_t *out_h) {
  uint8_t path[16] = {0};
  size_t dp = s->dist_perm[p], do_ = s->dist_ori[o];
  size_t start_d = dp > do_ ? dp : do_;
  for (size_t bound = start_d; bound <= 11; bound++) {
    if (rubik_dfs(s, p, o, 99, bound, path)) {
      uint64_t h = (uint64_t)bound;
      for (size_t k = 1; k <= bound; k++) h = fnv_mix(h, path[k]);
      *out_h = h;
      return bound;
    }
  }
  *out_h = 0;
  return 12;
}

int main(void) {
  uint64_t t0 = clock_ns();
  RubikSolver *solver = malloc(sizeof(RubikSolver));
  rubik_init(solver);
  uint64_t rng = 0x979202021da57a71ULL;
  uint64_t checksum = FNV_OFFSET, total_len = 0;

  for (size_t sc = 0; sc < SCRAMBLES; sc++) {
    size_t p = 0, o = 0, last_f = 99;
    for (int step = 0; step < 20; step++) {
      rng = splitmix64(rng);
      size_t m = (size_t)(rng % N_MOVES);
      if (m / 3 == last_f) m = (m + 3) % N_MOVES;
      last_f = m / 3;
      p = solver->perm_mv[p * N_MOVES + m];
      o = solver->ori_mv[o * N_MOVES + m];
    }
    uint64_t ph = 0;
    size_t len = rubik_solve(solver, p, o, &ph);
    total_len += (uint64_t)len;
    checksum = fnv_mix(checksum, ph);
  }
  checksum = fnv_mix(checksum, total_len);
  checksum = fnv_mix(checksum, solver->nodes);

  free(solver);
  uint64_t t1 = clock_ns();
  printf("RESULT b0491_rubik2x2_ida_star checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
