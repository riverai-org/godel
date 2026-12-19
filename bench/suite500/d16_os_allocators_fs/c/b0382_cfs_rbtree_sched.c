#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0382_cfs_rbtree_sched`): Linux CFS red-black tree vruntime scheduler. */

enum {
  NUM_TASKS = 256,
  RED = 1,
  BLACK = 0,
  ROUNDS = 18,
  TICKS_PER_ROUND = 12000
};

static const uint32_t NIL = 0xffffffffU;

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

typedef struct {
  uint64_t vruntime;
  uint32_t weight;
  uint32_t inv_weight;
  uint32_t parent;
  uint32_t left;
  uint32_t right;
  uint8_t color;
  uint8_t on_rq;
} SchedEntity;

typedef struct {
  SchedEntity tasks[NUM_TASKS];
  uint32_t root;
  uint32_t leftmost;
  uint64_t min_vruntime;
  size_t nr_running;
  uint64_t switches;
} CfsRunqueue;

static inline uint8_t color_of(const CfsRunqueue *restrict rq, uint32_t n) {
  return (n == NIL) ? BLACK : rq->tasks[n].color;
}

static inline bool ent_less(const CfsRunqueue *restrict rq, uint32_t a, uint32_t b) {
  uint64_t va = rq->tasks[a].vruntime;
  uint64_t vb = rq->tasks[b].vruntime;
  return (va < vb) || (va == vb && a < b);
}

static void rotate_left(CfsRunqueue *restrict rq, uint32_t x) {
  uint32_t y = rq->tasks[x].right;
  uint32_t yl = rq->tasks[y].left;
  rq->tasks[x].right = yl;
  if (yl != NIL) rq->tasks[yl].parent = x;
  uint32_t xp = rq->tasks[x].parent;
  rq->tasks[y].parent = xp;
  if (xp == NIL) rq->root = y;
  else if (rq->tasks[xp].left == x) rq->tasks[xp].left = y;
  else rq->tasks[xp].right = y;
  rq->tasks[y].left = x;
  rq->tasks[x].parent = y;
}

static void rotate_right(CfsRunqueue *restrict rq, uint32_t x) {
  uint32_t y = rq->tasks[x].left;
  uint32_t yr = rq->tasks[y].right;
  rq->tasks[x].left = yr;
  if (yr != NIL) rq->tasks[yr].parent = x;
  uint32_t xp = rq->tasks[x].parent;
  rq->tasks[y].parent = xp;
  if (xp == NIL) rq->root = y;
  else if (rq->tasks[xp].right == x) rq->tasks[xp].right = y;
  else rq->tasks[xp].left = y;
  rq->tasks[y].right = x;
  rq->tasks[x].parent = y;
}

static void insert_fixup(CfsRunqueue *restrict rq, uint32_t z) {
  while (rq->tasks[z].parent != NIL && color_of(rq, rq->tasks[z].parent) == RED) {
    uint32_t p = rq->tasks[z].parent;
    uint32_t g = rq->tasks[p].parent;
    if (g == NIL) break;
    if (p == rq->tasks[g].left) {
      uint32_t u = rq->tasks[g].right;
      if (color_of(rq, u) == RED) {
        rq->tasks[p].color = BLACK;
        rq->tasks[u].color = BLACK;
        rq->tasks[g].color = RED;
        z = g;
      } else {
        if (z == rq->tasks[p].right) {
          z = p;
          rotate_left(rq, z);
        }
        uint32_t np = rq->tasks[z].parent;
        uint32_t ng = rq->tasks[np].parent;
        rq->tasks[np].color = BLACK;
        rq->tasks[ng].color = RED;
        rotate_right(rq, ng);
      }
    } else {
      uint32_t u = rq->tasks[g].left;
      if (color_of(rq, u) == RED) {
        rq->tasks[p].color = BLACK;
        rq->tasks[u].color = BLACK;
        rq->tasks[g].color = RED;
        z = g;
      } else {
        if (z == rq->tasks[p].left) {
          z = p;
          rotate_right(rq, z);
        }
        uint32_t np = rq->tasks[z].parent;
        uint32_t ng = rq->tasks[np].parent;
        rq->tasks[np].color = BLACK;
        rq->tasks[ng].color = RED;
        rotate_left(rq, ng);
      }
    }
  }
  if (rq->root != NIL) rq->tasks[rq->root].color = BLACK;
}

static void cfs_enqueue(CfsRunqueue *restrict rq, uint32_t tid) {
  if (rq->tasks[tid].on_rq == 1) return;
  rq->tasks[tid].left = NIL;
  rq->tasks[tid].right = NIL;
  rq->tasks[tid].color = RED;
  rq->tasks[tid].on_rq = 1;
  uint32_t y = NIL, x = rq->root;
  bool is_leftmost = true;
  while (x != NIL) {
    y = x;
    if (ent_less(rq, tid, x)) {
      x = rq->tasks[x].left;
    } else {
      is_leftmost = false;
      x = rq->tasks[x].right;
    }
  }
  rq->tasks[tid].parent = y;
  if (y == NIL) rq->root = tid;
  else if (ent_less(rq, tid, y)) rq->tasks[y].left = tid;
  else rq->tasks[y].right = tid;
  if (is_leftmost) rq->leftmost = tid;
  rq->nr_running++;
  insert_fixup(rq, tid);
}

static inline void transplant(CfsRunqueue *restrict rq, uint32_t u, uint32_t v) {
  uint32_t up = rq->tasks[u].parent;
  if (up == NIL) rq->root = v;
  else if (u == rq->tasks[up].left) rq->tasks[up].left = v;
  else rq->tasks[up].right = v;
  if (v != NIL) rq->tasks[v].parent = up;
}

static inline uint32_t find_min(const CfsRunqueue *restrict rq, uint32_t n) {
  while (n != NIL && rq->tasks[n].left != NIL) n = rq->tasks[n].left;
  return n;
}

static void delete_fixup(CfsRunqueue *restrict rq, uint32_t x, uint32_t xp) {
  while (x != rq->root && color_of(rq, x) == BLACK && xp != NIL) {
    if (x == rq->tasks[xp].left) {
      uint32_t w = rq->tasks[xp].right;
      if (w == NIL) break;
      if (color_of(rq, w) == RED) {
        rq->tasks[w].color = BLACK;
        rq->tasks[xp].color = RED;
        rotate_left(rq, xp);
        w = rq->tasks[xp].right;
        if (w == NIL) break;
      }
      if (color_of(rq, rq->tasks[w].left) == BLACK && color_of(rq, rq->tasks[w].right) == BLACK) {
        rq->tasks[w].color = RED;
        x = xp;
        xp = rq->tasks[x].parent;
      } else {
        if (color_of(rq, rq->tasks[w].right) == BLACK) {
          uint32_t wl = rq->tasks[w].left;
          if (wl != NIL) rq->tasks[wl].color = BLACK;
          rq->tasks[w].color = RED;
          rotate_right(rq, w);
          w = rq->tasks[xp].right;
        }
        if (w != NIL) {
          rq->tasks[w].color = rq->tasks[xp].color;
          rq->tasks[xp].color = BLACK;
          uint32_t wr = rq->tasks[w].right;
          if (wr != NIL) rq->tasks[wr].color = BLACK;
          rotate_left(rq, xp);
        }
        x = rq->root;
        break;
      }
    } else {
      uint32_t w = rq->tasks[xp].left;
      if (w == NIL) break;
      if (color_of(rq, w) == RED) {
        rq->tasks[w].color = BLACK;
        rq->tasks[xp].color = RED;
        rotate_right(rq, xp);
        w = rq->tasks[xp].left;
        if (w == NIL) break;
      }
      if (color_of(rq, rq->tasks[w].right) == BLACK && color_of(rq, rq->tasks[w].left) == BLACK) {
        rq->tasks[w].color = RED;
        x = xp;
        xp = rq->tasks[x].parent;
      } else {
        if (color_of(rq, rq->tasks[w].left) == BLACK) {
          uint32_t wr = rq->tasks[w].right;
          if (wr != NIL) rq->tasks[wr].color = BLACK;
          rq->tasks[w].color = RED;
          rotate_left(rq, w);
          w = rq->tasks[xp].left;
        }
        if (w != NIL) {
          rq->tasks[w].color = rq->tasks[xp].color;
          rq->tasks[xp].color = BLACK;
          uint32_t wl = rq->tasks[w].left;
          if (wl != NIL) rq->tasks[wl].color = BLACK;
          rotate_right(rq, xp);
        }
        x = rq->root;
        break;
      }
    }
  }
  if (x != NIL) rq->tasks[x].color = BLACK;
}

static void cfs_dequeue(CfsRunqueue *restrict rq, uint32_t z) {
  if (rq->tasks[z].on_rq == 0) return;
  rq->tasks[z].on_rq = 0;
  rq->nr_running--;
  uint32_t y = z;
  uint8_t y_orig = rq->tasks[z].color;
  uint32_t x = NIL, xp = NIL;
  if (rq->tasks[z].left == NIL) {
    x = rq->tasks[z].right;
    xp = rq->tasks[z].parent;
    transplant(rq, z, x);
  } else if (rq->tasks[z].right == NIL) {
    x = rq->tasks[z].left;
    xp = rq->tasks[z].parent;
    transplant(rq, z, x);
  } else {
    y = find_min(rq, rq->tasks[z].right);
    y_orig = rq->tasks[y].color;
    x = rq->tasks[y].right;
    if (rq->tasks[y].parent == z) {
      xp = y;
    } else {
      xp = rq->tasks[y].parent;
      transplant(rq, y, x);
      rq->tasks[y].right = rq->tasks[z].right;
      rq->tasks[rq->tasks[y].right].parent = y;
    }
    transplant(rq, z, y);
    rq->tasks[y].left = rq->tasks[z].left;
    rq->tasks[rq->tasks[y].left].parent = y;
    rq->tasks[y].color = rq->tasks[z].color;
  }
  if (y_orig == BLACK) delete_fixup(rq, x, xp);
  rq->leftmost = find_min(rq, rq->root);
}

static uint64_t run_cfs_round(CfsRunqueue *restrict rq, uint64_t seed) {
  static const uint32_t weights[8] = {3121, 1991, 1277, 1024, 820, 526, 335, 172};
  rq->root = NIL;
  rq->leftmost = NIL;
  rq->min_vruntime = 0;
  rq->nr_running = 0;
  rq->switches = 0;
  uint64_t rng = seed;
  for (size_t i = 0; i < NUM_TASKS; i++) {
    rng = splitmix64(rng);
    uint32_t w = weights[i & 7U];
    rq->tasks[i] = (SchedEntity){rng & 1023ULL, w, 0xffffffffU / w, NIL, NIL, NIL, BLACK, 0};
    if ((i & 3U) != 0U) cfs_enqueue(rq, (uint32_t)i);
  }
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t tick = 0; tick < TICKS_PER_ROUND; tick++) {
    rng = splitmix64(rng);
    uint32_t picked = rq->leftmost;
    if (picked != NIL) {
      cfs_dequeue(rq, picked);
      uint64_t delta_exec = ((rng >> 8) & 255ULL) + 16ULL;
      uint64_t delta_v = (delta_exec * 1024ULL * (uint64_t)rq->tasks[picked].inv_weight) >> 32;
      rq->tasks[picked].vruntime += delta_v + 1ULL;
      rq->switches++;
      if (((rng >> 16) & 7ULL) != 0ULL) cfs_enqueue(rq, picked);
      if (rq->leftmost != NIL) {
        uint64_t lv = rq->tasks[rq->leftmost].vruntime;
        if (lv > rq->min_vruntime) rq->min_vruntime = lv;
      }
      hash = (hash ^ ((uint64_t)picked + rq->tasks[picked].vruntime + (uint64_t)tick)) * 0x100000001b3ULL;
    }
    size_t wake = (size_t)(rng >> 24) & (NUM_TASKS - 1);
    if (rq->tasks[wake].on_rq == 0) {
      uint64_t floor_v = (rq->min_vruntime > 4096ULL) ? (rq->min_vruntime - 4096ULL) : 0ULL;
      if (rq->tasks[wake].vruntime < floor_v) rq->tasks[wake].vruntime = floor_v;
      cfs_enqueue(rq, (uint32_t)wake);
    }
  }
  return hash ^ rq->min_vruntime ^ (rq->switches << 16) ^ (uint64_t)rq->nr_running;
}

int main(void) {
  CfsRunqueue *rq = (CfsRunqueue *)calloc(1, sizeof(CfsRunqueue));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x763aabbccddeeff0ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_cfs_round(rq, 0x76300001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0382_cfs_rbtree_sched checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(rq);
  return 0;
}
