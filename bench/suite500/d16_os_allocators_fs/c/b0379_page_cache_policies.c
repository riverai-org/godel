#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0379_page_cache_policies`): Multi-policy page cache suite (LRU/Clock-Pro/2Q/ARC/W-TinyLFU). */

enum {
  KEY_SPACE = 4096,
  CAP = 256,
  TRACE_LEN = 32768,
  CMS_W = 256,
  CMS_MASK = 255,
  ROUNDS = 12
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
  uint32_t head;
  uint32_t tail;
  size_t len;
} PageDList;

typedef struct {
  uint32_t prev[KEY_SPACE];
  uint32_t next[KEY_SPACE];
  uint8_t loc[KEY_SPACE];
} ListPool;

static void lp_reset(ListPool *restrict lp) {
  for (size_t i = 0; i < KEY_SPACE; i++) {
    lp->prev[i] = NIL;
    lp->next[i] = NIL;
    lp->loc[i] = 0;
  }
}

static inline PageDList lp_push_front(ListPool *restrict lp, PageDList q, uint32_t key, uint8_t tag) {
  lp->prev[key] = NIL;
  lp->next[key] = q.head;
  lp->loc[key] = tag;
  if (q.head != NIL) lp->prev[q.head] = key;
  uint32_t nt = (q.tail == NIL) ? key : q.tail;
  return (PageDList){key, nt, q.len + 1};
}

static inline PageDList lp_remove(ListPool *restrict lp, PageDList q, uint32_t key) {
  uint32_t p = lp->prev[key];
  uint32_t n = lp->next[key];
  uint32_t nh = q.head;
  uint32_t nt = q.tail;
  if (p != NIL) lp->next[p] = n;
  else nh = n;
  if (n != NIL) lp->prev[n] = p;
  else nt = p;
  lp->prev[key] = NIL;
  lp->next[key] = NIL;
  lp->loc[key] = 0;
  return (PageDList){nh, nt, q.len - 1};
}

static inline PageDList lp_pop_back(ListPool *restrict lp, PageDList q, uint32_t *restrict out_k) {
  uint32_t k = q.tail;
  *out_k = k;
  if (k == NIL) return q;
  return lp_remove(lp, q, k);
}

static void build_trace(uint32_t *restrict trace, uint64_t seed) {
  uint64_t rng = seed;
  uint32_t scan_pos = 1024;
  for (size_t i = 0; i < TRACE_LEN; i++) {
    rng = splitmix64(rng);
    uint64_t mode = rng & 15ULL;
    if (mode < 9ULL) {
      trace[i] = (uint32_t)(rng >> 8) % 192U;
    } else if (mode < 13ULL) {
      trace[i] = 192U + ((uint32_t)(rng >> 8) % 768U);
    } else {
      scan_pos = (scan_pos + 1U) & 4095U;
      trace[i] = scan_pos;
    }
  }
}

static uint64_t eval_lru(const uint32_t *restrict trace, ListPool *restrict lp) {
  lp_reset(lp);
  PageDList q = {NIL, NIL, 0};
  uint64_t hits = 0, evicts = 0;
  for (size_t i = 0; i < TRACE_LEN; i++) {
    uint32_t k = trace[i];
    if (lp->loc[k] == 1) {
      hits++;
      q = lp_remove(lp, q, k);
      q = lp_push_front(lp, q, k, 1);
    } else {
      if (q.len >= CAP) {
        uint32_t ev = NIL;
        q = lp_pop_back(lp, q, &ev);
        evicts += (uint64_t)ev + 1ULL;
      }
      q = lp_push_front(lp, q, k, 1);
    }
  }
  return (hits << 20) ^ evicts;
}

static uint64_t eval_clock_pro(const uint32_t *restrict trace, uint32_t *restrict ring,
                               uint8_t *restrict refb, uint8_t *restrict kind,
                               uint32_t *restrict pos) {
  for (size_t i = 0; i < KEY_SPACE; i++) {
    pos[i] = NIL;
    kind[i] = 0;
  }
  for (size_t i = 0; i < CAP; i++) {
    ring[i] = NIL;
    refb[i] = 0;
  }
  size_t hand = 0, filled = 0, cold_target = CAP / 4;
  uint64_t hits = 0, evicts = 0;
  for (size_t i = 0; i < TRACE_LEN; i++) {
    uint32_t k = trace[i];
    if (pos[k] != NIL) {
      size_t slot = pos[k];
      hits++;
      refb[slot] = 1;
      if (kind[k] == 1) kind[k] = 2;
    } else {
      int was_test = (kind[k] == 3);
      if (was_test && cold_target + 4 < CAP) cold_target += 4;
      else if (cold_target > 16) cold_target -= 1;
      size_t slot = 0;
      if (filled < CAP) {
        slot = filled++;
      } else {
        for (size_t s = 0; s < CAP * 3; s++) {
          uint32_t cand = ring[hand];
          if (refb[hand] == 0 && (kind[cand] == 1 || (hand & 3U) == 0U)) {
            slot = hand;
            pos[cand] = NIL;
            kind[cand] = 3;
            evicts += (uint64_t)cand + 1ULL;
            hand = (hand + 1) & (CAP - 1);
            break;
          }
          refb[hand] = 0;
          if (kind[cand] == 2) kind[cand] = 1;
          hand = (hand + 1) & (CAP - 1);
        }
      }
      ring[slot] = k;
      refb[slot] = 1;
      pos[k] = (uint32_t)slot;
      kind[k] = was_test ? 2 : 1;
    }
  }
  return (hits << 20) ^ evicts ^ (uint64_t)cold_target;
}

static uint64_t eval_2q(const uint32_t *restrict trace, ListPool *restrict lp) {
  lp_reset(lp);
  PageDList a1in = {NIL, NIL, 0}, a1out = {NIL, NIL, 0}, am = {NIL, NIL, 0};
  const size_t kin = CAP / 4, kout = CAP / 2;
  uint64_t hits = 0, evicts = 0;
  for (size_t i = 0; i < TRACE_LEN; i++) {
    uint32_t k = trace[i];
    uint8_t loc = lp->loc[k];
    if (loc == 3) {
      hits++;
      am = lp_remove(lp, am, k);
      am = lp_push_front(lp, am, k, 3);
    } else if (loc == 1) {
      hits++;
    } else if (loc == 2) {
      a1out = lp_remove(lp, a1out, k);
      if (a1in.len + am.len >= CAP) {
        uint32_t ev = NIL;
        if (a1in.len > kin) {
          a1in = lp_pop_back(lp, a1in, &ev);
          a1out = lp_push_front(lp, a1out, ev, 2);
          if (a1out.len > kout) {
            uint32_t drop = NIL;
            a1out = lp_pop_back(lp, a1out, &drop);
          }
          evicts += (uint64_t)ev;
        } else {
          am = lp_pop_back(lp, am, &ev);
          evicts += (uint64_t)ev;
        }
      }
      am = lp_push_front(lp, am, k, 3);
    } else {
      if (a1in.len + am.len >= CAP) {
        uint32_t ev = NIL;
        if (a1in.len >= kin) {
          a1in = lp_pop_back(lp, a1in, &ev);
          a1out = lp_push_front(lp, a1out, ev, 2);
          if (a1out.len > kout) {
            uint32_t drop = NIL;
            a1out = lp_pop_back(lp, a1out, &drop);
          }
          evicts += (uint64_t)ev;
        } else {
          am = lp_pop_back(lp, am, &ev);
          evicts += (uint64_t)ev;
        }
      }
      a1in = lp_push_front(lp, a1in, k, 1);
    }
  }
  return (hits << 20) ^ evicts;
}

static uint64_t eval_arc(const uint32_t *restrict trace, ListPool *restrict lp) {
  lp_reset(lp);
  PageDList t1 = {NIL, NIL, 0}, t2 = {NIL, NIL, 0}, b1 = {NIL, NIL, 0}, b2 = {NIL, NIL, 0};
  size_t p = 0;
  uint64_t hits = 0, evicts = 0;
  for (size_t i = 0; i < TRACE_LEN; i++) {
    uint32_t k = trace[i];
    uint8_t loc = lp->loc[k];
    if (loc == 1) {
      hits++;
      t1 = lp_remove(lp, t1, k);
      t2 = lp_push_front(lp, t2, k, 2);
    } else if (loc == 2) {
      hits++;
      t2 = lp_remove(lp, t2, k);
      t2 = lp_push_front(lp, t2, k, 2);
    } else if (loc == 3) {
      size_t delta = (b1.len >= b2.len) ? 1 : (b2.len / b1.len);
      p = (p + delta < CAP) ? (p + delta) : CAP;
      uint32_t ev = NIL;
      if (t1.len > 0 && (t1.len > p || t2.len == 0)) {
        t1 = lp_pop_back(lp, t1, &ev);
        b1 = lp_push_front(lp, b1, ev, 3);
        evicts += (uint64_t)ev;
      } else if (t2.len > 0) {
        t2 = lp_pop_back(lp, t2, &ev);
        b2 = lp_push_front(lp, b2, ev, 4);
        evicts += (uint64_t)ev;
      }
      b1 = lp_remove(lp, b1, k);
      t2 = lp_push_front(lp, t2, k, 2);
    } else if (loc == 4) {
      size_t delta = (b2.len >= b1.len) ? 1 : (b1.len / b2.len);
      p = (p > delta) ? (p - delta) : 0;
      uint32_t ev = NIL;
      if (t1.len > 0 && (t1.len >= p || t2.len == 0)) {
        t1 = lp_pop_back(lp, t1, &ev);
        b1 = lp_push_front(lp, b1, ev, 3);
        evicts += (uint64_t)ev;
      } else if (t2.len > 0) {
        t2 = lp_pop_back(lp, t2, &ev);
        b2 = lp_push_front(lp, b2, ev, 4);
        evicts += (uint64_t)ev;
      }
      b2 = lp_remove(lp, b2, k);
      t2 = lp_push_front(lp, t2, k, 2);
    } else {
      uint32_t ev = NIL;
      if (t1.len + b1.len == CAP) {
        if (t1.len < CAP) {
          b1 = lp_pop_back(lp, b1, &ev);
          if (t1.len > 0 && (t1.len > p || t2.len == 0)) {
            t1 = lp_pop_back(lp, t1, &ev);
            b1 = lp_push_front(lp, b1, ev, 3);
            evicts += (uint64_t)ev;
          } else if (t2.len > 0) {
            t2 = lp_pop_back(lp, t2, &ev);
            b2 = lp_push_front(lp, b2, ev, 4);
            evicts += (uint64_t)ev;
          }
        } else {
          t1 = lp_pop_back(lp, t1, &ev);
          evicts += (uint64_t)ev;
        }
      } else {
        size_t total = t1.len + t2.len + b1.len + b2.len;
        if (total >= CAP) {
          if (total >= 2 * CAP && b2.len > 0) b2 = lp_pop_back(lp, b2, &ev);
          if (t1.len + t2.len >= CAP) {
            if (t1.len > 0 && (t1.len > p || t2.len == 0)) {
              t1 = lp_pop_back(lp, t1, &ev);
              b1 = lp_push_front(lp, b1, ev, 3);
              evicts += (uint64_t)ev;
            } else if (t2.len > 0) {
              t2 = lp_pop_back(lp, t2, &ev);
              b2 = lp_push_front(lp, b2, ev, 4);
              evicts += (uint64_t)ev;
            }
          }
        }
      }
      t1 = lp_push_front(lp, t1, k, 1);
    }
  }
  return (hits << 20) ^ evicts ^ ((uint64_t)p << 40);
}

static inline uint8_t cms_est(const uint8_t *restrict cms, uint32_t key) {
  size_t k = (size_t)key;
  size_t h0 = ((k * 2654435761ULL) >> 16) & CMS_MASK;
  size_t h1 = ((k * 2246822519ULL) >> 16) & CMS_MASK;
  size_t h2 = ((k * 3266489917ULL) >> 16) & CMS_MASK;
  size_t h3 = ((k * 668265263ULL) >> 16) & CMS_MASK;
  uint8_t m = cms[h0];
  if (cms[CMS_W + h1] < m) m = cms[CMS_W + h1];
  if (cms[2 * CMS_W + h2] < m) m = cms[2 * CMS_W + h2];
  if (cms[3 * CMS_W + h3] < m) m = cms[3 * CMS_W + h3];
  return m;
}

static inline void cms_inc(uint8_t *restrict cms, uint32_t key) {
  size_t k = (size_t)key;
  size_t h0 = ((k * 2654435761ULL) >> 16) & CMS_MASK;
  size_t h1 = ((k * 2246822519ULL) >> 16) & CMS_MASK;
  size_t h2 = ((k * 3266489917ULL) >> 16) & CMS_MASK;
  size_t h3 = ((k * 668265263ULL) >> 16) & CMS_MASK;
  if (cms[h0] < 15) cms[h0]++;
  if (cms[CMS_W + h1] < 15) cms[CMS_W + h1]++;
  if (cms[2 * CMS_W + h2] < 15) cms[2 * CMS_W + h2]++;
  if (cms[3 * CMS_W + h3] < 15) cms[3 * CMS_W + h3]++;
}

static uint64_t eval_wtinylfu(const uint32_t *restrict trace, ListPool *restrict lp,
                              uint8_t *restrict cms) {
  lp_reset(lp);
  for (size_t i = 0; i < 4 * CMS_W; i++) cms[i] = 0;
  PageDList win = {NIL, NIL, 0}, main_q = {NIL, NIL, 0};
  const size_t win_cap = 16, main_cap = CAP - win_cap;
  uint64_t hits = 0, admitted = 0;
  for (size_t i = 0; i < TRACE_LEN; i++) {
    uint32_t k = trace[i];
    cms_inc(cms, k);
    if ((i & 2047U) == 2047U) {
      for (size_t c = 0; c < 4 * CMS_W; c++) cms[c] >>= 1;
    }
    uint8_t loc = lp->loc[k];
    if (loc == 1) {
      hits++;
      win = lp_remove(lp, win, k);
      win = lp_push_front(lp, win, k, 1);
    } else if (loc == 2) {
      hits++;
      main_q = lp_remove(lp, main_q, k);
      main_q = lp_push_front(lp, main_q, k, 2);
    } else {
      win = lp_push_front(lp, win, k, 1);
      if (win.len > win_cap) {
        uint32_t cand = NIL;
        win = lp_pop_back(lp, win, &cand);
        if (main_q.len < main_cap) {
          main_q = lp_push_front(lp, main_q, cand, 2);
          admitted++;
        } else {
          uint32_t victim = main_q.tail;
          if (cms_est(cms, cand) >= cms_est(cms, victim)) {
            uint32_t drop = NIL;
            main_q = lp_pop_back(lp, main_q, &drop);
            main_q = lp_push_front(lp, main_q, cand, 2);
            admitted++;
          }
        }
      }
    }
  }
  return (hits << 20) ^ admitted;
}

int main(void) {
  uint32_t *trace = (uint32_t *)malloc(TRACE_LEN * sizeof(uint32_t));
  ListPool *lp = (ListPool *)calloc(1, sizeof(ListPool));
  uint32_t ring[CAP];
  uint8_t refb[CAP];
  uint8_t *kind = (uint8_t *)malloc(KEY_SPACE * sizeof(uint8_t));
  uint32_t *pos = (uint32_t *)malloc(KEY_SPACE * sizeof(uint32_t));
  uint8_t cms[4 * CMS_W];
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7590123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    build_trace(trace, 0x75900001ULL + (uint64_t)r * 0x9e3779b9ULL);
    uint64_t h1 = eval_lru(trace, lp);
    uint64_t h2 = eval_clock_pro(trace, ring, refb, kind, pos);
    uint64_t h3 = eval_2q(trace, lp);
    uint64_t h4 = eval_arc(trace, lp);
    uint64_t h5 = eval_wtinylfu(trace, lp, cms);
    checksum = (checksum ^ h1 ^ (h2 * 3ULL) ^ (h3 * 5ULL) ^ (h4 * 7ULL) ^ (h5 * 11ULL)) *
               0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0379_page_cache_policies checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(pos);
  free(kind);
  free(lp);
  free(trace);
  return 0;
}
