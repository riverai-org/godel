#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NUM_RUNS = 8, RUN_CAP = 8192, FENCE_STRIDE = 64 };
static const uint64_t TOMBSTONE = 0xffffffffffffffffULL;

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

typedef struct {
  uint64_t key;
  uint64_t val;
  uint64_t seq;
} Entry;

static inline bool entry_before(Entry a, Entry b) {
  return a.key < b.key || (a.key == b.key && a.seq > b.seq);
}

static void mergesort_entries(Entry *restrict a, Entry *restrict tmp, size_t n) {
  for (size_t width = 1; width < n; width <<= 1) {
    for (size_t left = 0; left < n; left += width << 1) {
      size_t mid = left + width < n ? left + width : n;
      size_t right = left + (width << 1) < n ? left + (width << 1) : n;
      size_t i = left, j = mid, k = left;
      while (i < mid && j < right) {
        if (entry_before(a[i], a[j])) tmp[k++] = a[i++];
        else tmp[k++] = a[j++];
      }
      while (i < mid) tmp[k++] = a[i++];
      while (j < right) tmp[k++] = a[j++];
      memcpy(a + left, tmp + left, (right - left) * sizeof(Entry));
    }
  }
}

static size_t flush_memtable(Entry *restrict dst, Entry *restrict tmp, size_t n) {
  mergesort_entries(dst, tmp, n);
  size_t out_n = 0;
  size_t i = 0;
  while (i < n) {
    Entry e = dst[i];
    dst[out_n++] = e;
    i++;
    while (i < n && dst[i].key == e.key) i++;
  }
  return out_n;
}

typedef struct {
  uint64_t key;
  uint64_t seq;
  size_t run_id;
} HeapItem;

static inline bool heap_less(HeapItem a, HeapItem b) {
  return a.key < b.key || (a.key == b.key && a.seq > b.seq);
}

static inline void sift_down(HeapItem *restrict heap, size_t hlen, size_t i) {
  for (;;) {
    size_t l = (i << 1) + 1;
    if (l >= hlen) break;
    size_t best = l;
    size_t r = l + 1;
    if (r < hlen && heap_less(heap[r], heap[l])) best = r;
    if (heap_less(heap[best], heap[i])) {
      HeapItem tmp = heap[i];
      heap[i] = heap[best];
      heap[best] = tmp;
      i = best;
    } else {
      break;
    }
  }
}

static size_t compact_runs(const Entry *restrict runs, const size_t *restrict run_lens,
                           uint64_t *restrict out_keys, uint64_t *restrict out_vals) {
  size_t pos[NUM_RUNS];
  HeapItem heap[NUM_RUNS];
  size_t hlen = 0;
  for (size_t r = 0; r < NUM_RUNS; r++) {
    pos[r] = 0;
    if (run_lens[r] > 0) {
      Entry e = runs[r * RUN_CAP];
      heap[hlen++] = (HeapItem){e.key, e.seq, r};
    }
  }
  for (size_t b = hlen / 2; b > 0; b--) sift_down(heap, hlen, b - 1);

  size_t out_n = 0;
  bool has_prev = false;
  uint64_t prev_key = 0;

  while (hlen > 0) {
    HeapItem top = heap[0];
    size_t r = top.run_id;
    size_t p = pos[r];
    Entry e = runs[r * RUN_CAP + p];
    size_t np = p + 1;
    pos[r] = np;
    if (np < run_lens[r]) {
      Entry ne = runs[r * RUN_CAP + np];
      heap[0] = (HeapItem){ne.key, ne.seq, r};
      sift_down(heap, hlen, 0);
    } else {
      hlen--;
      if (hlen > 0) {
        heap[0] = heap[hlen];
        sift_down(heap, hlen, 0);
      }
    }
    if (!has_prev || e.key != prev_key) {
      has_prev = true;
      prev_key = e.key;
      if (e.val != TOMBSTONE) {
        out_keys[out_n] = e.key;
        out_vals[out_n] = e.val;
        out_n++;
      }
    }
  }
  return out_n;
}

static size_t build_fences(const uint64_t *restrict keys, size_t n, uint64_t *restrict fences) {
  size_t nf = 0;
  for (size_t i = 0; i < n; i += FENCE_STRIDE) fences[nf++] = keys[i];
  return nf;
}

static inline uint64_t l1_lookup(const uint64_t *restrict keys, const uint64_t *restrict vals,
                                 size_t n, const uint64_t *restrict fences, size_t nf, uint64_t q) {
  if (n == 0 || q < fences[0]) return 0;
  size_t lo = 0, hi = nf;
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1);
    if (fences[mid] <= q) lo = mid + 1;
    else hi = mid;
  }
  size_t b_lo = (lo - 1) * FENCE_STRIDE;
  size_t b_hi = b_lo + FENCE_STRIDE;
  if (b_hi > n) b_hi = n;
  while (b_lo < b_hi) {
    size_t mid = b_lo + ((b_hi - b_lo) >> 1);
    if (keys[mid] < q) b_lo = mid + 1;
    else b_hi = mid;
  }
  return (b_lo < n && keys[b_lo] == q) ? vals[b_lo] : 0;
}

int main(void) {
  const size_t total_ops = NUM_RUNS * RUN_CAP;
  const size_t n_queries = 32768;

  Entry *ops = (Entry *)malloc(total_ops * sizeof(Entry));
  uint64_t *queries = (uint64_t *)malloc(n_queries * sizeof(uint64_t));

  uint64_t rng = 0x52a1b2c3d4e5f601ULL;
  for (size_t i = 0; i < total_ops; i++) {
    rng = splitmix64(rng);
    uint64_t k = rng & 0x0001ffffULL;
    rng = splitmix64(rng);
    uint64_t v = ((rng & 15ULL) == 0ULL) ? TOMBSTONE : rng;
    ops[i] = (Entry){k, v, (uint64_t)i + 1ULL};
  }
  for (size_t i = 0; i < n_queries; i++) {
    rng = splitmix64(rng);
    queries[i] = rng & 0x0001ffffULL;
  }

  Entry *runs = (Entry *)malloc(total_ops * sizeof(Entry));
  Entry *tmp = (Entry *)malloc(RUN_CAP * sizeof(Entry));
  size_t run_lens[NUM_RUNS];
  uint64_t *l1_keys = (uint64_t *)malloc(total_ops * sizeof(uint64_t));
  uint64_t *l1_vals = (uint64_t *)malloc(total_ops * sizeof(uint64_t));
  uint64_t *fences = (uint64_t *)malloc((total_ops / FENCE_STRIDE + 2) * sizeof(uint64_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 3; round++) {
    uint64_t tweak = (uint64_t)round * 131ULL;
    for (size_t r = 0; r < NUM_RUNS; r++) {
      size_t base = r * RUN_CAP;
      for (size_t j = 0; j < RUN_CAP; j++) {
        Entry e = ops[base + j];
        runs[base + j] = (Entry){e.key ^ tweak, e.val, e.seq};
      }
      run_lens[r] = flush_memtable(runs + base, tmp, RUN_CAP);
    }
    size_t l1_n = compact_runs(runs, run_lens, l1_keys, l1_vals);
    size_t nf = build_fences(l1_keys, l1_n, fences);
    uint64_t qacc = 0;
    for (size_t i = 0; i < n_queries; i++) {
      qacc = (qacc * 31ULL) ^ l1_lookup(l1_keys, l1_vals, l1_n, fences, nf, queries[i] ^ tweak);
    }
    checksum = (checksum ^ qacc ^ (uint64_t)l1_n) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0027_lsm_memtable_compaction checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(ops);
  free(queries);
  free(runs);
  free(tmp);
  free(l1_keys);
  free(l1_vals);
  free(fences);
  return 0;
}
