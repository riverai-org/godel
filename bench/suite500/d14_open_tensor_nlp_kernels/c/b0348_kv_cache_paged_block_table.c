#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  NBLOCKS = 512,
  BLOCK_SIZE = 16,
  HKV = 4,
  HDIM = 64,
  NSEQS = 32,
  MAX_LBLOCKS = 16,
  DECODE_STEPS = 48,
  BLOCK_ELEMS = HKV * BLOCK_SIZE * HDIM
};
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline double f64_of_bits(uint64_t b) {
  double d;
  memcpy(&d, &b, sizeof(d));
  return d;
}

static inline uint64_t f64_to_bits(double d) {
  uint64_t b;
  memcpy(&b, &d, sizeof(b));
  return b;
}

static inline uint64_t quantize_e4(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic = f64_of_bits(magic_bits);
  double sh = v * 10000.0 + magic;
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

typedef struct {
  double *k_pool, *v_pool;
  uint32_t ref_cnt[NBLOCKS];
  size_t free_list[NBLOCKS];
  size_t free_len;
  size_t block_table[NSEQS * MAX_LBLOCKS];
  size_t seq_lens[NSEQS];
  double scores[MAX_LBLOCKS * BLOCK_SIZE];
} PagedKvCache;

static inline size_t alloc_block(PagedKvCache *c) {
  if (c->free_len == 0) return 0;
  size_t blk = c->free_list[--c->free_len];
  c->ref_cnt[blk] = 1;
  return blk;
}

static void cache_init(PagedKvCache *c, uint64_t seed) {
  c->k_pool = (double *)calloc((size_t)NBLOCKS * BLOCK_ELEMS, sizeof(double));
  c->v_pool = (double *)calloc((size_t)NBLOCKS * BLOCK_ELEMS, sizeof(double));
  memset(c->ref_cnt, 0, sizeof(c->ref_cnt));
  c->free_len = NBLOCKS;
  for (size_t b = 0; b < NBLOCKS; b++) c->free_list[b] = NBLOCKS - 1 - b;
  size_t p0 = alloc_block(c), p1 = alloc_block(c);
  uint64_t rng = seed;
  for (size_t p = 0; p < 2; p++) {
    size_t pb = (p == 0) ? p0 : p1;
    double *kp = c->k_pool + pb * BLOCK_ELEMS;
    double *vp = c->v_pool + pb * BLOCK_ELEMS;
    for (size_t i = 0; i < BLOCK_ELEMS; i++) {
      rng = splitmix64(rng); kp[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
      rng = splitmix64(rng); vp[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
    }
  }
  c->ref_cnt[p0] = NSEQS;
  c->ref_cnt[p1] = NSEQS;
  for (size_t s = 0; s < NSEQS; s++) {
    c->block_table[s * MAX_LBLOCKS] = p0;
    c->block_table[s * MAX_LBLOCKS + 1] = p1;
    c->seq_lens[s] = 32;
  }
}

static void append_token(PagedKvCache *c, size_t seq_id, const double *restrict k_tok,
                         const double *restrict v_tok) {
  size_t pos = c->seq_lens[seq_id];
  size_t lblk = pos / BLOCK_SIZE, slot = pos % BLOCK_SIZE;
  if (lblk >= MAX_LBLOCKS) return;
  size_t pblk = 0;
  if (slot == 0) {
    pblk = alloc_block(c);
    c->block_table[seq_id * MAX_LBLOCKS + lblk] = pblk;
  } else {
    pblk = c->block_table[seq_id * MAX_LBLOCKS + lblk];
    if (c->ref_cnt[pblk] > 1) {
      size_t fresh = alloc_block(c);
      memcpy(c->k_pool + fresh * BLOCK_ELEMS, c->k_pool + pblk * BLOCK_ELEMS, BLOCK_ELEMS * sizeof(double));
      memcpy(c->v_pool + fresh * BLOCK_ELEMS, c->v_pool + pblk * BLOCK_ELEMS, BLOCK_ELEMS * sizeof(double));
      c->ref_cnt[pblk]--;
      c->block_table[seq_id * MAX_LBLOCKS + lblk] = fresh;
      pblk = fresh;
    }
  }
  size_t b_off = pblk * BLOCK_ELEMS;
  for (size_t h = 0; h < HKV; h++) {
    size_t dst = b_off + (h * BLOCK_SIZE + slot) * HDIM;
    memcpy(c->k_pool + dst, k_tok + h * HDIM, HDIM * sizeof(double));
    memcpy(c->v_pool + dst, v_tok + h * HDIM, HDIM * sizeof(double));
  }
  c->seq_lens[seq_id] = pos + 1;
}

static void paged_attend(PagedKvCache *restrict c, size_t seq_id, const double *restrict q_tok,
                         double *restrict out, double scale) {
  size_t slen = c->seq_lens[seq_id];
  const size_t *bt = c->block_table + seq_id * MAX_LBLOCKS;
  for (size_t h = 0; h < HKV; h++) {
    const double *qr = q_tok + h * HDIM;
    double *orow = out + h * HDIM;
    double max_s = -1.0e30;
    for (size_t pos = 0; pos < slen; pos++) {
      size_t pblk = bt[pos / BLOCK_SIZE], slot = pos % BLOCK_SIZE;
      const double *kr = c->k_pool + pblk * BLOCK_ELEMS + (h * BLOCK_SIZE + slot) * HDIM;
      double dot = 0.0;
      for (size_t d = 0; d < HDIM; d++) dot += qr[d] * kr[d];
      double sc = dot * scale;
      c->scores[pos] = sc;
      if (sc > max_s) max_s = sc;
    }
    double sum_e = 0.0;
    for (size_t pos = 0; pos < slen; pos++) {
      double e = exp(c->scores[pos] - max_s);
      c->scores[pos] = e;
      sum_e += e;
    }
    double inv_s = 1.0 / sum_e;
    for (size_t d = 0; d < HDIM; d++) orow[d] = 0.0;
    for (size_t pos = 0; pos < slen; pos++) {
      double p = c->scores[pos] * inv_s;
      size_t pblk = bt[pos / BLOCK_SIZE], slot = pos % BLOCK_SIZE;
      const double *vr = c->v_pool + pblk * BLOCK_ELEMS + (h * BLOCK_SIZE + slot) * HDIM;
      for (size_t d = 0; d < HDIM; d++) orow[d] += p * vr[d];
    }
  }
}

int main(void) {
  PagedKvCache *cache = (PagedKvCache *)calloc(1, sizeof(PagedKvCache));
  if (!cache) return 1;
  cache_init(cache, 0x69809a6e00001234ULL);
  double q_tok[HKV * HDIM], k_tok[HKV * HDIM], v_tok[HKV * HDIM], out[HKV * HDIM];
  const double scale = 1.0 / sqrt((double)HDIM);
  uint64_t rng = 0x6980dec000005678ULL, checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t step = 0; step < DECODE_STEPS; step++) {
    for (size_t s = 0; s < NSEQS; s++) {
      for (size_t i = 0; i < HKV * HDIM; i++) {
        rng = splitmix64(rng); q_tok[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.003;
        rng = splitmix64(rng); k_tok[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.003;
        rng = splitmix64(rng); v_tok[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.003;
      }
      append_token(cache, s, k_tok, v_tok);
      paged_attend(cache, s, q_tok, out, scale);
      if ((step + s) % 5 == 0) {
        double s_out = 0.0;
        for (size_t i = 0; i < HKV * HDIM; i++) s_out += out[i];
        checksum = fnv_u64(checksum, quantize_e4(s_out));
      }
    }
  }
  checksum = fnv_u64(checksum, (uint64_t)cache->free_len);
  for (size_t s = 0; s < NSEQS; s++) checksum = fnv_u64(checksum, (uint64_t)cache->seq_lens[s]);
  uint64_t t1 = clock_ns();

  printf("RESULT b0348_kv_cache_paged_block_table checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(cache->k_pool); free(cache->v_pool); free(cache);
  return 0;
}
