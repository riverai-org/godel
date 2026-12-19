#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  BLOCK_LEN = 131072,
  ROUNDS = 12,
  NSYMS = 256,
  MAX_BITS = 15,
  PRIM_BITS = 10,
  PRIM_SIZE = 1024,
  SEC_MAX = 4096
};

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

static void fill_skewed_bytes(uint8_t *restrict dst, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t i = 0; i < BLOCK_LEN; i++) {
    rng = splitmix64(rng);
    uint64_t u = rng & 1023ULL;
    uint64_t sym;
    if (u < 480) sym = u & 7ULL;
    else if (u < 760) sym = 8 + ((u - 480) & 15ULL);
    else if (u < 940) sym = 24 + ((u - 760) & 31ULL);
    else if (u < 1012) sym = 56 + ((u - 940) & 63ULL);
    else sym = 120 + ((rng >> 10) % 136ULL);
    dst[i] = (uint8_t)sym;
  }
}

static inline void heap_sift_down(uint16_t *restrict heap, size_t hlen,
                                  const uint64_t *restrict weight) {
  size_t i = 0;
  for (;;) {
    size_t l = i * 2 + 1, r = l + 1, sm = i;
    if (l < hlen && weight[heap[l]] < weight[heap[sm]]) sm = l;
    if (r < hlen && weight[heap[r]] < weight[heap[sm]]) sm = r;
    if (sm == i) break;
    uint16_t tmp = heap[i];
    heap[i] = heap[sm];
    heap[sm] = tmp;
    i = sm;
  }
}

static void build_lengths_15(const uint32_t *restrict freq, uint8_t *restrict lens) {
  uint64_t weight[512] = {0};
  uint16_t parent[512] = {0};
  uint16_t heap[512] = {0};
  size_t hlen = 0;

  for (size_t s = 0; s < NSYMS; s++) {
    lens[s] = 0;
    if (freq[s] > 0) {
      weight[s] = ((uint64_t)freq[s] << 10) | (uint64_t)s;
      size_t i = hlen++;
      heap[i] = (uint16_t)s;
      while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (weight[heap[i]] < weight[heap[p]]) {
          uint16_t tmp = heap[i];
          heap[i] = heap[p];
          heap[p] = tmp;
          i = p;
        } else {
          break;
        }
      }
    }
  }
  if (hlen == 0) return;
  if (hlen == 1) {
    lens[heap[0]] = 1;
    return;
  }

  size_t next_node = NSYMS;
  while (hlen > 1 && next_node < 512) {
    size_t a = heap[0];
    heap[0] = heap[--hlen];
    heap_sift_down(heap, hlen, weight);
    size_t b = heap[0];
    heap[0] = heap[--hlen];
    heap_sift_down(heap, hlen, weight);

    weight[next_node] = (((weight[a] >> 10) + (weight[b] >> 10)) << 10) | (uint64_t)next_node;
    parent[a] = (uint16_t)next_node;
    parent[b] = (uint16_t)next_node;
    parent[next_node] = 0;

    size_t k = hlen++;
    heap[k] = (uint16_t)next_node;
    while (k > 0) {
      size_t p = (k - 1) >> 1;
      if (weight[heap[k]] < weight[heap[p]]) {
        uint16_t tmp = heap[k];
        heap[k] = heap[p];
        heap[p] = tmp;
        k = p;
      } else {
        break;
      }
    }
    next_node++;
  }

  uint32_t bl_count[16] = {0};
  for (size_t s = 0; s < NSYMS; s++) {
    if (freq[s] > 0) {
      size_t d = 0, cur = s;
      while (parent[cur] != 0 && d < 32) {
        cur = parent[cur];
        d++;
      }
      size_t clamped = (d > MAX_BITS) ? MAX_BITS : ((d == 0) ? 1 : d);
      lens[s] = (uint8_t)clamped;
      bl_count[clamped]++;
    }
  }

  uint32_t kraft = 0;
  for (size_t b = 1; b <= MAX_BITS; b++) kraft += bl_count[b] << (MAX_BITS - b);
  const uint32_t target = 1U << MAX_BITS;
  for (size_t guard = 0; kraft > target && guard < 1024; guard++) {
    size_t b = MAX_BITS - 1;
    while (b >= 1 && bl_count[b] == 0) b--;
    if (b == 0) break;
    bl_count[b]--;
    bl_count[b + 1]++;
    kraft -= 1U << (MAX_BITS - b - 1);
    for (size_t s = 0; s < NSYMS; s++) {
      if (lens[s] == b) {
        lens[s] = (uint8_t)(b + 1);
        break;
      }
    }
  }
  for (size_t guard = 0; kraft < target && guard < 1024; guard++) {
    size_t b = MAX_BITS;
    while (b > 1 && (bl_count[b] == 0 || (1U << (MAX_BITS - b)) > target - kraft)) b--;
    if (b <= 1) break;
    bl_count[b]--;
    bl_count[b - 1]++;
    kraft += 1U << (MAX_BITS - b);
    for (size_t s = 0; s < NSYMS; s++) {
      if (lens[s] == b) {
        lens[s] = (uint8_t)(b - 1);
        break;
      }
    }
  }
}

static void build_canonical_and_lut(const uint8_t *restrict lens, uint32_t *restrict codes,
                                    uint32_t *restrict prim, uint16_t *restrict sec) {
  uint32_t bl_count[16] = {0};
  for (size_t s = 0; s < NSYMS; s++) {
    size_t ln = lens[s] & 15U;
    if (ln > 0) bl_count[ln]++;
  }
  uint32_t next_code[16] = {0};
  uint32_t code = 0;
  for (size_t b = 1; b <= MAX_BITS; b++) {
    code = (code + bl_count[b - 1]) << 1;
    next_code[b] = code;
  }
  for (size_t s = 0; s < NSYMS; s++) {
    size_t ln = lens[s] & 15U;
    codes[s] = (ln > 0) ? next_code[ln]++ : 0U;
  }
  memset(prim, 0, PRIM_SIZE * sizeof(uint32_t));
  size_t sec_alloc = 0;
  for (size_t s = 0; s < NSYMS; s++) {
    size_t ln = lens[s] & 15U;
    if (ln >= 1 && ln <= PRIM_BITS) {
      size_t pad = PRIM_BITS - ln;
      size_t base = (size_t)codes[s] << pad;
      size_t span = (size_t)1 << pad;
      uint32_t entry = ((uint32_t)s << 8) | (uint32_t)ln;
      for (size_t k = 0; k < span; k++) prim[base + k] = entry;
    } else if (ln > PRIM_BITS && ln <= MAX_BITS) {
      size_t pref = (size_t)(codes[s] >> (ln - PRIM_BITS));
      if (prim[pref] == 0U && sec_alloc + 32 <= SEC_MAX) {
        prim[pref] = 0x80000000U | (uint32_t)sec_alloc;
        memset(sec + sec_alloc, 0, 32 * sizeof(uint16_t));
        sec_alloc += 32;
      }
      size_t sbase = (size_t)(prim[pref] & 0x7fffffffU);
      size_t rem_bits = ln - PRIM_BITS;
      size_t pad2 = 5 - rem_bits;
      size_t sub_code = (size_t)codes[s] & (((size_t)1 << rem_bits) - 1);
      size_t lo = sub_code << pad2;
      size_t span = (size_t)1 << pad2;
      uint16_t entry = (uint16_t)((s << 4) | rem_bits);
      for (size_t k = 0; k < span; k++) sec[sbase + lo + k] = entry;
    }
  }
}

static size_t huff_encode(const uint8_t *restrict src, const uint32_t *restrict codes,
                          const uint8_t *restrict lens, uint8_t *restrict out) {
  uint64_t acc = 0;
  uint32_t bits = 0;
  size_t op = 0;
  for (size_t i = 0; i < BLOCK_LEN; i++) {
    size_t s = src[i];
    uint32_t ln = lens[s] & 15U;
    acc = (acc << ln) | (uint64_t)codes[s];
    bits += ln;
    while (bits >= 8) {
      bits -= 8;
      out[op++] = (uint8_t)((acc >> bits) & 255ULL);
    }
  }
  if (bits > 0) out[op++] = (uint8_t)((acc << (8U - bits)) & 255ULL);
  for (size_t k = 0; k < 8; k++) out[op++] = 0;
  return op;
}

static void huff_decode(const uint8_t *restrict comp, size_t comp_len,
                        const uint32_t *restrict prim, const uint16_t *restrict sec,
                        uint8_t *restrict dst) {
  uint64_t bitbuf = 0;
  uint32_t avail = 0;
  size_t ip = 0;
  for (size_t i = 0; i < BLOCK_LEN; i++) {
    while (avail <= 56 && ip < comp_len) {
      bitbuf |= ((uint64_t)comp[ip++] << (56U - avail));
      avail += 8;
    }
    uint32_t e = prim[(bitbuf >> 54) & 1023ULL];
    if ((e & 0x80000000U) == 0U) {
      dst[i] = (uint8_t)(e >> 8);
      uint32_t ln = e & 31U;
      bitbuf <<= ln;
      avail = (avail >= ln) ? (avail - ln) : 0;
    } else {
      size_t sbase = (size_t)(e & 0x7fffffffU);
      uint16_t se = sec[sbase + ((bitbuf >> 49) & 31ULL)];
      dst[i] = (uint8_t)(se >> 4);
      uint32_t ln = PRIM_BITS + (uint32_t)(se & 15U);
      bitbuf <<= ln;
      avail = (avail >= ln) ? (avail - ln) : 0;
    }
  }
}

int main(void) {
  uint8_t *src = (uint8_t *)malloc(BLOCK_LEN);
  uint8_t *comp = (uint8_t *)malloc(BLOCK_LEN * 2);
  uint8_t *dst = (uint8_t *)malloc(BLOCK_LEN);
  uint32_t freq[NSYMS], codes[NSYMS], prim[PRIM_SIZE];
  uint8_t lens[NSYMS];
  uint16_t sec[SEC_MAX];

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_skewed_bytes(src, 0x505060708090a0b0ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    memset(freq, 0, sizeof(freq));
    for (size_t i = 0; i < BLOCK_LEN; i++) freq[src[i]]++;
    build_lengths_15(freq, lens);
    build_canonical_and_lut(lens, codes, prim, sec);
    size_t clen = huff_encode(src, codes, lens, comp);
    huff_decode(comp, clen, prim, sec, dst);
    uint64_t mismatches = 0;
    uint64_t bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < BLOCK_LEN; i++) {
      if (dst[i] != src[i]) mismatches++;
      bh = (bh ^ (uint64_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)clen ^ bh ^ (mismatches << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0056_canonical_huffman_lut checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(src);
  free(comp);
  free(dst);
  return 0;
}
