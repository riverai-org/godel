#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { PAGE_ROWS = 4096, NUM_PAGES = 64, TOTAL_ROWS = 262144, DICT_SIZE = 64 };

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

static size_t encode_rle_bp6(const uint8_t *restrict src, size_t n, uint8_t *restrict out) {
  size_t i = 0, o = 0;
  while (i < n) {
    uint8_t v = src[i];
    size_t run = 1;
    while (i + run < n && src[i + run] == v && run < 127) run++;
    if (run >= 8) {
      out[o++] = (uint8_t)(run << 1);
      out[o++] = v;
      i += run;
    } else {
      size_t groups = 0, start = i;
      while (i + 8 <= n && groups < 63) {
        uint8_t c = src[i];
        bool same = true;
        for (size_t k = 1; k < 8; k++) {
          if (src[i + k] != c) { same = false; break; }
        }
        if (same && groups > 0) break;
        groups++;
        i += 8;
      }
      if (groups == 0) {
        out[o++] = (uint8_t)(run << 1);
        out[o++] = v;
        i += run;
      } else {
        out[o++] = (uint8_t)((groups << 1) | 1);
        for (size_t g = 0; g < groups; g++) {
          const uint8_t *p = src + start + g * 8;
          uint64_t w = (uint64_t)p[0] | ((uint64_t)p[1] << 6) | ((uint64_t)p[2] << 12) |
                       ((uint64_t)p[3] << 18) | ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 30) |
                       ((uint64_t)p[6] << 36) | ((uint64_t)p[7] << 42);
          out[o] = (uint8_t)(w & 0xffULL);
          out[o + 1] = (uint8_t)((w >> 8) & 0xffULL);
          out[o + 2] = (uint8_t)((w >> 16) & 0xffULL);
          out[o + 3] = (uint8_t)((w >> 24) & 0xffULL);
          out[o + 4] = (uint8_t)((w >> 32) & 0xffULL);
          out[o + 5] = (uint8_t)((w >> 40) & 0xffULL);
          o += 6;
        }
      }
    }
  }
  return o;
}

static size_t scan_rle_bp6_mask(const uint8_t *restrict stream, size_t slen,
                                uint64_t dict_mask, uint64_t *restrict row_bits) {
  memset(row_bits, 0, (PAGE_ROWS / 64) * sizeof(uint64_t));
  size_t p = 0, row = 0, hits = 0;
  while (p < slen && row < PAGE_ROWS) {
    size_t hdr = stream[p++];
    if ((hdr & 1) == 0) {
      size_t run = hdr >> 1;
      size_t code = stream[p++];
      if ((dict_mask >> code) & 1ULL) {
        for (size_t r = row; r < row + run; r++) row_bits[r >> 6] |= 1ULL << (r & 63);
        hits += run;
      }
      row += run;
    } else {
      size_t groups = hdr >> 1;
      for (size_t g = 0; g < groups; g++) {
        uint64_t w = (uint64_t)stream[p] | ((uint64_t)stream[p + 1] << 8) |
                     ((uint64_t)stream[p + 2] << 16) | ((uint64_t)stream[p + 3] << 24) |
                     ((uint64_t)stream[p + 4] << 32) | ((uint64_t)stream[p + 5] << 40);
        p += 6;
        for (size_t k = 0; k < 8; k++) {
          size_t code = (size_t)((w >> (k * 6)) & 63ULL);
          if ((dict_mask >> code) & 1ULL) {
            size_t r = row + k;
            row_bits[r >> 6] |= 1ULL << (r & 63);
            hits++;
          }
        }
        row += 8;
      }
    }
  }
  return hits;
}

static void eval_pax_page(const uint64_t *restrict row_bits, const uint8_t *restrict reg_packed,
                          const int64_t *restrict metrics, uint8_t target_reg, int64_t min_metric,
                          uint64_t *restrict out_sum, uint64_t *restrict out_cnt) {
  uint64_t sum = 0, cnt = 0;
  for (size_t w = 0; w < PAGE_ROWS / 64; w++) {
    uint64_t mask = row_bits[w];
    if (mask == 0) continue;
    size_t base = w * 64;
    for (size_t bit = 0; bit < 64; bit++) {
      if ((mask >> bit) & 1ULL) {
        size_t r = base + bit;
        uint8_t pb = reg_packed[r >> 1];
        uint8_t reg = ((r & 1) == 0) ? (pb & 0x0fU) : (pb >> 4);
        if (reg == target_reg) {
          int64_t m = metrics[r];
          if (m >= min_metric) {
            sum += (uint64_t)m;
            cnt++;
          }
        }
      }
    }
  }
  *out_sum = sum;
  *out_cnt = cnt;
}

int main(void) {
  uint64_t dict_vals[DICT_SIZE];
  uint8_t *raw_codes = (uint8_t *)malloc(TOTAL_ROWS);
  uint8_t *reg_packed = (uint8_t *)calloc(TOTAL_ROWS / 2, 1);
  int64_t *metrics = (int64_t *)malloc(TOTAL_ROWS * sizeof(int64_t));

  uint64_t rng = 0x55a1b2c3d4e50055ULL;
  for (size_t d = 0; d < DICT_SIZE; d++) { rng = splitmix64(rng); dict_vals[d] = rng; }
  size_t row = 0;
  while (row < TOTAL_ROWS) {
    rng = splitmix64(rng);
    uint8_t code = (uint8_t)(rng & 63ULL);
    if ((rng & 3ULL) != 0ULL) {
      size_t run = 4 + (size_t)((rng >> 8) & 31ULL);
      size_t end = row + run < TOTAL_ROWS ? row + run : TOTAL_ROWS;
      memset(raw_codes + row, code, end - row);
      row = end;
    } else {
      raw_codes[row++] = code;
    }
  }
  for (size_t r = 0; r < TOTAL_ROWS; r++) {
    rng = splitmix64(rng);
    uint8_t reg = (uint8_t)(rng & 15ULL);
    if ((r & 1) == 0) reg_packed[r >> 1] = reg;
    else reg_packed[r >> 1] |= (uint8_t)(reg << 4);
    metrics[r] = (int64_t)((rng >> 16) & 0x3ffffULL) - 65536LL;
  }

  const size_t page_buf_cap = PAGE_ROWS + 256;
  uint8_t *encoded = (uint8_t *)malloc(NUM_PAGES * page_buf_cap);
  size_t page_lens[NUM_PAGES];
  uint64_t row_bits[PAGE_ROWS / 64];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 20; round++) {
    uint64_t total_bytes = 0;
    for (size_t pg = 0; pg < NUM_PAGES; pg++) {
      size_t elen = encode_rle_bp6(raw_codes + pg * PAGE_ROWS, PAGE_ROWS,
                                   encoded + pg * page_buf_cap);
      page_lens[pg] = elen;
      total_bytes += (uint64_t)elen;
    }
    uint64_t dmask = 0;
    for (size_t d = 0; d < DICT_SIZE; d++) {
      if (((dict_vals[d] ^ (uint64_t)round) & 3ULL) == 0ULL) dmask |= 1ULL << d;
    }
    uint8_t target_reg = (uint8_t)(round & 15);
    int64_t min_metric = (int64_t)round * 5000LL - 10000LL;
    uint64_t acc_sum = 0, acc_cnt = 0, acc_hits = 0;
    for (size_t pg = 0; pg < NUM_PAGES; pg++) {
      size_t hits = scan_rle_bp6_mask(encoded + pg * page_buf_cap, page_lens[pg], dmask, row_bits);
      uint64_t ps = 0, pc = 0;
      eval_pax_page(row_bits, reg_packed + ((pg * PAGE_ROWS) >> 1), metrics + pg * PAGE_ROWS,
                    target_reg, min_metric, &ps, &pc);
      acc_hits += (uint64_t)hits;
      acc_sum += ps;
      acc_cnt += pc;
    }
    checksum = (checksum ^ total_bytes ^ acc_hits ^ acc_sum ^ (acc_cnt << 17)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0028_pax_rle_dict_scan checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(raw_codes); free(reg_packed); free(metrics); free(encoded);
  return 0;
}
