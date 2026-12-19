#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { ROWS = 300000, ROUNDS = 3 };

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

static size_t push_u32_ascii(uint8_t *restrict buf, size_t len, uint32_t v) {
  if (v == 0) { buf[len++] = '0'; return len; }
  uint8_t digs[10];
  size_t n = 0;
  while (v > 0 && n < 10) { digs[n++] = (uint8_t)('0' + (v % 10U)); v /= 10U; }
  while (n > 0) buf[len++] = digs[--n];
  return len;
}

static size_t generate_csv(uint8_t *restrict buf, size_t rows) {
  uint64_t rng = 0x40c5b00112233445ULL;
  size_t len = 0;
  for (size_t i = 0; i < rows; i++) {
    rng = splitmix64(rng);
    uint32_t id = (uint32_t)i + 1000U;
    uint32_t amt = (uint32_t)(rng % 50000ULL) + 10U;
    uint32_t cat = (uint32_t)((rng >> 20) % 16ULL);
    len = push_u32_ascii(buf, len, id);
    buf[len++] = ',';
    len = push_u32_ascii(buf, len, amt);
    buf[len++] = ',';
    len = push_u32_ascii(buf, len, cat);
    buf[len++] = '\n';
  }
  return len;
}

static inline uint64_t parse_u64_field(const uint8_t *restrict csv, size_t n,
                                       size_t *restrict pos_p, uint8_t delim) {
  size_t pos = *pos_p;
  uint64_t val = 0;
  while (pos < n && csv[pos] != delim) {
    uint8_t ch = csv[pos++];
    if (ch >= '0' && ch <= '9') val = val * 10ULL + (uint64_t)(ch - '0');
  }
  if (pos < n) pos++;
  *pos_p = pos;
  return val;
}

static size_t parse_csv_pack(const uint8_t *restrict csv, size_t n,
                             uint64_t *restrict out) {
  size_t pos = 0, w = 0;
  while (pos < n) {
    uint64_t id = parse_u64_field(csv, n, &pos, ',');
    uint64_t amt = parse_u64_field(csv, n, &pos, ',');
    uint64_t cat = parse_u64_field(csv, n, &pos, '\n');
    out[w++] = ((cat & 15ULL) << 56) | ((amt & 0xffffffffULL) << 24) | (id & 0xffffffULL);
  }
  return w;
}

int main(void) {
  uint8_t *csv = (uint8_t *)malloc(ROWS * 24);
  size_t csv_len = generate_csv(csv, ROWS);
  uint64_t *buf = (uint64_t *)malloc(ROWS * sizeof(uint64_t));
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t threshold = 10000ULL + (uint64_t)r * 5000ULL;
    size_t cnt = parse_csv_pack(csv, csv_len, buf);
    // In-place compaction matching `Vec.into_filter_map`
    size_t w = 0;
    for (size_t i = 0; i < cnt; i++) {
      uint64_t rec = buf[i];
      uint64_t cat = rec >> 56;
      uint64_t amt = (rec >> 24) & 0xffffffffULL;
      if ((cat & 3ULL) == 1ULL && amt >= threshold) {
        buf[w++] = amt * ((cat + 1ULL) * 3ULL);
      }
    }
    uint64_t sum_v = 0, max_v = 0;
    for (size_t i = 0; i < w; i++) {
      sum_v += buf[i];
      if (buf[i] > max_v) max_v = buf[i];
    }
    h = (h ^ sum_v ^ (max_v << 17) ^ (uint64_t)w) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d40_csv_numeric_rollup_seq checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(csv);
  free(buf);
  return 0;
}
