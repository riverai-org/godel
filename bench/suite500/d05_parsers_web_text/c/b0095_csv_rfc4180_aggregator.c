#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { REGIONS = 8 };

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

typedef struct {
  uint8_t *data;
  size_t len;
  size_t cap;
} ByteBuf;

static inline void buf_reserve(ByteBuf *restrict b, size_t extra) {
  if (b->len + extra <= b->cap) return;
  size_t nc = b->cap ? b->cap * 2 : 1024;
  while (nc < b->len + extra) nc *= 2;
  b->data = (uint8_t *)realloc(b->data, nc);
  b->cap = nc;
}

static inline void buf_push(ByteBuf *restrict b, uint8_t c) {
  if (b->len == b->cap) buf_reserve(b, 1);
  b->data[b->len++] = c;
}

static inline void buf_push_str(ByteBuf *restrict b, const char *restrict s) {
  size_t n = strlen(s);
  buf_reserve(b, n);
  memcpy(b->data + b->len, s, n);
  b->len += n;
}

static void push_i64(ByteBuf *restrict b, int64_t v) {
  if (v < 0) { buf_push(b, '-'); v = -v; }
  uint8_t digs[20];
  size_t n = 0;
  uint64_t u = (uint64_t)v;
  if (u == 0) { buf_push(b, '0'); return; }
  while (u > 0 && n < 20) { digs[n++] = (uint8_t)('0' + (u % 10ULL)); u /= 10ULL; }
  buf_reserve(b, n);
  while (n > 0) b->data[b->len++] = digs[--n];
}

static ByteBuf generate_csv(size_t n_rows) {
  ByteBuf buf = { (uint8_t *)malloc(n_rows * 72 + 64), 0, n_rows * 72 + 64 };
  uint64_t rng = 0x2030c5b418000001ULL;
  buf_push_str(&buf, "acct,region,desc,amount,qty,flag\r\n");
  for (size_t i = 0; i < n_rows; i++) {
    rng = splitmix64(rng);
    int64_t acct = (int64_t)i + 10000;
    int64_t region = (int64_t)(rng & 7ULL);
    int64_t dollars = (int64_t)((rng >> 4) % 4000ULL) - 1200;
    int64_t cents = (int64_t)((rng >> 18) % 100ULL);
    int64_t qty = (int64_t)(((rng >> 26) % 25ULL) + 1ULL);
    uint64_t flag = (rng >> 33) & 1ULL;
    push_i64(&buf, acct);
    buf_push(&buf, ',');
    buf_push(&buf, 'R');
    buf_push(&buf, (uint8_t)('0' + region));
    buf_push(&buf, ',');
    if ((i & 3) == 0) {
      buf_push_str(&buf, "\"item, \"\"quoted\"\" #");
      push_i64(&buf, (int64_t)(i % 97));
      buf_push_str(&buf, "\nline2\"");
    } else if ((i & 3) == 1) {
      buf_push_str(&buf, "\"desc,simple_");
      push_i64(&buf, (int64_t)(i % 53));
      buf_push(&buf, '"');
    } else {
      buf_push_str(&buf, "plain_");
      push_i64(&buf, (int64_t)(i % 41));
    }
    buf_push(&buf, ',');
    push_i64(&buf, dollars);
    buf_push(&buf, '.');
    buf_push(&buf, (uint8_t)('0' + (cents / 10)));
    buf_push(&buf, (uint8_t)('0' + (cents % 10)));
    buf_push(&buf, ',');
    push_i64(&buf, qty);
    buf_push(&buf, ',');
    buf_push(&buf, flag == 1 ? 'Y' : 'N');
    if ((i & 1) == 0) buf_push(&buf, '\r');
    buf_push(&buf, '\n');
  }
  return buf;
}

static inline int64_t parse_fixed_cents(const uint8_t *restrict buf, size_t len) {
  size_t pos = 0;
  bool neg = false;
  if (pos < len && buf[pos] == '-') { neg = true; pos++; }
  int64_t whole = 0;
  while (pos < len && buf[pos] >= '0' && buf[pos] <= '9') {
    whole = whole * 10 + (int64_t)(buf[pos++] - '0');
  }
  int64_t frac = 0;
  if (pos < len && buf[pos] == '.') {
    pos++;
    size_t fdigs = 0;
    while (pos < len && fdigs < 2 && buf[pos] >= '0' && buf[pos] <= '9') {
      frac = frac * 10 + (int64_t)(buf[pos++] - '0');
      fdigs++;
    }
    while (fdigs < 2) { frac *= 10; fdigs++; }
  }
  int64_t total = whole * 100 + frac;
  return neg ? -total : total;
}

static inline int64_t parse_i64_slice(const uint8_t *restrict buf, size_t len) {
  size_t pos = 0;
  bool neg = false;
  if (pos < len && buf[pos] == '-') { neg = true; pos++; }
  int64_t v = 0;
  while (pos < len && buf[pos] >= '0' && buf[pos] <= '9') {
    v = v * 10 + (int64_t)(buf[pos++] - '0');
  }
  return neg ? -v : v;
}

static size_t read_csv_field(const uint8_t *restrict src, size_t n, size_t pos,
                             ByteBuf *restrict field, bool *restrict eor_p) {
  field->len = 0;
  if (pos < n && src[pos] == '"') {
    pos++;
    while (pos < n) {
      uint8_t c = src[pos];
      if (c == '"') {
        if (pos + 1 < n && src[pos + 1] == '"') {
          buf_push(field, '"');
          pos += 2;
        } else {
          pos++;
          break;
        }
      } else {
        buf_push(field, c);
        pos++;
      }
    }
  } else {
    while (pos < n) {
      uint8_t c = src[pos];
      if (c == ',' || c == '\n' || c == '\r') break;
      buf_push(field, c);
      pos++;
    }
  }
  bool eor = false;
  if (pos < n && src[pos] == ',') {
    pos++;
  } else {
    eor = true;
    if (pos < n && src[pos] == '\r') pos++;
    if (pos < n && src[pos] == '\n') pos++;
  }
  *eor_p = eor;
  return pos;
}

static uint64_t aggregate_csv(const uint8_t *restrict src, size_t n, ByteBuf *restrict field) {
  uint64_t counts[REGIONS] = {0};
  int64_t net_cents[REGIONS] = {0};
  int64_t max_cents[REGIONS];
  for (size_t i = 0; i < REGIONS; i++) max_cents[i] = -9000000000LL;
  uint64_t desc_hash = 0xcbf29ce484222325ULL;
  size_t pos = 0;
  while (pos < n && src[pos] != '\n') pos++;
  if (pos < n) pos++;
  while (pos < n) {
    size_t col = 0, region = 0;
    int64_t acct = 0, cents = 0, qty = 0;
    uint64_t dh = 0xcbf29ce484222325ULL;
    bool active = false, done = false;
    while (!done && pos <= n) {
      bool eor = false;
      pos = read_csv_field(src, n, pos, field, &eor);
      size_t flen = field->len;
      if (col == 0) acct = parse_i64_slice(field->data, flen);
      else if (col == 1) {
        if (flen >= 2 && field->data[1] >= '0' && field->data[1] <= '7')
          region = (size_t)(field->data[1] - '0');
      } else if (col == 2) {
        for (size_t j = 0; j < flen; j++) dh = fnv_mix(dh, field->data[j]);
      } else if (col == 3) cents = parse_fixed_cents(field->data, flen);
      else if (col == 4) qty = parse_i64_slice(field->data, flen);
      else if (col == 5) active = flen > 0 && field->data[0] == 'Y';
      col++;
      if (eor || pos >= n) done = true;
    }
    if (active) {
      int64_t line_total = cents * qty;
      counts[region]++;
      net_cents[region] += line_total;
      if (line_total > max_cents[region]) max_cents[region] = line_total;
      desc_hash = fnv_mix(desc_hash, dh ^ (uint64_t)acct);
    }
  }
  uint64_t h = desc_hash;
  for (size_t i = 0; i < REGIONS; i++) {
    h = fnv_mix(h, counts[i]);
    h = fnv_mix(h, (uint64_t)net_cents[i]);
    h = fnv_mix(h, (uint64_t)max_cents[i]);
  }
  return h;
}

int main(void) {
  const size_t n_rows = 80000;
  const size_t rounds = 4;
  ByteBuf csv = generate_csv(n_rows);
  ByteBuf field = { (uint8_t *)malloc(128), 0, 128 };
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < rounds; r++) {
    checksum = fnv_mix(checksum, aggregate_csv(csv.data, csv.len, &field) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0095_csv_rfc4180_aggregator checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(csv.data);
  free(field.data);
  return 0;
}
