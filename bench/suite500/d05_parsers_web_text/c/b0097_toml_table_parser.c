#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static ByteBuf generate_toml(size_t n_sections) {
  ByteBuf buf = { (uint8_t *)malloc(n_sections * 280 + 128), 0, n_sections * 280 + 128 };
  uint64_t rng = 0x205070a170a10001ULL;
  buf_push_str(&buf, "# Cluster configuration\ntitle = \"mesh-v2\"\n");
  for (size_t i = 0; i < n_sections; i++) {
    rng = splitmix64(rng);
    buf_push_str(&buf, "\n[service.node_"); push_i64(&buf, (int64_t)i); buf_push_str(&buf, "]\n");
    buf_push_str(&buf, "host = \"10.0."); push_i64(&buf, (int64_t)(i % 250));
    buf_push_str(&buf, ".1\" # inline comment\n");
    buf_push_str(&buf, "net.port = "); push_i64(&buf, 8000 + (int64_t)(rng & 1023ULL));
    buf_push_str(&buf, "\nnet.max_conns = 1_000_"); push_i64(&buf, (int64_t)(((rng >> 10) % 900ULL) + 100ULL));
    buf_push_str(&buf, "\ntls = ");
    buf_push_str(&buf, ((rng >> 20) & 1ULL) ? "true\n" : "false\n");
    buf_push_str(&buf, "path = '/var/lib/svc_"); push_i64(&buf, (int64_t)(i % 31));
    buf_push_str(&buf, "'\nports = [");
    push_i64(&buf, 80 + (int64_t)((rng >> 21) & 15ULL)); buf_push_str(&buf, ", ");
    push_i64(&buf, 443 + (int64_t)((rng >> 25) & 15ULL)); buf_push_str(&buf, ", ");
    push_i64(&buf, 9000 + (int64_t)((rng >> 29) & 63ULL)); buf_push_str(&buf, "]\n");
    buf_push_str(&buf, "endpoint = { host = \"ep"); push_i64(&buf, (int64_t)(i % 19));
    buf_push_str(&buf, "\", weight = "); push_i64(&buf, (int64_t)((rng >> 35) & 31ULL) + 1);
    buf_push_str(&buf, ", active = true }\n");
    buf_push_str(&buf, "[[service.routes]]\nprefix = \"/v1/r"); push_i64(&buf, (int64_t)(i % 64));
    buf_push_str(&buf, "\"\nretries = "); push_i64(&buf, (int64_t)((rng >> 40) & 7ULL));
    buf_push(&buf, '\n');
  }
  return buf;
}

static inline bool is_key_char(uint8_t c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
      || c == '_' || c == '-' || c == '.';
}

static inline size_t skip_hws(const uint8_t *restrict src, size_t pos, size_t end) {
  while (pos < end && (src[pos] == ' ' || src[pos] == '\t')) pos++;
  return pos;
}

static inline uint64_t parse_key_hash(const uint8_t *restrict src, size_t *restrict pos_p,
                                      size_t end, uint64_t base_h) {
  size_t pos = skip_hws(src, *pos_p, end);
  uint64_t h = base_h;
  while (pos < end && is_key_char(src[pos])) h = fnv_mix(h, src[pos++]);
  *pos_p = pos;
  return h;
}

static uint64_t parse_value(const uint8_t *restrict src, size_t *restrict pos_p,
                            size_t end, uint64_t key_h) {
  size_t pos = skip_hws(src, *pos_p, end);
  if (pos >= end) { *pos_p = pos; return 0; }
  uint8_t c = src[pos];
  if (c == '"') {
    pos++;
    uint64_t h = 0xcbf29ce484222325ULL;
    while (pos < end && src[pos] != '"') {
      if (src[pos] == '\\' && pos + 1 < end) { h = fnv_mix(h, src[pos + 1]); pos += 2; }
      else h = fnv_mix(h, src[pos++]);
    }
    if (pos < end) pos++;
    *pos_p = pos;
    return fnv_mix(key_h, h);
  }
  if (c == '\'') {
    pos++;
    uint64_t h = 0xcbf29ce484222325ULL;
    while (pos < end && src[pos] != '\'') h = fnv_mix(h, src[pos++]);
    if (pos < end) pos++;
    *pos_p = pos;
    return fnv_mix(key_h, h ^ 0x27ULL);
  }
  if (c == '[') {
    pos = skip_hws(src, pos + 1, end);
    uint64_t h = key_h, idx = 0;
    while (pos < end && src[pos] != ']') {
      uint64_t vh = parse_value(src, &pos, end, fnv_mix(key_h, idx));
      h = fnv_mix(h, vh);
      idx++;
      pos = skip_hws(src, pos, end);
      if (pos < end && src[pos] == ',') pos = skip_hws(src, pos + 1, end);
    }
    if (pos < end && src[pos] == ']') pos++;
    *pos_p = pos;
    return h;
  }
  if (c == '{') {
    pos = skip_hws(src, pos + 1, end);
    uint64_t h = key_h;
    while (pos < end && src[pos] != '}') {
      uint64_t sub_k = parse_key_hash(src, &pos, end, fnv_mix(key_h, '.'));
      pos = skip_hws(src, pos, end);
      if (pos < end && src[pos] == '=') pos++;
      uint64_t vh = parse_value(src, &pos, end, sub_k);
      h = fnv_mix(h, vh);
      pos = skip_hws(src, pos, end);
      if (pos < end && src[pos] == ',') pos = skip_hws(src, pos + 1, end);
    }
    if (pos < end && src[pos] == '}') pos++;
    *pos_p = pos;
    return h;
  }
  if (c == 't' && pos + 4 <= end) { *pos_p = pos + 4; return fnv_mix(key_h, 1); }
  if (c == 'f' && pos + 5 <= end) { *pos_p = pos + 5; return fnv_mix(key_h, 2); }
  bool neg = false;
  if (c == '-') { neg = true; pos++; }
  uint64_t v = 0;
  while (pos < end) {
    uint8_t ch = src[pos];
    if (ch >= '0' && ch <= '9') { v = v * 10ULL + (uint64_t)(ch - '0'); pos++; }
    else if (ch == '_') pos++;
    else break;
  }
  *pos_p = pos;
  return fnv_mix(key_h, neg ? (0ULL - v) : v);
}

static uint64_t parse_toml(const uint8_t *restrict src, size_t n) {
  size_t pos = 0;
  uint64_t sec_h = 0xcbf29ce484222325ULL, aot_idx = 0, entries = 0, acc = 0xcbf29ce484222325ULL;
  while (pos < n) {
    size_t end = pos;
    while (end < n && src[end] != '\n') end++;
    size_t p = skip_hws(src, pos, end);
    if (p < end && src[p] != '#') {
      if (src[p] == '[') {
        bool is_aot = (p + 1 < end && src[p + 1] == '[');
        p += is_aot ? 2 : 1;
        uint64_t sh = 0xcbf29ce484222325ULL;
        while (p < end && src[p] != ']') {
          if (src[p] != ' ' && src[p] != '\t') sh = fnv_mix(sh, src[p]);
          p++;
        }
        if (is_aot) { aot_idx++; sec_h = fnv_mix(sh, aot_idx); }
        else sec_h = sh;
      } else {
        uint64_t kh = parse_key_hash(src, &p, end, fnv_mix(sec_h, '.'));
        p = skip_hws(src, p, end);
        if (p < end && src[p] == '=') {
          p++;
          uint64_t vh = parse_value(src, &p, end, kh);
          acc = fnv_mix(acc, vh);
          entries++;
        }
      }
    }
    pos = (end < n) ? end + 1 : n;
  }
  return fnv_mix(acc, (entries << 16) ^ aot_idx);
}

int main(void) {
  ByteBuf toml = generate_toml(12000);
  const size_t rounds = 5;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < rounds; r++) {
    checksum = fnv_mix(checksum, parse_toml(toml.data, toml.len) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0097_toml_table_parser checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(toml.data);
  return 0;
}
