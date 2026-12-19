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

static ByteBuf generate_resp3(size_t n_frames) {
  ByteBuf buf = { (uint8_t *)malloc(n_frames * 110 + 64), 0, n_frames * 110 + 64 };
  uint64_t rng = 0x2120a35930000001ULL;
  for (size_t i = 0; i < n_frames; i++) {
    rng = splitmix64(rng);
    size_t kind = i & 3;
    if (kind == 0) {
      buf_push_str(&buf, "*3\r\n$3\r\nSET\r\n$8\r\nkey:");
      for (size_t d = 0; d < 4; d++) buf_push(&buf, (uint8_t)('0' + ((rng >> (d * 4)) % 10ULL)));
      buf_push_str(&buf, "\r\n$12\r\nval_payload_");
      buf_push(&buf, (uint8_t)('a' + (i % 26)));
      buf_push_str(&buf, "\r\n");
    } else if (kind == 1) {
      buf_push_str(&buf, "%2\r\n$4\r\ncode\r\n:");
      push_i64(&buf, (int64_t)(rng & 1023ULL) - 200LL);
      buf_push_str(&buf, "\r\n$2\r\nok\r\n#");
      buf_push(&buf, ((rng >> 12) & 1ULL) ? 't' : 'f');
      buf_push_str(&buf, "\r\n");
    } else if (kind == 2) {
      buf_push_str(&buf, "~3\r\n+OK\r\n_\r\n-ERR timeout\r\n");
    } else {
      buf_push_str(&buf, "*2\r\n$4\r\nMGET\r\n$6\r\nslot_");
      buf_push(&buf, (uint8_t)('0' + ((rng >> 16) % 10ULL)));
      buf_push_str(&buf, "\r\n");
    }
  }
  return buf;
}

static inline int64_t read_line_int(const uint8_t *restrict src, size_t n, size_t *restrict pos_p) {
  size_t pos = *pos_p;
  bool neg = false;
  if (pos < n && src[pos] == '-') { neg = true; pos++; }
  int64_t v = 0;
  while (pos < n && src[pos] != '\r' && src[pos] != '\n') {
    if (src[pos] >= '0' && src[pos] <= '9') v = v * 10 + (int64_t)(src[pos] - '0');
    pos++;
  }
  if (pos < n && src[pos] == '\r') pos++;
  if (pos < n && src[pos] == '\n') pos++;
  *pos_p = pos;
  return neg ? -v : v;
}

static uint64_t parse_resp3_frame(const uint8_t *restrict src, size_t n, size_t *restrict pos_p) {
  size_t pos = *pos_p;
  if (pos >= n) return 0;
  uint8_t tag = src[pos++];
  if (tag == '+' || tag == '-') {
    uint64_t h = fnv_mix(0xcbf29ce484222325ULL, tag);
    while (pos < n && src[pos] != '\r' && src[pos] != '\n') h = fnv_mix(h, src[pos++]);
    if (pos < n && src[pos] == '\r') pos++;
    if (pos < n && src[pos] == '\n') pos++;
    *pos_p = pos;
    return h;
  }
  if (tag == ':') {
    int64_t v = read_line_int(src, n, &pos);
    *pos_p = pos;
    return fnv_mix(0x3aULL, (uint64_t)v);
  }
  if (tag == '#' || tag == '_') {
    uint64_t bval = (pos < n) ? src[pos] : 0;
    while (pos < n && src[pos] != '\n') pos++;
    if (pos < n) pos++;
    *pos_p = pos;
    return fnv_mix(tag, bval);
  }
  if (tag == '$') {
    int64_t blen = read_line_int(src, n, &pos);
    if (blen < 0) { *pos_p = pos; return fnv_mix(0x24ULL, 0xffffffffULL); }
    size_t ulen = (size_t)blen;
    size_t end = (pos + ulen <= n) ? pos + ulen : n;
    uint64_t h = fnv_mix(0x24ULL, ulen);
    for (size_t i = pos; i < end; i++) h = fnv_mix(h, src[i]);
    pos = end;
    if (pos < n && src[pos] == '\r') pos++;
    if (pos < n && src[pos] == '\n') pos++;
    *pos_p = pos;
    return h;
  }
  if (tag == '*' || tag == '~') {
    int64_t cnt = read_line_int(src, n, &pos);
    uint64_t h = fnv_mix(tag, (uint64_t)cnt);
    for (int64_t i = 0; i < cnt; i++) h = fnv_mix(h, parse_resp3_frame(src, n, &pos));
    *pos_p = pos;
    return h;
  }
  if (tag == '%') {
    int64_t cnt = read_line_int(src, n, &pos);
    uint64_t h = fnv_mix(0x25ULL, (uint64_t)cnt);
    for (int64_t i = 0; i < cnt; i++) {
      uint64_t kh = parse_resp3_frame(src, n, &pos);
      uint64_t vh = parse_resp3_frame(src, n, &pos);
      h = fnv_mix(h, kh ^ vh);
    }
    *pos_p = pos;
    return h;
  }
  *pos_p = pos;
  return 0;
}

static uint64_t parse_pipeline(const uint8_t *restrict src, size_t n) {
  size_t pos = 0;
  uint64_t acc = 0xcbf29ce484222325ULL, frames = 0;
  while (pos < n) {
    acc = fnv_mix(acc, parse_resp3_frame(src, n, &pos));
    frames++;
  }
  return fnv_mix(acc, frames);
}

int main(void) {
  ByteBuf stream = generate_resp3(100000);
  const size_t rounds = 5;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < rounds; r++) {
    checksum = fnv_mix(checksum, parse_pipeline(stream.data, stream.len) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0100_resp3_pipeline_parser checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(stream.data);
  return 0;
}
