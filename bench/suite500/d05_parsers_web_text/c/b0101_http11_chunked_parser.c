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

static void push_hex(ByteBuf *restrict out, size_t u) {
  static const char digits[16] = "0123456789abcdef";
  uint8_t digs[16];
  size_t n = 0;
  if (u == 0) { buf_push(out, '0'); return; }
  while (u > 0 && n < 16) { digs[n++] = (uint8_t)digits[u & 15U]; u >>= 4; }
  buf_reserve(out, n);
  while (n > 0) out->data[out->len++] = digs[--n];
}

static void push_u64(ByteBuf *restrict b, uint64_t u) {
  uint8_t digs[20];
  size_t n = 0;
  if (u == 0) { buf_push(b, '0'); return; }
  while (u > 0 && n < 20) { digs[n++] = (uint8_t)('0' + (u % 10ULL)); u /= 10ULL; }
  buf_reserve(b, n);
  while (n > 0) b->data[b->len++] = digs[--n];
}

static ByteBuf generate_http_stream(size_t n_reqs) {
  ByteBuf buf = { (uint8_t *)malloc(n_reqs * 240 + 64), 0, n_reqs * 240 + 64 };
  uint64_t rng = 0x2130477911000001ULL;
  for (size_t i = 0; i < n_reqs; i++) {
    rng = splitmix64(rng);
    if ((i & 1) == 0) {
      buf_push_str(&buf, "POST /v1/ingest/"); push_u64(&buf, i);
      buf_push_str(&buf, " HTTP/1.1\r\nHost: api.local\r\nTransfer-Encoding: chunked\r\nX-Trace-Id: ");
      push_u64(&buf, rng & 0xfffffULL);
      buf_push_str(&buf, "\r\n\r\n");
      size_t c1 = 16 + ((size_t)rng & 31U);
      size_t c2 = 12 + ((size_t)(rng >> 8) & 15U);
      push_hex(&buf, c1);
      buf_push_str(&buf, ";ext=1\r\n");
      buf_reserve(&buf, c1);
      for (size_t k = 0; k < c1; k++) buf.data[buf.len++] = (uint8_t)('a' + ((i + k) % 26));
      buf_push_str(&buf, "\r\n");
      push_hex(&buf, c2);
      buf_push_str(&buf, "\r\n");
      buf_reserve(&buf, c2);
      for (size_t k = 0; k < c2; k++) buf.data[buf.len++] = (uint8_t)('A' + ((i + k) % 26));
      buf_push_str(&buf, "\r\n0\r\nX-Digest: ok\r\n\r\n");
    } else {
      size_t blen = 20 + ((size_t)rng & 31U);
      buf_push_str(&buf, "PUT /v1/items/"); push_u64(&buf, i);
      buf_push_str(&buf, " HTTP/1.1\r\nHost: api.local\r\nContent-Length: ");
      push_u64(&buf, blen);
      buf_push_str(&buf, "\r\nConnection: keep-alive\r\n\r\n");
      buf_reserve(&buf, blen);
      for (size_t k = 0; k < blen; k++) buf.data[buf.len++] = (uint8_t)('0' + ((i + k) % 10));
    }
  }
  return buf;
}

static inline uint8_t ascii_lower(uint8_t c) {
  return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
}

static inline bool eq_ci(const uint8_t *restrict src, size_t p0, size_t p1, const char *restrict lit) {
  size_t n = strlen(lit);
  if (p1 - p0 != n) return false;
  for (size_t i = 0; i < n; i++) {
    if (ascii_lower(src[p0 + i]) != (uint8_t)lit[i]) return false;
  }
  return true;
}

static uint64_t parse_chunked_body(const uint8_t *restrict src, size_t n, size_t *restrict pos_p) {
  size_t pos = *pos_p;
  uint64_t bh = 0xcbf29ce484222325ULL;
  while (pos < n) {
    size_t sz = 0;
    while (pos < n && src[pos] != ';' && src[pos] != '\r' && src[pos] != '\n') {
      uint8_t c = src[pos++];
      if (c >= '0' && c <= '9') sz = (sz << 4) | (size_t)(c - '0');
      else if (c >= 'a' && c <= 'f') sz = (sz << 4) | (size_t)(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') sz = (sz << 4) | (size_t)(c - 'A' + 10);
    }
    while (pos < n && src[pos] != '\n') pos++;
    if (pos < n) pos++;
    if (sz == 0) {
      while (pos < n) {
        size_t lend = pos;
        while (lend < n && src[lend] != '\n') lend++;
        size_t line_len = (lend > pos && src[lend - 1] == '\r') ? (lend - 1 - pos) : (lend - pos);
        pos = (lend < n) ? lend + 1 : n;
        if (line_len == 0) break;
        bh = fnv_mix(bh, line_len);
      }
      break;
    }
    size_t end = (pos + sz <= n) ? pos + sz : n;
    for (size_t i = pos; i < end; i++) bh = fnv_mix(bh, src[i]);
    pos = end;
    if (pos < n && src[pos] == '\r') pos++;
    if (pos < n && src[pos] == '\n') pos++;
  }
  *pos_p = pos;
  return bh;
}

static uint64_t parse_http_stream(const uint8_t *restrict src, size_t n) {
  size_t pos = 0;
  uint64_t acc = 0xcbf29ce484222325ULL, req_cnt = 0;
  while (pos < n) {
    size_t rl_end = pos;
    while (rl_end < n && src[rl_end] != '\n') rl_end++;
    uint64_t rh = 0xcbf29ce484222325ULL;
    for (size_t i = pos; i < rl_end; i++) {
      if (src[i] != '\r') rh = fnv_mix(rh, src[i]);
    }
    pos = (rl_end < n) ? rl_end + 1 : n;
    bool chunked = false;
    size_t content_len = 0;
    while (pos < n) {
      size_t lend = pos;
      while (lend < n && src[lend] != '\n') lend++;
      size_t trim = (lend > pos && src[lend - 1] == '\r') ? lend - 1 : lend;
      if (trim == pos) { pos = (lend < n) ? lend + 1 : n; break; }
      size_t colon = pos;
      while (colon < trim && src[colon] != ':') colon++;
      size_t vp = (colon < trim) ? colon + 1 : trim;
      while (vp < trim && (src[vp] == ' ' || src[vp] == '\t')) vp++;
      if (eq_ci(src, pos, colon, "transfer-encoding")) {
        chunked = eq_ci(src, vp, trim, "chunked");
      } else if (eq_ci(src, pos, colon, "content-length")) {
        size_t cl = 0;
        for (size_t k = vp; k < trim; k++) {
          if (src[k] >= '0' && src[k] <= '9') cl = cl * 10 + (size_t)(src[k] - '0');
        }
        content_len = cl;
      } else {
        for (size_t k = vp; k < trim; k++) rh = fnv_mix(rh, src[k]);
      }
      pos = (lend < n) ? lend + 1 : n;
    }
    if (chunked) {
      uint64_t bh = parse_chunked_body(src, n, &pos);
      acc = fnv_mix(acc, rh ^ bh);
    } else {
      size_t end = (pos + content_len <= n) ? pos + content_len : n;
      uint64_t bh = 0xcbf29ce484222325ULL;
      for (size_t i = pos; i < end; i++) bh = fnv_mix(bh, src[i]);
      acc = fnv_mix(acc, rh ^ bh);
      pos = end;
    }
    req_cnt++;
  }
  return fnv_mix(acc, req_cnt);
}

int main(void) {
  ByteBuf stream = generate_http_stream(22000);
  const size_t rounds = 5;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < rounds; r++) {
    checksum = fnv_mix(checksum, parse_http_stream(stream.data, stream.len) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0101_http11_chunked_parser checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(stream.data);
  return 0;
}
