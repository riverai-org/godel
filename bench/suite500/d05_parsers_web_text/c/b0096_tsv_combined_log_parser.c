#define _POSIX_C_SOURCE 200809L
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

static void push_u64(ByteBuf *restrict b, uint64_t u) {
  uint8_t digs[20];
  size_t n = 0;
  if (u == 0) { buf_push(b, '0'); return; }
  while (u > 0 && n < 20) { digs[n++] = (uint8_t)('0' + (u % 10ULL)); u /= 10ULL; }
  buf_reserve(b, n);
  while (n > 0) b->data[b->len++] = digs[--n];
}

static void generate_logs(size_t n_clf, size_t n_tsv, ByteBuf *clf, ByteBuf *tsv) {
  clf->cap = n_clf * 130 + 64; clf->len = 0; clf->data = (uint8_t *)malloc(clf->cap);
  tsv->cap = n_tsv * 64 + 64; tsv->len = 0; tsv->data = (uint8_t *)malloc(tsv->cap);
  uint64_t rng = 0x2040a11c10900001ULL;
  const uint64_t statuses[6] = {200, 201, 304, 404, 429, 503};
  for (size_t i = 0; i < n_clf; i++) {
    rng = splitmix64(rng);
    buf_push_str(clf, "10.");
    push_u64(clf, rng & 255ULL); buf_push(clf, '.');
    push_u64(clf, (rng >> 8) & 255ULL); buf_push(clf, '.');
    push_u64(clf, (rng >> 16) & 255ULL);
    buf_push_str(clf, " - usr");
    push_u64(clf, (rng >> 24) & 31ULL);
    buf_push_str(clf, " [16/Dec/2025:");
    uint64_t hh = i % 24, mm = (i * 7) % 60, ss = (i * 13) % 60;
    buf_push(clf, (uint8_t)('0' + hh / 10)); buf_push(clf, (uint8_t)('0' + hh % 10)); buf_push(clf, ':');
    buf_push(clf, (uint8_t)('0' + mm / 10)); buf_push(clf, (uint8_t)('0' + mm % 10)); buf_push(clf, ':');
    buf_push(clf, (uint8_t)('0' + ss / 10)); buf_push(clf, (uint8_t)('0' + ss % 10));
    buf_push_str(clf, " +0000] \"");
    uint64_t m = (rng >> 30) & 3ULL;
    buf_push_str(clf, m == 0 ? "GET" : m == 1 ? "POST" : m == 2 ? "PUT" : "DELETE");
    buf_push_str(clf, " /api/v1/res");
    push_u64(clf, (rng >> 32) & 15ULL);
    buf_push_str(clf, "?p=");
    push_u64(clf, (rng >> 36) & 63ULL);
    buf_push_str(clf, " HTTP/1.1\" ");
    push_u64(clf, statuses[(rng >> 42) % 6ULL]);
    buf_push(clf, ' ');
    push_u64(clf, ((rng >> 46) % 65536ULL) + 64ULL);
    buf_push_str(clf, " \"https://app.local/p\" \"Agent/2.1\"\n");
  }
  for (size_t i = 0; i < n_tsv; i++) {
    rng = splitmix64(rng);
    push_u64(tsv, 1765800000ULL + (uint64_t)i); buf_push(tsv, '\t');
    buf_push_str(tsv, "svc"); push_u64(tsv, rng & 7ULL); buf_push(tsv, '\t');
    push_u64(tsv, statuses[(rng >> 4) % 6ULL]); buf_push(tsv, '\t');
    push_u64(tsv, ((rng >> 10) % 15000ULL) + 50ULL); buf_push(tsv, '\t');
    push_u64(tsv, ((rng >> 26) % 32768ULL) + 128ULL); buf_push(tsv, '\n');
  }
}

static inline uint64_t parse_u64_until(const uint8_t *restrict src, size_t *restrict pos_p,
                                       size_t end, uint8_t delim) {
  size_t pos = *pos_p;
  uint64_t v = 0;
  while (pos < end && src[pos] != delim) {
    uint8_t c = src[pos++];
    if (c >= '0' && c <= '9') v = v * 10ULL + (uint64_t)(c - '0');
  }
  *pos_p = (pos < end) ? pos + 1 : end;
  return v;
}

static inline uint32_t parse_ipv4(const uint8_t *restrict src, size_t *restrict pos_p, size_t end) {
  size_t pos = *pos_p;
  uint32_t ip = 0, oct = 0;
  while (pos < end && src[pos] != ' ') {
    uint8_t c = src[pos++];
    if (c == '.') { ip = (ip << 8) | (oct & 0xffU); oct = 0; }
    else if (c >= '0' && c <= '9') oct = oct * 10U + (uint32_t)(c - '0');
  }
  ip = (ip << 8) | (oct & 0xffU);
  *pos_p = (pos < end) ? pos + 1 : end;
  return ip;
}

static uint64_t parse_clf(const uint8_t *restrict src, size_t n) {
  uint64_t status_cnt[6] = {0};
  uint64_t method_bytes[4] = {0};
  uint64_t path_hash = 0xcbf29ce484222325ULL;
  uint64_t ip_xor = 0;
  size_t pos = 0;
  while (pos < n) {
    size_t end = pos;
    while (end < n && src[end] != '\n') end++;
    size_t p = pos;
    uint32_t ip = parse_ipv4(src, &p, end);
    ip_xor ^= (uint64_t)ip;
    while (p < end && src[p] != '[') p++;
    uint64_t sec_of_day = 0;
    if (p + 21 < end) {
      uint64_t hh = (uint64_t)((src[p + 13] - '0') * 10 + (src[p + 14] - '0'));
      uint64_t mm = (uint64_t)((src[p + 16] - '0') * 10 + (src[p + 17] - '0'));
      uint64_t ss = (uint64_t)((src[p + 19] - '0') * 10 + (src[p + 20] - '0'));
      sec_of_day = hh * 3600ULL + mm * 60ULL + ss;
    }
    while (p < end && src[p] != '"') p++;
    if (p < end) p++;
    size_t m_idx = 0;
    if (p < end) {
      uint8_t mc = src[p];
      if (mc == 'G') m_idx = 0;
      else if (mc == 'P' && p + 1 < end && src[p + 1] == 'O') m_idx = 1;
      else if (mc == 'P') m_idx = 2;
      else m_idx = 3;
    }
    while (p < end && src[p] != ' ') p++;
    if (p < end) p++;
    uint64_t ph = 0xcbf29ce484222325ULL;
    while (p < end && src[p] != ' ' && src[p] != '?') {
      ph = fnv_mix(ph, src[p++]);
    }
    while (p < end && src[p] != '"') p++;
    if (p + 2 <= end) p += 2;
    uint64_t status = parse_u64_until(src, &p, end, ' ');
    uint64_t bytes = parse_u64_until(src, &p, end, ' ');
    size_t scls = (size_t)(status / 100ULL);
    if (scls < 6) status_cnt[scls]++;
    method_bytes[m_idx] += bytes;
    path_hash = fnv_mix(path_hash, ph ^ sec_of_day);
    pos = (end < n) ? end + 1 : n;
  }
  uint64_t h = fnv_mix(path_hash, ip_xor);
  for (size_t i = 0; i < 6; i++) h = fnv_mix(h, status_cnt[i]);
  for (size_t i = 0; i < 4; i++) h = fnv_mix(h, method_bytes[i]);
  return h;
}

static uint64_t parse_tsv(const uint8_t *restrict src, size_t n) {
  uint64_t svc_lat[8] = {0};
  uint64_t svc_bytes[8] = {0};
  uint64_t err_cnt = 0;
  size_t pos = 0;
  while (pos < n) {
    size_t end = pos;
    while (end < n && src[end] != '\n') end++;
    size_t p = pos;
    uint64_t ts = parse_u64_until(src, &p, end, '\t');
    size_t svc = 0;
    while (p < end && src[p] != '\t') {
      if (src[p] >= '0' && src[p] <= '7') svc = (size_t)(src[p] - '0');
      p++;
    }
    if (p < end) p++;
    uint64_t status = parse_u64_until(src, &p, end, '\t');
    uint64_t lat = parse_u64_until(src, &p, end, '\t');
    uint64_t bytes = parse_u64_until(src, &p, end, '\n');
    svc_lat[svc] += lat + (ts & 15ULL);
    svc_bytes[svc] += bytes;
    if (status >= 400ULL) err_cnt++;
    pos = (end < n) ? end + 1 : n;
  }
  uint64_t h = fnv_mix(0xcbf29ce484222325ULL, err_cnt);
  for (size_t i = 0; i < 8; i++) {
    h = fnv_mix(h, svc_lat[i]);
    h = fnv_mix(h, svc_bytes[i]);
  }
  return h;
}

int main(void) {
  ByteBuf clf, tsv;
  generate_logs(40000, 60000, &clf, &tsv);
  const size_t rounds = 4;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < rounds; r++) {
    uint64_t h1 = parse_clf(clf.data, clf.len);
    uint64_t h2 = parse_tsv(tsv.data, tsv.len);
    checksum = fnv_mix(checksum, h1 ^ h2 ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0096_tsv_combined_log_parser checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(clf.data);
  free(tsv.data);
  return 0;
}
