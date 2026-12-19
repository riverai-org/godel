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

static void push_u64(ByteBuf *restrict b, uint64_t u) {
  uint8_t digs[20];
  size_t n = 0;
  if (u == 0) { buf_push(b, '0'); return; }
  while (u > 0 && n < 20) { digs[n++] = (uint8_t)('0' + (u % 10ULL)); u /= 10ULL; }
  buf_reserve(b, n);
  while (n > 0) b->data[b->len++] = digs[--n];
}

static ByteBuf generate_urls(size_t n_urls) {
  ByteBuf buf = { (uint8_t *)malloc(n_urls * 110 + 64), 0, n_urls * 110 + 64 };
  uint64_t rng = 0x2150001a00000001ULL;
  for (size_t i = 0; i < n_urls; i++) {
    rng = splitmix64(rng);
    bool https = (rng & 1ULL) == 1ULL;
    buf_push_str(&buf, https ? "HTTPS://User:Pass@API.Example.ORG:" : "HTTP://CDN.Example.ORG:");
    uint64_t port_kind = (rng >> 1) & 3ULL;
    if (port_kind == 0) buf_push_str(&buf, https ? "443" : "80");
    else push_u64(&buf, 8000ULL + ((rng >> 4) & 255ULL));
    buf_push_str(&buf, "/v1/./a/b/../res%2f"); push_u64(&buf, i % 97);
    buf_push_str(&buf, "/%7eitem/./leaf?k=val%20"); push_u64(&buf, (rng >> 12) & 63ULL);
    buf_push_str(&buf, "&p=%61%62%3f#frag"); push_u64(&buf, (rng >> 20) & 15ULL);
    buf_push(&buf, '\n');
  }
  return buf;
}

static inline uint8_t ascii_lower(uint8_t c) {
  return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
}

static inline int32_t hex_val(uint8_t c) {
  if (c >= '0' && c <= '9') return (int32_t)(c - '0');
  if (c >= 'a' && c <= 'f') return (int32_t)(c - 'a' + 10);
  if (c >= 'A' && c <= 'F') return (int32_t)(c - 'A' + 10);
  return -1;
}

static inline bool is_unreserved(uint8_t c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
      || c == '-' || c == '.' || c == '_' || c == '~';
}

static void push_pct_norm(ByteBuf *restrict out, const uint8_t *restrict src, size_t p0, size_t p1) {
  static const char hex[16] = "0123456789ABCDEF";
  size_t p = p0;
  while (p < p1) {
    if (src[p] == '%' && p + 2 < p1) {
      int32_t hi = hex_val(src[p + 1]);
      int32_t lo = hex_val(src[p + 2]);
      if (hi >= 0 && lo >= 0) {
        uint8_t b = (uint8_t)((hi << 4) | lo);
        if (is_unreserved(b)) buf_push(out, b);
        else {
          buf_push(out, '%');
          buf_push(out, (uint8_t)hex[b >> 4]);
          buf_push(out, (uint8_t)hex[b & 15U]);
        }
        p += 3;
        continue;
      }
    }
    buf_push(out, src[p++]);
  }
}

static uint64_t canonicalize_url(const uint8_t *restrict src, size_t start, size_t end,
                                 ByteBuf *restrict out) {
  out->len = 0;
  size_t p = start, scheme_end = p;
  while (scheme_end < end && src[scheme_end] != ':') scheme_end++;
  bool is_https = (scheme_end - p) == 5;
  for (size_t i = p; i < scheme_end; i++) buf_push(out, ascii_lower(src[i]));
  buf_push(out, ':'); buf_push(out, '/'); buf_push(out, '/');
  p = (scheme_end + 3 <= end) ? scheme_end + 3 : end;
  size_t auth_end = p;
  while (auth_end < end && src[auth_end] != '/' && src[auth_end] != '?' && src[auth_end] != '#') auth_end++;
  size_t at_pos = auth_end;
  for (size_t i = p; i < auth_end; i++) { if (src[i] == '@') { at_pos = i; break; } }
  size_t host_start = p;
  if (at_pos < auth_end) {
    for (size_t i = p; i <= at_pos; i++) buf_push(out, src[i]);
    host_start = at_pos + 1;
  }
  size_t colon_pos = auth_end;
  for (size_t i = host_start; i < auth_end; i++) { if (src[i] == ':') { colon_pos = i; break; } }
  for (size_t i = host_start; i < colon_pos; i++) buf_push(out, ascii_lower(src[i]));
  if (colon_pos < auth_end) {
    uint32_t port = 0;
    for (size_t i = colon_pos + 1; i < auth_end; i++) {
      if (src[i] >= '0' && src[i] <= '9') port = port * 10U + (uint32_t)(src[i] - '0');
    }
    uint32_t def_port = is_https ? 443U : 80U;
    if (port != def_port && port > 0) {
      buf_push(out, ':');
      for (size_t i = colon_pos + 1; i < auth_end; i++) buf_push(out, src[i]);
    }
  }
  size_t path_end = auth_end;
  while (path_end < end && src[path_end] != '?' && src[path_end] != '#') path_end++;
  size_t seg_s[32], seg_e[32], depth = 0, sp = auth_end;
  while (sp < path_end) {
    if (src[sp] == '/') sp++;
    size_t se = sp;
    while (se < path_end && src[se] != '/') se++;
    size_t slen = se - sp;
    if (slen == 1 && src[sp] == '.') {
      sp = se;
    } else if (slen == 2 && src[sp] == '.' && src[sp + 1] == '.') {
      if (depth > 0) depth--;
      sp = se;
    } else if (slen > 0 && depth < 32) {
      seg_s[depth] = sp; seg_e[depth] = se; depth++;
      sp = se;
    } else {
      sp = se;
    }
  }
  for (size_t k = 0; k < depth; k++) {
    buf_push(out, '/');
    push_pct_norm(out, src, seg_s[k], seg_e[k]);
  }
  if (depth == 0) buf_push(out, '/');
  if (path_end < end && src[path_end] == '?') {
    size_t q_end = path_end;
    while (q_end < end && src[q_end] != '#') q_end++;
    push_pct_norm(out, src, path_end, q_end);
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < out->len; i++) h = fnv_mix(h, out->data[i]);
  return h;
}

static uint64_t process_urls(const uint8_t *restrict src, size_t n, ByteBuf *restrict out) {
  size_t pos = 0;
  uint64_t acc = 0xcbf29ce484222325ULL, cnt = 0;
  while (pos < n) {
    size_t end = pos;
    while (end < n && src[end] != '\n') end++;
    if (end > pos) {
      acc = fnv_mix(acc, canonicalize_url(src, pos, end, out));
      cnt++;
    }
    pos = (end < n) ? end + 1 : n;
  }
  return fnv_mix(acc, cnt);
}

int main(void) {
  ByteBuf urls = generate_urls(35000);
  ByteBuf out = { (uint8_t *)malloc(256), 0, 256 };
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 4; r++) {
    checksum = fnv_mix(checksum, process_urls(urls.data, urls.len, &out) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0103_url_whatwg_canonicalizer checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(urls.data); free(out.data);
  return 0;
}
