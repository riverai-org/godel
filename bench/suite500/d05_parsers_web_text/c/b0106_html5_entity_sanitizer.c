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

static ByteBuf generate_html(size_t n_blocks) {
  ByteBuf buf = { (uint8_t *)malloc(n_blocks * 280 + 64), 0, n_blocks * 280 + 64 };
  for (size_t i = 0; i < n_blocks; i++) {
    buf_push_str(&buf, "<div class=\"card\" onclick=\"evil()\"><p>Hello &amp; welcome &mdash; <b>");
    buf_push(&buf, (uint8_t)('A' + (i % 26)));
    buf_push_str(&buf, "</b> &#65;&#x42; &lt;safe&gt; &copy; &euro; &nbsp;</p>");
    buf_push_str(&buf, "<script type=\"text/javascript\">alert('xss &amp; bad');</script>");
    buf_push_str(&buf, "<style>.x{color:red}</style><a href=\"https://ok.local\">link</a><iframe src=\"x\">drop</iframe></div>\n");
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

static inline void push_utf8(ByteBuf *restrict out, uint32_t cp) {
  if (cp < 0x80) buf_push(out, (uint8_t)cp);
  else if (cp < 0x800) {
    buf_push(out, (uint8_t)(0xc0 | (cp >> 6)));
    buf_push(out, (uint8_t)(0x80 | (cp & 0x3f)));
  } else if (cp < 0x10000) {
    buf_push(out, (uint8_t)(0xe0 | (cp >> 12)));
    buf_push(out, (uint8_t)(0x80 | ((cp >> 6) & 0x3f)));
    buf_push(out, (uint8_t)(0x80 | (cp & 0x3f)));
  } else {
    buf_push(out, (uint8_t)(0xf0 | (cp >> 18)));
    buf_push(out, (uint8_t)(0x80 | ((cp >> 12) & 0x3f)));
    buf_push(out, (uint8_t)(0x80 | ((cp >> 6) & 0x3f)));
    buf_push(out, (uint8_t)(0x80 | (cp & 0x3f)));
  }
}

static size_t decode_entity(const uint8_t *restrict src, size_t p0, size_t end, ByteBuf *restrict out) {
  size_t lim = (p0 + 12 < end) ? p0 + 12 : end;
  size_t semi = p0 + 1;
  while (semi < lim && src[semi] != ';') semi++;
  if (semi >= lim || src[semi] != ';') { buf_push(out, '&'); return p0 + 1; }
  size_t e0 = p0 + 1;
  if (e0 < semi && src[e0] == '#') {
    uint32_t cp = 0;
    if (e0 + 1 < semi && (src[e0 + 1] == 'x' || src[e0 + 1] == 'X')) {
      for (size_t i = e0 + 2; i < semi; i++) {
        uint8_t c = src[i];
        uint32_t d = (c >= '0' && c <= '9') ? (uint32_t)(c - '0')
                   : (c >= 'a' && c <= 'f') ? (uint32_t)(c - 'a' + 10)
                   : (c >= 'A' && c <= 'F') ? (uint32_t)(c - 'A' + 10) : 0;
        cp = (cp << 4) | d;
      }
    } else {
      for (size_t i = e0 + 1; i < semi; i++) {
        if (src[i] >= '0' && src[i] <= '9') cp = cp * 10U + (uint32_t)(src[i] - '0');
      }
    }
    push_utf8(out, cp);
    return semi + 1;
  }
  if (eq_ci(src, e0, semi, "amp")) buf_push(out, '&');
  else if (eq_ci(src, e0, semi, "lt")) buf_push(out, '<');
  else if (eq_ci(src, e0, semi, "gt")) buf_push(out, '>');
  else if (eq_ci(src, e0, semi, "quot")) buf_push(out, '"');
  else if (eq_ci(src, e0, semi, "apos")) buf_push(out, '\'');
  else if (eq_ci(src, e0, semi, "nbsp")) push_utf8(out, 0x00a0U);
  else if (eq_ci(src, e0, semi, "copy")) push_utf8(out, 0x00a9U);
  else if (eq_ci(src, e0, semi, "mdash")) push_utf8(out, 0x2014U);
  else if (eq_ci(src, e0, semi, "euro")) push_utf8(out, 0x20acU);
  else { for (size_t i = p0; i <= semi; i++) buf_push(out, src[i]); }
  return semi + 1;
}

static inline bool is_allowed_tag(const uint8_t *restrict src, size_t t0, size_t t1) {
  return eq_ci(src, t0, t1, "p") || eq_ci(src, t0, t1, "b") || eq_ci(src, t0, t1, "i")
      || eq_ci(src, t0, t1, "em") || eq_ci(src, t0, t1, "strong") || eq_ci(src, t0, t1, "a")
      || eq_ci(src, t0, t1, "div");
}

static inline bool is_drop_subtree_tag(const uint8_t *restrict src, size_t t0, size_t t1) {
  return eq_ci(src, t0, t1, "script") || eq_ci(src, t0, t1, "style") || eq_ci(src, t0, t1, "iframe");
}

static uint64_t sanitize_html(const uint8_t *restrict src, size_t n, ByteBuf *restrict out) {
  out->len = 0;
  size_t pos = 0, drop_depth = 0;
  uint64_t tags_kept = 0, tags_dropped = 0;
  while (pos < n) {
    if (src[pos] == '<') {
      size_t gt = pos + 1;
      while (gt < n && src[gt] != '>') gt++;
      bool is_close = (pos + 1 < gt && src[pos + 1] == '/');
      size_t t0 = is_close ? pos + 2 : pos + 1;
      size_t t1 = t0;
      while (t1 < gt && src[t1] != ' ' && src[t1] != '\t' && src[t1] != '/') t1++;
      if (is_drop_subtree_tag(src, t0, t1)) {
        if (is_close) { if (drop_depth > 0) drop_depth--; }
        else { drop_depth++; tags_dropped++; }
      } else if (drop_depth == 0) {
        if (is_allowed_tag(src, t0, t1)) {
          buf_push(out, '<');
          if (is_close) buf_push(out, '/');
          for (size_t i = t0; i < t1; i++) buf_push(out, ascii_lower(src[i]));
          buf_push(out, '>');
          tags_kept++;
        } else tags_dropped++;
      }
      pos = (gt < n) ? gt + 1 : n;
    } else if (drop_depth > 0) {
      pos++;
    } else if (src[pos] == '&') {
      pos = decode_entity(src, pos, n, out);
    } else {
      buf_push(out, src[pos++]);
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < out->len; i++) h = fnv_mix(h, out->data[i]);
  return fnv_mix(h, (tags_kept << 16) ^ tags_dropped);
}

int main(void) {
  ByteBuf html = generate_html(4500);
  ByteBuf out = { (uint8_t *)malloc(html.len), 0, html.len };
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 5; r++) {
    checksum = fnv_mix(checksum, sanitize_html(html.data, html.len, &out) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0106_html5_entity_sanitizer checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(html.data); free(out.data);
  return 0;
}
