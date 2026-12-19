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

static void push_u64(ByteBuf *restrict b, uint64_t u) {
  uint8_t digs[20];
  size_t n = 0;
  if (u == 0) { buf_push(b, '0'); return; }
  while (u > 0 && n < 20) { digs[n++] = (uint8_t)('0' + (u % 10ULL)); u /= 10ULL; }
  buf_reserve(b, n);
  while (n > 0) b->data[b->len++] = digs[--n];
}

static ByteBuf generate_markdown(size_t n_sections) {
  ByteBuf buf = { (uint8_t *)malloc(n_sections * 280 + 64), 0, n_sections * 280 + 64 };
  for (size_t i = 0; i < n_sections; i++) {
    buf_push_str(&buf, "## Section "); push_u64(&buf, i);
    buf_push_str(&buf, "\n\nThis has **bold text**, *italic span*, `inline_code()`, and [spec link](https://spec.local/s/");
    push_u64(&buf, i);
    buf_push_str(&buf, ") with a < b & c > d.\n\n> Quoted *remark* with `x < y`.\n\n- First item **alpha**\n- Second item [doc](/doc/");
    push_u64(&buf, i % 64);
    buf_push_str(&buf, ")\n\n```\nlet v = a & b < c;\n```\n\n");
  }
  return buf;
}

static inline void push_html_escaped(ByteBuf *restrict out, uint8_t c) {
  if (c == '&') buf_push_str(out, "&amp;");
  else if (c == '<') buf_push_str(out, "&lt;");
  else if (c == '>') buf_push_str(out, "&gt;");
  else if (c == '"') buf_push_str(out, "&quot;");
  else buf_push(out, c);
}

static void render_inline(const uint8_t *restrict src, size_t p, size_t end, ByteBuf *restrict out) {
  while (p < end) {
    uint8_t c = src[p];
    if (c == '`') {
      size_t q = p + 1;
      while (q < end && src[q] != '`') q++;
      if (q < end) {
        buf_push_str(out, "<code>");
        for (size_t i = p + 1; i < q; i++) push_html_escaped(out, src[i]);
        buf_push_str(out, "</code>");
        p = q + 1;
        continue;
      }
    }
    if (c == '*' && p + 1 < end && src[p + 1] == '*') {
      size_t q = p + 2;
      while (q + 1 < end && !(src[q] == '*' && src[q + 1] == '*')) q++;
      if (q + 1 < end) {
        buf_push_str(out, "<strong>");
        for (size_t i = p + 2; i < q; i++) push_html_escaped(out, src[i]);
        buf_push_str(out, "</strong>");
        p = q + 2;
        continue;
      }
    }
    if (c == '*') {
      size_t q = p + 1;
      while (q < end && src[q] != '*') q++;
      if (q < end) {
        buf_push_str(out, "<em>");
        for (size_t i = p + 1; i < q; i++) push_html_escaped(out, src[i]);
        buf_push_str(out, "</em>");
        p = q + 1;
        continue;
      }
    }
    if (c == '[') {
      size_t rb = p + 1;
      while (rb < end && src[rb] != ']') rb++;
      if (rb + 2 < end && src[rb + 1] == '(') {
        size_t rp = rb + 2;
        while (rp < end && src[rp] != ')') rp++;
        if (rp < end) {
          buf_push_str(out, "<a href=\"");
          for (size_t i = rb + 2; i < rp; i++) push_html_escaped(out, src[i]);
          buf_push_str(out, "\">");
          for (size_t i = p + 1; i < rb; i++) push_html_escaped(out, src[i]);
          buf_push_str(out, "</a>");
          p = rp + 1;
          continue;
        }
      }
    }
    push_html_escaped(out, c);
    p++;
  }
}

static uint64_t render_markdown(const uint8_t *restrict src, size_t n, ByteBuf *restrict out) {
  out->len = 0;
  size_t pos = 0;
  bool in_code = false, in_list = false;
  while (pos < n) {
    size_t end = pos;
    while (end < n && src[end] != '\n') end++;
    if (in_code) {
      if (end - pos >= 3 && src[pos] == '`' && src[pos + 1] == '`' && src[pos + 2] == '`') {
        buf_push_str(out, "</code></pre>\n");
        in_code = false;
      } else {
        for (size_t i = pos; i < end; i++) push_html_escaped(out, src[i]);
        buf_push(out, '\n');
      }
      pos = (end < n) ? end + 1 : n;
      continue;
    }
    if (end == pos) {
      if (in_list) { buf_push_str(out, "</ul>\n"); in_list = false; }
      pos = (end < n) ? end + 1 : n;
      continue;
    }
    if (end - pos >= 3 && src[pos] == '`' && src[pos + 1] == '`' && src[pos + 2] == '`') {
      if (in_list) { buf_push_str(out, "</ul>\n"); in_list = false; }
      buf_push_str(out, "<pre><code>");
      in_code = true;
    } else if (src[pos] == '#') {
      if (in_list) { buf_push_str(out, "</ul>\n"); in_list = false; }
      size_t lvl = 0;
      while (pos + lvl < end && lvl < 6 && src[pos + lvl] == '#') lvl++;
      size_t ts = pos + lvl;
      if (ts < end && src[ts] == ' ') ts++;
      buf_push_str(out, "<h"); buf_push(out, (uint8_t)('0' + lvl)); buf_push(out, '>');
      render_inline(src, ts, end, out);
      buf_push_str(out, "</h"); buf_push(out, (uint8_t)('0' + lvl)); buf_push_str(out, ">\n");
    } else if (end - pos >= 2 && src[pos] == '>' && src[pos + 1] == ' ') {
      if (in_list) { buf_push_str(out, "</ul>\n"); in_list = false; }
      buf_push_str(out, "<blockquote><p>");
      render_inline(src, pos + 2, end, out);
      buf_push_str(out, "</p></blockquote>\n");
    } else if (end - pos >= 2 && src[pos] == '-' && src[pos + 1] == ' ') {
      if (!in_list) { buf_push_str(out, "<ul>\n"); in_list = true; }
      buf_push_str(out, "<li>");
      render_inline(src, pos + 2, end, out);
      buf_push_str(out, "</li>\n");
    } else {
      if (in_list) { buf_push_str(out, "</ul>\n"); in_list = false; }
      buf_push_str(out, "<p>");
      render_inline(src, pos, end, out);
      buf_push_str(out, "</p>\n");
    }
    pos = (end < n) ? end + 1 : n;
  }
  if (in_list) buf_push_str(out, "</ul>\n");
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < out->len; i++) h = fnv_mix(h, out->data[i]);
  return fnv_mix(h, out->len);
}

int main(void) {
  ByteBuf md = generate_markdown(3000);
  ByteBuf out = { (uint8_t *)malloc(md.len * 2), 0, md.len * 2 };
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 5; r++) {
    checksum = fnv_mix(checksum, render_markdown(md.data, md.len, &out) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0105_commonmark_html_renderer checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(md.data); free(out.data);
  return 0;
}
