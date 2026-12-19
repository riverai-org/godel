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

static ByteBuf generate_selectors(size_t n_rules) {
  ByteBuf buf = { (uint8_t *)malloc(n_rules * 100 + 64), 0, n_rules * 100 + 64 };
  uint64_t rng = 0x2200c555e1ec0001ULL;
  for (size_t i = 0; i < n_rules; i++) {
    rng = splitmix64(rng);
    size_t k = i & 3;
    if (k == 0) {
      buf_push_str(&buf, "main#app > section.card.active[data-id=\"");
      push_u64(&buf, rng & 63ULL);
      buf_push_str(&buf, "\"] li:nth-child(2n+1)::before, nav > ul li.sel\n");
    } else if (k == 1) {
      buf_push_str(&buf, "div.grid + article#post_");
      push_u64(&buf, (rng >> 6) & 31ULL);
      buf_push_str(&buf, " > h2.title:hover, *.muted[aria-hidden=\"true\"]\n");
    } else if (k == 2) {
      buf_push_str(&buf, "form#checkout input[type=\"text\"]:focus ~ span.err::after\n");
    } else {
      buf_push_str(&buf, "ul.menu > li > a.btn.primary:not(.disabled)[href^=\"https\"]\n");
    }
  }
  return buf;
}

static inline bool is_ident(uint8_t c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
      || c == '-' || c == '_';
}

static uint64_t score_selector_line(const uint8_t *restrict src, size_t pos, size_t end) {
  uint64_t best_spec = 0, total_h = 0xcbf29ce484222325ULL;
  uint64_t a = 0, b = 0, c = 0, combs = 0, sel_h = 0xcbf29ce484222325ULL;
  while (pos < end) {
    uint8_t ch = src[pos];
    if (ch == ',') {
      uint64_t spec = (a << 32) | (b << 16) | c;
      if (spec > best_spec) best_spec = spec;
      total_h = fnv_mix(total_h, sel_h ^ spec ^ combs);
      a = b = c = combs = 0;
      sel_h = 0xcbf29ce484222325ULL;
      pos++;
    } else if (ch == '#') {
      pos++; a++;
      while (pos < end && is_ident(src[pos])) sel_h = fnv_mix(sel_h, src[pos++]);
    } else if (ch == '.') {
      pos++; b++;
      while (pos < end && is_ident(src[pos])) sel_h = fnv_mix(sel_h, src[pos++]);
    } else if (ch == '[') {
      b++; pos++;
      while (pos < end && src[pos] != ']') sel_h = fnv_mix(sel_h, src[pos++]);
      if (pos < end) pos++;
    } else if (ch == ':') {
      if (pos + 1 < end && src[pos + 1] == ':') { c++; pos += 2; }
      else { b++; pos++; }
      while (pos < end && is_ident(src[pos])) sel_h = fnv_mix(sel_h, src[pos++]);
      if (pos < end && src[pos] == '(') {
        pos++;
        size_t pdepth = 1;
        while (pos < end && pdepth > 0) {
          if (src[pos] == '(') pdepth++;
          else if (src[pos] == ')') pdepth--;
          else if (src[pos] == '.') b++;
          else if (src[pos] == '#') a++;
          sel_h = fnv_mix(sel_h, src[pos++]);
        }
      }
    } else if (ch == '>' || ch == '+' || ch == '~') {
      combs++; sel_h = fnv_mix(sel_h, ch); pos++;
    } else if (ch == '*') {
      sel_h = fnv_mix(sel_h, 0x2aULL); pos++;
    } else if (is_ident(ch)) {
      c++;
      while (pos < end && is_ident(src[pos])) sel_h = fnv_mix(sel_h, src[pos++]);
    } else {
      pos++;
    }
  }
  uint64_t spec = (a << 32) | (b << 16) | c;
  if (spec > best_spec) best_spec = spec;
  return fnv_mix(total_h, sel_h ^ best_spec ^ combs);
}

static uint64_t parse_stylesheet(const uint8_t *restrict src, size_t n) {
  size_t pos = 0;
  uint64_t acc = 0xcbf29ce484222325ULL, rules = 0;
  while (pos < n) {
    size_t end = pos;
    while (end < n && src[end] != '\n') end++;
    if (end > pos) { acc = fnv_mix(acc, score_selector_line(src, pos, end)); rules++; }
    pos = (end < n) ? end + 1 : n;
  }
  return fnv_mix(acc, rules);
}

int main(void) {
  ByteBuf css = generate_selectors(40000);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 5; r++) {
    checksum = fnv_mix(checksum, parse_stylesheet(css.data, css.len) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0108_css_selector_specificity checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(css.data);
  return 0;
}
