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
  size_t nc = b->cap ? b->cap * 2 : 512;
  while (nc < b->len + extra) nc *= 2;
  b->data = (uint8_t *)realloc(b->data, nc);
  b->cap = nc;
}

static inline void buf_push(ByteBuf *restrict b, uint8_t c) {
  if (b->len == b->cap) buf_reserve(b, 1);
  b->data[b->len++] = c;
}

static inline bool is_unreserved(uint8_t c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
      || c == '-' || c == '.' || c == '_' || c == '~';
}

static inline bool is_reserved_allowed(uint8_t c) {
  return is_unreserved(c) || c == ':' || c == '/' || c == '?' || c == '#' || c == '['
      || c == ']' || c == '@' || c == '!' || c == '$' || c == '&' || c == '\''
      || c == '(' || c == ')' || c == '*' || c == '+' || c == ',' || c == ';' || c == '=';
}

static void push_encoded(ByteBuf *restrict out, const uint8_t *restrict src, size_t slen,
                         size_t max_len, bool allow_res) {
  static const char hex[16] = "0123456789ABCDEF";
  size_t lim = (max_len > 0 && max_len < slen) ? max_len : slen;
  for (size_t i = 0; i < lim; i++) {
    uint8_t c = src[i];
    bool ok = allow_res ? is_reserved_allowed(c) : is_unreserved(c);
    if (ok) buf_push(out, c);
    else {
      buf_push(out, '%');
      buf_push(out, (uint8_t)hex[c >> 4]);
      buf_push(out, (uint8_t)hex[c & 15U]);
    }
  }
}

static const uint8_t *var_lookup(const uint8_t *restrict name, size_t n, size_t round_idx,
                                 size_t *restrict vlen, bool *restrict is_list) {
  *is_list = false;
  if (n == 4 && name[0] == 'h' && name[1] == 'o') { *vlen = 15; return (const uint8_t *)"api.example.org"; }
  if (n == 4 && name[0] == 'p' && name[1] == 'a') { *vlen = 17; return (const uint8_t *)"/v2/items/foo bar"; }
  if (n == 2 && name[0] == 'i' && name[1] == 'd') {
    *vlen = 11;
    return (const uint8_t *)((round_idx & 1) == 0 ? "item_42/sub" : "item_99/top");
  }
  if (n == 4 && name[0] == 'l' && name[1] == 'i') {
    *is_list = true; *vlen = 19; return (const uint8_t *)"red,green blue,gold";
  }
  if (n == 1 && name[0] == 'x') { *vlen = 4; return (const uint8_t *)"1024"; }
  if (n == 1 && name[0] == 'y') { *vlen = 3; return (const uint8_t *)"768"; }
  if (n == 4 && name[0] == 'f' && name[1] == 'r') { *vlen = 9; return (const uint8_t *)"sec/2#top"; }
  *vlen = 7; return (const uint8_t *)"default";
}

static void expand_expr(const uint8_t *restrict tpl, size_t e0, size_t e1,
                        size_t round_idx, ByteBuf *restrict out) {
  if (e0 >= e1) return;
  uint8_t op = tpl[e0];
  size_t p = e0;
  uint8_t first_ch = 0, sep_ch = ',';
  bool named = false, allow_res = false;
  if (op == '+') { allow_res = true; p++; }
  else if (op == '#') { first_ch = '#'; allow_res = true; p++; }
  else if (op == '.') { first_ch = '.'; sep_ch = '.'; p++; }
  else if (op == '/') { first_ch = '/'; sep_ch = '/'; p++; }
  else if (op == ';') { first_ch = ';'; sep_ch = ';'; named = true; p++; }
  else if (op == '?') { first_ch = '?'; sep_ch = '&'; named = true; p++; }
  else if (op == '&') { first_ch = '&'; sep_ch = '&'; named = true; p++; }
  bool emitted = false;
  while (p < e1) {
    size_t ve = p;
    while (ve < e1 && tpl[ve] != ',') ve++;
    bool explode = false;
    size_t max_len = 0, ne = ve;
    if (ne > p && tpl[ne - 1] == '*') {
      explode = true; ne--;
    } else {
      size_t col = p;
      while (col < ve && tpl[col] != ':') col++;
      if (col < ve) {
        ne = col;
        for (size_t k = col + 1; k < ve; k++) {
          if (tpl[k] >= '0' && tpl[k] <= '9') max_len = max_len * 10 + (size_t)(tpl[k] - '0');
        }
      }
    }
    const uint8_t *name = tpl + p;
    size_t nlen = ne - p, vlen = 0;
    bool is_list = false;
    const uint8_t *val = var_lookup(name, nlen, round_idx, &vlen, &is_list);
    if (is_list && explode) {
      size_t lp = 0;
      while (lp < vlen) {
        size_t le = lp;
        while (le < vlen && val[le] != ',') le++;
        if (!emitted) { if (first_ch) buf_push(out, first_ch); emitted = true; }
        else buf_push(out, sep_ch);
        if (named) {
          for (size_t k = 0; k < nlen; k++) buf_push(out, name[k]);
          buf_push(out, '=');
        }
        push_encoded(out, val + lp, le - lp, 0, allow_res);
        lp = (le < vlen) ? le + 1 : vlen;
      }
    } else {
      if (!emitted) { if (first_ch) buf_push(out, first_ch); emitted = true; }
      else buf_push(out, sep_ch);
      if (named) {
        for (size_t k = 0; k < nlen; k++) buf_push(out, name[k]);
        buf_push(out, '=');
      }
      push_encoded(out, val, vlen, max_len, allow_res);
    }
    p = (ve < e1) ? ve + 1 : e1;
  }
}

static uint64_t expand_template(const uint8_t *restrict tpl, size_t n,
                                size_t round_idx, ByteBuf *restrict out) {
  out->len = 0;
  size_t pos = 0;
  while (pos < n) {
    if (tpl[pos] == '{') {
      size_t close = pos + 1;
      while (close < n && tpl[close] != '}') close++;
      expand_expr(tpl, pos + 1, close, round_idx, out);
      pos = (close < n) ? close + 1 : n;
    } else {
      buf_push(out, tpl[pos++]);
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < out->len; i++) h = fnv_mix(h, out->data[i]);
  return h;
}

int main(void) {
  const char *t1_s = "https://{host}{+path}{/list*}{;x,y}{?x,y,list*}{&id:6}{#frag}";
  const char *t2_s = "https://{host}/r{/id,x}{.list*}{?list,id:4}{#frag}";
  const char *t3_s = "https://{host}/v3{+path:10}{;list*}{?x,y}&v={id}";
  size_t l1 = strlen(t1_s), l2 = strlen(t2_s), l3 = strlen(t3_s);
  ByteBuf out = { (uint8_t *)malloc(512), 0, 512 };
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < 18000; i++) {
    checksum = fnv_mix(checksum, expand_template((const uint8_t *)t1_s, l1, i, &out));
    checksum = fnv_mix(checksum, expand_template((const uint8_t *)t2_s, l2, i, &out));
    checksum = fnv_mix(checksum, expand_template((const uint8_t *)t3_s, l3, i, &out));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0104_uri_template_rfc6570 checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(out.data);
  return 0;
}
