#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NS_MAX = 32 };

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

static ByteBuf generate_xml(size_t n_items) {
  ByteBuf buf = { (uint8_t *)malloc(n_items * 280 + 256), 0, n_items * 280 + 256 };
  buf_push_str(&buf, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<feed xmlns=\"http://ns.local/feed\" xmlns:m=\"http://ns.local/meta\">\n");
  for (size_t i = 0; i < n_items; i++) {
    buf_push_str(&buf, "  <!-- entry comment --><m:entry xmlns:x=\"http://ns.local/ext\" id=\"e");
    push_u64(&buf, i);
    buf_push_str(&buf, "\" rank=\""); push_u64(&buf, i % 100);
    buf_push_str(&buf, "\"><title>Item &amp; #"); push_u64(&buf, i);
    buf_push_str(&buf, "</title><x:tag key=\"k1\" active=\"true\"/><body xml:lang=\"en\"><![CDATA[raw <xml> & ");
    push_u64(&buf, i * 7);
    buf_push_str(&buf, "]]></body></m:entry>\n");
  }
  buf_push_str(&buf, "</feed>\n");
  return buf;
}

static inline uint64_t hash_span(const uint8_t *restrict src, size_t a, size_t b) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = a; i < b; i++) h = fnv_mix(h, src[i]);
  return h;
}

typedef struct {
  uint64_t prefix_h[NS_MAX];
  uint64_t uri_h[NS_MAX];
  size_t depth[NS_MAX];
  size_t count;
} NsStack;

static inline void ns_push(NsStack *restrict ns, uint64_t ph, uint64_t uh, size_t d) {
  if (ns->count < NS_MAX) {
    ns->prefix_h[ns->count] = ph;
    ns->uri_h[ns->count] = uh;
    ns->depth[ns->count] = d;
    ns->count++;
  }
}

static inline void ns_pop_depth(NsStack *restrict ns, size_t d) {
  while (ns->count > 0 && ns->depth[ns->count - 1] >= d) ns->count--;
}

static inline uint64_t ns_resolve(const NsStack *restrict ns, uint64_t ph) {
  for (size_t i = ns->count; i > 0; i--) {
    if (ns->prefix_h[i - 1] == ph) return ns->uri_h[i - 1];
  }
  return 0;
}

static inline uint64_t resolve_qname(const uint8_t *restrict src, size_t a, size_t b,
                                     const NsStack *restrict ns) {
  size_t col = b;
  for (size_t i = a; i < b; i++) { if (src[i] == ':') { col = i; break; } }
  if (col < b) {
    return fnv_mix(ns_resolve(ns, hash_span(src, a, col)), hash_span(src, col + 1, b));
  }
  return fnv_mix(ns_resolve(ns, 0), hash_span(src, a, b));
}

static uint64_t parse_xml_sax(const uint8_t *restrict src, size_t n) {
  NsStack ns; memset(&ns, 0, sizeof(ns));
  size_t pos = 0, depth = 0;
  uint64_t events = 0, acc = 0xcbf29ce484222325ULL;
  while (pos < n) {
    if (src[pos] == '<') {
      if (pos + 4 <= n && src[pos + 1] == '!' && src[pos + 2] == '-' && src[pos + 3] == '-') {
        size_t p = pos + 4;
        while (p + 2 < n && !(src[p] == '-' && src[p + 1] == '-' && src[p + 2] == '>')) p++;
        pos = (p + 3 <= n) ? p + 3 : n;
        events++;
        continue;
      }
      if (pos + 9 <= n && src[pos + 1] == '!' && src[pos + 2] == '[' && src[pos + 3] == 'C') {
        size_t p = pos + 9;
        uint64_t ch = 0xcbf29ce484222325ULL;
        while (p + 2 < n && !(src[p] == ']' && src[p + 1] == ']' && src[p + 2] == '>')) {
          ch = fnv_mix(ch, src[p++]);
        }
        acc = fnv_mix(acc, ch);
        events++;
        pos = (p + 3 <= n) ? p + 3 : n;
        continue;
      }
      if (pos + 1 < n && src[pos + 1] == '?') {
        size_t p = pos + 2;
        while (p + 1 < n && !(src[p] == '?' && src[p + 1] == '>')) p++;
        pos = (p + 2 <= n) ? p + 2 : n;
        events++;
        continue;
      }
      size_t gt = pos + 1;
      while (gt < n && src[gt] != '>') gt++;
      if (pos + 1 < gt && src[pos + 1] == '/') {
        acc = fnv_mix(acc, resolve_qname(src, pos + 2, gt, &ns) ^ 0x2fULL);
        ns_pop_depth(&ns, depth);
        if (depth > 0) depth--;
        events++;
        pos = (gt < n) ? gt + 1 : n;
        continue;
      }
      bool self_close = (gt > pos && src[gt - 1] == '/');
      size_t lim = self_close ? gt - 1 : gt;
      size_t t0 = pos + 1, t1 = t0;
      while (t1 < lim && src[t1] != ' ' && src[t1] != '\t' && src[t1] != '\n') t1++;
      depth++;
      size_t ap = t1;
      uint64_t attr_acc = 0xcbf29ce484222325ULL;
      while (ap < lim) {
        while (ap < lim && (src[ap] == ' ' || src[ap] == '\t' || src[ap] == '\n')) ap++;
        if (ap >= lim) break;
        size_t k0 = ap;
        while (ap < lim && src[ap] != '=' && src[ap] != ' ') ap++;
        size_t k1 = ap;
        while (ap < lim && src[ap] != '"' && src[ap] != '\'') ap++;
        if (ap >= lim) break;
        uint8_t qch = src[ap++];
        size_t v0 = ap;
        while (ap < lim && src[ap] != qch) ap++;
        size_t v1 = ap;
        if (ap < lim) ap++;
        uint64_t vh = hash_span(src, v0, v1);
        if (k1 - k0 >= 5 && memcmp(src + k0, "xmlns", 5) == 0) {
          if (k1 - k0 == 5) ns_push(&ns, 0, vh, depth);
          else if (src[k0 + 5] == ':') ns_push(&ns, hash_span(src, k0 + 6, k1), vh, depth);
        } else {
          attr_acc = fnv_mix(attr_acc, hash_span(src, k0, k1) ^ vh);
        }
      }
      acc = fnv_mix(acc, resolve_qname(src, t0, t1, &ns) ^ attr_acc);
      events++;
      if (self_close) { ns_pop_depth(&ns, depth); depth--; }
      pos = (gt < n) ? gt + 1 : n;
    } else {
      uint64_t th = 0xcbf29ce484222325ULL;
      bool non_ws = false;
      while (pos < n && src[pos] != '<') {
        uint8_t c = src[pos];
        if (c != ' ' && c != '\n' && c != '\t' && c != '\r') non_ws = true;
        if (c == '&') {
          size_t semi = pos + 1;
          while (semi < n && semi < pos + 8 && src[semi] != ';') semi++;
          if (semi < n && src[semi] == ';') {
            th = fnv_mix(th, hash_span(src, pos + 1, semi));
            pos = semi + 1;
            continue;
          }
        }
        th = fnv_mix(th, c);
        pos++;
      }
      if (non_ws) { acc = fnv_mix(acc, th); events++; }
    }
  }
  return fnv_mix(acc, events);
}

int main(void) {
  ByteBuf xml = generate_xml(5500);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 5; r++) {
    checksum = fnv_mix(checksum, parse_xml_sax(xml.data, xml.len) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0107_xml_sax_namespace checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(xml.data);
  return 0;
}
