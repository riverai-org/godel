#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  J_NULL = 0,
  J_BOOL = 1,
  J_INT = 2,
  J_STR = 3,
  J_ARR = 4,
  J_OBJ = 5
};
#define NONE_IDX 0xffffffffU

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

static void push_ascii_i64(ByteBuf *restrict b, int64_t v) {
  if (v < 0) {
    buf_push(b, '-');
    v = -v;
  }
  uint8_t digs[20];
  size_t n = 0;
  uint64_t u = (uint64_t)v;
  if (u == 0) {
    buf_push(b, '0');
    return;
  }
  while (u > 0 && n < 20) {
    digs[n++] = (uint8_t)('0' + (u % 10ULL));
    u /= 10ULL;
  }
  buf_reserve(b, n);
  while (n > 0) b->data[b->len++] = digs[--n];
}

static ByteBuf generate_json_doc(size_t n_records) {
  ByteBuf buf = { (uint8_t *)malloc(n_records * 160 + 64), 0, n_records * 160 + 64 };
  uint64_t rng = 0x2010a55a20109911ULL;
  buf_push_str(&buf, "{\"ver\":2,\"items\":[");
  for (size_t i = 0; i < n_records; i++) {
    if (i > 0) buf_push(&buf, ',');
    rng = splitmix64(rng);
    int64_t id = (int64_t)i * 3 + (int64_t)(rng & 7ULL);
    int64_t delta = (int64_t)((rng >> 8) & 1023ULL) - 512;
    uint64_t flag = (rng >> 18) & 1ULL;
    size_t tag_idx = (size_t)((rng >> 19) & 3ULL);
    buf_push_str(&buf, "{\"id\":");
    push_ascii_i64(&buf, id);
    buf_push_str(&buf, ",\"msg\":\"node_");
    push_ascii_i64(&buf, (int64_t)(i % 97));
    if ((i & 3) == 0) {
      buf_push_str(&buf, "\\\"q\\\"\\n\\t\\u0041");
    } else {
      buf_push_str(&buf, "_ok\\\\path");
    }
    buf_push_str(&buf, "\",\"ok\":");
    buf_push_str(&buf, flag == 1 ? "true" : "false");
    buf_push_str(&buf, ",\"meta\":");
    if (tag_idx == 0) {
      buf_push_str(&buf, "null");
    } else {
      buf_push_str(&buf, "{\"d\":");
      push_ascii_i64(&buf, delta);
      buf_push_str(&buf, ",\"arr\":[");
      push_ascii_i64(&buf, delta + 1);
      buf_push(&buf, ',');
      push_ascii_i64(&buf, delta * 2);
      buf_push(&buf, ',');
      push_ascii_i64(&buf, (int64_t)(rng & 255ULL));
      buf_push_str(&buf, "]}");
    }
    buf_push(&buf, '}');
  }
  buf_push_str(&buf, "]}");
  return buf;
}

typedef struct {
  uint8_t *kind;
  int64_t *val;
  uint32_t *str_off;
  uint32_t *str_len;
  uint32_t *key_off;
  uint32_t *key_len;
  uint32_t *first_child;
  uint32_t *next_sib;
  ByteBuf str_pool;
  size_t count;
} JsonDom;

static JsonDom dom_new(size_t cap) {
  JsonDom d;
  d.kind = (uint8_t *)malloc(cap);
  d.val = (int64_t *)malloc(cap * sizeof(int64_t));
  d.str_off = (uint32_t *)malloc(cap * sizeof(uint32_t));
  d.str_len = (uint32_t *)malloc(cap * sizeof(uint32_t));
  d.key_off = (uint32_t *)malloc(cap * sizeof(uint32_t));
  d.key_len = (uint32_t *)malloc(cap * sizeof(uint32_t));
  d.first_child = (uint32_t *)malloc(cap * sizeof(uint32_t));
  d.next_sib = (uint32_t *)malloc(cap * sizeof(uint32_t));
  d.str_pool.data = (uint8_t *)malloc(cap * 16);
  d.str_pool.len = 0;
  d.str_pool.cap = cap * 16;
  d.count = 0;
  return d;
}

static void dom_free(JsonDom *d) {
  free(d->kind); free(d->val); free(d->str_off); free(d->str_len);
  free(d->key_off); free(d->key_len); free(d->first_child); free(d->next_sib);
  free(d->str_pool.data);
}

static inline uint32_t dom_alloc(JsonDom *restrict d, uint8_t k) {
  size_t id = d->count++;
  d->kind[id] = k;
  d->val[id] = 0;
  d->str_off[id] = 0;
  d->str_len[id] = 0;
  d->key_off[id] = 0;
  d->key_len[id] = 0;
  d->first_child[id] = NONE_IDX;
  d->next_sib[id] = NONE_IDX;
  return (uint32_t)id;
}

static inline size_t skip_ws(const uint8_t *restrict src, size_t n, size_t pos) {
  while (pos < n) {
    uint8_t c = src[pos];
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') pos++;
    else break;
  }
  return pos;
}

static inline uint32_t hex_val(uint8_t c) {
  if (c >= '0' && c <= '9') return (uint32_t)(c - '0');
  if (c >= 'a' && c <= 'f') return (uint32_t)(c - 'a' + 10);
  if (c >= 'A' && c <= 'F') return (uint32_t)(c - 'A' + 10);
  return 0;
}

static size_t parse_string_into(const uint8_t *restrict src, size_t n, size_t pos,
                                ByteBuf *restrict pool, uint32_t *restrict out_off,
                                uint32_t *restrict out_len) {
  pos++;
  uint32_t start = (uint32_t)pool->len;
  while (pos < n) {
    uint8_t c = src[pos];
    if (c == '"') { pos++; break; }
    if (c == '\\' && pos + 1 < n) {
      uint8_t esc = src[pos + 1];
      pos += 2;
      if (esc == '"' || esc == '\\' || esc == '/') buf_push(pool, esc);
      else if (esc == 'n') buf_push(pool, '\n');
      else if (esc == 't') buf_push(pool, '\t');
      else if (esc == 'r') buf_push(pool, '\r');
      else if (esc == 'u' && pos + 4 <= n) {
        uint32_t cp = (hex_val(src[pos]) << 12) | (hex_val(src[pos + 1]) << 8)
                    | (hex_val(src[pos + 2]) << 4) | hex_val(src[pos + 3]);
        pos += 4;
        buf_push(pool, (uint8_t)(cp & 0x7fU));
      } else buf_push(pool, esc);
    } else {
      buf_push(pool, c);
      pos++;
    }
  }
  *out_off = start;
  *out_len = (uint32_t)pool->len - start;
  return pos;
}

static uint32_t parse_value(const uint8_t *restrict src, size_t n, size_t *restrict pos_p,
                            JsonDom *restrict dom) {
  size_t pos = skip_ws(src, n, *pos_p);
  if (pos >= n) { *pos_p = pos; return NONE_IDX; }
  uint8_t c = src[pos];
  if (c == '{') {
    uint32_t id = dom_alloc(dom, J_OBJ);
    pos = skip_ws(src, n, pos + 1);
    uint32_t last = NONE_IDX;
    while (pos < n && src[pos] != '}') {
      uint32_t ko, kl;
      pos = parse_string_into(src, n, pos, &dom->str_pool, &ko, &kl);
      pos = skip_ws(src, n, pos);
      if (pos < n && src[pos] == ':') pos++;
      uint32_t cid = parse_value(src, n, &pos, dom);
      pos = skip_ws(src, n, pos);
      if (cid != NONE_IDX) {
        dom->key_off[cid] = ko;
        dom->key_len[cid] = kl;
        if (last == NONE_IDX) dom->first_child[id] = cid;
        else dom->next_sib[last] = cid;
        last = cid;
      }
      if (pos < n && src[pos] == ',') pos = skip_ws(src, n, pos + 1);
    }
    if (pos < n && src[pos] == '}') pos++;
    *pos_p = pos;
    return id;
  }
  if (c == '[') {
    uint32_t id = dom_alloc(dom, J_ARR);
    pos = skip_ws(src, n, pos + 1);
    uint32_t last = NONE_IDX;
    while (pos < n && src[pos] != ']') {
      uint32_t cid = parse_value(src, n, &pos, dom);
      pos = skip_ws(src, n, pos);
      if (cid != NONE_IDX) {
        if (last == NONE_IDX) dom->first_child[id] = cid;
        else dom->next_sib[last] = cid;
        last = cid;
      }
      if (pos < n && src[pos] == ',') pos = skip_ws(src, n, pos + 1);
    }
    if (pos < n && src[pos] == ']') pos++;
    *pos_p = pos;
    return id;
  }
  if (c == '"') {
    uint32_t id = dom_alloc(dom, J_STR);
    uint32_t so, sl;
    pos = parse_string_into(src, n, pos, &dom->str_pool, &so, &sl);
    dom->str_off[id] = so;
    dom->str_len[id] = sl;
    *pos_p = pos;
    return id;
  }
  if (c == 't') {
    uint32_t id = dom_alloc(dom, J_BOOL);
    dom->val[id] = 1;
    *pos_p = (pos + 4 <= n) ? pos + 4 : n;
    return id;
  }
  if (c == 'f') {
    uint32_t id = dom_alloc(dom, J_BOOL);
    dom->val[id] = 0;
    *pos_p = (pos + 5 <= n) ? pos + 5 : n;
    return id;
  }
  if (c == 'n') {
    uint32_t id = dom_alloc(dom, J_NULL);
    *pos_p = (pos + 4 <= n) ? pos + 4 : n;
    return id;
  }
  uint32_t id = dom_alloc(dom, J_INT);
  bool neg = false;
  if (c == '-') { neg = true; pos++; }
  int64_t v = 0;
  while (pos < n && src[pos] >= '0' && src[pos] <= '9') {
    v = v * 10 + (int64_t)(src[pos] - '0');
    pos++;
  }
  dom->val[id] = neg ? -v : v;
  *pos_p = pos;
  return id;
}

static void push_escaped(ByteBuf *restrict out, const uint8_t *restrict pool,
                         uint32_t off, uint32_t slen) {
  buf_push(out, '"');
  for (size_t i = 0; i < (size_t)slen; i++) {
    uint8_t c = pool[(size_t)off + i];
    if (c == '"') { buf_push(out, '\\'); buf_push(out, '"'); }
    else if (c == '\\') { buf_push(out, '\\'); buf_push(out, '\\'); }
    else if (c == '\n') { buf_push(out, '\\'); buf_push(out, 'n'); }
    else if (c == '\t') { buf_push(out, '\\'); buf_push(out, 't'); }
    else buf_push(out, c);
  }
  buf_push(out, '"');
}

static uint64_t serialize_node(const JsonDom *restrict dom, uint32_t id,
                               ByteBuf *restrict out) {
  uint8_t k = dom->kind[id];
  uint64_t h = fnv_mix(0xcbf29ce484222325ULL, k);
  if (k == J_NULL) {
    buf_push_str(out, "null");
  } else if (k == J_BOOL) {
    if (dom->val[id] != 0) {
      buf_push_str(out, "true");
      h = fnv_mix(h, 1);
    } else {
      buf_push_str(out, "false");
    }
  } else if (k == J_INT) {
    push_ascii_i64(out, dom->val[id]);
    h = fnv_mix(h, (uint64_t)dom->val[id]);
  } else if (k == J_STR) {
    push_escaped(out, dom->str_pool.data, dom->str_off[id], dom->str_len[id]);
    h = fnv_mix(h, dom->str_len[id]);
  } else if (k == J_ARR) {
    buf_push(out, '[');
    uint32_t child = dom->first_child[id];
    bool first = true;
    while (child != NONE_IDX) {
      if (!first) buf_push(out, ',');
      first = false;
      h = fnv_mix(h, serialize_node(dom, child, out));
      child = dom->next_sib[child];
    }
    buf_push(out, ']');
  } else {
    buf_push(out, '{');
    uint32_t child = dom->first_child[id];
    bool first = true;
    while (child != NONE_IDX) {
      if (!first) buf_push(out, ',');
      first = false;
      push_escaped(out, dom->str_pool.data, dom->key_off[child], dom->key_len[child]);
      buf_push(out, ':');
      h = fnv_mix(h, dom->key_len[child]);
      h = fnv_mix(h, serialize_node(dom, child, out));
      child = dom->next_sib[child];
    }
    buf_push(out, '}');
  }
  return h;
}

static uint64_t sax_scan(const uint8_t *restrict src, size_t n) {
  size_t pos = 0;
  uint64_t depth = 0, events = 0, h = 0xcbf29ce484222325ULL;
  while (pos < n) {
    uint8_t c = src[pos];
    if (c == '{' || c == '[') {
      depth++; events++;
      h = fnv_mix(h, ((uint64_t)c << 8) | depth);
      pos++;
    } else if (c == '}' || c == ']') {
      if (depth > 0) depth--;
      events++;
      h = fnv_mix(h, (uint64_t)c ^ depth);
      pos++;
    } else if (c == '"') {
      pos++;
      uint64_t slen = 0;
      while (pos < n && src[pos] != '"') {
        if (src[pos] == '\\' && pos + 1 < n) { pos += 2; slen++; }
        else { pos++; slen++; }
      }
      if (pos < n) pos++;
      events++;
      h = fnv_mix(h, slen);
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      bool neg = false;
      if (c == '-') { neg = true; pos++; }
      uint64_t v = 0;
      while (pos < n && src[pos] >= '0' && src[pos] <= '9') {
        v = v * 10ULL + (uint64_t)(src[pos] - '0');
        pos++;
      }
      events++;
      h = fnv_mix(h, neg ? (0ULL - v) : v);
    } else if (c == 't') {
      events++; h = fnv_mix(h, 0x74ULL);
      pos = (pos + 4 <= n) ? pos + 4 : n;
    } else if (c == 'f') {
      events++; h = fnv_mix(h, 0x66ULL);
      pos = (pos + 5 <= n) ? pos + 5 : n;
    } else if (c == 'n') {
      events++; h = fnv_mix(h, 0x6eULL);
      pos = (pos + 4 <= n) ? pos + 4 : n;
    } else {
      pos++;
    }
  }
  return fnv_mix(h, (events << 4) | depth);
}

int main(void) {
  const size_t n_records = 3200;
  const size_t rounds = 8;
  ByteBuf doc = generate_json_doc(n_records);
  JsonDom dom = dom_new(n_records * 14 + 64);
  ByteBuf out = { (uint8_t *)malloc(doc.len + 1024), 0, doc.len + 1024 };
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < rounds; r++) {
    dom.count = 0;
    dom.str_pool.len = 0;
    out.len = 0;
    size_t pos = 0;
    uint32_t root = parse_value(doc.data, doc.len, &pos, &dom);
    uint64_t sh = serialize_node(&dom, root, &out);
    uint64_t sax = sax_scan(out.data, out.len);
    checksum = fnv_mix(checksum, sh ^ sax ^ (uint64_t)pos ^ (uint64_t)out.len ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0093_json_dom_sax_serializer checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(doc.data);
  free(out.data);
  dom_free(&dom);
  return 0;
}
