#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  FIELD_ID = 1,
  FIELD_LVL = 2,
  FIELD_LAT = 4,
  FIELD_OK = 8,
  FIELD_TAGS = 16,
  ALL_REQUIRED = 31
};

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

static inline void buf_push_str(ByteBuf *restrict b, const char *restrict s) {
  size_t n = strlen(s);
  buf_reserve(b, n);
  memcpy(b->data + b->len, s, n);
  b->len += n;
}

static void push_i64(ByteBuf *restrict b, int64_t v) {
  if (v < 0) { buf_reserve(b, 1); b->data[b->len++] = '-'; v = -v; }
  uint8_t digs[20];
  size_t n = 0;
  uint64_t u = (uint64_t)v;
  if (u == 0) { buf_reserve(b, 1); b->data[b->len++] = '0'; return; }
  while (u > 0 && n < 20) { digs[n++] = (uint8_t)('0' + (u % 10ULL)); u /= 10ULL; }
  buf_reserve(b, n);
  while (n > 0) b->data[b->len++] = digs[--n];
}

static ByteBuf generate_jsonl(size_t n_lines) {
  ByteBuf buf = { (uint8_t *)malloc(n_lines * 100 + 64), 0, n_lines * 100 + 64 };
  uint64_t rng = 0x2020f00d2020cafeULL;
  for (size_t i = 0; i < n_lines; i++) {
    rng = splitmix64(rng);
    size_t fault = i % 19;
    buf_push_str(&buf, "{\"id\":");
    if (fault == 17) buf_push_str(&buf, "\"bad\"");
    else push_i64(&buf, (int64_t)i + 1000);
    buf_push_str(&buf, ",\"lvl\":");
    int64_t lvl = (int64_t)(rng & 3ULL);
    push_i64(&buf, fault == 18 ? 9 : lvl);
    if (fault != 16) {
      buf_push_str(&buf, ",\"lat\":");
      push_i64(&buf, (int64_t)((rng >> 4) % 62000ULL));
    }
    buf_push_str(&buf, ",\"ok\":");
    buf_push_str(&buf, ((rng >> 20) & 1ULL) ? "true" : "false");
    buf_push_str(&buf, ",\"tags\":[\"svc");
    push_i64(&buf, (int64_t)((rng >> 22) & 7ULL));
    buf_push_str(&buf, "\",\"az");
    push_i64(&buf, (int64_t)((rng >> 26) & 3ULL));
    buf_push_str(&buf, "\"]}\n");
  }
  return buf;
}

static inline size_t skip_ws(const uint8_t *restrict src, size_t pos, size_t end) {
  while (pos < end && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r')) pos++;
  return pos;
}

static bool scan_string(const uint8_t *restrict src, size_t pos, size_t end,
                        uint64_t *restrict out_h, size_t *restrict out_pos) {
  if (pos >= end || src[pos] != '"') { *out_pos = pos; return false; }
  pos++;
  uint64_t h = 0xcbf29ce484222325ULL;
  while (pos < end) {
    uint8_t c = src[pos];
    if (c == '"') { *out_h = h; *out_pos = pos + 1; return true; }
    if (c == '\\') {
      if (pos + 1 >= end) { *out_pos = end; return false; }
      h = fnv_mix(h, src[pos + 1]);
      pos += 2;
    } else {
      h = fnv_mix(h, c);
      pos++;
    }
  }
  *out_pos = end;
  return false;
}

static bool parse_int(const uint8_t *restrict src, size_t pos0, size_t end,
                      int64_t *restrict out_v, size_t *restrict out_pos) {
  size_t pos = pos0;
  if (pos >= end) { *out_pos = pos; return false; }
  bool neg = false;
  if (src[pos] == '-') { neg = true; pos++; }
  size_t start = pos;
  int64_t v = 0;
  while (pos < end && src[pos] >= '0' && src[pos] <= '9') {
    v = v * 10 + (int64_t)(src[pos] - '0');
    pos++;
  }
  if (pos == start) { *out_pos = pos0; return false; }
  *out_v = neg ? -v : v;
  *out_pos = pos;
  return true;
}

static size_t skip_any_value(const uint8_t *restrict src, size_t pos, size_t end) {
  pos = skip_ws(src, pos, end);
  if (pos >= end) return end;
  if (src[pos] == '"') {
    uint64_t dummy;
    size_t p1;
    scan_string(src, pos, end, &dummy, &p1);
    return p1;
  }
  while (pos < end && src[pos] != ',' && src[pos] != '}' && src[pos] != ']') pos++;
  return pos;
}

static inline uint32_t classify_key(const uint8_t *restrict src, size_t k0, size_t k1) {
  size_t klen = k1 - k0;
  if (klen == 2) {
    if (src[k0] == 'i' && src[k0 + 1] == 'd') return FIELD_ID;
    if (src[k0] == 'o' && src[k0 + 1] == 'k') return FIELD_OK;
  } else if (klen == 3) {
    if (src[k0] == 'l' && src[k0 + 1] == 'v' && src[k0 + 2] == 'l') return FIELD_LVL;
    if (src[k0] == 'l' && src[k0 + 1] == 'a' && src[k0 + 2] == 't') return FIELD_LAT;
  } else if (klen == 4) {
    if (src[k0] == 't' && src[k0 + 1] == 'a' && src[k0 + 2] == 'g' && src[k0 + 3] == 's')
      return FIELD_TAGS;
  }
  return 0;
}

typedef struct {
  uint64_t valid_cnt;
  uint64_t err_schema;
  uint64_t err_range;
  uint64_t err_type;
  uint64_t lvl_sum[4];
  uint64_t tag_hash;
} ValidationStats;

static void validate_line(ValidationStats *restrict st, const uint8_t *restrict src,
                          size_t start, size_t end) {
  size_t pos = skip_ws(src, start, end);
  if (pos >= end || src[pos] != '{') { st->err_schema++; return; }
  pos = skip_ws(src, pos + 1, end);
  uint32_t seen = 0;
  bool type_err = false, range_err = false;
  uint64_t id_v = 0, lat_v = 0, ok_v = 0, th = 1;
  size_t lvl_v = 0;
  while (pos < end && src[pos] != '}') {
    if (src[pos] != '"') { type_err = true; break; }
    size_t kstart = pos + 1;
    uint64_t kh;
    size_t p1;
    if (!scan_string(src, pos, end, &kh, &p1)) { type_err = true; break; }
    uint32_t fid = classify_key(src, kstart, p1 - 1);
    pos = skip_ws(src, p1, end);
    if (pos < end && src[pos] == ':') pos = skip_ws(src, pos + 1, end);
    if (fid == FIELD_ID) {
      int64_t iv; size_t p2;
      if (!parse_int(src, pos, end, &iv, &p2)) { type_err = true; pos = skip_any_value(src, pos, end); }
      else { if (iv < 0) range_err = true; id_v = (uint64_t)iv; seen |= FIELD_ID; pos = p2; }
    } else if (fid == FIELD_LVL) {
      int64_t iv; size_t p2;
      if (!parse_int(src, pos, end, &iv, &p2)) { type_err = true; pos = skip_any_value(src, pos, end); }
      else if (iv < 0 || iv > 3) { range_err = true; seen |= FIELD_LVL; pos = p2; }
      else { lvl_v = (size_t)iv; seen |= FIELD_LVL; pos = p2; }
    } else if (fid == FIELD_LAT) {
      int64_t iv; size_t p2;
      if (!parse_int(src, pos, end, &iv, &p2)) { type_err = true; pos = skip_any_value(src, pos, end); }
      else if (iv < 0 || iv > 60000) { range_err = true; seen |= FIELD_LAT; pos = p2; }
      else { lat_v = (uint64_t)iv; seen |= FIELD_LAT; pos = p2; }
    } else if (fid == FIELD_OK) {
      if (pos + 4 <= end && src[pos] == 't') { ok_v = 1; seen |= FIELD_OK; pos += 4; }
      else if (pos + 5 <= end && src[pos] == 'f') { ok_v = 0; seen |= FIELD_OK; pos += 5; }
      else { type_err = true; pos = skip_any_value(src, pos, end); }
    } else if (fid == FIELD_TAGS) {
      if (pos < end && src[pos] == '[') {
        pos = skip_ws(src, pos + 1, end);
        while (pos < end && src[pos] != ']') {
          uint64_t sh; size_t p2;
          if (!scan_string(src, pos, end, &sh, &p2)) { type_err = true; break; }
          th = fnv_mix(th, sh);
          pos = skip_ws(src, p2, end);
          if (pos < end && src[pos] == ',') pos = skip_ws(src, pos + 1, end);
        }
        if (pos < end && src[pos] == ']') { pos++; seen |= FIELD_TAGS; }
      } else { type_err = true; pos = skip_any_value(src, pos, end); }
    } else {
      pos = skip_any_value(src, pos, end);
    }
    pos = skip_ws(src, pos, end);
    if (pos < end && src[pos] == ',') pos = skip_ws(src, pos + 1, end);
  }
  if (type_err) st->err_type++;
  else if (seen != ALL_REQUIRED) st->err_schema++;
  else if (range_err) st->err_range++;
  else {
    st->valid_cnt++;
    st->lvl_sum[lvl_v] += lat_v + (ok_v << 12) + (id_v & 255ULL);
    st->tag_hash = fnv_mix(st->tag_hash, th);
  }
}

static uint64_t process_jsonl(const uint8_t *restrict src, size_t n) {
  ValidationStats st = { 0, 0, 0, 0, {0, 0, 0, 0}, 0xcbf29ce484222325ULL };
  size_t pos = 0;
  while (pos < n) {
    size_t end = pos;
    while (end < n && src[end] != '\n') end++;
    if (end > pos) validate_line(&st, src, pos, end);
    pos = (end < n) ? end + 1 : n;
  }
  uint64_t h = fnv_mix(st.tag_hash, st.valid_cnt);
  h = fnv_mix(h, (st.err_schema << 32) | (st.err_range << 16) | st.err_type);
  for (size_t i = 0; i < 4; i++) h = fnv_mix(h, st.lvl_sum[i]);
  return h;
}

int main(void) {
  const size_t n_lines = 60000;
  const size_t rounds = 4;
  ByteBuf data = generate_jsonl(n_lines);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < rounds; r++) {
    checksum = fnv_mix(checksum, process_jsonl(data.data, data.len) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0094_jsonl_schema_validator checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(data.data);
  return 0;
}
