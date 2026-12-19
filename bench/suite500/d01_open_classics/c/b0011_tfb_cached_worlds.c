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

static inline uint8_t lower_ascii(uint8_t c) {
  return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
}

static inline size_t find_lf(const uint8_t *buf, size_t p0, size_t n) {
  for (size_t i = p0; i < n; i++) {
    if (buf[i] == '\n') return i;
  }
  return n;
}

static inline size_t find_byte(const uint8_t *buf, size_t p0, size_t end, uint8_t target) {
  for (size_t i = p0; i < end; i++) {
    if (buf[i] == target) return i;
  }
  return end;
}

static inline bool eq_bytes(const uint8_t *restrict buf, size_t p0, size_t p1,
                            const char *restrict lit, size_t llen) {
  if (p1 - p0 != llen) return false;
  for (size_t k = 0; k < llen; k++) {
    if (buf[p0 + k] != (uint8_t)lit[k]) return false;
  }
  return true;
}

static inline bool starts_with_ci(const uint8_t *restrict buf, size_t p0, size_t end,
                                  const char *restrict needle, size_t nlen) {
  if (p0 + nlen > end) return false;
  for (size_t k = 0; k < nlen; k++) {
    if (lower_ascii(buf[p0 + k]) != (uint8_t)needle[k]) return false;
  }
  return true;
}

static inline size_t copy_slice(const uint8_t *restrict src, size_t slen, uint8_t *restrict dst, size_t out) {
  for (size_t k = 0; k < slen; k++) {
    dst[out + k] = src[k];
  }
  return out + slen;
}

static size_t write_u32_dec(uint8_t *dst, size_t pos, uint32_t val0) {
  if (val0 == 0) {
    dst[pos] = '0';
    return pos + 1;
  }
  uint8_t tmp[10];
  uint32_t v = val0;
  size_t n = 0;
  while (v > 0 && n < 10) {
    uint32_t q = v / 10;
    uint32_t r = v - q * 10;
    tmp[n++] = (uint8_t)('0' + r);
    v = q;
  }
  size_t out = pos;
  size_t k = n;
  while (k > 0) {
    k--;
    dst[out++] = tmp[k];
  }
  return out;
}

static void update_date_hms(uint8_t *date_buf, size_t sec_of_day) {
  size_t hh = sec_of_day / 3600;
  size_t rem = sec_of_day - hh * 3600;
  size_t mm = rem / 60;
  size_t ss = rem - mm * 60;
  date_buf[17] = (uint8_t)('0' + (hh / 10));
  date_buf[18] = (uint8_t)('0' + (hh % 10));
  date_buf[20] = (uint8_t)('0' + (mm / 10));
  date_buf[21] = (uint8_t)('0' + (mm % 10));
  date_buf[23] = (uint8_t)('0' + (ss / 10));
  date_buf[24] = (uint8_t)('0' + (ss % 10));
}

static inline size_t hash_world_id(int32_t id) {
  uint64_t u = (uint64_t)(uint32_t)id;
  return (size_t)(((u * 0x9e3779b97f4a7c15ULL) >> 50) & 16383ULL);
}

static bool db_index_insert(int32_t *restrict idx_keys, size_t *restrict idx_rows, int32_t id, size_t row) {
  size_t h = hash_world_id(id);
  for (size_t step = 0; step < 16384; step++) {
    size_t slot = (h + step) & 16383;
    int32_t cur = idx_keys[slot];
    if (cur == 0 || cur == id) {
      idx_keys[slot] = id;
      idx_rows[slot] = row;
      return true;
    }
  }
  return false;
}

static int32_t db_lookup_backing(int32_t id, const int32_t *restrict idx_keys, const size_t *restrict idx_rows,
                                 const int32_t *restrict backing_rand) {
  size_t h = hash_world_id(id);
  for (size_t step = 0; step < 16384; step++) {
    size_t slot = (h + step) & 16383;
    int32_t cur = idx_keys[slot];
    if (cur == id) {
      size_t row = idx_rows[slot];
      return (row < 10000) ? backing_rand[row] : 0;
    }
    if (cur == 0) return 0;
  }
  return 0;
}

static inline size_t lru_ht_find(int32_t id, const int32_t *restrict ht_key, const size_t *restrict ht_node) {
  size_t h = hash_world_id(id);
  for (size_t step = 0; step < 16384; step++) {
    size_t slot = (h + step) & 16383;
    int32_t cur = ht_key[slot];
    if (cur == id) {
      size_t nd = ht_node[slot];
      return (nd < 8192) ? nd : 8192;
    }
    if (cur == 0) return 8192;
  }
  return 8192;
}

static void lru_ht_insert(int32_t id, size_t node_idx, int32_t *restrict ht_key, size_t *restrict ht_node) {
  size_t h = hash_world_id(id);
  for (size_t step = 0; step < 16384; step++) {
    size_t slot = (h + step) & 16383;
    int32_t cur = ht_key[slot];
    if (cur == 0 || cur == id) {
      ht_key[slot] = id;
      ht_node[slot] = node_idx;
      return;
    }
  }
}

static void lru_ht_delete(int32_t id, int32_t *restrict ht_key, size_t *restrict ht_node) {
  size_t h = hash_world_id(id);
  size_t found_slot = 16384;
  for (size_t step = 0; step < 16384; step++) {
    size_t slot = (h + step) & 16383;
    int32_t cur = ht_key[slot];
    if (cur == id) {
      found_slot = slot;
      break;
    }
    if (cur == 0) return;
  }
  if (found_slot >= 16384) return;

  size_t hole = found_slot;
  size_t nxt = (hole + 1) & 16383;
  for (size_t step = 0; step < 16384; step++) {
    int32_t nk = ht_key[nxt];
    if (nk == 0) {
      ht_key[hole] = 0;
      ht_node[hole] = 8192;
      return;
    }
    size_t home = hash_world_id(nk);
    size_t dist_hole = (hole + 16384 - home) & 16383;
    size_t dist_nxt = (nxt + 16384 - home) & 16383;
    if (dist_hole < dist_nxt) {
      ht_key[hole] = nk;
      ht_node[hole] = ht_node[nxt];
      hole = nxt;
    }
    nxt = (nxt + 1) & 16383;
  }
  ht_key[hole] = 0;
  ht_node[hole] = 8192;
}

static inline void lru_move_to_front(size_t idx, size_t *restrict node_prev, size_t *restrict node_next,
                                     size_t *restrict head_io, size_t *restrict tail_io) {
  size_t head = *head_io;
  size_t tail = *tail_io;
  if (idx == head) return;
  size_t p = node_prev[idx];
  size_t n = node_next[idx];
  if (p < 8192) node_next[p] = n;
  if (n < 8192) node_prev[n] = p;
  if (idx == tail && p < 8192) tail = p;
  node_prev[idx] = 8192;
  node_next[idx] = head;
  if (head < 8192) node_prev[head] = idx;
  head = idx;
  if (tail == 8192) tail = idx;
  *head_io = head;
  *tail_io = tail;
}

static inline void lru_push_front_new(size_t slot, size_t *restrict node_prev, size_t *restrict node_next,
                                      size_t *restrict head_io, size_t *restrict tail_io) {
  size_t head = *head_io;
  size_t tail = *tail_io;
  node_prev[slot] = 8192;
  node_next[slot] = head;
  if (head < 8192) node_prev[head] = slot;
  head = slot;
  if (tail == 8192) tail = slot;
  *head_io = head;
  *tail_io = tail;
}

static int32_t lru_get_or_load(int32_t id, const int32_t *restrict idx_keys, const size_t *restrict idx_rows,
                               const int32_t *restrict backing_rand, int32_t *restrict ht_key, size_t *restrict ht_node,
                               int32_t *restrict node_key, int32_t *restrict node_val, size_t *restrict node_prev,
                               size_t *restrict node_next, size_t *restrict head_io, size_t *restrict tail_io,
                               size_t *restrict used_io, bool *restrict hit_out) {
  size_t hit = lru_ht_find(id, ht_key, ht_node);
  if (hit < 8192) {
    lru_move_to_front(hit, node_prev, node_next, head_io, tail_io);
    *hit_out = true;
    return node_val[hit];
  }
  int32_t val = db_lookup_backing(id, idx_keys, idx_rows, backing_rand);
  if (*used_io < 8192) {
    size_t slot = (*used_io)++;
    node_key[slot] = id;
    node_val[slot] = val;
    lru_push_front_new(slot, node_prev, node_next, head_io, tail_io);
    lru_ht_insert(id, slot, ht_key, ht_node);
    *hit_out = false;
    return val;
  }
  if (*tail_io < 8192) {
    size_t ev = *tail_io;
    int32_t old_key = node_key[ev];
    lru_ht_delete(old_key, ht_key, ht_node);
    node_key[ev] = id;
    node_val[ev] = val;
    lru_move_to_front(ev, node_prev, node_next, head_io, tail_io);
    lru_ht_insert(id, ev, ht_key, ht_node);
  }
  *hit_out = false;
  return val;
}

static size_t parse_tfb_clamp_count(const uint8_t *buf, size_t v0, size_t v1) {
  if (v0 == v1) return 1;
  size_t i = v0;
  if (buf[i] == '-') return 1;
  size_t val = 0;
  while (i < v1) {
    uint8_t c = buf[i];
    if (c < '0' || c > '9') return 1;
    size_t d = (size_t)(c - '0');
    if (val < 10000) val = val * 10 + d;
    i++;
  }
  if (val < 1) return 1;
  if (val > 500) return 500;
  return val;
}

static size_t parse_count_param(const uint8_t *buf, size_t q0, size_t q1) {
  size_t cur = q0;
  while (cur < q1) {
    size_t amp = find_byte(buf, cur, q1, '&');
    size_t eq = find_byte(buf, cur, amp, '=');
    if (eq < amp && eq_bytes(buf, cur, eq, "count", 5)) {
      return parse_tfb_clamp_count(buf, eq + 1, amp);
    }
    cur = (amp < q1) ? amp + 1 : q1;
  }
  return 1;
}

static bool parse_http_cached_req(const uint8_t *restrict buf, size_t n, size_t *restrict out_count) {
  if (n == 0) {
    *out_count = 1;
    return false;
  }
  size_t lf = find_lf(buf, 0, n);
  size_t line_end = (lf > 0 && buf[lf - 1] == '\r') ? lf - 1 : lf;
  size_t cur = (lf < n) ? lf + 1 : n;

  size_t sp1 = find_byte(buf, 0, line_end, ' ');
  bool is_get = eq_bytes(buf, 0, sp1, "GET", 3);

  size_t t0 = (sp1 < line_end) ? sp1 + 1 : line_end;
  size_t sp2 = find_byte(buf, t0, line_end, ' ');
  size_t qmark = find_byte(buf, t0, sp2, '?');
  bool is_cached = eq_bytes(buf, t0, qmark, "/cached-worlds", 14);

  size_t cnt = (qmark < sp2) ? parse_count_param(buf, qmark + 1, sp2) : 1;

  size_t v0 = (sp2 < line_end) ? sp2 + 1 : line_end;
  bool is_http11 = eq_bytes(buf, v0, line_end, "HTTP/1.1", 8);

  bool has_host = false;
  bool bad_hdr = false;
  bool done_hdrs = false;
  while (cur < n && !done_hdrs) {
    size_t hlf = find_lf(buf, cur, n);
    size_t hend = (hlf > cur && buf[hlf - 1] == '\r') ? hlf - 1 : hlf;
    size_t next_cur = (hlf < n) ? hlf + 1 : n;
    if (hend == cur) {
      done_hdrs = true;
      cur = next_cur;
    } else {
      size_t colon = find_byte(buf, cur, hend, ':');
      if (colon == hend || colon == cur) {
        bad_hdr = true;
      } else if (starts_with_ci(buf, cur, hend, "host:", 5)) {
        has_host = true;
      }
      cur = next_cur;
    }
  }
  *out_count = cnt;
  return is_get && is_cached && is_http11 && has_host && !bad_hdr && done_hdrs;
}

static size_t append_world_elem(int32_t id, int32_t rnum, size_t idx, uint8_t *body_buf, size_t out) {
  static const uint8_t k_first[] = "{\"id\":";
  static const uint8_t k_next[] = ",{\"id\":";
  static const uint8_t k_rn[] = ",\"randomNumber\":";
  if (idx > 0) {
    out = copy_slice(k_next, sizeof(k_next) - 1, body_buf, out);
  } else {
    out = copy_slice(k_first, sizeof(k_first) - 1, body_buf, out);
  }
  out = write_u32_dec(body_buf, out, (uint32_t)id);
  out = copy_slice(k_rn, sizeof(k_rn) - 1, body_buf, out);
  out = write_u32_dec(body_buf, out, (uint32_t)rnum);
  body_buf[out++] = '}';
  return out;
}

static size_t fetch_and_serialize_cached(size_t cnt, uint64_t *restrict rng_io, uint64_t *restrict hits_io,
                                         uint64_t *restrict misses_io, const int32_t *restrict idx_keys,
                                         const size_t *restrict idx_rows, const int32_t *restrict backing_rand,
                                         int32_t *restrict ht_key, size_t *restrict ht_node, int32_t *restrict node_key,
                                         int32_t *restrict node_val, size_t *restrict node_prev, size_t *restrict node_next,
                                         size_t *restrict head_io, size_t *restrict tail_io, size_t *restrict used_io,
                                         uint8_t *restrict body_buf) {
  uint64_t rng = *rng_io;
  uint64_t hits = *hits_io;
  uint64_t misses = *misses_io;
  body_buf[0] = '[';
  size_t out = 1;
  for (size_t j = 0; j < cnt; j++) {
    rng = splitmix64(rng);
    int32_t qid = (int32_t)((rng % 10000ULL) + 1ULL);
    bool is_hit = false;
    int32_t rnum = lru_get_or_load(qid, idx_keys, idx_rows, backing_rand, ht_key, ht_node,
                                   node_key, node_val, node_prev, node_next, head_io, tail_io,
                                   used_io, &is_hit);
    if (is_hit) hits++;
    else misses++;
    out = append_world_elem(qid, rnum, j, body_buf, out);
  }
  *rng_io = rng;
  *hits_io = hits;
  *misses_io = misses;
  body_buf[out++] = ']';
  return out;
}

static size_t write_http_json_response(const uint8_t *restrict date_buf, const uint8_t *restrict body,
                                       size_t body_len, uint8_t *restrict dst) {
  static const uint8_t head1[] = "HTTP/1.1 200 OK\r\nServer: godel\r\nContent-Type: application/json\r\nDate: ";
  static const uint8_t head2[] = "\r\nContent-Length: ";
  static const uint8_t crlfx2[] = "\r\n\r\n";
  size_t out = copy_slice(head1, sizeof(head1) - 1, dst, 0);
  out = copy_slice(date_buf, 29, dst, out);
  out = copy_slice(head2, sizeof(head2) - 1, dst, out);
  out = write_u32_dec(dst, out, (uint32_t)body_len);
  out = copy_slice(crlfx2, sizeof(crlfx2) - 1, dst, out);
  out = copy_slice(body, body_len, dst, out);
  return out;
}

static uint64_t hash_wire_stride(const uint8_t *buf, size_t n, uint64_t h) {
  size_t i = 0;
  while (i < n) {
    h = (h ^ (uint64_t)buf[i]) * 0x100000001b3ULL;
    if (n - i > 29) {
      i += 29;
    } else {
      i = n;
    }
  }
  if (n >= 4) {
    h = (h ^ (uint64_t)buf[n - 4]) * 0x100000001b3ULL;
    h = (h ^ (uint64_t)buf[n - 3]) * 0x100000001b3ULL;
    h = (h ^ (uint64_t)buf[n - 2]) * 0x100000001b3ULL;
    h = (h ^ (uint64_t)buf[n - 1]) * 0x100000001b3ULL;
  }
  return h;
}

typedef struct {
  uint8_t *data;
  size_t len;
  size_t cap;
} ByteBuf;

static void bb_append(ByteBuf *restrict b, const char *restrict s) {
  size_t n = strlen(s);
  if (b->len + n > b->cap) {
    size_t ncap = b->cap ? b->cap * 2 : 16384;
    while (ncap < b->len + n) ncap *= 2;
    b->data = (uint8_t *)realloc(b->data, ncap);
    b->cap = ncap;
  }
  memcpy(b->data + b->len, s, n);
  b->len += n;
}

int main(void) {
  const size_t n_rows = 10000;
  const size_t n_variants = 65;
  const size_t n_reqs = 15000;

  int32_t *backing_rand = (int32_t *)calloc(n_rows, sizeof(int32_t));
  int32_t *idx_keys = (int32_t *)calloc(16384, sizeof(int32_t));
  size_t *idx_rows = (size_t *)calloc(16384, sizeof(size_t));
  uint64_t init_rng = 0x74666230376c7275ULL;
  for (size_t row = 0; row < n_rows; row++) {
    init_rng = splitmix64(init_rng);
    int32_t id = (int32_t)(row + 1);
    int32_t rnum = (int32_t)((init_rng % 10000ULL) + 1ULL);
    backing_rand[row] = rnum;
    (void)db_index_insert(idx_keys, idx_rows, id, row);
  }

  int32_t *ht_key = (int32_t *)calloc(16384, sizeof(int32_t));
  size_t *ht_node = (size_t *)malloc(16384 * sizeof(size_t));
  int32_t *node_key = (int32_t *)calloc(8192, sizeof(int32_t));
  int32_t *node_val = (int32_t *)calloc(8192, sizeof(int32_t));
  size_t *node_prev = (size_t *)malloc(8192 * sizeof(size_t));
  size_t *node_next = (size_t *)malloc(8192 * sizeof(size_t));
  for (size_t i = 0; i < 16384; i++) ht_node[i] = 8192;
  for (size_t i = 0; i < 8192; i++) {
    node_prev[i] = 8192;
    node_next[i] = 8192;
  }
  size_t head = 8192, tail = 8192, used = 0;
  for (size_t w = 0; w < 4096; w++) {
    bool dummy = false;
    (void)lru_get_or_load((int32_t)(w + 1), idx_keys, idx_rows, backing_rand, ht_key, ht_node,
                          node_key, node_val, node_prev, node_next, &head, &tail, &used, &dummy);
  }

  ByteBuf req_pool = {0};
  size_t req_offs[66];
  for (size_t v = 0; v < n_variants; v++) {
    req_offs[v] = req_pool.len;
    if (v == 62) {
      bb_append(&req_pool, "GET /cached-worlds?count=0 HTTP/1.1\r\nHost: tfb-server\r\nAccept: application/json\r\n\r\n");
    } else if (v == 63) {
      bb_append(&req_pool, "GET /cached-worlds?count=invalid HTTP/1.1\r\nHost: tfb-server\r\nAccept: application/json\r\n\r\n");
    } else if (v == 64) {
      bb_append(&req_pool, "GET /cached-worlds?count=999 HTTP/1.1\r\nHost: tfb-server\r\nAccept: application/json\r\n\r\n");
    } else {
      bb_append(&req_pool, "GET /cached-worlds?count=100 HTTP/1.1\r\nHost: tfb-server\r\nAccept: application/json\r\nConnection: keep-alive\r\n\r\n");
    }
  }
  req_offs[n_variants] = req_pool.len;

  uint8_t date_buf[29];
  memcpy(date_buf, "Sun, 29 Nov 2026 19:38:00 GMT", 29);
  uint8_t *body_buf = (uint8_t *)calloc(24576, 1);
  uint8_t *resp_buf = (uint8_t *)calloc(32768, 1);

  uint64_t t0 = clock_ns();
  uint64_t rng = 0x6a09e667f3bcc908ULL;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t total_rows = 0;
  uint64_t total_bytes = 0;

  for (size_t i = 0; i < n_reqs; i++) {
    if ((i & 63) == 0) {
      size_t sec = (70680 + (i >> 6)) % 86400;
      update_date_hms(date_buf, sec);
    }
    size_t v = ((i & 1023) == 512) ? 64 : (i & 63);
    size_t r0 = req_offs[v];
    size_t r1 = req_offs[v + 1];
    size_t cnt = 1;
    if (parse_http_cached_req(req_pool.data + r0, r1 - r0, &cnt)) {
      size_t blen = fetch_and_serialize_cached(cnt, &rng, &hits, &misses, idx_keys, idx_rows,
                                               backing_rand, ht_key, ht_node, node_key, node_val,
                                               node_prev, node_next, &head, &tail, &used, body_buf);
      size_t wlen = write_http_json_response(date_buf, body_buf, blen, resp_buf);
      total_rows += (uint64_t)cnt;
      total_bytes += (uint64_t)wlen;
      checksum = hash_wire_stride(resp_buf, wlen, checksum);
      checksum = (checksum ^ ((uint64_t)wlen * 0x9e3779b97f4a7c15ULL)) * 0x100000001b3ULL;
    }
  }

  checksum = checksum ^ (hits * 0x9e3779b97f4a7c15ULL) ^ (misses * 0xbf58476d1ce4e5b9ULL) ^
             (total_rows * 0x94d049bb133111ebULL) ^ (total_bytes * 0x517cc1b727220a95ULL);
  uint64_t t1 = clock_ns();

  printf("RESULT b0011_tfb_cached_worlds checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(resp_buf);
  free(body_buf);
  free(req_pool.data);
  free(node_next);
  free(node_prev);
  free(node_val);
  free(node_key);
  free(ht_node);
  free(ht_key);
  free(idx_rows);
  free(idx_keys);
  free(backing_rand);
  return 0;
}
