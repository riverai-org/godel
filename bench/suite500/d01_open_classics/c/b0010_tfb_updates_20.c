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

static bool db_lookup_world(int32_t id, const int32_t *restrict idx_keys, const size_t *restrict idx_rows,
                            const int32_t *restrict world_rand, int32_t *restrict out_rnum) {
  size_t h = hash_world_id(id);
  for (size_t step = 0; step < 16384; step++) {
    size_t slot = (h + step) & 16383;
    int32_t cur = idx_keys[slot];
    if (cur == id) {
      size_t row = idx_rows[slot];
      if (row < 10000) {
        *out_rnum = world_rand[row];
        return true;
      }
      return false;
    }
    if (cur == 0) return false;
  }
  return false;
}

static bool db_update_world(int32_t id, int32_t new_val, const int32_t *restrict idx_keys,
                            const size_t *restrict idx_rows, int32_t *restrict world_rand) {
  size_t h = hash_world_id(id);
  for (size_t step = 0; step < 16384; step++) {
    size_t slot = (h + step) & 16383;
    int32_t cur = idx_keys[slot];
    if (cur == id) {
      size_t row = idx_rows[slot];
      if (row < 10000) {
        world_rand[row] = new_val;
        return true;
      }
      return false;
    }
    if (cur == 0) return false;
  }
  return false;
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

static size_t parse_queries_param(const uint8_t *buf, size_t q0, size_t q1) {
  size_t cur = q0;
  while (cur < q1) {
    size_t amp = find_byte(buf, cur, q1, '&');
    size_t eq = find_byte(buf, cur, amp, '=');
    if (eq < amp && eq_bytes(buf, cur, eq, "queries", 7)) {
      return parse_tfb_clamp_count(buf, eq + 1, amp);
    }
    cur = (amp < q1) ? amp + 1 : q1;
  }
  return 1;
}

static bool parse_http_updates_req(const uint8_t *restrict buf, size_t n, size_t *restrict out_count) {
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
  bool is_updates = eq_bytes(buf, t0, qmark, "/updates", 8);

  size_t qcount = (qmark < sp2) ? parse_queries_param(buf, qmark + 1, sp2) : 1;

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
  *out_count = qcount;
  return is_get && is_updates && is_http11 && has_host && !bad_hdr && done_hdrs;
}

static void sort_updates_by_id(size_t qcount, int32_t *restrict upd_id, int32_t *restrict upd_old, int32_t *restrict upd_new) {
  for (size_t i = 1; i < qcount; i++) {
    int32_t ki = upd_id[i];
    int32_t ko = upd_old[i];
    int32_t kn = upd_new[i];
    size_t j = i;
    while (j > 0 && upd_id[j - 1] > ki) {
      upd_id[j] = upd_id[j - 1];
      upd_old[j] = upd_old[j - 1];
      upd_new[j] = upd_new[j - 1];
      j--;
    }
    upd_id[j] = ki;
    upd_old[j] = ko;
    upd_new[j] = kn;
  }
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

static size_t execute_batch_update(size_t qcount, uint64_t tx_id, uint64_t *restrict rng_io,
                                   uint64_t *restrict wal_seq_io, const int32_t *restrict idx_keys,
                                   const size_t *restrict idx_rows, int32_t *restrict world_rand,
                                   int32_t *restrict upd_id, int32_t *restrict upd_old, int32_t *restrict upd_new,
                                   uint64_t *restrict wal_tx, int32_t *restrict wal_id, int32_t *restrict wal_new,
                                   uint8_t *restrict body_buf) {
  uint64_t rng = *rng_io;
  uint64_t wal_seq = *wal_seq_io;

  for (size_t j = 0; j < qcount; j++) {
    rng = splitmix64(rng);
    int32_t qid = (int32_t)((rng % 10000ULL) + 1ULL);
    int32_t cur_val = 1;
    bool found = db_lookup_world(qid, idx_keys, idx_rows, world_rand, &cur_val);
    int32_t old_v = found ? cur_val : 1;
    rng = splitmix64(rng);
    int32_t new_v = (int32_t)((rng % 10000ULL) + 1ULL);
    if (new_v == old_v) {
      new_v = (new_v < 10000) ? (new_v + 1) : 1;
    }
    upd_id[j] = qid;
    upd_old[j] = old_v;
    upd_new[j] = new_v;
  }

  sort_updates_by_id(qcount, upd_id, upd_old, upd_new);

  for (size_t j = 0; j < qcount; j++) {
    int32_t qid = upd_id[j];
    int32_t nv = upd_new[j];
    size_t wslot = (size_t)(wal_seq & 4095ULL);
    wal_tx[wslot] = tx_id;
    wal_id[wslot] = qid;
    wal_new[wslot] = nv;
    wal_seq++;
    (void)db_update_world(qid, nv, idx_keys, idx_rows, world_rand);
  }

  *rng_io = rng;
  *wal_seq_io = wal_seq;

  body_buf[0] = '[';
  size_t out = 1;
  for (size_t j = 0; j < qcount; j++) {
    out = append_world_elem(upd_id[j], upd_new[j], j, body_buf, out);
  }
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
    if (n - i > 17) {
      i += 17;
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
  const size_t n_reqs = 30000;

  int32_t *world_rand = (int32_t *)calloc(n_rows, sizeof(int32_t));
  int32_t *idx_keys = (int32_t *)calloc(16384, sizeof(int32_t));
  size_t *idx_rows = (size_t *)calloc(16384, sizeof(size_t));
  uint64_t init_rng = 0x7466623036757064ULL;
  for (size_t row = 0; row < n_rows; row++) {
    init_rng = splitmix64(init_rng);
    int32_t id = (int32_t)(row + 1);
    int32_t rnum = (int32_t)((init_rng % 10000ULL) + 1ULL);
    world_rand[row] = rnum;
    (void)db_index_insert(idx_keys, idx_rows, id, row);
  }

  ByteBuf req_pool = {0};
  size_t req_offs[66];
  for (size_t v = 0; v < n_variants; v++) {
    req_offs[v] = req_pool.len;
    if (v == 60) {
      bb_append(&req_pool, "GET /updates?queries=0 HTTP/1.1\r\nHost: tfb-server\r\nAccept: application/json\r\n\r\n");
    } else if (v == 61) {
      bb_append(&req_pool, "GET /updates?queries=-3 HTTP/1.1\r\nHost: tfb-server\r\nAccept: application/json\r\n\r\n");
    } else if (v == 62) {
      bb_append(&req_pool, "GET /updates?queries=bad HTTP/1.1\r\nHost: tfb-server\r\nAccept: application/json\r\n\r\n");
    } else if (v == 63) {
      bb_append(&req_pool, "GET /updates HTTP/1.1\r\nHost: tfb-server\r\nAccept: application/json\r\n\r\n");
    } else if (v == 64) {
      bb_append(&req_pool, "GET /updates?queries=750 HTTP/1.1\r\nHost: tfb-server\r\nAccept: application/json\r\n\r\n");
    } else {
      bb_append(&req_pool, "GET /updates?queries=20 HTTP/1.1\r\nHost: tfb-server\r\nAccept: application/json\r\nConnection: keep-alive\r\n\r\n");
    }
  }
  req_offs[n_variants] = req_pool.len;

  uint8_t date_buf[29];
  memcpy(date_buf, "Sun, 29 Nov 2026 19:38:00 GMT", 29);
  int32_t *upd_id = (int32_t *)calloc(500, sizeof(int32_t));
  int32_t *upd_old = (int32_t *)calloc(500, sizeof(int32_t));
  int32_t *upd_new = (int32_t *)calloc(500, sizeof(int32_t));
  uint64_t *wal_tx = (uint64_t *)calloc(4096, sizeof(uint64_t));
  int32_t *wal_id = (int32_t *)calloc(4096, sizeof(int32_t));
  int32_t *wal_new = (int32_t *)calloc(4096, sizeof(int32_t));
  uint8_t *body_buf = (uint8_t *)calloc(24576, 1);
  uint8_t *resp_buf = (uint8_t *)calloc(32768, 1);

  uint64_t t0 = clock_ns();
  uint64_t rng = 0xb7e151628aed2a6aULL;
  uint64_t wal_seq = 0;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t total_updates = 0;
  uint64_t total_bytes = 0;

  for (size_t i = 0; i < n_reqs; i++) {
    if ((i & 127) == 0) {
      size_t sec = (70680 + (i >> 7)) % 86400;
      update_date_hms(date_buf, sec);
    }
    size_t v = ((i & 1023) == 512) ? 64 : (i & 63);
    size_t r0 = req_offs[v];
    size_t r1 = req_offs[v + 1];
    size_t qcount = 1;
    if (parse_http_updates_req(req_pool.data + r0, r1 - r0, &qcount)) {
      size_t blen = execute_batch_update(qcount, (uint64_t)(i + 1), &rng, &wal_seq,
                                         idx_keys, idx_rows, world_rand,
                                         upd_id, upd_old, upd_new,
                                         wal_tx, wal_id, wal_new, body_buf);
      size_t wlen = write_http_json_response(date_buf, body_buf, blen, resp_buf);
      total_updates += (uint64_t)qcount;
      total_bytes += (uint64_t)wlen;
      checksum = hash_wire_stride(resp_buf, wlen, checksum);
      checksum = (checksum ^ ((uint64_t)wlen * 0x9e3779b97f4a7c15ULL)) * 0x100000001b3ULL;
    }
  }

  for (size_t k = 0; k < 64; k++) {
    size_t widx = (k * 151) % n_rows;
    checksum = (checksum ^ (uint64_t)(uint32_t)world_rand[widx]) * 0x100000001b3ULL;
    size_t wslot = k * 63;
    checksum = (checksum ^ wal_tx[wslot] ^ (uint64_t)(uint32_t)wal_id[wslot] ^
                ((uint64_t)(uint32_t)wal_new[wslot] << 16)) * 0x100000001b3ULL;
  }
  checksum = checksum ^ (total_updates * 0xbf58476d1ce4e5b9ULL) ^
             (total_bytes * 0x94d049bb133111ebULL) ^ (wal_seq * 0x9e3779b97f4a7c15ULL);
  uint64_t t1 = clock_ns();

  printf("RESULT b0010_tfb_updates_20 checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(resp_buf);
  free(body_buf);
  free(wal_new);
  free(wal_id);
  free(wal_tx);
  free(upd_new);
  free(upd_old);
  free(upd_id);
  free(req_pool.data);
  free(idx_rows);
  free(idx_keys);
  free(world_rand);
  return 0;
}
