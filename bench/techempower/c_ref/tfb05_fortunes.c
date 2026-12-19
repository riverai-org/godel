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

static bool msg_gt(const uint8_t *pool, size_t a0, size_t al, size_t b0, size_t bl) {
  size_t m = (al < bl) ? al : bl;
  for (size_t i = 0; i < m; i++) {
    uint8_t ca = pool[a0 + i];
    uint8_t cb = pool[b0 + i];
    if (ca != cb) return ca > cb;
  }
  return al > bl;
}

static void sort_fortunes_13(const uint8_t *restrict pool, int32_t *restrict w_id, size_t *restrict w_off, size_t *restrict w_len) {
  for (size_t i = 1; i < 13; i++) {
    int32_t ki = w_id[i];
    size_t ko = w_off[i];
    size_t kl = w_len[i];
    size_t j = i;
    while (j > 0 && msg_gt(pool, w_off[j - 1], w_len[j - 1], ko, kl)) {
      w_id[j] = w_id[j - 1];
      w_off[j] = w_off[j - 1];
      w_len[j] = w_len[j - 1];
      j--;
    }
    w_id[j] = ki;
    w_off[j] = ko;
    w_len[j] = kl;
  }
}

static inline size_t write_html_byte(uint8_t c, uint8_t *dst, size_t out) {
  if (c == '&') {
    dst[out] = '&'; dst[out + 1] = 'a'; dst[out + 2] = 'm'; dst[out + 3] = 'p'; dst[out + 4] = ';';
    return out + 5;
  }
  if (c == '<') {
    dst[out] = '&'; dst[out + 1] = 'l'; dst[out + 2] = 't'; dst[out + 3] = ';';
    return out + 4;
  }
  if (c == '>') {
    dst[out] = '&'; dst[out + 1] = 'g'; dst[out + 2] = 't'; dst[out + 3] = ';';
    return out + 4;
  }
  if (c == '"') {
    dst[out] = '&'; dst[out + 1] = 'q'; dst[out + 2] = 'u'; dst[out + 3] = 'o'; dst[out + 4] = 't'; dst[out + 5] = ';';
    return out + 6;
  }
  if (c == '\'') {
    dst[out] = '&'; dst[out + 1] = '#'; dst[out + 2] = 'x'; dst[out + 3] = '2'; dst[out + 4] = '7'; dst[out + 5] = ';';
    return out + 6;
  }
  dst[out] = c;
  return out + 1;
}

static size_t write_html_escaped(const uint8_t *restrict pool, size_t off, size_t len, uint8_t *restrict dst, size_t out) {
  for (size_t k = 0; k < len; k++) {
    out = write_html_byte(pool[off + k], dst, out);
  }
  return out;
}

static size_t render_fortunes_html(const uint8_t *restrict pool, const int32_t *restrict w_id,
                                   const size_t *restrict w_off, const size_t *restrict w_len, uint8_t *restrict body_buf) {
  static const uint8_t html_head[] =
      "<!DOCTYPE html><html><head><title>Fortunes</title></head><body><table><tr><th>id</th><th>message</th></tr>";
  static const uint8_t html_tail[] = "</table></body></html>";
  static const uint8_t tr_open[] = "<tr><td>";
  static const uint8_t td_mid[] = "</td><td>";
  static const uint8_t tr_close[] = "</td></tr>";
  size_t out = copy_slice(html_head, sizeof(html_head) - 1, body_buf, 0);
  for (size_t r = 0; r < 13; r++) {
    out = copy_slice(tr_open, sizeof(tr_open) - 1, body_buf, out);
    out = write_u32_dec(body_buf, out, (uint32_t)w_id[r]);
    out = copy_slice(td_mid, sizeof(td_mid) - 1, body_buf, out);
    out = write_html_escaped(pool, w_off[r], w_len[r], body_buf, out);
    out = copy_slice(tr_close, sizeof(tr_close) - 1, body_buf, out);
  }
  out = copy_slice(html_tail, sizeof(html_tail) - 1, body_buf, out);
  return out;
}

static bool parse_http_fortunes_req(const uint8_t *buf, size_t n) {
  if (n == 0) return false;
  size_t lf = find_lf(buf, 0, n);
  size_t line_end = (lf > 0 && buf[lf - 1] == '\r') ? lf - 1 : lf;
  size_t cur = (lf < n) ? lf + 1 : n;

  size_t sp1 = find_byte(buf, 0, line_end, ' ');
  bool is_get = eq_bytes(buf, 0, sp1, "GET", 3);

  size_t t0 = (sp1 < line_end) ? sp1 + 1 : line_end;
  size_t sp2 = find_byte(buf, t0, line_end, ' ');
  bool is_fortunes = eq_bytes(buf, t0, sp2, "/fortunes", 9);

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
  return is_get && is_fortunes && is_http11 && has_host && !bad_hdr && done_hdrs;
}

static size_t write_http_html_response(const uint8_t *restrict date_buf, const uint8_t *restrict body,
                                       size_t body_len, uint8_t *restrict dst) {
  static const uint8_t head1[] =
      "HTTP/1.1 200 OK\r\nServer: godel\r\nContent-Type: text/html; charset=utf-8\r\nDate: ";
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
    if (n - i > 19) {
      i += 19;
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

static void add_fortune(ByteBuf *restrict pool, int32_t *restrict ids, size_t *restrict offs, size_t *restrict lens,
                        size_t idx, int32_t id, const char *restrict msg) {
  size_t start = pool->len;
  bb_append(pool, msg);
  ids[idx] = id;
  offs[idx] = start;
  lens[idx] = pool->len - start;
}

int main(void) {
  const size_t n_variants = 8;
  const size_t n_reqs = 60000;

  ByteBuf msg_pool = {0};
  int32_t db_id[13];
  size_t db_off[13];
  size_t db_len[13];

  add_fortune(&msg_pool, db_id, db_off, db_len, 0, 1, "fortune: No such file or directory");
  add_fortune(&msg_pool, db_id, db_off, db_len, 1, 2, "A computer scientist is someone who fixes things that aren't broken.");
  add_fortune(&msg_pool, db_id, db_off, db_len, 2, 3, "After enough decimal places, nobody gives a damn.");
  add_fortune(&msg_pool, db_id, db_off, db_len, 3, 4, "A bad random number generator: 1, 1, 1, 1, 1, 4.33e+67, 1, 1, 1");
  add_fortune(&msg_pool, db_id, db_off, db_len, 4, 5, "A computer program does what you tell it to do, not what you want it to do.");
  add_fortune(&msg_pool, db_id, db_off, db_len, 5, 6, "Emacs is a nice operating system, but I prefer to have a text editor.");
  add_fortune(&msg_pool, db_id, db_off, db_len, 6, 7, "Computers make very fast, very accurate mistakes.");
  add_fortune(&msg_pool, db_id, db_off, db_len, 7, 8, "<script>alert(\"This should not be displayed in a browser alert box.\");</script>");
  add_fortune(&msg_pool, db_id, db_off, db_len, 8, 9, "フレームワークのベンチマーク");
  add_fortune(&msg_pool, db_id, db_off, db_len, 9, 10, "Any program that runs right is obsolete.");
  add_fortune(&msg_pool, db_id, db_off, db_len, 10, 11, "A list is only as strong as its weakest link. & Donald Knuth");
  add_fortune(&msg_pool, db_id, db_off, db_len, 11, 12, "Feature: A bug with seniority.");
  add_fortune(&msg_pool, db_id, db_off, db_len, 12, 0, "Additional fortune added at request time.");

  ByteBuf req_pool = {0};
  size_t req_offs[9];
  for (size_t v = 0; v < n_variants; v++) {
    req_offs[v] = req_pool.len;
    bb_append(&req_pool, "GET /fortunes HTTP/1.1\r\nHost: tfb-server\r\n");
    if ((v & 1) == 0) {
      bb_append(&req_pool, "Accept: text/html,application/xhtml+xml;q=0.9,*/*;q=0.8\r\nConnection: keep-alive\r\n\r\n");
    } else {
      bb_append(&req_pool, "User-Agent: wrk/4.2.0-tfb\r\nAccept: text/html\r\nConnection: keep-alive\r\n\r\n");
    }
  }
  req_offs[n_variants] = req_pool.len;

  uint8_t date_buf[29];
  memcpy(date_buf, "Sun, 29 Nov 2026 19:38:00 GMT", 29);
  int32_t w_id[13];
  size_t w_off[13];
  size_t w_len[13];
  uint8_t *body_buf = (uint8_t *)calloc(4096, 1);
  uint8_t *resp_buf = (uint8_t *)calloc(4096, 1);

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t total_ok = 0;
  uint64_t total_bytes = 0;

  for (size_t i = 0; i < n_reqs; i++) {
    if ((i & 127) == 0) {
      size_t sec = (70680 + (i >> 7)) % 86400;
      update_date_hms(date_buf, sec);
    }
    size_t v = i & 7;
    size_t r0 = req_offs[v];
    size_t r1 = req_offs[v + 1];
    if (parse_http_fortunes_req(req_pool.data + r0, r1 - r0)) {
      for (size_t r = 0; r < 13; r++) {
        w_id[r] = db_id[r];
        w_off[r] = db_off[r];
        w_len[r] = db_len[r];
      }
      sort_fortunes_13(msg_pool.data, w_id, w_off, w_len);
      size_t blen = render_fortunes_html(msg_pool.data, w_id, w_off, w_len, body_buf);
      size_t wlen = write_http_html_response(date_buf, body_buf, blen, resp_buf);
      total_ok++;
      total_bytes += (uint64_t)wlen;
      checksum = hash_wire_stride(resp_buf, wlen, checksum);
      checksum = (checksum ^ ((uint64_t)wlen * 0x9e3779b97f4a7c15ULL)) * 0x100000001b3ULL;
    }
  }

  checksum = checksum ^ (total_ok * 0xbf58476d1ce4e5b9ULL) ^ (total_bytes * 0x94d049bb133111ebULL);
  uint64_t t1 = clock_ns();

  printf("RESULT tfb05_fortunes checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(resp_buf);
  free(body_buf);
  free(req_pool.data);
  free(msg_pool.data);
  return 0;
}
