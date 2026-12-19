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

static inline uint8_t hex_digit(uint8_t v) {
  return (v < 10) ? (uint8_t)('0' + v) : (uint8_t)('a' + (v - 10));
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

static size_t write_json_str(const uint8_t *restrict s, size_t slen, uint8_t *restrict dst, size_t out0) {
  dst[out0] = '"';
  size_t out = out0 + 1;
  for (size_t i = 0; i < slen; i++) {
    uint8_t c = s[i];
    if (c == '"') {
      dst[out] = '\\';
      dst[out + 1] = '"';
      out += 2;
    } else if (c == '\\') {
      dst[out] = '\\';
      dst[out + 1] = '\\';
      out += 2;
    } else if (c == '\n') {
      dst[out] = '\\';
      dst[out + 1] = 'n';
      out += 2;
    } else if (c == '\r') {
      dst[out] = '\\';
      dst[out + 1] = 'r';
      out += 2;
    } else if (c == '\t') {
      dst[out] = '\\';
      dst[out + 1] = 't';
      out += 2;
    } else if (c < 32) {
      dst[out] = '\\';
      dst[out + 1] = 'u';
      dst[out + 2] = '0';
      dst[out + 3] = '0';
      dst[out + 4] = hex_digit((uint8_t)((c >> 4) & 15));
      dst[out + 5] = hex_digit((uint8_t)(c & 15));
      out += 6;
    } else {
      dst[out] = c;
      out += 1;
    }
  }
  dst[out] = '"';
  return out + 1;
}

static bool parse_http_json_req(const uint8_t *buf, size_t n) {
  if (n == 0) return false;
  size_t lf = find_lf(buf, 0, n);
  size_t line_end = (lf > 0 && buf[lf - 1] == '\r') ? lf - 1 : lf;
  size_t cur = (lf < n) ? lf + 1 : n;

  size_t sp1 = find_byte(buf, 0, line_end, ' ');
  bool is_get = eq_bytes(buf, 0, sp1, "GET", 3);

  size_t t0 = (sp1 < line_end) ? sp1 + 1 : line_end;
  size_t sp2 = find_byte(buf, t0, line_end, ' ');
  bool is_json = eq_bytes(buf, t0, sp2, "/json", 5);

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

  return is_get && is_json && is_http11 && has_host && !bad_hdr && done_hdrs;
}

static size_t serialize_json_body(const uint8_t *restrict msg, size_t mlen, uint32_t req_id,
                                  const uint8_t *restrict status, size_t slen, uint8_t *restrict body_buf) {
  static const uint8_t k_msg[] = "{\"message\":";
  static const uint8_t k_req[] = ",\"req\":";
  static const uint8_t k_st[] = ",\"status\":";
  size_t out = copy_slice(k_msg, sizeof(k_msg) - 1, body_buf, 0);
  out = write_json_str(msg, mlen, body_buf, out);
  out = copy_slice(k_req, sizeof(k_req) - 1, body_buf, out);
  out = write_u32_dec(body_buf, out, req_id);
  out = copy_slice(k_st, sizeof(k_st) - 1, body_buf, out);
  out = write_json_str(status, slen, body_buf, out);
  body_buf[out] = '}';
  return out + 1;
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
    if (n - i > 13) {
      i += 13;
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
  const size_t n_variants = 8;
  const size_t n_reqs = 400000;

  ByteBuf req_pool = {0};
  size_t req_offs[9];
  for (size_t v = 0; v < n_variants; v++) {
    req_offs[v] = req_pool.len;
    bb_append(&req_pool, "GET /json HTTP/1.1\r\nHost: tfb-server\r\n");
    if ((v & 3) == 0) {
      bb_append(&req_pool, "Accept: application/json\r\nUser-Agent: wrk/4.2.0\r\nConnection: keep-alive\r\n\r\n");
    } else if ((v & 3) == 1) {
      bb_append(&req_pool, "Accept: application/json, */*;q=0.8\r\nConnection: keep-alive\r\n\r\n");
    } else if ((v & 3) == 2) {
      bb_append(&req_pool, "User-Agent: tfb-json-bench\r\nAccept: application/json\r\n\r\n");
    } else {
      bb_append(&req_pool, "Accept: */*\r\nCache-Control: max-age=0\r\nConnection: keep-alive\r\n\r\n");
    }
  }
  req_offs[n_variants] = req_pool.len;

  static const uint8_t msg_plain[] = "Hello, World!";
  static const uint8_t msg_quoted[] = "Hello, \"World\"! \\ tfb";
  static const uint8_t st_ok[] = "ok";
  static const uint8_t st_ready[] = "ready";

  uint8_t date_buf[29];
  memcpy(date_buf, "Sun, 29 Nov 2026 19:38:00 GMT", 29);
  uint8_t *body_buf = (uint8_t *)calloc(512, 1);
  uint8_t *resp_buf = (uint8_t *)calloc(1024, 1);

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t total_ok = 0;
  uint64_t total_bytes = 0;

  for (size_t i = 0; i < n_reqs; i++) {
    if ((i & 255) == 0) {
      size_t sec = (70680 + (i >> 8)) % 86400;
      update_date_hms(date_buf, sec);
    }
    size_t v = i & 7;
    size_t r0 = req_offs[v];
    size_t r1 = req_offs[v + 1];
    if (parse_http_json_req(req_pool.data + r0, r1 - r0)) {
      const uint8_t *msg = ((i & 15) == 15) ? msg_quoted : msg_plain;
      size_t mlen = ((i & 15) == 15) ? (sizeof(msg_quoted) - 1) : (sizeof(msg_plain) - 1);
      const uint8_t *st = ((i & 7) == 0) ? st_ready : st_ok;
      size_t slen = ((i & 7) == 0) ? (sizeof(st_ready) - 1) : (sizeof(st_ok) - 1);
      size_t blen = serialize_json_body(msg, mlen, (uint32_t)(i + 1), st, slen, body_buf);
      size_t wlen = write_http_json_response(date_buf, body_buf, blen, resp_buf);
      total_ok++;
      total_bytes += (uint64_t)wlen;
      checksum = hash_wire_stride(resp_buf, wlen, checksum);
      checksum = (checksum ^ ((uint64_t)wlen * 0x9e3779b97f4a7c15ULL)) * 0x100000001b3ULL;
    }
  }

  checksum = checksum ^ (total_ok * 0xbf58476d1ce4e5b9ULL) ^ (total_bytes * 0x94d049bb133111ebULL);
  uint64_t t1 = clock_ns();

  printf("RESULT tfb02_json checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(resp_buf);
  free(body_buf);
  free(req_pool.data);
  return 0;
}
