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

static size_t parse_one_http_plaintext(const uint8_t *restrict buf, size_t pos0, size_t n, bool *restrict ok_out) {
  size_t lf = find_lf(buf, pos0, n);
  size_t line_end = (lf > pos0 && buf[lf - 1] == '\r') ? lf - 1 : lf;
  size_t cur = (lf < n) ? lf + 1 : n;

  size_t sp1 = find_byte(buf, pos0, line_end, ' ');
  bool is_get = eq_bytes(buf, pos0, sp1, "GET", 3);

  size_t t0 = (sp1 < line_end) ? sp1 + 1 : line_end;
  size_t sp2 = find_byte(buf, t0, line_end, ' ');
  bool is_plaintext = eq_bytes(buf, t0, sp2, "/plaintext", 10);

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
      } else if (starts_with_ci(buf, cur, hend, "connection:", 11)) {
        (void)colon;
      }
      cur = next_cur;
    }
  }

  *ok_out = is_get && is_plaintext && is_http11 && has_host && !bad_hdr && done_hdrs;
  return cur;
}

static size_t write_plaintext_response(const uint8_t *restrict date_buf, uint8_t *restrict dst, size_t out0) {
  static const uint8_t head1[] = "HTTP/1.1 200 OK\r\nServer: godel\r\nContent-Type: text/plain\r\nDate: ";
  static const uint8_t head2[] = "\r\nContent-Length: 13\r\n\r\nHello, World!";
  size_t out = copy_slice(head1, sizeof(head1) - 1, dst, out0);
  out = copy_slice(date_buf, 29, dst, out);
  out = copy_slice(head2, sizeof(head2) - 1, dst, out);
  return out;
}

static void process_pipeline_batch(const uint8_t *restrict req_buf, size_t rlen,
                                   const uint8_t *restrict date_buf, uint8_t *restrict resp_buf,
                                   size_t rcap, size_t *restrict out_len, size_t *restrict ok_count) {
  size_t pos = 0;
  size_t out = 0;
  size_t count = 0;
  while (pos < rlen) {
    bool ok = false;
    size_t next_pos = parse_one_http_plaintext(req_buf, pos, rlen, &ok);
    if (ok && out + 148 <= rcap) {
      out = write_plaintext_response(date_buf, resp_buf, out);
      count++;
    }
    pos = next_pos;
  }
  *out_len = out;
  *ok_count = count;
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
    size_t ncap = b->cap ? b->cap * 2 : 65536;
    while (ncap < b->len + n) ncap *= 2;
    b->data = (uint8_t *)realloc(b->data, ncap);
    b->cap = ncap;
  }
  memcpy(b->data + b->len, s, n);
  b->len += n;
}

int main(void) {
  const size_t n_variants = 16;
  const size_t pipe_depth = 16;
  const size_t n_batches = 50000;

  ByteBuf req_pool = {0};
  size_t req_offs[17];
  for (size_t v = 0; v < n_variants; v++) {
    req_offs[v] = req_pool.len;
    for (size_t p = 0; p < pipe_depth; p++) {
      bb_append(&req_pool, "GET /plaintext HTTP/1.1\r\nHost: tfb-server\r\n");
      if (((v + p) & 3) == 0) {
        bb_append(&req_pool, "User-Agent: wrk/4.2.0-tfb\r\nAccept: text/plain,text/html;q=0.9,*/*;q=0.8\r\nConnection: keep-alive\r\n\r\n");
      } else if (((v + p) & 3) == 1) {
        bb_append(&req_pool, "Accept: text/plain\r\nConnection: keep-alive\r\n\r\n");
      } else if (((v + p) & 3) == 2) {
        bb_append(&req_pool, "User-Agent: tfb-pipeline-client\r\nAccept: */*\r\n\r\n");
      } else {
        bb_append(&req_pool, "Accept: text/plain; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n");
      }
    }
  }
  req_offs[n_variants] = req_pool.len;

  uint8_t date_buf[29];
  memcpy(date_buf, "Sun, 29 Nov 2026 19:38:00 GMT", 29);
  uint8_t *resp_buf = (uint8_t *)calloc(4096, 1);

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t total_reqs = 0;
  uint64_t total_bytes = 0;

  for (size_t b = 0; b < n_batches; b++) {
    size_t sec = (70680 + b) % 86400;
    update_date_hms(date_buf, sec);
    size_t v = b & 15;
    size_t r0 = req_offs[v];
    size_t r1 = req_offs[v + 1];
    size_t wlen = 0, ok_cnt = 0;
    process_pipeline_batch(req_pool.data + r0, r1 - r0, date_buf, resp_buf, 4096, &wlen, &ok_cnt);
    total_reqs += (uint64_t)ok_cnt;
    total_bytes += (uint64_t)wlen;
    checksum = hash_wire_stride(resp_buf, wlen, checksum);
    checksum = (checksum ^ ((uint64_t)wlen * 0x9e3779b97f4a7c15ULL)) * 0x100000001b3ULL;
  }

  checksum = checksum ^ (total_reqs * 0xbf58476d1ce4e5b9ULL) ^ (total_bytes * 0x94d049bb133111ebULL);
  uint64_t t1 = clock_ns();

  printf("RESULT b0008_tfb_plaintext checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(resp_buf);
  free(req_pool.data);
  return 0;
}
