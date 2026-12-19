#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MSG_COUNT = 36000, REPEATS = 4 };
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline void push_lit(uint8_t *restrict buf, size_t *pos, const char *s) {
  while (*s) buf[(*pos)++] = (uint8_t)(*s++);
}

static inline void push_u64_dec(uint8_t *restrict buf, size_t *pos, uint64_t v) {
  if (v == 0) {
    buf[(*pos)++] = '0';
    return;
  }
  uint8_t tmp[24];
  size_t k = 0;
  while (v > 0) {
    tmp[k++] = (uint8_t)('0' + (v % 10ULL));
    v /= 10ULL;
  }
  while (k > 0) buf[(*pos)++] = tmp[--k];
}

static size_t build_fix_stream(uint8_t *restrict out, size_t n_msgs) {
  size_t pos = 0;
  uint8_t body[256];
  uint64_t rng = 0x803f144400000001ULL;
  for (size_t seq = 0; seq < n_msgs; seq++) {
    rng = splitmix64(rng);
    size_t bpos = 0;
    uint64_t mkind = rng & 3ULL;
    push_lit(body, &bpos, "35=");
    body[bpos++] = (mkind == 0) ? 68 : (mkind == 1) ? 56 : (mkind == 2) ? 70 : 71;
    body[bpos++] = 1;
    push_lit(body, &bpos, "49=ALPHA");
    body[bpos++] = 1;
    push_lit(body, &bpos, "56=EXCH");
    body[bpos++] = 1;
    push_lit(body, &bpos, "34=");
    push_u64_dec(body, &bpos, (uint64_t)(seq + 1));
    body[bpos++] = 1;
    push_lit(body, &bpos, "11=ORD");
    push_u64_dec(body, &bpos, (uint64_t)(seq + 100000));
    body[bpos++] = 1;
    push_lit(body, &bpos, "55=SYM");
    body[bpos++] = (uint8_t)(48 + ((rng >> 4) & 7ULL));
    body[bpos++] = 1;
    push_lit(body, &bpos, "54=");
    body[bpos++] = (((rng >> 8) & 1ULL) == 0) ? 49 : 50;
    body[bpos++] = 1;
    uint64_t qty = ((rng >> 10) & 1023ULL) + 1ULL;
    push_lit(body, &bpos, "38=");
    push_u64_dec(body, &bpos, qty);
    body[bpos++] = 1;
    uint64_t px_int = 50ULL + ((rng >> 20) & 511ULL);
    uint64_t px_frac = (rng >> 30) & 9999ULL;
    push_lit(body, &bpos, "44=");
    push_u64_dec(body, &bpos, px_int);
    body[bpos++] = 46;
    body[bpos++] = (uint8_t)(48 + ((px_frac / 1000ULL) % 10ULL));
    body[bpos++] = (uint8_t)(48 + ((px_frac / 100ULL) % 10ULL));
    body[bpos++] = (uint8_t)(48 + ((px_frac / 10ULL) % 10ULL));
    body[bpos++] = (uint8_t)(48 + (px_frac % 10ULL));
    body[bpos++] = 1;
    push_lit(body, &bpos, "40=");
    body[bpos++] = (((rng >> 42) & 3ULL) == 0) ? 49 : 50;
    body[bpos++] = 1;
    push_lit(body, &bpos, "59=");
    body[bpos++] = (uint8_t)(48 + ((rng >> 44) & 3ULL));
    body[bpos++] = 1;

    size_t msg_start = pos;
    push_lit(out, &pos, "8=FIX.4.4");
    out[pos++] = 1;
    push_lit(out, &pos, "9=");
    push_u64_dec(out, &pos, (uint64_t)bpos);
    out[pos++] = 1;
    memcpy(out + pos, body, bpos);
    pos += bpos;

    uint64_t csum = 0;
    for (size_t k = msg_start; k < pos; k++) csum += (uint64_t)out[k];
    if ((seq & 63) == 63) csum += 7ULL;
    uint64_t cc = csum & 255ULL;
    push_lit(out, &pos, "10=");
    out[pos++] = (uint8_t)(48 + ((cc / 100ULL) % 10ULL));
    out[pos++] = (uint8_t)(48 + ((cc / 10ULL) % 10ULL));
    out[pos++] = (uint8_t)(48 + (cc % 10ULL));
    out[pos++] = 1;
  }
  return pos;
}

typedef struct {
  uint64_t valid_msgs;
  uint64_t bad_checksum;
  uint64_t bad_length;
  uint64_t buy_notional_e4;
  uint64_t sell_notional_e4;
  uint64_t sym_xor;
} FixStats;

static FixStats scan_fix_stream(const uint8_t *restrict data, size_t n) {
  FixStats st = {0, 0, 0, 0, 0, FNV_OFFSET};
  size_t pos = 0;
  while (pos < n) {
    uint64_t sum_bytes = 0;
    size_t body_len_decl = 0;
    size_t body_start = pos;
    size_t body_end = pos;
    uint8_t msg_type = 0;
    uint8_t side = 0;
    uint64_t sym_id = 0;
    uint64_t qty = 0;
    uint64_t px_e4 = 0;
    uint64_t seq_num = 0;
    uint64_t decl_csum = 999;
    bool found_end = false;
    while (pos < n && !found_end) {
      size_t field_start = pos;
      uint64_t tag = 0;
      while (pos < n && data[pos] != 61 && data[pos] != 1) {
        uint8_t ch = data[pos];
        if (ch >= 48 && ch <= 57) tag = tag * 10ULL + (uint64_t)(ch - 48);
        pos++;
      }
      if (pos >= n || data[pos] != 61) {
        if (pos < n) pos++;
        break;
      }
      pos++;
      size_t val_start = pos;
      while (pos < n && data[pos] != 1) pos++;
      size_t val_end = pos;
      if (pos < n) pos++;
      if (tag == 10) {
        body_end = field_start;
        uint64_t v = 0;
        for (size_t k = val_start; k < val_end; k++) {
          uint8_t ch = data[k];
          if (ch >= 48 && ch <= 57) v = v * 10ULL + (uint64_t)(ch - 48);
        }
        decl_csum = v;
        found_end = true;
      } else {
        for (size_t k = field_start; k < pos; k++) sum_bytes += (uint64_t)data[k];
        if (tag == 9) {
          size_t v = 0;
          for (size_t k = val_start; k < val_end; k++) {
            uint8_t ch = data[k];
            if (ch >= 48 && ch <= 57) v = v * 10 + (size_t)(ch - 48);
          }
          body_len_decl = v;
          body_start = pos;
        } else if (tag == 35 && val_start < val_end) {
          msg_type = data[val_start];
        } else if (tag == 54 && val_start < val_end) {
          side = data[val_start];
        } else if (tag == 55 && val_end > val_start) {
          sym_id = (uint64_t)data[val_end - 1];
        } else if (tag == 34) {
          uint64_t v = 0;
          for (size_t k = val_start; k < val_end; k++) {
            uint8_t ch = data[k];
            if (ch >= 48 && ch <= 57) v = v * 10ULL + (uint64_t)(ch - 48);
          }
          seq_num = v;
        } else if (tag == 38) {
          uint64_t v = 0;
          for (size_t k = val_start; k < val_end; k++) {
            uint8_t ch = data[k];
            if (ch >= 48 && ch <= 57) v = v * 10ULL + (uint64_t)(ch - 48);
          }
          qty = v;
        } else if (tag == 44) {
          uint64_t whole = 0, frac = 0, scale = 1000;
          bool seen_dot = false;
          for (size_t k = val_start; k < val_end; k++) {
            uint8_t ch = data[k];
            if (ch == 46) {
              seen_dot = true;
            } else if (ch >= 48 && ch <= 57) {
              uint64_t d = (uint64_t)(ch - 48);
              if (!seen_dot) whole = whole * 10ULL + d;
              else if (scale > 0) {
                frac += d * scale;
                scale /= 10ULL;
              }
            }
          }
          px_e4 = whole * 10000ULL + frac;
        }
      }
    }
    if (found_end) {
      size_t actual_len = (body_end >= body_start) ? (body_end - body_start) : 0;
      if (actual_len != body_len_decl) {
        st.bad_length++;
      } else if ((sum_bytes & 255ULL) != decl_csum) {
        st.bad_checksum++;
      } else {
        st.valid_msgs++;
        uint64_t notional = qty * px_e4;
        if (side == 49) st.buy_notional_e4 += notional;
        else st.sell_notional_e4 += notional;
        st.sym_xor = fnv_u64(st.sym_xor, (seq_num << 12) ^ (((uint64_t)msg_type) << 4) ^ sym_id);
      }
    }
  }
  return st;
}

int main(void) {
  uint8_t *stream = (uint8_t *)malloc(MSG_COUNT * 160);
  size_t len = build_fix_stream(stream, MSG_COUNT);
  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t r = 0; r < REPEATS; r++) {
    FixStats st = scan_fix_stream(stream, len);
    h = fnv_u64(h, st.valid_msgs);
    h = fnv_u64(h, st.bad_checksum);
    h = fnv_u64(h, st.bad_length);
    h = fnv_u64(h, st.buy_notional_e4);
    h = fnv_u64(h, st.sell_notional_e4);
    h = fnv_u64(h, st.sym_xor);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0402_fix_order_parser checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(stream);
  return 0;
}
