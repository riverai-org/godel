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

static inline void push_utf8_cp(ByteBuf *restrict out, uint32_t cp) {
  buf_reserve(out, 3);
  if (cp < 0x80) out->data[out->len++] = (uint8_t)cp;
  else if (cp < 0x800) {
    out->data[out->len++] = (uint8_t)(0xc0U | (cp >> 6));
    out->data[out->len++] = (uint8_t)(0x80U | (cp & 0x3fU));
  } else {
    out->data[out->len++] = (uint8_t)(0xe0U | (cp >> 12));
    out->data[out->len++] = (uint8_t)(0x80U | ((cp >> 6) & 0x3fU));
    out->data[out->len++] = (uint8_t)(0x80U | (cp & 0x3fU));
  }
}

static ByteBuf generate_text(size_t n_tokens) {
  ByteBuf buf = { (uint8_t *)malloc(n_tokens * 12 + 64), 0, n_tokens * 12 + 64 };
  uint64_t rng = 0x232004fc00000001ULL;
  for (size_t i = 0; i < n_tokens; i++) {
    rng = splitmix64(rng);
    size_t k = i & 7;
    if (k == 0) {
      buf_push(&buf, 'C'); buf_push(&buf, 'a'); buf_push(&buf, 'f'); buf_push(&buf, 'e');
      push_utf8_cp(&buf, 0x0301); push_utf8_cp(&buf, 0x00a0); buf_push(&buf, ' ');
    } else if (k == 1) {
      buf_push(&buf, 'S'); buf_push(&buf, 'T'); buf_push(&buf, 'R'); buf_push(&buf, 'A');
      push_utf8_cp(&buf, 0x00df); buf_push(&buf, 'E'); buf_push(&buf, '\t');
    } else if (k == 2) {
      buf_push(&buf, 'U'); push_utf8_cp(&buf, 0x0308);
      buf_push(&buf, 'B'); buf_push(&buf, 'E'); buf_push(&buf, 'R'); push_utf8_cp(&buf, 0x2003);
    } else if (k == 3) {
      buf_push(&buf, 'n'); push_utf8_cp(&buf, 0x0303);
      buf_push(&buf, 'A'); push_utf8_cp(&buf, 0x0300); buf_push(&buf, ' '); buf_push(&buf, ' ');
    } else {
      for (int c = 0; c < 6; c++) {
        bool up = (rng & 1ULL) == 1ULL;
        uint8_t ch = (uint8_t)((rng >> 2) % 26ULL);
        buf_push(&buf, (uint8_t)((up ? 'A' : 'a') + ch));
        rng = splitmix64(rng);
      }
      buf_push(&buf, ' ');
    }
  }
  return buf;
}

static inline uint32_t compose_pair(uint32_t base, uint32_t comb) {
  if (comb == 0x0300) return base == 'a' ? 0xe0 : base == 'e' ? 0xe8 : base == 'u' ? 0xf9 : 0;
  if (comb == 0x0301) return base == 'a' ? 0xe1 : base == 'e' ? 0xe9 : base == 'i' ? 0xed : base == 'o' ? 0xf3 : 0;
  if (comb == 0x0303) return base == 'a' ? 0xe3 : base == 'n' ? 0xf1 : base == 'o' ? 0xf5 : 0;
  if (comb == 0x0308) return base == 'a' ? 0xe4 : base == 'o' ? 0xf6 : base == 'u' ? 0xfc : 0;
  return 0;
}

static inline bool is_ws_cp(uint32_t cp) {
  return cp == 0x20 || cp == 0x09 || cp == 0x0a || cp == 0x0d || cp == 0x00a0
      || (cp >= 0x2000 && cp <= 0x200a) || cp == 0x3000;
}

static inline uint32_t fold_cp(uint32_t cp) {
  if (cp >= 0x41 && cp <= 0x5a) return cp + 32;
  if (cp >= 0x00c0 && cp <= 0x00de && cp != 0x00d7) return cp + 32;
  return cp;
}

static uint64_t normalize_text(const uint8_t *restrict src, size_t n, ByteBuf *restrict out) {
  out->len = 0;
  size_t pos = 0;
  uint32_t prev_cp = 0;
  bool has_prev = false, prev_ws = true;
  while (pos < n) {
    uint8_t b0 = src[pos];
    uint32_t cp = b0;
    if (b0 < 0x80) pos++;
    else if (b0 < 0xe0 && pos + 1 < n) {
      cp = ((uint32_t)(b0 & 0x1fU) << 6) | (src[pos + 1] & 0x3fU); pos += 2;
    } else if (pos + 2 < n) {
      cp = ((uint32_t)(b0 & 0x0fU) << 12) | ((uint32_t)(src[pos + 1] & 0x3fU) << 6) | (src[pos + 2] & 0x3fU);
      pos += 3;
    } else pos++;
    if (is_ws_cp(cp)) {
      if (has_prev) { push_utf8_cp(out, prev_cp); has_prev = false; }
      if (!prev_ws) { buf_push(out, ' '); prev_ws = true; }
      continue;
    }
    if (cp >= 0x0300 && cp <= 0x0308 && has_prev) {
      uint32_t comp = compose_pair(prev_cp, cp);
      if (comp != 0) { prev_cp = comp; continue; }
    }
    if (has_prev) { push_utf8_cp(out, prev_cp); has_prev = false; }
    prev_ws = false;
    if (cp == 0x00df) { buf_push(out, 's'); buf_push(out, 's'); }
    else { prev_cp = fold_cp(cp); has_prev = true; }
  }
  if (has_prev) push_utf8_cp(out, prev_cp);
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < out->len; i++) h = fnv_mix(h, out->data[i]);
  return fnv_mix(h, out->len);
}

int main(void) {
  ByteBuf text = generate_text(110000);
  ByteBuf out = { (uint8_t *)malloc(text.len), 0, text.len };
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 4; r++) {
    checksum = fnv_mix(checksum, normalize_text(text.data, text.len, &out) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0116_unicode_casefold_norm checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(text.data); free(out.data);
  return 0;
}
