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

static ByteBuf generate_yaml(size_t n_services) {
  ByteBuf buf = { (uint8_t *)malloc(n_services * 250 + 64), 0, n_services * 250 + 64 };
  uint64_t rng = 0x2070aa1100b10c01ULL;
  buf_push_str(&buf, "version: 3\nservices:\n");
  for (size_t i = 0; i < n_services; i++) {
    rng = splitmix64(rng);
    buf_push_str(&buf, "  svc_"); push_u64(&buf, i);
    buf_push_str(&buf, ":\n    image: reg.local/app:"); push_u64(&buf, (rng & 31ULL) + 1ULL);
    buf_push_str(&buf, "\n    replicas: "); push_u64(&buf, ((rng >> 6) & 7ULL) + 1ULL);
    buf_push_str(&buf, "\n    ports:\n      - 8080\n      - "); push_u64(&buf, 9000ULL + ((rng >> 10) & 255ULL));
    buf_push_str(&buf, "\n    labels: [tier-a, az-"); push_u64(&buf, (rng >> 18) & 3ULL);
    buf_push_str(&buf, ", prod]\n    notes: >\n      folded line one "); push_u64(&buf, (rng >> 20) & 63ULL);
    buf_push_str(&buf, "\n      folded line two\n    limits:\n      cpu: "); push_u64(&buf, ((rng >> 26) & 15ULL) + 1ULL);
    buf_push_str(&buf, "\n      mem: "); push_u64(&buf, (((rng >> 30) & 31ULL) + 1ULL) * 256ULL);
    buf_push(&buf, '\n');
  }
  return buf;
}

static uint64_t hash_scalar(const uint8_t *restrict src, size_t p, size_t end) {
  while (p < end && (src[p] == ' ' || src[p] == '\t')) p++;
  while (end > p && (src[end - 1] == ' ' || src[end - 1] == '\t' || src[end - 1] == '\r')) end--;
  if (p < end && src[p] == '[') {
    p++;
    uint64_t h = 0x5bULL, idx = 0;
    while (p < end && src[p] != ']') {
      while (p < end && (src[p] == ' ' || src[p] == ',')) p++;
      uint64_t item_h = 0xcbf29ce484222325ULL;
      while (p < end && src[p] != ',' && src[p] != ']') {
        if (src[p] != ' ') item_h = fnv_mix(item_h, src[p]);
        p++;
      }
      h = fnv_mix(h, item_h ^ idx);
      idx++;
    }
    return h;
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  while (p < end) h = fnv_mix(h, src[p++]);
  return h;
}

static uint64_t parse_yaml(const uint8_t *restrict src, size_t n) {
  size_t ind_stack[16] = {0};
  uint64_t key_stack[16];
  for (size_t i = 0; i < 16; i++) key_stack[i] = 0xcbf29ce484222325ULL;
  size_t sp = 0, folded_indent = 0;
  uint64_t seq_idx = 0, folded_key = 0, folded_acc = 0xcbf29ce484222325ULL;
  uint64_t acc = 0xcbf29ce484222325ULL, nodes = 0;
  bool in_folded = false;
  size_t pos = 0;
  while (pos < n) {
    size_t end = pos;
    while (end < n && src[end] != '\n') end++;
    size_t indent = 0;
    while (pos + indent < end && src[pos + indent] == ' ') indent++;
    size_t p = pos + indent;
    if (p < end && src[p] != '#') {
      if (in_folded) {
        if (indent > folded_indent) {
          folded_acc = fnv_mix(folded_acc, hash_scalar(src, p, end));
          pos = (end < n) ? end + 1 : n;
          continue;
        } else {
          acc = fnv_mix(acc, fnv_mix(folded_key, folded_acc));
          nodes++;
          in_folded = false;
        }
      }
      while (sp > 0 && ind_stack[sp - 1] >= indent) sp--;
      uint64_t parent_h = (sp > 0) ? key_stack[sp - 1] : 0xcbf29ce484222325ULL;
      if (src[p] == '-' && (p + 1 == end || src[p + 1] == ' ')) {
        uint64_t vh = hash_scalar(src, p + 1, end);
        acc = fnv_mix(acc, fnv_mix(parent_h, seq_idx) ^ vh);
        seq_idx++;
        nodes++;
      } else {
        size_t colon = p;
        while (colon < end && src[colon] != ':') colon++;
        if (colon < end) {
          uint64_t kh = parent_h;
          for (size_t j = p; j < colon; j++) kh = fnv_mix(kh, src[j]);
          size_t vp = colon + 1;
          while (vp < end && src[vp] == ' ') vp++;
          if (vp >= end) {
            if (sp < 16) {
              ind_stack[sp] = indent;
              key_stack[sp] = kh;
              sp++;
            }
            seq_idx = 0;
          } else if (src[vp] == '>' || src[vp] == '|') {
            in_folded = true;
            folded_indent = indent;
            folded_key = kh;
            folded_acc = 0xcbf29ce484222325ULL;
          } else {
            uint64_t vh = hash_scalar(src, vp, end);
            acc = fnv_mix(acc, fnv_mix(kh, vh));
            nodes++;
          }
        }
      }
    }
    pos = (end < n) ? end + 1 : n;
  }
  if (in_folded) {
    acc = fnv_mix(acc, fnv_mix(folded_key, folded_acc));
    nodes++;
  }
  return fnv_mix(acc, nodes);
}

int main(void) {
  ByteBuf doc = generate_yaml(12000);
  const size_t rounds = 5;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < rounds; r++) {
    checksum = fnv_mix(checksum, parse_yaml(doc.data, doc.len) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0099_yaml_block_parser checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(doc.data);
  return 0;
}
