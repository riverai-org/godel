#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ENV_SLOTS = 64 };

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

static void push_u64(ByteBuf *restrict b, uint64_t u) {
  uint8_t digs[20];
  size_t n = 0;
  if (u == 0) { buf_reserve(b, 1); b->data[b->len++] = '0'; return; }
  while (u > 0 && n < 20) { digs[n++] = (uint8_t)('0' + (u % 10ULL)); u /= 10ULL; }
  buf_reserve(b, n);
  while (n > 0) b->data[b->len++] = digs[--n];
}

static ByteBuf generate_config(size_t n_blocks) {
  ByteBuf buf = { (uint8_t *)malloc(n_blocks * 190 + 128), 0, n_blocks * 190 + 128 };
  uint64_t rng = 0x20601a1d07e40001ULL;
  buf_push_str(&buf, "# Root env\nexport ENV_ROOT=/opt/svc\nexport REGION=us-west\n");
  for (size_t i = 0; i < n_blocks; i++) {
    rng = splitmix64(rng);
    buf_push_str(&buf, "; section comment\n[worker_"); push_u64(&buf, i % 128);
    buf_push_str(&buf, "]\nexport HOST=\"node-"); push_u64(&buf, rng & 255ULL);
    buf_push_str(&buf, ".${REGION}\\n\"\nDATA_DIR=${ENV_ROOT}/shard_"); push_u64(&buf, (rng >> 8) & 63ULL);
    buf_push_str(&buf, "\nSECRET='literal_${NOT_EXPANDED}_"); push_u64(&buf, (rng >> 14) & 1023ULL);
    buf_push_str(&buf, "'\nWORKERS = "); push_u64(&buf, ((rng >> 24) & 31ULL) + 1ULL);
    buf_push_str(&buf, " # inline comment\n");
  }
  return buf;
}

static inline size_t skip_hws(const uint8_t *restrict src, size_t pos, size_t end) {
  while (pos < end && (src[pos] == ' ' || src[pos] == '\t')) pos++;
  return pos;
}

typedef struct {
  uint64_t keys[ENV_SLOTS];
  uint64_t vals[ENV_SLOTS];
} EnvTable;

static inline void env_put(EnvTable *restrict e, uint64_t kh, uint64_t vh) {
  size_t slot = (size_t)kh & (ENV_SLOTS - 1);
  e->keys[slot] = kh;
  e->vals[slot] = vh;
}

static inline uint64_t env_get(const EnvTable *restrict e, uint64_t kh) {
  size_t slot = (size_t)kh & (ENV_SLOTS - 1);
  return (e->keys[slot] == kh) ? e->vals[slot] : 0ULL;
}

static uint64_t eval_quoted_double(const uint8_t *restrict src, size_t pos0, size_t end,
                                   const EnvTable *restrict env) {
  size_t pos = pos0 + 1;
  uint64_t h = 0xcbf29ce484222325ULL;
  while (pos < end && src[pos] != '"') {
    uint8_t c = src[pos];
    if (c == '\\' && pos + 1 < end) {
      uint8_t e = src[pos + 1];
      uint8_t out_c = (e == 'n') ? '\n' : (e == 't') ? '\t' : e;
      h = fnv_mix(h, out_c);
      pos += 2;
    } else if (c == '$' && pos + 1 < end && src[pos + 1] == '{') {
      pos += 2;
      uint64_t vk = 0xcbf29ce484222325ULL;
      while (pos < end && src[pos] != '}') vk = fnv_mix(vk, src[pos++]);
      if (pos < end) pos++;
      h = fnv_mix(h, env_get(env, vk));
    } else {
      h = fnv_mix(h, c);
      pos++;
    }
  }
  return h;
}

static uint64_t eval_unquoted(const uint8_t *restrict src, size_t pos0, size_t end0,
                              const EnvTable *restrict env) {
  size_t end = end0;
  for (size_t scan = pos0; scan < end; scan++) {
    if (src[scan] == '#' && scan > pos0 && (src[scan - 1] == ' ' || src[scan - 1] == '\t')) {
      end = scan;
      break;
    }
  }
  while (end > pos0 && (src[end - 1] == ' ' || src[end - 1] == '\t' || src[end - 1] == '\r')) end--;
  size_t pos = pos0;
  uint64_t h = 0xcbf29ce484222325ULL;
  while (pos < end) {
    if (src[pos] == '$' && pos + 1 < end && src[pos + 1] == '{') {
      pos += 2;
      uint64_t vk = 0xcbf29ce484222325ULL;
      while (pos < end && src[pos] != '}') vk = fnv_mix(vk, src[pos++]);
      if (pos < end) pos++;
      h = fnv_mix(h, env_get(env, vk));
    } else {
      h = fnv_mix(h, src[pos++]);
    }
  }
  return h;
}

static uint64_t parse_ini_dotenv(const uint8_t *restrict src, size_t n) {
  EnvTable env;
  memset(&env, 0, sizeof(env));
  uint64_t sec_h = 0xcbf29ce484222325ULL, acc = 0xcbf29ce484222325ULL, cnt = 0;
  size_t pos = 0;
  while (pos < n) {
    size_t end = pos;
    while (end < n && src[end] != '\n') end++;
    size_t p = skip_hws(src, pos, end);
    if (p < end && src[p] != '#' && src[p] != ';') {
      if (src[p] == '[') {
        p++;
        uint64_t sh = 0xcbf29ce484222325ULL;
        while (p < end && src[p] != ']') sh = fnv_mix(sh, src[p++]);
        sec_h = sh;
      } else {
        if (p + 7 <= end && memcmp(src + p, "export", 6) == 0 && (src[p + 6] == ' ' || src[p + 6] == '\t')) {
          p = skip_hws(src, p + 7, end);
        }
        uint64_t kh = 0xcbf29ce484222325ULL;
        while (p < end && src[p] != '=' && src[p] != ' ' && src[p] != '\t') kh = fnv_mix(kh, src[p++]);
        p = skip_hws(src, p, end);
        if (p < end && src[p] == '=') {
          p = skip_hws(src, p + 1, end);
          uint64_t vh = 0;
          if (p < end && src[p] == '"') vh = eval_quoted_double(src, p, end, &env);
          else if (p < end && src[p] == '\'') {
            p++;
            vh = 0xcbf29ce484222325ULL;
            while (p < end && src[p] != '\'') vh = fnv_mix(vh, src[p++]);
          } else vh = eval_unquoted(src, p, end, &env);
          env_put(&env, kh, vh);
          acc = fnv_mix(acc, fnv_mix(sec_h, kh) ^ vh);
          cnt++;
        }
      }
    }
    pos = (end < n) ? end + 1 : n;
  }
  return fnv_mix(acc, cnt);
}

int main(void) {
  ByteBuf cfg = generate_config(18000);
  const size_t rounds = 5;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < rounds; r++) {
    checksum = fnv_mix(checksum, parse_ini_dotenv(cfg.data, cfg.len) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0098_ini_dotenv_parser checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(cfg.data);
  return 0;
}
