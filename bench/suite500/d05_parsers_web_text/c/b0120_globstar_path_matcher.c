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

static bool match_char_class(const uint8_t *restrict pat, size_t plen, size_t p0,
                             uint8_t ch, size_t *restrict out_p) {
  size_t p = p0 + 1;
  bool neg = false;
  if (p < plen && (pat[p] == '!' || pat[p] == '^')) { neg = true; p++; }
  bool matched = false;
  while (p < plen && pat[p] != ']') {
    if (p + 2 < plen && pat[p + 1] == '-' && pat[p + 2] != ']') {
      if (ch >= pat[p] && ch <= pat[p + 2]) matched = true;
      p += 3;
    } else {
      if (ch == pat[p]) matched = true;
      p++;
    }
  }
  *out_p = (p < plen) ? p + 1 : plen;
  return neg ? !matched : matched;
}

static bool glob_match(const uint8_t *restrict pat, size_t plen, size_t p,
                       const uint8_t *restrict path, size_t slen, size_t s) {
  while (p < plen) {
    uint8_t pc = pat[p];
    if (pc == '*') {
      if (p + 1 < plen && pat[p + 1] == '*') {
        size_t np = p + 2;
        if (np < plen && pat[np] == '/') np++;
        if (np >= plen) return true;
        size_t k = s;
        for (;;) {
          if (glob_match(pat, plen, np, path, slen, k)) return true;
          if (k == slen) break;
          while (k < slen && path[k] != '/') k++;
          if (k < slen) k++;
        }
        return false;
      }
      size_t np = p + 1;
      for (size_t k = s; k <= slen; k++) {
        if (glob_match(pat, plen, np, path, slen, k)) return true;
        if (k == slen || path[k] == '/') break;
      }
      return false;
    }
    if (pc == '{') {
      size_t close = p + 1;
      while (close < plen && pat[close] != '}') close++;
      size_t tail_p = (close < plen) ? close + 1 : plen;
      size_t alt = p + 1;
      while (alt <= close) {
        size_t comma = alt;
        while (comma < close && pat[comma] != ',') comma++;
        size_t alen = comma - alt;
        if (s + alen <= slen && memcmp(path + s, pat + alt, alen) == 0) {
          if (glob_match(pat, plen, tail_p, path, slen, s + alen)) return true;
        }
        if (comma >= close) break;
        alt = comma + 1;
      }
      return false;
    }
    if (s >= slen) return false;
    if (pc == '?') {
      if (path[s] == '/') return false;
      p++; s++;
    } else if (pc == '[') {
      if (path[s] == '/') return false;
      size_t np = p;
      if (!match_char_class(pat, plen, p, path[s], &np)) return false;
      p = np; s++;
    } else {
      if (pc != path[s]) return false;
      p++; s++;
    }
  }
  return s == slen;
}

int main(void) {
  const size_t n_paths = 16000;
  const char *dirs[4] = {"src", "bench", "tests", "target"};
  const char *subs[4] = {"front", "elab", "codegen", "runtime"};
  const char *exts[4] = {"gl", "c", "json", "md"};
  uint8_t *pool = (uint8_t *)malloc(n_paths * 48);
  size_t *starts = (size_t *)malloc(n_paths * sizeof(size_t));
  size_t *ends = (size_t *)malloc(n_paths * sizeof(size_t));
  size_t pool_len = 0;
  uint64_t rng = 0x2380910b57a40001ULL;
  for (size_t i = 0; i < n_paths; i++) {
    rng = splitmix64(rng);
    starts[i] = pool_len;
    const char *d0 = dirs[rng & 3ULL], *d1 = subs[(rng >> 4) & 3ULL];
    const char *d2 = subs[(rng >> 8) & 3ULL], *ex = exts[(rng >> 12) & 3ULL];
    unsigned long num = (unsigned long)((rng >> 16) % 100ULL);
    int nw = ((i & 1) == 0)
      ? sprintf((char *)(pool + pool_len), "%s/%s/%s/mod_%lu.%s", d0, d1, d2, num, ex)
      : sprintf((char *)(pool + pool_len), "%s/%s/test_%lu.%s", d0, d1, num, ex);
    pool_len += (size_t)nw;
    ends[i] = pool_len;
  }
  const char *pats[6] = {
    "src/**/*.gl", "**/{front,codegen}/**/*.{gl,c}", "tests/**/test_[0-4]?.gl",
    "target/**", "bench/**/mod_[5-9]*.{gl,json}", "**/runtime/*.[cg]*"
  };
  size_t plens[6];
  for (size_t i = 0; i < 6; i++) plens[i] = strlen(pats[i]);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 3; r++) {
    uint64_t matched = 0;
    for (size_t i = 0; i < n_paths; i++) {
      const uint8_t *path = pool + starts[i];
      size_t slen = ends[i] - starts[i];
      uint64_t mask = 0;
      for (size_t pi = 0; pi < 6; pi++) {
        if (glob_match((const uint8_t *)pats[pi], plens[pi], 0, path, slen, 0)) {
          mask |= (1ULL << pi);
          matched++;
        }
      }
      checksum = fnv_mix(checksum, mask ^ (uint64_t)i);
    }
    checksum = fnv_mix(checksum, matched ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0120_globstar_path_matcher checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(pool); free(starts); free(ends);
  return 0;
}
