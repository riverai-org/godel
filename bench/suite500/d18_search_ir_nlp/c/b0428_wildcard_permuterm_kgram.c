#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NUM_WORDS = 16384, ALPHA = 27, NUM_GRAMS = 19683, N_QUERIES = 24000 };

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

static inline size_t sym_code(uint8_t c) {
  return c == '$' ? 0 : (size_t)(c - 'a') + 1;
}

static inline size_t gram_id(uint8_t c0, uint8_t c1, uint8_t c2) {
  return (sym_code(c0) * ALPHA + sym_code(c1)) * ALPHA + sym_code(c2);
}

static bool wildcard_match(const uint8_t *restrict pat, size_t plen,
                           const uint8_t *restrict word, size_t wlen) {
  size_t pi = 0, wi = 0, star_pi = plen + 1, star_wi = 0;
  while (wi < wlen) {
    if (pi < plen && (pat[pi] == '?' || pat[pi] == word[wi])) {
      pi++;
      wi++;
    } else if (pi < plen && pat[pi] == '*') {
      star_pi = pi;
      star_wi = wi;
      pi++;
    } else if (star_pi <= plen) {
      pi = star_pi + 1;
      wi = ++star_wi;
    } else {
      return false;
    }
  }
  while (pi < plen && pat[pi] == '*') pi++;
  return pi == plen;
}

typedef struct {
  uint32_t *word_off;
  uint8_t *word_len;
  uint8_t *chars;
  uint32_t *gram_off;
  uint32_t *gram_len;
  uint32_t *postings;
} KGramIndex;

static KGramIndex build_index(size_t num_words, uint64_t seed) {
  KGramIndex idx;
  idx.word_off = (uint32_t *)malloc(num_words * sizeof(uint32_t));
  idx.word_len = (uint8_t *)malloc(num_words);
  idx.chars = (uint8_t *)malloc(num_words * 16);
  uint32_t *counts = (uint32_t *)calloc(NUM_GRAMS, sizeof(uint32_t));
  size_t c_used = 0;
  uint64_t rng = seed;

  for (size_t w = 0; w < num_words; w++) {
    idx.word_off[w] = (uint32_t)c_used;
    rng = splitmix64(rng);
    size_t wlen = 6 + (size_t)(rng & 7ULL);
    idx.word_len[w] = (uint8_t)wlen;
    uint8_t pad[16];
    pad[0] = '$';
    for (size_t j = 0; j < wlen; j++) {
      rng = splitmix64(rng);
      uint8_t ch;
      if ((j & 1) == 1) {
        size_t v = (size_t)(rng & 7ULL);
        if (v == 0) ch = 'a';
        else if (v == 1) ch = 'e';
        else if (v == 2) ch = 'i';
        else if (v == 3) ch = 'o';
        else if (v == 4) ch = 'u';
        else ch = (uint8_t)('a' + ((rng >> 4) % 26ULL));
      } else {
        ch = (uint8_t)('a' + (rng % 26ULL));
      }
      idx.chars[c_used++] = ch;
      pad[j + 1] = ch;
    }
    pad[wlen + 1] = '$';
    for (size_t j = 0; j < wlen; j++) {
      counts[gram_id(pad[j], pad[j + 1], pad[j + 2])]++;
    }
  }

  idx.gram_off = (uint32_t *)malloc(NUM_GRAMS * sizeof(uint32_t));
  idx.gram_len = (uint32_t *)malloc(NUM_GRAMS * sizeof(uint32_t));
  uint32_t *cursor = (uint32_t *)malloc(NUM_GRAMS * sizeof(uint32_t));
  size_t total = 0;
  for (size_t g = 0; g < NUM_GRAMS; g++) {
    idx.gram_off[g] = (uint32_t)total;
    cursor[g] = (uint32_t)total;
    total += counts[g];
  }
  idx.postings = (uint32_t *)malloc(total * sizeof(uint32_t));
  for (size_t w = 0; w < num_words; w++) {
    const uint8_t *base = idx.chars + idx.word_off[w];
    size_t wlen = idx.word_len[w];
    uint8_t pad[16];
    pad[0] = '$';
    memcpy(pad + 1, base, wlen);
    pad[wlen + 1] = '$';
    for (size_t j = 0; j < wlen; j++) {
      size_t gid = gram_id(pad[j], pad[j + 1], pad[j + 2]);
      uint32_t pos = cursor[gid];
      if (pos == idx.gram_off[gid] || idx.postings[pos - 1] != (uint32_t)w) {
        idx.postings[pos] = (uint32_t)w;
        cursor[gid] = pos + 1;
      }
    }
  }
  for (size_t g = 0; g < NUM_GRAMS; g++) {
    idx.gram_len[g] = cursor[g] - idx.gram_off[g];
  }
  free(counts);
  free(cursor);
  return idx;
}

static uint64_t query_wildcard(const KGramIndex *restrict idx,
                               const uint8_t *restrict pat, size_t plen,
                               uint32_t *restrict cand, uint32_t *restrict tmp) {
  size_t gids[16];
  size_t ng = 0;
  uint8_t pad[20];
  pad[0] = '$';
  memcpy(pad + 1, pat, plen);
  pad[plen + 1] = '$';
  for (size_t i = 0; i < plen; i++) {
    uint8_t c0 = pad[i], c1 = pad[i + 1], c2 = pad[i + 2];
    if (c0 != '*' && c0 != '?' && c1 != '*' && c1 != '?' && c2 != '*' && c2 != '?') {
      gids[ng++] = gram_id(c0, c1, c2);
    }
  }
  if (ng == 0) return 0ULL;

  for (size_t i = 1; i < ng; i++) {
    size_t kg = gids[i];
    uint32_t kl = idx->gram_len[kg];
    size_t j = i;
    while (j > 0 && idx->gram_len[gids[j - 1]] > kl) {
      gids[j] = gids[j - 1];
      j--;
    }
    gids[j] = kg;
  }

  size_t g0 = gids[0];
  size_t clen = idx->gram_len[g0];
  memcpy(cand, idx->postings + idx->gram_off[g0], clen * sizeof(uint32_t));

  for (size_t gi = 1; gi < ng && clen > 0; gi++) {
    size_t g = gids[gi];
    const uint32_t *restrict pg = idx->postings + idx->gram_off[g];
    size_t lg = idx->gram_len[g];
    size_t i = 0, j = 0, tlen = 0;
    while (i < clen && j < lg) {
      uint32_t a = cand[i], b = pg[j];
      if (a == b) { tmp[tlen++] = a; i++; j++; }
      else if (a < b) i++;
      else j++;
    }
    memcpy(cand, tmp, tlen * sizeof(uint32_t));
    clen = tlen;
  }

  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t matched = 0;
  for (size_t i = 0; i < clen; i++) {
    uint32_t wid = cand[i];
    if (wildcard_match(pat, plen, idx->chars + idx->word_off[wid], idx->word_len[wid])) {
      matched++;
      h = fnv_mix(h, (uint64_t)wid + 1ULL);
    }
  }
  return fnv_mix(h, matched);
}

int main(void) {
  KGramIndex idx = build_index(NUM_WORDS, 0x8571234567890abcULL);
  uint32_t *cand = (uint32_t *)malloc(NUM_WORDS * sizeof(uint32_t));
  uint32_t *tmp = (uint32_t *)malloc(NUM_WORDS * sizeof(uint32_t));
  uint8_t pat[16];
  uint64_t rng = 0x857cafe987654321ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    size_t src = (size_t)(rng % NUM_WORDS);
    const uint8_t *w = idx.chars + idx.word_off[src];
    size_t wl = idx.word_len[src];
    size_t plen = 0;
    size_t kind = q % 3;
    if (kind == 0) {
      pat[0] = w[0]; pat[1] = w[1]; pat[2] = w[2]; pat[3] = '*';
      pat[4] = w[wl - 2]; pat[5] = w[wl - 1];
      plen = 6;
    } else if (kind == 1) {
      pat[0] = '*'; pat[1] = w[1]; pat[2] = w[2]; pat[3] = w[3]; pat[4] = '*';
      plen = 5;
    } else {
      pat[0] = w[0]; pat[1] = w[1]; pat[2] = '?'; pat[3] = w[3];
      pat[4] = w[4]; pat[5] = w[5]; pat[6] = '*';
      plen = 7;
    }
    checksum = fnv_mix(checksum, query_wildcard(&idx, pat, plen, cand, tmp));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0428_wildcard_permuterm_kgram checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(cand);
  free(tmp);
  free(idx.word_off);
  free(idx.word_len);
  free(idx.chars);
  free(idx.gram_off);
  free(idx.gram_len);
  free(idx.postings);
  return 0;
}
