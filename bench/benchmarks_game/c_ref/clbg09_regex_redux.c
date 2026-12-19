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

static const size_t N_FASTA = 100000;
static const size_t LINE_LEN = 60;
static const uint32_t IM = 139968;
static const uint32_t IA = 3877;
static const uint32_t IC = 29573;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint32_t lcg_next(uint32_t seed) {
  return (seed * IA + IC) % IM;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) {
  return (h ^ v) * FNV_PRIME;
}

static inline size_t dna_sym(uint8_t c) {
  if (c == 'a' || c == 'A') return 0;
  if (c == 'c' || c == 'C') return 1;
  if (c == 'g' || c == 'G') return 2;
  if (c == 't' || c == 'T') return 3;
  return 4;
}

static size_t strip_fasta(const uint8_t *restrict src, size_t n, uint8_t *restrict dst) {
  size_t out = 0;
  bool in_hdr = false;
  for (size_t i = 0; i < n; i++) {
    uint8_t c = src[i];
    if (in_hdr) {
      if (c == '\n') in_hdr = false;
    } else if (c == '>') {
      in_hdr = true;
    } else if (c != '\n') {
      dst[out++] = c;
    }
  }
  return out;
}

static uint32_t parse_alt_nfa(const uint8_t *restrict pat, size_t plen, uint32_t *restrict nfa_trans) {
  memset(nfa_trans, 0, 160 * sizeof(uint32_t));
  for (size_t s = 0; s < 5; s++) nfa_trans[s] = 1u;
  size_t cur_state = 0;
  size_t next_free = 1;
  uint32_t accept_mask = 0;
  size_t i = 0;
  while (i < plen) {
    uint8_t c = pat[i];
    if (c == '|') {
      accept_mask |= (1u << cur_state);
      cur_state = 0;
      i++;
    } else if (c == '[') {
      size_t dst_state = next_free;
      if (next_free < 30) next_free++;
      uint32_t bit = 1u << dst_state;
      i++;
      while (i < plen && pat[i] != ']') {
        size_t sym = dna_sym(pat[i]);
        nfa_trans[cur_state * 5 + sym] |= bit;
        i++;
      }
      if (i < plen) i++;
      cur_state = dst_state;
    } else {
      size_t dst_state = next_free;
      if (next_free < 30) next_free++;
      uint32_t bit = 1u << dst_state;
      size_t sym = dna_sym(c);
      nfa_trans[cur_state * 5 + sym] |= bit;
      cur_state = dst_state;
      i++;
    }
  }
  accept_mask |= (1u << cur_state);
  return accept_mask;
}

static size_t compile_nfa_to_dfa(const uint32_t *restrict nfa_trans, uint32_t accept_mask,
                                 uint8_t *restrict dfa_next, uint8_t *restrict dfa_acc, uint32_t *restrict state_masks) {
  memset(dfa_next, 0, 320);
  memset(dfa_acc, 0, 64);
  memset(state_masks, 0, 64 * sizeof(uint32_t));
  state_masks[0] = 1u;
  size_t n_states = 1;
  for (size_t head = 0; head < n_states && head < 64; head++) {
    uint32_t cur_mask = state_masks[head];
    if (cur_mask & accept_mask) dfa_acc[head] = 1;
    for (size_t sym = 0; sym < 5; sym++) {
      uint32_t nxt_mask = 1u;
      for (size_t ns = 0; ns < 32; ns++) {
        if ((cur_mask >> ns) & 1u) {
          nxt_mask |= nfa_trans[ns * 5 + sym];
        }
      }
      size_t found = n_states;
      for (size_t k = 0; k < n_states; k++) {
        if (state_masks[k] == nxt_mask) {
          found = k;
          break;
        }
      }
      if (found == n_states) {
        if (n_states < 64) {
          state_masks[n_states] = nxt_mask;
          found = n_states++;
        } else {
          found = 0;
        }
      }
      dfa_next[head * 5 + sym] = (uint8_t)found;
    }
  }
  return n_states;
}

static uint64_t count_dfa_matches(const uint8_t *restrict seq, size_t n,
                                  const uint8_t *restrict sym_lut,
                                  const uint8_t *restrict dfa_next,
                                  const uint8_t *restrict dfa_acc) {
  size_t state = 0;
  uint64_t matches = 0;
  for (size_t i = 0; i < n; i++) {
    size_t sym = sym_lut[seq[i]];
    state = dfa_next[state * 5 + sym];
    if (dfa_acc[state]) {
      matches++;
      state = 0;
    }
  }
  return matches;
}

static size_t subst_1(const uint8_t *restrict src, size_t n, uint8_t *restrict dst) {
  size_t i = 0, out = 0;
  while (i < n) {
    if (i + 3 < n && src[i] == 't' && src[i + 1] == 'H' && src[i + 2] == 'a' &&
        (src[i + 3] == 'N' || src[i + 3] == 't')) {
      dst[out++] = '<'; dst[out++] = '4'; dst[out++] = '>';
      i += 4;
    } else {
      dst[out++] = src[i++];
    }
  }
  return out;
}

static size_t subst_2(const uint8_t *restrict src, size_t n, uint8_t *restrict dst) {
  size_t i = 0, out = 0;
  while (i < n) {
    if (i + 2 < n &&
        ((src[i] == 'a' && src[i + 1] == 'N' && src[i + 2] == 'D') ||
         (src[i] == 'c' && src[i + 1] == 'a' && src[i + 2] == 'N') ||
         (src[i] == 'H' && src[i + 1] == 'a' && (src[i + 2] == 'D' || src[i + 2] == 'S')) ||
         (src[i] == 'W' && src[i + 1] == 'a' && src[i + 2] == 'S'))) {
      dst[out++] = '<'; dst[out++] = '3'; dst[out++] = '>';
      i += 3;
    } else {
      dst[out++] = src[i++];
    }
  }
  return out;
}

static size_t subst_3(const uint8_t *restrict src, size_t n, uint8_t *restrict dst) {
  size_t i = 0, out = 0;
  while (i < n) {
    if (i + 1 < n &&
        ((src[i] == 'a' && (src[i + 1] == 'N' || src[i + 1] == 'S' || src[i + 1] == 't')) ||
         (src[i] == 'B' && src[i + 1] == 'Y'))) {
      dst[out++] = '<'; dst[out++] = '2'; dst[out++] = '>';
      i += 2;
    } else {
      dst[out++] = src[i++];
    }
  }
  return out;
}

static size_t subst_4(const uint8_t *restrict src, size_t n, uint8_t *restrict dst) {
  size_t i = 0, out = 0;
  while (i < n) {
    if (src[i] == '<') {
      size_t j = i + 1;
      while (j < n && src[j] != '>') j++;
      if (j < n) {
        dst[out++] = '|';
        i = j + 1;
      } else {
        dst[out++] = src[i++];
      }
    } else {
      dst[out++] = src[i++];
    }
  }
  return out;
}

static size_t subst_5(const uint8_t *restrict src, size_t n, uint8_t *restrict dst) {
  size_t i = 0, out = 0;
  while (i < n) {
    if (src[i] == '|' && i + 1 < n && src[i + 1] != '|') {
      size_t j = i + 2;
      while (j < n && src[j] != '|') j++;
      if (j < n) {
        dst[out++] = '-';
        i = j + 1;
      } else {
        dst[out++] = src[i++];
      }
    } else {
      dst[out++] = src[i++];
    }
  }
  return out;
}

static size_t append_str(uint8_t *restrict out, size_t len, const char *restrict s) {
  size_t sl = strlen(s);
  memcpy(out + len, s, sl);
  return len + sl;
}

static size_t append_repeat_fasta(uint8_t *restrict out, size_t len, const uint8_t *restrict alu, size_t total) {
  size_t rem = total, pos = 0;
  while (rem > 0) {
    size_t chunk = rem < LINE_LEN ? rem : LINE_LEN;
    for (size_t i = 0; i < chunk; i++) {
      out[len++] = alu[pos++];
      if (pos == 287) pos = 0;
    }
    out[len++] = '\n';
    rem -= chunk;
  }
  return len;
}

static uint8_t select_base(double r, const uint8_t *restrict syms, const double *restrict probs, size_t n_syms) {
  for (size_t j = 0; j + 1 < n_syms; j++) {
    if (r < probs[j]) return syms[j];
  }
  return syms[n_syms - 1];
}

static size_t append_random_fasta(uint8_t *restrict out, size_t len, const uint8_t *restrict syms,
                                  const double *restrict probs, size_t n_syms, size_t total,
                                  uint32_t *restrict seed_io) {
  uint32_t seed = *seed_io;
  size_t rem = total;
  const double im_f = 139968.0;
  while (rem > 0) {
    size_t chunk = rem < LINE_LEN ? rem : LINE_LEN;
    for (size_t i = 0; i < chunk; i++) {
      seed = lcg_next(seed);
      double r = (double)seed / im_f;
      out[len++] = select_base(r, syms, probs, n_syms);
    }
    out[len++] = '\n';
    rem -= chunk;
  }
  *seed_io = seed;
  return len;
}

static uint64_t count_one_pattern(const char *restrict pat, const uint8_t *restrict seq, size_t n,
                                  const uint8_t *restrict sym_lut, uint32_t *restrict nfa_trans,
                                  uint8_t *restrict dfa_next, uint8_t *restrict dfa_acc, uint32_t *restrict state_masks) {
  uint32_t acc = parse_alt_nfa((const uint8_t *)pat, strlen(pat), nfa_trans);
  compile_nfa_to_dfa(nfa_trans, acc, dfa_next, dfa_acc, state_masks);
  return count_dfa_matches(seq, n, sym_lut, dfa_next, dfa_acc);
}

int main(void) {
  const char *alu_str =
      "GGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGGGAGGCCGAGGCGGGCGGATCACCTGAGGTCAGGAGTTCGAGACCAGCCTGGCCAACATGGTGAAACCCCGTCTCTACTAAAAATACAAAAATTAGCCGGGCGTGGTGGCGCGCGCCTGTAATCCCAGCTACTCGGGAGGCTGAGGCAGGAGAATCGCTTGAACCCGGGAGGCGGAGGTTGCAGTGAGCCGAGATCGCGCCACTGCACTCCAGCCTGGGCGACAGAGCGAGACTCCGTCTCAAAAA";
  uint8_t iub_syms[15] = {'a', 'c', 'g', 't', 'B', 'D', 'H', 'K',
                          'M', 'N', 'R', 'S', 'V', 'W', 'Y'};
  double iub_probs[15] = {0.27, 0.12, 0.12, 0.27, 0.02, 0.02, 0.02, 0.02,
                          0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02};
  double cp = 0.0;
  for (size_t i = 0; i < 15; i++) { cp += iub_probs[i]; iub_probs[i] = cp; }
  iub_probs[14] = 1.0;

  uint8_t homo_syms[4] = {'a', 'c', 'g', 't'};
  double homo_probs[4] = {0.3029549426680, 0.1979883004921,
                          0.1975473066391, 0.3015094502008};
  cp = 0.0;
  for (size_t i = 0; i < 4; i++) { cp += homo_probs[i]; homo_probs[i] = cp; }
  homo_probs[3] = 1.0;

  uint8_t *raw = (uint8_t *)malloc(1100000);
  size_t init_len = 0;
  uint32_t seed = 42;
  init_len = append_str(raw, init_len, ">ONE Homo sapiens alu\n");
  init_len = append_repeat_fasta(raw, init_len, (const uint8_t *)alu_str, 2 * N_FASTA);
  init_len = append_str(raw, init_len, ">TWO IUB ambiguity codes\n");
  init_len = append_random_fasta(raw, init_len, iub_syms, iub_probs, 15, 3 * N_FASTA, &seed);
  init_len = append_str(raw, init_len, ">THREE Homo sapiens frequency\n");
  init_len = append_random_fasta(raw, init_len, homo_syms, homo_probs, 4, 5 * N_FASTA, &seed);

  uint8_t *buf_a = (uint8_t *)malloc(init_len * 2);
  uint8_t *buf_b = (uint8_t *)malloc(init_len * 2);
  uint8_t sym_lut[256];
  memset(sym_lut, 4, 256);
  sym_lut['a'] = 0; sym_lut['A'] = 0;
  sym_lut['c'] = 1; sym_lut['C'] = 1;
  sym_lut['g'] = 2; sym_lut['G'] = 2;
  sym_lut['t'] = 3; sym_lut['T'] = 3;
  uint32_t nfa_trans[160];
  uint8_t dfa_next[320];
  uint8_t dfa_acc[64];
  uint32_t state_masks[64];

  const char *pats[9] = {
      "agggtaaa|tttaccct",
      "[cgt]gggtaaa|tttaccc[acg]",
      "a[act]ggtaaa|tttacc[agt]t",
      "ag[act]gtaaa|tttac[agt]ct",
      "agg[act]taaa|ttta[agt]cct",
      "aggg[acg]aaa|ttt[cgt]ccct",
      "agggt[cgt]aa|tt[acg]accct",
      "agggta[cgt]a|t[acg]taccct",
      "agggtaa[cgt]|[acg]ttaccct",
  };

  uint64_t t0 = clock_ns();
  size_t clean_len = strip_fasta(raw, init_len, buf_a);
  uint64_t h = FNV_OFFSET;
  h = fnv_u64(h, (uint64_t)init_len);
  h = fnv_u64(h, (uint64_t)clean_len);
  for (size_t p = 0; p < 9; p++) {
    h = fnv_u64(h, count_one_pattern(pats[p], buf_a, clean_len, sym_lut,
                                     nfa_trans, dfa_next, dfa_acc, state_masks));
  }
  size_t l1 = subst_1(buf_a, clean_len, buf_b);
  size_t l2 = subst_2(buf_b, l1, buf_a);
  size_t l3 = subst_3(buf_a, l2, buf_b);
  size_t l4 = subst_4(buf_b, l3, buf_a);
  size_t replaced_len = subst_5(buf_a, l4, buf_b);
  h = fnv_u64(h, (uint64_t)replaced_len);
  uint64_t t1 = clock_ns();

  printf("RESULT clbg09_regex_redux checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(raw);
  free(buf_a);
  free(buf_b);
  return 0;
}
