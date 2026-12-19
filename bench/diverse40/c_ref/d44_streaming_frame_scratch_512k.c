#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  FRAMES = 250,
  MIN_WORDS = 24576,
  SPAN_WORDS = 57345
};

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

static inline size_t frame_words_for(size_t f) {
  return MIN_WORDS + (f * 9973U) % SPAN_WORDS;
}

static uint64_t *decode_frame(size_t nwords, uint64_t seed,
                              const uint64_t *restrict win0, size_t wlen) {
  uint64_t *dec = (uint64_t *)malloc(nwords * sizeof(uint64_t));
  if (!dec) abort();
  uint64_t state = seed;
  size_t w_idx = 0;
  for (size_t i = 0; i < nwords; i++) {
    state = (state * 0x517cc1b727220a95ULL + (uint64_t)i) ^ (win0[w_idx] >> 9);
    dec[i] = state;
    if (++w_idx == wlen) w_idx = 0;
  }
  return dec;
}

static uint64_t *filter_window_frame(size_t nwords,
                                     const uint64_t *restrict dec, size_t dlen,
                                     const uint64_t *restrict win0, size_t w0len,
                                     const uint64_t *restrict win1, size_t w1len) {
  uint64_t *out = (uint64_t *)malloc(nwords * sizeof(uint64_t));
  if (!out) abort();
  size_t di = 0, w0i = 0, w1i = 0;
  for (size_t i = 0; i < nwords; i++) {
    uint64_t a = dec[di];
    uint64_t b = win0[w0i];
    uint64_t c = win1[w1i];
    out[i] = (a + (b >> 3)) ^ (c * 3ULL);
    if (++di == dlen) di = 0;
    if (++w0i == w0len) w0i = 0;
    if (++w1i == w1len) w1i = 0;
  }
  return out;
}

int main(void) {
  uint64_t *win0 = (uint64_t *)malloc(MIN_WORDS * sizeof(uint64_t));
  uint64_t *win1 = (uint64_t *)malloc(MIN_WORDS * sizeof(uint64_t));
  if (!win0 || !win1) abort();
  size_t w0len = MIN_WORDS, w1len = MIN_WORDS;
  uint64_t rng = 0x44f4a3e012345678ULL;
  for (size_t i = 0; i < MIN_WORDS; i++) {
    rng = splitmix64(rng + (uint64_t)i);
    win0[i] = rng;
    win1[i] = rng ^ 0xa5a5a5a55a5a5a5aULL;
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t f = 0; f < FRAMES; f++) {
    size_t dec_n = frame_words_for(f);
    size_t scr_n = frame_words_for(f + 7);
    uint64_t seed = splitmix64(h ^ (uint64_t)f);
    uint64_t *dec = decode_frame(dec_n, seed, win0, w0len);
    uint64_t *scr = filter_window_frame(scr_n, dec, dec_n, win0, w0len, win1, w1len);
    size_t zlen = dec_n < scr_n ? dec_n : scr_n;
    uint64_t dot_part = 0;
    for (size_t i = 0; i < zlen; i++) {
      dot_part += dec[i] ^ (scr[i] * 0x9e3779b97f4a7c15ULL);
    }
    uint64_t s_out = 0, x_out = 0;
    for (size_t i = 0; i < scr_n; i++) {
      uint64_t x = scr[i];
      s_out += x;
      x_out ^= (x >> 15);
    }
    uint64_t red = dot_part ^ s_out ^ (x_out << 5);
    h = (h ^ red ^ (uint64_t)dec_n ^ ((uint64_t)scr_n << 17)) * 0x100000001b3ULL;
    free(dec);
    free(win0);
    win0 = win1;
    w0len = w1len;
    win1 = scr;
    w1len = scr_n;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d44_streaming_frame_scratch_512k checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(win0);
  free(win1);
  return 0;
}
