#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  WAVES = 60,
  CHUNKS_PER_WAVE = 2048,
  CHUNK_WORDS = 256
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

static uint64_t *make_chunk(uint64_t seed, size_t cid) {
  uint64_t *v = (uint64_t *)malloc(CHUNK_WORDS * sizeof(uint64_t));
  if (!v) abort();
  uint64_t st = seed ^ ((uint64_t)cid * 0x9e3779b97f4a7c15ULL);
  for (size_t i = 0; i < CHUNK_WORDS; i++) {
    st = (st * 0x517cc1b727220a95ULL + (uint64_t)i) ^ (st >> 23);
    v[i] = st;
  }
  return v;
}

static uint64_t stencil_triplet(const uint64_t *restrict a,
                                const uint64_t *restrict b,
                                const uint64_t *restrict c) {
  uint64_t acc = 0;
  for (size_t i = 0; i < CHUNK_WORDS; i++) {
    acc += (a[i] ^ (b[i] >> 3)) + (c[i] >> 7);
  }
  return acc;
}

static uint64_t run_wave(uint64_t wave_seed) {
  uint64_t **wave = (uint64_t **)malloc(CHUNKS_PER_WAVE * sizeof(uint64_t *));
  if (!wave) abort();
  for (size_t c = 0; c < CHUNKS_PER_WAVE; c++) {
    wave[c] = make_chunk(wave_seed, c);
  }
  uint64_t acc = 0;
  for (size_t c = 0; c < CHUNKS_PER_WAVE; c++) {
    size_t n1 = (c + 1) & (CHUNKS_PER_WAVE - 1);
    size_t n2 = (c + 17) & (CHUNKS_PER_WAVE - 1);
    uint64_t s = stencil_triplet(wave[c], wave[n1], wave[n2]);
    acc = (acc ^ s) * 0x100000001b3ULL + (uint64_t)c;
  }
  for (size_t c = 0; c < CHUNKS_PER_WAVE; c++) {
    free(wave[c]);
  }
  free(wave);
  return acc;
}

int main(void) {
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t w = 0; w < WAVES; w++) {
    uint64_t seed = splitmix64(h ^ ((uint64_t)w * 0x9e3779b97f4a7c15ULL));
    uint64_t wave_h = run_wave(seed);
    h = (h ^ wave_h ^ (uint64_t)w) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d46_slab_superblock_wave_64k checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
