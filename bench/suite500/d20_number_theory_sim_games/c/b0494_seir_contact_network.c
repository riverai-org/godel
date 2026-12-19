#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0494_seir_contact_network`): Age-structured SEIR
   stochastic epidemic simulator over a 16,384-person CSR contact network. */

enum {
  POP = 16384,
  DEG = 12,
  DAYS = 140,
  TRIALS = 6,
  S_SUSC = 0,
  S_EXP = 1,
  S_INF = 2,
  S_REC = 3
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

int main(void) {
  uint64_t t0 = clock_ns();
  uint8_t *age = malloc(POP);
  uint16_t *nbr = malloc(POP * DEG * sizeof(uint16_t));
  uint8_t *state = malloc(POP);
  uint8_t *nxt = malloc(POP);
  uint8_t *timer = malloc(POP);

  uint64_t rng = 0x9885e17001122334ULL;
  for (size_t i = 0; i < POP; i++) age[i] = (uint8_t)(i >> 12);
  for (size_t i = 0; i < POP; i++) {
    size_t stratum_base = (i >> 12) << 12;
    size_t row = i * DEG;
    for (size_t k = 0; k < DEG; k++) {
      rng = splitmix64(rng);
      size_t dst;
      if (k < 4) dst = stratum_base + ((i + k + 1) & 4095);
      else if (k < 9) dst = stratum_base + ((size_t)rng & 4095);
      else dst = (size_t)rng & (POP - 1);
      nbr[row + k] = (uint16_t)dst;
    }
  }

  static const uint64_t beta[4] = {42, 56, 48, 64};
  uint64_t checksum = FNV_OFFSET;
  for (size_t tr = 0; tr < TRIALS; tr++) {
    uint64_t vax = (uint64_t)tr * 8ULL;
    uint64_t srng = 0x98800001ULL + (uint64_t)tr * 0x9e3779b9ULL;
    for (size_t i = 0; i < POP; i++) {
      srng = splitmix64(srng);
      state[i] = (srng % 100ULL) < vax ? S_REC : S_SUSC;
      timer[i] = 0;
    }
    uint64_t s0 = 0x98800001ULL + (uint64_t)tr * 0x9e3779b9ULL;
    for (size_t k = 0; k < 24; k++) {
      size_t idx = (k * 677 + ((size_t)s0 & 255)) & (POP - 1);
      state[idx] = S_INF;
      timer[idx] = 6;
    }
    uint64_t peak_inf = 0, total_cases = 24, h = FNV_OFFSET;
    for (size_t day = 0; day < DAYS; day++) {
      memcpy(nxt, state, POP);
      uint64_t cur_inf = 0;
      for (size_t i = 0; i < POP; i++) {
        uint8_t st = state[i];
        if (st == S_EXP) {
          if (timer[i] <= 1) {
            nxt[i] = S_INF;
            srng = splitmix64(srng);
            timer[i] = (uint8_t)(5 + (srng % 5ULL));
          } else timer[i]--;
        } else if (st == S_INF) {
          cur_inf++;
          size_t row = i * DEG;
          for (size_t k = 0; k < DEG; k++) {
            size_t nb = nbr[row + k];
            if (state[nb] == S_SUSC && nxt[nb] == S_SUSC) {
              srng = splitmix64(srng);
              if ((srng & 1023ULL) < beta[age[nb]]) {
                nxt[nb] = S_EXP;
                timer[nb] = (uint8_t)(3 + ((srng >> 10) % 4ULL));
                total_cases++;
              }
            }
          }
          if (timer[i] <= 1) nxt[i] = S_REC;
          else timer[i]--;
        }
      }
      memcpy(state, nxt, POP);
      if (cur_inf > peak_inf) peak_inf = cur_inf;
      if ((day % 20) == 19) h = fnv_mix(h, cur_inf);
      if (cur_inf == 0 && day > 15) break;
    }
    checksum = fnv_mix(fnv_mix(fnv_mix(checksum, peak_inf), total_cases), h);
  }

  free(age);
  free(nbr);
  free(state);
  free(nxt);
  free(timer);
  uint64_t t1 = clock_ns();
  printf("RESULT b0494_seir_contact_network checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
