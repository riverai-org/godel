#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

/* Suite500 Domain 20 (`b0480_pollard_rho_brent`): 64-bit integer factorizer
   combining Brent's cycle-finding Pollard Rho with 128-step batched GCD
   accumulation and 64-bit Montgomery arithmetic. */

enum { NUM_TARGETS = 300 };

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

static inline uint64_t gcd64(uint64_t a, uint64_t b) {
  while (b != 0ULL) {
    uint64_t r = a % b;
    a = b;
    b = r;
  }
  return a;
}

typedef struct {
  uint64_t n;
  uint64_t n_inv;
  uint64_t r2;
} Mont64;

static Mont64 mont64_new(uint64_t n) {
  uint64_t inv = 1ULL;
  for (int i = 0; i < 6; i++) inv *= (2ULL - n * inv);
  uint64_t n_inv = 0ULL - inv;
  uint64_t r = (0ULL - n) % n;
  for (int i = 0; i < 64; i++) {
    uint64_t dbl = r << 1;
    bool ov = (r >> 63) != 0ULL;
    r = (ov || dbl >= n) ? (dbl - n) : dbl;
  }
  Mont64 m = {n, n_inv, r};
  return m;
}

static inline uint64_t mont64_mul(Mont64 m, uint64_t a, uint64_t b) {
  unsigned __int128 p = (unsigned __int128)a * (unsigned __int128)b;
  uint64_t lo = (uint64_t)p;
  uint64_t hi = (uint64_t)(p >> 64);
  uint64_t q = lo * m.n_inv;
  unsigned __int128 mq = (unsigned __int128)q * (unsigned __int128)m.n;
  uint64_t mlo = (uint64_t)mq;
  uint64_t mhi = (uint64_t)(mq >> 64);
  uint64_t carry = (lo + mlo < lo) ? 1ULL : 0ULL;
  uint64_t t = hi + mhi + carry;
  bool ov = (t < hi) || (carry == 1ULL && hi + mhi == 0xffffffffffffffffULL);
  return (ov || t >= m.n) ? (t - m.n) : t;
}

static inline uint64_t mont64_to(Mont64 m, uint64_t a) { return mont64_mul(m, a % m.n, m.r2); }

static inline uint64_t mont64_add(Mont64 m, uint64_t a, uint64_t b) {
  uint64_t s = a + b;
  return (s < a || s >= m.n) ? (s - m.n) : s;
}

static inline uint64_t abs_diff64(uint64_t a, uint64_t b) { return a >= b ? a - b : b - a; }

static uint64_t mont64_pow(Mont64 m, uint64_t base_m, uint64_t e) {
  uint64_t acc = mont64_to(m, 1ULL);
  uint64_t b = base_m;
  while (e != 0ULL) {
    if (e & 1ULL) acc = mont64_mul(m, acc, b);
    b = mont64_mul(m, b, b);
    e >>= 1;
  }
  return acc;
}

static bool is_prime64(uint64_t n) {
  if (n < 2ULL) return false;
  static const uint64_t small[9] = {2, 3, 5, 7, 11, 13, 17, 19, 23};
  for (int i = 0; i < 9; i++) {
    if (n == small[i]) return true;
    if ((n % small[i]) == 0ULL) return false;
  }
  Mont64 m = mont64_new(n);
  uint64_t d = n - 1ULL;
  uint32_t s = 0;
  while ((d & 1ULL) == 0ULL) {
    d >>= 1;
    s++;
  }
  uint64_t one = mont64_to(m, 1ULL);
  uint64_t neg_one = mont64_to(m, n - 1ULL);
  static const uint64_t bases[7] = {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
  for (int i = 0; i < 7; i++) {
    uint64_t a = bases[i] % n;
    if (a == 0ULL) continue;
    uint64_t x = mont64_pow(m, mont64_to(m, a), d);
    if (x == one || x == neg_one) continue;
    bool comp = true;
    for (uint32_t r = 1; r < s; r++) {
      x = mont64_mul(m, x, x);
      if (x == neg_one) {
        comp = false;
        break;
      }
    }
    if (comp) return false;
  }
  return true;
}

static uint64_t pollard_brent(uint64_t n) {
  if ((n & 1ULL) == 0ULL) return 2ULL;
  if ((n % 3ULL) == 0ULL) return 3ULL;
  Mont64 m = mont64_new(n);
  uint64_t one_m = mont64_to(m, 1ULL);
  uint64_t c_val = 1ULL;
  for (int attempt = 0; attempt < 32; attempt++) {
    uint64_t c_m = mont64_to(m, c_val);
    uint64_t y = mont64_to(m, 2ULL + c_val);
    size_t r = 1;
    uint64_t q = one_m, g = 1ULL, x = y, ys = y;
    while (g == 1ULL) {
      x = y;
      for (size_t i = 0; i < r; i++) y = mont64_add(m, mont64_mul(m, y, y), c_m);
      size_t k = 0;
      while (k < r && g == 1ULL) {
        ys = y;
        size_t batch = (r - k < 128) ? (r - k) : 128;
        for (size_t i = 0; i < batch; i++) {
          y = mont64_add(m, mont64_mul(m, y, y), c_m);
          q = mont64_mul(m, q, abs_diff64(x, y));
        }
        g = gcd64(q, n);
        k += batch;
      }
      r <<= 1;
    }
    if (g == n) {
      g = 1ULL;
      while (g == 1ULL) {
        ys = mont64_add(m, mont64_mul(m, ys, ys), c_m);
        g = gcd64(abs_diff64(x, ys), n);
      }
    }
    if (g > 1ULL && g < n) return g;
    c_val += 2ULL;
  }
  return n;
}

static size_t factor_all(uint64_t n, uint64_t *restrict stack, uint64_t *restrict factors) {
  size_t sp = 0, nf = 0;
  static const uint64_t small[10] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29};
  for (int i = 0; i < 10; i++) {
    uint64_t p = small[i];
    while ((n % p) == 0ULL) {
      factors[nf++] = p;
      n /= p;
    }
  }
  if (n > 1ULL) stack[sp++] = n;
  while (sp > 0) {
    uint64_t cur = stack[--sp];
    if (cur <= 1ULL) continue;
    if (is_prime64(cur)) {
      factors[nf++] = cur;
    } else {
      uint64_t d = pollard_brent(cur);
      stack[sp++] = d;
      stack[sp++] = cur / d;
    }
  }
  for (size_t i = 1; i < nf; i++) {
    uint64_t key = factors[i];
    size_t j = i;
    while (j > 0 && factors[j - 1] > key) {
      factors[j] = factors[j - 1];
      j--;
    }
    factors[j] = key;
  }
  return nf;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t stack[64], factors[64];
  uint64_t rng = 0x954b7e47c0ffee11ULL;
  uint64_t checksum = FNV_OFFSET;
  uint64_t total_factors = 0;

  for (size_t i = 0; i < NUM_TARGETS; i++) {
    rng = splitmix64(rng);
    uint64_t n;
    if ((i % 3) == 0) {
      uint64_t p = (rng & 0x0fffffffULL) | 0x08000001ULL;
      while (!is_prime64(p)) p += 2ULL;
      rng = splitmix64(rng);
      uint64_t q = (rng & 0x0fffffffULL) | 0x08000001ULL;
      while (!is_prime64(q)) q += 2ULL;
      n = p * q;
    } else {
      n = (rng & 0x00ffffffffffffffULL) | 0x0080000000000001ULL;
    }
    size_t nf = factor_all(n, stack, factors);
    total_factors += (uint64_t)nf;
    uint64_t prod = 1ULL;
    for (size_t j = 0; j < nf; j++) {
      prod *= factors[j];
      checksum = fnv_mix(checksum, factors[j]);
    }
    checksum = fnv_mix(checksum, prod == n ? 1ULL : 0ULL);
  }
  checksum = fnv_mix(checksum, total_factors);

  uint64_t t1 = clock_ns();
  printf("RESULT b0480_pollard_rho_brent checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
