#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { SAMPLES = 393216 };
static const double PI = 3.14159265358979323846;
static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline double f64_of_bits(uint64_t b) {
  double d;
  memcpy(&d, &b, sizeof(d));
  return d;
}

static inline uint64_t f64_to_bits(double d) {
  uint64_t b;
  memcpy(&b, &d, sizeof(b));
  return b;
}

static inline uint64_t q_i64(double v, double scale) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v * scale + f64_of_bits(mb);
  return (uint64_t)(int64_t)(f64_to_bits(sh) - mb);
}

static inline int32_t round_i32(double v) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v + f64_of_bits(mb);
  return (int32_t)(int64_t)(f64_to_bits(sh) - mb);
}

static inline uint8_t mulaw_encode(int32_t pcm0) {
  uint32_t sign = (pcm0 < 0) ? 0x80U : 0U;
  int32_t mag = (pcm0 < 0) ? -pcm0 : pcm0;
  if (mag > 32635) mag = 32635;
  mag += 132;
  uint32_t exp_v = 0U;
  for (uint32_t e = 0; e < 7U; e++) {
    if (((uint32_t)mag & (1U << (14U - e))) != 0U) {
      exp_v = 7U - e;
      break;
    }
  }
  uint32_t mant = ((uint32_t)mag >> (exp_v + 3U)) & 0x0fU;
  return (uint8_t)((sign | (exp_v << 4) | mant) ^ 0xffU);
}

static inline int32_t mulaw_decode(uint8_t code) {
  uint32_t c = (uint32_t)code ^ 0xffU;
  uint32_t sign = c & 0x80U, exp_v = (c >> 4) & 7U, mant = c & 0x0fU;
  uint32_t t = (((mant << 3) | 0x84U) << exp_v) - 132U;
  return sign ? -(int32_t)t : (int32_t)t;
}

static inline uint8_t alaw_encode(int32_t pcm0) {
  uint32_t sign = (pcm0 < 0) ? 0x80U : 0U;
  int32_t mag = (pcm0 < 0) ? -pcm0 : pcm0;
  if (mag > 32767) mag = 32767;
  uint32_t comp;
  if (mag >= 256) {
    uint32_t exp_v = 7U;
    for (uint32_t e = 0; e < 7U; e++) {
      if (((uint32_t)mag & (1U << (14U - e))) != 0U) {
        exp_v = 7U - e;
        break;
      }
    }
    uint32_t mant = ((uint32_t)mag >> (exp_v + 3U)) & 0x0fU;
    comp = (exp_v << 4) | mant;
  } else {
    comp = ((uint32_t)mag >> 4) & 0x0fU;
  }
  return (uint8_t)((sign | comp) ^ 0x55U);
}

static inline int32_t alaw_decode(uint8_t code) {
  uint32_t c = (uint32_t)code ^ 0x55U;
  uint32_t sign = c & 0x80U, exp_v = (c >> 4) & 7U, mant = c & 0x0fU;
  uint32_t t = (exp_v == 0U) ? ((mant << 4) | 8U) : (((mant << 4) | 0x108U) << (exp_v - 1U));
  return sign ? -(int32_t)t : (int32_t)t;
}

int main(void) {
  uint64_t t0 = clock_ns();
  double *buf = (double *)malloc(SAMPLES * sizeof(double));
  for (size_t i = 0; i < SAMPLES; i++) {
    double t = (double)i / 48000.0;
    double env_mod = 0.15 + 0.85 * (0.5 + 0.5 * sin(2.0 * PI * 1.5 * t));
    buf[i] = env_mod * (0.7 * sin(2.0 * PI * 440.0 * t) + 0.4 * sin(2.0 * PI * 1100.0 * t));
  }
  const double thresh_db = -14.0, knee_db = 6.0, half_knee = 3.0;
  const double slope = 1.0 - 0.25;
  const double ln10_20 = 0.11512925464970229;
  const double db_scale = 8.685889638065035;
  const double makeup_lin = exp(4.5 * ln10_20);
  const double atk_c = exp(-1.0 / (0.005 * 48000.0));
  const double rel_c = exp(-1.0 / (0.080 * 48000.0));
  double env = 0.0;
  uint64_t clipped = 0;
  for (size_t i = 0; i < SAMPLES; i++) {
    double x = buf[i], level = fabs(x);
    double c = (level > env) ? atk_c : rel_c;
    env = c * env + (1.0 - c) * level;
    double over = db_scale * log(env + 1e-6) - thresh_db;
    double gr_db = 0.0;
    if (over >= half_knee) {
      gr_db = -slope * over;
    } else if (over > -half_knee) {
      double z = over + half_knee;
      gr_db = -slope * z * z / (2.0 * knee_db);
    }
    double y = x * exp(gr_db * ln10_20) * makeup_lin;
    if (y > 0.98) {
      y = 0.98;
      clipped++;
    } else if (y < -0.98) {
      y = -0.98;
      clipped++;
    }
    buf[i] = y;
  }
  uint64_t mu_err = 0, al_err = 0, h = FNV_OFFSET ^ clipped;
  for (size_t i = 0; i < SAMPLES; i++) {
    int32_t pcm = round_i32(buf[i] * 32000.0);
    uint8_t mc = mulaw_encode(pcm), ac = alaw_encode(pcm);
    int32_t dm = pcm - mulaw_decode(mc), da = pcm - alaw_decode(ac);
    mu_err += (uint64_t)(dm < 0 ? -dm : dm);
    al_err += (uint64_t)(da < 0 ? -da : da);
    if ((i & 4095U) == 0U) {
      h = (h ^ (uint64_t)mc ^ ((uint64_t)ac << 8) ^ q_i64(buf[i], 10000.0)) * FNV_PRIME;
    }
  }
  h = (h ^ mu_err ^ al_err) * FNV_PRIME;
  uint64_t t1 = clock_ns();
  printf("RESULT b0233_mulaw_alaw_compressor checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(buf);
  return 0;
}
