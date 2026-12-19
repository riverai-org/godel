#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_PIX = 65536, ROUNDS = 20 };

typedef struct { uint8_t r, g, b, a; } Rgba;

static inline size_t rgba_hash(Rgba p) {
  return ((size_t)p.r * 3 + (size_t)p.g * 5 + (size_t)p.b * 7 + (size_t)p.a * 11) & 63U;
}

static inline uint32_t rgba_pack(Rgba p) {
  return (uint32_t)p.r | ((uint32_t)p.g << 8) | ((uint32_t)p.b << 16) | ((uint32_t)p.a << 24);
}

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

static void fill_rgba_image(Rgba *restrict img, uint64_t seed0) {
  uint64_t rng = seed0;
  Rgba palette[16];
  for (size_t i = 0; i < 16; i++) {
    rng = splitmix64(rng);
    palette[i] = (Rgba){(uint8_t)rng, (uint8_t)(rng >> 8), (uint8_t)(rng >> 16), 255};
  }
  Rgba cur = palette[0];
  size_t i = 0;
  while (i < N_PIX) {
    rng = splitmix64(rng);
    uint64_t m = rng & 7ULL;
    if (m < 2) {
      size_t run = (size_t)((rng >> 4) & 15ULL) + 2;
      size_t lim = (i + run <= N_PIX) ? run : (N_PIX - i);
      for (size_t k = 0; k < lim; k++) img[i + k] = cur;
      i += lim;
    } else if (m < 4) {
      cur = palette[(rng >> 4) & 15ULL];
      img[i++] = cur;
    } else if (m < 6) {
      int32_t dr = (int32_t)((rng >> 4) & 3ULL) - 2;
      int32_t dg = (int32_t)((rng >> 6) & 3ULL) - 2;
      int32_t db = (int32_t)((rng >> 8) & 3ULL) - 2;
      cur = (Rgba){(uint8_t)((int32_t)cur.r + dr), (uint8_t)((int32_t)cur.g + dg),
                   (uint8_t)((int32_t)cur.b + db), cur.a};
      img[i++] = cur;
    } else {
      int32_t dg = (int32_t)((rng >> 4) & 31ULL) - 16;
      int32_t dr_dg = (int32_t)((rng >> 10) & 7ULL) - 4;
      int32_t db_dg = (int32_t)((rng >> 14) & 7ULL) - 4;
      cur = (Rgba){(uint8_t)((int32_t)cur.r + dg + dr_dg), (uint8_t)((int32_t)cur.g + dg),
                   (uint8_t)((int32_t)cur.b + dg + db_dg),
                   ((rng & 64ULL) == 0) ? 255 : (uint8_t)((rng >> 20) & 255ULL)};
      img[i++] = cur;
    }
  }
}

static size_t qoi_encode(const Rgba *restrict img, uint8_t *restrict out) {
  Rgba index[64];
  memset(index, 0, sizeof(index));
  Rgba prev = {0, 0, 0, 255};
  size_t run = 0, op = 0;

  for (size_t i = 0; i < N_PIX; i++) {
    Rgba px = img[i];
    if (rgba_pack(px) == rgba_pack(prev)) {
      run++;
      if (run == 62 || i + 1 == N_PIX) {
        out[op++] = (uint8_t)(0xc0U | (run - 1));
        run = 0;
      }
    } else {
      if (run > 0) {
        out[op++] = (uint8_t)(0xc0U | (run - 1));
        run = 0;
      }
      size_t idx = rgba_hash(px);
      if (rgba_pack(index[idx]) == rgba_pack(px)) {
        out[op++] = (uint8_t)idx;
      } else {
        index[idx] = px;
        if (px.a == prev.a) {
          int32_t vr = (int8_t)(px.r - prev.r);
          int32_t vg = (int8_t)(px.g - prev.g);
          int32_t vb = (int8_t)(px.b - prev.b);
          int32_t vg_r = vr - vg, vg_b = vb - vg;
          if (vr > -3 && vr < 2 && vg > -3 && vg < 2 && vb > -3 && vb < 2) {
            out[op++] = (uint8_t)(0x40 | ((vr + 2) << 4) | ((vg + 2) << 2) | (vb + 2));
          } else if (vg_r > -9 && vg_r < 8 && vg > -33 && vg < 32 && vg_b > -9 && vg_b < 8) {
            out[op++] = (uint8_t)(0x80 | (vg + 32));
            out[op++] = (uint8_t)(((vg_r + 8) << 4) | (vg_b + 8));
          } else {
            out[op++] = 0xfe;
            out[op++] = px.r;
            out[op++] = px.g;
            out[op++] = px.b;
          }
        } else {
          out[op++] = 0xff;
          out[op++] = px.r;
          out[op++] = px.g;
          out[op++] = px.b;
          out[op++] = px.a;
        }
      }
      prev = px;
    }
  }
  return op;
}

static void qoi_decode(const uint8_t *restrict comp, size_t clen, Rgba *restrict dst) {
  Rgba index[64];
  memset(index, 0, sizeof(index));
  Rgba px = {0, 0, 0, 255};
  size_t ip = 0, run = 0;

  for (size_t i = 0; i < N_PIX; i++) {
    if (run > 0) {
      run--;
    } else if (ip < clen) {
      uint8_t b1 = comp[ip++];
      if (b1 == 0xfe && ip + 3 <= clen) {
        px.r = comp[ip]; px.g = comp[ip + 1]; px.b = comp[ip + 2]; ip += 3;
        index[rgba_hash(px)] = px;
      } else if (b1 == 0xff && ip + 4 <= clen) {
        px.r = comp[ip]; px.g = comp[ip + 1]; px.b = comp[ip + 2]; px.a = comp[ip + 3]; ip += 4;
        index[rgba_hash(px)] = px;
      } else if ((b1 & 0xc0U) == 0x00U) {
        px = index[b1 & 63U];
      } else if ((b1 & 0xc0U) == 0x40U) {
        px.r = (uint8_t)((int32_t)px.r + ((int32_t)((b1 >> 4) & 3U) - 2));
        px.g = (uint8_t)((int32_t)px.g + ((int32_t)((b1 >> 2) & 3U) - 2));
        px.b = (uint8_t)((int32_t)px.b + ((int32_t)(b1 & 3U) - 2));
        index[rgba_hash(px)] = px;
      } else if ((b1 & 0xc0U) == 0x80U && ip < clen) {
        uint8_t b2 = comp[ip++];
        int32_t vg = (int32_t)(b1 & 0x3fU) - 32;
        px.r = (uint8_t)((int32_t)px.r + vg - 8 + (int32_t)((b2 >> 4) & 15U));
        px.g = (uint8_t)((int32_t)px.g + vg);
        px.b = (uint8_t)((int32_t)px.b + vg - 8 + (int32_t)(b2 & 15U));
        index[rgba_hash(px)] = px;
      } else if ((b1 & 0xc0U) == 0xc0U) {
        run = b1 & 0x3fU;
      }
    }
    dst[i] = px;
  }
}

int main(void) {
  Rgba *img = (Rgba *)malloc(N_PIX * sizeof(Rgba));
  Rgba *dst = (Rgba *)malloc(N_PIX * sizeof(Rgba));
  uint8_t *comp = (uint8_t *)malloc(N_PIX * 5 + 16);

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_rgba_image(img, 0x4040515162627373ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    size_t clen = qoi_encode(img, comp);
    qoi_decode(comp, clen, dst);
    uint64_t mis = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < N_PIX; i++) {
      uint32_t p = rgba_pack(dst[i]);
      if (p != rgba_pack(img[i])) mis++;
      bh = (bh ^ (uint64_t)p) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)clen ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0071_qoi_pixel_codec checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(img);
  free(dst);
  free(comp);
  return 0;
}
