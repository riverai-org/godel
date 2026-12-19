#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t now_ns(void) {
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

static inline float f32_of_bits(uint32_t b) {
  float f;
  memcpy(&f, &b, sizeof(f));
  return f;
}

static inline double u64_to_unit_f64(uint64_t u) {
  uint64_t frac = u & 0x000fffffffffffffULL;
  return f64_of_bits(0x3ff0000000000000ULL | frac) - 1.0;
}

static inline float u64_to_unit_f32(uint64_t u) {
  uint32_t frac = (uint32_t)(u & 0x007fffffULL);
  return f32_of_bits(0x3f800000U | frac) - 1.0f;
}

static inline uint64_t quantize_f64_e3(double v) {
  double scaled = v * 1000.0;
  uint64_t magic_bits = 0x4338000000000000ULL;
  double shifted = scaled + f64_of_bits(magic_bits);
  return f64_to_bits(shifted) - magic_bits;
}

static inline uint32_t f32_to_bits(float f) {
  uint32_t b;
  memcpy(&b, &f, sizeof(b));
  return b;
}

static inline uint64_t quantize_f32_e1(float v) {
  float scaled = v * 0.5f;
  uint32_t magic_bits = 0x4b400000U;
  float shifted = scaled + f32_of_bits(magic_bits);
  return (uint64_t)(f32_to_bits(shifted) - magic_bits);
}

// 1. dot_f32 (standard idiomatic C99)
__attribute__((noinline))
static float k_dot_f32(const float *restrict a, const float *restrict b, size_t n) {
  float acc = 0.0f;
  for (size_t i = 0; i < n; i++) {
    acc += a[i] * b[i];
  }
  return acc;
}

// 2. l2_distance_f64 (standard idiomatic C99)
__attribute__((noinline))
static double k_l2_distance_f64(const double *restrict a, const double *restrict b, size_t n) {
  double acc = 0.0;
  for (size_t i = 0; i < n; i++) {
    double d = a[i] - b[i];
    acc += d * d;
  }
  return acc;
}

// 3. sum_max_count_tuple (3 consecutive reductions as written in seq_bench.gl)
typedef struct { uint32_t s, m, x; } SmxTuple;

__attribute__((noinline))
static SmxTuple k_sum_max_count_tuple(const uint32_t *restrict xs, size_t n) {
  uint32_t s = 0;
  for (size_t i = 0; i < n; i++) s += xs[i];
  uint32_t m = 0;
  for (size_t i = 0; i < n; i++) if (xs[i] > m) m = xs[i];
  uint32_t x = 0;
  for (size_t i = 0; i < n; i++) x ^= xs[i];
  SmxTuple t = { s, m, x };
  return t;
}

// 4. filter_map_compact_u64 (functional allocating C counterpart: alloc out, filter-map, free xs)
typedef struct { uint64_t *ptr; size_t len; } U64Vec;

__attribute__((noinline))
static U64Vec k_filter_map_compact_u64(U64Vec xs) {
  uint64_t *out = (uint64_t *)malloc(xs.len * sizeof(uint64_t));
  size_t w = 0;
  for (size_t i = 0; i < xs.len; i++) {
    uint64_t x = xs.ptr[i];
    if ((x & 3ULL) != 0) {
      out[w++] = x * 3ULL + 1ULL;
    }
  }
  free(xs.ptr);
  U64Vec res = { out, w };
  return res;
}

// 5. axpy_zip_map (standard C99 — without restrict, mirrors slice args without alias proofs)
__attribute__((noinline))
static void k_axpy_zip_map(float *y, const float *x, size_t n, float alpha) {
  for (size_t i = 0; i < n; i++) {
    y[i] = alpha * x[i] + y[i];
  }
}

// 6. byte_escape_count (standard idiomatic C99)
__attribute__((noinline))
static uint64_t k_byte_escape_count(const uint8_t *restrict xs, size_t n) {
  uint64_t c = 0;
  for (size_t i = 0; i < n; i++) {
    uint8_t b = xs[i];
    if (b == '<' || b == '>' || b == '&' || b == '"') {
      c += 1;
    }
  }
  return c;
}

// 7. spectral_row_reduce (row-wise dot products)
__attribute__((noinline))
static void k_spectral_row_reduce(const double *restrict mat, const double *restrict x,
                                  double *restrict out, size_t rows, size_t cols) {
  for (size_t r = 0; r < rows; r++) {
    const double *row = mat + r * cols;
    double acc = 0.0;
    for (size_t c = 0; c < cols; c++) {
      acc += row[c] * x[c];
    }
    out[r] = acc;
  }
}

// 8. histogram_4way (standard single-bank C histogram vs 4-way chunks_exact)
__attribute__((noinline))
static uint64_t k_histogram_4way(const uint8_t *restrict xs, size_t n,
                                 uint32_t *restrict h0, uint32_t *restrict h1,
                                 uint32_t *restrict h2, uint32_t *restrict h3) {
  memset(h0, 0, 256 * sizeof(uint32_t));
  memset(h1, 0, 256 * sizeof(uint32_t));
  memset(h2, 0, 256 * sizeof(uint32_t));
  memset(h3, 0, 256 * sizeof(uint32_t));
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    h0[xs[i]] += 1;
    h1[xs[i + 1]] += 1;
    h2[xs[i + 2]] += 1;
    h3[xs[i + 3]] += 1;
  }
  for (; i < n; i++) h0[xs[i]] += 1;
  uint64_t total = 0;
  for (size_t k = 0; k < 256; k++) {
    uint32_t c = h0[k] + h1[k] + h2[k] + h3[k];
    h0[k] = c;
    total += (uint64_t)c * (uint64_t)(k + 1);
  }
  return total;
}

int main(void) {
  uint64_t rng = 0x123456789abcdef0ULL;

  // 1. dot_f32
  const size_t n_f32 = 65536;
  float *fa = (float *)malloc(n_f32 * sizeof(float));
  float *fb = (float *)malloc(n_f32 * sizeof(float));
  float *fy = (float *)malloc(n_f32 * sizeof(float));
  for (size_t i = 0; i < n_f32; i++) {
    rng = splitmix64(rng);
    float va = u64_to_unit_f32(rng);
    rng = splitmix64(rng);
    float vb = u64_to_unit_f32(rng);
    fa[i] = va;
    fb[i] = vb;
    fy[i] = va;
  }
  uint64_t t0_1 = now_ns();
  float acc_dot = 0.0f;
  for (int r = 0; r < 4000; r++) {
    __asm__ volatile("" :: "r"(fa), "r"(fb) : "memory");
    acc_dot += k_dot_f32(fa, fb, n_f32);
  }
  uint64_t t1_1 = now_ns();
  printf("RESULT dot_f32 checksum=%llu ns=%llu\n",
         (unsigned long long)quantize_f32_e1(acc_dot), (unsigned long long)(t1_1 - t0_1));

  // 2. l2_distance_f64
  const size_t n_f64 = 32768;
  double *da = (double *)malloc(n_f64 * sizeof(double));
  double *db = (double *)malloc(n_f64 * sizeof(double));
  for (size_t i = 0; i < n_f64; i++) {
    rng = splitmix64(rng);
    da[i] = u64_to_unit_f64(rng);
    rng = splitmix64(rng);
    db[i] = u64_to_unit_f64(rng);
  }
  uint64_t t0_2 = now_ns();
  double acc_l2 = 0.0;
  for (int r = 0; r < 4000; r++) {
    __asm__ volatile("" :: "r"(da), "r"(db) : "memory");
    acc_l2 += k_l2_distance_f64(da, db, n_f64);
  }
  uint64_t t1_2 = now_ns();
  printf("RESULT l2_distance_f64 checksum=%llu ns=%llu\n",
         (unsigned long long)quantize_f64_e3(acc_l2), (unsigned long long)(t1_2 - t0_2));

  // 3. sum_max_count_tuple
  uint32_t *u32s = (uint32_t *)malloc(n_f32 * sizeof(uint32_t));
  for (size_t i = 0; i < n_f32; i++) {
    rng = splitmix64(rng);
    u32s[i] = (uint32_t)(rng & 0xffffffffULL);
  }
  uint64_t t0_3 = now_ns();
  uint64_t acc_smx = 0;
  for (int r = 0; r < 4000; r++) {
    __asm__ volatile("" :: "r"(u32s) : "memory");
    SmxTuple t = k_sum_max_count_tuple(u32s, n_f32);
    acc_smx = (acc_smx + (uint64_t)t.s) ^ ((uint64_t)t.m << 16) ^ (uint64_t)t.x;
  }
  uint64_t t1_3 = now_ns();
  printf("RESULT sum_max_count_tuple checksum=%llu ns=%llu\n",
         (unsigned long long)acc_smx, (unsigned long long)(t1_3 - t0_3));

  // 4. filter_map_compact_u64
  uint64_t *src_u64 = (uint64_t *)malloc(n_f32 * sizeof(uint64_t));
  for (size_t i = 0; i < n_f32; i++) {
    rng = splitmix64(rng);
    src_u64[i] = rng;
  }
  uint64_t fm_ns = 0, fm_chk = 0;
  for (int r = 0; r < 1000; r++) {
    uint64_t *buf = (uint64_t *)malloc(n_f32 * sizeof(uint64_t));
    memcpy(buf, src_u64, n_f32 * sizeof(uint64_t));
    U64Vec work = { buf, n_f32 };
    uint64_t tf0 = now_ns();
    work = k_filter_map_compact_u64(work);
    uint64_t tf1 = now_ns();
    fm_ns += (tf1 - tf0);
    if (work.len > 0) fm_chk += (uint64_t)work.len + work.ptr[0] + work.ptr[work.len - 1];
    free(work.ptr);
  }
  printf("RESULT filter_map_compact_u64 checksum=%llu ns=%llu\n",
         (unsigned long long)fm_chk, (unsigned long long)fm_ns);

  // 5. axpy_zip_map
  uint64_t t0_5 = now_ns();
  for (int r = 0; r < 4000; r++) k_axpy_zip_map(fy, fb, n_f32, 0.0001f);
  uint64_t t1_5 = now_ns();
  float ay_sum = 0.0f;
  for (size_t i = 0; i < n_f32; i++) ay_sum += fy[i];
  printf("RESULT axpy_zip_map checksum=%llu ns=%llu\n",
         (unsigned long long)quantize_f32_e1(ay_sum), (unsigned long long)(t1_5 - t0_5));

  // 6. byte_escape_count
  const size_t n_bytes = 131072;
  uint8_t *text = (uint8_t *)malloc(n_bytes);
  for (size_t i = 0; i < n_bytes; i++) {
    rng = splitmix64(rng);
    size_t r = (size_t)(rng & 31ULL);
    text[i] = (r == 0) ? '<' : (r == 1) ? '>' : (r == 2) ? '&' : (r == 3) ? '"' : (uint8_t)('a' + (i & 15));
  }
  uint64_t t0_6 = now_ns();
  uint64_t esc_total = 0;
  for (int r = 0; r < 4000; r++) {
    __asm__ volatile("" :: "r"(text) : "memory");
    esc_total += k_byte_escape_count(text, n_bytes);
  }
  uint64_t t1_6 = now_ns();
  printf("RESULT byte_escape_count checksum=%llu ns=%llu\n",
         (unsigned long long)esc_total, (unsigned long long)(t1_6 - t0_6));

  // 7. spectral_row_reduce
  const size_t rows = 256, cols = 256;
  double *mat = (double *)malloc(rows * cols * sizeof(double));
  for (size_t i = 0; i < rows * cols; i++) {
    rng = splitmix64(rng);
    mat[i] = u64_to_unit_f64(rng);
  }
  double *xv = (double *)malloc(cols * sizeof(double));
  double *yv = (double *)calloc(rows, sizeof(double));
  for (size_t i = 0; i < cols; i++) {
    rng = splitmix64(rng);
    xv[i] = u64_to_unit_f64(rng);
  }
  uint64_t t0_7 = now_ns();
  double sp_acc = 0.0;
  for (int r = 0; r < 2000; r++) {
    k_spectral_row_reduce(mat, xv, yv, rows, cols);
    sp_acc += yv[0] + yv[rows - 1];
  }
  uint64_t t1_7 = now_ns();
  printf("RESULT spectral_row_reduce checksum=%llu ns=%llu\n",
         (unsigned long long)quantize_f64_e3(sp_acc), (unsigned long long)(t1_7 - t0_7));

  // 8. histogram_4way
  uint32_t h0[256], h1[256], h2[256], h3[256];
  uint64_t t0_8 = now_ns();
  uint64_t h_acc = 0;
  for (int r = 0; r < 2000; r++) h_acc += k_histogram_4way(text, n_bytes, h0, h1, h2, h3);
  uint64_t t1_8 = now_ns();
  printf("RESULT histogram_4way checksum=%llu ns=%llu\n",
         (unsigned long long)h_acc, (unsigned long long)(t1_8 - t0_8));

  free(fa); free(fb); free(fy); free(da); free(db);
  free(u32s); free(src_u64); free(text); free(mat); free(xv); free(yv);
  return 0;
}
