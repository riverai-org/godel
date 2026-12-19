#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NBOX = 2048, ROUNDS = 8 };
static const double IOU_THRESH = 0.45;
static const double SIGMA = 0.5;
static const double SCORE_MIN = 0.05;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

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

static inline uint64_t quantize_e4(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic = f64_of_bits(magic_bits);
  double sh = v * 10000.0 + magic;
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

typedef struct {
  double x1, y1, x2, y2, score;
  uint32_t cls;
} Box;

static inline double box_iou(Box a, Box b) {
  double ix1 = (a.x1 > b.x1) ? a.x1 : b.x1;
  double iy1 = (a.y1 > b.y1) ? a.y1 : b.y1;
  double ix2 = (a.x2 < b.x2) ? a.x2 : b.x2;
  double iy2 = (a.y2 < b.y2) ? a.y2 : b.y2;
  double iw = (ix2 > ix1) ? (ix2 - ix1) : 0.0;
  double ih = (iy2 > iy1) ? (iy2 - iy1) : 0.0;
  double inter = iw * ih;
  if (inter <= 0.0) return 0.0;
  double uni = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return (uni > 0.0) ? (inter / uni) : 0.0;
}

static void init_boxes(Box *restrict boxes, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < NBOX; i++) {
    size_t cluster = i % 32;
    double cx = (double)((cluster % 8) * 120 + 60);
    double cy = (double)((cluster / 8) * 120 + 60);
    rng = splitmix64(rng);
    double dx = ((double)(int64_t)(rng & 127ULL) - 64.0) * 0.65;
    rng = splitmix64(rng);
    double dy = ((double)(int64_t)(rng & 127ULL) - 64.0) * 0.65;
    rng = splitmix64(rng);
    double w = 40.0 + (double)(int64_t)(rng & 63ULL) * 1.1;
    rng = splitmix64(rng);
    double h = 40.0 + (double)(int64_t)(rng & 63ULL) * 1.1;
    rng = splitmix64(rng);
    double sc = 0.06 + (double)(int64_t)(rng & 4095ULL) * (0.93 / 4096.0);
    uint32_t cls = (uint32_t)((i / 32) % 4);
    boxes[i] = (Box){cx + dx, cy + dy, cx + dx + w, cy + dy + h, sc, cls};
  }
}

static void sort_boxes_desc(Box *restrict arr, size_t n) {
  if (n <= 1) return;
  for (size_t start = n / 2; start > 0;) {
    start--;
    size_t root = start;
    while (root * 2 + 1 < n) {
      size_t left = root * 2 + 1, smallest = root;
      if (arr[left].score < arr[smallest].score) smallest = left;
      if (left + 1 < n && arr[left + 1].score < arr[smallest].score) smallest = left + 1;
      if (smallest == root) break;
      Box tmp = arr[root]; arr[root] = arr[smallest]; arr[smallest] = tmp;
      root = smallest;
    }
  }
  for (size_t end = n; end > 1;) {
    end--;
    Box tmp = arr[0]; arr[0] = arr[end]; arr[end] = tmp;
    size_t root = 0;
    while (root * 2 + 1 < end) {
      size_t left = root * 2 + 1, smallest = root;
      if (arr[left].score < arr[smallest].score) smallest = left;
      if (left + 1 < end && arr[left + 1].score < arr[smallest].score) smallest = left + 1;
      if (smallest == root) break;
      Box sw = arr[root]; arr[root] = arr[smallest]; arr[smallest] = sw;
      root = smallest;
    }
  }
}

static void run_hard_nms(const Box *restrict boxes, uint8_t *restrict suppressed,
                         size_t *out_kept, uint64_t *out_h) {
  memset(suppressed, 0, NBOX);
  size_t kept = 0;
  uint64_t h = FNV_OFFSET;
  for (size_t i = 0; i < NBOX; i++) {
    if (!suppressed[i]) {
      Box bi = boxes[i];
      kept++;
      h = fnv_u64(h, quantize_e4(bi.score));
      h = fnv_u64(h, (uint64_t)bi.cls);
      for (size_t j = i + 1; j < NBOX; j++) {
        if (!suppressed[j] && boxes[j].cls == bi.cls && box_iou(bi, boxes[j]) > IOU_THRESH) {
          suppressed[j] = 1;
        }
      }
    }
  }
  *out_kept = kept;
  *out_h = h;
}

static void run_soft_nms(Box *restrict work, size_t *out_kept, uint64_t *out_h) {
  size_t kept = 0;
  uint64_t h = FNV_OFFSET;
  const double inv_sigma = 1.0 / SIGMA;
  for (size_t i = 0; i < NBOX; i++) {
    size_t best = i;
    double best_sc = work[i].score;
    for (size_t j = i + 1; j < NBOX; j++) {
      if (work[j].score > best_sc) {
        best_sc = work[j].score;
        best = j;
      }
    }
    if (best_sc < SCORE_MIN) break;
    Box tmp = work[i]; work[i] = work[best]; work[best] = tmp;
    Box bi = work[i];
    kept++;
    h = fnv_u64(h, quantize_e4(bi.score));
    for (size_t j = i + 1; j < NBOX; j++) {
      if (work[j].cls == bi.cls && work[j].score >= SCORE_MIN) {
        double iou = box_iou(bi, work[j]);
        if (iou > 0.0) work[j].score *= exp((-iou * iou) * inv_sigma);
      }
    }
  }
  *out_kept = kept;
  *out_h = h;
}

int main(void) {
  Box *boxes = (Box *)calloc(NBOX, sizeof(Box));
  Box *work = (Box *)calloc(NBOX, sizeof(Box));
  uint8_t *suppressed = (uint8_t *)calloc(NBOX, sizeof(uint8_t));
  if (!boxes || !work || !suppressed) return 1;

  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    init_boxes(boxes, 0x6720a05000001111ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    sort_boxes_desc(boxes, NBOX);
    size_t k1 = 0, k2 = 0;
    uint64_t h1 = 0, h2 = 0;
    run_hard_nms(boxes, suppressed, &k1, &h1);
    memcpy(work, boxes, NBOX * sizeof(Box));
    run_soft_nms(work, &k2, &h2);
    checksum = fnv_u64(checksum, (uint64_t)k1);
    checksum = fnv_u64(checksum, h1);
    checksum = fnv_u64(checksum, (uint64_t)k2);
    checksum = fnv_u64(checksum, h2);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0332_nms_soft_nms_iou checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(boxes); free(work); free(suppressed);
  return 0;
}
