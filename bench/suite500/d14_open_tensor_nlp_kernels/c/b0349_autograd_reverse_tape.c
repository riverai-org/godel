#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { DIN = 12, DHID = 16, DOUT = 4, NPARAMS = 276, SAMPLES = 16, EPOCHS = 48, MAX_NODES = 1200 };
static const double LR = 0.02;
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

static inline double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

typedef enum { OP_LEAF = 0, OP_ADD, OP_SUB, OP_MUL, OP_TANH, OP_SIG, OP_SQ } Op;

typedef struct {
  Op op;
  size_t lhs, rhs;
  double val, grad;
} TapeNode;

typedef struct {
  TapeNode nodes[MAX_NODES];
  size_t len;
} Tape;

static inline size_t t_push(Tape *t, Op op, size_t l, size_t r, double v) {
  size_t id = t->len++;
  t->nodes[id] = (TapeNode){op, l, r, v, 0.0};
  return id;
}

static inline size_t t_leaf(Tape *t, double v) { return t_push(t, OP_LEAF, 0, 0, v); }
static inline size_t t_add(Tape *t, size_t a, size_t b) { return t_push(t, OP_ADD, a, b, t->nodes[a].val + t->nodes[b].val); }
static inline size_t t_sub(Tape *t, size_t a, size_t b) { return t_push(t, OP_SUB, a, b, t->nodes[a].val - t->nodes[b].val); }
static inline size_t t_mul(Tape *t, size_t a, size_t b) { return t_push(t, OP_MUL, a, b, t->nodes[a].val * t->nodes[b].val); }
static inline size_t t_tanh(Tape *t, size_t a) { return t_push(t, OP_TANH, a, 0, tanh(t->nodes[a].val)); }
static inline size_t t_sig(Tape *t, size_t a) { return t_push(t, OP_SIG, a, 0, sigmoid(t->nodes[a].val)); }
static inline size_t t_sq(Tape *t, size_t a) { double x = t->nodes[a].val; return t_push(t, OP_SQ, a, 0, x * x); }

static void t_backward(Tape *restrict t, size_t root) {
  t->nodes[root].grad = 1.0;
  for (size_t idx = root + 1; idx > 0;) {
    idx--;
    TapeNode nd = t->nodes[idx];
    double g = nd.grad;
    if (g == 0.0) continue;
    switch (nd.op) {
      case OP_LEAF: break;
      case OP_ADD:
        t->nodes[nd.lhs].grad += g;
        t->nodes[nd.rhs].grad += g;
        break;
      case OP_SUB:
        t->nodes[nd.lhs].grad += g;
        t->nodes[nd.rhs].grad -= g;
        break;
      case OP_MUL:
        t->nodes[nd.lhs].grad += g * t->nodes[nd.rhs].val;
        t->nodes[nd.rhs].grad += g * t->nodes[nd.lhs].val;
        break;
      case OP_TANH:
        t->nodes[nd.lhs].grad += g * (1.0 - nd.val * nd.val);
        break;
      case OP_SIG:
        t->nodes[nd.lhs].grad += g * (nd.val * (1.0 - nd.val));
        break;
      case OP_SQ:
        t->nodes[nd.lhs].grad += g * 2.0 * t->nodes[nd.lhs].val;
        break;
    }
  }
}

static size_t build_mlp_loss(Tape *restrict t, const double *restrict params,
                             const double *restrict xs, const double *restrict ys) {
  t->len = 0;
  for (size_t i = 0; i < NPARAMS; i++) t_leaf(t, params[i]);
  size_t x_ids[DIN], h_ids[DHID];
  for (size_t i = 0; i < DIN; i++) x_ids[i] = t_leaf(t, xs[i]);
  for (size_t h = 0; h < DHID; h++) {
    size_t acc = 192 + h, w_off = h * DIN;
    for (size_t i = 0; i < DIN; i++) acc = t_add(t, acc, t_mul(t, w_off + i, x_ids[i]));
    h_ids[h] = ((h & 1) == 0) ? t_tanh(t, acc) : t_sig(t, acc);
  }
  size_t loss_id = t_leaf(t, 0.0);
  for (size_t o = 0; o < DOUT; o++) {
    size_t acc = 272 + o, w_off = 208 + o * DHID;
    for (size_t h = 0; h < DHID; h++) acc = t_add(t, acc, t_mul(t, w_off + h, h_ids[h]));
    size_t diff = t_sub(t, acc, t_leaf(t, ys[o]));
    loss_id = t_add(t, loss_id, t_sq(t, diff));
  }
  return loss_id;
}

int main(void) {
  uint64_t rng = 0x7000a07000001234ULL;
  double params[NPARAMS], grad_acc[NPARAMS];
  double x_data[SAMPLES * DIN], y_data[SAMPLES * DOUT];
  for (size_t i = 0; i < NPARAMS; i++) {
    rng = splitmix64(rng); params[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
  }
  for (size_t i = 0; i < SAMPLES * DIN; i++) {
    rng = splitmix64(rng); x_data[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.003;
  }
  for (size_t i = 0; i < SAMPLES * DOUT; i++) {
    rng = splitmix64(rng); y_data[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.002;
  }
  Tape *tape = (Tape *)malloc(sizeof(Tape));
  if (!tape) return 1;
  const double inv_s = 1.0 / (double)SAMPLES;
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t ep = 0; ep < EPOCHS; ep++) {
    memset(grad_acc, 0, sizeof(grad_acc));
    double ep_loss = 0.0;
    for (size_t s = 0; s < SAMPLES; s++) {
      size_t lid = build_mlp_loss(tape, params, x_data + s * DIN, y_data + s * DOUT);
      ep_loss += tape->nodes[lid].val;
      t_backward(tape, lid);
      for (size_t p = 0; p < NPARAMS; p++) grad_acc[p] += tape->nodes[p].grad;
    }
    for (size_t p = 0; p < NPARAMS; p++) params[p] -= LR * grad_acc[p] * inv_s;
    if (ep % 4 == 3) checksum = fnv_u64(checksum, quantize_e4(ep_loss * inv_s));
  }
  for (size_t p = 0; p < NPARAMS; p++) checksum = fnv_u64(checksum, quantize_e4(params[p]));
  uint64_t t1 = clock_ns();

  printf("RESULT b0349_autograd_reverse_tape checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(tape);
  return 0;
}
