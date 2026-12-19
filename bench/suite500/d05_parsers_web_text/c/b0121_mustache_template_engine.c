#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { OP_LIT = 0, OP_ESC = 1, OP_RAW = 2, OP_SEC = 3, OP_INV = 4, OP_END = 5 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

typedef struct {
  uint8_t op;
  uint32_t a, b, jump;
} Inst;

typedef struct {
  uint8_t *data;
  size_t len, cap;
} ByteBuf;

static inline void buf_push(ByteBuf *restrict b, uint8_t c) { b->data[b->len++] = c; }
static inline void buf_push_mem(ByteBuf *restrict b, const char *restrict s, size_t n) {
  memcpy(b->data + b->len, s, n); b->len += n;
}

static size_t compile_tpl(const uint8_t *restrict tpl, size_t n, Inst *restrict insts) {
  size_t ni = 0, stack[16], sp = 0, pos = 0;
  while (pos < n) {
    size_t tag = pos;
    while (tag + 1 < n && !(tpl[tag] == '{' && tpl[tag + 1] == '{')) tag++;
    if (tag + 1 >= n) {
      if (pos < n) insts[ni++] = (Inst){ OP_LIT, (uint32_t)pos, (uint32_t)n, 0 };
      break;
    }
    if (tag > pos) insts[ni++] = (Inst){ OP_LIT, (uint32_t)pos, (uint32_t)tag, 0 };
    bool triple = (tag + 2 < n && tpl[tag + 2] == '{');
    size_t inner = tag + (triple ? 3 : 2);
    size_t close = inner;
    while (close + 1 < n && !(tpl[close] == '}' && tpl[close + 1] == '}')) close++;
    size_t next_pos = triple ? ((close + 3 <= n) ? close + 3 : n) : ((close + 2 <= n) ? close + 2 : n);
    if (triple) insts[ni++] = (Inst){ OP_RAW, (uint32_t)inner, (uint32_t)close, 0 };
    else if (inner < close && tpl[inner] == '#') {
      if (sp < 16) stack[sp++] = ni;
      insts[ni++] = (Inst){ OP_SEC, (uint32_t)(inner + 1), (uint32_t)close, 0 };
    } else if (inner < close && tpl[inner] == '^') {
      if (sp < 16) stack[sp++] = ni;
      insts[ni++] = (Inst){ OP_INV, (uint32_t)(inner + 1), (uint32_t)close, 0 };
    } else if (inner < close && tpl[inner] == '/') {
      size_t end_idx = ni;
      insts[ni++] = (Inst){ OP_END, (uint32_t)(inner + 1), (uint32_t)close, 0 };
      if (sp > 0) insts[stack[--sp]].jump = (uint32_t)(end_idx + 1);
    } else if (inner < close && tpl[inner] != '!') {
      insts[ni++] = (Inst){ OP_ESC, (uint32_t)inner, (uint32_t)close, 0 };
    }
    pos = next_pos;
  }
  return ni;
}

static inline void push_escaped(ByteBuf *restrict out, const char *restrict s, size_t n) {
  for (size_t i = 0; i < n; i++) {
    uint8_t c = (uint8_t)s[i];
    if (c == '&') buf_push_mem(out, "&amp;", 5);
    else if (c == '<') buf_push_mem(out, "&lt;", 4);
    else if (c == '>') buf_push_mem(out, "&gt;", 4);
    else if (c == '"') buf_push_mem(out, "&quot;", 6);
    else buf_push(out, c);
  }
}

static inline uint8_t key_id(const uint8_t *restrict tpl, size_t a, size_t b) {
  if (a >= b) return 0;
  uint8_t c = tpl[a];
  if (c == 't') return 1;
  if (c == 'u') return 2;
  if (c == 'b') return 3;
  if (c == 'a') return 4;
  if (c == 'e') return 5;
  return 6;
}

static uint64_t render(const uint8_t *restrict tpl, const Inst *restrict insts,
                       size_t n_inst, size_t idx, ByteBuf *restrict out) {
  out->len = 0;
  bool is_admin = (idx & 1) == 0;
  bool is_empty = (idx % 5) == 0;
  const char *title_s = ((idx & 2) == 0) ? "Order <Alpha> & Co" : "Invoice \"Beta\" > 9";
  const char *user_s = is_admin ? "admin_ops" : "guest_usr";
  const char *body_s = "<b>raw-html-ok</b>";
  size_t pc = 0;
  while (pc < n_inst) {
    Inst ins = insts[pc];
    if (ins.op == OP_LIT) {
      size_t len = ins.b - ins.a;
      memcpy(out->data + out->len, tpl + ins.a, len);
      out->len += len;
      pc++;
    } else if (ins.op == OP_ESC) {
      uint8_t kid = key_id(tpl, ins.a, ins.b);
      const char *val = (kid == 1) ? title_s : (kid == 2) ? user_s : "item_val";
      push_escaped(out, val, strlen(val));
      pc++;
    } else if (ins.op == OP_RAW) {
      buf_push_mem(out, body_s, 18);
      pc++;
    } else if (ins.op == OP_SEC) {
      uint8_t kid = key_id(tpl, ins.a, ins.b);
      bool truthy = (kid == 4) ? is_admin : !is_empty;
      pc = truthy ? (pc + 1) : ins.jump;
    } else if (ins.op == OP_INV) {
      uint8_t kid = key_id(tpl, ins.a, ins.b);
      bool truthy = (kid == 4) ? is_admin : !is_empty;
      pc = !truthy ? (pc + 1) : ins.jump;
    } else {
      pc++;
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < out->len; i++) h = fnv_mix(h, out->data[i]);
  return fnv_mix(h, out->len);
}

int main(void) {
  const char *tpl_s = "<div class=\"panel\"><h1>{{title}}</h1><p>User: {{user}}</p>{{#admin}}<span class=\"badge\">ADMIN</span>{{/admin}}{{^admin}}<span>GUEST</span>{{/admin}}{{#entries}}<div class=\"body\">{{{body}}}</div>{{/entries}}{{^entries}}<p>No items</p>{{/entries}}{{! ignored comment }}</div>";
  Inst insts[64];
  size_t ni = compile_tpl((const uint8_t *)tpl_s, strlen(tpl_s), insts);
  ByteBuf out = { (uint8_t *)malloc(512), 0, 512 };
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < 50000; i++) {
    checksum = fnv_mix(checksum, render((const uint8_t *)tpl_s, insts, ni, i, &out) ^ (uint64_t)i);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0121_mustache_template_engine checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(out.data);
  return 0;
}
