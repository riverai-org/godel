#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  T_EOF = 0, T_IDENT = 1, T_NUM = 2, T_STR = 3, T_COMMA = 4, T_DOT = 5,
  T_LPAREN = 6, T_RPAREN = 7, T_SEMI = 8, T_OP = 9, T_KW_OR = 10, T_KW_AND = 11,
  T_KW_SELECT = 12, T_KW_FROM = 13, T_KW_JOIN = 14, T_KW_ON = 15, T_KW_WHERE = 16,
  T_KW_GROUP = 17, T_KW_BY = 18, T_KW_LIMIT = 19, T_KW_AS = 20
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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

typedef struct {
  uint8_t *data;
  size_t len;
  size_t cap;
} ByteBuf;

static inline void buf_reserve(ByteBuf *restrict b, size_t extra) {
  if (b->len + extra <= b->cap) return;
  size_t nc = b->cap ? b->cap * 2 : 1024;
  while (nc < b->len + extra) nc *= 2;
  b->data = (uint8_t *)realloc(b->data, nc);
  b->cap = nc;
}

static inline void buf_push(ByteBuf *restrict b, uint8_t c) {
  if (b->len == b->cap) buf_reserve(b, 1);
  b->data[b->len++] = c;
}

static inline void buf_push_str(ByteBuf *restrict b, const char *restrict s) {
  size_t n = strlen(s);
  buf_reserve(b, n);
  memcpy(b->data + b->len, s, n);
  b->len += n;
}

static void push_u64(ByteBuf *restrict b, uint64_t u) {
  uint8_t digs[20];
  size_t n = 0;
  if (u == 0) { buf_push(b, '0'); return; }
  while (u > 0 && n < 20) { digs[n++] = (uint8_t)('0' + (u % 10ULL)); u /= 10ULL; }
  buf_reserve(b, n);
  while (n > 0) b->data[b->len++] = digs[--n];
}

static ByteBuf generate_sql(size_t n_queries) {
  ByteBuf buf = { (uint8_t *)malloc(n_queries * 200 + 64), 0, n_queries * 200 + 64 };
  uint64_t rng = 0x223059199a770001ULL;
  for (size_t i = 0; i < n_queries; i++) {
    rng = splitmix64(rng);
    buf_push_str(&buf, "SELECT o.id, u.region, SUM(o.amount * o.qty + 10) AS rev FROM orders o JOIN users u ON o.uid = u.id WHERE (o.amount >= ");
    push_u64(&buf, (rng & 1023ULL) + 50ULL);
    buf_push_str(&buf, " AND u.tier <> ");
    push_u64(&buf, (rng >> 10) & 3ULL);
    buf_push_str(&buf, ") OR o.flag = 1 GROUP BY o.id, u.region LIMIT ");
    push_u64(&buf, ((rng >> 14) & 63ULL) + 10ULL);
    buf_push_str(&buf, ";\n");
  }
  return buf;
}

static inline uint8_t upper_c(uint8_t c) {
  return (c >= 'a' && c <= 'z') ? (uint8_t)(c - 32) : c;
}

static inline bool eq_kw(const uint8_t *restrict src, size_t a, size_t b, const char *restrict kw) {
  size_t n = strlen(kw);
  if (b - a != n) return false;
  for (size_t i = 0; i < n; i++) {
    if (upper_c(src[a + i]) != (uint8_t)kw[i]) return false;
  }
  return true;
}

typedef struct {
  size_t pos;
  uint8_t kind;
  uint8_t op_code;
  uint64_t hash;
} SqlLex;

static void lex_next(SqlLex *restrict lex, const uint8_t *restrict src, size_t n) {
  size_t p = lex->pos;
  while (p < n && (src[p] == ' ' || src[p] == '\t' || src[p] == '\n' || src[p] == '\r')) p++;
  if (p >= n) { lex->pos = n; lex->kind = T_EOF; lex->op_code = 0; lex->hash = 0; return; }
  uint8_t c = src[p];
  if (c == ',') { lex->kind = T_COMMA; lex->pos = p + 1; return; }
  if (c == '.') { lex->kind = T_DOT; lex->pos = p + 1; return; }
  if (c == '(') { lex->kind = T_LPAREN; lex->pos = p + 1; return; }
  if (c == ')') { lex->kind = T_RPAREN; lex->pos = p + 1; return; }
  if (c == ';') { lex->kind = T_SEMI; lex->pos = p + 1; return; }
  if (c == '+' || c == '-' || c == '*' || c == '/' || c == '=' || c == '<' || c == '>') {
    lex->kind = T_OP; lex->op_code = c; p++;
    if ((c == '<' || c == '>') && p < n && (src[p] == '=' || src[p] == '>')) {
      lex->op_code = c ^ src[p++];
    }
    lex->pos = p; return;
  }
  if (c == '\'') {
    p++;
    uint64_t h = 0xcbf29ce484222325ULL;
    while (p < n && src[p] != '\'') h = fnv_mix(h, src[p++]);
    if (p < n) p++;
    lex->kind = T_STR; lex->hash = h; lex->pos = p; return;
  }
  if (c >= '0' && c <= '9') {
    uint64_t v = 0;
    while (p < n && src[p] >= '0' && src[p] <= '9') v = v * 10ULL + (uint64_t)(src[p++] - '0');
    lex->kind = T_NUM; lex->hash = v; lex->pos = p; return;
  }
  size_t s = p;
  uint64_t h = 0xcbf29ce484222325ULL;
  while (p < n) {
    uint8_t ch = src[p];
    if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_')) break;
    h = fnv_mix(h, upper_c(ch));
    p++;
  }
  if (p == s) p++;
  lex->pos = p; lex->hash = h;
  if (eq_kw(src, s, p, "OR")) lex->kind = T_KW_OR;
  else if (eq_kw(src, s, p, "AND")) lex->kind = T_KW_AND;
  else if (eq_kw(src, s, p, "SELECT")) lex->kind = T_KW_SELECT;
  else if (eq_kw(src, s, p, "FROM")) lex->kind = T_KW_FROM;
  else if (eq_kw(src, s, p, "JOIN")) lex->kind = T_KW_JOIN;
  else if (eq_kw(src, s, p, "ON")) lex->kind = T_KW_ON;
  else if (eq_kw(src, s, p, "WHERE")) lex->kind = T_KW_WHERE;
  else if (eq_kw(src, s, p, "GROUP")) lex->kind = T_KW_GROUP;
  else if (eq_kw(src, s, p, "BY")) lex->kind = T_KW_BY;
  else if (eq_kw(src, s, p, "LIMIT")) lex->kind = T_KW_LIMIT;
  else if (eq_kw(src, s, p, "AS")) lex->kind = T_KW_AS;
  else lex->kind = T_IDENT;
}

static inline uint32_t infix_bp(const SqlLex *restrict lex) {
  if (lex->kind == T_KW_OR) return 10;
  if (lex->kind == T_KW_AND) return 20;
  if (lex->kind == T_OP) {
    if (lex->op_code == '+' || lex->op_code == '-') return 40;
    if (lex->op_code == '*' || lex->op_code == '/') return 50;
    return 30;
  }
  return 0;
}

static uint64_t parse_expr(SqlLex *restrict lex, const uint8_t *restrict src, size_t n, uint32_t min_bp) {
  uint64_t lhs = 0;
  if (lex->kind == T_LPAREN) {
    lex_next(lex, src, n);
    lhs = parse_expr(lex, src, n, 0);
    if (lex->kind == T_RPAREN) lex_next(lex, src, n);
  } else if (lex->kind == T_NUM || lex->kind == T_STR) {
    lhs = fnv_mix(lex->kind, lex->hash);
    lex_next(lex, src, n);
  } else if (lex->kind == T_IDENT) {
    lhs = lex->hash;
    lex_next(lex, src, n);
    if (lex->kind == T_DOT) {
      lex_next(lex, src, n);
      lhs = fnv_mix(lhs, lex->hash);
      lex_next(lex, src, n);
    } else if (lex->kind == T_LPAREN) {
      lex_next(lex, src, n);
      while (lex->kind != T_RPAREN && lex->kind != T_EOF) {
        lhs = fnv_mix(lhs, parse_expr(lex, src, n, 0));
        if (lex->kind == T_COMMA) lex_next(lex, src, n);
      }
      if (lex->kind == T_RPAREN) lex_next(lex, src, n);
    }
  } else lex_next(lex, src, n);
  for (;;) {
    uint32_t bp = infix_bp(lex);
    if (bp == 0 || bp < min_bp) break;
    uint64_t op_tag = ((uint64_t)lex->kind << 8) | lex->op_code;
    lex_next(lex, src, n);
    uint64_t rhs = parse_expr(lex, src, n, bp + 1);
    lhs = fnv_mix(fnv_mix(lhs, op_tag), rhs);
  }
  return lhs;
}

static uint64_t parse_sql_batch(const uint8_t *restrict src, size_t n) {
  SqlLex lex = { 0, T_EOF, 0, 0 };
  lex_next(&lex, src, n);
  uint64_t acc = 0xcbf29ce484222325ULL, qcnt = 0;
  while (lex.kind != T_EOF) {
    if (lex.kind == T_KW_SELECT) {
      lex_next(&lex, src, n);
      uint64_t sel_h = 0x53ULL;
      while (lex.kind != T_KW_FROM && lex.kind != T_EOF && lex.kind != T_SEMI) {
        sel_h = fnv_mix(sel_h, parse_expr(&lex, src, n, 0));
        if (lex.kind == T_KW_AS) { lex_next(&lex, src, n); sel_h = fnv_mix(sel_h, lex.hash); lex_next(&lex, src, n); }
        if (lex.kind == T_COMMA) lex_next(&lex, src, n);
      }
      if (lex.kind == T_KW_FROM) {
        lex_next(&lex, src, n); sel_h = fnv_mix(sel_h, lex.hash); lex_next(&lex, src, n);
        if (lex.kind == T_IDENT) { sel_h = fnv_mix(sel_h, lex.hash); lex_next(&lex, src, n); }
      }
      if (lex.kind == T_KW_JOIN) {
        lex_next(&lex, src, n); sel_h = fnv_mix(sel_h, lex.hash); lex_next(&lex, src, n);
        if (lex.kind == T_IDENT) { sel_h = fnv_mix(sel_h, lex.hash); lex_next(&lex, src, n); }
        if (lex.kind == T_KW_ON) { lex_next(&lex, src, n); sel_h = fnv_mix(sel_h, parse_expr(&lex, src, n, 0)); }
      }
      if (lex.kind == T_KW_WHERE) { lex_next(&lex, src, n); sel_h = fnv_mix(sel_h, parse_expr(&lex, src, n, 0)); }
      if (lex.kind == T_KW_GROUP) {
        lex_next(&lex, src, n);
        if (lex.kind == T_KW_BY) lex_next(&lex, src, n);
        while (lex.kind != T_KW_LIMIT && lex.kind != T_SEMI && lex.kind != T_EOF) {
          sel_h = fnv_mix(sel_h, parse_expr(&lex, src, n, 0));
          if (lex.kind == T_COMMA) lex_next(&lex, src, n);
        }
      }
      if (lex.kind == T_KW_LIMIT) { lex_next(&lex, src, n); sel_h = fnv_mix(sel_h, lex.hash); lex_next(&lex, src, n); }
      if (lex.kind == T_SEMI) lex_next(&lex, src, n);
      acc = fnv_mix(acc, sel_h);
      qcnt++;
    } else lex_next(&lex, src, n);
  }
  return fnv_mix(acc, qcnt);
}

int main(void) {
  ByteBuf sql = generate_sql(10000);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 4; r++) {
    checksum = fnv_mix(checksum, parse_sql_batch(sql.data, sql.len) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0109_sql_pratt_parser checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(sql.data);
  return 0;
}
