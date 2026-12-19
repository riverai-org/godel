#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

/* Suite500 Domain 20 (`b0489_chess_bitboard_perft`): 64-bit bitboard Chess
   legal move generator (Hyperbola Quintessence sliding rays, pawns, knights,
   kings, castling, en passant, promotions) running `perft(4)` on startpos and
   `perft(3)` on Kiwipete. */

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;
static const uint64_t FILE_A = 0x0101010101010101ULL;
static const uint64_t NOT_A = 0xfefefefefefefefeULL;
static const uint64_t NOT_AB = 0xfcfcfcfcfcfcfcfcULL;
static const uint64_t NOT_H = 0x7f7f7f7f7f7f7f7fULL;
static const uint64_t NOT_GH = 0x3f3f3f3f3f3f3f3fULL;

enum { PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }
static inline size_t lsb_sq(uint64_t bb) { return (size_t)__builtin_ctzll(bb); }

typedef struct {
  uint64_t knight[64], king[64], file_mask[64], diag_mask[64], anti_mask[64], rank_mask[64];
} Tables;

static Tables build_tables(void) {
  Tables t;
  for (size_t sq = 0; sq < 64; sq++) {
    uint64_t b = 1ULL << sq;
    size_t f = sq & 7, r = sq >> 3;
    t.knight[sq] = ((b & NOT_H) << 17) | ((b & NOT_A) << 15) | ((b & NOT_GH) << 10) |
                   ((b & NOT_AB) << 6) | ((b & NOT_A) >> 17) | ((b & NOT_H) >> 15) |
                   ((b & NOT_AB) >> 10) | ((b & NOT_GH) >> 6);
    t.king[sq] = (b << 8) | (b >> 8) | ((b & NOT_H) << 1) | ((b & NOT_A) >> 1) |
                 ((b & NOT_H) << 9) | ((b & NOT_A) << 7) | ((b & NOT_H) >> 7) | ((b & NOT_A) >> 9);
    t.file_mask[sq] = FILE_A << f;
    t.rank_mask[sq] = 0xffULL << (r * 8);
    uint64_t dm = 0, am = 0;
    for (size_t s2 = 0; s2 < 64; s2++) {
      int f2 = (int)(s2 & 7), r2 = (int)(s2 >> 3);
      if (f2 - r2 == (int)f - (int)r) dm |= (1ULL << s2);
      if (f2 + r2 == (int)f + (int)r) am |= (1ULL << s2);
    }
    t.diag_mask[sq] = dm;
    t.anti_mask[sq] = am;
  }
  return t;
}

static inline uint64_t hyp_line(uint64_t occ, size_t sq, uint64_t mask) {
  uint64_t s = 1ULL << sq;
  uint64_t fwd = (occ & mask) - (s << 1);
  uint64_t rev = __builtin_bswap64(__builtin_bswap64(occ & mask) - (__builtin_bswap64(s) << 1));
  return (fwd ^ rev) & mask;
}

static inline uint64_t rank_attacks(uint64_t occ, size_t sq) {
  unsigned rshift = (unsigned)((sq >> 3) * 8);
  unsigned f = (unsigned)(sq & 7);
  uint64_t row = (occ >> rshift) & 0xffULL;
  uint64_t atk = 0;
  for (unsigned fl = f + 1; fl < 8; fl++) {
    uint64_t bit = 1ULL << fl;
    atk |= bit;
    if (row & bit) break;
  }
  for (unsigned fl = f; fl > 0;) {
    fl--;
    uint64_t bit = 1ULL << fl;
    atk |= bit;
    if (row & bit) break;
  }
  return atk << rshift;
}

static inline uint64_t bishop_attacks(const Tables *t, uint64_t occ, size_t sq) {
  return hyp_line(occ, sq, t->diag_mask[sq]) | hyp_line(occ, sq, t->anti_mask[sq]);
}

static inline uint64_t rook_attacks(const Tables *t, uint64_t occ, size_t sq) {
  return hyp_line(occ, sq, t->file_mask[sq]) | rank_attacks(occ, sq);
}

typedef struct {
  uint64_t bb[12];
  size_t side;
  uint8_t castle;
  uint8_t ep_sq;
} Pos;

static inline uint64_t occ_side(const Pos *p, size_t s) {
  size_t o = s * 6;
  return p->bb[o] | p->bb[o + 1] | p->bb[o + 2] | p->bb[o + 3] | p->bb[o + 4] | p->bb[o + 5];
}

static bool is_attacked(const Pos *p, size_t sq, size_t by_side, const Tables *t) {
  size_t off = by_side * 6;
  uint64_t occ = occ_side(p, 0) | occ_side(p, 1);
  uint64_t b = 1ULL << sq;
  uint64_t pawn_atk = by_side == 0 ? (((b & NOT_A) >> 9) | ((b & NOT_H) >> 7))
                                   : (((b & NOT_H) << 9) | ((b & NOT_A) << 7));
  if (pawn_atk & p->bb[off + PAWN]) return true;
  if (t->knight[sq] & p->bb[off + KNIGHT]) return true;
  if (t->king[sq] & p->bb[off + KING]) return true;
  if (bishop_attacks(t, occ, sq) & (p->bb[off + BISHOP] | p->bb[off + QUEEN])) return true;
  if (rook_attacks(t, occ, sq) & (p->bb[off + ROOK] | p->bb[off + QUEEN])) return true;
  return false;
}

static inline uint32_t pack_mv(size_t from, size_t to, size_t piece, size_t promo, size_t flags) {
  return (uint32_t)from | ((uint32_t)to << 6) | ((uint32_t)piece << 12) | ((uint32_t)promo << 15) |
         ((uint32_t)flags << 18);
}

static Pos make_move(Pos p, uint32_t mv) {
  size_t from = mv & 63, to = (mv >> 6) & 63, piece = (mv >> 12) & 7;
  size_t promo = (mv >> 15) & 7, flags = (mv >> 18) & 7;
  size_t us = p.side, them = 1 - us;
  size_t u_off = us * 6, t_off = them * 6;
  uint64_t fbit = 1ULL << from, tbit = 1ULL << to;

  p.bb[u_off + piece] ^= fbit;
  p.bb[u_off + (promo ? promo : piece)] |= tbit;
  uint64_t inv_t = ~tbit;
  for (size_t k = 0; k < 6; k++) p.bb[t_off + k] &= inv_t;
  if (flags == 1) {
    size_t cap_sq = us == 0 ? (to - 8) : (to + 8);
    p.bb[t_off + PAWN] &= ~(1ULL << cap_sq);
  } else if (flags == 2) {
    if (to == 6) p.bb[u_off + ROOK] ^= ((1ULL << 7) | (1ULL << 5));
    else if (to == 2) p.bb[u_off + ROOK] ^= ((1ULL << 0) | (1ULL << 3));
    else if (to == 62) p.bb[u_off + ROOK] ^= ((1ULL << 63) | (1ULL << 61));
    else if (to == 58) p.bb[u_off + ROOK] ^= ((1ULL << 56) | (1ULL << 59));
  }
  if (from == 4 || to == 4) p.castle &= 0xfcU;
  if (from == 60 || to == 60) p.castle &= 0xf3U;
  if (from == 7 || to == 7) p.castle &= 0xfeU;
  if (from == 0 || to == 0) p.castle &= 0xfdU;
  if (from == 63 || to == 63) p.castle &= 0xfbU;
  if (from == 56 || to == 56) p.castle &= 0xf7U;
  p.ep_sq = flags == 3 ? (uint8_t)((from + to) >> 1) : 64U;
  p.side = them;
  return p;
}

static size_t gen_pseudo(const Pos *pos, const Tables *t, uint32_t *restrict out) {
  size_t us = pos->side, them = 1 - us;
  uint64_t own = occ_side(pos, us), enemy = occ_side(pos, them), occ = own | enemy;
  uint64_t empty = ~occ, not_own = ~own;
  size_t n = 0;
  uint64_t promo_rank = us == 0 ? 0xff00000000000000ULL : 0x00000000000000ffULL;
  uint64_t start_rank = us == 0 ? 0x000000000000ff00ULL : 0x00ff000000000000ULL;
  uint64_t ep_mask = pos->ep_sq < 64 ? (1ULL << pos->ep_sq) : 0ULL;
  uint64_t bb = pos->bb[us * 6 + PAWN];
  while (bb) {
    size_t from = lsb_sq(bb);
    uint64_t fbit = 1ULL << from;
    bb &= bb - 1;
    uint64_t push1 = us == 0 ? ((fbit << 8) & empty) : ((fbit >> 8) & empty);
    if (push1) {
      size_t to = lsb_sq(push1);
      if (push1 & promo_rank) {
        for (size_t pr = 1; pr < 5; pr++) out[n++] = pack_mv(from, to, PAWN, pr, 0);
      } else {
        out[n++] = pack_mv(from, to, PAWN, 0, 0);
        if (fbit & start_rank) {
          uint64_t push2 = us == 0 ? ((push1 << 8) & empty) : ((push1 >> 8) & empty);
          if (push2) out[n++] = pack_mv(from, lsb_sq(push2), PAWN, 0, 3);
        }
      }
    }
    uint64_t caps = us == 0 ? ((((fbit & NOT_A) << 7) | ((fbit & NOT_H) << 9)) & (enemy | ep_mask))
                            : ((((fbit & NOT_H) >> 7) | ((fbit & NOT_A) >> 9)) & (enemy | ep_mask));
    while (caps) {
      size_t to = lsb_sq(caps);
      uint64_t tbit = 1ULL << to;
      caps &= caps - 1;
      if (tbit & ep_mask) out[n++] = pack_mv(from, to, PAWN, 0, 1);
      else if (tbit & promo_rank) {
        for (size_t pr = 1; pr < 5; pr++) out[n++] = pack_mv(from, to, PAWN, pr, 0);
      } else out[n++] = pack_mv(from, to, PAWN, 0, 0);
    }
  }
  size_t u_off = us * 6;
  for (size_t piece = 1; piece < 6; piece++) {
    bb = pos->bb[u_off + piece];
    while (bb) {
      size_t from = lsb_sq(bb);
      bb &= bb - 1;
      uint64_t atk;
      if (piece == KNIGHT) atk = t->knight[from];
      else if (piece == BISHOP) atk = bishop_attacks(t, occ, from);
      else if (piece == ROOK) atk = rook_attacks(t, occ, from);
      else if (piece == QUEEN) atk = bishop_attacks(t, occ, from) | rook_attacks(t, occ, from);
      else atk = t->king[from];
      atk &= not_own;
      while (atk) {
        size_t to = lsb_sq(atk);
        atk &= atk - 1;
        out[n++] = pack_mv(from, to, piece, 0, 0);
      }
    }
  }
  if (us == 0) {
    if ((pos->castle & 1U) && !(occ & 0x60ULL) && !is_attacked(pos, 4, 1, t) && !is_attacked(pos, 5, 1, t))
      out[n++] = pack_mv(4, 6, KING, 0, 2);
    if ((pos->castle & 2U) && !(occ & 0x0eULL) && !is_attacked(pos, 4, 1, t) && !is_attacked(pos, 3, 1, t))
      out[n++] = pack_mv(4, 2, KING, 0, 2);
  } else {
    if ((pos->castle & 4U) && !(occ & 0x6000000000000000ULL) && !is_attacked(pos, 60, 0, t) &&
        !is_attacked(pos, 61, 0, t))
      out[n++] = pack_mv(60, 62, KING, 0, 2);
    if ((pos->castle & 8U) && !(occ & 0x0e00000000000000ULL) && !is_attacked(pos, 60, 0, t) &&
        !is_attacked(pos, 59, 0, t))
      out[n++] = pack_mv(60, 58, KING, 0, 2);
  }
  return n;
}

static uint64_t perft(Pos pos, size_t depth, const Tables *t) {
  if (depth == 0) return 1ULL;
  uint32_t moves[256];
  size_t n = gen_pseudo(&pos, t, moves);
  size_t us = pos.side;
  uint64_t nodes = 0;
  for (size_t i = 0; i < n; i++) {
    Pos next = make_move(pos, moves[i]);
    size_t ksq = lsb_sq(next.bb[us * 6 + KING]);
    if (!is_attacked(&next, ksq, next.side, t)) {
      nodes += (depth == 1) ? 1ULL : perft(next, depth - 1, t);
    }
  }
  return nodes;
}

int main(void) {
  uint64_t t0 = clock_ns();
  Tables tables = build_tables();
  Pos startpos = {{0x000000000000ff00ULL, 0x0000000000000042ULL, 0x0000000000000024ULL,
                   0x0000000000000081ULL, 0x0000000000000008ULL, 0x0000000000000010ULL,
                   0x00ff000000000000ULL, 0x4200000000000000ULL, 0x2400000000000000ULL,
                   0x8100000000000000ULL, 0x0800000000000000ULL, 0x1000000000000000ULL},
                  0, 15, 64};
  Pos kiwipete = {{0x000000081000e700ULL, 0x0000001000040000ULL, 0x0000000000001800ULL,
                   0x0000000000000081ULL, 0x0000000000200000ULL, 0x0000000000000010ULL,
                   0x002d500002800000ULL, 0x0000220000000000ULL, 0x0040010000000000ULL,
                   0x8100000000000000ULL, 0x0010000000000000ULL, 0x1000000000000000ULL},
                  0, 15, 64};
  uint64_t p_start4 = perft(startpos, 4, &tables);
  uint64_t p_kiwi3 = perft(kiwipete, 3, &tables);
  uint64_t checksum = fnv_mix(fnv_mix(FNV_OFFSET, p_start4), p_kiwi3);

  uint64_t t1 = clock_ns();
  printf("RESULT b0489_chess_bitboard_perft checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
