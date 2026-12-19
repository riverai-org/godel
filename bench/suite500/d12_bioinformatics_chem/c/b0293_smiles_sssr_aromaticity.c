#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_ATOMS = 64, MAX_BONDS = 80 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

typedef struct {
  uint8_t elem, aromatic_in, bond_order_sum, deg, in_ring, is_aromatic;
} MolAtom;

typedef struct {
  uint8_t u, v, order;
} MolBond;

typedef struct {
  size_t na, nb;
  MolAtom atoms[MAX_ATOMS];
  MolBond bonds[MAX_BONDS];
} MolGraph;

static void parse_smiles(const char *s, size_t len, MolGraph *g) {
  g->na = 0;
  g->nb = 0;
  int32_t branch_stk[32];
  size_t sp = 0;
  int32_t ring_open[10];
  uint8_t ring_ord[10];
  for (int k = 0; k < 10; k++) { ring_open[k] = -1; ring_ord[k] = 1; }

  int32_t prev = -1;
  uint8_t pending_ord = 0;
  size_t i = 0;
  while (i < len) {
    uint8_t ch = (uint8_t)s[i];
    if (ch == '(') {
      branch_stk[sp++] = prev;
      i++;
    } else if (ch == ')') {
      prev = sp > 0 ? branch_stk[--sp] : -1;
      i++;
    } else if (ch == '=') {
      pending_ord = 2; i++;
    } else if (ch == '#') {
      pending_ord = 3; i++;
    } else if (ch == '-') {
      pending_ord = 1; i++;
    } else if (ch >= '1' && ch <= '9') {
      size_t dig = (size_t)(ch - '0');
      if (ring_open[dig] < 0) {
        ring_open[dig] = prev;
        ring_ord[dig] = pending_ord == 0 ? 1 : pending_ord;
      } else if (prev >= 0) {
        size_t u = (size_t)ring_open[dig], v = (size_t)prev;
        uint8_t ord = pending_ord != 0 ? pending_ord
                                       : ((g->atoms[u].aromatic_in && g->atoms[v].aromatic_in) ? 4 : ring_ord[dig]);
        g->bonds[g->nb++] = (MolBond){(uint8_t)u, (uint8_t)v, ord};
        uint8_t bo = ord == 4 ? 1 : ord;
        g->atoms[u].bond_order_sum += bo;
        g->atoms[v].bond_order_sum += bo;
        g->atoms[u].deg++;
        g->atoms[v].deg++;
        ring_open[dig] = -1;
      }
      pending_ord = 0;
      i++;
    } else {
      uint8_t elem = 6, arom = 0;
      size_t step = 1;
      if (ch == 'C') {
        if (i + 1 < len && s[i + 1] == 'l') { elem = 17; step = 2; }
        else elem = 6;
      } else if (ch == 'B' && i + 1 < len && s[i + 1] == 'r') { elem = 35; step = 2; }
      else if (ch == 'c') { elem = 6; arom = 1; }
      else if (ch == 'N') elem = 7;
      else if (ch == 'n') { elem = 7; arom = 1; }
      else if (ch == 'O') elem = 8;
      else if (ch == 'o') { elem = 8; arom = 1; }
      else if (ch == 'S') elem = 16;
      else if (ch == 's') { elem = 16; arom = 1; }
      else if (ch == 'F') elem = 9;
      else if (ch == 'P') elem = 15;

      size_t idx = g->na++;
      g->atoms[idx] = (MolAtom){elem, arom, 0, 0, 0, 0};
      if (prev >= 0) {
        size_t u = (size_t)prev;
        uint8_t ord = pending_ord != 0 ? pending_ord
                                       : ((g->atoms[u].aromatic_in && arom) ? 4 : 1);
        g->bonds[g->nb++] = (MolBond){(uint8_t)u, (uint8_t)idx, ord};
        uint8_t bo = ord == 4 ? 1 : ord;
        g->atoms[u].bond_order_sum += bo;
        g->atoms[idx].bond_order_sum += bo;
        g->atoms[u].deg++;
        g->atoms[idx].deg++;
      }
      prev = (int32_t)idx;
      pending_ord = 0;
      i += step;
    }
  }
}

static void perceive_sssr(MolGraph *g, size_t *out_nr, size_t *out_na, uint64_t *out_h) {
  size_t na = g->na, nb = g->nb;
  uint8_t adj[MAX_ATOMS * 8];
  size_t adj_deg[MAX_ATOMS] = {0};
  uint8_t has_dbl[MAX_ATOMS] = {0};
  for (size_t bi = 0; bi < nb; bi++) {
    size_t u = g->bonds[bi].u, v = g->bonds[bi].v;
    if (adj_deg[u] < 8) adj[u * 8 + adj_deg[u]++] = (uint8_t)v;
    if (adj_deg[v] < 8) adj[v * 8 + adj_deg[v]++] = (uint8_t)u;
    if (g->bonds[bi].order == 2 || g->bonds[bi].order == 4) {
      has_dbl[u] = 1;
      has_dbl[v] = 1;
    }
  }

  uint64_t seen_rings[32];
  size_t n_seen = 0, arom_rings = 0;
  int32_t dist[MAX_ATOMS], parent[MAX_ATOMS];
  size_t queue[MAX_ATOMS + 4];

  for (size_t bi = 0; bi < nb; bi++) {
    size_t src = g->bonds[bi].u, dst = g->bonds[bi].v;
    for (size_t k = 0; k < na; k++) { dist[k] = -1; parent[k] = -1; }
    dist[src] = 0;
    size_t qh = 0, qt = 0;
    queue[qt++] = src;
    while (qh < qt) {
      size_t cur = queue[qh++];
      if (cur == dst) break;
      if (dist[cur] >= 7) continue;
      for (size_t k = 0; k < adj_deg[cur]; k++) {
        size_t nxt = adj[cur * 8 + k];
        if ((cur == src && nxt == dst) || (cur == dst && nxt == src)) continue;
        if (dist[nxt] < 0) {
          dist[nxt] = dist[cur] + 1;
          parent[nxt] = (int32_t)cur;
          queue[qt++] = nxt;
        }
      }
    }
    if (dist[dst] >= 2) {
      uint64_t rmask = 0;
      size_t pi_e = 0, rlen = 0;
      int32_t cur = (int32_t)dst;
      for (size_t steps = 0; cur >= 0 && steps <= na; steps++) {
        size_t cu = (size_t)cur;
        rmask |= (1ULL << cu);
        rlen++;
        MolAtom at = g->atoms[cu];
        if (at.elem == 6 && (at.aromatic_in || has_dbl[cu])) pi_e += 1;
        else if (at.elem == 7) pi_e += ((at.aromatic_in && at.deg == 2) || has_dbl[cu]) ? 1 : 2;
        else if (at.elem == 8 || at.elem == 16) pi_e += 2;
        cur = parent[cu];
      }
      int dup = 0;
      for (size_t k = 0; k < n_seen; k++) if (seen_rings[k] == rmask) { dup = 1; break; }
      if (!dup) {
        seen_rings[n_seen++] = rmask;
        int is_hueckel = rlen >= 5 && rlen <= 7 && pi_e >= 2 && ((pi_e - 2) % 4) == 0;
        if (is_hueckel) arom_rings++;
        for (size_t a = 0; a < na; a++) {
          if (rmask & (1ULL << a)) {
            g->atoms[a].in_ring = 1;
            if (is_hueckel) g->atoms[a].is_aromatic = 1;
          }
        }
      }
    }
  }

  size_t n_ring_atoms = 0, n_arom_atoms = 0;
  for (size_t a = 0; a < na; a++) {
    if (g->atoms[a].in_ring) n_ring_atoms++;
    if (g->atoms[a].is_aromatic) n_arom_atoms++;
  }
  uint64_t ring_xor = 0xcbf29ce484222325ULL;
  for (size_t k = 0; k < n_seen; k++) ring_xor = (ring_xor ^ seen_rings[k]) * 0x100000001b3ULL;
  *out_nr = n_seen;
  *out_na = arom_rings;
  *out_h = (ring_xor ^ (uint64_t)nb ^ ((uint64_t)n_ring_atoms << 12) ^ ((uint64_t)n_arom_atoms << 24)) *
           0x100000001b3ULL;
}

int main(void) {
  static const char *smiles_lib[16] = {
      "CC(=O)Oc1ccccc1C(=O)O",
      "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
      "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
      "c1ccc2ccccc2c1",
      "c1ccc2[nH]ccc2c1",
      "c1ccc(cc1)c2ccccc2",
      "c1ccc2ncccc2c1",
      "CC(=O)Nc1ccc(O)cc1",
      "O=C1CCCC(=O)C1c2ccc(Cl)cc2",
      "COc1ccc2cc(ccc2c1)C(C)C(=O)O",
      "CN1CCC(=C2c3ccccc3CCc4ccccc24)CC1",
      "c1ccncc1C(=O)NN",
      "Cc1ccc(cc1)S(=O)(=O)N",
      "O=c1ccc2ccccc2o1",
      "c1csc2ccccc12",
      "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",
  };
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  MolGraph mol;
  for (size_t rep = 0; rep < 800; rep++) {
    for (size_t s = 0; s < 16; s++) {
      parse_smiles(smiles_lib[s], strlen(smiles_lib[s]), &mol);
      size_t nr = 0, na = 0;
      uint64_t h = 0;
      perceive_sssr(&mol, &nr, &na, &h);
      checksum = (checksum ^ (uint64_t)nr ^ ((uint64_t)na << 8) ^ h) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0293_smiles_sssr_aromaticity checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
