#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_FLOWS = 256, Q_CAP = 64, Q_MASK = 63, N_PACKETS = 262144 };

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

typedef struct {
  uint64_t *heap_vft;
  uint16_t *heap_flow;
  uint16_t *heap_len;
  size_t heap_n;
  uint64_t flow_vft[N_FLOWS];
  uint64_t flow_inv_w[N_FLOWS];
  uint64_t virtual_time;
} WfqScheduler;

static inline void wfq_push(WfqScheduler *restrict w, size_t flow, uint16_t pkt_len) {
  uint64_t prev = w->flow_vft[flow];
  uint64_t start = (prev > w->virtual_time) ? prev : w->virtual_time;
  uint64_t vft = start + (uint64_t)pkt_len * w->flow_inv_w[flow];
  w->flow_vft[flow] = vft;
  size_t i = w->heap_n++;
  uint64_t *restrict hv = w->heap_vft;
  uint16_t *restrict hf = w->heap_flow;
  uint16_t *restrict hl = w->heap_len;
  while (i > 0) {
    size_t p = (i - 1) >> 1;
    if (hv[p] <= vft) break;
    hv[i] = hv[p];
    hf[i] = hf[p];
    hl[i] = hl[p];
    i = p;
  }
  hv[i] = vft;
  hf[i] = (uint16_t)flow;
  hl[i] = pkt_len;
}

static inline uint64_t wfq_pop(WfqScheduler *restrict w, uint16_t *restrict out_f,
                               uint16_t *restrict out_l) {
  uint64_t *restrict hv = w->heap_vft;
  uint16_t *restrict hf = w->heap_flow;
  uint16_t *restrict hl = w->heap_len;
  uint64_t out_vft = hv[0];
  *out_f = hf[0];
  *out_l = hl[0];
  w->virtual_time = out_vft;
  size_t n = --w->heap_n;
  if (n > 0) {
    uint64_t lv = hv[n];
    uint16_t lf = hf[n];
    uint16_t ll = hl[n];
    size_t i = 0;
    while ((i << 1) + 1 < n) {
      size_t best = (i << 1) + 1;
      size_t right = best + 1;
      if (right < n && hv[right] < hv[best]) best = right;
      if (lv <= hv[best]) break;
      hv[i] = hv[best];
      hf[i] = hf[best];
      hl[i] = hl[best];
      i = best;
    }
    hv[i] = lv;
    hf[i] = lf;
    hl[i] = ll;
  }
  return out_vft;
}

typedef struct {
  uint16_t q_buf[N_FLOWS * Q_CAP];
  uint16_t q_head[N_FLOWS];
  uint16_t q_cnt[N_FLOWS];
  uint32_t deficit[N_FLOWS];
  uint32_t quantum[N_FLOWS];
  uint8_t in_active[N_FLOWS];
  uint16_t active_ring[N_FLOWS];
  size_t a_head;
  size_t a_tail;
  size_t a_cnt;
} DrrScheduler;

static inline uint64_t drr_enqueue(DrrScheduler *restrict d, size_t flow, uint16_t pkt_len) {
  size_t cnt = d->q_cnt[flow];
  if (cnt >= Q_CAP) return 0ULL;
  size_t slot = ((size_t)d->q_head[flow] + cnt) & Q_MASK;
  d->q_buf[flow * Q_CAP + slot] = pkt_len;
  d->q_cnt[flow] = (uint16_t)(cnt + 1);
  if (!d->in_active[flow]) {
    d->in_active[flow] = 1;
    d->deficit[flow] = 0;
    d->active_ring[d->a_tail] = (uint16_t)flow;
    d->a_tail = (d->a_tail + 1) & (N_FLOWS - 1);
    d->a_cnt++;
  }
  return 1ULL;
}

static uint64_t drr_drain_round(DrrScheduler *restrict d, size_t max_pkts) {
  uint64_t acc = 0;
  size_t sent = 0, rounds = 0, limit = max_pkts * 4;
  while (d->a_cnt > 0 && sent < max_pkts && rounds < limit) {
    size_t f = d->active_ring[d->a_head];
    d->a_head = (d->a_head + 1) & (N_FLOWS - 1);
    d->a_cnt--;
    d->deficit[f] += d->quantum[f];
    size_t cnt = d->q_cnt[f];
    size_t hd = d->q_head[f];
    const uint16_t *restrict qb = d->q_buf + f * Q_CAP;
    while (cnt > 0 && sent < max_pkts) {
      uint32_t plen = qb[hd];
      if (plen > d->deficit[f]) break;
      d->deficit[f] -= plen;
      hd = (hd + 1) & Q_MASK;
      cnt--;
      sent++;
      acc = (acc * 31ULL) ^ (((uint64_t)f << 12) | (uint64_t)plen);
    }
    d->q_head[f] = (uint16_t)hd;
    d->q_cnt[f] = (uint16_t)cnt;
    if (cnt > 0) {
      d->active_ring[d->a_tail] = (uint16_t)f;
      d->a_tail = (d->a_tail + 1) & (N_FLOWS - 1);
      d->a_cnt++;
    } else {
      d->in_active[f] = 0;
      d->deficit[f] = 0;
    }
    rounds++;
  }
  return acc;
}

int main(void) {
  uint64_t inv_w[N_FLOWS];
  uint32_t quanta[N_FLOWS];
  uint16_t *pkt_flow = (uint16_t *)malloc(N_PACKETS * sizeof(uint16_t));
  uint16_t *pkt_len = (uint16_t *)malloc(N_PACKETS * sizeof(uint16_t));
  uint64_t rng = 0x7080070851500708ULL;
  for (size_t f = 0; f < N_FLOWS; f++) {
    rng = splitmix64(rng);
    uint64_t w = 1ULL + (rng & 15ULL);
    inv_w[f] = 256ULL / w;
    quanta[f] = (uint32_t)(256ULL + w * 128ULL);
  }
  for (size_t i = 0; i < N_PACKETS; i++) {
    rng = splitmix64(rng);
    uint64_t f = ((rng & 3ULL) == 0ULL) ? ((rng >> 8) & 15ULL) : ((rng >> 8) & (uint64_t)(N_FLOWS - 1));
    pkt_flow[i] = (uint16_t)f;
    pkt_len[i] = (uint16_t)(64ULL + ((rng >> 20) & 1407ULL));
  }

  WfqScheduler *wfq = (WfqScheduler *)calloc(1, sizeof(WfqScheduler));
  wfq->heap_vft = (uint64_t *)malloc((N_PACKETS + 4) * sizeof(uint64_t));
  wfq->heap_flow = (uint16_t *)malloc((N_PACKETS + 4) * sizeof(uint16_t));
  wfq->heap_len = (uint16_t *)malloc((N_PACKETS + 4) * sizeof(uint16_t));
  for (size_t f = 0; f < N_FLOWS; f++) wfq->flow_inv_w[f] = inv_w[f];

  DrrScheduler *drr = (DrrScheduler *)calloc(1, sizeof(DrrScheduler));
  for (size_t f = 0; f < N_FLOWS; f++) drr->quantum[f] = quanta[f];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t wfq_acc = 0;
  for (size_t i = 0; i < N_PACKETS; i++) {
    wfq_push(wfq, pkt_flow[i], pkt_len[i]);
    if ((i & 3) == 3 && wfq->heap_n > 64) {
      for (size_t d = 0; d < 3; d++) {
        uint16_t f = 0, l = 0;
        uint64_t v = wfq_pop(wfq, &f, &l);
        wfq_acc = (wfq_acc * 31ULL) ^ (v + ((uint64_t)f << 12) + (uint64_t)l);
      }
    }
  }
  while (wfq->heap_n > 0) {
    uint16_t f = 0, l = 0;
    uint64_t v = wfq_pop(wfq, &f, &l);
    wfq_acc = (wfq_acc * 31ULL) ^ (v + ((uint64_t)f << 12) + (uint64_t)l);
  }

  uint64_t drr_acc = 0, admitted = 0;
  for (size_t idx = 0; idx < N_PACKETS; idx += 256) {
    size_t end = (idx + 256 < N_PACKETS) ? (idx + 256) : N_PACKETS;
    for (size_t j = idx; j < end; j++) {
      admitted += drr_enqueue(drr, pkt_flow[j], pkt_len[j]);
    }
    drr_acc = (drr_acc * 131ULL) ^ drr_drain_round(drr, 192);
  }
  drr_acc = (drr_acc * 131ULL) ^ drr_drain_round(drr, N_PACKETS);

  checksum = (checksum ^ wfq_acc ^ drr_acc ^ admitted) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0352_wfq_drr_scheduler checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(wfq->heap_vft);
  free(wfq->heap_flow);
  free(wfq->heap_len);
  free(wfq);
  free(drr);
  free(pkt_flow);
  free(pkt_len);
  return 0;
}
