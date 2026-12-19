#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint16_t crc16(uint16_t d, uint16_t crc) {
  for (int i = 0; i < 16; i++) {
    uint16_t x16 = (uint16_t)((d ^ crc) & 1U);
    d >>= 1;
    if (x16 == 1U) {
      crc = (uint16_t)((crc ^ 0x4002U) >> 1) | 0x8000U;
    } else {
      crc >>= 1;
    }
  }
  return crc;
}

static uint32_t core_state_transition(const uint8_t *restrict buf, size_t len,
                                      uint32_t *restrict counts) {
  uint32_t state = 0, total = 0;
  for (size_t i = 0; i < len; i++) {
    uint8_t ch = buf[i];
    uint32_t next;
    if (ch == 44) {
      counts[state] += 1;
      total += state + 1;
      next = 0;
    } else if (state == 0) {
      if (ch >= 48 && ch <= 57) next = 4;
      else if (ch == 43 || ch == 45) next = 2;
      else if (ch == 46) next = 5;
      else next = 1;
    } else if (state == 2) {
      if (ch >= 48 && ch <= 57) next = 4;
      else if (ch == 46) next = 5;
      else next = 1;
    } else if (state == 4) {
      if (ch >= 48 && ch <= 57) next = 4;
      else if (ch == 46) next = 5;
      else if (ch == 101 || ch == 69) next = 6;
      else next = 1;
    } else if (state == 5) {
      if (ch >= 48 && ch <= 57) next = 5;
      else if (ch == 101 || ch == 69) next = 6;
      else next = 1;
    } else if (state == 6) {
      if (ch >= 48 && ch <= 57) next = 7;
      else if (ch == 43 || ch == 45) next = 3;
      else next = 1;
    } else if (state == 3) {
      if (ch >= 48 && ch <= 57) next = 7;
      else next = 1;
    } else if (state == 7) {
      if (ch >= 48 && ch <= 57) next = 7;
      else next = 1;
    } else {
      next = 1;
    }
    state = next;
  }
  return total;
}

static uint16_t core_matrix_4x4(const int32_t *restrict a,
                                const int32_t *restrict b,
                                int32_t *restrict c, int32_t val) {
  uint16_t crc = 0;
  for (size_t i = 0; i < 4; i++) {
    for (size_t j = 0; j < 4; j++) {
      int32_t s = 0;
      for (size_t k = 0; k < 4; k++) {
        s += (a[i * 4 + k] + val) * b[k * 4 + j];
      }
      int32_t clipped = s > 32767 ? 32767 : (s < -32768 ? -32768 : s);
      c[i * 4 + j] = clipped;
      crc = crc16((uint16_t)clipped, crc);
    }
  }
  return crc;
}

static uint32_t list_find_and_swap(size_t *restrict next_idx,
                                   uint32_t *restrict key,
                                   uint32_t *restrict data,
                                   size_t head0, size_t n, uint32_t target) {
  size_t cur = head0, steps = 0;
  uint32_t found = 0;
  while (cur < n && steps < n) {
    steps++;
    if (key[cur] == target) {
      found = data[cur];
      size_t nxt = next_idx[cur];
      if (nxt < n) {
        uint32_t tk = key[cur];
        key[cur] = key[nxt];
        key[nxt] = tk;
      }
      break;
    }
    cur = next_idx[cur];
  }
  return found + (uint32_t)steps;
}

static uint16_t list_bubble_pass(const size_t *restrict next_idx,
                                 uint32_t *restrict key,
                                 uint32_t *restrict data,
                                 size_t head0, size_t n) {
  uint16_t crc = 0;
  size_t cur = head0, steps = 0;
  while (cur < n && steps < n) {
    steps++;
    size_t nxt = next_idx[cur];
    if (nxt < n && key[cur] > key[nxt]) {
      uint32_t tk = key[cur], td = data[cur];
      key[cur] = key[nxt];
      data[cur] = data[nxt];
      key[nxt] = tk;
      data[nxt] = td;
    }
    crc = crc16((uint16_t)key[cur], crc);
    cur = nxt;
  }
  return crc;
}

int main(void) {
  const size_t list_n = 512, str_len = 4096, iters = 1200;
  size_t next_idx[512];
  uint32_t key[512], data[512];
  for (size_t i = 0; i < list_n; i++) {
    size_t idx = (i * 173) % list_n;
    size_t nxt = ((i + 1) * 173) % list_n;
    next_idx[idx] = (i + 1 < list_n) ? nxt : list_n;
    key[idx] = (uint32_t)((i * 251 + 19) % list_n);
    data[idx] = (uint32_t)(i * 7 + 3);
  }
  uint8_t fsm_buf[4096];
  const uint8_t pattern[32] = {45, 49, 50, 51, 46, 52, 53, 101, 43, 48, 50, 44, 55, 56, 57, 44,
                               43, 46, 53, 48, 69, 45, 49, 44, 97, 98, 99, 44, 48, 46, 57, 44};
  for (size_t i = 0; i < str_len; i++) fsm_buf[i] = pattern[i % 32];
  uint32_t counts[8] = {0};
  int32_t ma[16], mb[16], mc[16] = {0};
  for (size_t i = 0; i < 16; i++) {
    ma[i] = (int32_t)i * 3 - 11;
    mb[i] = (int32_t)i * 5 - 19;
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t it = 0; it < iters; it++) {
    uint32_t st = core_state_transition(fsm_buf, str_len, counts);
    uint16_t mcrc = core_matrix_4x4(ma, mb, mc, (int32_t)(it % 17));
    uint32_t lf = list_find_and_swap(next_idx, key, data, 0, list_n, (uint32_t)((it * 29) % list_n));
    uint16_t lcrc = list_bubble_pass(next_idx, key, data, 0, list_n);
    uint64_t mix = (uint64_t)st ^ ((uint64_t)mcrc << 16) ^ ((uint64_t)lf << 32) ^ ((uint64_t)lcrc << 48);
    acc = (acc ^ mix) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  for (size_t k = 0; k < 8; k++) {
    acc = (acc ^ (uint64_t)counts[k]) * 0x100000001b3ULL;
  }
  printf("RESULT d09_coremark_statemachine_list checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  return 0;
}
