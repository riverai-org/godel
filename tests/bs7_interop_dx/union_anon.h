#ifndef BS7_UNION_ANON_H
#define BS7_UNION_ANON_H

#include <stdint.h>

union FloatBits {
  uint32_t u;
  int32_t i;
  float f;
  uint8_t bytes[4];
};

typedef union {
  uint64_t u64_val;
  double f64_val;
  uint8_t raw8[8];
} TaggedVal;

typedef struct {
  uint32_t kind;
  struct {
    uint16_t x;
    uint16_t y;
  } coords;
  struct {
    uint8_t flags;
    uint8_t version;
  };
  union {
    uint32_t as_u32;
    float as_f32;
  } payload;
} Packet;

extern int32_t process_packet(const Packet *pkt, TaggedVal *out);

#endif
