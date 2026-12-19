#ifndef IMG_FILTER_H
#define IMG_FILTER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IMG_MAX_DIM 4096
#define IMG_CHANNELS 4
#define IMG_KERNEL_DIM 3

// Opaque self-typedef struct
typedef struct img_ctx img_ctx;

// Function pointer typedef
typedef void (*img_progress_fn)(uint32_t done, uint32_t total);

enum img_mode {
    IMG_MODE_NONE = 0,
    IMG_MODE_BLUR = 1 << 0,
    IMG_MODE_SHARPEN = 1 << 1,
    IMG_MODE_BOTH = IMG_MODE_BLUR | IMG_MODE_SHARPEN
};

// Struct with multi-declarator fields, 2D fixed-size array, and pointer
struct img_desc {
    uint32_t width, height;
    uint32_t stride;
    enum img_mode mode;
    float kernel[IMG_KERNEL_DIM][IMG_KERNEL_DIM];
    uint8_t *pixels;
};

img_ctx *img_ctx_create(uint32_t width, uint32_t height, enum img_mode mode);
void img_ctx_destroy(img_ctx *ctx);
bool img_ctx_is_valid(const img_ctx *ctx);
uint32_t img_apply_gain(img_ctx *ctx, uint8_t base_val, float gain, img_progress_fn cb);
uint32_t img_checksum_decay(const uint8_t data[16], size_t len);
int16_t img_signed_delta(int8_t a, int8_t b, uint16_t scale);

#ifdef __cplusplus
}
#endif

#endif /* IMG_FILTER_H */
