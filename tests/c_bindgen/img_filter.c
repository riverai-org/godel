#include "img_filter.h"

#include <stdlib.h>

struct img_ctx {
    uint32_t width;
    uint32_t height;
    enum img_mode mode;
};

img_ctx *img_ctx_create(uint32_t width, uint32_t height, enum img_mode mode) {
    if (width == 0 || height == 0 || width > IMG_MAX_DIM || height > IMG_MAX_DIM) {
        return NULL;
    }
    img_ctx *ctx = (img_ctx *)malloc(sizeof(img_ctx));
    if (!ctx) {
        return NULL;
    }
    ctx->width = width;
    ctx->height = height;
    ctx->mode = mode;
    return ctx;
}

void img_ctx_destroy(img_ctx *ctx) {
    free(ctx);
}

bool img_ctx_is_valid(const img_ctx *ctx) {
    return ctx != NULL && ctx->width > 0 && ctx->height > 0;
}

uint32_t img_apply_gain(img_ctx *ctx, uint8_t base_val, float gain, img_progress_fn cb) {
    if (!ctx) {
        return 0;
    }
    if (cb) {
        cb(ctx->height, ctx->height);
    }
    float scaled = (float)base_val * gain;
    if (scaled < 0.0f) {
        scaled = 0.0f;
    }
    if (scaled > 255.0f) {
        scaled = 255.0f;
    }
    uint32_t px = (uint32_t)scaled;
    return px * ctx->width * ctx->height + (uint32_t)ctx->mode;
}

uint32_t img_checksum_decay(const uint8_t data[16], size_t len) {
    if (!data) {
        return 0;
    }
    uint32_t sum = 0;
    for (size_t i = 0; i < len; i++) {
        sum = sum * 31U + (uint32_t)data[i];
    }
    return sum;
}

int16_t img_signed_delta(int8_t a, int8_t b, uint16_t scale) {
    int32_t d = (int32_t)a - (int32_t)b;
    return (int16_t)(d * (int32_t)scale);
}
