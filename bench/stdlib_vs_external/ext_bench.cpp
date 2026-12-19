// Peak-LTO C/C++ External Library Benchmark & Cross-Compatibility Harness
// Compares production system libraries (zlib, libzstd, liblz4, OpenSSL 3,
// libjson-c, libfastjson) and Peak-LTO C/C++ baselines against Godel stdlib.

#include <arm_neon.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <time.h>
#include <vector>

#include <openssl/evp.h>
#include <zstd.h>

// ---------------------------------------------------------------------------
// Direct ABI declarations for installed shared libraries without -dev headers
// ---------------------------------------------------------------------------
extern "C" {

// zlib (/lib/aarch64-linux-gnu/libz.so.1)
typedef unsigned char Bytef;
typedef unsigned int uInt;
typedef unsigned long uLong;
typedef void* voidpf;
typedef voidpf (*alloc_func)(voidpf opaque, uInt items, uInt size);
typedef void (*free_func)(voidpf opaque, voidpf address);

struct z_stream_s {
    const Bytef* next_in;
    uInt avail_in;
    uLong total_in;
    Bytef* next_out;
    uInt avail_out;
    uLong total_out;
    const char* msg;
    struct internal_state* state;
    alloc_func zalloc;
    free_func zfree;
    voidpf opaque;
    int data_type;
    uLong adler;
    uLong reserved;
};

static constexpr int Z_OK = 0;
static constexpr int Z_STREAM_END = 1;
static constexpr int Z_FINISH = 4;
static constexpr int Z_DEFLATED = 8;
static constexpr int Z_DEFAULT_STRATEGY = 0;

const char* zlibVersion(void);
uLong crc32(uLong crc, const Bytef* buf, uInt len);
uLong adler32(uLong adler, const Bytef* buf, uInt len);
int deflateInit2_(z_stream_s* strm, int level, int method, int windowBits,
                  int memLevel, int strategy, const char* version, int stream_size);
int deflate(z_stream_s* strm, int flush);
int deflateReset(z_stream_s* strm);
int deflateEnd(z_stream_s* strm);
int inflateInit2_(z_stream_s* strm, int windowBits, const char* version, int stream_size);
int inflate(z_stream_s* strm, int flush);
int inflateReset(z_stream_s* strm);
int inflateEnd(z_stream_s* strm);

// liblz4 (/lib/aarch64-linux-gnu/liblz4.so.1)
int LZ4_compressBound(int inputSize);
int LZ4_compress_default(const char* src, char* dst, int srcSize, int dstCapacity);
int LZ4_decompress_safe(const char* src, char* dst, int compressedSize, int dstCapacity);
const char* LZ4_versionString(void);

// libjson-c (/lib/aarch64-linux-gnu/libjson-c.so.5)
struct json_object;
json_object* json_tokener_parse(const char* str);
int json_object_put(json_object* obj);
size_t json_object_array_length(const json_object* obj);

// libfastjson (/lib/aarch64-linux-gnu/libfastjson.so.4)
struct fjson_object;
fjson_object* fjson_tokener_parse(const char* str);
int fjson_object_put(fjson_object* obj);
int fjson_object_array_length(const fjson_object* obj);

} // extern "C"

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static std::vector<uint8_t> read_file(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        std::fprintf(stderr, "error: cannot open %s\n", path);
        std::exit(1);
    }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf((size_t)sz);
    if (sz > 0 && std::fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) {
        std::fprintf(stderr, "error: short read on %s\n", path);
        std::exit(1);
    }
    std::fclose(f);
    return buf;
}

static void write_file(const char* path, const uint8_t* data, size_t len) {
    FILE* f = std::fopen(path, "wb");
    if (!f) {
        std::fprintf(stderr, "error: cannot write %s\n", path);
        std::exit(1);
    }
    if (len > 0 && std::fwrite(data, 1, len, f) != len) {
        std::fprintf(stderr, "error: short write on %s\n", path);
        std::exit(1);
    }
    std::fclose(f);
}

static uint64_t fnv1a_bytes(const uint8_t* data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

// ---------------------------------------------------------------------------
// Peak-LTO C Reference Implementations (for stdlib modules without a C lib)
// ---------------------------------------------------------------------------

static inline void do_not_optimize_ptr(const void* p) {
    asm volatile("" : : "r"(p) : "memory");
}
static inline void do_not_optimize_u64(uint64_t& v) {
    asm volatile("" : "+r"(v) : : "memory");
}

// 0. Peak-LTO C scalar SHA-256 (apples-to-apples scalar ISA comparison alongside OpenSSL HW)
static constexpr uint32_t SHA256_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t sha_rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

static void sha256_compress_c(uint32_t h[8], const uint8_t* __restrict__ blk) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = hh + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

static void sha256_scalar_c(const uint8_t* __restrict__ msg, size_t len, uint8_t out[32]) {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t pos = 0;
    while (pos + 64 <= len) {
        sha256_compress_c(h, msg + pos);
        pos += 64;
    }
    uint8_t pad[128] = {0};
    size_t rem = len - pos;
    if (rem > 0) std::memcpy(pad, msg + pos, rem);
    pad[rem] = 0x80;
    size_t pad_len = (rem < 56) ? 64 : 128;
    uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) pad[pad_len - 1 - i] = (uint8_t)(bit_len >> (i * 8));
    sha256_compress_c(h, pad);
    if (pad_len == 128) sha256_compress_c(h, pad + 64);
    for (int i = 0; i < 8; ++i) {
        out[i * 4] = (uint8_t)(h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)h[i];
    }
}

// 1. BLAKE3 scalar reference (matches official BLAKE3 specification bit-exact)
static constexpr uint32_t B3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};
static constexpr uint8_t B3_MSG_PERM[16] = {
    2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8
};
static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

static inline void b3_g(uint32_t st[16], size_t a, size_t b, size_t c, size_t d, uint32_t mx, uint32_t my) {
    st[a] = st[a] + st[b] + mx;
    st[d] = rotr32(st[d] ^ st[a], 16);
    st[c] = st[c] + st[d];
    st[b] = rotr32(st[b] ^ st[c], 12);
    st[a] = st[a] + st[b] + my;
    st[d] = rotr32(st[d] ^ st[a], 8);
    st[c] = st[c] + st[d];
    st[b] = rotr32(st[b] ^ st[c], 7);
}

static inline void b3_round(uint32_t st[16], const uint32_t m[16]) {
    b3_g(st, 0, 4, 8, 12, m[0], m[1]);
    b3_g(st, 1, 5, 9, 13, m[2], m[3]);
    b3_g(st, 2, 6, 10, 14, m[4], m[5]);
    b3_g(st, 3, 7, 11, 15, m[6], m[7]);
    b3_g(st, 0, 5, 10, 15, m[8], m[9]);
    b3_g(st, 1, 6, 11, 12, m[10], m[11]);
    b3_g(st, 2, 7, 8, 13, m[12], m[13]);
    b3_g(st, 3, 4, 9, 14, m[14], m[15]);
}

static void b3_compress(const uint32_t cv[8], const uint32_t block_words[16],
                        uint64_t counter, uint32_t block_len, uint32_t flags,
                        uint32_t out[16]) {
    uint32_t st[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3],
        (uint32_t)counter, (uint32_t)(counter >> 32), block_len, flags
    };
    uint32_t m[16];
    std::memcpy(m, block_words, 64);
    b3_round(st, m);
    for (int r = 1; r < 7; ++r) {
        uint32_t pm[16];
        for (int i = 0; i < 16; ++i) pm[i] = m[B3_MSG_PERM[i]];
        std::memcpy(m, pm, 64);
        b3_round(st, m);
    }
    for (int i = 0; i < 8; ++i) {
        out[i] = st[i] ^ st[i + 8];
        out[i + 8] = st[i + 8] ^ cv[i];
    }
}

static void blake3_hash_ref(const uint8_t* __restrict__ input, size_t len, uint8_t out[32]) {
    static constexpr uint32_t CHUNK_START = 1u;
    static constexpr uint32_t CHUNK_END = 2u;
    static constexpr uint32_t PARENT = 4u;
    static constexpr uint32_t ROOT = 8u;

    uint32_t cv_stack[54][8];
    size_t stack_len = 0;
    uint64_t chunk_counter = 0;

    if (len == 0) {
        uint32_t bw[16] = {0};
        uint32_t res[16];
        b3_compress(B3_IV, bw, 0, 0, CHUNK_START | CHUNK_END | ROOT, res);
        std::memcpy(out, res, 32);
        return;
    }

    size_t pos = 0;
    while (pos < len) {
        size_t chunk_len = std::min((size_t)1024, len - pos);
        bool is_last_chunk = (pos + chunk_len == len);
        uint32_t cv[8];
        std::memcpy(cv, B3_IV, 32);

        size_t cpos = 0;
        uint32_t blk_idx = 0;
        while (cpos < chunk_len) {
            size_t take = std::min((size_t)64, chunk_len - cpos);
            uint32_t bw[16] = {0};
            std::memcpy(bw, input + pos + cpos, take);
            uint32_t fl = 0;
            if (blk_idx == 0) fl |= CHUNK_START;
            if (cpos + take == chunk_len) fl |= CHUNK_END;
            bool is_root_only = is_last_chunk && (cpos + take == chunk_len) && (stack_len == 0);
            if (is_root_only) {
                uint32_t res[16];
                b3_compress(cv, bw, chunk_counter, (uint32_t)take, fl | ROOT, res);
                std::memcpy(out, res, 32);
                return;
            }
            uint32_t res[16];
            b3_compress(cv, bw, chunk_counter, (uint32_t)take, fl, res);
            std::memcpy(cv, res, 32);
            cpos += take;
            blk_idx++;
        }

        if (!is_last_chunk) {
            uint64_t total_chunks = chunk_counter + 1;
            while ((total_chunks & 1ULL) == 0 && stack_len > 0) {
                uint32_t bw[16];
                std::memcpy(bw, cv_stack[stack_len - 1], 32);
                std::memcpy(bw + 8, cv, 32);
                stack_len--;
                uint32_t res[16];
                b3_compress(B3_IV, bw, 0, 64, PARENT, res);
                std::memcpy(cv, res, 32);
                total_chunks >>= 1;
            }
            std::memcpy(cv_stack[stack_len++], cv, 32);
        } else {
            while (stack_len > 0) {
                uint32_t bw[16];
                std::memcpy(bw, cv_stack[stack_len - 1], 32);
                std::memcpy(bw + 8, cv, 32);
                stack_len--;
                uint32_t fl = PARENT | (stack_len == 0 ? ROOT : 0);
                uint32_t res[16];
                b3_compress(B3_IV, bw, 0, 64, fl, res);
                if (stack_len == 0) {
                    std::memcpy(out, res, 32);
                    return;
                }
                std::memcpy(cv, res, 32);
            }
        }
        chunk_counter++;
        pos += chunk_len;
    }
}

// 2. Peak-LTO C Base64 LUT encode & decode
static const char B64_ENC[65] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static uint8_t B64_DEC[256];
static void init_b64_dec() {
    std::memset(B64_DEC, 0xff, 256);
    for (int i = 0; i < 64; ++i) B64_DEC[(uint8_t)B64_ENC[i]] = (uint8_t)i;
}

static size_t base64_encode_c(const uint8_t* __restrict__ src, size_t n, uint8_t* __restrict__ dst) {
    size_t i = 0, o = 0;
    while (i + 3 <= n) {
        uint32_t v = ((uint32_t)src[i] << 16) | ((uint32_t)src[i + 1] << 8) | (uint32_t)src[i + 2];
        dst[o] = (uint8_t)B64_ENC[(v >> 18) & 63];
        dst[o + 1] = (uint8_t)B64_ENC[(v >> 12) & 63];
        dst[o + 2] = (uint8_t)B64_ENC[(v >> 6) & 63];
        dst[o + 3] = (uint8_t)B64_ENC[v & 63];
        i += 3;
        o += 4;
    }
    if (i < n) {
        uint32_t b0 = src[i];
        if (i + 1 < n) {
            uint32_t b1 = src[i + 1];
            uint32_t v = (b0 << 16) | (b1 << 8);
            dst[o] = (uint8_t)B64_ENC[(v >> 18) & 63];
            dst[o + 1] = (uint8_t)B64_ENC[(v >> 12) & 63];
            dst[o + 2] = (uint8_t)B64_ENC[(v >> 6) & 63];
            dst[o + 3] = '=';
        } else {
            uint32_t v = b0 << 16;
            dst[o] = (uint8_t)B64_ENC[(v >> 18) & 63];
            dst[o + 1] = (uint8_t)B64_ENC[(v >> 12) & 63];
            dst[o + 2] = '=';
            dst[o + 3] = '=';
        }
        o += 4;
    }
    return o;
}

static size_t base64_decode_c(const uint8_t* __restrict__ src, size_t n, uint8_t* __restrict__ dst) {
    if ((n & 3) != 0) return 0;
    if (n == 0) return 0;
    size_t pad = 0;
    if (src[n - 1] == '=') pad++;
    if (n >= 2 && src[n - 2] == '=') pad++;
    size_t full_end = pad ? (n - 4) : n;
    size_t i = 0, o = 0;
    uint32_t err = 0;
    while (i < full_end) {
        uint32_t d0 = B64_DEC[src[i]];
        uint32_t d1 = B64_DEC[src[i + 1]];
        uint32_t d2 = B64_DEC[src[i + 2]];
        uint32_t d3 = B64_DEC[src[i + 3]];
        err |= (d0 | d1 | d2 | d3);
        uint32_t v = (d0 << 18) | (d1 << 12) | (d2 << 6) | d3;
        dst[o] = (uint8_t)(v >> 16);
        dst[o + 1] = (uint8_t)(v >> 8);
        dst[o + 2] = (uint8_t)v;
        i += 4;
        o += 3;
    }
    if (pad == 1) {
        uint32_t d0 = B64_DEC[src[i]];
        uint32_t d1 = B64_DEC[src[i + 1]];
        uint32_t d2 = B64_DEC[src[i + 2]];
        err |= (d0 | d1 | d2);
        uint32_t v = (d0 << 18) | (d1 << 12) | (d2 << 6);
        dst[o++] = (uint8_t)(v >> 16);
        dst[o++] = (uint8_t)(v >> 8);
    } else if (pad == 2) {
        uint32_t d0 = B64_DEC[src[i]];
        uint32_t d1 = B64_DEC[src[i + 1]];
        err |= (d0 | d1);
        uint32_t v = (d0 << 18) | (d1 << 12);
        dst[o++] = (uint8_t)(v >> 16);
    }
    return (err & 0x80u) ? 0 : o;
}

// 3. Peak-LTO C UTF-8 validator & codepoint counter (NEON ASCII fast-path)
static bool utf8_validate_c(const uint8_t* __restrict__ s, size_t n) {
    size_t i = 0;
    while (i < n) {
        if (i + 16 <= n) {
            uint8x16_t v = vld1q_u8(s + i);
            if (vmaxvq_u8(v) < 0x80) {
                i += 16;
                continue;
            }
        }
        uint8_t b0 = s[i];
        if (b0 < 0x80) {
            i++;
        } else if (b0 >= 0xC2 && b0 <= 0xDF) {
            if (i + 1 >= n || (s[i + 1] & 0xC0) != 0x80) return false;
            i += 2;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            if (i + 2 >= n) return false;
            uint8_t b1 = s[i + 1], b2 = s[i + 2];
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return false;
            if (b0 == 0xE0 && b1 < 0xA0) return false;
            if (b0 == 0xED && b1 >= 0xA0) return false;
            i += 3;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            if (i + 3 >= n) return false;
            uint8_t b1 = s[i + 1], b2 = s[i + 2], b3 = s[i + 3];
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return false;
            if (b0 == 0xF0 && b1 < 0x90) return false;
            if (b0 == 0xF4 && b1 >= 0x90) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

static size_t utf8_count_chars_c(const uint8_t* __restrict__ s, size_t n) {
    size_t i = 0, cnt = 0;
    const uint8x16_t mask = vdupq_n_u8(0xC0);
    const uint8x16_t cont = vdupq_n_u8(0x80);
    const uint8x16_t ones = vdupq_n_u8(1);
    while (i + 16 <= n) {
        uint8x16_t v = vld1q_u8(s + i);
        uint8x16_t is_cont = vceqq_u8(vandq_u8(v, mask), cont);
        uint8x16_t not_cont = vbicq_u8(ones, is_cont);
        cnt += vaddlvq_u8(not_cont);
        i += 16;
    }
    while (i < n) {
        cnt += ((s[i] & 0xC0) != 0x80) ? 1 : 0;
        i++;
    }
    return cnt;
}

// 4. Peak-LTO C RFC 4180 CSV parser (counts rows, total fields, total field bytes)
struct CsvSpan { size_t start, end; bool has_esc; };
static uint64_t csv_parse_all_c(const uint8_t* __restrict__ s, size_t n) {
    size_t pos = 0;
    uint64_t rows = 0, total_fields = 0, total_bytes = 0;
    std::vector<CsvSpan> fields;
    fields.reserve(16);
    const uint8x16_t v_comma = vdupq_n_u8(',');
    const uint8x16_t v_lf = vdupq_n_u8('\n');
    const uint8x16_t v_cr = vdupq_n_u8('\r');
    const uint8x16_t v_quote = vdupq_n_u8('"');

    while (pos < n) {
        fields.clear();
        while (true) {
            if (pos < n && s[pos] == '"') {
                pos++;
                size_t fstart = pos;
                bool esc = false;
                while (pos < n) {
                    while (pos + 16 <= n) {
                        uint8x16_t v = vld1q_u8(s + pos);
                        if (vmaxvq_u8(vceqq_u8(v, v_quote)) == 0) {
                            pos += 16;
                        } else break;
                    }
                    if (pos >= n) break;
                    if (s[pos] == '"') {
                        if (pos + 1 < n && s[pos + 1] == '"') {
                            esc = true;
                            pos += 2;
                        } else {
                            break;
                        }
                    } else {
                        pos++;
                    }
                }
                size_t fend = pos;
                if (pos < n && s[pos] == '"') pos++;
                fields.push_back({fstart, fend, esc});
            } else {
                size_t fstart = pos;
                while (pos + 16 <= n) {
                    uint8x16_t v = vld1q_u8(s + pos);
                    uint8x16_t m = vorrq_u8(vorrq_u8(vceqq_u8(v, v_comma), vceqq_u8(v, v_lf)),
                                            vorrq_u8(vceqq_u8(v, v_cr), vceqq_u8(v, v_quote)));
                    if (vmaxvq_u8(m) == 0) pos += 16;
                    else break;
                }
                while (pos < n && s[pos] != ',' && s[pos] != '\n' && s[pos] != '\r') pos++;
                fields.push_back({fstart, pos, false});
            }
            if (pos < n && s[pos] == ',') {
                pos++;
                continue;
            }
            if (pos < n && s[pos] == '\r') pos++;
            if (pos < n && s[pos] == '\n') pos++;
            break;
        }
        rows++;
        total_fields += fields.size();
        for (const auto& f : fields) total_bytes += (f.end - f.start);
    }
    return (rows << 40) ^ (total_fields << 20) ^ total_bytes;
}

// 5. Peak-LTO C NEON 4-byte prefix skip + exact match for ERROR|FATAL|PANIC|ALERT
static size_t aho_count_c_neon(const uint8_t* __restrict__ s, size_t n) {
    size_t i = 0, cnt = 0;
    const uint8x16_t vE = vdupq_n_u8('E');
    const uint8x16_t vF = vdupq_n_u8('F');
    const uint8x16_t vP = vdupq_n_u8('P');
    const uint8x16_t vA = vdupq_n_u8('A');
    while (i + 16 <= n) {
        uint8x16_t v = vld1q_u8(s + i);
        uint8x16_t m = vorrq_u8(vorrq_u8(vceqq_u8(v, vE), vceqq_u8(v, vF)),
                                vorrq_u8(vceqq_u8(v, vP), vceqq_u8(v, vA)));
        if (vmaxvq_u8(m) == 0) {
            i += 16;
            continue;
        }
        for (size_t k = 0; k < 16 && i + k + 5 <= n; ++k) {
            const uint8_t* p = s + i + k;
            if ((p[0] == 'E' && std::memcmp(p, "ERROR", 5) == 0) ||
                (p[0] == 'F' && std::memcmp(p, "FATAL", 5) == 0) ||
                (p[0] == 'P' && std::memcmp(p, "PANIC", 5) == 0) ||
                (p[0] == 'A' && std::memcmp(p, "ALERT", 5) == 0)) {
                cnt++;
            }
        }
        i += 16;
    }
    while (i + 5 <= n) {
        const uint8_t* p = s + i;
        if ((p[0] == 'E' && std::memcmp(p, "ERROR", 5) == 0) ||
            (p[0] == 'F' && std::memcmp(p, "FATAL", 5) == 0) ||
            (p[0] == 'P' && std::memcmp(p, "PANIC", 5) == 0) ||
            (p[0] == 'A' && std::memcmp(p, "ALERT", 5) == 0)) {
            cnt++;
        }
        i++;
    }
    return cnt;
}

// ---------------------------------------------------------------------------
// zlib gzip helpers
// ---------------------------------------------------------------------------
static std::vector<uint8_t> zlib_gzip_compress_once(const std::vector<uint8_t>& in, int level) {
    z_stream_s zs{};
    if (deflateInit2_(&zs, level, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY,
                      zlibVersion(), (int)sizeof(z_stream_s)) != Z_OK) {
        std::fprintf(stderr, "deflateInit2 failed\n");
        std::exit(1);
    }
    std::vector<uint8_t> out(in.size() + (in.size() >> 3) + 65536);
    zs.next_in = in.data();
    zs.avail_in = (uInt)in.size();
    zs.next_out = out.data();
    zs.avail_out = (uInt)out.size();
    int rc = deflate(&zs, Z_FINISH);
    if (rc != Z_STREAM_END) {
        std::fprintf(stderr, "deflate failed: %d\n", rc);
        std::exit(1);
    }
    out.resize(zs.total_out);
    deflateEnd(&zs);
    return out;
}

static std::vector<uint8_t> zlib_gzip_decompress_once(const std::vector<uint8_t>& in, size_t max_out) {
    z_stream_s zs{};
    if (inflateInit2_(&zs, 15 + 16, zlibVersion(), (int)sizeof(z_stream_s)) != Z_OK) {
        std::fprintf(stderr, "inflateInit2 failed\n");
        std::exit(1);
    }
    std::vector<uint8_t> out(max_out + 1024);
    zs.next_in = in.data();
    zs.avail_in = (uInt)in.size();
    zs.next_out = out.data();
    zs.avail_out = (uInt)out.size();
    int rc = inflate(&zs, Z_FINISH);
    if (rc != Z_STREAM_END) {
        std::fprintf(stderr, "inflate failed: %d (%s)\n", rc, zs.msg ? zs.msg : "");
        std::exit(1);
    }
    out.resize(zs.total_out);
    inflateEnd(&zs);
    return out;
}

int main(int argc, char** argv) {
    init_b64_dec();
    if (argc < 2) {
        std::fprintf(stderr, "usage: ext_bench <mode> ...\n");
        return 1;
    }
    std::string mode = argv[1];

    // Cross-compat dump / verify mode
    if (mode == "dump") {
        // ext_bench dump <op> <in_path> <out_path>
        std::string op = argv[2];
        auto in = read_file(argv[3]);
        if (op == "gzip_l1") {
            auto out = zlib_gzip_compress_once(in, 1);
            write_file(argv[4], out.data(), out.size());
        } else if (op == "gzip_l6") {
            auto out = zlib_gzip_compress_once(in, 6);
            write_file(argv[4], out.data(), out.size());
        } else if (op == "gunzip") {
            auto out = zlib_gzip_decompress_once(in, 16 * 1024 * 1024);
            write_file(argv[4], out.data(), out.size());
        } else if (op == "zstd_l1" || op == "zstd_l3") {
            int lvl = (op == "zstd_l1") ? 1 : 3;
            size_t bound = ZSTD_compressBound(in.size());
            std::vector<uint8_t> out(bound);
            size_t r = ZSTD_compress(out.data(), bound, in.data(), in.size(), lvl);
            if (ZSTD_isError(r)) { std::fprintf(stderr, "zstd err: %s\n", ZSTD_getErrorName(r)); return 1; }
            write_file(argv[4], out.data(), r);
        } else if (op == "unzstd") {
            unsigned long long dsz = ZSTD_getFrameContentSize(in.data(), in.size());
            size_t cap = (dsz != ZSTD_CONTENTSIZE_UNKNOWN && dsz != ZSTD_CONTENTSIZE_ERROR) ? (size_t)dsz : (16 * 1024 * 1024);
            std::vector<uint8_t> out(cap);
            size_t r = ZSTD_decompress(out.data(), cap, in.data(), in.size());
            if (ZSTD_isError(r)) { std::fprintf(stderr, "unzstd err: %s\n", ZSTD_getErrorName(r)); return 1; }
            write_file(argv[4], out.data(), r);
        } else if (op == "lz4") {
            int bound = LZ4_compressBound((int)in.size());
            std::vector<uint8_t> out((size_t)bound);
            int r = LZ4_compress_default((const char*)in.data(), (char*)out.data(), (int)in.size(), bound);
            if (r <= 0) { std::fprintf(stderr, "lz4 err\n"); return 1; }
            write_file(argv[4], out.data(), (size_t)r);
        } else if (op == "unlz4") {
            size_t orig_len = (size_t)std::stoull(argv[5]);
            std::vector<uint8_t> out(orig_len);
            int r = LZ4_decompress_safe((const char*)in.data(), (char*)out.data(), (int)in.size(), (int)orig_len);
            if (r < 0) { std::fprintf(stderr, "unlz4 err %d\n", r); return 1; }
            write_file(argv[4], out.data(), (size_t)r);
        } else if (op == "b64_enc") {
            std::vector<uint8_t> out(((in.size() + 2) / 3) * 4 + 4);
            size_t r = base64_encode_c(in.data(), in.size(), out.data());
            write_file(argv[4], out.data(), r);
        } else {
            std::fprintf(stderr, "unknown dump op: %s\n", op.c_str());
            return 1;
        }
        return 0;
    }

    // Benchmark mode: ext_bench bench <op> <file> <iters> [extra]
    if (mode != "bench" || argc < 5) {
        std::fprintf(stderr, "usage: ext_bench bench <op> <file> <iters> [extra]\n");
        return 1;
    }
    std::string op = argv[2];
    auto in = read_file(argv[3]);
    int iters = std::atoi(argv[4]);
    if (iters < 1) iters = 1;

    if (op == "gzip_compress_l1" || op == "gzip_compress_l6") {
        int level = (op == "gzip_compress_l1") ? 1 : 6;
        z_stream_s zs{};
        deflateInit2_(&zs, level, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY,
                      zlibVersion(), (int)sizeof(z_stream_s));
        std::vector<uint8_t> out(in.size() + (in.size() >> 3) + 65536);
        auto run_once = [&]() -> size_t {
            deflateReset(&zs);
            zs.next_in = in.data();
            zs.avail_in = (uInt)in.size();
            zs.next_out = out.data();
            zs.avail_out = (uInt)out.size();
            deflate(&zs, Z_FINISH);
            return zs.total_out;
        };
        size_t out_sz = run_once();
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            out_sz = run_once();
            acc ^= out_sz;
        }
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        uint64_t ck = fnv1a_bytes(out.data(), out_sz);
        deflateEnd(&zs);
        std::printf("RESULT %s bytes=%zu out_bytes=%zu checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), out_sz, (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "gzip_decompress") {
        size_t orig_len = (size_t)std::stoull(argv[5]);
        z_stream_s zs{};
        inflateInit2_(&zs, 15 + 16, zlibVersion(), (int)sizeof(z_stream_s));
        std::vector<uint8_t> out(orig_len + 1024);
        auto run_once = [&]() -> size_t {
            inflateReset(&zs);
            zs.next_in = in.data();
            zs.avail_in = (uInt)in.size();
            zs.next_out = out.data();
            zs.avail_out = (uInt)out.size();
            inflate(&zs, Z_FINISH);
            return zs.total_out;
        };
        size_t out_sz = run_once();
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            out_sz = run_once();
            acc += out[0];
        }
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        uint64_t ck = fnv1a_bytes(out.data(), out_sz);
        inflateEnd(&zs);
        std::printf("RESULT %s bytes=%zu out_bytes=%zu checksum=%llu ns=%llu\n",
                    op.c_str(), out_sz, out_sz, (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "zstd_compress_l1" || op == "zstd_compress_l3") {
        int level = (op == "zstd_compress_l1") ? 1 : 3;
        ZSTD_CCtx* cctx = ZSTD_createCCtx();
        size_t bound = ZSTD_compressBound(in.size());
        std::vector<uint8_t> out(bound);
        size_t out_sz = ZSTD_compressCCtx(cctx, out.data(), bound, in.data(), in.size(), level);
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            out_sz = ZSTD_compressCCtx(cctx, out.data(), bound, in.data(), in.size(), level);
            acc ^= out_sz;
        }
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        uint64_t ck = fnv1a_bytes(out.data(), out_sz);
        ZSTD_freeCCtx(cctx);
        std::printf("RESULT %s bytes=%zu out_bytes=%zu checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), out_sz, (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "zstd_decompress") {
        size_t orig_len = (size_t)std::stoull(argv[5]);
        ZSTD_DCtx* dctx = ZSTD_createDCtx();
        std::vector<uint8_t> out(orig_len);
        size_t out_sz = ZSTD_decompressDCtx(dctx, out.data(), orig_len, in.data(), in.size());
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            out_sz = ZSTD_decompressDCtx(dctx, out.data(), orig_len, in.data(), in.size());
            acc += out[0];
        }
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        uint64_t ck = fnv1a_bytes(out.data(), out_sz);
        ZSTD_freeDCtx(dctx);
        std::printf("RESULT %s bytes=%zu out_bytes=%zu checksum=%llu ns=%llu\n",
                    op.c_str(), out_sz, out_sz, (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "lz4_compress") {
        int bound = LZ4_compressBound((int)in.size());
        std::vector<uint8_t> out((size_t)bound);
        int out_sz = LZ4_compress_default((const char*)in.data(), (char*)out.data(), (int)in.size(), bound);
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            out_sz = LZ4_compress_default((const char*)in.data(), (char*)out.data(), (int)in.size(), bound);
            acc ^= (uint64_t)out_sz;
        }
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        uint64_t ck = fnv1a_bytes(out.data(), (size_t)out_sz);
        std::printf("RESULT %s bytes=%zu out_bytes=%d checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), out_sz, (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "lz4_decompress") {
        size_t orig_len = (size_t)std::stoull(argv[5]);
        std::vector<uint8_t> out(orig_len);
        int out_sz = LZ4_decompress_safe((const char*)in.data(), (char*)out.data(), (int)in.size(), (int)orig_len);
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            out_sz = LZ4_decompress_safe((const char*)in.data(), (char*)out.data(), (int)in.size(), (int)orig_len);
            acc += out[0];
        }
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        uint64_t ck = fnv1a_bytes(out.data(), (size_t)out_sz);
        std::printf("RESULT %s bytes=%zu out_bytes=%d checksum=%llu ns=%llu\n",
                    op.c_str(), (size_t)out_sz, out_sz, (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "crc32_ieee") {
        uLong c = crc32(0L, in.data(), (uInt)in.size());
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            do_not_optimize_ptr(in.data());
            c = crc32(0L, in.data(), (uInt)in.size());
            acc ^= (uint64_t)c;
        }
        do_not_optimize_u64(acc);
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        std::printf("RESULT %s bytes=%zu out_bytes=4 checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), (unsigned long long)((uint32_t)c ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "adler32") {
        uLong a = adler32(1L, in.data(), (uInt)in.size());
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            do_not_optimize_ptr(in.data());
            a = adler32(1L, in.data(), (uInt)in.size());
            acc ^= (uint64_t)a;
        }
        do_not_optimize_u64(acc);
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        std::printf("RESULT %s bytes=%zu out_bytes=4 checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), (unsigned long long)((uint32_t)a ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "sha256_c_scalar") {
        uint8_t digest[32];
        sha256_scalar_c(in.data(), in.size(), digest);
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            do_not_optimize_ptr(in.data());
            sha256_scalar_c(in.data(), in.size(), digest);
            acc ^= digest[0];
        }
        do_not_optimize_u64(acc);
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        uint64_t ck = fnv1a_bytes(digest, 32);
        std::printf("RESULT %s bytes=%zu out_bytes=32 checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "sha256_openssl") {
        EVP_MD_CTX* ctx = EVP_MD_CTX_new();
        const EVP_MD* md = EVP_sha256();
        uint8_t digest[32];
        unsigned int dlen = 32;
        EVP_DigestInit_ex(ctx, md, nullptr);
        EVP_DigestUpdate(ctx, in.data(), in.size());
        EVP_DigestFinal_ex(ctx, digest, &dlen);
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            EVP_DigestInit_ex(ctx, md, nullptr);
            EVP_DigestUpdate(ctx, in.data(), in.size());
            EVP_DigestFinal_ex(ctx, digest, &dlen);
            acc ^= digest[0];
        }
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        EVP_MD_CTX_free(ctx);
        uint64_t ck = fnv1a_bytes(digest, 32);
        std::printf("RESULT %s bytes=%zu out_bytes=32 checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "blake3_c") {
        uint8_t digest[32];
        blake3_hash_ref(in.data(), in.size(), digest);
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            do_not_optimize_ptr(in.data());
            blake3_hash_ref(in.data(), in.size(), digest);
            acc ^= digest[0];
        }
        do_not_optimize_u64(acc);
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        uint64_t ck = fnv1a_bytes(digest, 32);
        std::printf("RESULT %s bytes=%zu out_bytes=32 checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "chacha20_openssl") {
        uint8_t key[32];
        for (int i = 0; i < 32; ++i) key[i] = (uint8_t)i;
        // OpenSSL EVP_chacha20 IV is 16 bytes: 4-byte LE counter + 12-byte nonce
        uint8_t iv[16] = {1, 0, 0, 0, 0, 0, 0, 0x4a, 0, 0, 0, 0, 0, 0, 0, 0};
        EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
        std::vector<uint8_t> out(in.size());
        int outl = 0;
        EVP_EncryptInit_ex(ctx, EVP_chacha20(), nullptr, key, iv);
        EVP_EncryptUpdate(ctx, out.data(), &outl, in.data(), (int)in.size());
        uint64_t ck = fnv1a_bytes(out.data(), in.size());
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            EVP_EncryptInit_ex(ctx, EVP_chacha20(), nullptr, key, iv);
            EVP_EncryptUpdate(ctx, out.data(), &outl, in.data(), (int)in.size());
            acc ^= out[0];
        }
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        EVP_CIPHER_CTX_free(ctx);
        std::printf("RESULT %s bytes=%zu out_bytes=%zu checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), in.size(), (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "base64_encode_openssl") {
        std::vector<uint8_t> out(((in.size() + 2) / 3) * 4 + 4);
        int out_sz = EVP_EncodeBlock(out.data(), in.data(), (int)in.size());
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            out_sz = EVP_EncodeBlock(out.data(), in.data(), (int)in.size());
            acc ^= out[0];
        }
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        uint64_t ck = fnv1a_bytes(out.data(), (size_t)out_sz);
        std::printf("RESULT %s bytes=%zu out_bytes=%d checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), out_sz, (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "base64_encode_c") {
        std::vector<uint8_t> out(((in.size() + 2) / 3) * 4 + 4);
        size_t out_sz = base64_encode_c(in.data(), in.size(), out.data());
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            do_not_optimize_ptr(in.data());
            out_sz = base64_encode_c(in.data(), in.size(), out.data());
            acc ^= out[0];
            do_not_optimize_ptr(out.data());
        }
        do_not_optimize_u64(acc);
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        uint64_t ck = fnv1a_bytes(out.data(), out_sz);
        std::printf("RESULT %s bytes=%zu out_bytes=%zu checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), out_sz, (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "base64_decode_openssl") {
        std::vector<uint8_t> out((in.size() / 4) * 3 + 4);
        int out_sz = EVP_DecodeBlock(out.data(), in.data(), (int)in.size());
        // EVP_DecodeBlock includes padding zero bytes in return length
        size_t pad = 0;
        if (in.size() >= 1 && in[in.size() - 1] == '=') pad++;
        if (in.size() >= 2 && in[in.size() - 2] == '=') pad++;
        size_t real_sz = (size_t)out_sz - pad;
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            do_not_optimize_ptr(in.data());
            out_sz = EVP_DecodeBlock(out.data(), in.data(), (int)in.size());
            acc ^= out[0];
            do_not_optimize_ptr(out.data());
        }
        do_not_optimize_u64(acc);
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        uint64_t ck = fnv1a_bytes(out.data(), real_sz);
        std::printf("RESULT %s bytes=%zu out_bytes=%zu checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), real_sz, (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "base64_decode_c") {
        std::vector<uint8_t> out((in.size() / 4) * 3 + 4);
        size_t out_sz = base64_decode_c(in.data(), in.size(), out.data());
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            do_not_optimize_ptr(in.data());
            out_sz = base64_decode_c(in.data(), in.size(), out.data());
            acc ^= out[0];
            do_not_optimize_ptr(out.data());
        }
        do_not_optimize_u64(acc);
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        uint64_t ck = fnv1a_bytes(out.data(), out_sz);
        std::printf("RESULT %s bytes=%zu out_bytes=%zu checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), out_sz, (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "json_c") {
        in.push_back(0);
        json_object* root = json_tokener_parse((const char*)in.data());
        size_t len = root ? json_object_array_length(root) : 0;
        if (root) json_object_put(root);
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            root = json_tokener_parse((const char*)in.data());
            acc += json_object_array_length(root);
            json_object_put(root);
        }
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        std::printf("RESULT %s bytes=%zu out_bytes=%zu checksum=%llu ns=%llu\n",
                    op.c_str(), in.size() - 1, len, (unsigned long long)(len ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "fastjson") {
        in.push_back(0);
        fjson_object* root = fjson_tokener_parse((const char*)in.data());
        int len = root ? fjson_object_array_length(root) : 0;
        if (root) fjson_object_put(root);
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            root = fjson_tokener_parse((const char*)in.data());
            acc += (uint64_t)fjson_object_array_length(root);
            fjson_object_put(root);
        }
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        std::printf("RESULT %s bytes=%zu out_bytes=%d checksum=%llu ns=%llu\n",
                    op.c_str(), in.size() - 1, len, (unsigned long long)((uint64_t)len ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "sort_u64_cpp") {
        size_t n = in.size() / 8;
        std::vector<std::vector<uint64_t>> copies((size_t)iters, std::vector<uint64_t>(n));
        for (int i = 0; i < iters; ++i) std::memcpy(copies[(size_t)i].data(), in.data(), n * 8);
        // warmup
        std::vector<uint64_t> warm(n);
        std::memcpy(warm.data(), in.data(), n * 8);
        std::sort(warm.begin(), warm.end());
        uint64_t ck = fnv1a_bytes((const uint8_t*)warm.data(), n * 8);
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            std::sort(copies[(size_t)i].begin(), copies[(size_t)i].end());
            acc ^= copies[(size_t)i][0] ^ copies[(size_t)i][n - 1];
        }
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        std::printf("RESULT %s bytes=%zu out_bytes=%zu checksum=%llu ns=%llu\n",
                    op.c_str(), n * 8, n * 8, (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "utf8_validate_c") {
        bool ok = utf8_validate_c(in.data(), in.size());
        size_t chars = utf8_count_chars_c(in.data(), in.size());
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            do_not_optimize_ptr(in.data());
            acc += utf8_validate_c(in.data(), in.size()) ? 1 : 0;
        }
        do_not_optimize_u64(acc);
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        std::printf("RESULT %s bytes=%zu out_bytes=%zu checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), chars, (unsigned long long)((ok ? chars : 0) ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "utf8_count_c") {
        size_t chars = utf8_count_chars_c(in.data(), in.size());
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            do_not_optimize_ptr(in.data());
            acc += utf8_count_chars_c(in.data(), in.size());
        }
        do_not_optimize_u64(acc);
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        std::printf("RESULT %s bytes=%zu out_bytes=%zu checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), chars, (unsigned long long)(chars ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "csv_parse_c") {
        uint64_t ck = csv_parse_all_c(in.data(), in.size());
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            do_not_optimize_ptr(in.data());
            acc ^= csv_parse_all_c(in.data(), in.size());
        }
        do_not_optimize_u64(acc);
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        std::printf("RESULT %s bytes=%zu out_bytes=0 checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), (unsigned long long)(ck ^ (acc & 0)), (unsigned long long)dt);
    } else if (op == "aho_simd_c") {
        size_t cnt = aho_count_c_neon(in.data(), in.size());
        uint64_t t0 = now_ns();
        uint64_t acc = 0;
        for (int i = 0; i < iters; ++i) {
            do_not_optimize_ptr(in.data());
            acc += aho_count_c_neon(in.data(), in.size());
        }
        do_not_optimize_u64(acc);
        uint64_t dt = (now_ns() - t0) / (uint64_t)iters;
        std::printf("RESULT %s bytes=%zu out_bytes=%zu checksum=%llu ns=%llu\n",
                    op.c_str(), in.size(), cnt, (unsigned long long)(cnt ^ (acc & 0)), (unsigned long long)dt);
    } else {
        std::fprintf(stderr, "unknown bench op: %s\n", op.c_str());
        return 1;
    }
    return 0;
}
