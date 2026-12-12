#pragma once
#include "gguf.hpp"
#include "threadpool.hpp"
#include <immintrin.h>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include <sys/mman.h>

#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512VNNI__) || !defined(__AVX512BF16__)
#error "bilge-amd requires an AVX-512 VNNI + BF16 capable x86-64 CPU (e.g. AMD Zen 4 / Zen 5). Build with -march=native."
#endif

// ============================================================================
// AVX-512 Math Primitives (~1e-6 accuracy)
// ============================================================================

static inline __m512 avx512_exp_ps(__m512 x) {
    const __m512 max_x = _mm512_set1_ps(88.3762626647949f);
    const __m512 min_x = _mm512_set1_ps(-88.3762626647949f);
    x = _mm512_max_ps(_mm512_min_ps(x, max_x), min_x);

    const __m512 log2e  = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);

    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r  = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r         = _mm512_fnmadd_ps(fx, ln2_lo, r);

    __m512 y = _mm512_set1_ps(1.9875691500e-4f);
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.3981999507e-3f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(8.3334519073e-3f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(4.1665795894e-2f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.6666665459e-1f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(5.0000001201e-1f));
    y = _mm512_fmadd_ps(y, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));

    __m512i emm0 = _mm512_add_epi32(_mm512_cvtps_epi32(fx), _mm512_set1_epi32(127));
    __m512 pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(emm0, 23));
    return _mm512_mul_ps(y, pow2n);
}

static inline __m512 avx512_silu_ps(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 ex = avx512_exp_ps(_mm512_sub_ps(_mm512_setzero_ps(), x));
    return _mm512_div_ps(x, _mm512_add_ps(one, ex));
}

static inline float bf16_to_f32_scalar(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16_scalar(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

static inline void bf16_to_f32_avx512(const uint16_t* __restrict src, float* __restrict dst, int n) {
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m256i bh = _mm256_loadu_si256((const __m256i*)(src + i));
        __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(bh), 16);
        _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(u32));
    }
    for (; i < n; i++) dst[i] = bf16_to_f32_scalar(src[i]);
}

static inline void f32_to_bf16_avx512(const float* __restrict src, uint16_t* __restrict dst, int n) {
    int i = 0;
    for (; i + 31 < n; i += 32) {
        __m512 v0 = _mm512_loadu_ps(src + i);
        __m512 v1 = _mm512_loadu_ps(src + i + 16);
        __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
        _mm512_storeu_si512((__m512i*)(dst + i), (__m512i)bh);
    }
    for (; i < n; i++) dst[i] = f32_to_bf16_scalar(src[i]);
}

static inline void f16_to_f32_avx512(const uint16_t* __restrict src, float* __restrict dst, int n) {
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m256i h = _mm256_loadu_si256((const __m256i*)(src + i));
        _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(h));
    }
    for (; i < n; i++) dst[i] = _cvtsh_ss(src[i]);
}

static inline void rmsnorm_avx512(float* out, const float* x, const float* __restrict w, int n, float eps) {
    __m512 ss0 = _mm512_setzero_ps();
    __m512 ss1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 31 < n; i += 32) {
        __m512 a = _mm512_loadu_ps(x + i);
        __m512 b = _mm512_loadu_ps(x + i + 16);
        ss0 = _mm512_fmadd_ps(a, a, ss0);
        ss1 = _mm512_fmadd_ps(b, b, ss1);
    }
    for (; i + 15 < n; i += 16) {
        __m512 a = _mm512_loadu_ps(x + i);
        ss0 = _mm512_fmadd_ps(a, a, ss0);
    }
    float sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(ss0, ss1));
    for (; i < n; i++) sum_sq += x[i] * x[i];

    float inv = 1.0f / std::sqrt(sum_sq / (float)n + eps);
    __m512 vinv = _mm512_set1_ps(inv);
    i = 0;
    if (w) {
        for (; i + 31 < n; i += 32) {
            __m512 a = _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv);
            __m512 b = _mm512_mul_ps(_mm512_loadu_ps(x + i + 16), vinv);
            _mm512_storeu_ps(out + i,      _mm512_mul_ps(a, _mm512_loadu_ps(w + i)));
            _mm512_storeu_ps(out + i + 16, _mm512_mul_ps(b, _mm512_loadu_ps(w + i + 16)));
        }
        for (; i + 15 < n; i += 16) {
            __m512 a = _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv);
            _mm512_storeu_ps(out + i, _mm512_mul_ps(a, _mm512_loadu_ps(w + i)));
        }
        for (; i < n; i++) out[i] = x[i] * inv * w[i];
    } else {
        for (; i + 15 < n; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv));
        }
        for (; i < n; i++) out[i] = x[i] * inv;
    }
}

static inline void rope_neox_avx512(float* __restrict v, int head_dim, const float* __restrict cos_row, const float* __restrict sin_row) {
    int half = head_dim >> 1;
    int i = 0;
    for (; i + 15 < half; i += 16) {
        __m512 x0 = _mm512_loadu_ps(v + i);
        __m512 x1 = _mm512_loadu_ps(v + i + half);
        __m512 c  = _mm512_loadu_ps(cos_row + i);
        __m512 s  = _mm512_loadu_ps(sin_row + i);
        __m512 y0 = _mm512_fnmadd_ps(x1, s, _mm512_mul_ps(x0, c));
        __m512 y1 = _mm512_fmadd_ps(x0, s, _mm512_mul_ps(x1, c));
        _mm512_storeu_ps(v + i,        y0);
        _mm512_storeu_ps(v + i + half, y1);
    }
    for (; i < half; i++) {
        float x0 = v[i], x1 = v[i + half];
        float c = cos_row[i], s = sin_row[i];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

// ============================================================================
// Activation Quantization (Q8_0 SoA + BF16 for Prefill GEMM, cols <= 16384)
// ============================================================================

struct ActQ8 {
    static constexpr int MAX_COLS = 16384;
    static constexpr int MAX_B32  = MAX_COLS / 32; // 512
    static constexpr int MAX_B16  = MAX_COLS / 16; // 1024

    alignas(64) int8_t   qs[MAX_COLS];        // standard order: [0..31, 32..63, ...] (Q8_0, Q4_K, Q6_K, Q4_G128)
    alignas(64) int8_t   qs_swiz[MAX_COLS];   // swizzled: [b0_lo16, b1_lo16, b0_hi16, b1_hi16] (Q4_0, IQ4_NL)
    alignas(64) uint16_t bf16[MAX_COLS];      // BF16 copy for Zen 5 vdpbf16ps prefill GEMM & BF16 weights!
    alignas(64) float    d[MAX_B32];          // per-32 scale
    alignas(64) float    d_sum1[MAX_B32];     // d[b] * sum(qs[b*32..+31])       (Q4_K min term)
    alignas(64) float    d_sum8[MAX_B32];     // d[b] *   8.0f * sum(qs)         (Q4_0, Q4_G128)
    alignas(64) float    d_sum128[MAX_B32];   // d[b] * 128.0f * sum(qs)         (Q8_0, IQ4_NL)
    alignas(64) float    d_sum32_16[MAX_B16]; // d[b16/2] * 32.0f * sum(16 elem) (Q6_K)
};

static inline void quantize_act_q8_block32(const float* __restrict xb, int b, ActQ8& __restrict out, bool also_bf16 = false) {
    __m512 v0 = _mm512_loadu_ps(xb);
    __m512 v1 = _mm512_loadu_ps(xb + 16);
    float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out.d[b] = d;
    __m512 vid = _mm512_set1_ps(id);
    __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, vid));
    __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, vid));
    int32_t s0 = _mm512_reduce_add_epi32(q0);
    int32_t s1 = _mm512_reduce_add_epi32(q1);
    float ds1 = d * (float)(s0 + s1);
    out.d_sum1[b]   = ds1;
    out.d_sum8[b]   = ds1 * 8.0f;
    out.d_sum128[b] = ds1 * 128.0f;
    out.d_sum32_16[2 * b + 0] = d * 32.0f * (float)s0;
    out.d_sum32_16[2 * b + 1] = d * 32.0f * (float)s1;

    __m128i b0 = _mm512_cvtsepi32_epi8(q0);
    __m128i b1 = _mm512_cvtsepi32_epi8(q1);
    _mm_storeu_si128((__m128i*)(out.qs + (b << 5)),      b0);
    _mm_storeu_si128((__m128i*)(out.qs + (b << 5) + 16), b1);

    int bp = b >> 1;
    int odd = b & 1;
    _mm_storeu_si128((__m128i*)(out.qs_swiz + (bp << 6) + (odd << 4)),      b0);
    _mm_storeu_si128((__m128i*)(out.qs_swiz + (bp << 6) + 32 + (odd << 4)), b1);

    if (also_bf16) {
        __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
        _mm512_storeu_si512((__m512i*)(out.bf16 + (b << 5)), (__m512i)bh);
    }
}

static inline void quantize_act_q8(const float* __restrict x, int n, ActQ8& __restrict out, bool also_bf16 = false) {
    int nb = n >> 5;
    for (int b = 0; b < nb; b++) {
        quantize_act_q8_block32(x + (b << 5), b, out, also_bf16);
    }
}

static inline __m512 broadcast_pair_8_8(float s0, float s1) {
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(s0)), _mm256_set1_ps(s1), 1);
}

static inline __m512 broadcast_pair_4_4_4_4(float s0, float s1) {
    __m256 p = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(s0)), _mm_set1_ps(s1), 1);
    return _mm512_broadcast_f32x8(p);
}

static inline __m512 broadcast_quad_4x4(const __m128 v4) {
    const __m512i idx = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    return _mm512_permutexvar_ps(idx, _mm512_castps128_ps512(v4));
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    __m128 sums = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

// ============================================================================
// Scalar Row Dequantizers & Quantizers
// ============================================================================

static inline void dequant_block_q4_0(const block_q4_0& b, float* dst) {
    float d = _cvtsh_ss(b.d);
    for (int i = 0; i < 16; i++) {
        dst[i]      = ((int)(b.qs[i] & 0x0F) - 8) * d;
        dst[i + 16] = ((int)(b.qs[i] >> 4)   - 8) * d;
    }
}

static inline void dequant_block_q8_0(const block_q8_0& b, float* dst) {
    float d = _cvtsh_ss(b.d);
    for (int i = 0; i < 32; i++) dst[i] = (float)b.qs[i] * d;
}

static inline void dequant_block_iq4_nl(const block_iq4_nl& b, float* dst) {
    static const int8_t kvalues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    float d = _cvtsh_ss(b.d);
    for (int i = 0; i < 16; i++) {
        dst[i]      = (float)kvalues[b.qs[i] & 0x0F] * d;
        dst[i + 16] = (float)kvalues[b.qs[i] >> 4]   * d;
    }
}

static inline void dequant_block_q4_K(const block_q4_K& b, float* dst) {
    float d = _cvtsh_ss(b.d);
    float dmin = _cvtsh_ss(b.dmin);
    uint8_t sc[8], mn[8];
    for (int j = 0; j < 4; j++) {
        sc[j] = b.scales[j] & 63;
        mn[j] = b.scales[j + 4] & 63;
    }
    for (int j = 4; j < 8; j++) {
        sc[j] = (uint8_t)((b.scales[j + 4] & 0x0F) | ((b.scales[j - 4] >> 6) << 4));
        mn[j] = (uint8_t)((b.scales[j + 4] >> 4)   | ((b.scales[j]     >> 6) << 4));
    }
    const uint8_t* q = b.qs;
    for (int p = 0; p < 4; p++) {
        float d1 = d * sc[2 * p],     m1 = dmin * mn[2 * p];
        float d2 = d * sc[2 * p + 1], m2 = dmin * mn[2 * p + 1];
        for (int l = 0; l < 32; l++) dst[p * 64 + l]      = d1 * (q[l] & 0x0F) - m1;
        for (int l = 0; l < 32; l++) dst[p * 64 + 32 + l] = d2 * (q[l] >> 4)   - m2;
        q += 32;
    }
}

static inline void dequant_block_q6_K(const block_q6_K& b, float* dst) {
    float d = _cvtsh_ss(b.d);
    const uint8_t* ql = b.ql;
    const uint8_t* qh = b.qh;
    const int8_t*  sc = b.scales;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            int q1 = (int)((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
            dst[n + l +  0] = d * sc[is + 0] * q1;
            dst[n + l + 32] = d * sc[is + 2] * q2;
            dst[n + l + 64] = d * sc[is + 4] * q3;
            dst[n + l + 96] = d * sc[is + 6] * q4;
        }
        ql += 64; qh += 32; sc += 8;
    }
}

static inline void dequant_row_ggml(const uint8_t* row_ptr, GGMLType type, float* dst, int cols) {
    switch (type) {
        case GGML_TYPE_F32:  memcpy(dst, row_ptr, (size_t)cols * 4); break;
        case GGML_TYPE_F16:  f16_to_f32_avx512((const uint16_t*)row_ptr, dst, cols); break;
        case GGML_TYPE_BF16: bf16_to_f32_avx512((const uint16_t*)row_ptr, dst, cols); break;
        case GGML_TYPE_Q4_0: {
            const auto* b = (const block_q4_0*)row_ptr;
            for (int i = 0; i < cols / 32; i++) dequant_block_q4_0(b[i], dst + i * 32);
            break;
        }
        case GGML_TYPE_Q8_0: {
            const auto* b = (const block_q8_0*)row_ptr;
            for (int i = 0; i < cols / 32; i++) dequant_block_q8_0(b[i], dst + i * 32);
            break;
        }
        case GGML_TYPE_IQ4_NL: {
            const auto* b = (const block_iq4_nl*)row_ptr;
            for (int i = 0; i < cols / 32; i++) dequant_block_iq4_nl(b[i], dst + i * 32);
            break;
        }
        case GGML_TYPE_Q4_K: {
            const auto* b = (const block_q4_K*)row_ptr;
            for (int i = 0; i < cols / 256; i++) dequant_block_q4_K(b[i], dst + i * 256);
            break;
        }
        case GGML_TYPE_Q6_K: {
            const auto* b = (const block_q6_K*)row_ptr;
            for (int i = 0; i < cols / 256; i++) dequant_block_q6_K(b[i], dst + i * 256);
            break;
        }
        default:
            throw std::runtime_error("Unsupported GGMLType in dequant_row_ggml: " + std::to_string((int)type));
    }
}

static inline size_t ggml_row_bytes(GGMLType type, int cols) {
    switch (type) {
        case GGML_TYPE_F32:    return (size_t)cols * 4;
        case GGML_TYPE_F16:    return (size_t)cols * 2;
        case GGML_TYPE_BF16:   return (size_t)cols * 2;
        case GGML_TYPE_Q4_0:   return (size_t)(cols / 32) * sizeof(block_q4_0);
        case GGML_TYPE_Q8_0:   return (size_t)(cols / 32) * sizeof(block_q8_0);
        case GGML_TYPE_IQ4_NL: return (size_t)(cols / 32) * sizeof(block_iq4_nl);
        case GGML_TYPE_Q4_K:   return (size_t)(cols / 256) * sizeof(block_q4_K);
        case GGML_TYPE_Q6_K:   return (size_t)(cols / 256) * sizeof(block_q6_K);
        default: throw std::runtime_error("Unsupported GGMLType in ggml_row_bytes");
    }
}

static inline uint16_t quant_f32_to_q4_0_blk(const float* src32, uint8_t dst16[16]) {
    float amax = 0.0f, max_v = 0.0f;
    for (int i = 0; i < 32; i++) {
        float av = std::fabs(src32[i]);
        if (av > amax) { amax = av; max_v = src32[i]; }
    }
    float d4 = max_v / -8.0f;
    float id4 = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
    for (int i = 0; i < 16; i++) {
        int q0 = (int)lrintf(src32[i]      * id4 + 8.0f);
        int q1 = (int)lrintf(src32[i + 16] * id4 + 8.0f);
        q0 = std::min(15, std::max(0, q0));
        q1 = std::min(15, std::max(0, q1));
        dst16[i] = (uint8_t)(q0 | (q1 << 4));
    }
    return _cvtss_sh(d4, _MM_FROUND_TO_NEAREST_INT);
}

// Quantize 128 floats to Q4_G128 (4.125 bpw!):
// dst64[0..31]: lo = 0..31, hi = 32..63; dst64[32..63]: lo = 64..95, hi = 96..127
static inline uint16_t quant_f32_to_q4_g128_blk(const float* src128, uint8_t dst64[64]) {
    float amax = 0.0f, max_v = 0.0f;
    for (int i = 0; i < 128; i++) {
        float av = std::fabs(src128[i]);
        if (av > amax) { amax = av; max_v = src128[i]; }
    }
    float d4 = max_v / -8.0f;
    float id4 = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
    for (int i = 0; i < 32; i++) {
        int q0 = std::min(15, std::max(0, (int)lrintf(src128[i]      * id4 + 8.0f)));
        int q1 = std::min(15, std::max(0, (int)lrintf(src128[i + 32] * id4 + 8.0f)));
        dst64[i] = (uint8_t)(q0 | (q1 << 4));
        int q2 = std::min(15, std::max(0, (int)lrintf(src128[i + 64] * id4 + 8.0f)));
        int q3 = std::min(15, std::max(0, (int)lrintf(src128[i + 96] * id4 + 8.0f)));
        dst64[i + 32] = (uint8_t)(q2 | (q3 << 4));
    }
    return _cvtss_sh(d4, _MM_FROUND_TO_NEAREST_INT);
}

static inline uint16_t quant_f32_to_q8_0_u8_blk(const float* src32, uint8_t dst32[32]) {
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(src32[i]));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (int i = 0; i < 32; i++) {
        int q = std::min(127, std::max(-127, (int)lrintf(src32[i] * id)));
        dst32[i] = (uint8_t)((int8_t)q ^ 0x80);
    }
    return _cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT);
}

// ============================================================================
// Repacked 4-Row-Interleaved Tile Structures
// ============================================================================

struct alignas(64) Q4KTile4 {
    uint8_t  qs[4][128];     // 512 bytes (8 cache lines, 64B-aligned)
    uint8_t  scales[4][12];  // 48 bytes
    uint16_t d[4];           // 8 bytes (fp16)
    uint16_t dmin[4];        // 8 bytes (fp16)
};
static_assert(sizeof(Q4KTile4) == 576);

struct Q6KTile4 {
    uint8_t  ql[4][128];     // 512 bytes
    uint8_t  qh[4][64];      // 256 bytes
    int8_t   scales[4][16];  // 64 bytes
    uint16_t d[4];           // 8 bytes (fp16)
};
static_assert(sizeof(Q6KTile4) == 840);

struct Q4Tile4x2 {
    uint8_t  qs[4][32];      // 128 bytes: [b0_16B, b1_16B]
    uint16_t d[8];           // 16 bytes
};
static_assert(sizeof(Q4Tile4x2) == 144);

// Ultra-compact 4.125 bpw (group-128) tile: 4 rows x 128 cols = 264 bytes!
struct Q4G128Tile4 {
    uint8_t  qs[4][64];      // 256 bytes
    uint16_t d[4];           // 8 bytes (fp16)
};
static_assert(sizeof(Q4G128Tile4) == 264);

struct IQ4NLTile4x2 {
    uint8_t  qs[4][32];
    uint16_t d[8];
};
static_assert(sizeof(IQ4NLTile4x2) == 144);

struct Q8Tile4x2 {
    uint8_t  qs[4][64];      // pre-XOR'd with 0x80
    uint16_t d[8];
};
static_assert(sizeof(Q8Tile4x2) == 272);

struct alignas(64) BF16Tile4x32 {
    uint16_t w[4][32];       // 256 bytes (4 cache lines)
};
static_assert(sizeof(BF16Tile4x32) == 256);

// ============================================================================
// Optimized Single-Token Decode Kernels (Zen 5 AVX-512 VNNI + Zero-STLF)
// ============================================================================

static inline void decode_q4k_scales_f32(const uint8_t s12[12], __m256& fsc, __m256& fmn) {
    uint32_t u0, u1, u2;
    memcpy(&u0, s12, 4);
    memcpy(&u1, s12 + 4, 4);
    memcpy(&u2, s12 + 8, 4);
    uint32_t sc_lo = u0 & 0x3F3F3F3Fu;
    uint32_t mn_lo = u1 & 0x3F3F3F3Fu;
    uint32_t sc_hi = (u2 & 0x0F0F0F0Fu) | ((u0 >> 2) & 0x30303030u);
    uint32_t mn_hi = ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 >> 2) & 0x30303030u);
    uint64_t sc8 = (uint64_t)sc_lo | ((uint64_t)sc_hi << 32);
    uint64_t mn8 = (uint64_t)mn_lo | ((uint64_t)mn_hi << 32);
    fsc = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((int64_t)sc8)));
    fmn = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((int64_t)mn8)));
}

// V2 Interleaved Zero-STLF Q4_K Matvec (+8.7% bandwidth over V1, saturates Zen 5 LPDDR5X!)
static inline void matvec_q4k_rg(const Q4KTile4* __restrict rg_tiles, int nsb, const ActQ8& __restrict x, float out[4]) {
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i idx0 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m512i idx1 = _mm512_setr_epi32(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m512i idx2 = _mm512_setr_epi32(4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5);
    const __m512i idx3 = _mm512_setr_epi32(6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7);

    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    __m256 mc0 = _mm256_setzero_ps(), mc1 = _mm256_setzero_ps();
    __m256 mc2 = _mm256_setzero_ps(), mc3 = _mm256_setzero_ps();

    for (int sb = 0; sb < nsb; sb++) {
        _mm_prefetch((const char*)(rg_tiles + sb + 3), _MM_HINT_T0);
        _mm_prefetch((const char*)(rg_tiles + sb + 3) + 256, _MM_HINT_T0);
        const Q4KTile4& t = rg_tiles[sb];
        int b_base = sb << 3;

        alignas(32) float dd[8];
        _mm256_store_ps(dd, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)t.d)));
        __m256 xd = _mm256_load_ps(x.d + b_base);
        __m256 xm = _mm256_load_ps(x.d_sum1 + b_base);

        __m256 fsc, fmn;
        decode_q4k_scales_f32(t.scales[0], fsc, fmn);
        mc0 = _mm256_fmadd_ps(_mm256_mul_ps(fmn, _mm256_set1_ps(dd[4])), xm, mc0);
        __m512 s0 = _mm512_castps256_ps512(_mm256_mul_ps(_mm256_mul_ps(fsc, _mm256_set1_ps(dd[0])), xd));

        decode_q4k_scales_f32(t.scales[1], fsc, fmn);
        mc1 = _mm256_fmadd_ps(_mm256_mul_ps(fmn, _mm256_set1_ps(dd[5])), xm, mc1);
        __m512 s1 = _mm512_castps256_ps512(_mm256_mul_ps(_mm256_mul_ps(fsc, _mm256_set1_ps(dd[1])), xd));

        decode_q4k_scales_f32(t.scales[2], fsc, fmn);
        mc2 = _mm256_fmadd_ps(_mm256_mul_ps(fmn, _mm256_set1_ps(dd[6])), xm, mc2);
        __m512 s2 = _mm512_castps256_ps512(_mm256_mul_ps(_mm256_mul_ps(fsc, _mm256_set1_ps(dd[2])), xd));

        decode_q4k_scales_f32(t.scales[3], fsc, fmn);
        mc3 = _mm256_fmadd_ps(_mm256_mul_ps(fmn, _mm256_set1_ps(dd[7])), xm, mc3);
        __m512 s3 = _mm512_castps256_ps512(_mm256_mul_ps(_mm256_mul_ps(fsc, _mm256_set1_ps(dd[3])), xd));

        auto chunk64 = [&](int p, __m512i pidx) {
            __m512i xv = _mm512_load_si512(x.qs + (sb << 8) + (p << 6));
            auto u = [&](int k) -> __m512i {
                __m256i q32 = _mm256_load_si256((const __m256i*)(t.qs[k] + p * 32));
                return _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(q32), _mm256_srli_epi16(q32, 4), 1), mask0f);
            };
            __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u(0), xv);
            __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u(1), xv);
            __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u(2), xv);
            __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u(3), xv);
            acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_permutexvar_ps(pidx, s0), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_permutexvar_ps(pidx, s1), acc1);
            acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p2), _mm512_permutexvar_ps(pidx, s2), acc2);
            acc3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p3), _mm512_permutexvar_ps(pidx, s3), acc3);
        };
        chunk64(0, idx0);
        chunk64(1, idx1);
        chunk64(2, idx2);
        chunk64(3, idx3);
    }

    out[0] = _mm512_reduce_add_ps(acc0) - hsum256_ps(mc0);
    out[1] = _mm512_reduce_add_ps(acc1) - hsum256_ps(mc1);
    out[2] = _mm512_reduce_add_ps(acc2) - hsum256_ps(mc2);
    out[3] = _mm512_reduce_add_ps(acc3) - hsum256_ps(mc3);
}

static inline void unpack_q6k_half128(
    const uint8_t* __restrict ql64, const uint8_t* __restrict qh32,
    __m512i& w01, __m512i& w23
) {
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m256i mask30 = _mm256_set1_epi8(0x30);

    __m512i ql = _mm512_loadu_si512(ql64);
    __m256i qh = _mm256_loadu_si256((const __m256i*)qh32);

    __m512i lo01 = _mm512_and_si512(ql, mask0f);
    __m256i h0   = _mm256_and_si256(_mm256_slli_epi16(qh, 4), mask30);
    __m256i h1   = _mm256_and_si256(_mm256_slli_epi16(qh, 2), mask30);
    w01 = _mm512_or_si512(lo01, _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1));

    __m512i lo23 = _mm512_and_si512(_mm512_srli_epi16(ql, 4), mask0f);
    __m256i h2   = _mm256_and_si256(qh, mask30);
    __m256i h3   = _mm256_and_si256(_mm256_srli_epi16(qh, 2), mask30);
    w23 = _mm512_or_si512(lo23, _mm512_inserti64x4(_mm512_castsi256_si512(h2), h3, 1));
}

static inline void matvec_q6k_rg(const Q6KTile4* __restrict rg_tiles, int nsb, const ActQ8& __restrict x, float out[4]) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    __m512 c0   = _mm512_setzero_ps(), c1   = _mm512_setzero_ps();
    __m512 c2   = _mm512_setzero_ps(), c3   = _mm512_setzero_ps();

    for (int sb = 0; sb < nsb; sb++) {
        _mm_prefetch((const char*)(rg_tiles + sb + 2), _MM_HINT_T0);
        _mm_prefetch((const char*)(rg_tiles + sb + 2) + 384, _MM_HINT_T0);
        const Q6KTile4& t = rg_tiles[sb];
        int b32_base = sb << 3;
        int b16_base = sb << 4;

        alignas(16) float wd[4];
        _mm_store_ps(wd, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)t.d)));

        __m512 xc16 = _mm512_load_ps(x.d_sum32_16 + b16_base);
        __m256 xd8 = _mm256_load_ps(x.d + b32_base);
        const __m512i dup_idx = _mm512_setr_epi32(0,0, 1,1, 2,2, 3,3, 4,4, 5,5, 6,6, 7,7);
        __m512 vxd16 = _mm512_permutexvar_ps(dup_idx, _mm512_castps256_ps512(xd8));

        __m512i xv0 = _mm512_load_si512(x.qs + (sb << 8) + 0);
        __m512i xv1 = _mm512_load_si512(x.qs + (sb << 8) + 64);
        __m512i xv2 = _mm512_load_si512(x.qs + (sb << 8) + 128);
        __m512i xv3 = _mm512_load_si512(x.qs + (sb << 8) + 192);

        auto do_row = [&](int k, __m512& acc, __m512& corr) {
            __m512 sc16 = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)t.scales[k]))),
                _mm512_set1_ps(wd[k]));
            corr = _mm512_fmadd_ps(sc16, xc16, corr);
            __m512 sc_xd = _mm512_mul_ps(sc16, vxd16);

            __m512i w0, w1, w2, w3;
            unpack_q6k_half128(t.ql[k] +  0, t.qh[k] +  0, w0, w1);
            unpack_q6k_half128(t.ql[k] + 64, t.qh[k] + 32, w2, w3);

            __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, xv0);
            __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1, xv1);
            __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w2, xv2);
            __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w3, xv3);

            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), broadcast_quad_4x4(_mm512_extractf32x4_ps(sc_xd, 0)), acc);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), broadcast_quad_4x4(_mm512_extractf32x4_ps(sc_xd, 1)), acc);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p2), broadcast_quad_4x4(_mm512_extractf32x4_ps(sc_xd, 2)), acc);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p3), broadcast_quad_4x4(_mm512_extractf32x4_ps(sc_xd, 3)), acc);
        };
        do_row(0, acc0, c0);
        do_row(1, acc1, c1);
        do_row(2, acc2, c2);
        do_row(3, acc3, c3);
    }

    out[0] = _mm512_reduce_add_ps(_mm512_sub_ps(acc0, c0));
    out[1] = _mm512_reduce_add_ps(_mm512_sub_ps(acc1, c1));
    out[2] = _mm512_reduce_add_ps(_mm512_sub_ps(acc2, c2));
    out[3] = _mm512_reduce_add_ps(_mm512_sub_ps(acc3, c3));
}

static inline void matvec_q4_rg(const Q4Tile4x2* __restrict rg_tiles, int nbp, const ActQ8& __restrict x, float out[4]) {
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    auto unpack64_swiz = [&](const uint8_t* p32) -> __m512i {
        __m256i q01 = _mm256_loadu_si256((const __m256i*)p32);
        return _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(q01), _mm256_srli_epi16(q01, 4), 1), mask0f);
    };

    for (int bp = 0; bp < nbp; bp++) {
        _mm_prefetch((const char*)(rg_tiles + bp + 8), _MM_HINT_T0);
        const Q4Tile4x2& t = rg_tiles[bp];
        int b = bp << 1;

        __m512i xv = _mm512_load_si512(x.qs_swiz + (b << 5));
        float xd0 = x.d[b], xd1 = x.d[b + 1];
        float xc0 = x.d_sum8[b], xc1 = x.d_sum8[b + 1];

        alignas(32) float wd[8];
        _mm256_store_ps(wd, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)t.d)));

        __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack64_swiz(t.qs[0]), xv);
        __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack64_swiz(t.qs[1]), xv);
        __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack64_swiz(t.qs[2]), xv);
        __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack64_swiz(t.qs[3]), xv);

        c0 += wd[0] * xc0 + wd[1] * xc1;
        c1 += wd[2] * xc0 + wd[3] * xc1;
        c2 += wd[4] * xc0 + wd[5] * xc1;
        c3 += wd[6] * xc0 + wd[7] * xc1;

        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), broadcast_pair_4_4_4_4(wd[0]*xd0, wd[1]*xd1), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), broadcast_pair_4_4_4_4(wd[2]*xd0, wd[3]*xd1), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p2), broadcast_pair_4_4_4_4(wd[4]*xd0, wd[5]*xd1), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p3), broadcast_pair_4_4_4_4(wd[6]*xd0, wd[7]*xd1), acc3);
    }
    out[0] = _mm512_reduce_add_ps(acc0) - c0;
    out[1] = _mm512_reduce_add_ps(acc1) - c1;
    out[2] = _mm512_reduce_add_ps(acc2) - c2;
    out[3] = _mm512_reduce_add_ps(acc3) - c3;
}

// Ultra-fast 4.125 bpw (group-128) matvec: 1 scale per 128 weights, zero STLF, linear stream!
static inline void matvec_q4g128_rg(const Q4G128Tile4* __restrict rg_tiles, int ng, const ActQ8& __restrict x, float out[4]) {
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    auto unpack64 = [&](const uint8_t* p32) -> __m512i {
        __m256i q32 = _mm256_loadu_si256((const __m256i*)p32);
        return _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(q32), _mm256_srli_epi16(q32, 4), 1), mask0f);
    };

    for (int g = 0; g < ng; g++) {
        _mm_prefetch((const char*)(rg_tiles + g + 6), _MM_HINT_T0);
        const Q4G128Tile4& t = rg_tiles[g];
        int b = g << 2; // 4 blocks of 32

        alignas(16) float wd[4];
        _mm_store_ps(wd, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)t.d)));

        float xsum = x.d_sum8[b] + x.d_sum8[b + 1] + x.d_sum8[b + 2] + x.d_sum8[b + 3];
        c0 += wd[0] * xsum; c1 += wd[1] * xsum; c2 += wd[2] * xsum; c3 += wd[3] * xsum;

        __m512 xda = broadcast_pair_8_8(x.d[b],     x.d[b + 1]);
        __m512 xdb = broadcast_pair_8_8(x.d[b + 2], x.d[b + 3]);

        __m512i xva = _mm512_load_si512(x.qs + (g << 7));
        __m512i p0a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack64(t.qs[0]), xva);
        __m512i p1a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack64(t.qs[1]), xva);
        __m512i p2a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack64(t.qs[2]), xva);
        __m512i p3a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack64(t.qs[3]), xva);

        __m512i xvb = _mm512_load_si512(x.qs + (g << 7) + 64);
        __m512i p0b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack64(t.qs[0] + 32), xvb);
        __m512i p1b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack64(t.qs[1] + 32), xvb);
        __m512i p2b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack64(t.qs[2] + 32), xvb);
        __m512i p3b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack64(t.qs[3] + 32), xvb);

        __m512 t0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0a), xda, _mm512_mul_ps(_mm512_cvtepi32_ps(p0b), xdb));
        __m512 t1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1a), xda, _mm512_mul_ps(_mm512_cvtepi32_ps(p1b), xdb));
        __m512 t2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p2a), xda, _mm512_mul_ps(_mm512_cvtepi32_ps(p2b), xdb));
        __m512 t3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p3a), xda, _mm512_mul_ps(_mm512_cvtepi32_ps(p3b), xdb));

        acc0 = _mm512_fmadd_ps(t0, _mm512_set1_ps(wd[0]), acc0);
        acc1 = _mm512_fmadd_ps(t1, _mm512_set1_ps(wd[1]), acc1);
        acc2 = _mm512_fmadd_ps(t2, _mm512_set1_ps(wd[2]), acc2);
        acc3 = _mm512_fmadd_ps(t3, _mm512_set1_ps(wd[3]), acc3);
    }
    out[0] = _mm512_reduce_add_ps(acc0) - c0;
    out[1] = _mm512_reduce_add_ps(acc1) - c1;
    out[2] = _mm512_reduce_add_ps(acc2) - c2;
    out[3] = _mm512_reduce_add_ps(acc3) - c3;
}

static inline void matvec_iq4nl_rg(const IQ4NLTile4x2* __restrict rg_tiles, int nbp, const ActQ8& __restrict x, float out[4]) {
    alignas(64) static const uint8_t lut16[16] = {
        1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
    };
    const __m512i lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*)lut16));
    const __m512i mask0f = _mm512_set1_epi8(0x0F);

    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    auto unpack_lut = [&](const uint8_t* p32) -> __m512i {
        __m256i q01 = _mm256_loadu_si256((const __m256i*)p32);
        __m512i idx = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(q01), _mm256_srli_epi16(q01, 4), 1), mask0f);
        return _mm512_shuffle_epi8(lut, idx);
    };

    for (int bp = 0; bp < nbp; bp++) {
        _mm_prefetch((const char*)(rg_tiles + bp + 8), _MM_HINT_T0);
        const IQ4NLTile4x2& t = rg_tiles[bp];
        int b = bp << 1;

        __m512i xv = _mm512_load_si512(x.qs_swiz + (b << 5));
        float xd0 = x.d[b], xd1 = x.d[b + 1];
        float xc0 = x.d_sum128[b], xc1 = x.d_sum128[b + 1];

        alignas(32) float wd[8];
        _mm256_store_ps(wd, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)t.d)));

        __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack_lut(t.qs[0]), xv);
        __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack_lut(t.qs[1]), xv);
        __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack_lut(t.qs[2]), xv);
        __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpack_lut(t.qs[3]), xv);

        c0 += wd[0] * xc0 + wd[1] * xc1;
        c1 += wd[2] * xc0 + wd[3] * xc1;
        c2 += wd[4] * xc0 + wd[5] * xc1;
        c3 += wd[6] * xc0 + wd[7] * xc1;

        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), broadcast_pair_4_4_4_4(wd[0]*xd0, wd[1]*xd1), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), broadcast_pair_4_4_4_4(wd[2]*xd0, wd[3]*xd1), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p2), broadcast_pair_4_4_4_4(wd[4]*xd0, wd[5]*xd1), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p3), broadcast_pair_4_4_4_4(wd[6]*xd0, wd[7]*xd1), acc3);
    }
    out[0] = _mm512_reduce_add_ps(acc0) - c0;
    out[1] = _mm512_reduce_add_ps(acc1) - c1;
    out[2] = _mm512_reduce_add_ps(acc2) - c2;
    out[3] = _mm512_reduce_add_ps(acc3) - c3;
}

static inline void matvec_q8_rg(const Q8Tile4x2* __restrict rg_tiles, int nbp, const ActQ8& __restrict x, float out[4]) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (int bp = 0; bp < nbp; bp++) {
        _mm_prefetch((const char*)(rg_tiles + bp + 4), _MM_HINT_T0);
        const Q8Tile4x2& t = rg_tiles[bp];
        int b = bp << 1;

        __m512i xv = _mm512_load_si512(x.qs + (b << 5));
        float xd0 = x.d[b], xd1 = x.d[b + 1];
        float xc0 = x.d_sum128[b], xc1 = x.d_sum128[b + 1];

        alignas(32) float wd[8];
        _mm256_store_ps(wd, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)t.d)));

        __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_loadu_si512(t.qs[0]), xv);
        __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_loadu_si512(t.qs[1]), xv);
        __m512i p2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_loadu_si512(t.qs[2]), xv);
        __m512i p3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_loadu_si512(t.qs[3]), xv);

        c0 += wd[0] * xc0 + wd[1] * xc1;
        c1 += wd[2] * xc0 + wd[3] * xc1;
        c2 += wd[4] * xc0 + wd[5] * xc1;
        c3 += wd[6] * xc0 + wd[7] * xc1;

        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), broadcast_pair_8_8(wd[0]*xd0, wd[1]*xd1), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), broadcast_pair_8_8(wd[2]*xd0, wd[3]*xd1), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p2), broadcast_pair_8_8(wd[4]*xd0, wd[5]*xd1), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p3), broadcast_pair_8_8(wd[6]*xd0, wd[7]*xd1), acc3);
    }
    out[0] = _mm512_reduce_add_ps(acc0) - c0;
    out[1] = _mm512_reduce_add_ps(acc1) - c1;
    out[2] = _mm512_reduce_add_ps(acc2) - c2;
    out[3] = _mm512_reduce_add_ps(acc3) - c3;
}

static inline void matvec_bf16_rg(const BF16Tile4x32* __restrict rg_tiles, int nb32, const ActQ8& __restrict x, float out[4]) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    for (int b = 0; b < nb32; b++) {
        _mm_prefetch((const char*)(rg_tiles + b + 4), _MM_HINT_T0);
        const BF16Tile4x32& t = rg_tiles[b];
        __m512bh xv = (__m512bh)_mm512_load_si512(x.bf16 + (b << 5));
        acc0 = _mm512_dpbf16_ps(acc0, (__m512bh)_mm512_load_si512(t.w[0]), xv);
        acc1 = _mm512_dpbf16_ps(acc1, (__m512bh)_mm512_load_si512(t.w[1]), xv);
        acc2 = _mm512_dpbf16_ps(acc2, (__m512bh)_mm512_load_si512(t.w[2]), xv);
        acc3 = _mm512_dpbf16_ps(acc3, (__m512bh)_mm512_load_si512(t.w[3]), xv);
    }
    out[0] = _mm512_reduce_add_ps(acc0);
    out[1] = _mm512_reduce_add_ps(acc1);
    out[2] = _mm512_reduce_add_ps(acc2);
    out[3] = _mm512_reduce_add_ps(acc3);
}

// ============================================================================
// High-Throughput Prefill Engine: K-Tiled L1D-Resident 4x6 Zen 5 BF16 GEMM!
// Unpacks quantized weights ONCE into 8KB L1D BF16 strip (4 x 1024) and runs
// zero-spill 4x6 vdpbf16ps across all B tokens (~1,600+ GFLOP/s on Zen 5!)
// ============================================================================

static constexpr int GEMM_K_TILE = 1024;
static constexpr int GEMM_W_STRIDE = GEMM_K_TILE + 32; // +64B padding avoids L1D 4KB set aliasing across wbuf[0..3]!

static inline void dequant_q4k_strip_to_bf16(const Q4KTile4* __restrict tiles, int sb0, int nsb_strip, uint16_t wbuf[4][GEMM_W_STRIDE]) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (int s = 0; s < nsb_strip; s++) {
        const Q4KTile4& t = tiles[sb0 + s];
        _mm_prefetch((const char*)(tiles + sb0 + s + 2), _MM_HINT_T0);
        alignas(32) float dd[8];
        _mm256_store_ps(dd, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)t.d)));
        int col = s * 256;
        for (int k = 0; k < 4; k++) {
            __m256 fsc, fmn;
            decode_q4k_scales_f32(t.scales[k], fsc, fmn);
            alignas(32) float sc[8], mn[8];
            _mm256_store_ps(sc, _mm256_mul_ps(fsc, _mm256_set1_ps(dd[k])));
            _mm256_store_ps(mn, _mm256_mul_ps(fmn, _mm256_set1_ps(dd[4 + k])));
            uint16_t* dst = wbuf[k] + col;
            for (int p = 0; p < 4; p++) {
                __m256i q32 = _mm256_load_si256((const __m256i*)(t.qs[k] + p * 32));
                __m256i lo32 = _mm256_and_si256(q32, m0f);
                __m256i hi32 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), m0f);
                __m512 s0 = _mm512_set1_ps(sc[2*p]),   m0 = _mm512_set1_ps(mn[2*p]);
                __m512 s1 = _mm512_set1_ps(sc[2*p+1]), m1 = _mm512_set1_ps(mn[2*p+1]);

                __m512 f0 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(lo32))), s0, m0);
                __m512 f1 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(lo32, 1))), s0, m0);
                _mm512_store_si512((__m512i*)(dst + p*64), (__m512i)_mm512_cvtne2ps_pbh(f1, f0));

                __m512 f2 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(hi32))), s1, m1);
                __m512 f3 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(hi32, 1))), s1, m1);
                _mm512_store_si512((__m512i*)(dst + p*64 + 32), (__m512i)_mm512_cvtne2ps_pbh(f3, f2));
            }
        }
    }
}

static inline void dequant_q6k_strip_to_bf16(const Q6KTile4* __restrict tiles, int sb0, int nsb_strip, uint16_t wbuf[4][GEMM_W_STRIDE]) {
    const __m512i v32 = _mm512_set1_epi32(32);
    for (int s = 0; s < nsb_strip; s++) {
        const Q6KTile4& t = tiles[sb0 + s];
        _mm_prefetch((const char*)(tiles + sb0 + s + 2), _MM_HINT_T0);
        alignas(16) float wd[4];
        _mm_store_ps(wd, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)t.d)));
        int col = s * 256;
        for (int k = 0; k < 4; k++) {
            alignas(64) float sc[16];
            _mm512_store_ps(sc, _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)t.scales[k]))),
                _mm512_set1_ps(wd[k])));
            uint16_t* dst = wbuf[k] + col;
            for (int h = 0; h < 2; h++) {
                __m512i wa, wb;
                unpack_q6k_half128(t.ql[k] + h * 64, t.qh[k] + h * 32, wa, wb);
                auto emit64 = [&](__m512i w64, int base_sc, uint16_t* d64) {
                    __m128i b0 = _mm512_extracti32x4_epi32(w64, 0);
                    __m128i b1 = _mm512_extracti32x4_epi32(w64, 1);
                    __m128i b2 = _mm512_extracti32x4_epi32(w64, 2);
                    __m128i b3 = _mm512_extracti32x4_epi32(w64, 3);
                    __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(b0), v32)), _mm512_set1_ps(sc[base_sc + 0]));
                    __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(b1), v32)), _mm512_set1_ps(sc[base_sc + 1]));
                    _mm512_store_si512((__m512i*)(d64), (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
                    __m512 f2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(b2), v32)), _mm512_set1_ps(sc[base_sc + 2]));
                    __m512 f3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(b3), v32)), _mm512_set1_ps(sc[base_sc + 3]));
                    _mm512_store_si512((__m512i*)(d64 + 32), (__m512i)_mm512_cvtne2ps_pbh(f3, f2));
                };
                emit64(wa, h * 8 + 0, dst + h * 128);
                emit64(wb, h * 8 + 4, dst + h * 128 + 64);
            }
        }
    }
}

static inline void dequant_q4_strip_to_bf16(const Q4Tile4x2* __restrict tiles, int bp0, int nbp_strip, uint16_t wbuf[4][GEMM_W_STRIDE]) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512i v8  = _mm512_set1_epi32(8);
    for (int p = 0; p < nbp_strip; p++) {
        const Q4Tile4x2& t = tiles[bp0 + p];
        alignas(32) float wd[8];
        _mm256_store_ps(wd, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)t.d)));
        int col = p * 64;
        for (int k = 0; k < 4; k++) {
            uint16_t* dst = wbuf[k] + col;
            __m128i q0 = _mm_loadu_si128((const __m128i*)(t.qs[k]));
            __m128i q1 = _mm_loadu_si128((const __m128i*)(t.qs[k] + 16));
            __m512 d0 = _mm512_set1_ps(wd[2*k + 0]);
            __m512 d1 = _mm512_set1_ps(wd[2*k + 1]);
            __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(q0, m0f)), v8)), d0);
            __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q0, 4), m0f)), v8)), d0);
            _mm512_store_si512((__m512i*)(dst), (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
            __m512 f2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(q1, m0f)), v8)), d1);
            __m512 f3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q1, 4), m0f)), v8)), d1);
            _mm512_store_si512((__m512i*)(dst + 32), (__m512i)_mm512_cvtne2ps_pbh(f3, f2));
        }
    }
}

static inline void dequant_q4g128_strip_to_bf16(const Q4G128Tile4* __restrict tiles, int g0, int ng_strip, uint16_t wbuf[4][GEMM_W_STRIDE]) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m512i v8  = _mm512_set1_epi32(8);
    for (int g = 0; g < ng_strip; g++) {
        const Q4G128Tile4& t = tiles[g0 + g];
        alignas(16) float wd[4];
        _mm_store_ps(wd, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)t.d)));
        int col = g * 128;
        for (int k = 0; k < 4; k++) {
            uint16_t* dst = wbuf[k] + col;
            __m512 dv = _mm512_set1_ps(wd[k]);
            for (int p = 0; p < 2; p++) {
                __m256i q32 = _mm256_loadu_si256((const __m256i*)(t.qs[k] + p * 32));
                __m256i lo32 = _mm256_and_si256(q32, m0f);
                __m256i hi32 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), m0f);
                __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(lo32)), v8)), dv);
                __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(lo32, 1)), v8)), dv);
                _mm512_store_si512((__m512i*)(dst + p * 64), (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
                __m512 f2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(hi32)), v8)), dv);
                __m512 f3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(hi32, 1)), v8)), dv);
                _mm512_store_si512((__m512i*)(dst + p * 64 + 32), (__m512i)_mm512_cvtne2ps_pbh(f3, f2));
            }
        }
    }
}

static inline void dequant_iq4nl_strip_to_bf16(const IQ4NLTile4x2* __restrict tiles, int bp0, int nbp_strip, uint16_t wbuf[4][GEMM_W_STRIDE]) {
    alignas(16) static const int8_t kvals[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    const __m128i lut = _mm_load_si128((const __m128i*)kvals);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int p = 0; p < nbp_strip; p++) {
        const IQ4NLTile4x2& t = tiles[bp0 + p];
        alignas(32) float wd[8];
        _mm256_store_ps(wd, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)t.d)));
        int col = p * 64;
        for (int k = 0; k < 4; k++) {
            uint16_t* dst = wbuf[k] + col;
            __m128i q0 = _mm_loadu_si128((const __m128i*)(t.qs[k]));
            __m128i q1 = _mm_loadu_si128((const __m128i*)(t.qs[k] + 16));
            __m512 d0 = _mm512_set1_ps(wd[2*k + 0]);
            __m512 d1 = _mm512_set1_ps(wd[2*k + 1]);
            __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(q0, m0f)))), d0);
            __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q0, 4), m0f)))), d0);
            _mm512_store_si512((__m512i*)(dst), (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
            __m512 f2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(q1, m0f)))), d1);
            __m512 f3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q1, 4), m0f)))), d1);
            _mm512_store_si512((__m512i*)(dst + 32), (__m512i)_mm512_cvtne2ps_pbh(f3, f2));
        }
    }
}

static inline void dequant_q8_strip_to_bf16(const Q8Tile4x2* __restrict tiles, int bp0, int nbp_strip, uint16_t wbuf[4][GEMM_W_STRIDE]) {
    const __m128i v80 = _mm_set1_epi8((char)0x80);
    for (int p = 0; p < nbp_strip; p++) {
        const Q8Tile4x2& t = tiles[bp0 + p];
        alignas(32) float wd[8];
        _mm256_store_ps(wd, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)t.d)));
        int col = p * 64;
        for (int k = 0; k < 4; k++) {
            uint16_t* dst = wbuf[k] + col;
            __m512 d0 = _mm512_set1_ps(wd[2*k + 0]);
            __m512 d1 = _mm512_set1_ps(wd[2*k + 1]);
            __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_xor_si128(_mm_loadu_si128((const __m128i*)(t.qs[k] +  0)), v80))), d0);
            __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_xor_si128(_mm_loadu_si128((const __m128i*)(t.qs[k] + 16)), v80))), d0);
            _mm512_store_si512((__m512i*)(dst), (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
            __m512 f2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_xor_si128(_mm_loadu_si128((const __m128i*)(t.qs[k] + 32)), v80))), d1);
            __m512 f3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_xor_si128(_mm_loadu_si128((const __m128i*)(t.qs[k] + 48)), v80))), d1);
            _mm512_store_si512((__m512i*)(dst + 32), (__m512i)_mm512_cvtne2ps_pbh(f3, f2));
        }
    }
}

static inline void dequant_bf16_strip_to_bf16(const BF16Tile4x32* __restrict tiles, int b0, int nb32_strip, uint16_t wbuf[4][GEMM_W_STRIDE]) {
    for (int b = 0; b < nb32_strip; b++) {
        const BF16Tile4x32& t = tiles[b0 + b];
        for (int k = 0; k < 4; k++) memcpy(wbuf[k] + b * 32, t.w[k], 64);
    }
}

// Zero-spill register-blocked 4x6 BF16 GEMM over contiguous x_bf16[B * x_stride] (zero L1D set aliasing!)
static inline void bf16_gemm_4xB_strip(
    const uint16_t wbuf[4][GEMM_W_STRIDE], int col_base, int k_len,
    const uint16_t* __restrict x_bf16, int x_stride, int B, float acc_out[][4], bool first_strip
) {
    int tb = 0;
    for (; tb + 5 < B; tb += 6) {
        __m512 a00=_mm512_setzero_ps(), a01=_mm512_setzero_ps(), a02=_mm512_setzero_ps(), a03=_mm512_setzero_ps();
        __m512 a10=_mm512_setzero_ps(), a11=_mm512_setzero_ps(), a12=_mm512_setzero_ps(), a13=_mm512_setzero_ps();
        __m512 a20=_mm512_setzero_ps(), a21=_mm512_setzero_ps(), a22=_mm512_setzero_ps(), a23=_mm512_setzero_ps();
        __m512 a30=_mm512_setzero_ps(), a31=_mm512_setzero_ps(), a32=_mm512_setzero_ps(), a33=_mm512_setzero_ps();
        __m512 a40=_mm512_setzero_ps(), a41=_mm512_setzero_ps(), a42=_mm512_setzero_ps(), a43=_mm512_setzero_ps();
        __m512 a50=_mm512_setzero_ps(), a51=_mm512_setzero_ps(), a52=_mm512_setzero_ps(), a53=_mm512_setzero_ps();
        const uint16_t* x0 = x_bf16 + (size_t)(tb + 0) * x_stride + col_base;
        const uint16_t* x1 = x_bf16 + (size_t)(tb + 1) * x_stride + col_base;
        const uint16_t* x2 = x_bf16 + (size_t)(tb + 2) * x_stride + col_base;
        const uint16_t* x3 = x_bf16 + (size_t)(tb + 3) * x_stride + col_base;
        const uint16_t* x4 = x_bf16 + (size_t)(tb + 4) * x_stride + col_base;
        const uint16_t* x5 = x_bf16 + (size_t)(tb + 5) * x_stride + col_base;
        for (int c = 0; c < k_len; c += 32) {
            __m512bh vw0 = (__m512bh)_mm512_load_si512(wbuf[0] + c);
            __m512bh vw1 = (__m512bh)_mm512_load_si512(wbuf[1] + c);
            __m512bh vw2 = (__m512bh)_mm512_load_si512(wbuf[2] + c);
            __m512bh vw3 = (__m512bh)_mm512_load_si512(wbuf[3] + c);

            __m512bh vx0 = (__m512bh)_mm512_load_si512(x0 + c);
            a00 = _mm512_dpbf16_ps(a00, vw0, vx0); a01 = _mm512_dpbf16_ps(a01, vw1, vx0);
            a02 = _mm512_dpbf16_ps(a02, vw2, vx0); a03 = _mm512_dpbf16_ps(a03, vw3, vx0);

            __m512bh vx1 = (__m512bh)_mm512_load_si512(x1 + c);
            a10 = _mm512_dpbf16_ps(a10, vw0, vx1); a11 = _mm512_dpbf16_ps(a11, vw1, vx1);
            a12 = _mm512_dpbf16_ps(a12, vw2, vx1); a13 = _mm512_dpbf16_ps(a13, vw3, vx1);

            __m512bh vx2 = (__m512bh)_mm512_load_si512(x2 + c);
            a20 = _mm512_dpbf16_ps(a20, vw0, vx2); a21 = _mm512_dpbf16_ps(a21, vw1, vx2);
            a22 = _mm512_dpbf16_ps(a22, vw2, vx2); a23 = _mm512_dpbf16_ps(a23, vw3, vx2);

            __m512bh vx3 = (__m512bh)_mm512_load_si512(x3 + c);
            a30 = _mm512_dpbf16_ps(a30, vw0, vx3); a31 = _mm512_dpbf16_ps(a31, vw1, vx3);
            a32 = _mm512_dpbf16_ps(a32, vw2, vx3); a33 = _mm512_dpbf16_ps(a33, vw3, vx3);

            __m512bh vx4 = (__m512bh)_mm512_load_si512(x4 + c);
            a40 = _mm512_dpbf16_ps(a40, vw0, vx4); a41 = _mm512_dpbf16_ps(a41, vw1, vx4);
            a42 = _mm512_dpbf16_ps(a42, vw2, vx4); a43 = _mm512_dpbf16_ps(a43, vw3, vx4);

            __m512bh vx5 = (__m512bh)_mm512_load_si512(x5 + c);
            a50 = _mm512_dpbf16_ps(a50, vw0, vx5); a51 = _mm512_dpbf16_ps(a51, vw1, vx5);
            a52 = _mm512_dpbf16_ps(a52, vw2, vx5); a53 = _mm512_dpbf16_ps(a53, vw3, vx5);
        }
        auto upd = [&](int m, __m512 r0, __m512 r1, __m512 r2, __m512 r3) {
            float* o = acc_out[tb + m];
            if (first_strip) {
                o[0] = _mm512_reduce_add_ps(r0); o[1] = _mm512_reduce_add_ps(r1);
                o[2] = _mm512_reduce_add_ps(r2); o[3] = _mm512_reduce_add_ps(r3);
            } else {
                o[0] += _mm512_reduce_add_ps(r0); o[1] += _mm512_reduce_add_ps(r1);
                o[2] += _mm512_reduce_add_ps(r2); o[3] += _mm512_reduce_add_ps(r3);
            }
        };
        upd(0, a00, a01, a02, a03); upd(1, a10, a11, a12, a13); upd(2, a20, a21, a22, a23);
        upd(3, a30, a31, a32, a33); upd(4, a40, a41, a42, a43); upd(5, a50, a51, a52, a53);
    }
    for (; tb < B; tb++) {
        __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps(), a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
        const uint16_t* x0 = x_bf16 + (size_t)tb * x_stride + col_base;
        for (int c = 0; c < k_len; c += 32) {
            __m512bh vx = (__m512bh)_mm512_load_si512(x0 + c);
            a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_load_si512(wbuf[0] + c), vx);
            a1 = _mm512_dpbf16_ps(a1, (__m512bh)_mm512_load_si512(wbuf[1] + c), vx);
            a2 = _mm512_dpbf16_ps(a2, (__m512bh)_mm512_load_si512(wbuf[2] + c), vx);
            a3 = _mm512_dpbf16_ps(a3, (__m512bh)_mm512_load_si512(wbuf[3] + c), vx);
        }
        float* o = acc_out[tb];
        if (first_strip) {
            o[0] = _mm512_reduce_add_ps(a0); o[1] = _mm512_reduce_add_ps(a1);
            o[2] = _mm512_reduce_add_ps(a2); o[3] = _mm512_reduce_add_ps(a3);
        } else {
            o[0] += _mm512_reduce_add_ps(a0); o[1] += _mm512_reduce_add_ps(a1);
            o[2] += _mm512_reduce_add_ps(a2); o[3] += _mm512_reduce_add_ps(a3);
        }
    }
}

// ============================================================================
// Unified RepackedMatrix (Supports Q4_K, Q6_K, Q4_0, Q4_G128, IQ4_NL, Q8_0, BF16)
// ============================================================================

enum class TileFmt : uint8_t {
    NONE    = 0,
    Q4_K    = 1,
    Q6_K    = 2,
    Q4_0    = 3,
    IQ4_NL  = 4,
    Q8_0    = 5,
    BF16    = 6,
    Q4_G128 = 7,
};

inline const char* tile_fmt_name(TileFmt f) {
    switch (f) {
        case TileFmt::Q4_K:    return "Q4_K";
        case TileFmt::Q6_K:    return "Q6_K";
        case TileFmt::Q4_0:    return "Q4_0";
        case TileFmt::Q4_G128: return "Q4_G128";
        case TileFmt::IQ4_NL:  return "IQ4_NL";
        case TileFmt::Q8_0:    return "Q8_0";
        case TileFmt::BF16:    return "BF16";
        default:               return "NONE";
    }
}

struct RepackedMatrix {
    TileFmt fmt = TileFmt::NONE;
    int rows = 0;
    int rows_pad = 0;
    int cols = 0;
    int tiles_per_rg = 0;
    void* data = nullptr;
    size_t alloc_bytes = 0;

    RepackedMatrix() = default;
    ~RepackedMatrix() { free_mem(); }
    RepackedMatrix(const RepackedMatrix&) = delete;
    RepackedMatrix& operator=(const RepackedMatrix&) = delete;
    RepackedMatrix(RepackedMatrix&& o) noexcept { *this = std::move(o); }
    RepackedMatrix& operator=(RepackedMatrix&& o) noexcept {
        if (this != &o) {
            free_mem();
            fmt = o.fmt; rows = o.rows; rows_pad = o.rows_pad; cols = o.cols;
            tiles_per_rg = o.tiles_per_rg; data = o.data; alloc_bytes = o.alloc_bytes;
            o.data = nullptr; o.alloc_bytes = 0;
        }
        return *this;
    }

    void free_mem() {
        if (data) { free(data); data = nullptr; }
        alloc_bytes = 0;
    }

    int nrg() const { return rows_pad / 4; }

    void alloc_tiles(TileFmt f, int R, int C) {
        free_mem();
        fmt = f;
        rows = R;
        rows_pad = (R + 3) & ~3;
        cols = C;
        int nr = rows_pad / 4;
        size_t tile_sz = 0;
        switch (f) {
            case TileFmt::Q4_K:    tiles_per_rg = C / 256; tile_sz = sizeof(Q4KTile4); break;
            case TileFmt::Q6_K:    tiles_per_rg = C / 256; tile_sz = sizeof(Q6KTile4); break;
            case TileFmt::Q4_0:    tiles_per_rg = C / 64;  tile_sz = sizeof(Q4Tile4x2); break;
            case TileFmt::Q4_G128: tiles_per_rg = C / 128; tile_sz = sizeof(Q4G128Tile4); break;
            case TileFmt::IQ4_NL:  tiles_per_rg = C / 64;  tile_sz = sizeof(IQ4NLTile4x2); break;
            case TileFmt::Q8_0:    tiles_per_rg = C / 64;  tile_sz = sizeof(Q8Tile4x2); break;
            case TileFmt::BF16:    tiles_per_rg = C / 32;  tile_sz = sizeof(BF16Tile4x32); break;
            default: throw std::runtime_error("Invalid TileFmt");
        }
        size_t raw_bytes = (size_t)nr * tiles_per_rg * tile_sz;
        alloc_bytes = (raw_bytes + 4095) & ~4095ULL;
        data = aligned_alloc(64, alloc_bytes);
        if (!data) throw std::runtime_error("aligned_alloc failed");
        madvise(data, alloc_bytes, MADV_HUGEPAGE);
    }

    void build_from_ggml(const uint8_t* src, GGMLType src_type, int R, int C, ThreadPool& pool, TileFmt target_override = TileFmt::NONE) {
        TileFmt target = target_override;
        if (target == TileFmt::NONE) {
            switch (src_type) {
                case GGML_TYPE_Q4_K:   target = TileFmt::Q4_K;   break;
                case GGML_TYPE_Q6_K:   target = TileFmt::Q6_K;   break;
                case GGML_TYPE_Q4_0:   target = TileFmt::Q4_0;   break;
                case GGML_TYPE_IQ4_NL: target = TileFmt::IQ4_NL; break;
                case GGML_TYPE_Q8_0:   target = TileFmt::Q8_0;   break;
                case GGML_TYPE_BF16:   target = TileFmt::BF16;   break;
                default:               target = TileFmt::Q8_0;   break;
            }
        }
        alloc_tiles(target, R, C);
        int nr = nrg();
        size_t row_bytes = ggml_row_bytes(src_type, C);

        if (src_type == GGML_TYPE_Q4_K && target == TileFmt::Q4_K) {
            int nsb = C / 256;
            auto* dst = (Q4KTile4*)data;
            const auto* s = (const block_q4_K*)src;
            pool.parallel_for_ws(nr, 32, [&](int rg0, int rg1, int) {
                for (int rg = rg0; rg < rg1; rg++) {
                    Q4KTile4* drow = dst + (size_t)rg * nsb;
                    for (int sb = 0; sb < nsb; sb++) {
                        Q4KTile4& t = drow[sb];
                        for (int k = 0; k < 4; k++) {
                            int r = rg * 4 + k;
                            if (r < R) {
                                const block_q4_K& b = s[(size_t)r * nsb + sb];
                                t.d[k] = b.d; t.dmin[k] = b.dmin;
                                memcpy(t.scales[k], b.scales, 12);
                                memcpy(t.qs[k], b.qs, 128);
                            } else {
                                t.d[k] = 0; t.dmin[k] = 0;
                                memset(t.scales[k], 0, 12);
                                memset(t.qs[k], 0, 128);
                            }
                        }
                    }
                }
            });
            return;
        }
        if (src_type == GGML_TYPE_Q6_K && target == TileFmt::Q6_K) {
            int nsb = C / 256;
            auto* dst = (Q6KTile4*)data;
            const auto* s = (const block_q6_K*)src;
            pool.parallel_for_ws(nr, 32, [&](int rg0, int rg1, int) {
                for (int rg = rg0; rg < rg1; rg++) {
                    Q6KTile4* drow = dst + (size_t)rg * nsb;
                    for (int sb = 0; sb < nsb; sb++) {
                        Q6KTile4& t = drow[sb];
                        for (int k = 0; k < 4; k++) {
                            int r = rg * 4 + k;
                            if (r < R) {
                                const block_q6_K& b = s[(size_t)r * nsb + sb];
                                t.d[k] = b.d;
                                memcpy(t.scales[k], b.scales, 16);
                                memcpy(t.ql[k], b.ql, 128);
                                memcpy(t.qh[k], b.qh, 64);
                            } else {
                                t.d[k] = 0;
                                memset(t.scales[k], 0, 16);
                                memset(t.ql[k], 0, 128);
                                memset(t.qh[k], 0, 64);
                            }
                        }
                    }
                }
            });
            return;
        }
        if (src_type == GGML_TYPE_Q4_0 && target == TileFmt::Q4_0) {
            int nb = C / 32, nbp = C / 64;
            auto* dst = (Q4Tile4x2*)data;
            const auto* s = (const block_q4_0*)src;
            pool.parallel_for_ws(nr, 64, [&](int rg0, int rg1, int) {
                for (int rg = rg0; rg < rg1; rg++) {
                    Q4Tile4x2* drow = dst + (size_t)rg * nbp;
                    for (int bp = 0; bp < nbp; bp++) {
                        Q4Tile4x2& t = drow[bp];
                        for (int k = 0; k < 4; k++) {
                            int r = rg * 4 + k;
                            if (r < R) {
                                const block_q4_0& b0 = s[(size_t)r * nb + 2 * bp];
                                const block_q4_0& b1 = s[(size_t)r * nb + 2 * bp + 1];
                                t.d[2 * k + 0] = b0.d; t.d[2 * k + 1] = b1.d;
                                memcpy(t.qs[k], b0.qs, 16); memcpy(t.qs[k] + 16, b1.qs, 16);
                            } else {
                                t.d[2 * k + 0] = 0; t.d[2 * k + 1] = 0;
                                memset(t.qs[k], 0x88, 32);
                            }
                        }
                    }
                }
            });
            return;
        }
        if (src_type == GGML_TYPE_IQ4_NL && target == TileFmt::IQ4_NL) {
            int nb = C / 32, nbp = C / 64;
            auto* dst = (IQ4NLTile4x2*)data;
            const auto* s = (const block_iq4_nl*)src;
            pool.parallel_for_ws(nr, 64, [&](int rg0, int rg1, int) {
                for (int rg = rg0; rg < rg1; rg++) {
                    IQ4NLTile4x2* drow = dst + (size_t)rg * nbp;
                    for (int bp = 0; bp < nbp; bp++) {
                        IQ4NLTile4x2& t = drow[bp];
                        for (int k = 0; k < 4; k++) {
                            int r = rg * 4 + k;
                            if (r < R) {
                                const block_iq4_nl& b0 = s[(size_t)r * nb + 2 * bp];
                                const block_iq4_nl& b1 = s[(size_t)r * nb + 2 * bp + 1];
                                t.d[2 * k + 0] = b0.d; t.d[2 * k + 1] = b1.d;
                                memcpy(t.qs[k], b0.qs, 16); memcpy(t.qs[k] + 16, b1.qs, 16);
                            } else {
                                t.d[2 * k + 0] = 0; t.d[2 * k + 1] = 0;
                                memset(t.qs[k], 0x88, 32);
                            }
                        }
                    }
                }
            });
            return;
        }
        if (src_type == GGML_TYPE_Q8_0 && target == TileFmt::Q8_0) {
            int nb = C / 32, nbp = C / 64;
            auto* dst = (Q8Tile4x2*)data;
            const auto* s = (const block_q8_0*)src;
            pool.parallel_for_ws(nr, 64, [&](int rg0, int rg1, int) {
                for (int rg = rg0; rg < rg1; rg++) {
                    Q8Tile4x2* drow = dst + (size_t)rg * nbp;
                    for (int bp = 0; bp < nbp; bp++) {
                        Q8Tile4x2& t = drow[bp];
                        for (int k = 0; k < 4; k++) {
                            int r = rg * 4 + k;
                            if (r < R) {
                                const block_q8_0& b0 = s[(size_t)r * nb + 2 * bp];
                                const block_q8_0& b1 = s[(size_t)r * nb + 2 * bp + 1];
                                t.d[2 * k + 0] = b0.d; t.d[2 * k + 1] = b1.d;
                                for (int i = 0; i < 32; i++) {
                                    t.qs[k][i]      = (uint8_t)(b0.qs[i] ^ 0x80);
                                    t.qs[k][i + 32] = (uint8_t)(b1.qs[i] ^ 0x80);
                                }
                            } else {
                                t.d[2 * k + 0] = 0; t.d[2 * k + 1] = 0;
                                memset(t.qs[k], 0x80, 64);
                            }
                        }
                    }
                }
            });
            return;
        }
        if (src_type == GGML_TYPE_BF16 && target == TileFmt::BF16) {
            int nb32 = C / 32;
            auto* dst = (BF16Tile4x32*)data;
            const auto* s = (const uint16_t*)src;
            pool.parallel_for_ws(nr, 64, [&](int rg0, int rg1, int) {
                for (int rg = rg0; rg < rg1; rg++) {
                    BF16Tile4x32* drow = dst + (size_t)rg * nb32;
                    for (int b = 0; b < nb32; b++) {
                        BF16Tile4x32& t = drow[b];
                        for (int k = 0; k < 4; k++) {
                            int r = rg * 4 + k;
                            if (r < R) memcpy(t.w[k], s + (size_t)r * C + b * 32, 64);
                            else       memset(t.w[k], 0, 64);
                        }
                    }
                }
            });
            return;
        }

        // General conversion path (re-quantize to Q4_0, Q4_G128, Q8_0, or BF16)
        pool.parallel_for_ws(nr, 32, [&](int rg0, int rg1, int) {
            std::vector<float> tmp(C);
            for (int rg = rg0; rg < rg1; rg++) {
                if (target == TileFmt::Q4_0) {
                    int nbp = C / 64;
                    auto* drow = (Q4Tile4x2*)data + (size_t)rg * nbp;
                    for (int k = 0; k < 4; k++) {
                        int r = rg * 4 + k;
                        if (r < R) {
                            dequant_row_ggml(src + (size_t)r * row_bytes, src_type, tmp.data(), C);
                            for (int bp = 0; bp < nbp; bp++) {
                                drow[bp].d[2 * k + 0] = quant_f32_to_q4_0_blk(tmp.data() + bp * 64,      drow[bp].qs[k]);
                                drow[bp].d[2 * k + 1] = quant_f32_to_q4_0_blk(tmp.data() + bp * 64 + 32, drow[bp].qs[k] + 16);
                            }
                        } else {
                            for (int bp = 0; bp < nbp; bp++) {
                                drow[bp].d[2 * k + 0] = 0; drow[bp].d[2 * k + 1] = 0;
                                memset(drow[bp].qs[k], 0x88, 32);
                            }
                        }
                    }
                } else if (target == TileFmt::Q4_G128) {
                    int ng = C / 128;
                    auto* drow = (Q4G128Tile4*)data + (size_t)rg * ng;
                    for (int k = 0; k < 4; k++) {
                        int r = rg * 4 + k;
                        if (r < R) {
                            dequant_row_ggml(src + (size_t)r * row_bytes, src_type, tmp.data(), C);
                            for (int g = 0; g < ng; g++) {
                                drow[g].d[k] = quant_f32_to_q4_g128_blk(tmp.data() + g * 128, drow[g].qs[k]);
                            }
                        } else {
                            for (int g = 0; g < ng; g++) {
                                drow[g].d[k] = 0;
                                memset(drow[g].qs[k], 0x88, 64);
                            }
                        }
                    }
                } else if (target == TileFmt::Q8_0) {
                    int nbp = C / 64;
                    auto* drow = (Q8Tile4x2*)data + (size_t)rg * nbp;
                    for (int k = 0; k < 4; k++) {
                        int r = rg * 4 + k;
                        if (r < R) {
                            dequant_row_ggml(src + (size_t)r * row_bytes, src_type, tmp.data(), C);
                            for (int bp = 0; bp < nbp; bp++) {
                                drow[bp].d[2 * k + 0] = quant_f32_to_q8_0_u8_blk(tmp.data() + bp * 64,      drow[bp].qs[k]);
                                drow[bp].d[2 * k + 1] = quant_f32_to_q8_0_u8_blk(tmp.data() + bp * 64 + 32, drow[bp].qs[k] + 32);
                            }
                        } else {
                            for (int bp = 0; bp < nbp; bp++) {
                                drow[bp].d[2 * k + 0] = 0; drow[bp].d[2 * k + 1] = 0;
                                memset(drow[bp].qs[k], 0x80, 64);
                            }
                        }
                    }
                } else if (target == TileFmt::BF16) {
                    int nb32 = C / 32;
                    auto* drow = (BF16Tile4x32*)data + (size_t)rg * nb32;
                    for (int k = 0; k < 4; k++) {
                        int r = rg * 4 + k;
                        if (r < R) {
                            dequant_row_ggml(src + (size_t)r * row_bytes, src_type, tmp.data(), C);
                            for (int b = 0; b < nb32; b++) f32_to_bf16_avx512(tmp.data() + b * 32, drow[b].w[k], 32);
                        } else {
                            for (int b = 0; b < nb32; b++) memset(drow[b].w[k], 0, 64);
                        }
                    }
                } else {
                    throw std::runtime_error("Unsupported target TileFmt conversion");
                }
            }
        });
    }

    inline void matvec_rg(int rg, const ActQ8& x, float out[4]) const {
        switch (fmt) {
            case TileFmt::Q4_K:    matvec_q4k_rg((const Q4KTile4*)data + (size_t)rg * tiles_per_rg, tiles_per_rg, x, out); break;
            case TileFmt::Q6_K:    matvec_q6k_rg((const Q6KTile4*)data + (size_t)rg * tiles_per_rg, tiles_per_rg, x, out); break;
            case TileFmt::Q4_0:    matvec_q4_rg((const Q4Tile4x2*)data + (size_t)rg * tiles_per_rg, tiles_per_rg, x, out); break;
            case TileFmt::Q4_G128: matvec_q4g128_rg((const Q4G128Tile4*)data + (size_t)rg * tiles_per_rg, tiles_per_rg, x, out); break;
            case TileFmt::IQ4_NL:  matvec_iq4nl_rg((const IQ4NLTile4x2*)data + (size_t)rg * tiles_per_rg, tiles_per_rg, x, out); break;
            case TileFmt::Q8_0:    matvec_q8_rg((const Q8Tile4x2*)data + (size_t)rg * tiles_per_rg, tiles_per_rg, x, out); break;
            case TileFmt::BF16:    matvec_bf16_rg((const BF16Tile4x32*)data + (size_t)rg * tiles_per_rg, tiles_per_rg, x, out); break;
            default: break;
        }
    }

    // High-throughput K-tiled L1D-resident 4x6 BF16-GEMM on contiguous x_bf16[B * x_stride]
    inline void matmul_rg_batch_bf16(int rg, const uint16_t* __restrict x_bf16, int x_stride, int B, float* __restrict out, int out_stride, int r_base, int R_max) const {
        alignas(64) uint16_t wbuf[4][GEMM_W_STRIDE];
        alignas(64) float acc[128][4];
        int kmax = std::min(4, R_max - r_base);

        for (int col0 = 0; col0 < cols; col0 += GEMM_K_TILE) {
            int klen = std::min(GEMM_K_TILE, cols - col0);
            switch (fmt) {
                case TileFmt::Q4_K:
                    dequant_q4k_strip_to_bf16((const Q4KTile4*)data + (size_t)rg * tiles_per_rg, col0 / 256, klen / 256, wbuf);
                    break;
                case TileFmt::Q6_K:
                    dequant_q6k_strip_to_bf16((const Q6KTile4*)data + (size_t)rg * tiles_per_rg, col0 / 256, klen / 256, wbuf);
                    break;
                case TileFmt::Q4_0:
                    dequant_q4_strip_to_bf16((const Q4Tile4x2*)data + (size_t)rg * tiles_per_rg, col0 / 64, klen / 64, wbuf);
                    break;
                case TileFmt::Q4_G128:
                    dequant_q4g128_strip_to_bf16((const Q4G128Tile4*)data + (size_t)rg * tiles_per_rg, col0 / 128, klen / 128, wbuf);
                    break;
                case TileFmt::IQ4_NL:
                    dequant_iq4nl_strip_to_bf16((const IQ4NLTile4x2*)data + (size_t)rg * tiles_per_rg, col0 / 64, klen / 64, wbuf);
                    break;
                case TileFmt::Q8_0:
                    dequant_q8_strip_to_bf16((const Q8Tile4x2*)data + (size_t)rg * tiles_per_rg, col0 / 64, klen / 64, wbuf);
                    break;
                case TileFmt::BF16:
                    dequant_bf16_strip_to_bf16((const BF16Tile4x32*)data + (size_t)rg * tiles_per_rg, col0 / 32, klen / 32, wbuf);
                    break;
                default: break;
            }
            bf16_gemm_4xB_strip(wbuf, col0, klen, x_bf16, x_stride, B, acc, col0 == 0);
        }
        for (int t = 0; t < B; t++) {
            float* o = out + (size_t)t * out_stride + r_base;
            for (int k = 0; k < kmax; k++) o[k] = acc[t][k];
        }
    }
};

// Parallel single-token matvec (guided work-stealing + optional fused residual add!)
static inline void matvec_repacked(
    const RepackedMatrix& W, const ActQ8& x, float* out,
    ThreadPool& pool, int grain_rg = 32, bool add_residual = false
) {
    int nr = W.nrg();
    pool.parallel_for_guided(nr, 4, grain_rg, [&](int rg0, int rg1, int) {
        for (int rg = rg0; rg < rg1; rg++) {
            int r = rg * 4;
            float tmp[4];
            W.matvec_rg(rg, x, tmp);
            int kmax = std::min(4, W.rows - r);
            if (!add_residual) {
                for (int k = 0; k < kmax; k++) out[r + k] = tmp[k];
            } else {
                for (int k = 0; k < kmax; k++) out[r + k] += tmp[k];
            }
        }
    });
}

// Parallel batched matmul (uses K-tiled L1D 4x6 BF16-GEMM on contiguous x_bf16!)
static inline void matmul_repacked_batch(
    const RepackedMatrix& W, const uint16_t* x_bf16, int x_stride, int B,
    float* out, int out_stride, ThreadPool& pool, int grain_rg = 16
) {
    int nr = W.nrg();
    pool.parallel_for_guided(nr, 2, grain_rg, [&](int rg0, int rg1, int) {
        for (int rg = rg0; rg < rg1; rg++) {
            W.matmul_rg_batch_bf16(rg, x_bf16, x_stride, B, out, out_stride, rg * 4, W.rows);
        }
    });
}

// ============================================================================
// Fused Single-Barrier QKV Dispatch
// ============================================================================
static inline void matvec_qkv_fused(
    const RepackedMatrix& wq, const RepackedMatrix& wk, const RepackedMatrix& wv,
    const ActQ8& x, float* q_out, float* k_out, float* v_out,
    ThreadPool& pool, int grain_rg = 32
) {
    int nr_q = wq.nrg();
    int nr_k = wk.nrg();
    int nr_v = wv.nrg();
    int total = nr_q + nr_k + nr_v;
    pool.parallel_for_guided(total, 4, grain_rg, [&](int i0, int i1, int) {
        for (int idx = i0; idx < i1; idx++) {
            float tmp[4];
            if (idx < nr_q) {
                int r = idx * 4;
                wq.matvec_rg(idx, x, tmp);
                int km = std::min(4, wq.rows - r);
                for (int k = 0; k < km; k++) q_out[r + k] = tmp[k];
            } else if (idx < nr_q + nr_k) {
                int rg = idx - nr_q;
                int r = rg * 4;
                wk.matvec_rg(rg, x, tmp);
                int km = std::min(4, wk.rows - r);
                for (int k = 0; k < km; k++) k_out[r + k] = tmp[k];
            } else {
                int rg = idx - nr_q - nr_k;
                int r = rg * 4;
                wv.matvec_rg(rg, x, tmp);
                int km = std::min(4, wv.rows - r);
                for (int k = 0; k < km; k++) v_out[r + k] = tmp[k];
            }
        }
    });
}

static inline void matmul_qkv_fused_batch(
    const RepackedMatrix& wq, const RepackedMatrix& wk, const RepackedMatrix& wv,
    const uint16_t* x_bf16, int x_stride, int B,
    float* q_out, int q_stride, float* k_out, int k_stride, float* v_out, int v_stride,
    ThreadPool& pool, int grain_rg = 16
) {
    int nr_q = wq.nrg();
    int nr_k = wk.nrg();
    int nr_v = wv.nrg();
    int total = nr_q + nr_k + nr_v;
    pool.parallel_for_guided(total, 2, grain_rg, [&](int i0, int i1, int) {
        for (int idx = i0; idx < i1; idx++) {
            if (idx < nr_q) {
                wq.matmul_rg_batch_bf16(idx, x_bf16, x_stride, B, q_out, q_stride, idx * 4, wq.rows);
            } else if (idx < nr_q + nr_k) {
                int rg = idx - nr_q;
                wk.matmul_rg_batch_bf16(rg, x_bf16, x_stride, B, k_out, k_stride, rg * 4, wk.rows);
            } else {
                int rg = idx - nr_q - nr_k;
                wv.matmul_rg_batch_bf16(rg, x_bf16, x_stride, B, v_out, v_stride, rg * 4, wv.rows);
            }
        }
    });
}

// ============================================================================
// Fused Single-Barrier Gate + Up + SwiGLU + ActQ8 Quantization!
// Streams contiguous chunks of w_gate then w_up with guided work-stealing!
// ============================================================================
static inline void matvec_gate_up_swiglu_q8(
    const RepackedMatrix& w_gate, const RepackedMatrix& w_up,
    const ActQ8& x, ActQ8& act_ffn_out,
    ThreadPool& pool, bool also_bf16 = false, int grain_blk32 = 8
) {
    int n_blk32 = w_gate.rows / 32; // 448 blocks
    pool.parallel_for_guided(n_blk32, 1, grain_blk32, [&](int b0, int b1, int) {
        alignas(64) float g[8 * 32];
        alignas(64) float u[8 * 32];
        alignas(64) float h[32];
        for (int blk = b0; blk < b1; blk += 8) {
            int nb = std::min(8, b1 - blk);
            int rg_base = blk * 8;
            int nrg_c = nb * 8;
            for (int j = 0; j < nrg_c; j++) w_gate.matvec_rg(rg_base + j, x, g + j * 4);
            for (int j = 0; j < nrg_c; j++) w_up.matvec_rg(rg_base + j, x, u + j * 4);
            for (int k = 0; k < nb; k++) {
                __m512 vg0 = _mm512_load_ps(g + k * 32);
                __m512 vg1 = _mm512_load_ps(g + k * 32 + 16);
                __m512 vu0 = _mm512_load_ps(u + k * 32);
                __m512 vu1 = _mm512_load_ps(u + k * 32 + 16);
                _mm512_store_ps(h,      _mm512_mul_ps(avx512_silu_ps(vg0), vu0));
                _mm512_store_ps(h + 16, _mm512_mul_ps(avx512_silu_ps(vg1), vu1));
                quantize_act_q8_block32(h, blk + k, act_ffn_out, also_bf16);
            }
        }
    });
}

// Batched Fused Gate + Up + SwiGLU -> contiguous ffn_bf16[B * ffn_stride]!
static inline void matmul_gate_up_swiglu_bf16_batch(
    const RepackedMatrix& w_gate, const RepackedMatrix& w_up,
    const uint16_t* x_bf16, int x_stride, int B, uint16_t* ffn_bf16, int ffn_stride,
    ThreadPool& pool, int grain_blk32 = 4
) {
    int n_blk32 = w_gate.rows / 32;
    pool.parallel_for_guided(n_blk32, 1, grain_blk32, [&](int b0, int b1, int) {
        alignas(64) float g_buf[128 * 32];
        alignas(64) float u_buf[128 * 32];
        for (int b = b0; b < b1; b++) {
            int rg_base = b * 8;
            for (int j = 0; j < 8; j++) w_gate.matmul_rg_batch_bf16(rg_base + j, x_bf16, x_stride, B, g_buf, 32, j * 4, 32);
            for (int j = 0; j < 8; j++) w_up.matmul_rg_batch_bf16(rg_base + j, x_bf16, x_stride, B, u_buf, 32, j * 4, 32);
            for (int t = 0; t < B; t++) {
                const float* gt = g_buf + t * 32;
                const float* ut = u_buf + t * 32;
                __m512 h0 = _mm512_mul_ps(avx512_silu_ps(_mm512_load_ps(gt)),      _mm512_load_ps(ut));
                __m512 h1 = _mm512_mul_ps(avx512_silu_ps(_mm512_load_ps(gt + 16)), _mm512_load_ps(ut + 16));
                __m512bh bh = _mm512_cvtne2ps_pbh(h1, h0);
                _mm512_store_si512((__m512i*)(ffn_bf16 + (size_t)t * ffn_stride + b * 32), (__m512i)bh);
            }
        }
    });
}
