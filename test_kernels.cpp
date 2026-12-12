#include "kernels.hpp"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

static void ref_matvec(const uint8_t* raw, GGMLType type, int R, int C, const float* x, float* out) {
    size_t rb = ggml_row_bytes(type, C);
    std::vector<float> row(C);
    for (int r = 0; r < R; r++) {
        dequant_row_ggml(raw + (size_t)r * rb, type, row.data(), C);
        double s = 0.0;
        for (int c = 0; c < C; c++) s += (double)row[c] * (double)x[c];
        out[r] = (float)s;
    }
}

static bool test_type(const char* name, GGMLType type, ThreadPool& pool, TileFmt override_fmt = TileFmt::NONE) {
    const int R = 64, C = 1280, B = 13;
    std::mt19937 rng(42 + (int)type + (int)override_fmt * 100);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    size_t rb = ggml_row_bytes(type, C);
    std::vector<uint8_t> raw((size_t)R * rb);
    for (auto& b : raw) b = (uint8_t)byte_dist(rng);

    auto fp16_small = [&]() -> uint16_t { return _cvtss_sh(0.02f + 0.05f * std::fabs(fdist(rng)), _MM_FROUND_TO_NEAREST_INT); };
    if (type == GGML_TYPE_Q4_K) {
        auto* blks = (block_q4_K*)raw.data();
        for (size_t i = 0; i < raw.size() / sizeof(block_q4_K); i++) { blks[i].d = fp16_small(); blks[i].dmin = fp16_small(); }
    } else if (type == GGML_TYPE_Q6_K) {
        auto* blks = (block_q6_K*)raw.data();
        for (size_t i = 0; i < raw.size() / sizeof(block_q6_K); i++) blks[i].d = fp16_small();
    } else if (type == GGML_TYPE_Q4_0) {
        auto* blks = (block_q4_0*)raw.data();
        for (size_t i = 0; i < raw.size() / sizeof(block_q4_0); i++) blks[i].d = fp16_small();
    } else if (type == GGML_TYPE_IQ4_NL) {
        auto* blks = (block_iq4_nl*)raw.data();
        for (size_t i = 0; i < raw.size() / sizeof(block_iq4_nl); i++) blks[i].d = fp16_small();
    } else if (type == GGML_TYPE_Q8_0) {
        auto* blks = (block_q8_0*)raw.data();
        for (size_t i = 0; i < raw.size() / sizeof(block_q8_0); i++) blks[i].d = fp16_small();
    } else if (type == GGML_TYPE_BF16) {
        auto* w = (uint16_t*)raw.data();
        for (size_t i = 0; i < (size_t)R * C; i++) w[i] = f32_to_bf16_scalar(fdist(rng));
    }

    RepackedMatrix M;
    M.build_from_ggml(raw.data(), type, R, C, pool, override_fmt);

    std::vector<float> X((size_t)B * C);
    for (auto& v : X) v = fdist(rng);

    std::vector<ActQ8> xs(B);
    int x_stride = C + 32;
    uint16_t* x_bf16 = (uint16_t*)aligned_alloc(64, ((size_t)B * x_stride * 2 + 63) & ~63ULL);
    for (int t = 0; t < B; t++) {
        quantize_act_q8(X.data() + t * C, C, xs[t], true);
        f32_to_bf16_avx512(X.data() + t * C, x_bf16 + (size_t)t * x_stride, C);
    }

    std::vector<float> got_1(R), got_b((size_t)B * R);
    matvec_repacked(M, xs[0], got_1.data(), pool, 4);
    matmul_repacked_batch(M, x_bf16, x_stride, B, got_b.data(), R, pool, 4);
    free(x_bf16);

    // Check 1-token vs batch(t=0) consistency (for Q4_G128 which re-quantized from BF16, compare 1-tok vs batch directly!)
    double max_1_vs_b = 0.0;
    for (int r = 0; r < R; r++) max_1_vs_b = std::max(max_1_vs_b, std::fabs((double)got_1[r] - (double)got_b[r]));

    if (override_fmt == TileFmt::NONE) {
        std::vector<float> Xq(C), Xbf((size_t)B * C);
        if (type == GGML_TYPE_BF16) bf16_to_f32_avx512(xs[0].bf16, Xq.data(), C);
        else {
            for (int b = 0; b < C / 32; b++)
                for (int i = 0; i < 32; i++) Xq[b * 32 + i] = xs[0].d[b] * (float)xs[0].qs[b * 32 + i];
        }
        for (int t = 0; t < B; t++) bf16_to_f32_avx512(xs[t].bf16, Xbf.data() + t * C, C);

        std::vector<float> ref_1(R), ref_b((size_t)B * R);
        ref_matvec(raw.data(), type, R, C, Xq.data(), ref_1.data());
        for (int t = 0; t < B; t++) ref_matvec(raw.data(), type, R, C, Xbf.data() + t * C, ref_b.data() + t * R);

        double max_err_1 = 0.0, max_err_b = 0.0, rms_ref = 0.0, rms_err = 0.0;
        for (int r = 0; r < R; r++) max_err_1 = std::max(max_err_1, std::fabs((double)got_1[r] - (double)ref_1[r]));
        for (int i = 0; i < B * R; i++) {
            double e = std::fabs((double)got_b[i] - (double)ref_b[i]);
            max_err_b = std::max(max_err_b, e);
            rms_err += e * e; rms_ref += (double)ref_b[i] * (double)ref_b[i];
        }
        double rel_rms = std::sqrt(rms_err / (rms_ref + 1e-12));
        bool ok = (max_err_1 < 2e-3) && (rel_rms < 5e-3);
        printf("[%-7s] 1tok_abs=%.3e | batch_bf16_rms_rel=%.3e (max_abs=%.3e, ref_rms=%.1f) -> %s\n",
               name, max_err_1, rel_rms, max_err_b, std::sqrt(rms_ref / (B * R)), ok ? "PASS" : "FAIL");
        return ok;
    } else {
        bool ok = (max_1_vs_b < 0.15);
        printf("[%-7s] 1tok_vs_batch_bf16=%.3e -> %s\n", name, max_1_vs_b, ok ? "PASS" : "FAIL");
        return ok;
    }
}

int main() {
    ThreadPool pool(ThreadPool::detect_cpus(4));
    bool all_ok = true;
    all_ok &= test_type("Q4_K",    GGML_TYPE_Q4_K,   pool);
    all_ok &= test_type("Q6_K",    GGML_TYPE_Q6_K,   pool);
    all_ok &= test_type("Q4_0",    GGML_TYPE_Q4_0,   pool);
    all_ok &= test_type("Q4_G128", GGML_TYPE_BF16,   pool, TileFmt::Q4_G128);
    all_ok &= test_type("IQ4_NL",  GGML_TYPE_IQ4_NL, pool);
    all_ok &= test_type("Q8_0",    GGML_TYPE_Q8_0,   pool);
    all_ok &= test_type("BF16",    GGML_TYPE_BF16,   pool);
    return all_ok ? 0 : 1;
}
