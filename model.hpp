#pragma once
#include "gguf.hpp"
#include "safetensors.hpp"
#include "kernels.hpp"
#include "threadpool.hpp"
#include <vector>
#include <string>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <chrono>
#include <stdexcept>

// ============================================================================
// Dynamic Qwen3 / Bilge-9B Hyperparameters
// ============================================================================
struct ModelConfig {
    std::string arch = "qwen3";
    int n_embd     = 4096;
    int n_ff       = 14336;
    int n_layer    = 36;
    int n_head     = 32;
    int n_head_kv  = 8;
    int head_dim   = 128;
    int vocab_size = 144000;
    int max_pos    = 40960;
    float rms_eps    = 1e-6f;
    float rope_theta = 1000000.0f;
    bool has_qk_norm = true;

    int q_dim()  const { return n_head * head_dim; }
    int kv_dim() const { return n_head_kv * head_dim; }
    int kv_mul() const { return n_head / n_head_kv; }
};

struct LayerWeights {
    std::vector<float> attn_norm;  // [n_embd]
    std::vector<float> q_norm;     // [head_dim] (Qwen3 per-head RMSNorm)
    std::vector<float> k_norm;     // [head_dim]
    std::vector<float> ffn_norm;   // [n_embd]

    RepackedMatrix w_q;            // [q_dim, n_embd]
    RepackedMatrix w_k;            // [kv_dim, n_embd]
    RepackedMatrix w_v;            // [kv_dim, n_embd]
    RepackedMatrix w_o;            // [n_embd, q_dim]

    RepackedMatrix w_gate;         // [n_ff, n_embd]
    RepackedMatrix w_up;           // [n_ff, n_embd]
    RepackedMatrix w_down;         // [n_embd, n_ff]
};

// ============================================================================
// FP16 KV Cache — Contiguous Per-KV-Head Layout [layer][h_kv][pos][head_dim]
// ============================================================================
struct KVCache {
    int n_layer   = 0;
    int n_head_kv = 0;
    int head_dim  = 0;
    int max_ctx   = 4096;

    // Each layer has contiguous buffer of size [n_head_kv * max_ctx * head_dim] uint16_t (FP16)
    std::vector<uint16_t*> k_cache;
    std::vector<uint16_t*> v_cache;

    void init(const ModelConfig& cfg, int ctx_len) {
        free_all();
        n_layer   = cfg.n_layer;
        n_head_kv = cfg.n_head_kv;
        head_dim  = cfg.head_dim;
        max_ctx   = ctx_len;

        k_cache.resize(n_layer, nullptr);
        v_cache.resize(n_layer, nullptr);
        size_t per_layer = (size_t)n_head_kv * max_ctx * head_dim * sizeof(uint16_t);
        per_layer = (per_layer + 4095) & ~4095ULL;
        for (int l = 0; l < n_layer; l++) {
            k_cache[l] = (uint16_t*)aligned_alloc(64, per_layer);
            v_cache[l] = (uint16_t*)aligned_alloc(64, per_layer);
            if (!k_cache[l] || !v_cache[l]) throw std::runtime_error("KVCache aligned_alloc failed");
            madvise(k_cache[l], per_layer, MADV_HUGEPAGE);
            memset(k_cache[l], 0, per_layer);
            memset(v_cache[l], 0, per_layer);
        }
    }

    inline uint16_t* k_head_ptr(int l, int h_kv) const {
        return k_cache[l] + (size_t)h_kv * max_ctx * head_dim;
    }
    inline uint16_t* v_head_ptr(int l, int h_kv) const {
        return v_cache[l] + (size_t)h_kv * max_ctx * head_dim;
    }

    void reset() {
        // Nothing to zero for standard causal attention since we only attend [0..pos]
    }

    void free_all() {
        for (auto* p : k_cache) if (p) free(p);
        for (auto* p : v_cache) if (p) free(p);
        k_cache.clear();
        v_cache.clear();
    }
    ~KVCache() { free_all(); }
};

// ============================================================================
// BilgeEngine (Qwen3ForCausalLM on AMD Zen 5 AVX-512 VNNI + BF16)
// ============================================================================
class BilgeEngine {
public:
    static constexpr int MAX_BATCH = 128;

    ModelConfig cfg;
    GGUFFile gguf;
    SafetensorsDir st;
    bool from_safetensors = false;
    bool uses_bf16_weights = false;

    // Embeddings (kept zero-copy in mmap!)
    const uint8_t* embed_raw = nullptr;
    GGMLType embed_type = GGML_TYPE_F32;
    size_t embed_row_bytes = 0;

    std::vector<float> output_norm;
    RepackedMatrix lm_head;
    std::vector<LayerWeights> layers;

    // Precomputed NeoX RoPE cos/sin table [rope_max_pos][head_dim/2]
    int rope_max_pos = 0;
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;

    // Scratch buffers (aligned, stay hot in L2/L3!)
    struct Scratch {
        alignas(64) std::vector<float> x;
        alignas(64) std::vector<float> xn;
        alignas(64) std::vector<float> q;
        alignas(64) std::vector<float> k;
        alignas(64) std::vector<float> v;
        alignas(64) std::vector<float> attn_out;
        ActQ8 act_q8;
        ActQ8 act_ffn;
        // Per-KV-head attention score buffers (up to max_ctx)
        std::vector<std::vector<float>> scores;
    } sc;

    struct BatchScratch {
        std::vector<float> x;        // [MAX_BATCH * n_embd]
        std::vector<float> xn;       // [MAX_BATCH * n_embd]
        std::vector<float> q;        // [MAX_BATCH * q_dim]
        std::vector<float> k;        // [MAX_BATCH * kv_dim]
        std::vector<float> v;        // [MAX_BATCH * kv_dim]
        std::vector<float> attn_out; // [MAX_BATCH * q_dim]
        std::vector<float> o_proj;   // [MAX_BATCH * n_embd]
        std::vector<float> down_out; // [MAX_BATCH * n_embd]
        // Contiguous 64B-aligned BF16 buffers with +32 (64B) stride padding to eliminate 4KB L1D set aliasing!
        uint16_t* x_bf16   = nullptr; // [MAX_BATCH * x_bf16_stride]
        uint16_t* ffn_bf16 = nullptr; // [MAX_BATCH * ffn_bf16_stride]
        int x_bf16_stride   = 0;
        int ffn_bf16_stride = 0;

        ~BatchScratch() { free_bufs(); }
        void free_bufs() {
            if (x_bf16)   { free(x_bf16);   x_bf16 = nullptr; }
            if (ffn_bf16) { free(ffn_bf16); ffn_bf16 = nullptr; }
        }
        void alloc_bf16(int d_max, int n_ff) {
            free_bufs();
            x_bf16_stride   = d_max + 32; // +64B breaks 4KB L1D set aliasing!
            ffn_bf16_stride = n_ff  + 32;
            size_t sx = ((size_t)MAX_BATCH * x_bf16_stride   * 2 + 4095) & ~4095ULL;
            size_t sf = ((size_t)MAX_BATCH * ffn_bf16_stride * 2 + 4095) & ~4095ULL;
            x_bf16   = (uint16_t*)aligned_alloc(64, sx);
            ffn_bf16 = (uint16_t*)aligned_alloc(64, sf);
        }
    } bsc;

    // Profiling stats (seconds)
    bool enable_profile = false;
    struct ProfStats {
        double t_qkv = 0, t_attn = 0, t_oproj = 0, t_ffn_gu = 0, t_ffn_down = 0, t_lmhead = 0, t_other = 0;
        int n_tokens = 0;
        void reset() { t_qkv = t_attn = t_oproj = t_ffn_gu = t_ffn_down = t_lmhead = t_other = 0; n_tokens = 0; }
        void print() const {
            double tot = t_qkv + t_attn + t_oproj + t_ffn_gu + t_ffn_down + t_lmhead + t_other;
            if (tot <= 0 || n_tokens <= 0) return;
            auto pct = [&](double v) { return 100.0 * v / tot; };
            auto ms  = [&](double v) { return 1000.0 * v / n_tokens; };
            fprintf(stderr, "\n=== Kernel Profile (%d tokens, %.2f ms/tok, %.2f tok/s) ===\n",
                    n_tokens, ms(tot), n_tokens / tot);
            fprintf(stderr, "  QKV (fused)       : %6.2f ms/tok (%5.1f%%)\n", ms(t_qkv),      pct(t_qkv));
            fprintf(stderr, "  Attention+RoPE+QK : %6.2f ms/tok (%5.1f%%)\n", ms(t_attn),     pct(t_attn));
            fprintf(stderr, "  Attn O-proj       : %6.2f ms/tok (%5.1f%%)\n", ms(t_oproj),    pct(t_oproj));
            fprintf(stderr, "  FFN Gate+Up+SwiGLU: %6.2f ms/tok (%5.1f%%)\n", ms(t_ffn_gu),   pct(t_ffn_gu));
            fprintf(stderr, "  FFN Down-proj     : %6.2f ms/tok (%5.1f%%)\n", ms(t_ffn_down), pct(t_ffn_down));
            fprintf(stderr, "  LM Head           : %6.2f ms/tok (%5.1f%%)\n", ms(t_lmhead),   pct(t_lmhead));
            fprintf(stderr, "  Norm/Quant/Other  : %6.2f ms/tok (%5.1f%%)\n", ms(t_other),    pct(t_other));
        }
    } prof;

    size_t total_weight_bytes = 0;

    static std::vector<float> load_1d_ggml(const GGUFTensorInfo& ti) {
        int n = (int)ti.dims[0];
        std::vector<float> out(n);
        dequant_row_ggml(ti.data, ti.type, out.data(), n);
        return out;
    }

    static std::vector<float> load_1d_st(const STTensorInfo& ti) {
        int n = (int)ti.shape[0];
        std::vector<float> out(n);
        if (ti.dtype == "F32") memcpy(out.data(), ti.data, (size_t)n * 4);
        else if (ti.dtype == "BF16") bf16_to_f32_avx512((const uint16_t*)ti.data, out.data(), n);
        else if (ti.dtype == "F16")  f16_to_f32_avx512((const uint16_t*)ti.data, out.data(), n);
        else throw std::runtime_error("Unsupported 1D safetensors dtype: " + ti.dtype);
        return out;
    }

    static GGMLType st_dtype_to_ggml(const std::string& dt) {
        if (dt == "BF16") return GGML_TYPE_BF16;
        if (dt == "F16")  return GGML_TYPE_F16;
        if (dt == "F32")  return GGML_TYPE_F32;
        throw std::runtime_error("Unsupported safetensors dtype: " + dt);
    }

    void init_rope(int max_ctx) {
        rope_max_pos = max_ctx + 64;
        int half = cfg.head_dim / 2;
        rope_cos.resize((size_t)rope_max_pos * half);
        rope_sin.resize((size_t)rope_max_pos * half);
        std::vector<double> inv_freq(half);
        for (int i = 0; i < half; i++) {
            inv_freq[i] = 1.0 / std::pow((double)cfg.rope_theta, (double)(2 * i) / (double)cfg.head_dim);
        }
        for (int p = 0; p < rope_max_pos; p++) {
            for (int i = 0; i < half; i++) {
                double ang = (double)p * inv_freq[i];
                rope_cos[(size_t)p * half + i] = (float)std::cos(ang);
                rope_sin[(size_t)p * half + i] = (float)std::sin(ang);
            }
        }
    }

    void init_scratch(int max_ctx) {
        sc.x.resize(cfg.n_embd);
        sc.xn.resize(cfg.n_embd);
        sc.q.resize(cfg.q_dim());
        sc.k.resize(cfg.kv_dim());
        sc.v.resize(cfg.kv_dim());
        sc.attn_out.resize(cfg.q_dim());
        sc.scores.resize(cfg.n_head);
        for (int h = 0; h < cfg.n_head; h++) sc.scores[h].resize(max_ctx + 64);

        bsc.x.resize((size_t)MAX_BATCH * cfg.n_embd);
        bsc.xn.resize((size_t)MAX_BATCH * cfg.n_embd);
        bsc.q.resize((size_t)MAX_BATCH * cfg.q_dim());
        bsc.k.resize((size_t)MAX_BATCH * cfg.kv_dim());
        bsc.v.resize((size_t)MAX_BATCH * cfg.kv_dim());
        bsc.attn_out.resize((size_t)MAX_BATCH * cfg.q_dim());
        bsc.o_proj.resize((size_t)MAX_BATCH * cfg.n_embd);
        bsc.down_out.resize((size_t)MAX_BATCH * cfg.n_embd);
        bsc.alloc_bf16(std::max(cfg.n_embd, cfg.q_dim()), cfg.n_ff);
    }

    // quant_mode: "exact" (lossless GGUF repack; Q4_0 for safetensors),
    //             "fast-q4" (repack Q6_K/Q8_0/BF16 -> Q4_0, keep Q4_K),
    //             "q4" (repack all -> Q4_0), "q8" (repack all -> Q8_0), "bf16" (native BF16)
    void load(const std::string& path, ThreadPool& pool, int max_ctx, const std::string& quant_mode = "exact") {
        auto t0 = std::chrono::steady_clock::now();
        total_weight_bytes = 0;
        uses_bf16_weights = false;

        if (SafetensorsDir::is_dir(path)) {
            from_safetensors = true;
            st.open(path);
            cfg.arch       = st.config.str("model_type", "qwen3");
            cfg.n_embd     = (int)st.config.i64("hidden_size", 4096);
            cfg.n_ff       = (int)st.config.i64("intermediate_size", 14336);
            cfg.n_layer    = (int)st.config.i64("num_hidden_layers", 36);
            cfg.n_head     = (int)st.config.i64("num_attention_heads", 32);
            cfg.n_head_kv  = (int)st.config.i64("num_key_value_heads", 8);
            cfg.head_dim   = (int)st.config.i64("head_dim", cfg.n_embd / cfg.n_head);
            cfg.vocab_size = (int)st.config.i64("vocab_size", 144000);
            cfg.max_pos    = (int)st.config.i64("max_position_embeddings", 40960);
            cfg.rms_eps    = (float)st.config.num("rms_norm_eps", 1e-6);
            cfg.rope_theta = (float)st.config.num("rope_theta", 1000000.0);
            if (const JVal* rp = st.config.get("rope_parameters"); rp && rp->is_obj()) {
                cfg.rope_theta = (float)rp->num("rope_theta", cfg.rope_theta);
            }

            TileFmt target = TileFmt::Q4_0;
            if (quant_mode == "bf16") target = TileFmt::BF16;
            else if (quant_mode == "q8") target = TileFmt::Q8_0;
            else if (quant_mode == "turbo-q4") target = TileFmt::Q4_G128;
            else target = TileFmt::Q4_0; // default fast 4-bit for 18GB BF16 safetensors

            const auto& emb = st.get("model.embed_tokens.weight");
            embed_raw = emb.data;
            embed_type = st_dtype_to_ggml(emb.dtype);
            embed_row_bytes = ggml_row_bytes(embed_type, cfg.n_embd);

            output_norm = load_1d_st(st.get("model.norm.weight"));
            const auto* lmw = st.try_get("lm_head.weight");
            if (!lmw) lmw = &emb;
            TileFmt lm_target = (quant_mode == "exact") ? TileFmt::Q8_0 : target;
            lm_head.build_from_ggml(lmw->data, st_dtype_to_ggml(lmw->dtype), cfg.vocab_size, cfg.n_embd, pool, lm_target);
            total_weight_bytes += lm_head.alloc_bytes;
            if (lm_head.fmt == TileFmt::BF16) uses_bf16_weights = true;

            layers.resize(cfg.n_layer);
            cfg.has_qk_norm = (st.try_get("model.layers.0.self_attn.q_norm.weight") != nullptr);
            for (int l = 0; l < cfg.n_layer; l++) {
                std::string pfx = "model.layers." + std::to_string(l) + ".";
                auto& lw = layers[l];
                lw.attn_norm = load_1d_st(st.get(pfx + "input_layernorm.weight"));
                lw.ffn_norm  = load_1d_st(st.get(pfx + "post_attention_layernorm.weight"));
                if (cfg.has_qk_norm) {
                    lw.q_norm = load_1d_st(st.get(pfx + "self_attn.q_norm.weight"));
                    lw.k_norm = load_1d_st(st.get(pfx + "self_attn.k_norm.weight"));
                }
                auto load_mat = [&](RepackedMatrix& dst, const std::string& name, int R, int C) {
                    const auto& ti = st.get(pfx + name);
                    dst.build_from_ggml(ti.data, st_dtype_to_ggml(ti.dtype), R, C, pool, target);
                    total_weight_bytes += dst.alloc_bytes;
                    if (dst.fmt == TileFmt::BF16) uses_bf16_weights = true;
                };
                load_mat(lw.w_q,    "self_attn.q_proj.weight", cfg.q_dim(),  cfg.n_embd);
                load_mat(lw.w_k,    "self_attn.k_proj.weight", cfg.kv_dim(), cfg.n_embd);
                load_mat(lw.w_v,    "self_attn.v_proj.weight", cfg.kv_dim(), cfg.n_embd);
                load_mat(lw.w_o,    "self_attn.o_proj.weight", cfg.n_embd,   cfg.q_dim());
                load_mat(lw.w_gate, "mlp.gate_proj.weight",    cfg.n_ff,     cfg.n_embd);
                load_mat(lw.w_up,   "mlp.up_proj.weight",      cfg.n_ff,     cfg.n_embd);
                load_mat(lw.w_down, "mlp.down_proj.weight",    cfg.n_embd,   cfg.n_ff);
            }
        } else {
            from_safetensors = false;
            gguf.open(path);
            cfg.arch = gguf.get_str("general.architecture", "qwen3");
            std::string p = cfg.arch + ".";
            cfg.n_layer    = (int)gguf.get_int(p + "block_count", 36);
            cfg.n_embd     = (int)gguf.get_int(p + "embedding_length", 4096);
            cfg.n_ff       = (int)gguf.get_int(p + "feed_forward_length", 14336);
            cfg.n_head     = (int)gguf.get_int(p + "attention.head_count", 32);
            cfg.n_head_kv  = (int)gguf.get_int(p + "attention.head_count_kv", 8);
            cfg.head_dim   = (int)gguf.get_int(p + "attention.key_length", cfg.n_embd / cfg.n_head);
            cfg.max_pos    = (int)gguf.get_int(p + "context_length", 40960);
            cfg.rms_eps    = (float)gguf.get_float(p + "attention.layer_norm_rms_epsilon", 1e-6);
            cfg.rope_theta = (float)gguf.get_float(p + "rope.freq_base", 1000000.0);

            const auto& emb = gguf.get("token_embd.weight");
            cfg.vocab_size = (int)emb.dims[1];
            embed_raw = emb.data;
            embed_type = emb.type;
            embed_row_bytes = ggml_row_bytes(embed_type, cfg.n_embd);

            output_norm = load_1d_ggml(gguf.get("output_norm.weight"));

            auto pick_target = [&](GGMLType src_t) -> TileFmt {
                if (quant_mode == "turbo-q4") return TileFmt::Q4_G128;
                if (quant_mode == "q4") return TileFmt::Q4_0;
                if (quant_mode == "q8") return TileFmt::Q8_0;
                if (quant_mode == "bf16") return TileFmt::BF16;
                if (quant_mode == "fast-q4") {
                    if (src_t == GGML_TYPE_Q4_K || src_t == GGML_TYPE_Q4_0 || src_t == GGML_TYPE_IQ4_NL)
                        return TileFmt::NONE;
                    return TileFmt::Q4_0;
                }
                return TileFmt::NONE; // "exact": 100% lossless repack
            };

            const auto* out_ti = gguf.try_get("output.weight");
            if (!out_ti) out_ti = &emb;
            lm_head.build_from_ggml(out_ti->data, out_ti->type, (int)out_ti->dims[1], (int)out_ti->dims[0], pool, pick_target(out_ti->type));
            total_weight_bytes += lm_head.alloc_bytes;
            if (lm_head.fmt == TileFmt::BF16) uses_bf16_weights = true;

            layers.resize(cfg.n_layer);
            cfg.has_qk_norm = (gguf.try_get("blk.0.attn_q_norm.weight") != nullptr);
            for (int l = 0; l < cfg.n_layer; l++) {
                std::string pfx = "blk." + std::to_string(l) + ".";
                auto& lw = layers[l];
                lw.attn_norm = load_1d_ggml(gguf.get(pfx + "attn_norm.weight"));
                lw.ffn_norm  = load_1d_ggml(gguf.get(pfx + "ffn_norm.weight"));
                if (cfg.has_qk_norm) {
                    lw.q_norm = load_1d_ggml(gguf.get(pfx + "attn_q_norm.weight"));
                    lw.k_norm = load_1d_ggml(gguf.get(pfx + "attn_k_norm.weight"));
                }
                auto load_mat = [&](RepackedMatrix& dst, const std::string& name) {
                    const auto& ti = gguf.get(pfx + name);
                    dst.build_from_ggml(ti.data, ti.type, (int)ti.dims[1], (int)ti.dims[0], pool, pick_target(ti.type));
                    total_weight_bytes += dst.alloc_bytes;
                    if (dst.fmt == TileFmt::BF16) uses_bf16_weights = true;
                };
                load_mat(lw.w_q,    "attn_q.weight");
                load_mat(lw.w_k,    "attn_k.weight");
                load_mat(lw.w_v,    "attn_v.weight");
                load_mat(lw.w_o,    "attn_output.weight");
                load_mat(lw.w_gate, "ffn_gate.weight");
                load_mat(lw.w_up,   "ffn_up.weight");
                load_mat(lw.w_down, "ffn_down.weight");
            }
        }

        init_rope(max_ctx);
        init_scratch(max_ctx);

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[bilge-amd] Loaded %s (%s, L=%d, D=%d, FF=%d, H=%d/%d, hd=%d, V=%d, QKnorm=%d)\n",
                path.c_str(), cfg.arch.c_str(), cfg.n_layer, cfg.n_embd, cfg.n_ff,
                cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.vocab_size, (int)cfg.has_qk_norm);
        fprintf(stderr, "[bilge-amd] Active repacked weights: %.2f GB (mode=%s, l0_q=%s, l0_v=%s, l0_down=%s, lm=%s) in %.2fs\n",
                total_weight_bytes / (1024.0 * 1024.0 * 1024.0), quant_mode.c_str(),
                tile_fmt_name(layers[0].w_q.fmt), tile_fmt_name(layers[0].w_v.fmt),
                tile_fmt_name(layers[0].w_down.fmt), tile_fmt_name(lm_head.fmt), dt);
    }

    // ========================================================================
    // 4-Q-Head Simultaneous AVX-512 FP16 GQA Attention (1-token decode)
    // Reads K_cache and V_cache ONCE per KV-head group (4x KV bandwidth reduction!)
    // ========================================================================
    void attention_1tok(int l, int pos, KVCache& kv, ThreadPool& pool) {
        const auto& lw = layers[l];
        const int hd = cfg.head_dim;
        const int half = hd >> 1;
        const int n_h = cfg.n_head;
        const int n_kv = cfg.n_head_kv;
        const int kv_mul = n_h / n_kv;
        const float scale = 1.0f / std::sqrt((float)hd);
        const float* cos_r = rope_cos.data() + (size_t)pos * half;
        const float* sin_r = rope_sin.data() + (size_t)pos * half;
        const int seq_len = pos + 1;

        // Parallelize across KV heads (8 groups for Bilge-9B); each thread owns 1 KV head + its 4 Q heads!
        pool.parallel_for_ws(n_kv, 1, [&](int hkv0, int hkv1, int) {
            for (int hkv = hkv0; hkv < hkv1; hkv++) {
                // 1. K-norm + RoPE + store FP16 K & V into contiguous [h_kv][pos][hd]
                float* kp = sc.k.data() + hkv * hd;
                const float* vp = sc.v.data() + hkv * hd;
                if (cfg.has_qk_norm) rmsnorm_avx512(kp, kp, lw.k_norm.data(), hd, cfg.rms_eps);
                rope_neox_avx512(kp, hd, cos_r, sin_r);

                uint16_t* k_head = kv.k_head_ptr(l, hkv);
                uint16_t* v_head = kv.v_head_ptr(l, hkv);
                uint16_t* k_dst = k_head + (size_t)pos * hd;
                uint16_t* v_dst = v_head + (size_t)pos * hd;
                for (int j = 0; j < hd; j += 16) {
                    _mm256_storeu_si256((__m256i*)(k_dst + j), _mm512_cvtps_ph(_mm512_loadu_ps(kp + j), _MM_FROUND_TO_NEAREST_INT));
                    _mm256_storeu_si256((__m256i*)(v_dst + j), _mm512_cvtps_ph(_mm512_loadu_ps(vp + j), _MM_FROUND_TO_NEAREST_INT));
                }

                // 2. Q-norm + RoPE for all Q heads in this KV group
                int q_base = hkv * kv_mul;
                for (int g = 0; g < kv_mul; g++) {
                    float* qp = sc.q.data() + (q_base + g) * hd;
                    if (cfg.has_qk_norm) rmsnorm_avx512(qp, qp, lw.q_norm.data(), hd, cfg.rms_eps);
                    rope_neox_avx512(qp, hd, cos_r, sin_r);
                }

                // 3. Fast specialized GQA 4:1 (head_dim == 128): read K[t] and V[t] ONCE across all 4 Q heads!
                if (kv_mul == 4 && hd == 128) {
                    const float* q0 = sc.q.data() + (q_base + 0) * 128;
                    const float* q1 = sc.q.data() + (q_base + 1) * 128;
                    const float* q2 = sc.q.data() + (q_base + 2) * 128;
                    const float* q3 = sc.q.data() + (q_base + 3) * 128;
                    float* s0 = sc.scores[q_base + 0].data();
                    float* s1 = sc.scores[q_base + 1].data();
                    float* s2 = sc.scores[q_base + 2].data();
                    float* s3 = sc.scores[q_base + 3].data();

                    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
                    for (int t = 0; t < seq_len; t++) {
                        const uint16_t* kt = k_head + (size_t)t * 128;
                        _mm_prefetch((const char*)(kt + 512), _MM_HINT_T0);
                        __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps();
                        __m512 d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
                        for (int j = 0; j < 128; j += 16) {
                            __m512 kv_v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(kt + j)));
                            d0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + j), kv_v, d0);
                            d1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + j), kv_v, d1);
                            d2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + j), kv_v, d2);
                            d3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + j), kv_v, d3);
                        }
                        float v0 = _mm512_reduce_add_ps(d0) * scale; s0[t] = v0; if (v0 > m0) m0 = v0;
                        float v1 = _mm512_reduce_add_ps(d1) * scale; s1[t] = v1; if (v1 > m1) m1 = v1;
                        float v2 = _mm512_reduce_add_ps(d2) * scale; s2[t] = v2; if (v2 > m2) m2 = v2;
                        float v3 = _mm512_reduce_add_ps(d3) * scale; s3[t] = v3; if (v3 > m3) m3 = v3;
                    }

                    // Vectorized AVX-512 softmax for each of the 4 heads
                    auto softmax_vec = [&](float* s, float mx) {
                        __m512 vmx = _mm512_set1_ps(mx);
                        __m512 vsum = _mm512_setzero_ps();
                        int t = 0;
                        for (; t + 15 < seq_len; t += 16) {
                            __m512 e = avx512_exp_ps(_mm512_sub_ps(_mm512_loadu_ps(s + t), vmx));
                            _mm512_storeu_ps(s + t, e);
                            vsum = _mm512_add_ps(vsum, e);
                        }
                        float sum = _mm512_reduce_add_ps(vsum);
                        for (; t < seq_len; t++) { float e = std::exp(s[t] - mx); s[t] = e; sum += e; }
                        float inv = 1.0f / sum;
                        __m512 vinv = _mm512_set1_ps(inv);
                        t = 0;
                        for (; t + 15 < seq_len; t += 16) _mm512_storeu_ps(s + t, _mm512_mul_ps(_mm512_loadu_ps(s + t), vinv));
                        for (; t < seq_len; t++) s[t] *= inv;
                    };
                    softmax_vec(s0, m0); softmax_vec(s1, m1); softmax_vec(s2, m2); softmax_vec(s3, m3);

                    // Accumulate V ONCE across all 4 Q heads (two 64-dim halves = 16 ZMM accumulators -> ZERO spills!)
                    float* o0 = sc.attn_out.data() + (q_base + 0) * 128;
                    float* o1 = sc.attn_out.data() + (q_base + 1) * 128;
                    float* o2 = sc.attn_out.data() + (q_base + 2) * 128;
                    float* o3 = sc.attn_out.data() + (q_base + 3) * 128;
                    memset(o0, 0, 128 * 4); memset(o1, 0, 128 * 4);
                    memset(o2, 0, 128 * 4); memset(o3, 0, 128 * 4);

                    for (int t = 0; t < seq_len; t++) {
                        const uint16_t* vt = v_head + (size_t)t * 128;
                        _mm_prefetch((const char*)(vt + 512), _MM_HINT_T0);
                        __m512 p0 = _mm512_set1_ps(s0[t]);
                        __m512 p1 = _mm512_set1_ps(s1[t]);
                        __m512 p2 = _mm512_set1_ps(s2[t]);
                        __m512 p3 = _mm512_set1_ps(s3[t]);
                        for (int j = 0; j < 128; j += 16) {
                            __m512 vv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(vt + j)));
                            _mm512_storeu_ps(o0 + j, _mm512_fmadd_ps(p0, vv, _mm512_loadu_ps(o0 + j)));
                            _mm512_storeu_ps(o1 + j, _mm512_fmadd_ps(p1, vv, _mm512_loadu_ps(o1 + j)));
                            _mm512_storeu_ps(o2 + j, _mm512_fmadd_ps(p2, vv, _mm512_loadu_ps(o2 + j)));
                            _mm512_storeu_ps(o3 + j, _mm512_fmadd_ps(p3, vv, _mm512_loadu_ps(o3 + j)));
                        }
                    }
                } else {
                    // Generic fallback for any GQA ratio / head_dim
                    for (int g = 0; g < kv_mul; g++) {
                        int h = q_base + g;
                        const float* qh = sc.q.data() + h * hd;
                        float* sh = sc.scores[h].data();
                        float mx = -1e30f;
                        for (int t = 0; t < seq_len; t++) {
                            const uint16_t* kt = k_head + (size_t)t * hd;
                            __m512 acc = _mm512_setzero_ps();
                            for (int j = 0; j < hd; j += 16)
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(qh + j), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(kt + j))), acc);
                            float v = _mm512_reduce_add_ps(acc) * scale;
                            sh[t] = v;
                            if (v > mx) mx = v;
                        }
                        float sum = 0.0f;
                        for (int t = 0; t < seq_len; t++) { sh[t] = std::exp(sh[t] - mx); sum += sh[t]; }
                        float inv = 1.0f / sum;
                        for (int t = 0; t < seq_len; t++) sh[t] *= inv;
                        float* oh = sc.attn_out.data() + h * hd;
                        memset(oh, 0, (size_t)hd * 4);
                        for (int t = 0; t < seq_len; t++) {
                            const uint16_t* vt = v_head + (size_t)t * hd;
                            __m512 p = _mm512_set1_ps(sh[t]);
                            for (int j = 0; j < hd; j += 16)
                                _mm512_storeu_ps(oh + j, _mm512_fmadd_ps(p, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(vt + j))), _mm512_loadu_ps(oh + j)));
                        }
                    }
                }
            }
        });
    }

    // ========================================================================
    // Single-Token Forward Pass (Decode) — Only 5 Sync Barriers Per Layer!
    // ========================================================================
    void forward_1tok(int32_t token_id, int pos, KVCache& kv, ThreadPool& pool, float* logits_out) {
        using clk = std::chrono::steady_clock;
        auto now = [&]() { return enable_profile ? clk::now() : clk::time_point{}; };
        auto elapsed = [&](clk::time_point a, clk::time_point b) {
            return enable_profile ? std::chrono::duration<double>(b - a).count() : 0.0;
        };

        auto t0 = now();
        dequant_row_ggml(embed_raw + (size_t)token_id * embed_row_bytes, embed_type, sc.x.data(), cfg.n_embd);
        auto t1 = now();
        prof.t_other += elapsed(t0, t1);

        for (int l = 0; l < cfg.n_layer; l++) {
            const auto& lw = layers[l];

            // 1. Pre-attn RMSNorm + quantize ActQ8
            auto ta = now();
            rmsnorm_avx512(sc.xn.data(), sc.x.data(), lw.attn_norm.data(), cfg.n_embd, cfg.rms_eps);
            quantize_act_q8(sc.xn.data(), cfg.n_embd, sc.act_q8, uses_bf16_weights);
            auto tb = now();
            prof.t_other += elapsed(ta, tb);

            // 2. Fused QKV (1 barrier!)
            matvec_qkv_fused(lw.w_q, lw.w_k, lw.w_v, sc.act_q8, sc.q.data(), sc.k.data(), sc.v.data(), pool, 32);
            auto tc = now();
            prof.t_qkv += elapsed(tb, tc);

            // 3. QK-norm + RoPE + KV write + 4-head GQA Attention (1 barrier!)
            attention_1tok(l, pos, kv, pool);
            auto td = now();
            prof.t_attn += elapsed(tc, td);

            // 4. Quantize attn_out + O-proj with fused residual add (1 barrier!)
            quantize_act_q8(sc.attn_out.data(), cfg.q_dim(), sc.act_q8, uses_bf16_weights);
            auto te = now();
            prof.t_other += elapsed(td, te);
            matvec_repacked(lw.w_o, sc.act_q8, sc.x.data(), pool, 32, /*add_residual=*/true);
            auto tf = now();
            prof.t_oproj += elapsed(te, tf);

            // 5. Post-attn RMSNorm + quantize ActQ8
            rmsnorm_avx512(sc.xn.data(), sc.x.data(), lw.ffn_norm.data(), cfg.n_embd, cfg.rms_eps);
            quantize_act_q8(sc.xn.data(), cfg.n_embd, sc.act_q8, uses_bf16_weights);
            auto tg = now();
            prof.t_other += elapsed(tf, tg);

            // 6. Fused Gate + Up + SwiGLU + ActQ8 quantization (1 barrier!)
            matvec_gate_up_swiglu_q8(lw.w_gate, lw.w_up, sc.act_q8, sc.act_ffn, pool, uses_bf16_weights, 8);
            auto th = now();
            prof.t_ffn_gu += elapsed(tg, th);

            // 7. Down-proj with fused residual add (1 barrier!)
            matvec_repacked(lw.w_down, sc.act_ffn, sc.x.data(), pool, 32, /*add_residual=*/true);
            auto ti = now();
            prof.t_ffn_down += elapsed(th, ti);
        }

        if (logits_out) {
            auto ta = now();
            rmsnorm_avx512(sc.xn.data(), sc.x.data(), output_norm.data(), cfg.n_embd, cfg.rms_eps);
            quantize_act_q8(sc.xn.data(), cfg.n_embd, sc.act_q8, uses_bf16_weights);
            auto tb = now();
            prof.t_other += elapsed(ta, tb);
            matvec_repacked(lm_head, sc.act_q8, logits_out, pool, 64, false);
            auto tc = now();
            prof.t_lmhead += elapsed(tb, tc);
        }
        if (enable_profile) prof.n_tokens++;
    }

    // ========================================================================
    // Batched Forward Pass (Prefill & Speculative Verification, B <= MAX_BATCH)
    // ========================================================================
    void forward_batch(
        const int32_t* token_ids, int B, int pos0, KVCache& kv, ThreadPool& pool,
        float* logits_out, bool all_logits = false
    ) {
        if (B <= 0) return;
        if (B == 1) {
            forward_1tok(token_ids[0], pos0, kv, pool, logits_out);
            return;
        }
        const int D = cfg.n_embd;
        const int Q = cfg.q_dim();
        const int KV = cfg.kv_dim();
        const int hd = cfg.head_dim;
        const int half = hd >> 1;
        const int n_h = cfg.n_head;
        const int n_kv = cfg.n_head_kv;
        const int kv_mul = n_h / n_kv;
        const float scale = 1.0f / std::sqrt((float)hd);

        // Embeddings
        for (int t = 0; t < B; t++) {
            dequant_row_ggml(embed_raw + (size_t)token_ids[t] * embed_row_bytes, embed_type, bsc.x.data() + (size_t)t * D, D);
        }

        for (int l = 0; l < cfg.n_layer; l++) {
            const auto& lw = layers[l];

            // 1. Pre-attn RMSNorm + contiguous BF16 pack (zero L1D set aliasing!)
            pool.parallel_for_ws(B, 2, [&](int t0, int t1, int) {
                for (int t = t0; t < t1; t++) {
                    rmsnorm_avx512(bsc.xn.data() + (size_t)t * D, bsc.x.data() + (size_t)t * D, lw.attn_norm.data(), D, cfg.rms_eps);
                    f32_to_bf16_avx512(bsc.xn.data() + (size_t)t * D, bsc.x_bf16 + (size_t)t * bsc.x_bf16_stride, D);
                }
            });

            // 2. Fused Batched QKV (Zen 5 L1D 4x6 BF16-GEMM!)
            matmul_qkv_fused_batch(lw.w_q, lw.w_k, lw.w_v, bsc.x_bf16, bsc.x_bf16_stride, B,
                                   bsc.q.data(), Q, bsc.k.data(), KV, bsc.v.data(), KV, pool, 16);

            // 3. QK-norm + RoPE + KV cache write (all B tokens)
            pool.parallel_for_ws(B, 2, [&](int t0, int t1, int) {
                for (int t = t0; t < t1; t++) {
                    int pos = pos0 + t;
                    const float* cos_r = rope_cos.data() + (size_t)pos * half;
                    const float* sin_r = rope_sin.data() + (size_t)pos * half;
                    float* qt = bsc.q.data() + (size_t)t * Q;
                    float* kt = bsc.k.data() + (size_t)t * KV;
                    const float* vt = bsc.v.data() + (size_t)t * KV;

                    for (int h = 0; h < n_h; h++) {
                        float* qh = qt + h * hd;
                        if (cfg.has_qk_norm) rmsnorm_avx512(qh, qh, lw.q_norm.data(), hd, cfg.rms_eps);
                        rope_neox_avx512(qh, hd, cos_r, sin_r);
                    }
                    for (int hkv = 0; hkv < n_kv; hkv++) {
                        float* kh = kt + hkv * hd;
                        const float* vh = vt + hkv * hd;
                        if (cfg.has_qk_norm) rmsnorm_avx512(kh, kh, lw.k_norm.data(), hd, cfg.rms_eps);
                        rope_neox_avx512(kh, hd, cos_r, sin_r);
                        uint16_t* k_dst = kv.k_head_ptr(l, hkv) + (size_t)pos * hd;
                        uint16_t* v_dst = kv.v_head_ptr(l, hkv) + (size_t)pos * hd;
                        for (int j = 0; j < hd; j += 16) {
                            _mm256_storeu_si256((__m256i*)(k_dst + j), _mm512_cvtps_ph(_mm512_loadu_ps(kh + j), _MM_FROUND_TO_NEAREST_INT));
                            _mm256_storeu_si256((__m256i*)(v_dst + j), _mm512_cvtps_ph(_mm512_loadu_ps(vh + j), _MM_FROUND_TO_NEAREST_INT));
                        }
                    }
                }
            });

            // 4. Causal Multi-Token Attention (parallel across all B * n_head tasks, stack buffer when <= 1024!)
            pool.parallel_for_ws(B * n_h, 8, [&](int idx0, int idx1, int) {
                alignas(64) float scores_stack[1024];
                std::vector<float> scores_heap;
                float* scores = scores_stack;
                if (pos0 + B > 1024) { scores_heap.resize(pos0 + B + 16); scores = scores_heap.data(); }
                for (int idx = idx0; idx < idx1; idx++) {
                    int t = idx / n_h;
                    int h = idx % n_h;
                    int hkv = h / kv_mul;
                    int seq_len = pos0 + t + 1;

                    const float* qh = bsc.q.data() + (size_t)t * Q + h * hd;
                    const uint16_t* k_head = kv.k_head_ptr(l, hkv);
                    const uint16_t* v_head = kv.v_head_ptr(l, hkv);

                    float mx = -1e30f;
                    for (int s = 0; s < seq_len; s++) {
                        const uint16_t* ks = k_head + (size_t)s * hd;
                        __m512 acc = _mm512_setzero_ps();
                        for (int j = 0; j < hd; j += 16)
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(qh + j), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ks + j))), acc);
                        float v = _mm512_reduce_add_ps(acc) * scale;
                        scores[s] = v;
                        if (v > mx) mx = v;
                    }
                    __m512 vmx = _mm512_set1_ps(mx);
                    __m512 vsum = _mm512_setzero_ps();
                    int s = 0;
                    for (; s + 15 < seq_len; s += 16) {
                        __m512 e = avx512_exp_ps(_mm512_sub_ps(_mm512_loadu_ps(scores + s), vmx));
                        _mm512_storeu_ps(scores + s, e);
                        vsum = _mm512_add_ps(vsum, e);
                    }
                    float sum = _mm512_reduce_add_ps(vsum);
                    for (; s < seq_len; s++) { float e = std::exp(scores[s] - mx); scores[s] = e; sum += e; }
                    float inv = 1.0f / sum;
                    for (int k = 0; k < seq_len; k++) scores[k] *= inv;

                    float* oh = bsc.attn_out.data() + (size_t)t * Q + h * hd;
                    memset(oh, 0, (size_t)hd * 4);
                    for (int k = 0; k < seq_len; k++) {
                        const uint16_t* vk = v_head + (size_t)k * hd;
                        __m512 p = _mm512_set1_ps(scores[k]);
                        for (int j = 0; j < hd; j += 16)
                            _mm512_storeu_ps(oh + j, _mm512_fmadd_ps(p, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(vk + j))), _mm512_loadu_ps(oh + j)));
                    }
                }
            });

            // 5. BF16 attn_out + Batched O-proj + residual add + post-attn RMSNorm + BF16
            pool.parallel_for_ws(B, 2, [&](int t0, int t1, int) {
                for (int t = t0; t < t1; t++)
                    f32_to_bf16_avx512(bsc.attn_out.data() + (size_t)t * Q, bsc.x_bf16 + (size_t)t * bsc.x_bf16_stride, Q);
            });
            matmul_repacked_batch(lw.w_o, bsc.x_bf16, bsc.x_bf16_stride, B, bsc.o_proj.data(), D, pool, 16);

            pool.parallel_for_ws(B, 2, [&](int t0, int t1, int) {
                for (int t = t0; t < t1; t++) {
                    float* xt = bsc.x.data() + (size_t)t * D;
                    const float* ot = bsc.o_proj.data() + (size_t)t * D;
                    for (int i = 0; i < D; i += 16)
                        _mm512_storeu_ps(xt + i, _mm512_add_ps(_mm512_loadu_ps(xt + i), _mm512_loadu_ps(ot + i)));
                    rmsnorm_avx512(bsc.xn.data() + (size_t)t * D, xt, lw.ffn_norm.data(), D, cfg.rms_eps);
                    f32_to_bf16_avx512(bsc.xn.data() + (size_t)t * D, bsc.x_bf16 + (size_t)t * bsc.x_bf16_stride, D);
                }
            });

            // 6. Batched Fused Gate + Up + SwiGLU -> contiguous ffn_bf16
            matmul_gate_up_swiglu_bf16_batch(lw.w_gate, lw.w_up, bsc.x_bf16, bsc.x_bf16_stride, B,
                                             bsc.ffn_bf16, bsc.ffn_bf16_stride, pool, 4);

            // 7. Batched Down-proj + residual add
            matmul_repacked_batch(lw.w_down, bsc.ffn_bf16, bsc.ffn_bf16_stride, B, bsc.down_out.data(), D, pool, 16);
            pool.parallel_for_ws(B, 2, [&](int t0, int t1, int) {
                for (int t = t0; t < t1; t++) {
                    float* xt = bsc.x.data() + (size_t)t * D;
                    const float* dt = bsc.down_out.data() + (size_t)t * D;
                    for (int i = 0; i < D; i += 16)
                        _mm512_storeu_ps(xt + i, _mm512_add_ps(_mm512_loadu_ps(xt + i), _mm512_loadu_ps(dt + i)));
                }
            });
        }

        if (logits_out) {
            if (!all_logits) {
                const float* xlast = bsc.x.data() + (size_t)(B - 1) * D;
                rmsnorm_avx512(sc.xn.data(), xlast, output_norm.data(), D, cfg.rms_eps);
                quantize_act_q8(sc.xn.data(), D, sc.act_q8, uses_bf16_weights);
                matvec_repacked(lm_head, sc.act_q8, logits_out, pool, 64, false);
            } else {
                for (int t = 0; t < B; t++) {
                    rmsnorm_avx512(bsc.xn.data() + (size_t)t * D, bsc.x.data() + (size_t)t * D, output_norm.data(), D, cfg.rms_eps);
                    f32_to_bf16_avx512(bsc.xn.data() + (size_t)t * D, bsc.x_bf16 + (size_t)t * bsc.x_bf16_stride, D);
                }
                matmul_repacked_batch(lm_head, bsc.x_bf16, bsc.x_bf16_stride, B, logits_out, cfg.vocab_size, pool, 64);
            }
        }
    }
};
