#include "model.hpp"
#include "tokenizer.hpp"
#include "server.hpp"
#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <random>

static volatile sig_atomic_t g_interrupted = 0;
static void sigint_handler(int) { g_interrupted = 1; }

static void print_usage(const char* prog) {
    fprintf(stderr,
        "Usage: %s -m <Bilge-9B.gguf | hf_dir> [options]\n\n"
        "Options:\n"
        "  -m, --model <path>   Path to GGUF file or HF safetensors dir (or BILGE_MODEL env)\n"
        "  -p <text>            Prompt for completion / benchmark\n"
        "  -n <N>               Max generated tokens (default: 256)\n"
        "  -c <N>               KV cache context length (default: 4096)\n"
        "  -t <N>               Worker threads (default: auto physical cores)\n"
        "  --exact              Lossless GGUF repack (default)\n"
        "  --fast-q4            Repack Q6_K/Q8_0/BF16 tensors & LM head to Q4_0 (~10-20%% faster)\n"
        "  --turbo-q4           Repack all linear weights to Q4_G128 (4.125 bpw, ~25%% faster)\n"
        "  --q4                 Repack all linear weights to Q4_0\n"
        "  --q8                 Repack all linear weights to Q8_0\n"
        "  --bf16               Keep native BF16 weights (vdpbf16ps)\n"
        "  --prewarm            Fault in mmap/repacked weight pages at startup\n"
        "  --temp <float>       Sampling temperature (default: 0.0 = greedy)\n"
        "  --top-k <int>        Top-k sampling (default: 50)\n"
        "  --top-p <float>      Top-p nucleus sampling (default: 0.9)\n"
        "  --rep-pen <float>    Repetition penalty (default: 1.0)\n"
        "  --no-bos             Do not prepend BOS token\n"
        "  --spec-ngram         Enable lossless prompt-lookup n-gram speculation\n"
        "  --chat               Interactive multi-turn terminal chat (ChatML)\n"
        "  --serve              Start Web UI + OpenAI & Anthropic HTTP server\n"
        "  --host <addr>        Server bind address (default: 127.0.0.1)\n"
        "  --port <port>        Server port (default: 8080)\n"
        "  --profile            Print per-stage kernel timing breakdown\n"
        "  --dump-logits        Print prompt IDs and top-10 first-token logits\n"
        "  -h, --help           Show this help\n",
        prog);
}

int main(int argc, char** argv) {
    const char* env_model = std::getenv("BILGE_MODEL");
    std::string model_path = env_model ? env_model : "";
    std::string prompt = "Türkiye'nin en büyük teknoloji ve yapay zeka projeleri hakkında kapsamlı bir özet:";
    int max_tokens = 256;
    int ctx_len = 4096;
    int n_threads = 0;
    std::string quant_mode = "exact";
    bool use_ngram_spec = false;
    bool dump_logits = false;
    bool do_profile = false;
    bool prewarm = false;
    bool serve_mode = false;
    bool chat_mode = false;
    bool no_bos = false;
    float temperature = 0.0f;
    int top_k = 50;
    float top_p = 0.9f;
    float rep_pen = 1.0f;
    std::string host = "127.0.0.1";
    int port = 8080;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "-p" && i + 1 < argc) prompt = argv[++i];
        else if (a == "-n" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "-c" && i + 1 < argc) ctx_len = std::stoi(argv[++i]);
        else if (a == "-t" && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temperature = std::stof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::stoi(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = std::stof(argv[++i]);
        else if (a == "--rep-pen" && i + 1 < argc) rep_pen = std::stof(argv[++i]);
        else if (a == "--exact") quant_mode = "exact";
        else if (a == "--fast-q4") quant_mode = "fast-q4";
        else if (a == "--turbo-q4") quant_mode = "turbo-q4";
        else if (a == "--q4") quant_mode = "q4";
        else if (a == "--q8") quant_mode = "q8";
        else if (a == "--bf16") quant_mode = "bf16";
        else if (a == "--spec-ngram") use_ngram_spec = true;
        else if (a == "--dump-logits") dump_logits = true;
        else if (a == "--profile") do_profile = true;
        else if (a == "--prewarm") prewarm = true;
        else if (a == "--no-bos") no_bos = true;
        else if (a == "--serve") serve_mode = true;
        else if (a == "--chat") chat_mode = true;
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
    }

    if (model_path.empty()) {
        fprintf(stderr, "error: model path required (-m <model.gguf|hf_dir> or BILGE_MODEL env var)\n\n");
        print_usage(argv[0]);
        return 1;
    }

    std::vector<int> cpus = ThreadPool::detect_cpus(n_threads);
    fprintf(stderr, "[bilge-amd] Initializing %d pinned threads...\n", (int)cpus.size());
    ThreadPool pool(cpus);

    BilgeEngine engine;
    engine.load(model_path, pool, ctx_len, quant_mode);
    engine.enable_profile = do_profile;

    if (prewarm) {
        auto tw0 = std::chrono::steady_clock::now();
        std::atomic<uint64_t> sink{0};
        auto touch = [&](const void* ptr, size_t bytes) {
            const uint8_t* p = (const uint8_t*)ptr;
            size_t np = bytes / 4096;
            pool.parallel_for_ws((int)np, 2048, [&](int a, int b, int) {
                uint64_t s = 0;
                for (int i = a; i < b; i++) s += p[(size_t)i * 4096];
                sink.fetch_add(s, std::memory_order_relaxed);
            });
        };
        for (const auto& lw : engine.layers) {
            touch(lw.w_q.data, lw.w_q.alloc_bytes);
            touch(lw.w_k.data, lw.w_k.alloc_bytes);
            touch(lw.w_v.data, lw.w_v.alloc_bytes);
            touch(lw.w_o.data, lw.w_o.alloc_bytes);
            touch(lw.w_gate.data, lw.w_gate.alloc_bytes);
            touch(lw.w_up.data, lw.w_up.alloc_bytes);
            touch(lw.w_down.data, lw.w_down.alloc_bytes);
        }
        touch(engine.lm_head.data, engine.lm_head.alloc_bytes);
        double tw = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
        fprintf(stderr, "[bilge-amd] Prewarmed %.2f GB weights in %.2fs (sink=%llu)\n",
                engine.total_weight_bytes / (1024.0*1024.0*1024.0), tw, (unsigned long long)sink.load());
    }

    Tokenizer tok;
    if (engine.from_safetensors) tok.init_from_hf_dir(model_path);
    else                         tok.init_from_gguf(engine.gguf);

    KVCache kv;
    kv.init(engine.cfg, ctx_len);

    if (serve_mode) {
        BilgeHTTPServer srv(engine, tok, kv, pool);
        srv.serve(host, port);
        return 0;
    }

    if (chat_mode) {
        signal(SIGINT, sigint_handler);
        std::vector<float> chat_logits(engine.cfg.vocab_size);
        std::mt19937 rng((uint32_t)std::chrono::steady_clock::now().time_since_epoch().count());
        int pos = 0;
        std::vector<int32_t> recent;

        fprintf(stderr, "\n=== Bilge-9B Interactive Chat (%s, ctx=%d, temp=%.2f) ===\n",
                quant_mode.c_str(), ctx_len, temperature);
        fprintf(stderr, "Commands: /clear (reset), /temp <val>, /exit (or Ctrl+D). Ctrl+C stops current reply.\n\n");

        std::string line;
        while (true) {
            fprintf(stdout, "\033[1;36m>>> \033[0m");
            fflush(stdout);
            g_interrupted = 0;
            if (!std::getline(std::cin, line)) { fprintf(stdout, "\n"); break; }
            if (line.empty()) continue;
            if (line == "/exit" || line == "/quit") break;
            if (line == "/clear") {
                kv.reset(); pos = 0; recent.clear();
                fprintf(stderr, "\033[2m[context cleared]\033[0m\n\n");
                continue;
            }
            if (line.rfind("/temp ", 0) == 0) {
                try { temperature = std::stof(line.substr(6)); } catch (...) {}
                fprintf(stderr, "\033[2m[temperature = %.2f]\033[0m\n\n", temperature);
                continue;
            }

            std::string turn = "<|im_start|>user\n" + line + "<|im_end|>\n<|im_start|>assistant\n";
            std::vector<int32_t> turn_ids = tok.encode(turn, false);
            if (pos + (int)turn_ids.size() + 64 >= ctx_len) {
                fprintf(stderr, "\033[33m[context full, auto-clearing]\033[0m\n");
                kv.reset(); pos = 0; recent.clear();
            }

            auto t_pf0 = std::chrono::steady_clock::now();
            int off = 0;
            while (off < (int)turn_ids.size()) {
                int chunk = std::min(BilgeEngine::MAX_BATCH, (int)turn_ids.size() - off);
                bool is_last = (off + chunk == (int)turn_ids.size());
                engine.forward_batch(turn_ids.data() + off, chunk, pos, kv, pool,
                                     is_last ? chat_logits.data() : nullptr, false);
                pos += chunk; off += chunk;
            }
            double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();

            int32_t next_tok = sample_token(chat_logits.data(), engine.cfg.vocab_size, temperature, top_k, top_p, rep_pen, recent, rng);
            int generated = 0;
            auto is_stop = [&](int32_t id) { return id == tok.eos_id || id == tok.eot_id || id == tok.bos_id; };

            auto t_dec0 = std::chrono::steady_clock::now();
            while (!g_interrupted && !is_stop(next_tok) && generated < max_tokens && pos < ctx_len - 8) {
                std::string s = tok.decode_token(next_tok);
                fwrite(s.data(), 1, s.size(), stdout);
                fflush(stdout);
                recent.push_back(next_tok);
                generated++;
                if (generated >= max_tokens) break;
                engine.forward_1tok(next_tok, pos, kv, pool, chat_logits.data());
                pos++;
                next_tok = sample_token(chat_logits.data(), engine.cfg.vocab_size, temperature, top_k, top_p, rep_pen, recent, rng);
            }
            double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
            int dec_n = std::max(1, generated - 1);
            // Append <|im_end|>\n into KV for clean next turn
            std::vector<int32_t> end_ids = tok.encode("<|im_end|>\n", false);
            engine.forward_batch(end_ids.data(), (int)end_ids.size(), pos, kv, pool, nullptr, false);
            pos += (int)end_ids.size();

            fprintf(stdout, "\n\033[2m[%d tok | %.1f tok/s | prefill %.0f ms | ctx %d/%d]\033[0m\n\n",
                    generated, dec_n * 1000.0 / std::max(0.001, dec_ms), pf_ms, pos, ctx_len);
            fflush(stdout);
        }
        return 0;
    }

    // Completion / Benchmark mode
    bool prepend_bos = (!no_bos) && tok.add_bos;
    std::vector<int32_t> prompt_ids = tok.encode(prompt, prepend_bos);
    fprintf(stderr, "[bilge-amd] Prompt tokens: %zu (add_bos=%d)\n", prompt_ids.size(), (int)prepend_bos);
    if (dump_logits) {
        fprintf(stderr, "Prompt IDs:");
        for (int32_t id : prompt_ids) fprintf(stderr, " %d", id);
        fprintf(stderr, "\n");
    }

    std::vector<float> logits((size_t)8 * engine.cfg.vocab_size);
    std::mt19937 rng(42);

    auto t_pf0 = std::chrono::steady_clock::now();
    int pos = 0;
    while (pos < (int)prompt_ids.size()) {
        int chunk = std::min(BilgeEngine::MAX_BATCH, (int)prompt_ids.size() - pos);
        bool is_last = (pos + chunk == (int)prompt_ids.size());
        engine.forward_batch(prompt_ids.data() + pos, chunk, pos, kv, pool,
                             is_last ? logits.data() : nullptr, false);
        pos += chunk;
    }
    double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();

    if (dump_logits) {
        std::vector<std::pair<float, int32_t>> top;
        top.reserve(engine.cfg.vocab_size);
        for (int i = 0; i < engine.cfg.vocab_size; i++) top.push_back({logits[i], i});
        std::partial_sort(top.begin(), top.begin() + 10, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        fprintf(stderr, "Top-10 logits after prompt:\n");
        for (int i = 0; i < 10; i++) {
            fprintf(stderr, "  #%d: id=%6d logit=%9.4f tok=%s\n",
                    i, top[i].second, top[i].first, json_quote(tok.decode_token(top[i].second)).c_str());
        }
    }

    std::vector<int32_t> history = prompt_ids;
    int32_t next_tok = sample_token(logits.data(), engine.cfg.vocab_size, temperature, top_k, top_p, rep_pen, history, rng);
    int generated = 0;
    int spec_drafted = 0, spec_accepted = 0;

    auto emit = [&](int32_t id) {
        std::string s = tok.decode_token(id);
        fwrite(s.data(), 1, s.size(), stdout);
        fflush(stdout);
        history.push_back(id);
        generated++;
    };

    engine.prof.reset();
    auto t_dec0 = std::chrono::steady_clock::now();
    if (next_tok != tok.eos_id) emit(next_tok);

    while (generated < max_tokens && pos < ctx_len - 16 && next_tok != tok.eos_id) {
        if (use_ngram_spec && temperature <= 1e-5f) {
            int32_t draft[8];
            int k = draft_ngram(history, draft, std::min(6, max_tokens - generated - 1));
            if (k >= 2) {
                int32_t batch[8];
                batch[0] = next_tok;
                for (int i = 0; i < k; i++) batch[i + 1] = draft[i];
                engine.forward_batch(batch, k + 1, pos, kv, pool, logits.data(), /*all_logits=*/true);
                spec_drafted += k;

                int acc = 0;
                int32_t verified_next = 0;
                for (int i = 0; i <= k; i++) {
                    int32_t pred = sample_token(logits.data() + (size_t)i * engine.cfg.vocab_size,
                                                engine.cfg.vocab_size, 0.0f, 1, 1.0f, 1.0f, history, rng);
                    if (i < k && pred == draft[i]) {
                        acc++;
                        if (pred == tok.eos_id) { next_tok = pred; break; }
                        emit(pred);
                        if (generated >= max_tokens) { next_tok = pred; break; }
                    } else {
                        verified_next = pred;
                        if (verified_next != tok.eos_id && generated < max_tokens) emit(verified_next);
                        next_tok = verified_next;
                        break;
                    }
                }
                spec_accepted += acc;
                pos += acc + 1;
                continue;
            }
        }

        engine.forward_1tok(next_tok, pos, kv, pool, logits.data());
        pos++;
        next_tok = sample_token(logits.data(), engine.cfg.vocab_size, temperature, top_k, top_p, rep_pen, history, rng);
        if (next_tok == tok.eos_id) break;
        emit(next_tok);
    }
    double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    fprintf(stdout, "\n");

    int dec_n = std::max(1, generated - 1);
    double dec_tps = dec_n / std::max(1e-6, dec_s);
    double eff_gbps = (engine.total_weight_bytes / 1e9) * dec_tps;
    fprintf(stderr, "\n[bilge-amd] Prefill: %zu tok in %.3fs (%.2f tok/s)\n",
            prompt_ids.size(), pf_s, prompt_ids.size() / std::max(1e-6, pf_s));
    fprintf(stderr, "[bilge-amd] Decode : %d tok in %.3fs (%.2f tok/s, %.1f GB/s effective BW)\n",
            dec_n, dec_s, dec_tps, eff_gbps);
    if (spec_drafted > 0) {
        fprintf(stderr, "[bilge-amd] N-gram Spec: drafted=%d accepted=%d (%.1f%%)\n",
                spec_drafted, spec_accepted, 100.0 * spec_accepted / spec_drafted);
    }
    if (do_profile) engine.prof.print();
    return 0;
}
