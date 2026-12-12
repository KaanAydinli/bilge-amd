#pragma once
#include "model.hpp"
#include "tokenizer.hpp"
#include "json.hpp"
#include "ui.hpp"
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <poll.h>
#include <unistd.h>
#include <string>
#include <vector>
#include <chrono>
#include <random>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>

// Sampling helper: temperature + top-k + top-p + repetition penalty
inline int32_t sample_token(
    float* logits, int vocab_size, float temp, int top_k, float top_p,
    float rep_pen, const std::vector<int32_t>& recent, std::mt19937& rng
) {
    if (rep_pen > 1.0f && !recent.empty()) {
        int start = std::max(0, (int)recent.size() - 64);
        for (int i = start; i < (int)recent.size(); i++) {
            int32_t id = recent[i];
            if (id >= 0 && id < vocab_size) {
                if (logits[id] > 0.0f) logits[id] /= rep_pen;
                else logits[id] *= rep_pen;
            }
        }
    }
    if (temp <= 1e-5f) {
        int32_t best = 0;
        float bv = logits[0];
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }

    int k = std::min(std::max(1, top_k), vocab_size);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(vocab_size);
    for (int i = 0; i < vocab_size; i++) cand.push_back({logits[i], i});
    std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(k);
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    float max_l = cand[0].first;
    float sum = 0.0f;
    std::vector<float> probs(k);
    for (int i = 0; i < k; i++) {
        probs[i] = std::exp((cand[i].first - max_l) / temp);
        sum += probs[i];
    }
    float inv = 1.0f / sum;
    float cum = 0.0f;
    int cut = k;
    for (int i = 0; i < k; i++) {
        probs[i] *= inv;
        cum += probs[i];
        if (cum >= top_p && i >= 0) { cut = i + 1; break; }
    }
    float r = std::uniform_real_distribution<float>(0.0f, cum)(rng);
    float acc = 0.0f;
    for (int i = 0; i < cut; i++) {
        acc += probs[i];
        if (r <= acc) return cand[i].second;
    }
    return cand[cut - 1].second;
}

// Fast exact N-gram / Prompt-Lookup drafter (zero draft cost)
inline int draft_ngram(const std::vector<int32_t>& history, int32_t* draft_out, int max_k) {
    int n = (int)history.size();
    for (int ng = 5; ng >= 3; ng--) {
        if (n <= ng) continue;
        for (int i = n - ng - 1; i >= 0; i--) {
            bool ok = true;
            for (int j = 0; j < ng; j++) {
                if (history[i + j] != history[n - ng + j]) { ok = false; break; }
            }
            if (ok) {
                int k = std::min(max_k, n - (i + ng));
                if (k > 0) {
                    for (int j = 0; j < k; j++) draft_out[j] = history[i + ng + j];
                    return k;
                }
            }
        }
    }
    return 0;
}

// Zero-dependency OpenAI + Anthropic + Web UI HTTP server for bilge-amd
class BilgeHTTPServer {
public:
    BilgeEngine& engine;
    Tokenizer& tok;
    KVCache& kv;
    ThreadPool& pool;
    std::vector<float> logits;
    std::vector<int32_t> cached_tokens;
    bool has_last_logits = false;
    std::mutex infer_mtx;
    std::mt19937 rng{(uint32_t)std::chrono::steady_clock::now().time_since_epoch().count()};

    BilgeHTTPServer(BilgeEngine& e, Tokenizer& t, KVCache& k, ThreadPool& p)
        : engine(e), tok(t), kv(k), pool(p), logits(e.cfg.vocab_size) {}

    static bool send_all(int fd, const void* buf, size_t len) {
        const char* p = (const char*)buf;
        while (len > 0) {
            ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
            if (n <= 0) return false;
            p += n; len -= (size_t)n;
        }
        return true;
    }

    static bool send_str(int fd, const std::string& s) {
        return send_all(fd, s.data(), s.size());
    }

    static void send_http(int fd, int code, const char* status, const char* ctype, const std::string& body) {
        std::string hdr = "HTTP/1.1 " + std::to_string(code) + " " + status + "\r\n"
                          "Content-Type: " + std::string(ctype) + "\r\n"
                          "Content-Length: " + std::to_string(body.size()) + "\r\n"
                          "Access-Control-Allow-Origin: *\r\n"
                          "Access-Control-Allow-Headers: *\r\n"
                          "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                          "Connection: close\r\n\r\n";
        send_str(fd, hdr);
        send_str(fd, body);
    }

    static void send_sse_headers(int fd) {
        std::string hdr = "HTTP/1.1 200 OK\r\n"
                          "Content-Type: text/event-stream; charset=utf-8\r\n"
                          "Cache-Control: no-cache\r\n"
                          "Access-Control-Allow-Origin: *\r\n"
                          "Access-Control-Allow-Headers: *\r\n"
                          "Connection: close\r\n\r\n";
        send_str(fd, hdr);
    }

    // Exact KV prefix reuse: finds longest shared prefix with cached_tokens and prefills only suffix!
    int prefill_with_cache(const std::vector<int32_t>& prompt_ids) {
        int n = (int)prompt_ids.size();
        if (n <= 0) return 0;
        int match = 0;
        int lim = std::min(n, (int)cached_tokens.size());
        while (match < lim && cached_tokens[match] == prompt_ids[match]) match++;

        // If exact match and we still have logits for the last token, zero prefill needed!
        if (match == n && (int)cached_tokens.size() == n && has_last_logits) {
            return n;
        }
        // Always recompute at least the last token to obtain logits
        if (match == n) match = n - 1;

        int off = match;
        while (off < n) {
            int chunk = std::min(BilgeEngine::MAX_BATCH, n - off);
            bool is_last = (off + chunk == n);
            engine.forward_batch(prompt_ids.data() + off, chunk, off, kv, pool,
                                 is_last ? logits.data() : nullptr, false);
            off += chunk;
        }
        cached_tokens = prompt_ids;
        has_last_logits = true;
        return n;
    }

    void handle_client(int cfd) {
        std::string req;
        req.reserve(4096);
        char buf[8192];
        size_t header_end = std::string::npos;
        size_t content_len = 0;

        while (true) {
            struct pollfd pfd{cfd, POLLIN, 0};
            if (poll(&pfd, 1, 10000) <= 0) break;
            ssize_t n = recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            if (header_end == std::string::npos) {
                header_end = req.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    std::string hdrs = req.substr(0, header_end);
                    for (char& c : hdrs) if (c >= 'A' && c <= 'Z') c += 32;
                    size_t cl = hdrs.find("content-length:");
                    if (cl != std::string::npos) {
                        content_len = (size_t)std::strtoull(hdrs.c_str() + cl + 15, nullptr, 10);
                    }
                }
            }
            if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) break;
        }
        if (header_end == std::string::npos) { close(cfd); return; }

        std::string first_line = req.substr(0, req.find("\r\n"));
        std::string body = req.substr(header_end + 4, content_len);

        if (first_line.rfind("OPTIONS ", 0) == 0) {
            send_http(cfd, 204, "No Content", "text/plain", "");
            close(cfd);
            return;
        }
        if (first_line.rfind("GET / ", 0) == 0 || first_line.rfind("GET /index.html", 0) == 0) {
            send_http(cfd, 200, "OK", "text/html; charset=utf-8", BILGE_UI_HTML);
            close(cfd);
            return;
        }
        if (first_line.rfind("GET /health", 0) == 0) {
            send_http(cfd, 200, "OK", "application/json", "{\"status\":\"ok\",\"model\":\"bilge-9b\"}");
            close(cfd);
            return;
        }
        if (first_line.rfind("GET /v1/models", 0) == 0) {
            send_http(cfd, 200, "OK", "application/json",
                      "{\"object\":\"list\",\"data\":[{\"id\":\"bilge-9b\",\"object\":\"model\",\"owned_by\":\"bilgem-ai\"}]}");
            close(cfd);
            return;
        }

        bool is_chat = (first_line.rfind("POST /v1/chat/completions", 0) == 0);
        bool is_comp = (first_line.rfind("POST /v1/completions", 0) == 0);
        bool is_anth = (first_line.rfind("POST /v1/messages", 0) == 0);
        if (!is_chat && !is_comp && !is_anth) {
            send_http(cfd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
            close(cfd);
            return;
        }

        JVal jreq;
        JParser jp(body);
        if (!jp.parse(jreq) || !jreq.is_obj()) {
            send_http(cfd, 400, "Bad Request", "application/json", "{\"error\":\"invalid json\"}");
            close(cfd);
            return;
        }

        int max_tokens = (int)jreq.i64("max_tokens", 256);
        float temp     = (float)jreq.num("temperature", 0.6);
        int top_k      = (int)jreq.i64("top_k", 50);
        float top_p    = (float)jreq.num("top_p", 0.9);
        float rep_pen  = (float)jreq.num("repetition_penalty", 1.05);
        bool stream    = jreq.boolean("stream", false);

        std::string prompt_text;
        bool add_bos = tok.add_bos;
        if (is_comp) {
            prompt_text = jreq.str("prompt");
        } else {
            // ChatML formatting for /v1/chat/completions and /v1/messages
            add_bos = false;
            std::string sys = jreq.str("system");
            if (!sys.empty()) {
                prompt_text += "<|im_start|>system\n" + sys + "<|im_end|>\n";
            }
            if (const JVal* msgs = jreq.get("messages"); msgs && msgs->is_arr()) {
                for (const auto& m : msgs->a) {
                    std::string role = m.str("role", "user");
                    std::string content;
                    if (const JVal* cv = m.get("content")) {
                        if (cv->is_str()) content = cv->s;
                        else if (cv->is_arr()) {
                            for (const auto& part : cv->a) {
                                if (part.str("type") == "text") content += part.str("text");
                            }
                        }
                    }
                    prompt_text += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
                }
            }
            prompt_text += "<|im_start|>assistant\n";
        }

        std::lock_guard<std::mutex> lock(infer_mtx);
        std::vector<int32_t> prompt_ids = tok.encode(prompt_text, add_bos);
        if ((int)prompt_ids.size() >= kv.max_ctx - 8) {
            send_http(cfd, 400, "Bad Request", "application/json", "{\"error\":\"prompt exceeds context\"}");
            close(cfd);
            return;
        }

        auto t_pf0 = std::chrono::steady_clock::now();
        int pos = prefill_with_cache(prompt_ids);
        double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();

        std::vector<int32_t> gen_ids;
        std::string full_text;
        if (stream) {
            send_sse_headers(cfd);
            if (is_anth) {
                send_str(cfd, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_bilge\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"bilge-9b\",\"usage\":{\"input_tokens\":" + std::to_string(prompt_ids.size()) + ",\"output_tokens\":0}}}\n\n");
                send_str(cfd, "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n");
            }
        }

        auto is_stop = [&](int32_t id) {
            return id == tok.eos_id || id == tok.eot_id || (is_chat && id == tok.bos_id);
        };

        auto t_dec0 = std::chrono::steady_clock::now();
        int32_t next_tok = sample_token(logits.data(), engine.cfg.vocab_size, temp, top_k, top_p, rep_pen, gen_ids, rng);
        int generated = 0;

        while (generated < max_tokens && pos < kv.max_ctx - 4) {
            if (is_stop(next_tok)) break;
            gen_ids.push_back(next_tok);
            generated++;
            std::string piece = tok.decode_token(next_tok);
            full_text += piece;

            if (stream) {
                std::string chunk;
                if (is_anth) {
                    chunk = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":" + json_quote(piece) + "}}\n\n";
                } else if (is_chat) {
                    chunk = "data: {\"id\":\"chatcmpl-bilge\",\"object\":\"chat.completion.chunk\",\"model\":\"bilge-9b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":" + json_quote(piece) + "},\"finish_reason\":null}]}\n\n";
                } else {
                    chunk = "data: {\"id\":\"cmpl-bilge\",\"object\":\"text_completion\",\"model\":\"bilge-9b\",\"choices\":[{\"index\":0,\"text\":" + json_quote(piece) + ",\"finish_reason\":null}]}\n\n";
                }
                if (!send_str(cfd, chunk)) break;
            }

            if (generated >= max_tokens || pos + 1 >= kv.max_ctx - 4) break;
            engine.forward_1tok(next_tok, pos, kv, pool, logits.data());
            cached_tokens.push_back(next_tok);
            pos++;
            next_tok = sample_token(logits.data(), engine.cfg.vocab_size, temp, top_k, top_p, rep_pen, gen_ids, rng);
        }
        double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        fprintf(stderr, "[serve] prompt=%zu tok (%.1f ms) | gen=%d tok (%.1f tok/s)\n",
                prompt_ids.size(), pf_ms, generated, generated * 1000.0 / std::max(0.1, dec_ms));

        if (stream) {
            if (is_anth) {
                send_str(cfd, "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n");
                send_str(cfd, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":" + std::to_string(generated) + "}}\n\n");
                send_str(cfd, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
            } else {
                send_str(cfd, "data: [DONE]\n\n");
            }
        } else {
            std::string resp;
            if (is_anth) {
                resp = "{\"id\":\"msg_bilge\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"bilge-9b\",\"content\":[{\"type\":\"text\",\"text\":" + json_quote(full_text) + "}],\"stop_reason\":\"end_turn\",\"usage\":{\"input_tokens\":" + std::to_string(prompt_ids.size()) + ",\"output_tokens\":" + std::to_string(generated) + "}}";
            } else if (is_chat) {
                resp = "{\"id\":\"chatcmpl-bilge\",\"object\":\"chat.completion\",\"model\":\"bilge-9b\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" + json_quote(full_text) + "},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_ids.size()) + ",\"completion_tokens\":" + std::to_string(generated) + "}}";
            } else {
                resp = "{\"id\":\"cmpl-bilge\",\"object\":\"text_completion\",\"model\":\"bilge-9b\",\"choices\":[{\"index\":0,\"text\":" + json_quote(full_text) + ",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_ids.size()) + ",\"completion_tokens\":" + std::to_string(generated) + "}}";
            }
            send_http(cfd, 200, "OK", "application/json", resp);
        }
        close(cfd);
    }

    void serve(const std::string& host, int port) {
        int sfd = socket(AF_INET, SOCK_STREAM, 0);
        if (sfd < 0) throw std::runtime_error("socket failed");
        int opt = 1;
        setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

        if (bind(sfd, (sockaddr*)&addr, sizeof(addr)) != 0) throw std::runtime_error("bind failed");
        if (listen(sfd, 16) != 0) throw std::runtime_error("listen failed");

        fprintf(stderr, "[bilge-amd] HTTP Server listening on http://%s:%d (Web UI + OpenAI + Anthropic)\n",
                host.c_str(), port);
        while (true) {
            int cfd = accept(sfd, nullptr, nullptr);
            if (cfd < 0) continue;
            handle_client(cfd);
        }
    }
};
