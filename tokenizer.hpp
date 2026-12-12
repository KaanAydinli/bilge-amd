#pragma once
#include "gguf.hpp"
#include "json.hpp"
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <climits>
#include <cctype>

// Exact GPT-2 Byte-Level BPE tokenizer for Bilge-9B (Qwen3).
// Loads from either GGUF metadata OR Hugging Face tokenizer.json.
// Handles Turkish & Unicode UTF-8 letters/numbers according to Bilge's pre-tokenizer regex:
//   [^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
class Tokenizer {
public:
    int32_t bos_id = 0;       // <|im_start|>
    int32_t eos_id = 1;       // <|im_end|>
    int32_t pad_id = 2;       // <|pad|>
    int32_t eot_id = 5;       // <|eot_id|>
    bool add_bos = true;      // Bilge tokenizer.json post_processor prepends <|im_start|>!
    int32_t vocab_size = 144000;

    void init_from_gguf(const GGUFFile& gguf) {
        bos_id = gguf.bos_token_id;
        eos_id = gguf.eos_token_id;
        pad_id = gguf.pad_token_id;
        add_bos = gguf.add_bos_token;
        id_to_token_ = gguf.vocab_tokens;
        vocab_size = (int32_t)id_to_token_.size();
        init_byte_tables();

        token_to_id_.clear();
        special_tokens_.clear();
        token_to_id_.reserve(id_to_token_.size() * 2);
        for (size_t i = 0; i < id_to_token_.size(); i++) {
            token_to_id_[id_to_token_[i]] = (int32_t)i;
            bool is_ctrl = (i < gguf.vocab_token_types.size() && gguf.vocab_token_types[i] == 3);
            if (is_ctrl) {
                special_tokens_.push_back({id_to_token_[i], (int32_t)i});
            }
        }
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        merge_ranks_.clear();
        merge_ranks_.reserve(gguf.bpe_merges.size() * 2);
        for (size_t i = 0; i < gguf.bpe_merges.size(); i++) {
            merge_ranks_[gguf.bpe_merges[i]] = (int)i;
        }

        id_to_bytes_.resize(id_to_token_.size());
        for (size_t i = 0; i < id_to_token_.size(); i++) {
            bool is_ctrl = (i < gguf.vocab_token_types.size() && gguf.vocab_token_types[i] == 3);
            id_to_bytes_[i] = is_ctrl ? id_to_token_[i] : gpt2_str_to_bytes(id_to_token_[i]);
        }
        if (auto it = token_to_id_.find("<|eot_id|>"); it != token_to_id_.end()) eot_id = it->second;
    }

    void init_from_hf_dir(const std::string& dir) {
        std::string tj_path = dir + "/tokenizer.json";
        std::ifstream f(tj_path);
        if (!f.is_open()) throw std::runtime_error("Cannot open " + tj_path);
        std::ostringstream ss;
        ss << f.rdbuf();
        std::string content = ss.str();

        JVal root;
        JParser parser(content);
        if (!parser.parse(root) || !root.is_obj()) {
            throw std::runtime_error("Failed to parse " + tj_path);
        }

        init_byte_tables();
        token_to_id_.clear();
        special_tokens_.clear();
        merge_ranks_.clear();

        const JVal* model = root.get("model");
        if (!model || !model->is_obj()) throw std::runtime_error("Missing model in tokenizer.json");
        const JVal* vocab = model->get("vocab");
        if (!vocab || !vocab->is_obj()) throw std::runtime_error("Missing vocab in tokenizer.json");

        int32_t max_id = 0;
        for (const auto& [tok, idv] : vocab->o) {
            int32_t id = (int32_t)std::stoll(idv.s);
            if (id > max_id) max_id = id;
        }
        if (const JVal* added = root.get("added_tokens"); added && added->is_arr()) {
            for (const auto& item : added->a) {
                int32_t id = (int32_t)item.i64("id", 0);
                if (id > max_id) max_id = id;
            }
        }

        vocab_size = max_id + 1;
        id_to_token_.assign(vocab_size, "");
        std::vector<uint8_t> is_special(vocab_size, 0);

        for (const auto& [tok, idv] : vocab->o) {
            int32_t id = (int32_t)std::stoll(idv.s);
            if (id >= 0 && id < vocab_size) {
                id_to_token_[id] = tok;
                token_to_id_[tok] = id;
            }
        }
        if (const JVal* added = root.get("added_tokens"); added && added->is_arr()) {
            for (const auto& item : added->a) {
                int32_t id = (int32_t)item.i64("id", -1);
                std::string c = item.str("content");
                bool sp = item.boolean("special", false);
                if (id >= 0 && id < vocab_size) {
                    id_to_token_[id] = c;
                    token_to_id_[c] = id;
                    if (sp) {
                        is_special[id] = 1;
                        special_tokens_.push_back({c, id});
                    }
                }
            }
        }
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        if (const JVal* merges = model->get("merges"); merges && merges->is_arr()) {
            merge_ranks_.reserve(merges->a.size() * 2);
            for (size_t i = 0; i < merges->a.size(); i++) {
                const JVal& m = merges->a[i];
                if (m.is_str()) {
                    merge_ranks_[m.s] = (int)i;
                } else if (m.is_arr() && m.a.size() == 2) {
                    merge_ranks_[m.a[0].s + " " + m.a[1].s] = (int)i;
                }
            }
        }

        id_to_bytes_.resize(vocab_size);
        for (int32_t i = 0; i < vocab_size; i++) {
            id_to_bytes_[i] = is_special[i] ? id_to_token_[i] : gpt2_str_to_bytes(id_to_token_[i]);
        }

        if (auto it = token_to_id_.find("<|im_start|>"); it != token_to_id_.end()) bos_id = it->second;
        if (auto it = token_to_id_.find("<|im_end|>");   it != token_to_id_.end()) eos_id = it->second;
        if (auto it = token_to_id_.find("<|pad|>");      it != token_to_id_.end()) pad_id = it->second;
        if (auto it = token_to_id_.find("<|eot_id|>");   it != token_to_id_.end()) eot_id = it->second;
        add_bos = true;
    }

    bool is_special_id(int32_t id) const {
        for (const auto& [s, sid] : special_tokens_) if (sid == id) return true;
        return false;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= id_to_bytes_.size()) return "";
        return id_to_bytes_[id];
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id);
        return out;
    }

    std::vector<int32_t> encode(const std::string& text, bool prepend_bos = false) const {
        std::vector<int32_t> out;
        if (prepend_bos && bos_id >= 0) out.push_back(bos_id);
        size_t pos = 0;
        size_t n = text.size();
        while (pos < n) {
            bool matched = false;
            if (text[pos] == '<') {
                for (const auto& [st, sid] : special_tokens_) {
                    if (pos + st.size() <= n && memcmp(text.data() + pos, st.data(), st.size()) == 0) {
                        out.push_back(sid);
                        pos += st.size();
                        matched = true;
                        break;
                    }
                }
            }
            if (matched) continue;

            size_t next_sp = n;
            for (size_t i = pos; i < n; i++) {
                if (text[i] == '<') {
                    for (const auto& [st, sid] : special_tokens_) {
                        if (i + st.size() <= n && memcmp(text.data() + i, st.data(), st.size()) == 0) {
                            next_sp = i;
                            break;
                        }
                    }
                    if (next_sp != n) break;
                }
            }

            encode_normal(text.substr(pos, next_sp - pos), out);
            pos = next_sp;
        }
        return out;
    }

private:
    std::vector<std::string> id_to_token_;
    std::vector<std::string> id_to_bytes_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;

    std::string byte_to_gpt2_[256];
    std::unordered_map<std::string, uint8_t> gpt2_to_byte_;

    static std::string utf8_encode(uint32_t cp) {
        std::string s;
        if (cp < 0x80) s.push_back((char)cp);
        else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    static uint32_t utf8_next(const std::string& s, size_t& i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { i += 1; return c; }
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            uint32_t cp = ((uint32_t)(c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
            i += 2; return cp;
        }
        if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            uint32_t cp = ((uint32_t)(c & 0x0F) << 12) | (((unsigned char)s[i + 1] & 0x3F) << 6) | ((unsigned char)s[i + 2] & 0x3F);
            i += 3; return cp;
        }
        if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            uint32_t cp = ((uint32_t)(c & 0x07) << 18) | (((unsigned char)s[i + 1] & 0x3F) << 12) |
                          (((unsigned char)s[i + 2] & 0x3F) << 6) | ((unsigned char)s[i + 3] & 0x3F);
            i += 4; return cp;
        }
        i += 1;
        return c;
    }

    // Unicode \p{L} check covering ASCII + Latin-1/Extended (Turkish çğıöşüÇĞİÖŞÜ, etc.) + Greek/Cyrillic/Arabic/CJK
    static bool is_unicode_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp >= 0xC0 && cp <= 0x24F && cp != 0xD7 && cp != 0xF7) return true; // Latin-1 Supp + Ext A/B (Turkish!)
        if (cp >= 0x370 && cp <= 0x52F) return true; // Greek & Cyrillic
        if (cp >= 0x600 && cp <= 0x6FF) return true; // Arabic
        if (cp >= 0x1E00 && cp <= 0x1EFF) return true; // Latin Ext Additional
        if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK
        return false;
    }
    static bool is_unicode_number(uint32_t cp) {
        return (cp >= '0' && cp <= '9');
    }
    static bool is_unicode_ws(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f' || cp == 0xA0;
    }

    void init_byte_tables() {
        bool direct[256] = {};
        for (int b = '!'; b <= '~'; b++) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; b++) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; b++) direct[b] = true;
        uint32_t extra = 256;
        for (int b = 0; b < 256; b++) {
            uint32_t cp = direct[b] ? (uint32_t)b : extra++;
            std::string u = utf8_encode(cp);
            byte_to_gpt2_[b] = u;
            gpt2_to_byte_[u] = (uint8_t)b;
        }
    }

    std::string gpt2_str_to_bytes(const std::string& s) const {
        std::string out;
        size_t i = 0;
        while (i < s.size()) {
            uint8_t c = (uint8_t)s[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > s.size()) len = s.size() - i;
            auto it = gpt2_to_byte_.find(s.substr(i, len));
            if (it != gpt2_to_byte_.end()) out.push_back((char)it->second);
            else out.append(s, i, len);
            i += len;
        }
        return out;
    }

    // Exact Bilge-9B / Llama-3 style pre-tokenizer:
    //   [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,3} |  ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    static std::vector<std::string> pretokenize(const std::string& s) {
        struct CP { uint32_t cp; size_t off; size_t end; };
        std::vector<CP> cps;
        cps.reserve(s.size());
        size_t p = 0;
        while (p < s.size()) {
            size_t st = p;
            uint32_t cp = utf8_next(s, p);
            cps.push_back({cp, st, p});
        }

        std::vector<std::string> chunks;
        size_t i = 0, n = cps.size();
        while (i < n) {
            uint32_t c0 = cps[i].cp;
            // Branch 1: [^\r\n\p{L}\p{N}]?\p{L}+
            if (is_unicode_letter(c0)) {
                size_t j = i + 1;
                while (j < n && is_unicode_letter(cps[j].cp)) j++;
                chunks.push_back(s.substr(cps[i].off, cps[j - 1].end - cps[i].off));
                i = j;
                continue;
            }
            if (c0 != '\r' && c0 != '\n' && !is_unicode_number(c0) && i + 1 < n && is_unicode_letter(cps[i + 1].cp)) {
                size_t j = i + 2;
                while (j < n && is_unicode_letter(cps[j].cp)) j++;
                chunks.push_back(s.substr(cps[i].off, cps[j - 1].end - cps[i].off));
                i = j;
                continue;
            }
            // Branch 2: \p{N}{1,3}
            if (is_unicode_number(c0)) {
                size_t j = i + 1;
                while (j < n && is_unicode_number(cps[j].cp) && (j - i) < 3) j++;
                chunks.push_back(s.substr(cps[i].off, cps[j - 1].end - cps[i].off));
                i = j;
                continue;
            }
            // Branch 3: " ?[^\s\p{L}\p{N}]+[\r\n]*"
            auto is_punct = [](uint32_t cp) {
                return !is_unicode_ws(cp) && !is_unicode_letter(cp) && !is_unicode_number(cp);
            };
            if (is_punct(c0) || (c0 == ' ' && i + 1 < n && is_punct(cps[i + 1].cp))) {
                size_t j = (c0 == ' ') ? i + 1 : i;
                while (j < n && is_punct(cps[j].cp)) j++;
                while (j < n && (cps[j].cp == '\r' || cps[j].cp == '\n')) j++;
                chunks.push_back(s.substr(cps[i].off, cps[j - 1].end - cps[i].off));
                i = j;
                continue;
            }
            // Branch 4/5/6: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
            if (is_unicode_ws(c0)) {
                size_t j = i;
                size_t last_nl = std::string::npos;
                while (j < n && is_unicode_ws(cps[j].cp)) {
                    if (cps[j].cp == '\r' || cps[j].cp == '\n') last_nl = j;
                    j++;
                }
                if (last_nl != std::string::npos) {
                    size_t end_idx = last_nl + 1;
                    chunks.push_back(s.substr(cps[i].off, cps[end_idx - 1].end - cps[i].off));
                    i = end_idx;
                } else if (j - i > 1 && j < n) {
                    // \s+(?!\S): leave last space for the following token
                    size_t end_idx = j - 1;
                    chunks.push_back(s.substr(cps[i].off, cps[end_idx - 1].end - cps[i].off));
                    i = end_idx;
                } else {
                    chunks.push_back(s.substr(cps[i].off, cps[j - 1].end - cps[i].off));
                    i = j;
                }
                continue;
            }
            // Fallback single codepoint
            chunks.push_back(s.substr(cps[i].off, cps[i].end - cps[i].off));
            i++;
        }
        return chunks;
    }

    void encode_normal(const std::string& text, std::vector<int32_t>& out) const {
        for (const auto& chunk : pretokenize(text)) {
            std::vector<std::string> syms;
            syms.reserve(chunk.size());
            for (unsigned char b : chunk) syms.push_back(byte_to_gpt2_[b]);

            while (syms.size() > 1) {
                int best_rank = INT_MAX;
                size_t best_idx = 0;
                for (size_t i = 0; i + 1 < syms.size(); i++) {
                    std::string pair = syms[i] + " " + syms[i + 1];
                    auto it = merge_ranks_.find(pair);
                    if (it != merge_ranks_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = i;
                    }
                }
                if (best_rank == INT_MAX) break;
                syms[best_idx] += syms[best_idx + 1];
                syms.erase(syms.begin() + (ptrdiff_t)best_idx + 1);
            }
            for (const auto& sym : syms) {
                auto it = token_to_id_.find(sym);
                if (it != token_to_id_.end()) out.push_back(it->second);
            }
        }
    }
};
