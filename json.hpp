#pragma once
// Minimal JSON tree: parse + compact serialize.
#include <string>
#include <vector>
#include <utility>
#include <algorithm>
#include <memory>
#include <cstdio>
#include <cstdint>

struct JVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
    bool b = false;
    std::string s;
    std::vector<JVal> a;
    std::vector<std::pair<std::string, JVal>> o;

    bool is_str() const { return t == STR; }
    bool is_arr() const { return t == ARR; }
    bool is_obj() const { return t == OBJ; }

    const JVal* get(const std::string& k) const {
        if (t != OBJ) return nullptr;
        for (const auto& kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    std::string str(const std::string& k, const std::string& def = "") const {
        const JVal* v = get(k);
        return (v && v->t == STR) ? v->s : def;
    }
    double num(const std::string& k, double def) const {
        const JVal* v = get(k);
        if (!v || v->t != NUM) return def;
        try { return std::stod(v->s); } catch (...) { return def; }
    }
    int64_t i64(const std::string& k, int64_t def) const {
        const JVal* v = get(k);
        if (!v || v->t != NUM) return def;
        try { return std::stoll(v->s); } catch (...) { return def; }
    }
    bool boolean(const std::string& k, bool def) const {
        const JVal* v = get(k);
        return (v && v->t == BOOL) ? v->b : def;
    }
    static JVal make_str(const std::string& v) { JVal j; j.t = STR; j.s = v; return j; }
    static JVal make_obj() { JVal j; j.t = OBJ; return j; }
};

class JParser {
public:
    explicit JParser(const std::string& s) : s_(s) {}
    bool parse(JVal& out) {
        p_ = 0;
        ws();
        if (!value(out, 0)) return false;
        ws();
        return p_ == s_.size();
    }
    bool parse_prefix(JVal& out) {
        p_ = 0;
        ws();
        return value(out, 0);
    }

private:
    const std::string& s_;
    size_t p_ = 0;

    void ws() { while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) p_++; }

    static void put_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out.push_back((char)cp);
        else if (cp < 0x800) { out.push_back((char)(0xC0 | (cp >> 6))); out.push_back((char)(0x80 | (cp & 0x3F))); }
        else if (cp < 0x10000) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    bool hex4(uint32_t& v) {
        if (p_ + 4 > s_.size()) return false;
        v = 0;
        for (int i = 0; i < 4; i++) {
            char c = s_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        return true;
    }

    bool string(std::string& out) {
        if (p_ >= s_.size() || s_[p_] != '"') return false;
        p_++;
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return true;
            if (c != '\\') { out.push_back(c); continue; }
            if (p_ >= s_.size()) return false;
            char e = s_[p_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 6 <= s_.size() && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                        size_t save = p_;
                        p_ += 2;
                        uint32_t lo;
                        if (hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else p_ = save;
                    }
                    put_utf8(out, cp);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    bool value(JVal& v, int depth) {
        if (depth > 200 || p_ >= s_.size()) return false;
        char c = s_[p_];
        if (c == '{') {
            v.t = JVal::OBJ;
            p_++; ws();
            if (p_ < s_.size() && s_[p_] == '}') { p_++; return true; }
            while (true) {
                ws();
                std::string k;
                if (!string(k)) return false;
                ws();
                if (p_ >= s_.size() || s_[p_] != ':') return false;
                p_++; ws();
                JVal child;
                if (!value(child, depth + 1)) return false;
                v.o.emplace_back(std::move(k), std::move(child));
                ws();
                if (p_ < s_.size() && s_[p_] == ',') { p_++; continue; }
                if (p_ < s_.size() && s_[p_] == '}') { p_++; return true; }
                return false;
            }
        }
        if (c == '[') {
            v.t = JVal::ARR;
            p_++; ws();
            if (p_ < s_.size() && s_[p_] == ']') { p_++; return true; }
            while (true) {
                ws();
                JVal child;
                if (!value(child, depth + 1)) return false;
                v.a.push_back(std::move(child));
                ws();
                if (p_ < s_.size() && s_[p_] == ',') { p_++; continue; }
                if (p_ < s_.size() && s_[p_] == ']') { p_++; return true; }
                return false;
            }
        }
        if (c == '"') { v.t = JVal::STR; return string(v.s); }
        if (s_.compare(p_, 4, "true") == 0) { v.t = JVal::BOOL; v.b = true; p_ += 4; return true; }
        if (s_.compare(p_, 5, "false") == 0) { v.t = JVal::BOOL; v.b = false; p_ += 5; return true; }
        if (s_.compare(p_, 4, "null") == 0) { v.t = JVal::NUL; p_ += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t st = p_;
            p_++;
            while (p_ < s_.size()) {
                char d = s_[p_];
                if ((d >= '0' && d <= '9') || d == '.' || d == 'e' || d == 'E' || d == '+' || d == '-') p_++;
                else break;
            }
            v.t = JVal::NUM;
            v.s = s_.substr(st, p_ - st);
            return true;
        }
        return false;
    }
};

inline void json_escape_into(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) { char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
                else out.push_back((char)c);
        }
    }
    out.push_back('"');
}

inline std::string json_quote(const std::string& s) { std::string o; json_escape_into(o, s); return o; }

inline void json_dump_into(std::string& out, const JVal& v, bool sort_keys) {
    switch (v.t) {
        case JVal::NUL: out += "null"; break;
        case JVal::BOOL: out += v.b ? "true" : "false"; break;
        case JVal::NUM: out += v.s; break;
        case JVal::STR: json_escape_into(out, v.s); break;
        case JVal::ARR:
            out.push_back('[');
            for (size_t i = 0; i < v.a.size(); i++) {
                if (i) out.push_back(',');
                json_dump_into(out, v.a[i], sort_keys);
            }
            out.push_back(']');
            break;
        case JVal::OBJ: {
            std::vector<const std::pair<std::string, JVal>*> items;
            for (const auto& kv : v.o) items.push_back(&kv);
            if (sort_keys) std::stable_sort(items.begin(), items.end(),
                                            [](auto* x, auto* y) { return x->first < y->first; });
            out.push_back('{');
            for (size_t i = 0; i < items.size(); i++) {
                if (i) out.push_back(',');
                json_escape_into(out, items[i]->first);
                out.push_back(':');
                json_dump_into(out, items[i]->second, sort_keys);
            }
            out.push_back('}');
            break;
        }
    }
}

inline std::string json_dump(const JVal& v, bool sort_keys = false) {
    std::string out;
    json_dump_into(out, v, sort_keys);
    return out;
}
