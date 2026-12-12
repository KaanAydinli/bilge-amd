#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

enum GGMLType : uint32_t {
    GGML_TYPE_F32    = 0,
    GGML_TYPE_F16    = 1,
    GGML_TYPE_Q4_0   = 2,
    GGML_TYPE_Q4_1   = 3,
    GGML_TYPE_Q5_0   = 6,
    GGML_TYPE_Q5_1   = 7,
    GGML_TYPE_Q8_0   = 8,
    GGML_TYPE_Q8_1   = 9,
    GGML_TYPE_Q2_K   = 10,
    GGML_TYPE_Q3_K   = 11,
    GGML_TYPE_Q4_K   = 12,
    GGML_TYPE_Q5_K   = 13,
    GGML_TYPE_Q6_K   = 14,
    GGML_TYPE_Q8_K   = 15,
    GGML_TYPE_IQ4_NL = 20,
    GGML_TYPE_IQ4_XS = 23,
    GGML_TYPE_BF16   = 30,
};

inline const char* ggml_type_name(GGMLType t) {
    switch (t) {
        case GGML_TYPE_F32:    return "F32";
        case GGML_TYPE_F16:    return "F16";
        case GGML_TYPE_BF16:   return "BF16";
        case GGML_TYPE_Q4_0:   return "Q4_0";
        case GGML_TYPE_Q8_0:   return "Q8_0";
        case GGML_TYPE_Q4_K:   return "Q4_K";
        case GGML_TYPE_Q5_K:   return "Q5_K";
        case GGML_TYPE_Q6_K:   return "Q6_K";
        case GGML_TYPE_IQ4_NL: return "IQ4_NL";
        case GGML_TYPE_IQ4_XS: return "IQ4_XS";
        default:               return "OTHER";
    }
}

#pragma pack(push, 1)
struct block_q4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");

struct block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

struct block_iq4_nl {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl must be 18 bytes");

struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 bytes");

struct block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");
#pragma pack(pop)

struct GGUFTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1}; // GGUF order: dims[0]=cols(inner), dims[1]=rows(outer)
    GGMLType type = GGML_TYPE_F32;
    uint64_t offset = 0;
    const uint8_t* data = nullptr;

    size_t n_elements() const {
        return (size_t)dims[0] * dims[1] * dims[2] * dims[3];
    }
    size_t n_bytes() const {
        size_t n = n_elements();
        switch (type) {
            case GGML_TYPE_F32:    return n * 4;
            case GGML_TYPE_F16:    return n * 2;
            case GGML_TYPE_BF16:   return n * 2;
            case GGML_TYPE_Q4_0:   return (n / 32) * sizeof(block_q4_0);
            case GGML_TYPE_Q8_0:   return (n / 32) * sizeof(block_q8_0);
            case GGML_TYPE_IQ4_NL: return (n / 32) * sizeof(block_iq4_nl);
            case GGML_TYPE_Q4_K:   return (n / 256) * sizeof(block_q4_K);
            case GGML_TYPE_Q5_K:   return (n / 256) * sizeof(block_q5_K);
            case GGML_TYPE_Q6_K:   return (n / 256) * sizeof(block_q6_K);
            default: throw std::runtime_error("Unsupported GGMLType in n_bytes: " + std::to_string((int)type));
        }
    }
};

struct GGUFFile {
    int fd = -1;
    uint8_t* map_base = nullptr;
    size_t file_size = 0;
    size_t data_offset = 0;

    std::unordered_map<std::string, GGUFTensorInfo> tensors;
    std::unordered_map<std::string, int64_t> kv_int;
    std::unordered_map<std::string, double>  kv_float;
    std::unordered_map<std::string, std::string> kv_str;

    std::vector<std::string> vocab_tokens;
    std::vector<int32_t> vocab_token_types;
    std::vector<std::string> bpe_merges;
    int32_t bos_token_id = 0;
    int32_t eos_token_id = 1;
    int32_t pad_token_id = 2;
    bool add_bos_token = false;

    GGUFFile() = default;
    ~GGUFFile() {
        if (map_base && map_base != MAP_FAILED) munmap(map_base, file_size);
        if (fd >= 0) close(fd);
    }
    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    void open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open GGUF: " + path);
        struct stat st;
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed");
        file_size = (size_t)st.st_size;
        map_base = (uint8_t*)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map_base == MAP_FAILED) throw std::runtime_error("mmap failed");
        madvise(map_base, file_size, MADV_HUGEPAGE);

        const uint8_t* p = map_base;
        auto read_u8  = [&]() -> uint8_t  { return *p++; };
        auto read_i8  = [&]() -> int8_t   { return (int8_t)*p++; };
        auto read_u16 = [&]() -> uint16_t { uint16_t v; memcpy(&v, p, 2); p += 2; return v; };
        auto read_i16 = [&]() -> int16_t  { int16_t  v; memcpy(&v, p, 2); p += 2; return v; };
        auto read_u32 = [&]() -> uint32_t { uint32_t v; memcpy(&v, p, 4); p += 4; return v; };
        auto read_i32 = [&]() -> int32_t  { int32_t  v; memcpy(&v, p, 4); p += 4; return v; };
        auto read_f32 = [&]() -> float    { float    v; memcpy(&v, p, 4); p += 4; return v; };
        auto read_u64 = [&]() -> uint64_t { uint64_t v; memcpy(&v, p, 8); p += 8; return v; };
        auto read_i64 = [&]() -> int64_t  { int64_t  v; memcpy(&v, p, 8); p += 8; return v; };
        auto read_f64 = [&]() -> double   { double   v; memcpy(&v, p, 8); p += 8; return v; };
        auto read_str = [&]() -> std::string {
            uint64_t len = read_u64();
            std::string s((const char*)p, len);
            p += len;
            return s;
        };

        auto skip_val = [&](auto& self, uint32_t vt) -> void {
            switch (vt) {
                case 0: case 1: case 7: p += 1; break;
                case 2: case 3: p += 2; break;
                case 4: case 5: case 6: p += 4; break;
                case 10: case 11: case 12: p += 8; break;
                case 8: { uint64_t len = read_u64(); p += len; break; }
                case 9: {
                    uint32_t at = read_u32();
                    uint64_t al = read_u64();
                    size_t esz = 0;
                    if (at == 0 || at == 1 || at == 7) esz = 1;
                    else if (at == 2 || at == 3) esz = 2;
                    else if (at == 4 || at == 5 || at == 6) esz = 4;
                    else if (at == 10 || at == 11 || at == 12) esz = 8;
                    if (esz) p += al * esz;
                    else { for (uint64_t i = 0; i < al; i++) self(self, at); }
                    break;
                }
                default: throw std::runtime_error("Unknown GGUF val type: " + std::to_string(vt));
            }
        };

        if (file_size < 24 || memcmp(p, "GGUF", 4) != 0) throw std::runtime_error("Not a GGUF file");
        p += 4;
        uint32_t version = read_u32();
        if (version < 2 || version > 3) throw std::runtime_error("Unsupported GGUF version");
        uint64_t n_tensors = read_u64();
        uint64_t n_kv = read_u64();
        uint64_t alignment = 32;

        for (uint64_t i = 0; i < n_kv; i++) {
            std::string key = read_str();
            uint32_t vt = read_u32();
            if (key == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t at = read_u32(); (void)at;
                uint64_t al = read_u64();
                vocab_tokens.resize(al);
                for (uint64_t j = 0; j < al; j++) vocab_tokens[j] = read_str();
            } else if (key == "tokenizer.ggml.token_type" && vt == 9) {
                uint32_t at = read_u32(); (void)at;
                uint64_t al = read_u64();
                vocab_token_types.resize(al);
                memcpy(vocab_token_types.data(), p, al * 4);
                p += al * 4;
            } else if (key == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t at = read_u32(); (void)at;
                uint64_t al = read_u64();
                bpe_merges.resize(al);
                for (uint64_t j = 0; j < al; j++) bpe_merges[j] = read_str();
            } else if (vt == 0) { kv_int[key] = read_u8(); }
            else if (vt == 1) { kv_int[key] = read_i8(); }
            else if (vt == 2) { kv_int[key] = read_u16(); }
            else if (vt == 3) { kv_int[key] = read_i16(); }
            else if (vt == 4) { uint32_t v = read_u32(); kv_int[key] = v; if (key == "general.alignment") alignment = v; }
            else if (vt == 5) { kv_int[key] = read_i32(); }
            else if (vt == 6) { kv_float[key] = read_f32(); }
            else if (vt == 7) { kv_int[key] = read_u8(); }
            else if (vt == 8) { kv_str[key] = read_str(); }
            else if (vt == 10) { kv_int[key] = (int64_t)read_u64(); }
            else if (vt == 11) { kv_int[key] = read_i64(); }
            else if (vt == 12) { kv_float[key] = read_f64(); }
            else {
                skip_val(skip_val, vt);
            }
        }

        if (auto it = kv_int.find("tokenizer.ggml.bos_token_id"); it != kv_int.end()) bos_token_id = (int32_t)it->second;
        if (auto it = kv_int.find("tokenizer.ggml.eos_token_id"); it != kv_int.end()) eos_token_id = (int32_t)it->second;
        if (auto it = kv_int.find("tokenizer.ggml.padding_token_id"); it != kv_int.end()) pad_token_id = (int32_t)it->second;
        if (auto it = kv_int.find("tokenizer.ggml.add_bos_token"); it != kv_int.end()) add_bos_token = (it->second != 0);

        std::vector<GGUFTensorInfo> list;
        list.reserve(n_tensors);
        for (uint64_t i = 0; i < n_tensors; i++) {
            GGUFTensorInfo ti;
            ti.name = read_str();
            ti.n_dims = read_u32();
            for (uint32_t d = 0; d < ti.n_dims; d++) ti.dims[d] = read_u64();
            ti.type = (GGMLType)read_u32();
            ti.offset = read_u64();
            list.push_back(std::move(ti));
        }

        size_t pos = (size_t)(p - map_base);
        data_offset = (pos + alignment - 1) & ~(alignment - 1);
        for (auto& ti : list) {
            ti.data = map_base + data_offset + ti.offset;
            tensors[ti.name] = ti;
        }
    }

    int64_t get_int(const std::string& key, int64_t def) const {
        auto it = kv_int.find(key);
        return (it != kv_int.end()) ? it->second : def;
    }
    double get_float(const std::string& key, double def) const {
        auto it = kv_float.find(key);
        if (it != kv_float.end()) return it->second;
        auto it2 = kv_int.find(key);
        if (it2 != kv_int.end()) return (double)it2->second;
        return def;
    }
    std::string get_str(const std::string& key, const std::string& def = "") const {
        auto it = kv_str.find(key);
        return (it != kv_str.end()) ? it->second : def;
    }

    const GGUFTensorInfo& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing GGUF tensor: " + name);
        return it->second;
    }
    const GGUFTensorInfo* try_get(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }
};
