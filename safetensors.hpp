#pragma once
#include "json.hpp"
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

// Native Hugging Face Safetensors reader (single model.safetensors or sharded via index.json).
struct STTensorInfo {
    std::string name;
    std::string dtype; // "BF16", "F16", "F32"
    std::vector<int64_t> shape; // PyTorch order: [rows, cols] for 2D weights
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
};

struct MappedFile {
    int fd = -1;
    uint8_t* base = nullptr;
    size_t size = 0;

    MappedFile() = default;
    ~MappedFile() { close_map(); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept : fd(o.fd), base(o.base), size(o.size) {
        o.fd = -1; o.base = nullptr; o.size = 0;
    }
    void close_map() {
        if (base && base != MAP_FAILED) munmap(base, size);
        if (fd >= 0) ::close(fd);
        fd = -1; base = nullptr; size = 0;
    }
    void open(const std::string& path) {
        close_map();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open safetensors: " + path);
        struct stat st;
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        size = (size_t)st.st_size;
        base = (uint8_t*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        madvise(base, size, MADV_HUGEPAGE);
    }
};

struct SafetensorsDir {
    std::string dir_path;
    JVal config;
    std::vector<MappedFile> shards;
    std::unordered_map<std::string, STTensorInfo> tensors;
    size_t total_bytes = 0;

    static std::string read_text_file(const std::string& p) {
        std::ifstream f(p);
        if (!f.is_open()) throw std::runtime_error("Cannot open file: " + p);
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    }

    static bool file_exists(const std::string& p) {
        struct stat st;
        return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
    }

    static bool is_dir(const std::string& p) {
        struct stat st;
        return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
    }

    void load_shard(const std::string& path) {
        shards.emplace_back();
        MappedFile& mf = shards.back();
        mf.open(path);
        total_bytes += mf.size;
        if (mf.size < 8) throw std::runtime_error("Invalid safetensors file: " + path);
        uint64_t hdr_len = 0;
        memcpy(&hdr_len, mf.base, 8);
        if (8 + hdr_len > mf.size) throw std::runtime_error("Corrupt safetensors header: " + path);
        std::string hdr_str((const char*)(mf.base + 8), (size_t)hdr_len);
        JVal hdr;
        JParser parser(hdr_str);
        if (!parser.parse(hdr) || !hdr.is_obj()) {
            throw std::runtime_error("Failed to parse safetensors header JSON: " + path);
        }
        const uint8_t* data_base = mf.base + 8 + hdr_len;
        for (const auto& [k, v] : hdr.o) {
            if (k == "__metadata__" || !v.is_obj()) continue;
            STTensorInfo ti;
            ti.name = k;
            ti.dtype = v.str("dtype");
            if (const JVal* sh = v.get("shape"); sh && sh->is_arr()) {
                for (const auto& d : sh->a) ti.shape.push_back(std::stoll(d.s));
            }
            if (const JVal* offs = v.get("data_offsets"); offs && offs->is_arr() && offs->a.size() == 2) {
                size_t s0 = (size_t)std::stoull(offs->a[0].s);
                size_t s1 = (size_t)std::stoull(offs->a[1].s);
                ti.data = data_base + s0;
                ti.nbytes = s1 - s0;
            }
            tensors[ti.name] = std::move(ti);
        }
    }

    void open(const std::string& path) {
        dir_path = path;
        while (dir_path.size() > 1 && dir_path.back() == '/') dir_path.pop_back();
        std::string cfg_str = read_text_file(dir_path + "/config.json");
        JParser cp(cfg_str);
        if (!cp.parse(config) || !config.is_obj()) {
            throw std::runtime_error("Failed to parse config.json in " + dir_path);
        }

        std::string single = dir_path + "/model.safetensors";
        std::string idx_path = dir_path + "/model.safetensors.index.json";
        if (file_exists(single)) {
            load_shard(single);
        } else if (file_exists(idx_path)) {
            JVal idx;
            std::string idx_str = read_text_file(idx_path);
            JParser ip(idx_str);
            if (!ip.parse(idx) || !idx.is_obj()) throw std::runtime_error("Bad index.json");
            const JVal* wm = idx.get("weight_map");
            if (!wm || !wm->is_obj()) throw std::runtime_error("Missing weight_map");
            std::vector<std::string> files;
            for (const auto& kv : wm->o) {
                if (kv.second.is_str()) {
                    if (std::find(files.begin(), files.end(), kv.second.s) == files.end())
                        files.push_back(kv.second.s);
                }
            }
            for (const auto& f : files) load_shard(dir_path + "/" + f);
        } else {
            throw std::runtime_error("No model.safetensors or model.safetensors.index.json found in " + dir_path);
        }
    }

    const STTensorInfo& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing safetensors tensor: " + name);
        return it->second;
    }
    const STTensorInfo* try_get(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }
};
