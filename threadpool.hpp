#pragma once
#include <atomic>
#include <thread>
#include <vector>
#include <functional>
#include <fstream>
#include <string>
#include <set>
#include <algorithm>
#include <sched.h>
#include <immintrin.h>

// Low-latency spin-barrier thread pool with atomic dynamic work-stealing.
// Pins workers to physical cores first (critical on heterogeneous Zen 5 / Zen 5c topologies
// like AMD Ryzen AI 9 HX 370 where 4x Zen 5 @ 5.16 GHz + 8x Zen 5c @ 3.29 GHz run together).
class ThreadPool {
public:
    using TaskFn = void(*)(void* ctx, int tid, int nthreads);

    // Discover physical CPU IDs first, followed by SMT siblings, via Linux sysfs.
    static std::vector<int> detect_cpus(int requested_threads = 0) {
        int hw = (int)std::thread::hardware_concurrency();
        if (hw <= 0) hw = 4;

        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        bool have_mask = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);

        std::vector<int> physical;
        std::vector<int> siblings;
        std::set<int> seen;

        for (int c = 0; c < 512; c++) {
            if (have_mask && !CPU_ISSET(c, &allowed)) continue;
            if (seen.count(c)) continue;
            std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list";
            std::ifstream f(path);
            if (!f.is_open()) continue;
            std::string s;
            std::getline(f, s);
            std::vector<int> group;
            size_t pos = 0;
            while (pos < s.size()) {
                size_t comma = s.find(',', pos);
                std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                size_t dash = tok.find('-');
                try {
                    if (dash == std::string::npos) {
                        group.push_back(std::stoi(tok));
                    } else {
                        int a = std::stoi(tok.substr(0, dash));
                        int b = std::stoi(tok.substr(dash + 1));
                        for (int x = a; x <= b; x++) group.push_back(x);
                    }
                } catch (...) {}
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            bool first = true;
            for (int id : group) {
                if (have_mask && !CPU_ISSET(id, &allowed)) continue;
                if (seen.insert(id).second) {
                    if (first) { physical.push_back(id); first = false; }
                    else siblings.push_back(id);
                }
            }
        }

        if (physical.empty()) {
            for (int c = 0; c < hw; c++) {
                if (!have_mask || CPU_ISSET(c, &allowed)) physical.push_back(c);
            }
        }
        if (physical.empty()) physical.push_back(0);

        int target = requested_threads > 0 ? requested_threads : (int)physical.size();
        std::vector<int> order = physical;
        order.insert(order.end(), siblings.begin(), siblings.end());

        std::vector<int> out;
        out.reserve(target);
        for (int i = 0; i < target; i++) {
            out.push_back(order[i % order.size()]);
        }
        return out;
    }

    explicit ThreadPool(std::vector<int> cpus = detect_cpus(0))
        : cpus_(std::move(cpus)), nthreads_((int)cpus_.size()) {
        pin_current(cpus_[0]);
        workers_.reserve(nthreads_ - 1);
        for (int t = 1; t < nthreads_; t++) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
        while (online_.load(std::memory_order_acquire) < nthreads_ - 1) {
            _mm_pause();
        }
    }

    ~ThreadPool() {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    int nthreads() const { return nthreads_; }

    void run(TaskFn fn, void* ctx) {
        if (nthreads_ == 1) {
            fn(ctx, 0, 1);
            return;
        }
        fn_ = fn;
        ctx_ = ctx;
        done_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);

        fn(ctx, 0, nthreads_);

        while (done_.load(std::memory_order_acquire) < nthreads_ - 1) {
            _mm_pause();
        }
    }

    template <typename F>
    void parallel(F&& f) {
        auto thunk = [](void* p, int tid, int nt) {
            (*static_cast<F*>(p))(tid, nt);
        };
        run(thunk, &f);
    }

    // Dynamic work-stealing over [0, total) in chunks of `grain`.
    template <typename F>
    void parallel_for_ws(int total, int grain, F&& f) {
        if (total <= 0) return;
        if (total <= grain || nthreads_ == 1) {
            f(0, total, 0);
            return;
        }
        struct Ctx {
            alignas(64) std::atomic<int> cursor{0};
            int total;
            int grain;
            F* fn;
        } ctx{{0}, total, grain, &f};

        auto thunk = [](void* p, int tid, int /*nt*/) {
            auto* c = static_cast<Ctx*>(p);
            while (true) {
                int i0 = c->cursor.fetch_add(c->grain, std::memory_order_relaxed);
                if (i0 >= c->total) break;
                int i1 = i0 + c->grain;
                if (i1 > c->total) i1 = c->total;
                (*c->fn)(i0, i1, tid);
            }
        };
        run(thunk, &ctx);
    }

    // Guided self-scheduling work-stealing over [0, total):
    // Big chunks (max_grain) early for contiguous DRAM prefetch & low atomic overhead,
    // shrinking smoothly to min_grain at the tail to eliminate heterogeneous Zen 5 / Zen 5c stalls!
    template <typename F>
    void parallel_for_guided(int total, int min_grain, int max_grain, F&& f) {
        if (total <= 0) return;
        if (total <= min_grain || nthreads_ == 1) {
            f(0, total, 0);
            return;
        }
        struct Ctx {
            alignas(64) std::atomic<int> cursor{0};
            int total;
            int min_grain;
            int max_grain;
            int denom;
            F* fn;
        } ctx{{0}, total, min_grain, max_grain, std::max(1, 2 * nthreads_), &f};

        auto thunk = [](void* p, int tid, int /*nt*/) {
            auto* c = static_cast<Ctx*>(p);
            int cur = c->cursor.load(std::memory_order_relaxed);
            while (cur < c->total) {
                int rem = c->total - cur;
                int chunk = rem / c->denom;
                if (chunk < c->min_grain) chunk = c->min_grain;
                else if (chunk > c->max_grain) chunk = c->max_grain;
                int next = cur + chunk;
                if (next > c->total) next = c->total;
                if (c->cursor.compare_exchange_weak(cur, next, std::memory_order_relaxed, std::memory_order_relaxed)) {
                    (*c->fn)(cur, next, tid);
                    cur = c->cursor.load(std::memory_order_relaxed);
                }
            }
        };
        run(thunk, &ctx);
    }

private:
    static void pin_current(int cpu) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        sched_setaffinity(0, sizeof(set), &set);
    }

    void worker_loop(int tid) {
        pin_current(cpus_[tid]);
        online_.fetch_add(1, std::memory_order_release);
        uint64_t my_gen = 0;
        while (true) {
            uint64_t g;
            int spins = 0;
            while ((g = gen_.load(std::memory_order_acquire)) == my_gen) {
                if (++spins < 80000) {
                    _mm_pause();
                } else {
                    std::this_thread::yield();
                }
            }
            my_gen = g;
            if (stop_.load(std::memory_order_acquire)) break;
            fn_(ctx_, tid, nthreads_);
            done_.fetch_add(1, std::memory_order_release);
        }
    }

    std::vector<int> cpus_;
    int nthreads_;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> done_{0};
    alignas(64) std::atomic<int> online_{0};
    alignas(64) std::atomic<bool> stop_{false};
    TaskFn fn_ = nullptr;
    void* ctx_ = nullptr;
};
