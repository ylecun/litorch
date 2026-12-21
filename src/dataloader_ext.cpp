// src/dataloader_ext.cpp — Zero-GIL Multi-Threaded C++17 Prefetching DataLoader for LiTorch
//
// Build: `make data` -> `build/liblitorch_data.so`
//
// Runs background std::thread worker threads that shuffle, slice, augment (random hflip,
// per-channel normalize, additive Gaussian noise), and transfer mini-batches into a bounded
// prefetch queue completely outside the Scheme interpreter / Python GIL.

#include "litorch_ffi.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace litorch_data {

using namespace litorch;

namespace {

torch::Device parse_dev(const std::string& s) {
    if (s == "cpu" || s.empty()) return torch::Device(torch::kCPU);
    if (s == "cuda") return torch::Device(torch::kCUDA);
    if (s == "xpu") return torch::Device(torch::kXPU);
    if (s == "mps") return torch::Device(torch::kMPS);
    return torch::Device(s);
}

struct BatchPair {
    torch::Tensor x;
    torch::Tensor y;
};

struct PrefetchLoader {
    torch::Tensor X;
    torch::Tensor Y;
    bool has_y = false;
    int64_t N = 0;
    int64_t batch_size = 32;
    bool shuffle = true;
    bool drop_last = false;
    int num_workers = 4;
    size_t prefetch_cap = 8;
    torch::Device target_device{torch::kCPU};

    // Optional C++ augmentations on worker threads
    double hflip_prob = 0.0;
    double noise_std = 0.0;
    bool has_norm = false;
    torch::Tensor norm_mean;
    torch::Tensor norm_std;

    // Epoch state
    std::vector<int64_t> perm;
    int64_t num_batches = 0;
    std::atomic<int64_t> next_batch_idx{0};
    std::atomic<int> active_workers{0};
    std::atomic<bool> stop_flag{false};
    uint64_t epoch_seed = 42;

    std::mutex mtx;
    std::condition_variable cv_not_full;
    std::condition_variable cv_not_empty;
    std::deque<BatchPair> queue;
    std::vector<std::thread> workers;

    void stop_workers() {
        stop_flag.store(true);
        cv_not_full.notify_all();
        cv_not_empty.notify_all();
        for (auto& th : workers) {
            if (th.joinable()) th.join();
        }
        workers.clear();
        std::lock_guard<std::mutex> lk(mtx);
        queue.clear();
    }

    void start_epoch(uint64_t seed) {
        stop_workers();
        epoch_seed = seed;
        perm.resize(static_cast<size_t>(N));
        std::iota(perm.begin(), perm.end(), 0);
        if (shuffle && N > 1) {
            std::mt19937_64 rng(seed);
            std::shuffle(perm.begin(), perm.end(), rng);
        }
        num_batches = drop_last ? (N / batch_size) : ((N + batch_size - 1) / batch_size);
        next_batch_idx.store(0);
        stop_flag.store(false);
        int nw = std::max(1, std::min(num_workers, static_cast<int>(std::max<int64_t>(1, num_batches))));
        active_workers.store(nw);

        for (int w = 0; w < nw; ++w) {
            workers.emplace_back([this, w, seed]() {
                torch::NoGradGuard nograd;
                std::mt19937_64 rng(seed + static_cast<uint64_t>(w) * 1000003ULL + 17ULL);
                std::uniform_real_distribution<double> uni(0.0, 1.0);

                while (!stop_flag.load()) {
                    int64_t b = next_batch_idx.fetch_add(1);
                    if (b >= num_batches) break;

                    int64_t start = b * batch_size;
                    int64_t end = std::min(N, start + batch_size);
                    int64_t len = end - start;
                    if (len <= 0) break;

                    auto idx_t = torch::from_blob(
                        const_cast<int64_t*>(perm.data() + start),
                        {len}, torch::kInt64).clone();

                    torch::Tensor bx = X.index_select(0, idx_t);
                    torch::Tensor by = has_y ? Y.index_select(0, idx_t) : torch::Tensor();

                    // Optional C++ worker augmentations (zero GIL!)
                    if (hflip_prob > 0.0 && bx.dim() == 4) {
                        if (uni(rng) < hflip_prob) {
                            bx = bx.flip({3});
                        }
                    }
                    if (has_norm) {
                        bx = (bx.to(torch::kFloat32) - norm_mean) / norm_std;
                    }
                    if (noise_std > 0.0) {
                        bx = bx + torch::randn_like(bx) * static_cast<float>(noise_std);
                    }
                    if (target_device.type() != torch::kCPU) {
                        bx = bx.to(target_device);
                        if (has_y) by = by.to(target_device);
                    }

                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_not_full.wait(lk, [&]() {
                            return stop_flag.load() || queue.size() < prefetch_cap;
                        });
                        if (stop_flag.load()) break;
                        queue.push_back(BatchPair{std::move(bx), std::move(by)});
                    }
                    cv_not_empty.notify_one();
                }

                if (active_workers.fetch_sub(1) == 1) {
                    cv_not_empty.notify_all();
                }
            });
        }
    }

    bool next_batch(BatchPair& out) {
        std::unique_lock<std::mutex> lk(mtx);
        cv_not_empty.wait(lk, [&]() {
            return stop_flag.load() || !queue.empty() || active_workers.load() == 0;
        });
        if (queue.empty()) return false;
        out = std::move(queue.front());
        queue.pop_front();
        lk.unlock();
        cv_not_full.notify_one();
        return true;
    }

    ~PrefetchLoader() { stop_workers(); }
};

PrefetchLoader* unwrap_loader(const Val& v, const char* ctx) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "PrefetchLoader") {
        throw LispError(std::string(ctx) + ": expected PrefetchLoader handle");
    }
    return static_cast<PrefetchLoader*>(v.as_pointer()->ptr());
}

}  // namespace

}  // namespace litorch_data

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    using namespace litorch;
    using namespace litorch_data;

    auto def = [&](const char* name, BuiltinFn fn) {
        litorch::ffi::register_raw(env, name, std::move(fn));
    };

    // (data-loader-new X Y-or-#f batch-size shuffle? num-workers prefetch drop-last? device hflip-prob noise-std mean-or-#f std-or-#f seed)
    def("data-loader-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 3 || !args[0].is_tensor()) {
            throw LispError("data-loader-new: expects (X Y-or-#f batch-size ...)");
        }
        auto* ld = new PrefetchLoader();
        ld->X = args[0].as_tensor()->tensor().detach().cpu().contiguous();
        if (args[1].is_tensor()) {
            ld->Y = args[1].as_tensor()->tensor().detach().cpu().contiguous();
            ld->has_y = true;
        }
        ld->N = ld->X.size(0);
        ld->batch_size   = std::max<int64_t>(1, args[2].as_int());
        ld->shuffle      = (args.size() >= 4) ? args[3].is_truthy() : true;
        ld->num_workers  = (args.size() >= 5) ? std::max(1, static_cast<int>(args[4].as_int())) : 4;
        ld->prefetch_cap = (args.size() >= 6) ? static_cast<size_t>(std::max<int64_t>(1, args[5].as_int())) : 8;
        ld->drop_last    = (args.size() >= 7) ? args[6].is_truthy() : false;
        if (args.size() >= 8 && (args[7].is_symbol() || args[7].is_string())) {
            ld->target_device = parse_dev(args[7].to_display());
        }
        if (args.size() >= 9)  ld->hflip_prob = args[8].as_number();
        if (args.size() >= 10) ld->noise_std  = args[9].as_number();
        if (args.size() >= 12 && args[10].is_tensor() && args[11].is_tensor()) {
            ld->norm_mean = args[10].as_tensor()->tensor().detach().cpu().to(torch::kFloat32);
            ld->norm_std  = args[11].as_tensor()->tensor().detach().cpu().to(torch::kFloat32);
            ld->has_norm = true;
        }
        uint64_t seed = (args.size() >= 13) ? static_cast<uint64_t>(args[12].as_int()) : 42ULL;
        ld->start_epoch(seed);
        return Val::adopt(new PointerObj(ld, "PrefetchLoader", [](void* p) {
            delete static_cast<PrefetchLoader*>(p);
        }));
    });

    def("data-loader-next", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ld = unwrap_loader(args.at(0), "data-loader-next");
        BatchPair bp;
        if (!ld->next_batch(bp)) return Val::nil();
        if (ld->has_y) {
            return vec_to_list({make_tensor(std::move(bp.x)), make_tensor(std::move(bp.y))});
        }
        return vec_to_list({make_tensor(std::move(bp.x))});
    });

    def("data-loader-reset!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ld = unwrap_loader(args.at(0), "data-loader-reset!");
        uint64_t seed = (args.size() >= 2) ? static_cast<uint64_t>(args[1].as_int()) : (ld->epoch_seed + 1);
        ld->start_epoch(seed);
        return Val::make_int(ld->num_batches);
    });

    def("data-loader-num-batches", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_loader(args.at(0), "data-loader-num-batches")->num_batches);
    });

    def("data-loader-close!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_loader(args.at(0), "data-loader-close!")->stop_workers();
        return Val::make_void();
    });
}
