// src/faiss_ext.cpp — Meta FAISS 1.14+ Native C++17 Extension for LiTorch
//
// Exposes Meta's FAISS vector similarity search & clustering library directly to
// LiTorch with zero-friction PyTorch Tensor (float32 / int64) I/O and memory-safe
// reference-counted handles:
//   - Universal `faiss-index-factory` ("Flat", "IVF100,Flat", "IVF256,PQ16",
//     "HNSW32", "OPQ16_64,IVF100,PQ16", "IDMap2,HNSW32", "PCA32,Flat", ...)
//   - Direct constructors: FlatL2, FlatIP, IVFFlat, IVFPQ, HNSW, IDMap2
//   - train!, add!, add-with-ids!, remove-ids!, search, range-search,
//     reconstruct, reconstruct-n, reset!, set-param! (ParameterSpace)
//   - On-disk persistence: write_index / read_index
//   - Fast SIMD/OpenMP K-Means clustering (`faiss-kmeans`)
//   - Stateless exact k-NN (`faiss-knn`), pairwise distances (`faiss-pairwise-distances`),
//     in-place L2 normalization (`faiss-normalize-l2!`), and OpenMP thread control.
//
// Build:       `make faiss` -> `build/liblitorch_faiss.so`
// Install SDK: `./scripts/setup_faiss.sh`

#include "litorch_ffi.hpp"

#include <faiss/AutoTune.h>
#include <faiss/Clustering.h>
#include <faiss/Index.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexIDMap.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/MetricType.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissException.h>
#include <faiss/index_factory.h>
#include <faiss/index_io.h>
#include <faiss/utils/distances.h>

#include <omp.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace litorch_faiss {

using namespace litorch;

namespace {

// ==================== Helpers ====================

std::string sym_or_str(const Val& v, const char* ctx) {
    if (v.is_symbol()) return v.as_symbol()->name();
    if (v.is_string()) return v.as_string()->value();
    throw LispError(std::string(ctx) + ": expected symbol or string");
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

Val make_list(const std::vector<Val>& items) {
    Val res = Val::nil();
    for (auto it = items.rbegin(); it != items.rend(); ++it) {
        res = make_cons(*it, res);
    }
    return res;
}

faiss::MetricType parse_metric(const Val& v, const char* ctx) {
    std::string s = to_lower(sym_or_str(v, ctx));
    if (s == "l2" || s == "euclidean") return faiss::METRIC_L2;
    if (s == "ip" || s == "inner-product" || s == "dot" || s == "cosine") {
        return faiss::METRIC_INNER_PRODUCT;
    }
    if (s == "l1" || s == "manhattan") return faiss::METRIC_L1;
    if (s == "linf" || s == "chebyshev") return faiss::METRIC_Linf;
    if (s == "canberra") return faiss::METRIC_Canberra;
    if (s == "bray-curtis") return faiss::METRIC_BrayCurtis;
    if (s == "jensen-shannon") return faiss::METRIC_JensenShannon;
    throw LispError(std::string(ctx) + ": unknown FAISS metric '" + s + "'");
}

std::string metric_name(faiss::MetricType m) {
    switch (m) {
        case faiss::METRIC_INNER_PRODUCT: return "ip";
        case faiss::METRIC_L2:            return "l2";
        case faiss::METRIC_L1:            return "l1";
        case faiss::METRIC_Linf:          return "linf";
        case faiss::METRIC_Canberra:      return "canberra";
        case faiss::METRIC_BrayCurtis:    return "bray-curtis";
        case faiss::METRIC_JensenShannon: return "jensen-shannon";
        default:                          return "other";
    }
}

// Ensure input tensor is contiguous CPU float32 of shape [N, D] (or promotes 1D [D] -> [1, D]).
torch::Tensor expect_f32_2d(const Val& v, int64_t expected_d, const char* ctx, bool* was_1d = nullptr) {
    if (!v.is_tensor()) throw LispError(std::string(ctx) + ": expected Tensor");
    torch::Tensor t = v.as_tensor()->tensor().detach().to(torch::kCPU, torch::kFloat32);
    bool is1d = false;
    if (t.dim() == 1) {
        t = t.unsqueeze(0);
        is1d = true;
    } else if (t.dim() != 2) {
        throw LispError(std::string(ctx) + ": expected 1D [D] or 2D [N, D] tensor, got " +
                        std::to_string(t.dim()) + "D");
    }
    if (expected_d > 0 && t.size(1) != expected_d) {
        throw LispError(std::string(ctx) + ": expected feature dim " + std::to_string(expected_d) +
                        ", got " + std::to_string(t.size(1)));
    }
    if (was_1d) *was_1d = is1d;
    return t.contiguous();
}

torch::Tensor expect_i64_1d(const Val& v, const char* ctx) {
    if (!v.is_tensor()) throw LispError(std::string(ctx) + ": expected int64 Tensor");
    torch::Tensor t = v.as_tensor()->tensor().detach().to(torch::kCPU, torch::kInt64).reshape({-1}).contiguous();
    return t;
}

// ==================== Managed FAISS Index Handle ====================

struct FaissIndexHolder {
    std::unique_ptr<faiss::Index> index;
    // Keeps inner index alive when wrapped in IndexIDMap2 without transferring ownership
    std::shared_ptr<FaissIndexHolder> keep_alive;

    explicit FaissIndexHolder(faiss::Index* idx, std::shared_ptr<FaissIndexHolder> dep = nullptr)
        : index(idx), keep_alive(std::move(dep)) {}
};

struct FaissIndexBox {
    std::shared_ptr<FaissIndexHolder> ptr;
};

Val wrap_index(faiss::Index* idx, std::shared_ptr<FaissIndexHolder> dep = nullptr) {
    auto* box = new FaissIndexBox{std::make_shared<FaissIndexHolder>(idx, std::move(dep))};
    return Val::adopt(new PointerObj(box, "faissIndex", [](void* p) {
        delete static_cast<FaissIndexBox*>(p);
    }));
}

std::shared_ptr<FaissIndexHolder> unwrap_index(const Val& v, const char* ctx) {
    if (!v.is_pointer()) throw LispError(std::string(ctx) + ": expected faissIndex handle");
    auto* p = v.as_pointer();
    if (p->tag() != "faissIndex" || !p->ptr()) {
        throw LispError(std::string(ctx) + ": invalid faissIndex handle");
    }
    auto h = static_cast<FaissIndexBox*>(p->ptr())->ptr;
    if (!h || !h->index) throw LispError(std::string(ctx) + ": null faissIndex");
    return h;
}

template <typename Fn>
Val guard_faiss(const char* ctx, Fn&& fn) {
    try {
        return fn();
    } catch (const faiss::FaissException& e) {
        throw LispError(std::string(ctx) + ": FAISS error: " + e.what());
    } catch (const std::exception& e) {
        throw LispError(std::string(ctx) + ": " + e.what());
    }
}

}  // namespace

}  // namespace litorch_faiss

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    using namespace litorch;
    using namespace litorch_faiss;

    auto def = [&](const char* name, BuiltinFn fn) {
        litorch::ffi::register_raw(env, name, std::move(fn));
    };

    // ==================== 1. Version & Threading ====================

    def("faiss-version", [](const std::vector<Val>&, EnvObj*) -> Val {
        return make_string(std::to_string(FAISS_VERSION_MAJOR) + "." +
                           std::to_string(FAISS_VERSION_MINOR) + "." +
                           std::to_string(FAISS_VERSION_PATCH));
    });

    def("faiss-num-threads", [](const std::vector<Val>&, EnvObj*) -> Val {
        return Val::make_int(omp_get_max_threads());
    });

    def("faiss-set-num-threads!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        int n = std::max(1, static_cast<int>(args.at(0).as_number()));
        omp_set_num_threads(n);
        return Val::make_void();
    });

    // ==================== 2. Index Constructors & Factory ====================

    // (faiss-index-factory dim description [metric='l2])
    def("faiss-index-factory", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-factory", [&]() {
            int d = static_cast<int>(args.at(0).as_number());
            std::string desc = args.at(1).as_string()->value();
            faiss::MetricType metric = (args.size() >= 3)
                ? parse_metric(args[2], "faiss-index-factory")
                : faiss::METRIC_L2;
            faiss::Index* idx = faiss::index_factory(d, desc.c_str(), metric);
            return wrap_index(idx);
        });
    });

    def("faiss-index-flat-l2", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-flat-l2", [&]() {
            int d = static_cast<int>(args.at(0).as_number());
            return wrap_index(new faiss::IndexFlatL2(d));
        });
    });

    def("faiss-index-flat-ip", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-flat-ip", [&]() {
            int d = static_cast<int>(args.at(0).as_number());
            return wrap_index(new faiss::IndexFlatIP(d));
        });
    });

    // (faiss-index-ivf-flat dim nlist [metric='l2])
    def("faiss-index-ivf-flat", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-ivf-flat", [&]() {
            int d = static_cast<int>(args.at(0).as_number());
            size_t nlist = static_cast<size_t>(args.at(1).as_number());
            faiss::MetricType metric = (args.size() >= 3)
                ? parse_metric(args[2], "faiss-index-ivf-flat")
                : faiss::METRIC_L2;
            faiss::IndexFlat* quantizer = (metric == faiss::METRIC_INNER_PRODUCT)
                ? static_cast<faiss::IndexFlat*>(new faiss::IndexFlatIP(d))
                : static_cast<faiss::IndexFlat*>(new faiss::IndexFlatL2(d));
            auto* idx = new faiss::IndexIVFFlat(quantizer, d, nlist, metric);
            idx->own_fields = true;
            return wrap_index(idx);
        });
    });

    // (faiss-index-ivf-pq dim nlist m [nbits=8] [metric='l2])
    def("faiss-index-ivf-pq", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-ivf-pq", [&]() {
            int d = static_cast<int>(args.at(0).as_number());
            size_t nlist = static_cast<size_t>(args.at(1).as_number());
            size_t m = static_cast<size_t>(args.at(2).as_number());
            size_t nbits = (args.size() >= 4) ? static_cast<size_t>(args[3].as_number()) : 8;
            faiss::MetricType metric = (args.size() >= 5)
                ? parse_metric(args[4], "faiss-index-ivf-pq")
                : faiss::METRIC_L2;
            faiss::IndexFlat* quantizer = (metric == faiss::METRIC_INNER_PRODUCT)
                ? static_cast<faiss::IndexFlat*>(new faiss::IndexFlatIP(d))
                : static_cast<faiss::IndexFlat*>(new faiss::IndexFlatL2(d));
            auto* idx = new faiss::IndexIVFPQ(quantizer, d, nlist, m, nbits, metric);
            idx->own_fields = true;
            return wrap_index(idx);
        });
    });

    // (faiss-index-hnsw dim [M=32] [metric='l2])
    def("faiss-index-hnsw", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-hnsw", [&]() {
            int d = static_cast<int>(args.at(0).as_number());
            int M = (args.size() >= 2) ? static_cast<int>(args[1].as_number()) : 32;
            faiss::MetricType metric = (args.size() >= 3)
                ? parse_metric(args[2], "faiss-index-hnsw")
                : faiss::METRIC_L2;
            return wrap_index(new faiss::IndexHNSWFlat(d, M, metric));
        });
    });

    // (faiss-index-id-map inner-index) -> IndexIDMap2 supporting custom IDs, remove-ids!, reconstruct
    def("faiss-index-id-map", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-id-map", [&]() {
            auto inner = unwrap_index(args.at(0), "faiss-index-id-map");
            auto* idmap = new faiss::IndexIDMap2(inner->index.get());
            idmap->own_fields = false;  // kept alive via shared_ptr in FaissIndexHolder!
            return wrap_index(idmap, inner);
        });
    });

    // ==================== 3. Index Inspection & Configuration ====================

    def("faiss-index-dim", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_index(args.at(0), "faiss-index-dim")->index->d);
    });

    def("faiss-index-ntotal", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_index(args.at(0), "faiss-index-ntotal")->index->ntotal);
    });

    def("faiss-index-trained?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(unwrap_index(args.at(0), "faiss-index-trained?")->index->is_trained);
    });

    def("faiss-index-metric", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto h = unwrap_index(args.at(0), "faiss-index-metric");
        return make_symbol(metric_name(h->index->metric_type));
    });

    def("faiss-index-set-param!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-set-param!", [&]() {
            auto h = unwrap_index(args.at(0), "faiss-index-set-param!");
            std::string name = sym_or_str(args.at(1), "faiss-index-set-param!");
            double val = args.at(2).as_number();
            faiss::ParameterSpace().set_index_parameter(h->index.get(), name, val);
            return Val::make_void();
        });
    });

    // ==================== 4. Train, Add, Remove, Search, Range-Search, Reconstruct ====================

    def("faiss-index-train!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-train!", [&]() {
            auto h = unwrap_index(args.at(0), "faiss-index-train!");
            torch::Tensor x = expect_f32_2d(args.at(1), h->index->d, "faiss-index-train!");
            h->index->train(static_cast<faiss::idx_t>(x.size(0)), x.data_ptr<float>());
            return Val::make_void();
        });
    });

    def("faiss-index-add!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-add!", [&]() {
            auto h = unwrap_index(args.at(0), "faiss-index-add!");
            torch::Tensor x = expect_f32_2d(args.at(1), h->index->d, "faiss-index-add!");
            h->index->add(static_cast<faiss::idx_t>(x.size(0)), x.data_ptr<float>());
            return Val::make_void();
        });
    });

    def("faiss-index-add-with-ids!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-add-with-ids!", [&]() {
            auto h = unwrap_index(args.at(0), "faiss-index-add-with-ids!");
            torch::Tensor x = expect_f32_2d(args.at(1), h->index->d, "faiss-index-add-with-ids!");
            torch::Tensor ids = expect_i64_1d(args.at(2), "faiss-index-add-with-ids!");
            if (ids.size(0) != x.size(0)) {
                throw LispError("faiss-index-add-with-ids!: x rows and ids length must match");
            }
            h->index->add_with_ids(static_cast<faiss::idx_t>(x.size(0)),
                                   x.data_ptr<float>(),
                                   reinterpret_cast<const faiss::idx_t*>(ids.data_ptr<int64_t>()));
            return Val::make_void();
        });
    });

    def("faiss-index-remove-ids!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-remove-ids!", [&]() {
            auto h = unwrap_index(args.at(0), "faiss-index-remove-ids!");
            torch::Tensor ids = expect_i64_1d(args.at(1), "faiss-index-remove-ids!");
            faiss::IDSelectorBatch sel(static_cast<size_t>(ids.size(0)),
                                       reinterpret_cast<const faiss::idx_t*>(ids.data_ptr<int64_t>()));
            size_t removed = h->index->remove_ids(sel);
            return Val::make_int(static_cast<int64_t>(removed));
        });
    });

    def("faiss-index-reset!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-reset!", [&]() {
            unwrap_index(args.at(0), "faiss-index-reset!")->index->reset();
            return Val::make_void();
        });
    });

    // (faiss-index-search idx queries k) -> (list distances-tensor indices-tensor)
    def("faiss-index-search", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-search", [&]() {
            auto h = unwrap_index(args.at(0), "faiss-index-search");
            bool was_1d = false;
            torch::Tensor q = expect_f32_2d(args.at(1), h->index->d, "faiss-index-search", &was_1d);
            int64_t k = static_cast<int64_t>(args.at(2).as_number());
            if (k <= 0) throw LispError("faiss-index-search: k must be >= 1");
            int64_t nq = q.size(0);
            torch::Tensor D = torch::empty({nq, k}, torch::kFloat32);
            torch::Tensor I = torch::empty({nq, k}, torch::kInt64);
            h->index->search(static_cast<faiss::idx_t>(nq),
                             q.data_ptr<float>(),
                             static_cast<faiss::idx_t>(k),
                             D.data_ptr<float>(),
                             reinterpret_cast<faiss::idx_t*>(I.data_ptr<int64_t>()));
            if (was_1d) {
                D = D.squeeze(0);
                I = I.squeeze(0);
            }
            return make_list({make_tensor(std::move(D)), make_tensor(std::move(I))});
        });
    });

    // (faiss-index-range-search idx queries radius) -> dict('lims, 'distances, 'labels)
    def("faiss-index-range-search", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-range-search", [&]() {
            auto h = unwrap_index(args.at(0), "faiss-index-range-search");
            torch::Tensor q = expect_f32_2d(args.at(1), h->index->d, "faiss-index-range-search");
            float radius = static_cast<float>(args.at(2).as_number());
            int64_t nq = q.size(0);
            faiss::RangeSearchResult res(static_cast<size_t>(nq));
            h->index->range_search(static_cast<faiss::idx_t>(nq), q.data_ptr<float>(), radius, &res);

            size_t total = res.lims[nq];
            torch::Tensor lims = torch::empty({nq + 1}, torch::kInt64);
            for (int64_t i = 0; i <= nq; ++i) {
                lims.data_ptr<int64_t>()[i] = static_cast<int64_t>(res.lims[i]);
            }
            torch::Tensor dists = torch::empty({static_cast<int64_t>(total)}, torch::kFloat32);
            torch::Tensor labels = torch::empty({static_cast<int64_t>(total)}, torch::kInt64);
            if (total > 0) {
                std::memcpy(dists.data_ptr<float>(), res.distances, total * sizeof(float));
                std::memcpy(labels.data_ptr<int64_t>(), res.labels, total * sizeof(int64_t));
            }
            auto* dict = new DictObj();
            dict->map()["lims"]      = make_tensor(std::move(lims));
            dict->map()["distances"] = make_tensor(std::move(dists));
            dict->map()["labels"]    = make_tensor(std::move(labels));
            return Val::adopt(dict);
        });
    });

    // (faiss-index-reconstruct idx id) -> [D] float32 Tensor
    def("faiss-index-reconstruct", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-reconstruct", [&]() {
            auto h = unwrap_index(args.at(0), "faiss-index-reconstruct");
            faiss::idx_t key = static_cast<faiss::idx_t>(args.at(1).as_int());
            torch::Tensor out = torch::empty({h->index->d}, torch::kFloat32);
            h->index->reconstruct(key, out.data_ptr<float>());
            return make_tensor(std::move(out));
        });
    });

    // (faiss-index-reconstruct-n idx i0 n) -> [n, D] float32 Tensor
    def("faiss-index-reconstruct-n", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-index-reconstruct-n", [&]() {
            auto h = unwrap_index(args.at(0), "faiss-index-reconstruct-n");
            faiss::idx_t i0 = static_cast<faiss::idx_t>(args.at(1).as_int());
            faiss::idx_t ni = static_cast<faiss::idx_t>(args.at(2).as_int());
            torch::Tensor out = torch::empty({ni, h->index->d}, torch::kFloat32);
            h->index->reconstruct_n(i0, ni, out.data_ptr<float>());
            return make_tensor(std::move(out));
        });
    });

    // ==================== 5. On-Disk Persistence (write_index / read_index) ====================

    def("faiss-write-index!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-write-index!", [&]() {
            auto h = unwrap_index(args.at(0), "faiss-write-index!");
            std::string path = args.at(1).as_string()->value();
            faiss::write_index(h->index.get(), path.c_str());
            return Val::make_bool(true);
        });
    });

    def("faiss-read-index", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-read-index", [&]() {
            std::string path = args.at(0).as_string()->value();
            faiss::Index* idx = faiss::read_index(path.c_str());
            return wrap_index(idx);
        });
    });

    // ==================== 6. Fast K-Means Clustering ====================

    // (faiss-kmeans x k [niter=20] [nredo=1] [spherical?=#f] [seed=1234] [verbose?=#f])
    // Returns dict: 'centroids ([k, D]), 'labels ([N] int64), 'distances ([N] float32), 'objective
    def("faiss-kmeans", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-kmeans", [&]() {
            torch::Tensor x = expect_f32_2d(args.at(0), -1, "faiss-kmeans");
            int d = static_cast<int>(x.size(1));
            int k = static_cast<int>(args.at(1).as_number());
            int niter = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : 20;
            int nredo = (args.size() >= 4) ? static_cast<int>(args[3].as_number()) : 1;
            bool spherical = (args.size() >= 5) ? args[4].is_truthy() : false;
            int seed = (args.size() >= 6) ? static_cast<int>(args[5].as_number()) : 1234;
            bool verbose = (args.size() >= 7) ? args[6].is_truthy() : false;

            faiss::ClusteringParameters cp;
            cp.niter = niter;
            cp.nredo = nredo;
            cp.spherical = spherical;
            cp.seed = seed;
            cp.verbose = verbose;
            cp.min_points_per_centroid = 1;
            cp.max_points_per_centroid = 1000000;

            faiss::Clustering clus(d, k, cp);
            std::unique_ptr<faiss::Index> assign_idx(
                spherical ? static_cast<faiss::Index*>(new faiss::IndexFlatIP(d))
                          : static_cast<faiss::Index*>(new faiss::IndexFlatL2(d)));
            clus.train(static_cast<faiss::idx_t>(x.size(0)), x.data_ptr<float>(), *assign_idx);

            torch::Tensor centroids = torch::empty({k, d}, torch::kFloat32);
            std::memcpy(centroids.data_ptr<float>(), clus.centroids.data(),
                        static_cast<size_t>(k) * static_cast<size_t>(d) * sizeof(float));

            int64_t n = x.size(0);
            torch::Tensor D = torch::empty({n}, torch::kFloat32);
            torch::Tensor I = torch::empty({n}, torch::kInt64);
            assign_idx->search(static_cast<faiss::idx_t>(n), x.data_ptr<float>(), 1,
                               D.data_ptr<float>(),
                               reinterpret_cast<faiss::idx_t*>(I.data_ptr<int64_t>()));

            double obj = clus.iteration_stats.empty() ? 0.0 : clus.iteration_stats.back().obj;
            auto* dict = new DictObj();
            dict->map()["centroids"] = make_tensor(std::move(centroids));
            dict->map()["labels"]    = make_tensor(std::move(I));
            dict->map()["distances"] = make_tensor(std::move(D));
            dict->map()["objective"] = Val::make_float(obj);
            return Val::adopt(dict);
        });
    });

    // ==================== 7. Stateless Exact k-NN, Pairwise Distances & L2 Normalization ====================

    // (faiss-knn queries database k [metric='l2]) -> (list distances indices)
    def("faiss-knn", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-knn", [&]() {
            bool was_1d = false;
            torch::Tensor q = expect_f32_2d(args.at(0), -1, "faiss-knn queries", &was_1d);
            torch::Tensor db = expect_f32_2d(args.at(1), q.size(1), "faiss-knn database");
            int64_t k = static_cast<int64_t>(args.at(2).as_number());
            faiss::MetricType metric = (args.size() >= 4)
                ? parse_metric(args[3], "faiss-knn")
                : faiss::METRIC_L2;
            int64_t nq = q.size(0), nb = db.size(0), d = q.size(1);
            torch::Tensor D = torch::empty({nq, k}, torch::kFloat32);
            torch::Tensor I = torch::empty({nq, k}, torch::kInt64);
            if (metric == faiss::METRIC_INNER_PRODUCT) {
                faiss::knn_inner_product(q.data_ptr<float>(), db.data_ptr<float>(),
                                         static_cast<size_t>(d), static_cast<size_t>(nq),
                                         static_cast<size_t>(nb), static_cast<size_t>(k),
                                         D.data_ptr<float>(),
                                         reinterpret_cast<faiss::idx_t*>(I.data_ptr<int64_t>()));
            } else {
                faiss::knn_L2sqr(q.data_ptr<float>(), db.data_ptr<float>(),
                                 static_cast<size_t>(d), static_cast<size_t>(nq),
                                 static_cast<size_t>(nb), static_cast<size_t>(k),
                                 D.data_ptr<float>(),
                                 reinterpret_cast<faiss::idx_t*>(I.data_ptr<int64_t>()));
            }
            if (was_1d) { D = D.squeeze(0); I = I.squeeze(0); }
            return make_list({make_tensor(std::move(D)), make_tensor(std::move(I))});
        });
    });

    // (faiss-pairwise-distances x y [metric='l2]) -> [Nx, Ny] float32 Tensor
    def("faiss-pairwise-distances", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-pairwise-distances", [&]() {
            torch::Tensor x = expect_f32_2d(args.at(0), -1, "faiss-pairwise-distances x");
            torch::Tensor y = expect_f32_2d(args.at(1), x.size(1), "faiss-pairwise-distances y");
            faiss::MetricType metric = (args.size() >= 3)
                ? parse_metric(args[2], "faiss-pairwise-distances")
                : faiss::METRIC_L2;
            int64_t nx = x.size(0), ny = y.size(0), d = x.size(1);
            torch::Tensor out = torch::empty({nx, ny}, torch::kFloat32);
            if (metric == faiss::METRIC_INNER_PRODUCT) {
                out = torch::matmul(x, y.t());
            } else {
                faiss::pairwise_L2sqr(d, nx, x.data_ptr<float>(), ny, y.data_ptr<float>(),
                                      out.data_ptr<float>());
            }
            return make_tensor(std::move(out));
        });
    });

    // (faiss-normalize-l2! x) -> normalizes 1D [D] or 2D [N, D] float32 CPU tensor in-place
    def("faiss-normalize-l2!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return guard_faiss("faiss-normalize-l2!", [&]() {
            if (!args.at(0).is_tensor()) throw LispError("faiss-normalize-l2!: expected Tensor");
            torch::Tensor t = args[0].as_tensor()->tensor();
            if (t.device().is_cpu() && t.scalar_type() == torch::kFloat32 && t.is_contiguous()) {
                if (t.dim() == 1) {
                    faiss::fvec_renorm_L2(t.size(0), 1, t.data_ptr<float>());
                } else if (t.dim() == 2) {
                    faiss::fvec_renorm_L2(t.size(1), t.size(0), t.data_ptr<float>());
                } else {
                    throw LispError("faiss-normalize-l2!: expected 1D or 2D tensor");
                }
                return args[0];
            }
            // Fallback for non-contiguous / non-float32 / GPU tensors
            auto norms = t.norm(2, -1, true).clamp_min(1e-12);
            t.div_(norms);
            return args[0];
        });
    });
}
