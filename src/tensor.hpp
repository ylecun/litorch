#pragma once

#include "value.hpp"

#include <torch/torch.h>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace litorch {

class TensorObj : public HeapObject {
public:
    explicit TensorObj(torch::Tensor t)
        : HeapObject(ValKind::Tensor), tensor_(std::move(t)) {}

    const torch::Tensor& tensor() const { return tensor_; }
    torch::Tensor& tensor_mut() { return tensor_; }

    std::string type_name() const override { return "tensor"; }
    std::string to_repr() const override;
    bool equal_to(const HeapObject* other) const override;

private:
    torch::Tensor tensor_;
};

inline Val make_tensor(torch::Tensor t) {
    return Val::adopt(new TensorObj(std::move(t)));
}

class OptimizerObj : public HeapObject {
public:
    struct FusedState {
        torch::Tensor master_param;
        torch::Tensor grad_fp32;
        torch::Tensor exp_avg;
        torch::Tensor exp_avg_sq;
        torch::Tensor step;
    };

    OptimizerObj(std::string kind,
                 std::unique_ptr<torch::optim::Optimizer> opt,
                 std::vector<Val> param_vals,
                 double lr = 1e-3,
                 double beta1 = 0.9,
                 double beta2 = 0.999,
                 double eps = 1e-8,
                 double weight_decay = 0.0,
                 double momentum = 0.0)
        : HeapObject(ValKind::Optimizer),
          kind_(std::move(kind)),
          opt_(std::move(opt)),
          param_vals_(std::move(param_vals)),
          lr_(lr),
          beta1_(beta1),
          beta2_(beta2),
          eps_(eps),
          weight_decay_(weight_decay),
          momentum_(momentum),
          fused_states_(param_vals_.size()) {}

    const std::string& opt_kind() const { return kind_; }
    torch::optim::Optimizer* opt() { return opt_.get(); }
    const std::vector<Val>& param_vals() const { return param_vals_; }

    double lr() const { return lr_; }
    double beta1() const { return beta1_; }
    double beta2() const { return beta2_; }
    double eps() const { return eps_; }
    double weight_decay() const { return weight_decay_; }
    double momentum() const { return momentum_; }

    void set_lr_cached(double lr) {
        lr_ = lr;
        torch::NoGradGuard ng;
        for (auto& kv : cuda_lr_tensors_) {
            if (kv.second.defined()) kv.second.fill_(static_cast<float>(lr));
        }
    }
    void set_wd_cached(double wd) { weight_decay_ = wd; }
    void set_momentum_cached(double m) { momentum_ = m; }

    std::vector<FusedState>& fused_states() { return fused_states_; }
    bool fused_disabled() const { return fused_disabled_; }
    void disable_fused() { fused_disabled_ = true; }
    bool fused_verified() const { return fused_verified_; }
    void mark_fused_verified() { fused_verified_ = true; }

    torch::Tensor& cuda_lr_tensor(const torch::Device& dev) {
        int idx = dev.has_index() ? static_cast<int>(dev.index()) : 0;
        auto it = cuda_lr_tensors_.find(idx);
        if (it == cuda_lr_tensors_.end() || !it->second.defined()) {
            torch::NoGradGuard ng;
            cuda_lr_tensors_[idx] = torch::full(
                {}, static_cast<float>(lr_),
                torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        }
        return cuda_lr_tensors_[idx];
    }

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override {
        for (const auto& p : param_vals_) {
            if (p.is_heap()) fn(p.as_heap());
        }
    }
    void clear_children() override {
        opt_.reset();
        param_vals_.clear();
        fused_states_.clear();
        cuda_lr_tensors_.clear();
    }

    std::string type_name() const override { return "optimizer"; }
    std::string to_repr() const override {
        return "#<optimizer:" + kind_ + " params=" + std::to_string(param_vals_.size()) + ">";
    }

private:
    std::string kind_;
    std::unique_ptr<torch::optim::Optimizer> opt_;
    std::vector<Val> param_vals_;
    double lr_ = 1e-3;
    double beta1_ = 0.9;
    double beta2_ = 0.999;
    double eps_ = 1e-8;
    double weight_decay_ = 0.0;
    double momentum_ = 0.0;
    bool fused_disabled_ = false;
    bool fused_verified_ = false;
    std::vector<FusedState> fused_states_;
    std::unordered_map<int, torch::Tensor> cuda_lr_tensors_;
};

Val tensor_dispatch(TensorObj* tensor, const std::vector<Val>& args);
Val optimizer_dispatch(OptimizerObj* opt, const std::vector<Val>& args);
void register_tensor(EnvObj* env);

}  // namespace litorch
