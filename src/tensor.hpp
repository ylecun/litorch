#pragma once

#include "value.hpp"

#include <torch/torch.h>
#include <memory>
#include <string>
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
    OptimizerObj(std::string kind,
                 std::unique_ptr<torch::optim::Optimizer> opt,
                 std::vector<Val> param_vals)
        : HeapObject(ValKind::Optimizer),
          kind_(std::move(kind)),
          opt_(std::move(opt)),
          param_vals_(std::move(param_vals)) {}

    const std::string& opt_kind() const { return kind_; }
    torch::optim::Optimizer* opt() { return opt_.get(); }
    const std::vector<Val>& param_vals() const { return param_vals_; }

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override {
        for (const auto& p : param_vals_) {
            if (p.is_heap()) fn(p.as_heap());
        }
    }
    void clear_children() override {
        opt_.reset();
        param_vals_.clear();
    }

    std::string type_name() const override { return "optimizer"; }
    std::string to_repr() const override {
        return "#<optimizer:" + kind_ + " params=" + std::to_string(param_vals_.size()) + ">";
    }

private:
    std::string kind_;
    std::unique_ptr<torch::optim::Optimizer> opt_;
    std::vector<Val> param_vals_;
};

Val tensor_dispatch(TensorObj* tensor, const std::vector<Val>& args);
Val optimizer_dispatch(OptimizerObj* opt, const std::vector<Val>& args);
void register_tensor(EnvObj* env);

}  // namespace litorch
