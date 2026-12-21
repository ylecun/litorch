#include "litorch_ffi.hpp"

#include <algorithm>
#include <cmath>
#include <string>

// Plain C functions callable directly via (ffi-open) + (ffi-fn)
extern "C" {

double c_weighted_sum(double a, double b, double weight) {
    return a * weight + b * (1.0 - weight);
}

void c_scale_float32_inplace(float* data, int64_t n, float factor) {
    for (int64_t i = 0; i < n; ++i) {
        data[i] *= factor;
    }
}

// Native C++ extension entrypoint loaded via (ffi-load-extension "build/libcpp_ext_sample.so")
LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    // 1. Scalar C++ lambda
    litorch::ffi::register_fn(env, "cpp-distance", [](double x1, double y1, double x2, double y2) {
        double dx = x2 - x1;
        double dy = y2 - y1;
        return std::sqrt(dx * dx + dy * dy);
    });

    // 2. C++ std::string transformation
    litorch::ffi::register_fn(env, "cpp-reverse-string", [](std::string s) {
        std::reverse(s.begin(), s.end());
        return s;
    });

    // 3. Direct C++ libtorch Tensor interop!
    litorch::ffi::register_fn(env, "cpp-l2-normalize", [](const torch::Tensor& t) {
        return t / (torch::norm(t) + 1e-12);
    });

    litorch::ffi::register_fn(env, "cpp-affine-relu",
        [](const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& b) {
            return torch::relu(torch::matmul(x, w) + b);
        });
}

}  // extern "C"
