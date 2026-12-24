// LiTorch Optional OpenVINO C++17 Extension (CPU / Intel Arc GPU / Intel NPU)
//
// Build (optional — regular CPU users do not need OpenVINO):
//   make openvino
//   (or: make openvino OPENVINO_PREFIX=/path/to/openvino)
//
// Load in LiTorch:
//   (load "lib/openvino.scm")
//
// Supports:
//   - Device discovery: (ov-version), (ov-devices), (ov-device-name "NPU"), (ov-device-available? "NPU")
//   - External models (.onnx, .xml IR): (ov-read-model path), (ov-save-model model xml-path)
//   - Direct LiTorch-to-OpenVINO graph construction from live PyTorch Tensor weights:
//       ov-param, ov-conv2d, ov-linear, ov-relu, ov-tanh, ov-gelu, ov-sigmoid,
//       ov-softmax, ov-max-pool2d, ov-avg-pool2d, ov-flatten, ov-add, ov-mul, ov-build-model
//   - Compilation & low-latency inference on NPU / GPU / CPU / AUTO:
//       (ov-compile-model model-or-path [device] [config-dict])
//       (ov-infer compiled input-tensor)  -> returns torch::Tensor

#include "litorch_ffi.hpp"

#include <openvino/openvino.hpp>
#include <openvino/op/ops.hpp>
#include <openvino/core/version.hpp>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace litorch_ov {

using namespace litorch;

namespace {

ov::Core& get_core() {
    // Process-lifetime singleton avoids static-destructor ordering races with
    // Intel Level Zero / SYCL / OpenCL runtimes when unloaded alongside libtorch_xpu.
    static ov::Core* core = new ov::Core();
    return *core;
}

struct OvNodeBox {
    std::shared_ptr<ov::Node> node;
};

struct OvModelBox {
    std::shared_ptr<ov::Model> model;
};

struct OvCompiledBox {
    ov::CompiledModel compiled;
    ov::InferRequest request;
    std::string device;
};

Val wrap_node(std::shared_ptr<ov::Node> n) {
    auto* box = new OvNodeBox{std::move(n)};
    return Val::adopt(new PointerObj(box, "ov::Node", [](void* p) {
        delete static_cast<OvNodeBox*>(p);
    }));
}

Val wrap_model(std::shared_ptr<ov::Model> m) {
    auto* box = new OvModelBox{std::move(m)};
    return Val::adopt(new PointerObj(box, "ov::Model", [](void* p) {
        delete static_cast<OvModelBox*>(p);
    }));
}

Val wrap_compiled(ov::CompiledModel cm, std::string device) {
    ov::InferRequest req = cm.create_infer_request();
    auto* box = new OvCompiledBox{std::move(cm), std::move(req), std::move(device)};
    return Val::adopt(new PointerObj(box, "ov::CompiledModel", [](void* p) {
        delete static_cast<OvCompiledBox*>(p);
    }));
}

std::shared_ptr<ov::Node> expect_node(const char* ctx, const Val& v) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "ov::Node" || !v.as_pointer()->ptr()) {
        throw LispError(std::string(ctx) + ": expected ov::Node handle");
    }
    return static_cast<OvNodeBox*>(v.as_pointer()->ptr())->node;
}

std::shared_ptr<ov::Model> expect_model(const char* ctx, const Val& v) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "ov::Model" || !v.as_pointer()->ptr()) {
        throw LispError(std::string(ctx) + ": expected ov::Model handle");
    }
    return static_cast<OvModelBox*>(v.as_pointer()->ptr())->model;
}

OvCompiledBox* expect_compiled(const char* ctx, const Val& v) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "ov::CompiledModel" || !v.as_pointer()->ptr()) {
        throw LispError(std::string(ctx) + ": expected ov::CompiledModel handle");
    }
    return static_cast<OvCompiledBox*>(v.as_pointer()->ptr());
}

const torch::Tensor& expect_tensor(const char* ctx, const Val& v) {
    if (!v.is_tensor()) {
        throw LispError(std::string(ctx) + ": expected torch Tensor, got " + v.type_name());
    }
    return v.as_tensor()->tensor();
}

std::string sym_or_str(const Val& v, const char* ctx) {
    if (v.is_symbol()) return v.as_symbol()->name();
    if (v.is_string()) return v.as_string()->value();
    throw LispError(std::string(ctx) + ": expected string or symbol, got " + v.type_name());
}

std::vector<size_t> parse_shape(const Val& v, const char* ctx) {
    if (v.is_int()) return {static_cast<size_t>(v.as_int())};
    auto items = list_to_vec(v, ctx);
    std::vector<size_t> shape;
    shape.reserve(items.size());
    for (const auto& el : items) {
        shape.push_back(static_cast<size_t>(el.as_int()));
    }
    return shape;
}

std::vector<size_t> parse_pair_size(const Val& v, const char* ctx) {
    auto s = parse_shape(v, ctx);
    if (s.size() == 1) s.push_back(s[0]);
    if (s.size() != 2) throw LispError(std::string(ctx) + ": expected 1 or 2 integers");
    return s;
}

ov::element::Type parse_ov_dtype(const Val& v) {
    std::string s = sym_or_str(v, "ov dtype");
    if (s == "float32" || s == "f32" || s == "float") return ov::element::f32;
    if (s == "float16" || s == "f16" || s == "half") return ov::element::f16;
    if (s == "bfloat16" || s == "bf16") return ov::element::bf16;
    if (s == "float64" || s == "f64" || s == "double") return ov::element::f64;
    if (s == "int64" || s == "i64" || s == "long") return ov::element::i64;
    if (s == "int32" || s == "i32" || s == "int") return ov::element::i32;
    if (s == "uint8" || s == "u8" || s == "byte") return ov::element::u8;
    if (s == "int8" || s == "i8") return ov::element::i8;
    if (s == "bool") return ov::element::boolean;
    throw LispError("unknown OpenVINO dtype: " + s);
}

torch::ScalarType ov_to_torch_dtype(ov::element::Type dt) {
    if (dt == ov::element::f32) return torch::kFloat32;
    if (dt == ov::element::f64) return torch::kFloat64;
    if (dt == ov::element::f16) return torch::kFloat16;
    if (dt == ov::element::bf16) return torch::kBFloat16;
    if (dt == ov::element::i64) return torch::kInt64;
    if (dt == ov::element::i32) return torch::kInt32;
    if (dt == ov::element::i16) return torch::kInt16;
    if (dt == ov::element::i8) return torch::kInt8;
    if (dt == ov::element::u8) return torch::kUInt8;
    if (dt == ov::element::boolean) return torch::kBool;
    return torch::kFloat32;
}

std::shared_ptr<ov::op::v0::Constant> torch_to_ov_const(const torch::Tensor& t_in) {
    torch::Tensor t = t_in.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    ov::Shape shape;
    shape.reserve(static_cast<size_t>(t.dim()));
    for (int64_t i = 0; i < t.dim(); ++i) shape.push_back(static_cast<size_t>(t.size(i)));
    return std::make_shared<ov::op::v0::Constant>(ov::element::f32, shape, t.data_ptr<float>());
}

ov::Tensor torch_to_ov_tensor(const torch::Tensor& t_in, ov::element::Type target_dt) {
    torch::ScalarType st = ov_to_torch_dtype(target_dt);
    torch::Tensor t = t_in.detach().to(torch::kCPU).to(st).contiguous();
    ov::Shape shape;
    shape.reserve(static_cast<size_t>(t.dim()));
    for (int64_t i = 0; i < t.dim(); ++i) shape.push_back(static_cast<size_t>(t.size(i)));
    ov::Tensor ovt(target_dt, shape);
    if (ovt.get_byte_size() > 0) {
        std::memcpy(ovt.data(), t.data_ptr(), ovt.get_byte_size());
    }
    return ovt;
}

torch::Tensor ov_to_torch_tensor(const ov::Tensor& ovt) {
    torch::ScalarType st = ov_to_torch_dtype(ovt.get_element_type());
    std::vector<int64_t> shape;
    for (size_t d : ovt.get_shape()) shape.push_back(static_cast<int64_t>(d));
    torch::Tensor out = torch::empty(shape, torch::TensorOptions().dtype(st));
    if (ovt.get_byte_size() > 0) {
        std::memcpy(out.data_ptr(), ovt.data(), ovt.get_byte_size());
    }
    return out;
}

template <typename Fn>
BuiltinFn ov_wrap(const char* name, Fn&& fn) {
    return [name, fn = std::forward<Fn>(fn)](const std::vector<Val>& args, EnvObj* env) -> Val {
        try {
            return fn(args, env);
        } catch (const LispError&) {
            throw;
        } catch (const std::exception& e) {
            throw LispError(std::string(name) + ": OpenVINO error: " + e.what());
        }
    };
}

}  // namespace

}  // namespace litorch_ov

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    using namespace litorch;
    using namespace litorch_ov;

    auto def = [&](const char* name, auto fn) {
        litorch::ffi::register_raw(env, name, ov_wrap(name, std::move(fn)));
    };

    // ==================== 1. Runtime & Device Introspection ====================

    def("ov-version", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("ov-version: expects 0 args");
        auto v = ov::get_openvino_version();
        return make_string(v.buildNumber ? std::string(v.buildNumber) : std::string("unknown"));
    });

    def("ov-devices", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("ov-devices: expects 0 args");
        auto devs = get_core().get_available_devices();
        std::vector<Val> out;
        out.reserve(devs.size());
        for (const auto& d : devs) out.push_back(make_string(d));
        return vec_to_list(out);
    });

    def("ov-device-available?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ov-device-available?: expects 1 device string/symbol");
        std::string target = sym_or_str(args[0], "ov-device-available?");
        for (char& c : target) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        auto devs = get_core().get_available_devices();
        for (const auto& d : devs) {
            std::string up = d;
            for (char& c : up) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            if (up == target || up.rfind(target + ".", 0) == 0) {
                return Val::make_bool(true);
            }
        }
        return Val::make_bool(false);
    });

    def("ov-device-name", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ov-device-name: expects 1 device string/symbol");
        std::string dev = sym_or_str(args[0], "ov-device-name");
        return make_string(get_core().get_property(dev, ov::device::full_name));
    });

    // ==================== 2. Model Loading, Compilation & Inference ====================

    def("ov-read-model", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ov-read-model: expects (path)");
        std::string path = args[0].as_string()->value();
        return wrap_model(get_core().read_model(path));
    });

    def("ov-save-model", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) {
            throw LispError("ov-save-model: expects (model xml-path [compress-fp16?])");
        }
        auto m = expect_model("ov-save-model", args[0]);
        std::string path = args[1].as_string()->value();
        bool compress_fp16 = (args.size() == 3) ? args[2].is_truthy() : false;
        ov::save_model(m, path, compress_fp16);
        return Val::make_bool(true);
    });

    def("ov-compile-model", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 3) {
            throw LispError("ov-compile-model: expects (model-or-path [device] [config-dict])");
        }
        std::string device = (args.size() >= 2) ? sym_or_str(args[1], "ov-compile-model") : "AUTO";
        ov::AnyMap props;
        if (args.size() == 3 && args[2].is_dict()) {
            for (const auto& kv : args[2].as_dict()->map()) {
                std::string k = sym_or_str(kv.first, "ov-compile-model");
                if (kv.second.is_string()) {
                    props[k] = kv.second.as_string()->value();
                } else if (kv.second.is_symbol()) {
                    props[k] = kv.second.as_symbol()->name();
                } else if (kv.second.is_int()) {
                    props[k] = kv.second.as_int();
                } else if (kv.second.is_bool()) {
                    props[k] = kv.second.as_bool();
                }
            }
        }
        ov::CompiledModel cm;
        if (args[0].is_string()) {
            cm = get_core().compile_model(args[0].as_string()->value(), device, props);
        } else {
            auto m = expect_model("ov-compile-model", args[0]);
            cm = get_core().compile_model(m, device, props);
        }
        return wrap_compiled(std::move(cm), device);
    });

    def("ov-compiled-device", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ov-compiled-device: expects 1 compiled model");
        return make_string(expect_compiled("ov-compiled-device", args[0])->device);
    });

    def("ov-infer", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("ov-infer: expects (compiled-model input-tensor-or-list)");
        auto* box = expect_compiled("ov-infer", args[0]);
        if (args[1].is_tensor()) {
            auto port = box->compiled.input(0);
            ov::Tensor ov_in = torch_to_ov_tensor(args[1].as_tensor()->tensor(), port.get_element_type());
            box->request.set_input_tensor(0, ov_in);
        } else {
            auto inputs = list_to_vec(args[1], "ov-infer");
            for (size_t i = 0; i < inputs.size(); ++i) {
                auto port = box->compiled.input(i);
                ov::Tensor ov_in = torch_to_ov_tensor(expect_tensor("ov-infer", inputs[i]), port.get_element_type());
                box->request.set_input_tensor(i, ov_in);
            }
        }
        box->request.infer();
        size_t n_out = box->compiled.outputs().size();
        if (n_out == 1) {
            return make_tensor(ov_to_torch_tensor(box->request.get_output_tensor(0)));
        }
        std::vector<Val> outs;
        outs.reserve(n_out);
        for (size_t i = 0; i < n_out; ++i) {
            outs.push_back(make_tensor(ov_to_torch_tensor(box->request.get_output_tensor(i))));
        }
        return vec_to_list(outs);
    });

    // ==================== 3. Direct OpenVINO Graph Builder (from PyTorch Tensors) ====================

    def("ov-param", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 3) {
            throw LispError("ov-param: expects (shape [dtype] [name])");
        }
        auto shape = parse_shape(args[0], "ov-param");
        ov::element::Type dt = (args.size() >= 2) ? parse_ov_dtype(args[1]) : ov::element::f32;
        auto p = std::make_shared<ov::op::v0::Parameter>(dt, ov::Shape(shape));
        if (args.size() == 3) {
            p->set_friendly_name(sym_or_str(args[2], "ov-param"));
        }
        return wrap_node(std::move(p));
    });

    def("ov-conv2d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 5) {
            throw LispError("ov-conv2d: expects (input weight [bias] [stride] [padding])");
        }
        auto inp = expect_node("ov-conv2d", args[0]);
        auto w_const = torch_to_ov_const(expect_tensor("ov-conv2d weight", args[1]));
        auto stride = (args.size() >= 4) ? parse_pair_size(args[3], "ov-conv2d stride") : std::vector<size_t>{1, 1};
        auto pad = (args.size() == 5) ? parse_pair_size(args[4], "ov-conv2d padding") : std::vector<size_t>{0, 0};

        ov::Strides strides{stride[0], stride[1]};
        ov::CoordinateDiff pads_begin{static_cast<std::ptrdiff_t>(pad[0]), static_cast<std::ptrdiff_t>(pad[1])};
        ov::CoordinateDiff pads_end{static_cast<std::ptrdiff_t>(pad[0]), static_cast<std::ptrdiff_t>(pad[1])};
        ov::Strides dilations{1, 1};

        std::shared_ptr<ov::Node> out =
            std::make_shared<ov::op::v1::Convolution>(inp, w_const, strides, pads_begin, pads_end, dilations);

        if (args.size() >= 3 && args[2].is_tensor()) {
            torch::Tensor b = args[2].as_tensor()->tensor().detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
            int64_t oc = b.numel();
            b = b.reshape({1, oc, 1, 1});
            auto b_const = torch_to_ov_const(b);
            out = std::make_shared<ov::op::v1::Add>(out, b_const);
        }
        return wrap_node(std::move(out));
    });

    def("ov-linear", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) {
            throw LispError("ov-linear: expects (input weight [bias])");
        }
        auto inp = expect_node("ov-linear", args[0]);
        auto w_const = torch_to_ov_const(expect_tensor("ov-linear weight", args[1]));
        std::shared_ptr<ov::Node> out = std::make_shared<ov::op::v0::MatMul>(inp, w_const, false, true);
        if (args.size() == 3 && args[2].is_tensor()) {
            torch::Tensor b = args[2].as_tensor()->tensor().detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
            int64_t of = b.numel();
            b = b.reshape({1, of});
            auto b_const = torch_to_ov_const(b);
            out = std::make_shared<ov::op::v1::Add>(out, b_const);
        }
        return wrap_node(std::move(out));
    });

    def("ov-relu", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ov-relu: expects 1 node");
        return wrap_node(std::make_shared<ov::op::v0::Relu>(expect_node("ov-relu", args[0])));
    });

    def("ov-tanh", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ov-tanh: expects 1 node");
        return wrap_node(std::make_shared<ov::op::v0::Tanh>(expect_node("ov-tanh", args[0])));
    });

    def("ov-gelu", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ov-gelu: expects 1 node");
        return wrap_node(std::make_shared<ov::op::v7::Gelu>(expect_node("ov-gelu", args[0])));
    });

    def("ov-sigmoid", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ov-sigmoid: expects 1 node");
        return wrap_node(std::make_shared<ov::op::v0::Sigmoid>(expect_node("ov-sigmoid", args[0])));
    });

    def("ov-softmax", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("ov-softmax: expects (node [axis])");
        int64_t axis = (args.size() == 2) ? args[1].as_int() : -1;
        return wrap_node(std::make_shared<ov::op::v8::Softmax>(expect_node("ov-softmax", args[0]), axis));
    });

    def("ov-max-pool2d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) {
            throw LispError("ov-max-pool2d: expects (input kernel [stride] [padding])");
        }
        auto inp = expect_node("ov-max-pool2d", args[0]);
        auto ks = parse_pair_size(args[1], "ov-max-pool2d kernel");
        auto st = (args.size() >= 3) ? parse_pair_size(args[2], "ov-max-pool2d stride") : ks;
        auto pd = (args.size() == 4) ? parse_pair_size(args[3], "ov-max-pool2d padding") : std::vector<size_t>{0, 0};
        return wrap_node(std::make_shared<ov::op::v1::MaxPool>(
            inp, ov::Strides{st[0], st[1]}, ov::Shape{pd[0], pd[1]}, ov::Shape{pd[0], pd[1]}, ov::Shape{ks[0], ks[1]}));
    });

    def("ov-avg-pool2d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) {
            throw LispError("ov-avg-pool2d: expects (input kernel [stride] [padding])");
        }
        auto inp = expect_node("ov-avg-pool2d", args[0]);
        auto ks = parse_pair_size(args[1], "ov-avg-pool2d kernel");
        auto st = (args.size() >= 3) ? parse_pair_size(args[2], "ov-avg-pool2d stride") : ks;
        auto pd = (args.size() == 4) ? parse_pair_size(args[3], "ov-avg-pool2d padding") : std::vector<size_t>{0, 0};
        return wrap_node(std::make_shared<ov::op::v1::AvgPool>(
            inp, ov::Strides{st[0], st[1]}, ov::Shape{pd[0], pd[1]}, ov::Shape{pd[0], pd[1]},
            ov::Shape{ks[0], ks[1]}, true));
    });

    def("ov-flatten", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("ov-flatten: expects (input [start-dim])");
        auto inp = expect_node("ov-flatten", args[0]);
        int64_t start_dim = (args.size() == 2) ? args[1].as_int() : 1;
        std::vector<int64_t> target;
        for (int64_t i = 0; i < start_dim; ++i) target.push_back(0);
        target.push_back(-1);
        auto shape_const = std::make_shared<ov::op::v0::Constant>(
            ov::element::i64, ov::Shape{target.size()}, target.data());
        return wrap_node(std::make_shared<ov::op::v1::Reshape>(inp, shape_const, true));
    });

    def("ov-add", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("ov-add: expects (a b)");
        return wrap_node(std::make_shared<ov::op::v1::Add>(expect_node("ov-add", args[0]),
                                                           expect_node("ov-add", args[1])));
    });

    def("ov-mul", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("ov-mul: expects (a b)");
        return wrap_node(std::make_shared<ov::op::v1::Multiply>(expect_node("ov-mul", args[0]),
                                                                expect_node("ov-mul", args[1])));
    });

    def("ov-const", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ov-const: expects 1 tensor");
        return wrap_node(torch_to_ov_const(expect_tensor("ov-const", args[0])));
    });

    def("ov-silu", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ov-silu: expects 1 node");
        auto x = expect_node("ov-silu", args[0]);
        auto sig = std::make_shared<ov::op::v0::Sigmoid>(x);
        return wrap_node(std::make_shared<ov::op::v1::Multiply>(x, sig));
    });

    def("ov-global-avg-pool2d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ov-global-avg-pool2d: expects 1 NCHW node");
        auto inp = expect_node("ov-global-avg-pool2d", args[0]);
        int64_t axes_data[2] = {2, 3};
        auto axes = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, axes_data);
        return wrap_node(std::make_shared<ov::op::v1::ReduceMean>(inp, axes, /*keep_dims=*/true));
    });

    def("ov-build-model", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) {
            throw LispError("ov-build-model: expects (inputs outputs [name])");
        }
        ov::ParameterVector params;
        auto add_param = [&](const Val& v) {
            auto n = expect_node("ov-build-model input", v);
            auto p = std::dynamic_pointer_cast<ov::op::v0::Parameter>(n);
            if (!p) throw LispError("ov-build-model: input node must be created with ov-param");
            params.push_back(std::move(p));
        };
        if (args[0].is_pointer()) {
            add_param(args[0]);
        } else {
            for (const auto& el : list_to_vec(args[0], "ov-build-model inputs")) add_param(el);
        }

        ov::ResultVector results;
        auto add_result = [&](const Val& v) {
            auto n = expect_node("ov-build-model output", v);
            results.push_back(std::make_shared<ov::op::v0::Result>(n));
        };
        if (args[1].is_pointer()) {
            add_result(args[1]);
        } else {
            for (const auto& el : list_to_vec(args[1], "ov-build-model outputs")) add_result(el);
        }

        std::string name = (args.size() == 3) ? sym_or_str(args[2], "ov-build-model") : "litorch_model";
        auto model = std::make_shared<ov::Model>(results, params, name);
        return wrap_model(std::move(model));
    });
}
