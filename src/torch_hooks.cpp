#include "torch_hooks.hpp"
#include "eval.hpp"
#include "platform.hpp"

#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <vector>

namespace litorch {

namespace {

std::mutex g_torch_mutex;
TorchHooks g_hooks{};
void* g_torch_handle = nullptr;
std::string g_torch_path;
bool g_hooks_installed = false;

EnvObj* root_env_of(EnvObj* env) {
    EnvObj* cur = env;
    while (cur && cur->parent()) {
        cur = cur->parent();
    }
    return cur;
}

std::vector<std::string> candidate_torch_so_paths(const std::string& explicit_path) {
    std::vector<std::string> paths;
    if (!explicit_path.empty()) {
        paths.push_back(explicit_path);
        return paths;
    }
    if (const char* env_so = std::getenv("LITORCH_TORCH_SO")) {
        if (*env_so) paths.emplace_back(env_so);
    }

#if defined(_WIN32)
    std::vector<std::string> names = {"litorch_torch.dll", "liblitorch_torch.dll"};
#else
    std::vector<std::string> names = {"liblitorch_torch.so"};
#  ifdef __APPLE__
    names.push_back("liblitorch_torch.dylib");
#  endif
#endif

    std::string exe = get_executable_path();
    std::string exe_dir;
    if (!exe.empty()) {
        exe_dir = std::filesystem::path(exe).parent_path().string();
    }

    for (const auto& name : names) {
        if (!exe_dir.empty()) {
            paths.push_back(exe_dir + "/" + name);
            paths.push_back(exe_dir + "/build/" + name);
            paths.push_back(exe_dir + "/../build/" + name);
        }
        paths.push_back("build/" + name);
#if defined(_WIN32)
        paths.push_back("build/Release/" + name);
        paths.push_back("build-win/Release/" + name);
        paths.push_back("build-win/" + name);
#endif
        paths.push_back("../build/" + name);
    }
    for (const auto& name : names) {
        paths.push_back(name);
    }
    return paths;
}

const TorchHooks& require_hooks(const char* ctx) {
    if (!g_hooks_installed) {
        throw LispError(std::string(ctx) + ": PyTorch backend is not loaded (call (torch-load!))");
    }
    return g_hooks;
}

}  // namespace

void set_torch_hooks(const TorchHooks& hooks) {
    g_hooks = hooks;
    g_hooks_installed = (hooks.tensor_dispatch != nullptr && hooks.register_tensor != nullptr);
}

const TorchHooks& get_torch_hooks() {
    return g_hooks;
}

bool torch_is_loaded() {
    return g_hooks_installed;
}

const std::string& torch_loaded_path() {
    return g_torch_path;
}

bool ensure_torch_loaded(EnvObj* env, const std::string& explicit_path) {
    EnvObj* root = root_env_of(env);

    {
        std::lock_guard<std::mutex> lk(g_torch_mutex);
        if (!g_hooks_installed || g_torch_handle == nullptr) {
            auto candidates = candidate_torch_so_paths(explicit_path);
            std::string chosen;
            for (const auto& cand : candidates) {
                if (!explicit_path.empty()) {
                    chosen = cand;
                    break;
                }
                if (cand.find('/') != std::string::npos || cand.find('\\') != std::string::npos) {
                    std::error_code ec;
                    if (std::filesystem::exists(cand, ec)) {
                        chosen = cand;
                        break;
                    }
                } else {
                    chosen = cand;
                    break;
                }
            }
            if (chosen.empty()) {
#if defined(_WIN32)
                chosen = "litorch_torch.dll";
#else
                chosen = "build/liblitorch_torch.so";
#endif
            }

            // Use global scope on Unix so downstream torch-using C++ extensions (data, qt, video,
            // define-native, etc.) resolve TensorObj/libtorch/c10 symbols cleanly.
            std::string dl_err;
            void* handle = dl_open_lib(chosen.c_str(), /*global_scope=*/true, /*now_binding=*/true, dl_err);
            if (!handle) {
                throw LispError("torch-load!: failed to load '" + chosen + "': " + dl_err +
                                " (build the torch extension with `make torch` or CMake)");
            }
            // Validate ABI fingerprint before registering hooks (catches CPU vs XPU/CUDA or struct-size skew).
            {
                using AbiFn = const LitorchAbiInfo* (*)();
                std::string abi_err;
                auto abi_fn = reinterpret_cast<AbiFn>(dl_find_sym(handle, "litorch_abi_info", abi_err));
                if (abi_fn) {
                    try {
                        validate_extension_abi(abi_fn(), chosen);
                    } catch (...) {
                        dl_close_lib(handle);
                        throw;
                    }
                }
            }
            g_torch_handle = handle;
            g_torch_path = chosen;

            if (!g_hooks_installed) {
                using HooksInitFn = void (*)();
                std::string sym_err;
                auto init_hooks = reinterpret_cast<HooksInitFn>(
                    dl_find_sym(handle, "litorch_torch_register_hooks", sym_err));
                if (init_hooks) {
                    init_hooks();
                }
            }
            if (!g_hooks_installed) {
                throw LispError("torch-load!: '" + chosen + "' did not register PyTorch hooks");
            }
        }
    }

    if (root && !root->torch_registered() && g_hooks.register_tensor) {
        g_hooks.register_tensor(root);
        root->mark_torch_registered();
    }
    return true;
}

// ---------------- Core Dispatch Wrappers ----------------

Val tensor_dispatch(TensorObj* tensor, const std::vector<Val>& args) {
    return require_hooks("tensor_dispatch").tensor_dispatch(tensor, args);
}

Val optimizer_dispatch(OptimizerObj* opt, const std::vector<Val>& args) {
    return require_hooks("optimizer_dispatch").optimizer_dispatch(opt, args);
}

Val tensor_unary_op(TensorUnaryOp op, const Val& a, const char* name) {
    return require_hooks(name).tensor_unary_op(op, a, name);
}

Val tensor_binary_op(TensorBinaryOp op, const Val& a, const Val& b, const char* name) {
    return require_hooks(name).tensor_binary_op(op, a, b, name);
}

Val tensor_reduce_op(TensorBinaryOp op, const std::vector<Val>& args, const char* name) {
    return require_hooks(name).tensor_reduce_op(op, args, name);
}

Val tensor_cmp_chain(TensorBinaryOp op, const std::vector<Val>& args, const char* name) {
    return require_hooks(name).tensor_cmp_chain(op, args, name);
}

Val tensor_global_min(const Val& a, const char* name) {
    return require_hooks(name).tensor_global_min(a, name);
}

Val tensor_global_max(const Val& a, const char* name) {
    return require_hooks(name).tensor_global_max(a, name);
}

void remote_encode_tensor(const Val& v, RemoteTensorWire& out) {
    require_hooks("remote").remote_encode_tensor(v, out);
}

Val remote_decode_tensor(uint8_t dtype_code, const std::vector<int64_t>& shape,
                         const void* data, size_t nbytes, EnvObj* env) {
    if (!g_hooks_installed) {
        ensure_torch_loaded(env);
    }
    return require_hooks("remote").remote_decode_tensor(dtype_code, shape, data, nbytes);
}

std::string trace_tensor_to_json(const Val& v, const TraceConfig& cfg) {
    return require_hooks("trace").trace_tensor_to_json(v, cfg);
}

// ---------------- Scheme Loader & Lazy Autoload Builtins ----------------

void register_torch_loader(EnvObj* env) {
    env->define("torch-loaded?", make_builtin("torch-loaded?",
        [](const std::vector<Val>& args, EnvObj*) -> Val {
            if (!args.empty()) throw LispError("torch-loaded?: expects 0 arguments");
            return Val::make_bool(torch_is_loaded());
        }));

    env->define("torch-load!", make_builtin("torch-load!",
        [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
            if (args.size() > 1) throw LispError("torch-load!: expects 0 or 1 path argument");
            std::string path = args.empty() ? "" : args[0].as_string()->value();
            return Val::make_bool(ensure_torch_loaded(call_env, path));
        }));

    // Used by lib/prelude.scm to install zero-overhead lazy autoload stubs for all
    // PyTorch builtins. Calling any stub loads build/liblitorch_torch.so once,
    // replaces all stubs in the root environment with the real native C++ builtins,
    // and forwards the call transparently.
    env->define("%torch-install-autoloads!", make_builtin("%torch-install-autoloads!",
        [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
            if (args.size() != 1) {
                throw LispError("%torch-install-autoloads!: expects 1 list of symbols");
            }
            EnvObj* root = root_env_of(call_env);
            if (!root) throw LispError("%torch-install-autoloads!: missing root environment");
            if (root->torch_registered()) {
                return Val::make_bool(false);
            }

            auto syms = list_to_vec(args[0], "%torch-install-autoloads!");
            for (const auto& sv : syms) {
                SymbolObj* sym = sv.is_symbol() ? sv.as_symbol()
                                                : intern_symbol(sv.as_string()->value());
                // Do not overwrite if already defined (e.g., if torch was loaded earlier).
                if (root->find_local_slot(sym) != nullptr) continue;

                auto self_ptr = std::make_shared<const BuiltinObj*>(nullptr);
                Val stub = make_builtin(sym->name(),
                    [sym, self_ptr](const std::vector<Val>& call_args, EnvObj* cenv) -> Val {
                        EnvObj* r = root_env_of(cenv);
                        ensure_torch_loaded(r);
                        Val real_fn;
                        if (!r || !r->lookup(sym, real_fn) ||
                            (real_fn.is_builtin() && real_fn.as_builtin() == *self_ptr)) {
                            throw LispError("torch-load!: symbol '" + sym->name() +
                                            "' was not defined by liblitorch_torch.so");
                        }
                        return apply_proc(real_fn, call_args, cenv);
                    });
                *self_ptr = stub.as_builtin();
                root->define_force(sym, std::move(stub));
                root->protect(sym);
            }
            return Val::make_bool(true);
        }));
}

}  // namespace litorch
