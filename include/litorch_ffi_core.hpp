#pragma once

// Lightweight C++ FFI header (no <torch/torch.h> dependency — compiles in ~0.1s).
// Used automatically by LiTorch's Lush-style C transpiler (define-native) for
// scalar/pointer/string functions; see litorch_ffi.hpp for torch::Tensor marshaling.

#include "../src/value.hpp"

#ifndef LITORCH_INIT_FN
#  define LITORCH_INIT_FN extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env)
#endif

#ifndef LITORCH_SKIP_ABI_EXPORT
extern "C" LITORCH_EXPORT const litorch::LitorchAbiInfo* litorch_abi_info() {
    static const litorch::LitorchAbiInfo kInfo = litorch::make_current_abi_info(
#if defined(LITORCH_FFI_HAS_TORCH)
        litorch::kCurrentTorchBackend, litorch::kCurrentTorchPrefix
#else
        "core", ""
#endif
    );
    return &kInfo;
}
#endif

#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace litorch {
namespace ffi {

template <typename T, typename Enable = void>
struct Marshal;

template <>
struct Marshal<Val> {
    static Val from_val(const Val& v) { return v; }
    static Val to_val(Val v) { return v; }
};

template <>
struct Marshal<bool> {
    static bool from_val(const Val& v) { return v.is_truthy(); }
    static Val to_val(bool b) { return Val::make_bool(b); }
};

template <>
struct Marshal<int> {
    static int from_val(const Val& v) { return static_cast<int>(v.as_number()); }
    static Val to_val(int n) { return Val::make_int(n); }
};

template <>
struct Marshal<int64_t> {
    static int64_t from_val(const Val& v) {
        return v.is_int() ? v.as_int() : static_cast<int64_t>(v.as_number());
    }
    static Val to_val(int64_t n) { return Val::make_int(n); }
};

template <>
struct Marshal<float> {
    static float from_val(const Val& v) { return static_cast<float>(v.as_number()); }
    static Val to_val(float f) { return Val::make_float(static_cast<double>(f)); }
};

template <>
struct Marshal<double> {
    static double from_val(const Val& v) { return v.as_number(); }
    static Val to_val(double d) { return Val::make_float(d); }
};

template <>
struct Marshal<std::string> {
    static std::string from_val(const Val& v) { return v.as_string()->value(); }
    static Val to_val(std::string s) { return make_string(std::move(s)); }
};

template <>
struct Marshal<void*> {
    static void* from_val(const Val& v) { return v.as_pointer()->ptr(); }
    static Val to_val(void* p) { return Val::adopt(new PointerObj(p, "void*")); }
};

template <typename T>
using Decay = std::decay_t<T>;

template <typename T>
struct FnTraits : public FnTraits<decltype(&T::operator())> {};

template <typename R, typename... Args>
struct FnTraits<R (*)(Args...)> {
    using Ret = R;
    using ArgsTuple = std::tuple<Decay<Args>...>;
    static constexpr size_t arity = sizeof...(Args);
};

template <typename C, typename R, typename... Args>
struct FnTraits<R (C::*)(Args...) const> {
    using Ret = R;
    using ArgsTuple = std::tuple<Decay<Args>...>;
    static constexpr size_t arity = sizeof...(Args);
};

template <typename C, typename R, typename... Args>
struct FnTraits<R (C::*)(Args...)> {
    using Ret = R;
    using ArgsTuple = std::tuple<Decay<Args>...>;
    static constexpr size_t arity = sizeof...(Args);
};

template <typename Fn, typename ArgsTuple, size_t... I>
Val invoke_cpp_fn(Fn& fn, const std::vector<Val>& args, std::index_sequence<I...>) {
    using Ret = typename FnTraits<std::decay_t<Fn>>::Ret;
    if constexpr (std::is_void_v<Ret>) {
        fn(Marshal<std::tuple_element_t<I, ArgsTuple>>::from_val(args[I])...);
        return Val::make_void();
    } else {
        auto result = fn(Marshal<std::tuple_element_t<I, ArgsTuple>>::from_val(args[I])...);
        return Marshal<Decay<Ret>>::to_val(std::move(result));
    }
}

template <typename Fn>
void register_fn(EnvObj* env, const std::string& name, Fn&& fn) {
    using Traits = FnTraits<std::decay_t<Fn>>;
    using ArgsTuple = typename Traits::ArgsTuple;
    constexpr size_t N = Traits::arity;
    auto fn_copy = std::forward<Fn>(fn);

    env->define(name, make_builtin(name, [name, fn_copy = std::move(fn_copy)](
                                             const std::vector<Val>& args, EnvObj*) mutable -> Val {
        if (args.size() != N) {
            throw LispError("C++ FFI '" + name + "': expected " + std::to_string(N) +
                            " argument(s), got " + std::to_string(args.size()));
        }
        return invoke_cpp_fn<decltype(fn_copy), ArgsTuple>(
            fn_copy, args, std::make_index_sequence<N>{});
    }));
}

inline void register_raw(EnvObj* env, const std::string& name, BuiltinFn fn) {
    env->define(name, make_builtin(name, std::move(fn)));
}

}  // namespace ffi
}  // namespace litorch
