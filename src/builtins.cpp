#include "builtins.hpp"
#include "eval.hpp"
#include "platform.hpp"
#include "gc.hpp"
#include "reader.hpp"
#include "vm.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#if !defined(_WIN32)
#  include <fcntl.h>
#  include <poll.h>
#  include <readline/history.h>
#  include <readline/readline.h>
#  include <sys/wait.h>
#  include <unistd.h>
#endif

namespace litorch {

namespace {

void check_arity(const char* name, const std::vector<Val>& args, size_t expected) {
    if (args.size() != expected) {
        throw LispError(std::string(name) + ": expected " + std::to_string(expected) +
                        " argument(s), got " + std::to_string(args.size()));
    }
}

void check_arity_range(const char* name, const std::vector<Val>& args, size_t min_n, size_t max_n) {
    if (args.size() < min_n || args.size() > max_n) {
        throw LispError(std::string(name) + ": expected " + std::to_string(min_n) + ".." +
                        std::to_string(max_n) + " argument(s), got " + std::to_string(args.size()));
    }
}

void check_min_arity(const char* name, const std::vector<Val>& args, size_t min_n) {
    if (args.size() < min_n) {
        throw LispError(std::string(name) + ": expected at least " + std::to_string(min_n) +
                        " argument(s), got " + std::to_string(args.size()));
    }
}

int64_t expect_int(const char* name, const Val& v) {
    if (!v.is_int()) {
        throw LispError(std::string(name) + ": expected integer, got " + v.type_name());
    }
    return v.as_int();
}

double expect_num(const char* name, const Val& v) {
    if (!v.is_number()) {
        throw LispError(std::string(name) + ": expected number, got " + v.type_name());
    }
    return v.as_number();
}

std::string expect_string_or_sym(const char* name, const Val& v) {
    if (v.is_string()) return v.as_string()->value();
    if (v.is_symbol()) return v.as_symbol()->name();
    throw LispError(std::string(name) + ": expected string or symbol, got " + v.type_name());
}

void def_builtin(EnvObj* env, const std::string& name, BuiltinFn fn) {
    env->define(name, make_builtin(name, std::move(fn)));
}

bool any_tensor(const std::vector<Val>& args) {
    for (const auto& a : args) {
        if (a.is_tensor()) return true;
    }
    return false;
}

inline bool checked_add_i64(int64_t a, int64_t b, int64_t& out) {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_add_overflow(a, b, &out);
#else
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return false;
    out = a + b;
    return true;
#endif
}

inline bool checked_sub_i64(int64_t a, int64_t b, int64_t& out) {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_sub_overflow(a, b, &out);
#else
    if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) return false;
    out = a - b;
    return true;
#endif
}

inline bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_mul_overflow(a, b, &out);
#else
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > 0) {
        if (b > 0) { if (a > INT64_MAX / b) return false; }
        else       { if (b < INT64_MIN / a) return false; }
    } else {
        if (b > 0) { if (a < INT64_MIN / b) return false; }
        else       { if (a < INT64_MAX / b) return false; }
    }
    out = a * b;
    return true;
#endif
}

}  // namespace

void register_builtins(EnvObj* env) {
    // ---------------- Arithmetic (Scalars + PyTorch Tensors) ----------------
    def_builtin(env, "+", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (any_tensor(args)) {
            if (args.size() == 1) return args[0];
            return tensor_reduce_op(TensorBinaryOp::Add, args, "+");
        }
        bool is_f = false;
        int64_t isum = 0;
        double fsum = 0.0;
        for (const auto& a : args) {
            if (!a.is_number()) throw LispError("+: expected number or tensor, got " + a.type_name());
            if (a.is_float()) {
                if (!is_f) { fsum = static_cast<double>(isum); is_f = true; }
                fsum += a.as_float();
            } else if (is_f) {
                fsum += static_cast<double>(a.as_int());
            } else {
                int64_t next = 0;
                if (checked_add_i64(isum, a.as_int(), next)) {
                    isum = next;
                } else {
                    fsum = static_cast<double>(isum) + static_cast<double>(a.as_int());
                    is_f = true;
                }
            }
        }
        return is_f ? Val::make_float(fsum) : Val::make_int(isum);
    });

    def_builtin(env, "*", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (any_tensor(args)) {
            if (args.size() == 1) return args[0];
            return tensor_reduce_op(TensorBinaryOp::Mul, args, "*");
        }
        bool is_f = false;
        int64_t iprod = 1;
        double fprod = 1.0;
        for (const auto& a : args) {
            if (!a.is_number()) throw LispError("*: expected number or tensor, got " + a.type_name());
            if (a.is_float()) {
                if (!is_f) { fprod = static_cast<double>(iprod); is_f = true; }
                fprod *= a.as_float();
            } else if (is_f) {
                fprod *= static_cast<double>(a.as_int());
            } else {
                int64_t next = 0;
                if (checked_mul_i64(iprod, a.as_int(), next)) {
                    iprod = next;
                } else {
                    fprod = static_cast<double>(iprod) * static_cast<double>(a.as_int());
                    is_f = true;
                }
            }
        }
        return is_f ? Val::make_float(fprod) : Val::make_int(iprod);
    });

    def_builtin(env, "-", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_min_arity("-", args, 1);
        if (any_tensor(args)) {
            if (args.size() == 1) return tensor_unary_op(TensorUnaryOp::Neg, args[0], "-");
            return tensor_reduce_op(TensorBinaryOp::Sub, args, "-");
        }
        if (args.size() == 1) {
            if (args[0].is_int()) {
                int64_t x = args[0].as_int();
                if (x == INT64_MIN) return Val::make_float(-static_cast<double>(x));
                return Val::make_int(-x);
            }
            if (args[0].is_float()) return Val::make_float(-args[0].as_float());
            throw LispError("-: expected number or tensor");
        }
        bool is_f = args[0].is_float();
        int64_t iacc = is_f ? 0 : expect_int("-", args[0]);
        double facc = is_f ? args[0].as_float() : 0.0;
        for (size_t i = 1; i < args.size(); ++i) {
            if (!args[i].is_number()) throw LispError("-: expected number or tensor");
            if (args[i].is_float()) {
                if (!is_f) { facc = static_cast<double>(iacc); is_f = true; }
                facc -= args[i].as_float();
            } else if (is_f) {
                facc -= static_cast<double>(args[i].as_int());
            } else {
                int64_t next = 0;
                if (checked_sub_i64(iacc, args[i].as_int(), next)) {
                    iacc = next;
                } else {
                    facc = static_cast<double>(iacc) - static_cast<double>(args[i].as_int());
                    is_f = true;
                }
            }
        }
        return is_f ? Val::make_float(facc) : Val::make_int(iacc);
    });

    def_builtin(env, "/", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_min_arity("/", args, 1);
        if (any_tensor(args)) {
            if (args.size() == 1) return tensor_unary_op(TensorUnaryOp::Reciprocal, args[0], "/");
            return tensor_reduce_op(TensorBinaryOp::Div, args, "/");
        }
        if (args.size() == 1) {
            double d = expect_num("/", args[0]);
            if (d == 0.0) throw LispError("/: division by zero");
            return Val::make_float(1.0 / d);
        }
        double acc = expect_num("/", args[0]);
        bool all_int = args[0].is_int();
        int64_t iacc = all_int ? args[0].as_int() : 0;
        for (size_t i = 1; i < args.size(); ++i) {
            double d = expect_num("/", args[i]);
            if (d == 0.0) throw LispError("/: division by zero");
            acc /= d;
            if (all_int && args[i].is_int()) {
                int64_t di = args[i].as_int();
                if (iacc == INT64_MIN && di == -1) {
                    all_int = false;
                } else if (iacc % di == 0) {
                    iacc /= di;
                } else {
                    all_int = false;
                }
            } else {
                all_int = false;
            }
        }
        return all_int ? Val::make_int(iacc) : Val::make_float(acc);
    });

    // PyTorch matrix multiplication operator: (@ A B ...)
    def_builtin(env, "@", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_min_arity("@", args, 2);
        return tensor_reduce_op(TensorBinaryOp::Matmul, args, "@");
    });

    // PyTorch floor division operator: (// a b ...)
    def_builtin(env, "//", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_min_arity("//", args, 2);
        if (any_tensor(args)) {
            return tensor_reduce_op(TensorBinaryOp::FloorDiv, args, "//");
        }
        bool is_f = args[0].is_float();
        int64_t iacc = is_f ? 0 : expect_int("//", args[0]);
        double facc = is_f ? args[0].as_float() : static_cast<double>(iacc);
        for (size_t i = 1; i < args.size(); ++i) {
            if (!args[i].is_number()) throw LispError("//: expected number or tensor");
            if (!is_f && args[i].is_int()) {
                int64_t b = args[i].as_int();
                if (b == 0) throw LispError("//: division by zero");
                if (iacc == INT64_MIN && b == -1) {
                    is_f = true;
                    facc = std::floor(static_cast<double>(iacc) / static_cast<double>(b));
                } else {
                    int64_t q = iacc / b;
                    int64_t r = iacc % b;
                    if (r != 0 && ((r < 0) != (b < 0))) --q;
                    iacc = q;
                    facc = static_cast<double>(iacc);
                }
            } else {
                is_f = true;
                double b = args[i].as_number();
                if (b == 0.0) throw LispError("//: division by zero");
                facc = std::floor(facc / b);
            }
        }
        return is_f ? Val::make_float(facc) : Val::make_int(iacc);
    });

    // PyTorch modulo operator (%): sign matches divisor (same as Python % / torch.remainder)
    def_builtin(env, "%", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("%", args, 2);
        if (any_tensor(args)) {
            return tensor_binary_op(TensorBinaryOp::Remainder, args[0], args[1], "%");
        }
        if (args[0].is_int() && args[1].is_int()) {
            int64_t a = args[0].as_int();
            int64_t b = args[1].as_int();
            if (b == 0) throw LispError("%: division by zero");
            if (a == INT64_MIN && b == -1) return Val::make_int(0);
            int64_t r = a % b;
            if ((r < 0 && b > 0) || (r > 0 && b < 0)) r += b;
            return Val::make_int(r);
        }
        double a = expect_num("%", args[0]);
        double b = expect_num("%", args[1]);
        if (b == 0.0) throw LispError("%: division by zero");
        double r = std::fmod(a, b);
        if ((r < 0.0 && b > 0.0) || (r > 0.0 && b < 0.0)) r += b;
        return Val::make_float(r);
    });

    def_builtin(env, "quotient", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("quotient", args, 2);
        if (any_tensor(args)) {
            return tensor_binary_op(TensorBinaryOp::TruncDiv, args[0], args[1], "quotient");
        }
        int64_t a = expect_int("quotient", args[0]);
        int64_t b = expect_int("quotient", args[1]);
        if (b == 0) throw LispError("quotient: division by zero");
        if (a == INT64_MIN && b == -1) return Val::make_float(-static_cast<double>(a));
        return Val::make_int(a / b);
    });

    def_builtin(env, "remainder", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("remainder", args, 2);
        if (any_tensor(args)) {
            return tensor_binary_op(TensorBinaryOp::Fmod, args[0], args[1], "remainder");
        }
        int64_t a = expect_int("remainder", args[0]);
        int64_t b = expect_int("remainder", args[1]);
        if (b == 0) throw LispError("remainder: division by zero");
        if (a == INT64_MIN && b == -1) return Val::make_int(0);
        return Val::make_int(a % b);
    });

    def_builtin(env, "modulo", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("modulo", args, 2);
        if (any_tensor(args)) {
            return tensor_binary_op(TensorBinaryOp::Remainder, args[0], args[1], "modulo");
        }
        int64_t a = expect_int("modulo", args[0]);
        int64_t b = expect_int("modulo", args[1]);
        if (b == 0) throw LispError("modulo: division by zero");
        if (a == INT64_MIN && b == -1) return Val::make_int(0);
        int64_t r = a % b;
        if ((r < 0 && b > 0) || (r > 0 && b < 0)) r += b;
        return Val::make_int(r);
    });

    def_builtin(env, "abs", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("abs", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Abs, args[0], "abs");
        if (args[0].is_int()) {
            int64_t x = args[0].as_int();
            if (x == INT64_MIN) return Val::make_float(-static_cast<double>(x));
            return Val::make_int(x < 0 ? -x : x);
        }
        return Val::make_float(std::fabs(expect_num("abs", args[0])));
    });

    def_builtin(env, "min", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_min_arity("min", args, 1);
        if (any_tensor(args)) {
            if (args.size() == 1) return tensor_global_min(args[0], "min");
            return tensor_reduce_op(TensorBinaryOp::Min, args, "min");
        }
        Val best = args[0];
        double best_v = expect_num("min", best);
        bool any_f = best.is_float();
        for (size_t i = 1; i < args.size(); ++i) {
            double v = expect_num("min", args[i]);
            if (args[i].is_float()) any_f = true;
            if (v < best_v) { best_v = v; best = args[i]; }
        }
        return any_f ? Val::make_float(best_v) : best;
    });

    def_builtin(env, "max", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_min_arity("max", args, 1);
        if (any_tensor(args)) {
            if (args.size() == 1) return tensor_global_max(args[0], "max");
            return tensor_reduce_op(TensorBinaryOp::Max, args, "max");
        }
        Val best = args[0];
        double best_v = expect_num("max", best);
        bool any_f = best.is_float();
        for (size_t i = 1; i < args.size(); ++i) {
            double v = expect_num("max", args[i]);
            if (args[i].is_float()) any_f = true;
            if (v > best_v) { best_v = v; best = args[i]; }
        }
        return any_f ? Val::make_float(best_v) : best;
    });

    auto pow_impl = [](const char* name) {
        return [name](const std::vector<Val>& args, EnvObj*) -> Val {
            check_arity(name, args, 2);
            if (any_tensor(args)) {
                return tensor_binary_op(TensorBinaryOp::Pow, args[0], args[1], name);
            }
            if (args[0].is_int() && args[1].is_int() && args[1].as_int() >= 0) {
                int64_t base = args[0].as_int();
                int64_t exp = args[1].as_int();
                int64_t res = 1;
                while (exp > 0) {
                    if (exp & 1) res *= base;
                    base *= base;
                    exp >>= 1;
                }
                return Val::make_int(res);
            }
            return Val::make_float(std::pow(expect_num(name, args[0]), expect_num(name, args[1])));
        };
    };
    def_builtin(env, "expt", pow_impl("expt"));
    def_builtin(env, "**", pow_impl("**"));

    def_builtin(env, "sqrt", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("sqrt", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Sqrt, args[0], "sqrt");
        return Val::make_float(std::sqrt(expect_num("sqrt", args[0])));
    });
    def_builtin(env, "exp", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("exp", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Exp, args[0], "exp");
        return Val::make_float(std::exp(expect_num("exp", args[0])));
    });
    def_builtin(env, "log", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("log", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Log, args[0], "log");
        return Val::make_float(std::log(expect_num("log", args[0])));
    });
    def_builtin(env, "sin", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("sin", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Sin, args[0], "sin");
        return Val::make_float(std::sin(expect_num("sin", args[0])));
    });
    def_builtin(env, "cos", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("cos", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Cos, args[0], "cos");
        return Val::make_float(std::cos(expect_num("cos", args[0])));
    });
    def_builtin(env, "tan", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("tan", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Tan, args[0], "tan");
        return Val::make_float(std::tan(expect_num("tan", args[0])));
    });
    def_builtin(env, "asin", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("asin", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Asin, args[0], "asin");
        return Val::make_float(std::asin(expect_num("asin", args[0])));
    });
    def_builtin(env, "acos", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("acos", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Acos, args[0], "acos");
        return Val::make_float(std::acos(expect_num("acos", args[0])));
    });
    def_builtin(env, "atan", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("atan", args, 1, 2);
        if (args.size() == 1) {
            if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Atan, args[0], "atan");
            return Val::make_float(std::atan(expect_num("atan", args[0])));
        }
        if (any_tensor(args)) return tensor_binary_op(TensorBinaryOp::Atan2, args[0], args[1], "atan");
        return Val::make_float(std::atan2(expect_num("atan", args[0]), expect_num("atan", args[1])));
    });
    def_builtin(env, "sinh", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("sinh", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Sinh, args[0], "sinh");
        return Val::make_float(std::sinh(expect_num("sinh", args[0])));
    });
    def_builtin(env, "cosh", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("cosh", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Cosh, args[0], "cosh");
        return Val::make_float(std::cosh(expect_num("cosh", args[0])));
    });
    def_builtin(env, "tanh", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("tanh", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Tanh, args[0], "tanh");
        return Val::make_float(std::tanh(expect_num("tanh", args[0])));
    });
    def_builtin(env, "floor", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("floor", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Floor, args[0], "floor");
        if (args[0].is_int()) return args[0];
        return Val::make_int(static_cast<int64_t>(std::floor(expect_num("floor", args[0]))));
    });
    def_builtin(env, "ceiling", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("ceiling", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Ceil, args[0], "ceiling");
        if (args[0].is_int()) return args[0];
        return Val::make_int(static_cast<int64_t>(std::ceil(expect_num("ceiling", args[0]))));
    });
    def_builtin(env, "round", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("round", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Round, args[0], "round");
        if (args[0].is_int()) return args[0];
        return Val::make_int(static_cast<int64_t>(std::llround(expect_num("round", args[0]))));
    });
    def_builtin(env, "trunc", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("trunc", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::Trunc, args[0], "trunc");
        if (args[0].is_int()) return args[0];
        return Val::make_int(static_cast<int64_t>(std::trunc(expect_num("trunc", args[0]))));
    });
    def_builtin(env, "exact->inexact", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("exact->inexact", args, 1);
        return Val::make_float(expect_num("exact->inexact", args[0]));
    });
    def_builtin(env, "inexact->exact", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("inexact->exact", args, 1);
        return Val::make_int(static_cast<int64_t>(expect_num("inexact->exact", args[0])));
    });

    // Numeric & Tensor comparisons (variadic chain, per R5RS; elementwise Bool Tensor for Tensors)
    auto make_cmp = [](const char* name, TensorBinaryOp top, auto pred) {
        return [name, top, pred](const std::vector<Val>& args, EnvObj*) -> Val {
            check_min_arity(name, args, 2);
            if (any_tensor(args)) {
                return tensor_cmp_chain(top, args, name);
            }
            for (size_t i = 0; i + 1 < args.size(); ++i) {
                double a = expect_num(name, args[i]);
                double b = expect_num(name, args[i + 1]);
                if (!pred(a, b)) return Val::make_bool(false);
            }
            return Val::make_bool(true);
        };
    };
    def_builtin(env, "=",  make_cmp("=",  TensorBinaryOp::Eq, [](double a, double b) { return a == b; }));
    def_builtin(env, "!=", make_cmp("!=", TensorBinaryOp::Ne, [](double a, double b) { return a != b; }));
    def_builtin(env, "<",  make_cmp("<",  TensorBinaryOp::Lt, [](double a, double b) { return a < b; }));
    def_builtin(env, ">",  make_cmp(">",  TensorBinaryOp::Gt, [](double a, double b) { return a > b; }));
    def_builtin(env, "<=", make_cmp("<=", TensorBinaryOp::Le, [](double a, double b) { return a <= b; }));
    def_builtin(env, ">=", make_cmp(">=", TensorBinaryOp::Ge, [](double a, double b) { return a >= b; }));

    // Bitwise & elementwise boolean-mask operators (matching PyTorch &, |, ^, ~, <<, >>)
    def_builtin(env, "&", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_min_arity("&", args, 2);
        if (any_tensor(args)) return tensor_reduce_op(TensorBinaryOp::BitwiseAnd, args, "&");
        if (args[0].is_bool()) {
            bool acc = args[0].as_bool();
            for (size_t i = 1; i < args.size(); ++i) {
                if (!args[i].is_bool()) throw LispError("&: expected boolean, integer, or tensor");
                acc = acc && args[i].as_bool();
            }
            return Val::make_bool(acc);
        }
        int64_t acc = expect_int("&", args[0]);
        for (size_t i = 1; i < args.size(); ++i) acc &= expect_int("&", args[i]);
        return Val::make_int(acc);
    });
    def_builtin(env, "|", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_min_arity("|", args, 2);
        if (any_tensor(args)) return tensor_reduce_op(TensorBinaryOp::BitwiseOr, args, "|");
        if (args[0].is_bool()) {
            bool acc = args[0].as_bool();
            for (size_t i = 1; i < args.size(); ++i) {
                if (!args[i].is_bool()) throw LispError("|: expected boolean, integer, or tensor");
                acc = acc || args[i].as_bool();
            }
            return Val::make_bool(acc);
        }
        int64_t acc = expect_int("|", args[0]);
        for (size_t i = 1; i < args.size(); ++i) acc |= expect_int("|", args[i]);
        return Val::make_int(acc);
    });
    def_builtin(env, "^", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_min_arity("^", args, 2);
        if (any_tensor(args)) return tensor_reduce_op(TensorBinaryOp::BitwiseXor, args, "^");
        if (args[0].is_bool()) {
            bool acc = args[0].as_bool();
            for (size_t i = 1; i < args.size(); ++i) {
                if (!args[i].is_bool()) throw LispError("^: expected boolean, integer, or tensor");
                acc = (acc != args[i].as_bool());
            }
            return Val::make_bool(acc);
        }
        int64_t acc = expect_int("^", args[0]);
        for (size_t i = 1; i < args.size(); ++i) acc ^= expect_int("^", args[i]);
        return Val::make_int(acc);
    });
    def_builtin(env, "~", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("~", args, 1);
        if (args[0].is_tensor()) return tensor_unary_op(TensorUnaryOp::BitwiseNot, args[0], "~");
        if (args[0].is_bool()) return Val::make_bool(!args[0].as_bool());
        return Val::make_int(~expect_int("~", args[0]));
    });
    def_builtin(env, "<<", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("<<", args, 2);
        if (any_tensor(args)) return tensor_binary_op(TensorBinaryOp::BitwiseLshift, args[0], args[1], "<<");
        return Val::make_int(expect_int("<<", args[0]) << expect_int("<<", args[1]));
    });
    def_builtin(env, ">>", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity(">>", args, 2);
        if (any_tensor(args)) return tensor_binary_op(TensorBinaryOp::BitwiseRshift, args[0], args[1], ">>");
        return Val::make_int(expect_int(">>", args[0]) >> expect_int(">>", args[1]));
    });

    def_builtin(env, "zero?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("zero?", args, 1);
        return Val::make_bool(expect_num("zero?", args[0]) == 0.0);
    });
    def_builtin(env, "positive?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("positive?", args, 1);
        return Val::make_bool(expect_num("positive?", args[0]) > 0.0);
    });
    def_builtin(env, "negative?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("negative?", args, 1);
        return Val::make_bool(expect_num("negative?", args[0]) < 0.0);
    });
    def_builtin(env, "even?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("even?", args, 1);
        return Val::make_bool((expect_int("even?", args[0]) % 2) == 0);
    });
    def_builtin(env, "odd?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("odd?", args, 1);
        return Val::make_bool((expect_int("odd?", args[0]) % 2) != 0);
    });

    // ---------------- Equivalence & Type Predicates ----------------
    def_builtin(env, "eq?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("eq?", args, 2);
        return Val::make_bool(args[0].eq(args[1]));
    });
    def_builtin(env, "eqv?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("eqv?", args, 2);
        return Val::make_bool(args[0].eqv(args[1]));
    });
    def_builtin(env, "equal?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("equal?", args, 2);
        return Val::make_bool(args[0].equal(args[1]));
    });
    def_builtin(env, "not", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("not", args, 1);
        return Val::make_bool(!args[0].is_truthy());
    });
    def_builtin(env, "null?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("null?", args, 1);
        return Val::make_bool(args[0].is_nil());
    });
    def_builtin(env, "boolean?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("boolean?", args, 1);
        return Val::make_bool(args[0].is_bool());
    });
    def_builtin(env, "number?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("number?", args, 1);
        return Val::make_bool(args[0].is_number());
    });
    def_builtin(env, "integer?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("integer?", args, 1);
        return Val::make_bool(args[0].is_int());
    });
    def_builtin(env, "real?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("real?", args, 1);
        return Val::make_bool(args[0].is_number());
    });
    def_builtin(env, "char?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("char?", args, 1);
        return Val::make_bool(args[0].is_char());
    });
    def_builtin(env, "symbol?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("symbol?", args, 1);
        return Val::make_bool(args[0].is_symbol());
    });
    def_builtin(env, "string?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("string?", args, 1);
        return Val::make_bool(args[0].is_string());
    });
    def_builtin(env, "pair?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("pair?", args, 1);
        return Val::make_bool(args[0].is_cons());
    });
    def_builtin(env, "list?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("list?", args, 1);
        return Val::make_bool(is_proper_list(args[0]));
    });
    def_builtin(env, "vector?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("vector?", args, 1);
        return Val::make_bool(args[0].is_vector());
    });
    def_builtin(env, "dict?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("dict?", args, 1);
        return Val::make_bool(args[0].is_dict());
    });
    def_builtin(env, "procedure?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("procedure?", args, 1);
        return Val::make_bool(args[0].is_procedure());
    });
    def_builtin(env, "tensor?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("tensor?", args, 1);
        return Val::make_bool(args[0].is_tensor());
    });
    def_builtin(env, "pointer?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("pointer?", args, 1);
        return Val::make_bool(args[0].is_pointer());
    });
    def_builtin(env, "type-of", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("type-of", args, 1);
        return make_symbol(args[0].type_name());
    });

    // ---------------- Pairs & Lists ----------------
    def_builtin(env, "cons", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("cons", args, 2);
        return make_cons(args[0], args[1]);
    });
    def_builtin(env, "car", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("car", args, 1);
        return args[0].as_cons()->car();
    });
    def_builtin(env, "cdr", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("cdr", args, 1);
        return args[0].as_cons()->cdr();
    });
    def_builtin(env, "set-car!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("set-car!", args, 2);
        args[0].as_cons()->set_car(args[1]);
        return Val::make_void();
    });
    def_builtin(env, "set-cdr!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("set-cdr!", args, 2);
        args[0].as_cons()->set_cdr(args[1]);
        return Val::make_void();
    });
    def_builtin(env, "list", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return vec_to_list(args);
    });
    def_builtin(env, "length", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("length", args, 1);
        return Val::make_int(static_cast<int64_t>(list_length(args[0])));
    });
    def_builtin(env, "append", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty()) return Val::nil();
        std::vector<Val> all;
        for (size_t i = 0; i + 1 < args.size(); ++i) {
            auto v = list_to_vec(args[i], "append");
            all.insert(all.end(), v.begin(), v.end());
        }
        Val res = args.back();
        for (auto it = all.rbegin(); it != all.rend(); ++it) {
            res = make_cons(*it, std::move(res));
        }
        return res;
    });
    def_builtin(env, "reverse", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("reverse", args, 1);
        auto v = list_to_vec(args[0], "reverse");
        std::reverse(v.begin(), v.end());
        return vec_to_list(v);
    });
    def_builtin(env, "list-ref", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("list-ref", args, 2);
        int64_t idx = expect_int("list-ref", args[1]);
        if (idx < 0) throw LispError("list-ref: negative index");
        Val cur = args[0];
        for (int64_t i = 0; i < idx; ++i) {
            if (!cur.is_cons()) throw LispError("list-ref: index out of bounds");
            cur = cur.as_cons()->cdr();
        }
        if (!cur.is_cons()) throw LispError("list-ref: index out of bounds");
        return cur.as_cons()->car();
    });
    def_builtin(env, "list-tail", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("list-tail", args, 2);
        int64_t k = expect_int("list-tail", args[1]);
        if (k < 0) throw LispError("list-tail: negative index");
        Val cur = args[0];
        for (int64_t i = 0; i < k; ++i) {
            if (!cur.is_cons()) throw LispError("list-tail: index out of bounds");
            cur = cur.as_cons()->cdr();
        }
        return cur;
    });
    def_builtin(env, "range", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("range", args, 1, 3);
        int64_t start = 0, end = 0, step = 1;
        if (args.size() == 1) {
            end = expect_int("range", args[0]);
        } else if (args.size() == 2) {
            start = expect_int("range", args[0]);
            end = expect_int("range", args[1]);
        } else {
            start = expect_int("range", args[0]);
            end = expect_int("range", args[1]);
            step = expect_int("range", args[2]);
        }
        if (step == 0) throw LispError("range: step cannot be 0");
        std::vector<Val> out;
        if (step > 0) {
            for (int64_t i = start; i < end; i += step) out.push_back(Val::make_int(i));
        } else {
            for (int64_t i = start; i > end; i += step) out.push_back(Val::make_int(i));
        }
        return vec_to_list(out);
    });

    // Higher-order list primitives
    def_builtin(env, "apply", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_min_arity("apply", args, 2);
        std::vector<Val> call_args;
        for (size_t i = 1; i + 1 < args.size(); ++i) {
            call_args.push_back(args[i]);
        }
        auto tail = list_to_vec(args.back(), "apply");
        call_args.insert(call_args.end(), tail.begin(), tail.end());
        return apply_proc(args[0], call_args, call_env);
    });

    def_builtin(env, "map", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_min_arity("map", args, 2);
        std::vector<std::vector<Val>> lists;
        size_t min_len = SIZE_MAX;
        for (size_t i = 1; i < args.size(); ++i) {
            auto v = list_to_vec(args[i], "map");
            min_len = std::min(min_len, v.size());
            lists.push_back(std::move(v));
        }
        std::vector<Val> results;
        results.reserve(min_len);
        std::vector<Val> call_args(lists.size());
        for (size_t i = 0; i < min_len; ++i) {
            for (size_t j = 0; j < lists.size(); ++j) call_args[j] = lists[j][i];
            results.push_back(apply_proc(args[0], call_args, call_env));
        }
        return vec_to_list(results);
    });

    def_builtin(env, "for-each", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_min_arity("for-each", args, 2);
        std::vector<std::vector<Val>> lists;
        size_t min_len = SIZE_MAX;
        for (size_t i = 1; i < args.size(); ++i) {
            auto v = list_to_vec(args[i], "for-each");
            min_len = std::min(min_len, v.size());
            lists.push_back(std::move(v));
        }
        std::vector<Val> call_args(lists.size());
        for (size_t i = 0; i < min_len; ++i) {
            for (size_t j = 0; j < lists.size(); ++j) call_args[j] = lists[j][i];
            (void)apply_proc(args[0], call_args, call_env);
        }
        return Val::make_void();
    });

    def_builtin(env, "filter", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_arity("filter", args, 2);
        auto items = list_to_vec(args[1], "filter");
        std::vector<Val> out;
        for (const auto& it : items) {
            if (apply_proc(args[0], {it}, call_env).is_truthy()) {
                out.push_back(it);
            }
        }
        return vec_to_list(out);
    });

    def_builtin(env, "fold-left", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_arity("fold-left", args, 3);
        Val acc = args[1];
        auto items = list_to_vec(args[2], "fold-left");
        for (const auto& it : items) {
            acc = apply_proc(args[0], {acc, it}, call_env);
        }
        return acc;
    });

    def_builtin(env, "fold-right", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_arity("fold-right", args, 3);
        Val acc = args[1];
        auto items = list_to_vec(args[2], "fold-right");
        for (auto it = items.rbegin(); it != items.rend(); ++it) {
            acc = apply_proc(args[0], {*it, acc}, call_env);
        }
        return acc;
    });

    // ---------------- Vectors ----------------
    def_builtin(env, "make-vector", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("make-vector", args, 1, 2);
        int64_t n = expect_int("make-vector", args[0]);
        if (n < 0) throw LispError("make-vector: negative size");
        Val fill = (args.size() == 2) ? args[1] : Val::make_int(0);
        return make_vector(std::vector<Val>(static_cast<size_t>(n), fill));
    });
    def_builtin(env, "vector", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return make_vector(args);
    });
    def_builtin(env, "vector-length", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("vector-length", args, 1);
        return Val::make_int(static_cast<int64_t>(args[0].as_vector()->elems().size()));
    });
    def_builtin(env, "vector-ref", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("vector-ref", args, 2);
        const auto& v = args[0].as_vector()->elems();
        int64_t idx = expect_int("vector-ref", args[1]);
        if (idx < 0 || static_cast<size_t>(idx) >= v.size()) {
            throw LispError("vector-ref: index out of bounds");
        }
        return v[static_cast<size_t>(idx)];
    });
    def_builtin(env, "vector-set!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("vector-set!", args, 3);
        auto& v = args[0].as_vector()->elems_mut();
        int64_t idx = expect_int("vector-set!", args[1]);
        if (idx < 0 || static_cast<size_t>(idx) >= v.size()) {
            throw LispError("vector-set!: index out of bounds");
        }
        v[static_cast<size_t>(idx)] = args[2];
        return Val::make_void();
    });
    def_builtin(env, "vector->list", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("vector->list", args, 1);
        return vec_to_list(args[0].as_vector()->elems());
    });
    def_builtin(env, "list->vector", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("list->vector", args, 1);
        return make_vector(list_to_vec(args[0], "list->vector"));
    });

    // ---------------- Dictionaries ----------------
    def_builtin(env, "make-dict", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() % 2 != 0) throw LispError("make-dict: expects even number of key/value args");
        Val d = make_dict();
        auto& m = d.as_dict()->map();
        for (size_t i = 0; i < args.size(); i += 2) {
            m[args[i]] = args[i + 1];
        }
        return d;
    });
    def_builtin(env, "dict-ref", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("dict-ref", args, 2, 3);
        const auto& m = args[0].as_dict()->map();
        auto it = m.find(args[1]);
        if (it != m.end()) return it->second;
        if (args.size() == 3) return args[2];
        throw LispError("dict-ref: key not found: " + args[1].to_repr());
    });
    def_builtin(env, "dict-set!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("dict-set!", args, 3);
        args[0].as_dict()->map()[args[1]] = args[2];
        return Val::make_void();
    });
    def_builtin(env, "dict-has?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("dict-has?", args, 2);
        const auto& m = args[0].as_dict()->map();
        return Val::make_bool(m.count(args[1]) > 0);
    });
    def_builtin(env, "dict-delete!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("dict-delete!", args, 2);
        args[0].as_dict()->map().erase(args[1]);
        return Val::make_void();
    });
    def_builtin(env, "dict-keys", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("dict-keys", args, 1);
        std::vector<Val> keys;
        const auto& m = args[0].as_dict()->map();
        keys.reserve(m.size());
        for (const auto& kv : m) {
            keys.push_back(kv.first);
        }
        return vec_to_list(keys);
    });
    def_builtin(env, "dict-length", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("dict-length", args, 1);
        return Val::make_int(static_cast<int64_t>(args[0].as_dict()->map().size()));
    });

    // ---------------- Strings & Symbols ----------------
    def_builtin(env, "string-length", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("string-length", args, 1);
        return Val::make_int(static_cast<int64_t>(args[0].as_string()->value().size()));
    });
    def_builtin(env, "string-ref", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("string-ref", args, 2);
        const auto& s = args[0].as_string()->value();
        int64_t i = expect_int("string-ref", args[1]);
        if (i < 0 || static_cast<size_t>(i) >= s.size()) throw LispError("string-ref: out of bounds");
        return Val::make_char(s[static_cast<size_t>(i)]);
    });
    def_builtin(env, "string-append", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::string out;
        for (const auto& a : args) out += a.as_string()->value();
        return make_string(std::move(out));
    });
    def_builtin(env, "substring", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("substring", args, 2, 3);
        const auto& s = args[0].as_string()->value();
        int64_t start = expect_int("substring", args[1]);
        int64_t end = (args.size() == 3) ? expect_int("substring", args[2]) : static_cast<int64_t>(s.size());
        if (start < 0 || end < start || static_cast<size_t>(end) > s.size()) {
            throw LispError("substring: invalid range");
        }
        return make_string(s.substr(static_cast<size_t>(start), static_cast<size_t>(end - start)));
    });
    def_builtin(env, "string=?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("string=?", args, 2);
        return Val::make_bool(args[0].as_string()->value() == args[1].as_string()->value());
    });
    def_builtin(env, "string<?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("string<?", args, 2);
        return Val::make_bool(args[0].as_string()->value() < args[1].as_string()->value());
    });
    def_builtin(env, "string->symbol", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("string->symbol", args, 1);
        return make_symbol(args[0].as_string()->value());
    });
    def_builtin(env, "symbol->string", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("symbol->string", args, 1);
        return make_string(args[0].as_symbol()->name());
    });
    def_builtin(env, "number->string", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("number->string", args, 1);
        if (!args[0].is_number()) throw LispError("number->string: expected number");
        return make_string(args[0].to_repr());
    });
    def_builtin(env, "string->number", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("string->number", args, 1);
        Val v = read_one(args[0].as_string()->value());
        return v.is_number() ? v : Val::make_bool(false);
    });
    def_builtin(env, "format", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_min_arity("format", args, 1);
        const std::string& fmt = args[0].as_string()->value();
        std::string out;
        size_t arg_idx = 1;
        for (size_t i = 0; i < fmt.size(); ++i) {
            if (fmt[i] == '~' && i + 1 < fmt.size()) {
                char spec = fmt[++i];
                if (spec == '~') {
                    out.push_back('~');
                } else if (spec == '%') {
                    out.push_back('\n');
                } else if (spec == 'a' || spec == 'A') {
                    if (arg_idx >= args.size()) throw LispError("format: not enough arguments");
                    out += args[arg_idx++].to_display();
                } else if (spec == 's' || spec == 'S') {
                    if (arg_idx >= args.size()) throw LispError("format: not enough arguments");
                    out += args[arg_idx++].to_repr();
                } else {
                    out.push_back('~');
                    out.push_back(spec);
                }
            } else {
                out.push_back(fmt[i]);
            }
        }
        return make_string(std::move(out));
    });

    // ---------------- I/O, Eval & Control ----------------
    def_builtin(env, "display", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("display", args, 1);
        std::cout << args[0].to_display() << std::flush;
        return Val::make_void();
    });
    def_builtin(env, "write", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("write", args, 1);
        std::cout << args[0].to_repr() << std::flush;
        return Val::make_void();
    });
    def_builtin(env, "newline", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("newline", args, 0);
        std::cout << '\n' << std::flush;
        return Val::make_void();
    });
    def_builtin(env, "println", [](const std::vector<Val>& args, EnvObj*) -> Val {
        for (size_t i = 0; i < args.size(); ++i) {
            if (i > 0) std::cout << ' ';
            std::cout << args[i].to_display();
        }
        std::cout << '\n' << std::flush;
        return Val::make_void();
    });
    def_builtin(env, "read-line", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("read-line", args, 0, 1);
        std::string prompt = args.empty() ? "" : args[0].to_display();
#if !defined(_WIN32)
        if (stdin_is_tty()) {
            char* raw = ::readline(prompt.c_str());
            if (!raw) return Val::make_bool(false);
            std::string line(raw);
            if (!line.empty()) ::add_history(raw);
            std::free(raw);
            return make_string(std::move(line));
        }
#endif
        if (!prompt.empty()) std::cout << prompt << std::flush;
        std::string line;
        if (!std::getline(std::cin, line)) return Val::make_bool(false);
        return make_string(std::move(line));
    });
    def_builtin(env, "error", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::ostringstream oss;
        for (size_t i = 0; i < args.size(); ++i) {
            if (i > 0) oss << " ";
            oss << args[i].to_display();
        }
        throw LispError(oss.str().empty() ? "error" : oss.str());
    });
    def_builtin(env, "assert", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("assert", args, 1, 2);
        if (!args[0].is_truthy()) {
            std::string msg = (args.size() == 2) ? args[1].to_display() : "assertion failed";
            throw LispError("AssertionError: " + msg);
        }
        return Val::make_bool(true);
    });
    def_builtin(env, "eval", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_arity_range("eval", args, 1, 2);
        Rc<EnvObj> target = (args.size() == 2) ? Rc<EnvObj>::borrow(args[1].as_env())
                                               : Rc<EnvObj>::borrow(call_env);
        return eval(args[0], std::move(target));
    });
    def_builtin(env, "read-string", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("read-string", args, 1);
        return read_one(args[0].as_string()->value());
    });
    def_builtin(env, "read-all-string", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("read-all-string", args, 1);
        const std::string& src = args[0].as_string()->value();
        int bal = check_parens_balance(src);
        if (bal > 0) throw LispError("read-all-string: unclosed delimiter '(' or '['");
        if (bal < 0) throw LispError("read-all-string: unexpected closing delimiter");
        return vec_to_list(read_all(src, "<read-all-string>"));
    });
    def_builtin(env, "%compile-context", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("%compile-context", args, 0);
        return vm_current_compile_context();
    });
    def_builtin(env, "load", [env](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_arity("load", args, 1);
        // When inside a module load (`%load-in-module`), evaluate nested `(load ...)`
        // calls into that active module environment; otherwise evaluate into root global env.
        if (EnvObj* active = current_load_env()) {
            return load_file(args[0].as_string()->value(), Rc<EnvObj>::borrow(active));
        }
        EnvObj* root = call_env ? call_env : env;
        while (root && root->parent()) root = root->parent();
        return load_file(args[0].as_string()->value(), Rc<EnvObj>::borrow(root));
    });
    def_builtin(env, "read-file", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("read-file", args, 1);
        std::ifstream ifs(args[0].as_string()->value());
        if (!ifs) throw LispError("read-file: cannot open " + args[0].as_string()->value());
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return make_string(oss.str());
    });
    def_builtin(env, "write-file", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("write-file", args, 2);
        std::ofstream ofs(args[0].as_string()->value());
        if (!ofs) throw LispError("write-file: cannot open " + args[0].as_string()->value());
        ofs << args[1].as_string()->value();
        return Val::make_void();
    });
    def_builtin(env, "time-ms", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("time-ms", args, 0);
        using namespace std::chrono;
        double ms = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
        return Val::make_float(ms);
    });
    def_builtin(env, "send", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_min_arity("send", args, 2);
        std::vector<Val> msg(args.begin() + 1, args.end());
        return apply_proc(args[0], msg, call_env);
    });

    // ---------------- Object / Class System Builtins ----------------
    def_builtin(env, "class?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("class?", args, 1);
        return Val::make_bool(args[0].is_class());
    });
    def_builtin(env, "instance?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("instance?", args, 1);
        return Val::make_bool(args[0].is_instance());
    });
    def_builtin(env, "is-a?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("is-a?", args, 2);
        if (!args[0].is_instance()) return Val::make_bool(false);
        return Val::make_bool(args[0].as_instance()->is_a(args[1].as_class()));
    });
    def_builtin(env, "subclass?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("subclass?", args, 2);
        return Val::make_bool(args[0].as_class()->is_subclass_of(args[1].as_class()));
    });
    def_builtin(env, "class-of", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("class-of", args, 1);
        return Val::borrow(args[0].as_instance()->cls());
    });
    def_builtin(env, "class-name", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("class-name", args, 1);
        return make_symbol(args[0].as_class()->name());
    });
    def_builtin(env, "class-parent", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("class-parent", args, 1);
        ClassObj* p = args[0].as_class()->parent();
        return p ? Val::borrow(p) : Val::nil();
    });
    def_builtin(env, "class-fields", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("class-fields", args, 1);
        auto fs = args[0].as_class()->all_fields();
        std::vector<Val> out;
        out.reserve(fs.size());
        for (const auto& f : fs) out.push_back(Val::borrow(f.name));
        return vec_to_list(out);
    });
    def_builtin(env, "class-methods", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("class-methods", args, 1);
        auto ms = args[0].as_class()->all_method_names();
        std::vector<Val> out;
        out.reserve(ms.size());
        for (SymbolObj* m : ms) out.push_back(Val::borrow(m));
        return vec_to_list(out);
    });

    auto make_inst_fn = [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_min_arity("new", args, 1);
        ClassObj* cls = args[0].as_class();
        std::vector<Val> ctor_args(args.begin() + 1, args.end());
        return instantiate_class(cls, ctor_args, call_env);
    };
    def_builtin(env, "new", make_inst_fn);
    def_builtin(env, "make", make_inst_fn);

    def_builtin(env, "field", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("field", args, 2);
        return args[0].as_instance()->get_field(args[1].as_symbol());
    });
    def_builtin(env, "get-field", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("get-field", args, 2);
        return args[0].as_instance()->get_field(args[1].as_symbol());
    });
    def_builtin(env, "set-field!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("set-field!", args, 3);
        args[0].as_instance()->set_field(args[1].as_symbol(), args[2]);
        return Val::make_void();
    });
    def_builtin(env, "has-field?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("has-field?", args, 2);
        if (!args[0].is_instance()) return Val::make_bool(false);
        return Val::make_bool(args[0].as_instance()->has_field(args[1].as_symbol()));
    });
    def_builtin(env, "responds-to?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("responds-to?", args, 2);
        if (!args[0].is_instance()) return Val::make_bool(false);
        return Val::make_bool(args[0].as_instance()->cls()->lookup_method(args[1].as_symbol()) != nullptr);
    });
    def_builtin(env, "class-add-method!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("class-add-method!", args, 3);
        ClassObj* cls = args[0].as_class();
        SymbolObj* mname = args[1].as_symbol();
        cls->add_method(mname, args[2], false);  // raw (lambda (self args...) ...)
        return Val::make_void();
    });

    // ---------------- Reference-Count GC Introspection & Control ----------------
    def_builtin(env, "gc-stats", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("gc-stats", args, 0);
        // Pre-intern keys before snapshotting stats so the first call doesn't shift live_objects.
        static SymbolObj* s_total_allocs      = intern_symbol("total-allocs");
        static SymbolObj* s_total_frees       = intern_symbol("total-frees");
        static SymbolObj* s_live_objects      = intern_symbol("live-objects");
        static SymbolObj* s_peak_live         = intern_symbol("peak-live-objects");
        static SymbolObj* s_cycle_collections = intern_symbol("cycle-collections");
        static SymbolObj* s_cycles_freed      = intern_symbol("cycles-freed");
        static SymbolObj* s_purple_count      = intern_symbol("purple-count");
        static SymbolObj* s_auto_cycle        = intern_symbol("auto-cycle-collect");
        static SymbolObj* s_cycle_threshold   = intern_symbol("cycle-threshold");
        const GcStats& s = GcRuntime::instance().stats();
        Val d = make_dict();
        auto* dm = d.as_dict();
        dm->set(Val::borrow(s_total_allocs),      Val::make_int(static_cast<int64_t>(s.total_allocs)));
        dm->set(Val::borrow(s_total_frees),       Val::make_int(static_cast<int64_t>(s.total_frees)));
        dm->set(Val::borrow(s_live_objects),      Val::make_int(static_cast<int64_t>(s.live_objects)));
        dm->set(Val::borrow(s_peak_live),         Val::make_int(static_cast<int64_t>(s.peak_live_objects)));
        dm->set(Val::borrow(s_cycle_collections), Val::make_int(static_cast<int64_t>(s.cycle_collections)));
        dm->set(Val::borrow(s_cycles_freed),      Val::make_int(static_cast<int64_t>(s.cycles_freed)));
        dm->set(Val::borrow(s_purple_count),      Val::make_int(static_cast<int64_t>(s.purple_count)));
        dm->set(Val::borrow(s_auto_cycle),        Val::make_bool(s.auto_cycle_collect));
        dm->set(Val::borrow(s_cycle_threshold),   Val::make_int(static_cast<int64_t>(s.cycle_threshold)));
        return d;
    });

    def_builtin(env, "rc-count", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("rc-count", args, 1);
        if (!args[0].is_heap()) {
            return Val::make_int(0);  // immediate value (no heap allocation)
        }
        // Subtract 1 for the temporary argument copy held in `args[0]`.
        int64_t rc = args[0].as_heap()->refcount() - 1;
        return Val::make_int(rc < 0 ? 0 : rc);
    });

    def_builtin(env, "gc-collect-cycles", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("gc-collect-cycles", args, 0);
        uint64_t freed = GcRuntime::instance().collect_cycles();
        return Val::make_int(static_cast<int64_t>(freed));
    });

    def_builtin(env, "gc-set-auto-cycle!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("gc-set-auto-cycle!", args, 1);
        GcRuntime::instance().set_auto_cycle_collect(args[0].is_truthy());
        return Val::make_void();
    });

    def_builtin(env, "gc-set-cycle-threshold!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("gc-set-cycle-threshold!", args, 1);
        int64_t t = expect_int("gc-set-cycle-threshold!", args[0]);
        if (t < 1) throw LispError("gc-set-cycle-threshold!: must be >= 1");
        GcRuntime::instance().set_cycle_threshold(static_cast<uint64_t>(t));
        return Val::make_void();
    });

    // ---------------- Online Documentation Builtins ----------------
    def_builtin(env, "set-doc!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_arity("set-doc!", args, 2);
        std::string text = args[1].as_string()->value();
        if (args[0].is_symbol()) {
            SymbolObj* sym = args[0].as_symbol();
            set_symbol_doc(sym, text);
            Val bound;
            if (call_env && call_env->lookup(sym, bound)) {
                if (bound.is_vm_closure()) bound.as_vm_closure()->set_doc(text);
                else if (bound.is_macro()) bound.as_macro()->set_doc(text);
                else if (bound.is_builtin()) bound.as_builtin()->set_doc(text);
                else if (bound.is_class()) bound.as_class()->set_doc(text);
            }
            return Val::make_void();
        }
        if (args[0].is_vm_closure()) { args[0].as_vm_closure()->set_doc(text); return Val::make_void(); }
        if (args[0].is_macro()) { args[0].as_macro()->set_doc(text); return Val::make_void(); }
        if (args[0].is_builtin()) { args[0].as_builtin()->set_doc(text); return Val::make_void(); }
        if (args[0].is_class()) { args[0].as_class()->set_doc(text); return Val::make_void(); }
        throw LispError("set-doc!: target must be a symbol, procedure, macro, primitive, or class");
    });

    def_builtin(env, "disassemble", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("disassemble", args, 1);
        if (!args[0].is_vm_closure()) {
            throw LispError("disassemble: expected a compiled procedure, got " + args[0].type_name());
        }
        std::cout << disassemble_closure(args[0].as_vm_closure()) << std::flush;
        return Val::make_void();
    });

    def_builtin(env, "apropos", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_arity("apropos", args, 1);
        std::string pat = expect_string_or_sym("apropos", args[0]);
        print_apropos(pat, call_env);
        return Val::make_void();
    });

    def_builtin(env, "object-info", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("object-info", args, 1);
        const Val& v = args[0];
        Val d = make_dict();
        auto* dm = d.as_dict();
        dm->set_sym("type", make_string(v.type_name()));
        dm->set_sym("repr", make_string(v.to_repr()));

        switch (v.kind()) {
            case ValKind::VmClosure: {
                VmClosureObj* cl = v.as_vm_closure();
                ProtoObj* p = cl->proto();
                dm->set_sym("kind", make_symbol("vm-closure"));
                dm->set_sym("name", make_string(p ? p->name : ""));
                dm->set_sym("doc", make_string(p ? p->doc : ""));
                dm->set_sym("source-file", make_string(p ? p->source_file : ""));
                dm->set_sym("is-method", Val::make_bool(p && p->is_method));
                dm->set_sym("bytecode-len", Val::make_int(p ? static_cast<int64_t>(p->code.size()) : 0));
                dm->set_sym("num-locals", Val::make_int(p ? static_cast<int64_t>(p->num_locals) : 0));
                std::vector<Val> pvals;
                if (p) {
                    size_t skip = p->is_method ? 2 : 0;
                    for (size_t i = skip; i < p->param_names.size(); ++i) {
                        pvals.push_back(Val::borrow(p->param_names[i]));
                    }
                }
                dm->set_sym("params", vec_to_list(pvals));
                dm->set_sym("rest-param", (p && p->rest_name) ? Val::borrow(p->rest_name) : Val::make_bool(false));
                dm->set_sym("body", p ? p->source_body : Val::nil());
                std::vector<Val> uvals;
                if (p) {
                    size_t nu = std::min(cl->upvalues().size(), p->upvalue_names.size());
                    for (size_t i = 0; i < nu; ++i) {
                        SymbolObj* sym = p->upvalue_names[i];
                        if (!sym) continue;
                        Val uv = cl->upvalues()[i];
                        if (i < p->upvalues.size() && p->upvalues[i].is_boxed && uv.is_box()) {
                            uv = uv.as_box()->value();
                        }
                        uvals.push_back(make_cons(Val::borrow(sym), std::move(uv)));
                    }
                }
                dm->set_sym("upvalues", vec_to_list(uvals));
                break;
            }
            case ValKind::Macro: {
                MacroObj* mc = v.as_macro();
                dm->set_sym("kind", make_symbol("macro"));
                dm->set_sym("name", make_string(mc->name()));
                dm->set_sym("doc", make_string(mc->doc()));
                dm->set_sym("source-file", make_string(mc->source_file()));
                std::vector<Val> pvals;
                for (SymbolObj* ps : mc->params()) pvals.push_back(Val::borrow(ps));
                dm->set_sym("params", vec_to_list(pvals));
                dm->set_sym("rest-param", mc->rest_param() ? Val::borrow(mc->rest_param()) : Val::make_bool(false));
                dm->set_sym("body", mc->body());
                break;
            }
            case ValKind::Builtin: {
                BuiltinObj* b = v.as_builtin();
                dm->set_sym("kind", make_symbol("builtin"));
                dm->set_sym("name", make_string(b->name()));
                dm->set_sym("doc", make_string(b->doc()));
                break;
            }
            case ValKind::Class: {
                ClassObj* cls = v.as_class();
                dm->set_sym("kind", make_symbol("class"));
                dm->set_sym("name", make_string(cls->name()));
                dm->set_sym("parent", cls->parent() ? make_string(cls->parent()->name()) : Val::make_bool(false));
                dm->set_sym("doc", make_string(cls->doc()));
                dm->set_sym("source-file", make_string(cls->source_file()));

                // Own fields with original default expression AST (if any)
                std::vector<Val> fvals;
                for (const auto& fs : cls->own_fields()) {
                    if (fs.default_thunk.is_vm_closure() && fs.default_thunk.as_vm_closure()->proto()->source_body.is_cons()) {
                        Val def_expr = fs.default_thunk.as_vm_closure()->proto()->source_body.as_cons()->car();
                        fvals.push_back(vec_to_list({Val::borrow(fs.name), Val::make_bool(true), def_expr}));
                    } else {
                        fvals.push_back(vec_to_list({Val::borrow(fs.name), Val::make_bool(false), Val::nil()}));
                    }
                }
                dm->set_sym("own-fields", vec_to_list(fvals));

                // Inherited field names
                std::vector<Val> all_f;
                for (const auto& fs : cls->all_fields()) all_f.push_back(Val::borrow(fs.name));
                dm->set_sym("all-fields", vec_to_list(all_f));

                // Own methods sorted alphabetically (with init first if present)
                std::vector<std::pair<std::string, std::pair<SymbolObj*, Val>>> mlist;
                for (const auto& kv : cls->own_methods()) {
                    mlist.push_back({kv.first->name(), {kv.first, kv.second.proc}});
                }
                std::sort(mlist.begin(), mlist.end(), [](const auto& a, const auto& b) {
                    if (a.first == "init") return true;
                    if (b.first == "init") return false;
                    return a.first < b.first;
                });
                std::vector<Val> mvals;
                for (const auto& it : mlist) {
                    mvals.push_back(make_cons(Val::borrow(it.second.first), it.second.second));
                }
                dm->set_sym("own-methods", vec_to_list(mvals));

                // Inherited method names (excluding own)
                std::vector<std::string> inh;
                for (SymbolObj* ms : cls->all_method_names()) {
                    if (!cls->own_methods().count(ms)) inh.push_back(ms->name());
                }
                std::sort(inh.begin(), inh.end());
                std::vector<Val> inh_vals;
                for (const auto& s : inh) inh_vals.push_back(make_symbol(s));
                dm->set_sym("inherited-methods", vec_to_list(inh_vals));
                break;
            }
            case ValKind::Instance: {
                InstanceObj* inst = v.as_instance();
                ClassObj* cls = inst->cls();
                dm->set_sym("kind", make_symbol("instance"));
                dm->set_sym("class-name", make_string(cls ? cls->name() : ""));
                dm->set_sym("parent", (cls && cls->parent()) ? make_string(cls->parent()->name()) : Val::make_bool(false));
                std::vector<Val> fvals;
                if (cls) {
                    for (const auto& fs : cls->all_fields()) {
                        if (inst->has_field(fs.name)) {
                            fvals.push_back(make_cons(Val::borrow(fs.name), inst->get_field(fs.name)));
                        }
                    }
                }
                dm->set_sym("fields", vec_to_list(fvals));
                break;
            }
            case ValKind::Tensor:
                dm->set_sym("kind", make_symbol("tensor"));
                break;
            case ValKind::Optimizer:
                dm->set_sym("kind", make_symbol("optimizer"));
                break;
            case ValKind::Pointer:
                dm->set_sym("kind", make_symbol("pointer"));
                break;
            case ValKind::FFILib:
                dm->set_sym("kind", make_symbol("ffi-lib"));
                break;
            case ValKind::FFIFunc:
                dm->set_sym("kind", make_symbol("ffi-func"));
                break;
            case ValKind::FFICallback:
                dm->set_sym("kind", make_symbol("ffi-callback"));
                break;
            default:
                dm->set_sym("kind", make_symbol(v.type_name()));
                break;
        }
        return d;
    });

    // ---------------- Native C-Transpiler & Load-Path OS Helpers ----------------
    def_builtin(env, "file-exists?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("file-exists?", args, 1);
        std::error_code ec;
        return Val::make_bool(std::filesystem::exists(args[0].as_string()->value(), ec));
    });

    def_builtin(env, "regular-file?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("regular-file?", args, 1);
        std::error_code ec;
        return Val::make_bool(std::filesystem::is_regular_file(args[0].as_string()->value(), ec));
    });

    def_builtin(env, "directory?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("directory?", args, 1);
        std::error_code ec;
        return Val::make_bool(std::filesystem::is_directory(args[0].as_string()->value(), ec));
    });

    def_builtin(env, "list-subdirs", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("list-subdirs", args, 1);
        std::string root = args[0].as_string()->value();
        std::error_code ec;
        std::vector<std::string> dirs;
        if (std::filesystem::is_directory(root, ec)) {
            for (auto it = std::filesystem::recursive_directory_iterator(
                     root, std::filesystem::directory_options::skip_permission_denied, ec);
                 !ec && it != std::filesystem::recursive_directory_iterator();
                 it.increment(ec)) {
                if (it->is_directory(ec)) {
                    std::string p = it->path().lexically_normal().generic_string();
                    if (!p.empty() && p.find("/.") == std::string::npos) {
                        dirs.push_back(std::move(p));
                    }
                }
            }
        }
        std::sort(dirs.begin(), dirs.end());
        std::vector<Val> out;
        out.reserve(dirs.size());
        for (auto& d : dirs) out.push_back(make_string(std::move(d)));
        return vec_to_list(out);
    });

    def_builtin(env, "current-load-file", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("current-load-file", args, 0);
        const std::string& cur = current_source_file();
        if (cur.empty() || cur == "<repl>" || cur == "<eval>") return Val::make_bool(false);
        return make_string(cur);
    });

    def_builtin(env, "executable-dir", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("executable-dir", args, 0);
        std::string exe = get_executable_path();
        if (exe.empty()) return Val::make_bool(false);
        std::filesystem::path p(exe);
        return make_string(p.parent_path().string());
    });

    def_builtin(env, "os-platform", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-platform", args, 0);
        return make_symbol(platform_name());
    });

    def_builtin(env, "host-arch", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("host-arch", args, 0);
        return make_symbol(host_arch_name());
    });

    def_builtin(env, "litorch-abi-fingerprint", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("litorch-abi-fingerprint", args, 0);
        return make_string(litorch_abi_fingerprint_str());
    });

    def_builtin(env, "litorch-abi-info", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("litorch-abi-info", args, 0);
        const auto& h = host_abi_info();
        Val d = make_dict();
        DictObj* m = d.as_dict();
        m->set_sym("version", Val::make_int(static_cast<int64_t>(h.abi_version)));
        m->set_sym("backend", make_string(h.torch_backend ? h.torch_backend : "cpu"));
        m->set_sym("torch-prefix", make_string(h.torch_prefix ? h.torch_prefix : ""));
        m->set_sym("cxx11-abi", Val::make_int(static_cast<int64_t>(h.cxx11_abi)));
        m->set_sym("val-size", Val::make_int(static_cast<int64_t>(h.val_size)));
        m->set_sym("instance-size", Val::make_int(static_cast<int64_t>(h.instance_size)));
        m->set_sym("fingerprint", make_string(litorch_abi_fingerprint_str()));
        return d;
    });

    def_builtin(env, "getenv", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("getenv", args, 1);
        const char* val = std::getenv(args[0].as_string()->value().c_str());
        if (!val) return Val::make_bool(false);
        return make_string(val);
    });

    def_builtin(env, "mkdir-p", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("mkdir-p", args, 1);
        std::error_code ec;
        std::filesystem::create_directories(args[0].as_string()->value(), ec);
        return Val::make_bool(!ec);
    });

    def_builtin(env, "hash-string", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("hash-string", args, 1);
        const std::string& s = args[0].as_string()->value();
        uint64_t h = 14695981039346656037ULL;  // FNV-1a 64-bit
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        std::ostringstream oss;
        oss << std::hex << std::setw(16) << std::setfill('0') << h;
        return make_string(oss.str());
    });

    def_builtin(env, "shell-exec", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("shell-exec", args, 1);
        std::string cmd = args[0].as_string()->value() + " 2>&1";
#if defined(_WIN32)
        FILE* pipe = ::_popen(cmd.c_str(), "r");
        if (!pipe) throw LispError("shell-exec: _popen failed");
        std::string output;
        std::array<char, 512> buf{};
        while (fgets(buf.data(), static_cast<int>(buf.size()), pipe) != nullptr) {
            output += buf.data();
        }
        int code = ::_pclose(pipe);
#else
        FILE* pipe = popen(cmd.c_str(), "r");
        if (!pipe) throw LispError("shell-exec: popen failed");
        std::string output;
        std::array<char, 512> buf{};
        while (fgets(buf.data(), static_cast<int>(buf.size()), pipe) != nullptr) {
            output += buf.data();
        }
        int status = pclose(pipe);
        int code = WIFEXITED(status) ? WEXITSTATUS(status) : status;
#endif
        return vec_to_list({Val::make_int(code), make_string(std::move(output))});
    });

    def_builtin(env, "system-temp-dir", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("system-temp-dir", args, 0);
        std::error_code ec;
        auto p = std::filesystem::temp_directory_path(ec);
        if (ec || p.empty()) return make_string("/tmp");
        std::string s = p.string();
        while (s.size() > 1 && (s.back() == '/' || s.back() == '\\')) s.pop_back();
        return make_string(std::move(s));
    });

    def_builtin(env, "remove-path!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("remove-path!", args, 1);
        std::error_code ec;
        std::filesystem::remove_all(args[0].as_string()->value(), ec);
        return Val::make_bool(!ec);
    });

    def_builtin(env, "exec-argv", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("exec-argv", args, 1, 2);
        auto items = list_to_vec(args[0], "exec-argv");
        if (items.empty()) throw LispError("exec-argv: argv list must not be empty");
        std::vector<std::string> argv_strs;
        argv_strs.reserve(items.size());
        for (const auto& it : items) {
            argv_strs.push_back(it.is_string() ? it.as_string()->value() : it.to_display());
        }

        std::string stdin_data;
        bool has_stdin = false;
        std::string cwd_str;
        std::vector<std::pair<std::string, std::string>> env_overrides;
        if (args.size() == 2 && args[1].is_dict()) {
            const auto& m = args[1].as_dict()->map();
            auto find_opt = [&](const char* name) -> const Val* {
                if (auto it = m.find(make_symbol(name)); it != m.end()) return &it->second;
                if (auto it = m.find(make_string(name)); it != m.end()) return &it->second;
                return nullptr;
            };
            if (const Val* v = find_opt("stdin"); v && v->is_string()) {
                stdin_data = v->as_string()->value();
                has_stdin = true;
            }
            if (const Val* v = find_opt("cwd"); v && v->is_string()) {
                cwd_str = v->as_string()->value();
            }
            if (const Val* v = find_opt("env"); v && v->is_dict()) {
                for (const auto& kv : v->as_dict()->map()) {
                    std::string kstr = kv.first.is_string() ? kv.first.as_string()->value()
                                     : (kv.first.is_symbol() ? kv.first.as_symbol()->name() : kv.first.to_display());
                    env_overrides.emplace_back(
                        std::move(kstr),
                        kv.second.is_string() ? kv.second.as_string()->value() : kv.second.to_display());
                }
            }
        } else if (args.size() == 2 && args[1].is_string()) {
            stdin_data = args[1].as_string()->value();
            has_stdin = true;
        } else if (args.size() == 2 && !args[1].is_bool() && !args[1].is_nil()) {
            throw LispError("exec-argv: optional 2nd argument must be a dict or stdin string");
        }

#if defined(_WIN32)
        auto quote_win_arg = [](const std::string& a) -> std::string {
            if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) return a;
            std::string out = "\"";
            size_t bs = 0;
            for (char c : a) {
                if (c == '\\') {
                    ++bs;
                } else if (c == '"') {
                    out.append(bs * 2 + 1, '\\');
                    out.push_back('"');
                    bs = 0;
                } else {
                    out.append(bs, '\\');
                    bs = 0;
                    out.push_back(c);
                }
            }
            out.append(bs * 2, '\\');
            out.push_back('"');
            return out;
        };
        std::string cmdline;
        for (size_t i = 0; i < argv_strs.size(); ++i) {
            if (i > 0) cmdline.push_back(' ');
            cmdline += quote_win_arg(argv_strs[i]);
        }
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        HANDLE out_r = nullptr, out_w = nullptr;
        if (!CreatePipe(&out_r, &out_w, &sa, 0)) throw LispError("exec-argv: CreatePipe(out) failed");
        SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
        HANDLE in_r = nullptr, in_w = nullptr;
        if (has_stdin) {
            if (!CreatePipe(&in_r, &in_w, &sa, 0)) {
                CloseHandle(out_r); CloseHandle(out_w);
                throw LispError("exec-argv: CreatePipe(in) failed");
            }
            SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
        }
        STARTUPINFOA si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = out_w;
        si.hStdError = out_w;
        si.hStdInput = has_stdin ? in_r : GetStdHandle(STD_INPUT_HANDLE);
        PROCESS_INFORMATION pi{};
        std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
        mutable_cmd.push_back('\0');
        // Apply env overrides temporarily around CreateProcessA (parent process is single-threaded)
        std::vector<std::pair<std::string, std::pair<bool, std::string>>> saved_env;
        for (const auto& kv : env_overrides) {
            const char* oldv = std::getenv(kv.first.c_str());
            saved_env.push_back({kv.first, {oldv != nullptr, oldv ? std::string(oldv) : ""}});
            SetEnvironmentVariableA(kv.first.c_str(), kv.second.c_str());
        }
        BOOL ok = CreateProcessA(
            nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE, 0, nullptr,
            cwd_str.empty() ? nullptr : cwd_str.c_str(), &si, &pi);
        for (const auto& sv : saved_env) {
            SetEnvironmentVariableA(sv.first.c_str(), sv.second.first ? sv.second.second.c_str() : nullptr);
        }
        CloseHandle(out_w);
        if (in_r) CloseHandle(in_r);
        if (!ok) {
            CloseHandle(out_r);
            if (in_w) CloseHandle(in_w);
            return vec_to_list({Val::make_int(127), make_string("exec-argv: failed to launch: " + argv_strs[0])});
        }
        if (in_w) {
            DWORD written = 0;
            if (!stdin_data.empty()) {
                WriteFile(in_w, stdin_data.data(), static_cast<DWORD>(stdin_data.size()), &written, nullptr);
            }
            CloseHandle(in_w);
        }
        std::string output;
        std::array<char, 4096> buf{};
        DWORD nread = 0;
        while (ReadFile(out_r, buf.data(), static_cast<DWORD>(buf.size()), &nread, nullptr) && nread > 0) {
            output.append(buf.data(), nread);
        }
        CloseHandle(out_r);
        WaitForSingleObject(pi.hProcess, INFINITE);
        DWORD exit_code = 0;
        GetExitCodeProcess(pi.hProcess, &exit_code);
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
        return vec_to_list({Val::make_int(static_cast<int64_t>(exit_code)), make_string(std::move(output))});
#else
        int out_pipe[2] = {-1, -1};
        if (pipe(out_pipe) != 0) throw LispError("exec-argv: pipe(out) failed");
        int in_pipe[2] = {-1, -1};
        if (has_stdin && pipe(in_pipe) != 0) {
            close(out_pipe[0]); close(out_pipe[1]);
            throw LispError("exec-argv: pipe(in) failed");
        }

        pid_t pid = fork();
        if (pid < 0) {
            close(out_pipe[0]); close(out_pipe[1]);
            if (has_stdin) { close(in_pipe[0]); close(in_pipe[1]); }
            throw LispError("exec-argv: fork failed");
        }
        if (pid == 0) {
            // Child process
            close(out_pipe[0]);
            dup2(out_pipe[1], STDOUT_FILENO);
            dup2(out_pipe[1], STDERR_FILENO);
            close(out_pipe[1]);
            if (has_stdin) {
                close(in_pipe[1]);
                dup2(in_pipe[0], STDIN_FILENO);
                close(in_pipe[0]);
            }
            if (!cwd_str.empty()) {
                if (chdir(cwd_str.c_str()) != 0) {
                    const char* msg = "exec-argv: chdir failed\n";
                    if (write(STDERR_FILENO, msg, std::strlen(msg)) < 0) {}
                    _exit(126);
                }
            }
            for (const auto& kv : env_overrides) {
                setenv(kv.first.c_str(), kv.second.c_str(), 1);
            }
            std::vector<char*> c_argv;
            c_argv.reserve(argv_strs.size() + 1);
            for (auto& s : argv_strs) c_argv.push_back(const_cast<char*>(s.c_str()));
            c_argv.push_back(nullptr);
            execvp(c_argv[0], c_argv.data());
            int err = errno;
            std::string emsg = "exec-argv: failed to exec '" + argv_strs[0] + "': " + std::strerror(err) + "\n";
            if (write(STDERR_FILENO, emsg.c_str(), emsg.size()) < 0) {}
            _exit(127);
        }

        // Parent process: non-blocking poll loop to avoid pipe deadlocks on large stdin/stdout
        close(out_pipe[1]);
        if (has_stdin) close(in_pipe[0]);

        int out_fd = out_pipe[0];
        int in_fd = has_stdin ? in_pipe[1] : -1;
        if (in_fd >= 0) {
            int fl = fcntl(in_fd, F_GETFL, 0);
            if (fl >= 0) fcntl(in_fd, F_SETFL, fl | O_NONBLOCK);
            if (stdin_data.empty()) {
                close(in_fd);
                in_fd = -1;
            }
        }
        {
            int fl = fcntl(out_fd, F_GETFL, 0);
            if (fl >= 0) fcntl(out_fd, F_SETFL, fl | O_NONBLOCK);
        }

        std::string output;
        std::array<char, 4096> buf{};
        size_t in_off = 0;
        while (out_fd >= 0 || in_fd >= 0) {
            struct pollfd pfds[2];
            nfds_t nfds = 0;
            int out_idx = -1, in_idx = -1;
            if (out_fd >= 0) {
                out_idx = static_cast<int>(nfds);
                pfds[nfds].fd = out_fd;
                pfds[nfds].events = POLLIN;
                pfds[nfds].revents = 0;
                ++nfds;
            }
            if (in_fd >= 0) {
                in_idx = static_cast<int>(nfds);
                pfds[nfds].fd = in_fd;
                pfds[nfds].events = POLLOUT;
                pfds[nfds].revents = 0;
                ++nfds;
            }
            int pr = poll(pfds, nfds, -1);
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (out_idx >= 0 && (pfds[out_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
                while (true) {
                    ssize_t n = read(out_fd, buf.data(), buf.size());
                    if (n > 0) {
                        output.append(buf.data(), static_cast<size_t>(n));
                    } else if (n == 0) {
                        close(out_fd);
                        out_fd = -1;
                        break;
                    } else {
                        if (errno == EINTR) continue;
                        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                        close(out_fd);
                        out_fd = -1;
                        break;
                    }
                }
            }
            if (in_idx >= 0 && (pfds[in_idx].revents & (POLLOUT | POLLHUP | POLLERR))) {
                ssize_t n = write(in_fd, stdin_data.data() + in_off, stdin_data.size() - in_off);
                if (n > 0) {
                    in_off += static_cast<size_t>(n);
                    if (in_off >= stdin_data.size()) {
                        close(in_fd);
                        in_fd = -1;
                    }
                } else if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                    close(in_fd);
                    in_fd = -1;
                }
            }
        }
        if (out_fd >= 0) close(out_fd);
        if (in_fd >= 0) close(in_fd);

        int status = 0;
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        int code = WIFEXITED(status) ? WEXITSTATUS(status) : (WIFSIGNALED(status) ? (128 + WTERMSIG(status)) : status);
        return vec_to_list({Val::make_int(code), make_string(std::move(output))});
#endif
    });

    def_builtin(env, "torch-prefix", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("torch-prefix", args, 0);
        if (const char* env_tp = std::getenv("TORCH_PREFIX")) {
            if (*env_tp) return make_string(env_tp);
        }
#ifdef LITORCH_TORCH_PREFIX
        return make_string(LITORCH_TORCH_PREFIX);
#else
        return make_string("");
#endif
    });

    def_builtin(env, "torch-cxx11-abi", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("torch-cxx11-abi", args, 0);
#ifdef _GLIBCXX_USE_CXX11_ABI
        return Val::make_int(_GLIBCXX_USE_CXX11_ABI);
#else
        return Val::make_int(1);
#endif
    });

    def_builtin(env, "torch-cxx-std", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("torch-cxx-std", args, 0);
#if (defined(_MSVC_LANG) && _MSVC_LANG >= 202002L) || (__cplusplus >= 202002L)
        return make_string("c++20");
#else
        return make_string("c++17");
#endif
    });

    def_builtin(env, "string-join", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("string-join", args, 2);
        auto items = list_to_vec(args[0], "string-join");
        const std::string& sep = args[1].as_string()->value();
        std::string out;
        for (size_t i = 0; i < items.size(); ++i) {
            if (i > 0) out += sep;
            out += items[i].to_display();
        }
        return make_string(std::move(out));
    });

    // ---------------- Module & Package System Builtins ----------------

    def_builtin(env, "%make-module", [env](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        if (args.empty() || args.size() > 2) {
            throw LispError("%make-module: expects (name [file])");
        }
        std::string name = args[0].is_symbol() ? args[0].as_symbol()->name() : args[0].as_string()->value();
        std::string file = (args.size() >= 2 && args[1].is_string()) ? args[1].as_string()->value() : "";
        EnvObj* root = call_env ? call_env : env;
        while (root && root->parent()) root = root->parent();
        Rc<EnvObj> mod = make_rc<EnvObj>(Rc<EnvObj>::borrow(root));
        mod->mark_as_module(name, file);
        mod->define("__name__", make_string(name));
        mod->define("__file__", make_string(file));
        return Val::borrow(mod.get());
    });

    def_builtin(env, "%load-in-module", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("%load-in-module", args, 2);
        if (!args[0].is_string() || !args[1].is_env()) {
            throw LispError("%load-in-module: expects (path module)");
        }
        std::string path = args[0].as_string()->value();
        EnvObj* mod = args[1].as_env();
        if (mod->is_module() && mod->module_file().empty()) {
            mod->set_module_file(path);
            mod->define("__file__", make_string(path));
        }
        return load_file_in_env(path, Rc<EnvObj>::borrow(mod));
    });

    def_builtin(env, "current-module", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("current-module", args, 0);
        EnvObj* active = current_load_env();
        if (active && active->is_module()) {
            return Val::borrow(active);
        }
        return Val::make_bool(false);
    });

    def_builtin(env, "module?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("module?", args, 1);
        return Val::make_bool(args[0].is_env() && args[0].as_env()->is_module());
    });

    def_builtin(env, "module-name", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("module-name", args, 1);
        if (!args[0].is_env() || !args[0].as_env()->is_module()) {
            throw LispError("module-name: expected module");
        }
        return make_string(args[0].as_env()->module_name());
    });

    def_builtin(env, "module-file", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("module-file", args, 1);
        if (!args[0].is_env() || !args[0].as_env()->is_module()) {
            throw LispError("module-file: expected module");
        }
        return make_string(args[0].as_env()->module_file());
    });

    def_builtin(env, "module-has?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("module-has?", args, 2);
        if (!args[0].is_env()) throw LispError("module-has?: expected module");
        SymbolObj* sym = args[1].is_symbol() ? args[1].as_symbol()
                                             : intern_symbol(args[1].as_string()->value());
        return Val::make_bool(args[0].as_env()->find_local_slot(sym) != nullptr);
    });

    def_builtin(env, "module-ref", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) {
            throw LispError("module-ref: expects (module sym [default])");
        }
        if (!args[0].is_env()) throw LispError("module-ref: expected module");
        SymbolObj* sym = args[1].is_symbol() ? args[1].as_symbol()
                                             : intern_symbol(args[1].as_string()->value());
        if (Val* slot = args[0].as_env()->find_local_slot(sym)) {
            return *slot;
        }
        if (args.size() == 3) return args[2];
        throw LispError("module '" + args[0].as_env()->module_name() +
                        "' has no attribute '" + sym->name() + "'");
    });

    def_builtin(env, "module-set!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("module-set!", args, 3);
        if (!args[0].is_env()) throw LispError("module-set!: expected module");
        SymbolObj* sym = args[1].is_symbol() ? args[1].as_symbol()
                                             : intern_symbol(args[1].as_string()->value());
        args[0].as_env()->define(sym, args[2]);
        return args[2];
    });

    def_builtin(env, "module-bindings", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("module-bindings", args, 1);
        if (!args[0].is_env()) throw LispError("module-bindings: expected module");
        std::vector<SymbolObj*> syms;
        for (const auto& kv : args[0].as_env()->bindings()) {
            syms.push_back(kv.first);
        }
        std::sort(syms.begin(), syms.end(), [](SymbolObj* a, SymbolObj* b) {
            return a->name() < b->name();
        });
        std::vector<Val> out;
        out.reserve(syms.size());
        for (SymbolObj* s : syms) out.push_back(Val::borrow(s));
        return vec_to_list(out);
    });

    def_builtin(env, "%import-all-into-env!", [env](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_arity("%import-all-into-env!", args, 2);
        if (!args[0].is_env()) throw LispError("%import-all-into-env!: expected module");
        EnvObj* mod = args[0].as_env();
        EnvObj* target = current_load_env();
        if (!target) {
            target = call_env ? call_env : env;
            while (target && target->parent()) target = target->parent();
        }
        auto syms = list_to_vec(args[1], "%import-all-into-env!");
        for (const auto& sv : syms) {
            SymbolObj* s = sv.is_symbol() ? sv.as_symbol() : intern_symbol(sv.as_string()->value());
            if (Val* slot = mod->find_local_slot(s)) {
                target->define(s, *slot);
            }
        }
        return Val::make_void();
    });

    def_builtin(env, "%global-symbols-with-prefix", [env](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_arity("%global-symbols-with-prefix", args, 1);
        const std::string& pfx = args[0].as_string()->value();
        EnvObj* root = call_env ? call_env : env;
        while (root && root->parent()) root = root->parent();
        std::vector<Val> out;
        for (const auto& kv : root->bindings()) {
            const std::string& nm = kv.first->name();
            if (nm.size() > pfx.size() && nm.compare(0, pfx.size(), pfx) == 0) {
                SymbolObj* stripped = intern_symbol(nm.substr(pfx.size()));
                out.push_back(make_cons(Val::borrow(stripped), kv.second));
            }
        }
        return vec_to_list(out);
    });

    // ==================== Symbol Protection (protect!, unprotect!, protected?, protected-symbols) ====================

    def_builtin(env, "protect!", [env](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        if (args.empty()) throw LispError("protect!: expects at least 1 symbol");
        EnvObj* target = call_env ? call_env : env;
        while (target && target->parent() && !target->is_module()) {
            target = target->parent();
        }
        for (const auto& a : args) {
            SymbolObj* sym = a.is_symbol() ? a.as_symbol()
                                           : (a.is_string() ? intern_symbol(a.as_string()->value())
                                                            : throw LispError("protect!: expected symbol, got " + a.type_name()));
            target->protect(sym);
        }
        return Val::make_void();
    });

    def_builtin(env, "unprotect!", [env](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        if (args.empty()) throw LispError("unprotect!: expects at least 1 symbol");
        EnvObj* target = call_env ? call_env : env;
        while (target && target->parent() && !target->is_module()) {
            target = target->parent();
        }
        for (const auto& a : args) {
            SymbolObj* sym = a.is_symbol() ? a.as_symbol()
                                           : (a.is_string() ? intern_symbol(a.as_string()->value())
                                                            : throw LispError("unprotect!: expected symbol, got " + a.type_name()));
            target->unprotect(sym);
        }
        return Val::make_void();
    });

    def_builtin(env, "protected?", [env](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_arity("protected?", args, 1);
        SymbolObj* sym = args[0].is_symbol() ? args[0].as_symbol()
                                             : (args[0].is_string() ? intern_symbol(args[0].as_string()->value())
                                                                    : throw LispError("protected?: expected symbol, got " + args[0].type_name()));
        EnvObj* cur = call_env ? call_env : env;
        return Val::make_bool(cur->is_protected(sym));
    });

    def_builtin(env, "protected-symbols", [env](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        check_arity("protected-symbols", args, 0);
        EnvObj* target = call_env ? call_env : env;
        while (target && target->parent() && !target->is_module()) {
            target = target->parent();
        }
        std::vector<SymbolObj*> syms(target->protected_symbols().begin(),
                                     target->protected_symbols().end());
        std::sort(syms.begin(), syms.end(), [](SymbolObj* a, SymbolObj* b) {
            return a->name() < b->name();
        });
        std::vector<Val> out;
        out.reserve(syms.size());
        for (SymbolObj* s : syms) out.push_back(Val::borrow(s));
        return vec_to_list(out);
    });

    def_builtin(env, "%read-file-forms", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("%read-file-forms", args, 1);
        std::string path = args[0].as_string()->value();
        std::ifstream ifs(path);
        if (!ifs) throw LispError("%read-file-forms: cannot open " + path);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        auto forms = read_all(oss.str(), path);
        return vec_to_list(forms);
    });

    def_builtin(env, "canonical-path", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("canonical-path", args, 1);
        std::error_code ec;
        auto p = std::filesystem::weakly_canonical(args[0].as_string()->value(), ec);
        if (ec) return args[0];
        return make_string(p.string());
    });
}

}  // namespace litorch
