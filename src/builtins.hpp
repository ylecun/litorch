#pragma once

#include "value.hpp"

#include <vector>

namespace litorch {

enum class TensorUnaryOp {
    Neg,
    Reciprocal,
    Abs,
    Sqrt,
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Floor,
    Ceil,
    Round,
    Trunc,
    BitwiseNot,
};

enum class TensorBinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    TruncDiv,
    Remainder,
    Fmod,
    Pow,
    Matmul,
    Min,
    Max,
    Atan2,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    BitwiseLshift,
    BitwiseRshift,
};

Val tensor_unary_op(TensorUnaryOp op, const Val& a, const char* name);
Val tensor_binary_op(TensorBinaryOp op, const Val& a, const Val& b, const char* name);
Val tensor_reduce_op(TensorBinaryOp op, const std::vector<Val>& args, const char* name);
Val tensor_cmp_chain(TensorBinaryOp op, const std::vector<Val>& args, const char* name);
Val tensor_global_min(const Val& a, const char* name);
Val tensor_global_max(const Val& a, const char* name);

void register_builtins(EnvObj* env);

}  // namespace litorch
