#pragma once

#include "value.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace litorch {

enum class Op : uint8_t {
    // Constants & literals
    CONST = 0,          // B: const index -> push constants[B]
    INT16,              // B (signed int16) -> push Val::make_int(s16)
    NIL,                // push '()
    TRUE,               // push #t
    FALSE,              // push #f
    VOID,               // push #<void>
    POP,                // pop 1
    DUP,                // duplicate top

    // Locals & boxed upvalues
    GET_LOCAL,          // B: slot -> push stack[fp + B]
    SET_LOCAL,          // B: slot -> stack[fp + B] = top (keeps value on stack)
    SET_LOCAL_POP,      // B: slot -> stack[fp + B] = pop()
    BOX_LOCAL,          // B: slot -> stack[fp + B] = Box(stack[fp + B])
    GET_LOCAL_BOX,      // B: slot -> push stack[fp + B].as_box()->value()
    SET_LOCAL_BOX,      // B: slot -> stack[fp + B].as_box()->set(top) (keeps value)
    SET_LOCAL_BOX_POP,  // B: slot -> stack[fp + B].as_box()->set(pop())
    CLEAR_LOCALS,       // A: count, B: first_slot -> nil out slots [fp+B .. fp+B+A-1] for deterministic refcount release

    GET_UPVAL,          // B: upval idx -> push cl->upvalues[B]
    GET_UPVAL_BOX,      // B: upval idx -> push cl->upvalues[B].as_box()->value()
    SET_UPVAL_BOX,      // B: upval idx -> cl->upvalues[B].as_box()->set(top)
    SET_UPVAL_BOX_POP,  // B: upval idx -> cl->upvalues[B].as_box()->set(pop())

    // Globals & OOP instance fields
    GET_GLOBAL,         // B: global_cache idx
    SET_GLOBAL,         // B: global_cache idx (keeps value on stack)
    GET_METHOD_VAR,     // B: global_cache idx (checks bound_self fields first, then global/env)
    SET_METHOD_VAR,     // B: global_cache idx (checks bound_self fields first, then global/env; keeps value)

    // Control flow
    JUMP,               // B (signed int16): ip += s16
    JUMP_IF_FALSE,      // B (signed int16): pop; if !truthy, ip += s16
    JUMP_IF_FALSE_KEEP, // B (signed int16): peek; if !truthy, ip += s16 else pop
    JUMP_IF_TRUE_KEEP,  // B (signed int16): peek; if truthy, ip += s16 else pop

    // Closures, calls, returns
    CLOSURE,            // B: const idx of ProtoObj -> push VmClosureObj
    CALL,               // B: argc
    TAIL_CALL,          // B: argc
    RETURN,             // return top of stack

    // Fast specialized arithmetic & comparison ops (with automatic prim-override fallback)
    ADD2,
    SUB2,
    MUL2,
    DIV2,
    NEG1,
    ADD_IMM,            // B (signed int16): top = top + s16
    SUB_IMM,            // B (signed int16): top = top - s16
    LT2,
    LE2,
    GT2,
    GE2,
    NUM_EQ2,
    LT_IMM,             // B (signed int16): top = (top < s16)
    EQ_IMM,             // B (signed int16): top = (top == s16)
    ADD_LOCAL_IMM,      // A: slot, B (s16): push (local[A] + B)
    SUB_LOCAL_IMM,      // A: slot, B (s16): push (local[A] - B)
    LT_LOCAL_IMM,       // A: slot, B (s16): push (local[A] < B)
    EQ_LOCAL_IMM,       // A: slot, B (s16): push (local[A] == B)
    ADD_LOCAL_LOCAL,    // A: slot1, B: slot2: push (local[A] + local[B])
    NOT1,
    ZERO_P1,
    NULL_P1,
    CONS2,
    CAR1,
    CDR1,
    EQ_P2,

    // Exception handling (try / catch)
    PUSH_HANDLER,       // B (signed int16): catch target ip = ip + s16
    POP_HANDLER,

    // Vector / list helpers for compiled quasiquote
    BUILD_LIST,         // B: count -> pop B items into list
    LIST_APPEND,        // pop tail, pop list -> push append(list, tail)
    LIST_TO_VEC,        // pop list -> push vector

    // Top-level definition & meta-programming special forms
    DEFINE_GLOBAL,      // B: const idx of (sym . doc-or-#f) -> pop val, define in env, push #<void>
    EXEC_SPECIAL,       // A: return_val flag (0/1), B: const idx of form -> exec special form in env
};

inline uint32_t encode_op(Op op, uint16_t b = 0, uint8_t a = 0) {
    return static_cast<uint32_t>(op) |
           (static_cast<uint32_t>(a) << 8) |
           (static_cast<uint32_t>(b) << 16);
}

inline uint32_t encode_op_s16(Op op, int16_t b, uint8_t a = 0) {
    return encode_op(op, static_cast<uint16_t>(b), a);
}

inline Op decode_op(uint32_t instr) { return static_cast<Op>(instr & 0xFFu); }
inline uint8_t decode_a(uint32_t instr) { return static_cast<uint8_t>((instr >> 8) & 0xFFu); }
inline uint16_t decode_b(uint32_t instr) { return static_cast<uint16_t>((instr >> 16) & 0xFFFFu); }
inline int16_t decode_s16(uint32_t instr) { return static_cast<int16_t>((instr >> 16) & 0xFFFFu); }

struct UpvalueDesc {
    uint16_t index;
    bool from_local;  // true: capture from parent's local slot; false: from parent's upvalues
    bool is_boxed;    // true: upvalue holds a BoxObj*
};

struct LocalDebugInfo {
    SymbolObj* name = nullptr;
    uint16_t slot = 0;
    uint32_t start_pc = 0;
    uint32_t end_pc = 0;
    bool is_boxed = false;
};

struct GlobalCache {
    static constexpr uint32_t kNoFieldSlot = 0xFFFFFFFFu;
    SymbolObj* sym = nullptr;
    EnvObj* cached_env = nullptr;
    Val* slot_ptr = nullptr;
    uint64_t shape_epoch = 0;
    uint64_t cached_cls_id = 0;
    uint32_t cached_field_slot = 0;
};

// Compiled immutable bytecode prototype for a function, lambda, method, or thunk.
class ProtoObj : public HeapObject {
public:
    ProtoObj() : HeapObject(ValKind::Proto) {}

    std::vector<uint32_t> code;
    std::vector<Val> constants;
    std::vector<UpvalueDesc> upvalues;
    std::vector<SymbolObj*> upvalue_names;
    std::vector<LocalDebugInfo> local_debug;
    std::vector<GlobalCache> global_caches;
    std::vector<std::string> source_exprs;  // Deduplicated source S-expr strings for execution tracing
    std::vector<int32_t> pc_to_source;      // Parallel to `code`: index into `source_exprs` (or -1)
    std::vector<uint32_t> pc_to_line;       // Parallel to `code`: 1-based source line (or 0 if unknown)

    uint16_t num_params = 0;
    uint16_t num_locals = 0;
    bool has_rest = false;
    bool is_method = false;
    bool uses_super = false;

    std::string name;
    std::string doc;
    std::string source_file;
    uint32_t source_line = 0;
    std::vector<SymbolObj*> param_names;
    SymbolObj* rest_name = nullptr;
    Val source_body;  // Original Scheme body list retained for `:p` / `pretty` introspection

    std::string format_signature(size_t skip_params = 0) const;

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override {
        for (const auto& c : constants) {
            if (c.is_heap()) fn(c.as_heap());
        }
        if (source_body.is_heap()) fn(source_body.as_heap());
    }
    void clear_children() override {
        constants.clear();
        code.clear();
        upvalues.clear();
        global_caches.clear();
        source_body = Val::nil();
    }

    std::string type_name() const override { return "proto"; }
    std::string to_repr() const override {
        return name.empty() ? "#<proto>" : "#<proto:" + name + ">";
    }
};

// Runtime compiled Scheme closure (VM bytecode + flat upvalues array + enclosing EnvObj).
class VmClosureObj : public HeapObject {
public:
    VmClosureObj(Rc<ProtoObj> proto,
                 Rc<EnvObj> env,
                 std::vector<Val> upvalues = {},
                 Rc<InstanceObj> bound_self = nullptr)
        : HeapObject(ValKind::VmClosure),
          proto_(std::move(proto)),
          env_(std::move(env)),
          upvalues_(std::move(upvalues)),
          bound_self_(std::move(bound_self)) {
        EnvObj* r = env_.get();
        while (r && r->parent()) r = r->parent();
        root_env_ = r;
    }

    ProtoObj* proto() const { return proto_.get(); }
    const Rc<ProtoObj>& proto_rc() const { return proto_; }
    EnvObj* env() const { return env_.get(); }
    EnvObj* root_env() const { return root_env_; }
    const Rc<EnvObj>& env_rc() const { return env_; }
    const std::vector<Val>& upvalues() const { return upvalues_; }
    std::vector<Val>& upvalues_mut() { return upvalues_; }
    InstanceObj* bound_self() const { return bound_self_.get(); }
    const Rc<InstanceObj>& bound_self_rc() const { return bound_self_; }

    const std::string& name() const { return proto_->name; }
    void set_name(std::string n) { proto_->name = std::move(n); }
    const std::string& doc() const { return proto_->doc; }
    void set_doc(std::string d) { proto_->doc = std::move(d); }
    const std::string& source_file() const { return proto_->source_file; }
    std::string format_signature(size_t skip_params = 0) const {
        return proto_->format_signature(skip_params);
    }

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override {
        if (proto_) fn(proto_.get());
        if (env_) fn(env_.get());
        if (bound_self_) fn(bound_self_.get());
        for (const auto& uv : upvalues_) {
            if (uv.is_heap()) fn(uv.as_heap());
        }
    }
    void clear_children() override {
        upvalues_.clear();
        bound_self_.reset();
        env_.reset();
        proto_.reset();
    }

    std::string type_name() const override { return "procedure"; }
    std::string to_repr() const override {
        if (!proto_ || proto_->name.empty()) return "#<procedure>";
        return "#<procedure:" + proto_->name + ">";
    }

private:
    Rc<ProtoObj> proto_;
    Rc<EnvObj> env_;
    EnvObj* root_env_ = nullptr;
    std::vector<Val> upvalues_;
    Rc<InstanceObj> bound_self_;
};

// Compile a function/lambda/method body into a VmClosureObj.
Val compile_function(const std::vector<SymbolObj*>& params,
                     SymbolObj* rest_param,
                     const Val& body,
                     const Rc<EnvObj>& env,
                     const std::string& name = "",
                     const std::string& doc = "",
                     const std::string& source_file = "",
                     bool is_method = false);

// Compile and immediately execute a single expression in the given EnvObj.
Val compile_and_eval(const Val& expr, const Rc<EnvObj>& env);

// Execute a compiled VmClosureObj with arguments (and optional OOP bound_self instance).
Val vm_call(VmClosureObj* cl,
            const std::vector<Val>& args,
            InstanceObj* bound_self = nullptr);

// Return human-readable bytecode disassembly of a compiled VmClosureObj or single instruction.
std::string disassemble_closure(VmClosureObj* cl);
std::string disassemble_instruction(const ProtoObj* p, size_t pc);

// Return a dict describing the enclosing function/locals during compile-time macro expansion
// (or #f when not currently expanding a macro inside a compiled function/method).
Val vm_current_compile_context();

// ---- Debugger / Break REPL Inspection API ----

struct VmFrameSummary {
    size_t depth = 0;
    std::string name;
    std::string source_file;
    uint32_t pc = 0;
    uint32_t line = 0;
    std::string source_expr;
};

struct VmDebugContext {
    Rc<EnvObj> env;
    size_t frame_idx = 0;
    std::vector<SymbolObj*> local_syms;
    std::vector<uint16_t> local_slots;
    std::vector<bool> local_boxed;
    std::vector<Val> local_vals;
    std::vector<SymbolObj*> upval_syms;
    std::vector<size_t> upval_indices;
    std::vector<Val> upval_vals;
};

size_t vm_frame_count();
std::vector<VmFrameSummary> vm_backtrace();
VmDebugContext vm_build_frame_env(size_t frame_idx);
void vm_sync_frame_env(VmDebugContext& ctx);
void vm_print_frame_locals(size_t frame_idx);

}  // namespace litorch
