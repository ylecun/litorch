#pragma once

#include "value.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace litorch {

class ProtoObj;

enum class TraceMode {
    Source,    // CWM-style transitions per distinct source expression / call / return
    Bytecode,  // Every VM opcode instruction
    Both,      // Every VM opcode + full source expression + operand stack
};

enum class TraceTensorMode {
    Summary,   // shape, dtype, device, min/max/mean/std, requires_grad, has_grad
    Values,    // exact values for tensors <= tensor_max_elems, summary otherwise
    Shape,     // compact shape, dtype, device, requires_grad
};

enum class TraceOutputFormat {
    Jsonl,     // JSON Lines (standard for CWM / LLM training pipelines)
    Sexpr,     // Native LiTorch Dicts in memory
};

struct TraceConfig {
    TraceMode mode = TraceMode::Source;
    TraceTensorMode tensor_mode = TraceTensorMode::Summary;
    TraceOutputFormat format = TraceOutputFormat::Jsonl;
    std::string output_path;
    size_t max_steps = 10000;
    size_t max_stack_items = 16;
    size_t max_list_len = 32;
    size_t max_str_len = 256;
    size_t max_depth = 5;
    size_t tensor_max_elems = 16;
    bool emit_diff = true;
    bool include_stack = true;
    bool include_upvalues = true;
    bool include_self_fields = true;
};

struct TraceVarEntry {
    std::string name;
    std::string json;
    Val raw;  // Only populated in Sexpr mode (avoid holding extra refs in streaming Jsonl)
};

struct TraceFrameSnapshot {
    std::string fn_name;
    std::string source_file;
    uint32_t pc = 0;
    size_t depth = 0;
    std::string self_class;
    std::vector<TraceVarEntry> locals;
    std::vector<TraceVarEntry> upvalues;
    std::vector<TraceVarEntry> self_fields;
};

struct TraceStateSnapshot {
    std::vector<TraceFrameSnapshot> frames;
    std::vector<std::string> operand_stack;
    std::vector<Val> operand_stack_raw;  // Only populated in Sexpr mode
    size_t frame_depth = 0;
    const ProtoObj* top_proto = nullptr;
    uint32_t top_pc = 0;
    int32_t top_source_id = -1;
    std::string top_fn;
    std::string top_file;
    std::string top_source;
    std::string top_op;
    bool has_return_value = false;
    std::string return_value_json;
    Val return_value_raw;
};

// Fast global flags checked in the VM dispatch loop via __builtin_expect(..., 0).
// Zero runtime overhead when tracing/profiling is inactive.
extern thread_local bool g_vm_trace_active;
extern thread_local bool g_vm_profile_active;

void vm_profile_enter(const std::string& fn_name);
void vm_profile_exit();

// Serializer helper (implemented in src/trace.cpp, also called by src/vm.cpp snapshotter).
std::string trace_val_to_json(const Val& v, const TraceConfig& cfg, size_t depth = 0);

// VM-side snapshotter & fast header peek (implemented in src/vm.cpp).
struct TraceTopLocation {
    size_t frame_depth = 0;
    const ProtoObj* proto = nullptr;
    uint32_t pc = 0;
    int32_t source_id = -1;
};
bool vm_peek_trace_location(size_t base_frame_depth, TraceTopLocation& out);
void vm_capture_trace_snapshot(size_t base_frame_depth, TraceStateSnapshot& out, const TraceConfig& cfg);

// Hooks invoked by the VM dispatch loop when g_vm_trace_active is true.
void vm_trace_before_op(size_t base_frame_depth);
void vm_trace_on_exit_call(size_t base_frame_depth, const Val& return_val);

// Register `(trace-run ...)` and `(trace-active?)` builtins.
void register_trace(EnvObj* env);

}  // namespace litorch
