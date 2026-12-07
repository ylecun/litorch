#pragma once

#include "value.hpp"

#include <string>
#include <vector>

namespace litorch {

// Core evaluation and procedure application entry points.
Val eval(Val expr, Rc<EnvObj> env);
Val apply_proc(const Val& proc, const std::vector<Val>& args, EnvObj* call_env);

// Load and evaluate a Scheme source file in the given environment.
Val eval_string(const std::string& code, Rc<EnvObj> env, const std::string& filename = "<eval>");
Val load_file(const std::string& path, Rc<EnvObj> env);

// Forward declarations for subsystem dispatchers & registrations.
Val ffi_call_func(FFIFuncObj* fn, const std::vector<Val>& args);
Val tensor_dispatch(TensorObj* tensor, const std::vector<Val>& args);
Val optimizer_dispatch(OptimizerObj* opt, const std::vector<Val>& args);
Val instantiate_class(ClassObj* cls, const std::vector<Val>& args, EnvObj* call_env);
Val instance_dispatch(InstanceObj* inst, const std::vector<Val>& args, EnvObj* call_env);
Val super_dispatch(SuperObj* sup, const std::vector<Val>& args, EnvObj* call_env);

void register_builtins(EnvObj* env);
void register_ffi(EnvObj* env);
void register_tensor(EnvObj* env);
void print_apropos(const std::string& pattern, EnvObj* env);

// Generic non-blocking REPL event hook (used by GUI extensions to keep windows
// responsive while waiting for user input at the interactive REPL).
using ReplEventHook = void (*)();
void set_repl_event_hook(ReplEventHook hook);
ReplEventHook get_repl_event_hook();

class Interpreter {
public:
    explicit Interpreter(bool load_prelude = true);
    ~Interpreter();

    Rc<EnvObj> global_env() const { return global_env_; }

    Val eval_code(const std::string& code, const std::string& filename = "<eval>");
    Val eval_file(const std::string& path);

private:
    Rc<EnvObj> global_env_;
};

}  // namespace litorch
