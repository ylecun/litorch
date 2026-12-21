#pragma once

#include "value.hpp"

#include <csignal>
#include <stdexcept>
#include <string>

namespace litorch {

class Interpreter;

// Thrown by :abort / (abort) in a break REPL to unwind cleanly back to the top-level REPL
// (or exit a non-interactive script) without being swallowed by Scheme `try`/`catch`.
class BreakAbortError : public std::runtime_error {
public:
    explicit BreakAbortError(const std::string& msg = "Aborted") : std::runtime_error(msg) {}
};

// Async-signal-safe flag set by the SIGINT (Ctrl-C) handler.
extern LITORCH_API volatile sig_atomic_t g_sigint_requested;

// Install the SIGINT (Ctrl-C) handler (non-restarting so poll/readline wake up immediately).
void install_sigint_handler();

// Restore default SIGINT behavior (e.g. for --worker binary RPC subprocesses).
void restore_default_sigint_handler();

// Enter an interactive break REPL stopped in the current execution context.
// If `capture_vm` is true and VM frames are active, inspects the live VM call stack
// (with local variables, upvalues, `self` fields, :bt, :locals, :up, :down, and live
// `set!` write-back). Otherwise inspects `fallback_env` directly.
// Returns the value passed to `(continue val)`, or `#<void>` on `:c` / Ctrl-D.
Val enter_break_repl(const std::string& reason, EnvObj* fallback_env, bool capture_vm = true);

// Current break REPL nesting depth (0 when not stopped in a break REPL).
int break_repl_depth();

// Fast inline check called from the tree-walking evaluator and VM loop back-edges/calls.
inline void handle_pending_sigint(EnvObj* env, bool from_vm) {
    if (__builtin_expect(g_sigint_requested != 0, 0)) {
        g_sigint_requested = 0;
        enter_break_repl("Interrupted (Ctrl-C)", env, from_vm);
    }
}

// Run the top-level interactive GNU Readline / stdin REPL.
void run_top_repl(Interpreter& interp);

// Register `(break [msg ...])`, `(continue [val])`, and `(abort)` builtins.
void register_debug(EnvObj* env);

}  // namespace litorch
