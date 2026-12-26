#include "debug.hpp"
#include "eval.hpp"
#include "platform.hpp"
#include "reader.hpp"
#include "vm.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#  include <conio.h>
#else
#  include <poll.h>
#  include <readline/history.h>
#  include <readline/readline.h>
#  include <unistd.h>
#endif

namespace litorch {

volatile sig_atomic_t g_sigint_requested = 0;

namespace {

// Internal control-flow signal for `(continue [val])` inside a break REPL.
// Intentionally does NOT inherit from std::exception so Scheme `try`/`catch` cannot swallow it.
struct BreakContinueSignal {
    Val value;
};

int g_break_depth = 0;
EnvObj* g_completion_env = nullptr;

#if defined(_WIN32)

std::vector<std::string> g_win_history;
bool g_win_history_loaded = false;

BOOL WINAPI win_console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) {
        g_sigint_requested = 1;
        return TRUE;
    }
    return FALSE;
}

std::string history_path() {
    const char* home = std::getenv("USERPROFILE");
    if (!home || !*home) home = std::getenv("HOME");
    if (!home || !*home) return "";
    return std::string(home) + "\\.litorch_history";
}

void ensure_readline_init() {
    if (g_win_history_loaded) return;
    g_win_history_loaded = true;
    std::string hf = history_path();
    if (!hf.empty()) {
        std::ifstream ifs(hf);
        std::string ln;
        while (std::getline(ifs, ln)) {
            if (!ln.empty()) g_win_history.push_back(ln);
        }
    }
}

void add_repl_history(const std::string& line) {
    if (line.empty()) return;
    if (g_win_history.empty() || g_win_history.back() != line) {
        g_win_history.push_back(line);
    }
}

void save_repl_history() {
    std::string hf = history_path();
    if (hf.empty()) return;
    std::ofstream ofs(hf);
    size_t start = g_win_history.size() > 1000 ? g_win_history.size() - 1000 : 0;
    for (size_t i = start; i < g_win_history.size(); ++i) {
        ofs << g_win_history[i] << "\n";
    }
}

// Non-blocking Windows console line reader that pumps Qt/GUI REPL event hooks
// every 10 ms while waiting for keystrokes, with backspace & Up/Down history.
int read_repl_line(const char* prompt, bool interactive_tty, std::string& out_line) {
    out_line.clear();
    if (interactive_tty) {
        ensure_readline_init();
        std::cout << prompt << std::flush;
        size_t hist_idx = g_win_history.size();
        auto redraw_line = [&](size_t prev_len) {
            std::cout << '\r' << prompt << out_line;
            if (prev_len > out_line.size()) {
                std::cout << std::string(prev_len - out_line.size(), ' ');
                std::cout << '\r' << prompt << out_line;
            }
            std::cout << std::flush;
        };
        while (true) {
            if (g_sigint_requested) {
                g_sigint_requested = 0;
                std::cout << "^C\n" << std::flush;
                return -1;
            }
            auto hook = get_repl_event_hook();
            if (hook) hook();
            if (::_kbhit()) {
                int ch = ::_getch();
                if (ch == 0 || ch == 0xE0) {
                    int ext = ::_getch();
                    size_t prev_len = out_line.size();
                    if (ext == 72 && hist_idx > 0) {  // Up arrow
                        --hist_idx;
                        out_line = g_win_history[hist_idx];
                        redraw_line(prev_len);
                    } else if (ext == 80 && hist_idx < g_win_history.size()) {  // Down arrow
                        ++hist_idx;
                        out_line = (hist_idx < g_win_history.size()) ? g_win_history[hist_idx] : "";
                        redraw_line(prev_len);
                    }
                    continue;
                }
                if (ch == 3) {  // Ctrl-C
                    std::cout << "^C\n" << std::flush;
                    return -1;
                }
                if (ch == 4 || ch == 26) {  // Ctrl-D / Ctrl-Z
                    if (out_line.empty()) {
                        std::cout << "\n" << std::flush;
                        return 0;
                    }
                    continue;
                }
                if (ch == '\r' || ch == '\n') {
                    std::cout << "\n" << std::flush;
                    return 1;
                }
                if (ch == '\b' || ch == 127) {
                    if (!out_line.empty()) {
                        out_line.pop_back();
                        std::cout << "\b \b" << std::flush;
                    }
                    continue;
                }
                if (ch >= 32 && ch < 127) {
                    out_line.push_back(static_cast<char>(ch));
                    std::cout << static_cast<char>(ch) << std::flush;
                }
            } else {
                ::Sleep(hook ? 10 : 25);
            }
        }
    } else {
        std::cout << prompt << std::flush;
        if (!std::getline(std::cin, out_line)) {
            if (std::cin.fail() && g_sigint_requested) {
                g_sigint_requested = 0;
                std::cin.clear();
                std::cout << "\n" << std::flush;
                return -1;
            }
            std::cout << "\n" << std::flush;
            return 0;
        }
        return 1;
    }
}

#else

bool g_readline_initialized = false;
volatile bool g_in_readline = false;
volatile bool g_rl_interrupted = false;

void sigint_handler(int) {
    g_sigint_requested = 1;
}

// Non-blocking getc for GNU Readline that pumps any registered GUI event hook
// (e.g. Qt 6 QCoreApplication::processEvents) and handles SIGINT (Ctrl-C) cleanly.
int litorch_rl_getc(FILE* stream) {
    int fd = fileno(stream);
    while (true) {
        if (g_sigint_requested) {
            g_sigint_requested = 0;
            g_rl_interrupted = true;
            rl_done = 1;
            return '\n';
        }
        auto hook = get_repl_event_hook();
        if (hook) {
            hook();
        }
        struct pollfd pfd {};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int timeout_ms = hook ? 10 : 50;
        int ret = poll(&pfd, 1, timeout_ms);
        if (ret > 0) {
            if (pfd.revents & (POLLIN | POLLHUP | POLLERR)) {
                unsigned char c = 0;
                ssize_t n = read(fd, &c, 1);
                if (n <= 0) {
                    if (n < 0 && errno == EINTR) continue;
                    return EOF;
                }
                return static_cast<int>(c);
            }
        } else if (ret < 0 && errno != EINTR) {
            return EOF;
        }
    }
}

char* symbol_generator(const char* text, int state) {
    static std::vector<std::string> matches;
    static size_t idx = 0;
    if (state == 0) {
        matches.clear();
        idx = 0;
        std::string prefix(text);
        std::unordered_set<std::string> seen;

        static const char* kSpecialForms[] = {
            "define", "define-class", "define-method", "define-macro",
            "lambda", "let", "let*", "letrec", "letrec*",
            "if", "cond", "else", "case", "and", "or", "when", "unless",
            "begin", "do", "set!", "setq", "quote", "quasiquote",
            "try", "catch", "fields", "constructor", "method", "self", "super",
            "help", "doc", "break", "continue", "abort",
            nullptr
        };
        for (int i = 0; kSpecialForms[i]; ++i) {
            std::string s(kSpecialForms[i]);
            if (s.rfind(prefix, 0) == 0 && seen.insert(s).second) {
                matches.push_back(std::move(s));
            }
        }
        // Walk lexical env chain (includes frame locals, self fields, and globals!)
        for (EnvObj* cur = g_completion_env; cur != nullptr; cur = cur->parent()) {
            if (InstanceObj* bself = cur->bound_self()) {
                bself->for_each_field([&](SymbolObj* sym, const Val&) {
                    const std::string& name = sym->name();
                    if (name.rfind(prefix, 0) == 0 && seen.insert(name).second) {
                        matches.push_back(name);
                    }
                });
            }
            for (const auto& kv : cur->bindings()) {
                const std::string& name = kv.first->name();
                if (name.rfind(prefix, 0) == 0 && seen.insert(name).second) {
                    matches.push_back(name);
                }
            }
        }
    }
    if (idx < matches.size()) {
        return strdup(matches[idx++].c_str());
    }
    return nullptr;
}

char** litorch_completion(const char* text, int start, int end) {
    (void)start;
    (void)end;
    rl_attempted_completion_over = 1;
    return rl_completion_matches(text, symbol_generator);
}

std::string history_path() {
    const char* home = std::getenv("HOME");
    if (!home || !*home) return "";
    return std::string(home) + "/.litorch_history";
}

void ensure_readline_init() {
    if (g_readline_initialized) return;
    g_readline_initialized = true;
    rl_catch_signals = 0;
    rl_getc_function = litorch_rl_getc;
    rl_attempted_completion_function = litorch_completion;
    rl_completer_word_break_characters = const_cast<char*>(" \t\n()[]{}\"' ;,`");
    rl_bind_key('\t', rl_complete);
    using_history();
    std::string hf = history_path();
    if (!hf.empty()) {
        read_history(hf.c_str());
    }
}

void add_repl_history(const std::string& line) {
    if (!line.empty()) {
        add_history(line.c_str());
    }
}

void save_repl_history() {
    std::string hf = history_path();
    if (!hf.empty()) {
        write_history(hf.c_str());
    }
}

// Read one balanced line from Readline (if TTY) or std::cin (if piped).
// Returns: 1 = got line, 0 = EOF, -1 = interrupted by Ctrl-C.
int read_repl_line(const char* prompt, bool interactive_tty, std::string& out_line) {
    out_line.clear();
    if (interactive_tty) {
        ensure_readline_init();
        g_rl_interrupted = false;
        g_in_readline = true;
        char* raw = readline(prompt);
        g_in_readline = false;
        if (g_rl_interrupted) {
            g_rl_interrupted = false;
            if (raw) std::free(raw);
            std::cout << "\n" << std::flush;
            return -1;
        }
        if (!raw) {
            std::cout << "\n" << std::flush;
            return 0;
        }
        out_line = raw;
        std::free(raw);
        return 1;
    } else {
        std::cout << prompt << std::flush;
        if (!std::getline(std::cin, out_line)) {
            if (std::cin.fail() && g_sigint_requested) {
                g_sigint_requested = 0;
                std::cin.clear();
                std::cout << "\n" << std::flush;
                return -1;
            }
            std::cout << "\n" << std::flush;
            return 0;
        }
        return 1;
    }
}

#endif

std::string trim_ws(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

// Return true if `trimmed` begins with a colon-prefixed symbol bound to a macro or procedure in `env`
// (e.g., `:p fibo`, `:time (+ 1 2)`), enabling unparenthesized REPL command invocation.
bool is_lisp_colon_command(const std::string& trimmed, EnvObj* env) {
    if (trimmed.size() < 2 || trimmed[0] != ':' || !env) return false;
    size_t end = trimmed.find_first_of(" \t\r\n()[]\"';,`");
    std::string tok = (end == std::string::npos) ? trimmed : trimmed.substr(0, end);
    if (tok.size() < 2) return false;
    Val bound;
    if (env->lookup(intern_symbol(tok), bound)) {
        return bound.is_macro() || bound.is_procedure();
    }
    return false;
}

void print_break_help() {
    std::cout
        << "Break Debugger Commands:\n"
        << "  <expr>              Evaluate Scheme expression in the current lexical context\n"
        << "  :c / :cont          Resume execution (or press Ctrl-D)\n"
        << "  (continue [val])    Resume execution, returning `val` from `(break)`\n"
        << "  :a / :abort         Abort current computation (or `(abort)`)\n"
        << "  :l / :locals        Show local variables, upvalues, and `self` fields in frame\n"
        << "  :bt / :where        Show active call stack backtrace\n"
        << "  :up / :down         Move up (to caller) or down (to callee) in the call stack\n"
        << "  :frame <N>          Switch active inspection frame to #N (0 = innermost)\n"
        << "  :gc                 Print current `(gc-stats)`\n"
        << "  :h / :help          Show this help message\n"
        << std::flush;
}

void print_env_locals(EnvObj* env) {
    if (!env) {
        std::cout << "  (no environment)\n";
        return;
    }
    bool any = false;
    if (InstanceObj* bself = env->bound_self()) {
        std::cout << "  self (" << bself->cls()->name() << "):\n";
        bself->for_each_field([&](SymbolObj* sym, const Val& val) {
            std::cout << "    " << sym->name() << " = " << val.to_repr() << "\n";
            any = true;
        });
    }
    // Print bindings from non-root frames (local scopes)
    EnvObj* cur = env;
    int level = 0;
    while (cur && cur->parent() != nullptr) {
        if (!cur->bindings().empty()) {
            if (level > 0) std::cout << "  -- enclosing lexical scope " << level << " --\n";
            for (const auto& kv : cur->bindings()) {
                std::cout << "  " << kv.first->name() << " = " << kv.second.to_repr() << "\n";
                any = true;
            }
        }
        cur = cur->parent();
        ++level;
    }
    if (!any) {
        std::cout << "  (top-level / no local bindings)\n";
    }
    std::cout << std::flush;
}

void print_backtrace(const std::vector<VmFrameSummary>& bt, size_t selected_rev_idx) {
    if (bt.empty()) {
        std::cout << "  #0  <top-level / interpreter frame>\n" << std::flush;
        return;
    }
    // bt is ordered outermost [0] .. innermost [bt.size()-1].
    // Display #0 as innermost (standard gdb/Lisp convention).
    size_t n = bt.size();
    for (size_t rev = 0; rev < n; ++rev) {
        const auto& f = bt[n - 1 - rev];
        const char* mark = (rev == selected_rev_idx) ? "=>" : "  ";
        std::string fname = f.name.empty() ? "<lambda>" : f.name;
        std::cout << mark << " #" << rev << "  " << fname;
        if (!f.source_file.empty()) {
            std::cout << "  [" << f.source_file;
            if (f.line > 0) std::cout << ":" << f.line;
            std::cout << "]";
        } else if (f.line > 0) {
            std::cout << "  [line " << f.line << "]";
        }
        std::cout << "  (pc=" << f.pc << ")\n";
    }
    std::cout << std::flush;
}

}  // namespace

void install_sigint_handler() {
#if defined(_WIN32)
    ::SetConsoleCtrlHandler(win_console_ctrl_handler, TRUE);
#else
    struct sigaction sa {};
    sa.sa_handler = sigint_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;  // intentionally no SA_RESTART so poll()/read() wake immediately
    sigaction(SIGINT, &sa, nullptr);
#endif
}

void restore_default_sigint_handler() {
#if defined(_WIN32)
    ::SetConsoleCtrlHandler(win_console_ctrl_handler, FALSE);
#else
    struct sigaction sa {};
    sa.sa_handler = SIG_DFL;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
#endif
}

int break_repl_depth() {
    return g_break_depth;
}

Val enter_break_repl(const std::string& reason, EnvObj* fallback_env, bool capture_vm) {
    struct DepthGuard {
        EnvObj* prev_comp;
        DepthGuard() : prev_comp(g_completion_env) { ++g_break_depth; }
        ~DepthGuard() {
            --g_break_depth;
            g_completion_env = prev_comp;
        }
    } dguard;

    const bool interactive_tty = stdin_is_tty();
    const size_t n_vm_frames = capture_vm ? vm_frame_count() : 0;
    const bool using_vm = (n_vm_frames > 0);

    size_t rev_idx = 0;  // 0 = innermost VM frame
    VmDebugContext vm_ctx;
    Rc<EnvObj> active_env;

    auto load_frame = [&](size_t new_rev_idx) {
        if (using_vm) {
            if (new_rev_idx >= n_vm_frames) return;
            rev_idx = new_rev_idx;
            size_t abs_idx = n_vm_frames - 1 - rev_idx;
            vm_ctx = vm_build_frame_env(abs_idx);
            active_env = vm_ctx.env;
        } else {
            active_env = Rc<EnvObj>::borrow(fallback_env);
        }
        g_completion_env = active_env.get();
    };

    load_frame(0);

    // Banner
    std::cout << "\n[BREAK " << g_break_depth << "] " << reason;
    if (using_vm) {
        auto bt = vm_backtrace();
        if (!bt.empty()) {
            const auto& top = bt.back();
            std::cout << " in " << (top.name.empty() ? "<lambda>" : top.name);
            if (!top.source_file.empty()) {
                std::cout << " (" << top.source_file;
                if (top.line > 0) std::cout << ":" << top.line;
                std::cout << ")";
            } else if (top.line > 0) {
                std::cout << " (line " << top.line << ")";
            }
        }
    }
    std::cout << "\nType :c to continue, :locals, :bt, :abort, or :help.\n" << std::flush;

    std::string prompt_main = "break[" + std::to_string(g_break_depth) + "]> ";
    std::string prompt_cont = "........> ";
    std::string buffer;
    bool colon_wrapped = false;

    while (true) {
        const char* prompt = buffer.empty() ? prompt_main.c_str() : prompt_cont.c_str();
        std::string line;
        int status = read_repl_line(prompt, interactive_tty, line);
        if (status == -1) {
            buffer.clear();
            colon_wrapped = false;
            continue;
        }
        if (status == 0) {
            // EOF / Ctrl-D resumes execution
            if (using_vm) vm_sync_frame_env(vm_ctx);
            return Val::make_void();
        }

        if (buffer.empty()) {
            std::string cmd = trim_ws(line);
            if (cmd.empty()) continue;

            if (cmd == ":c" || cmd == ":cont" || cmd == ":continue") {
                if (using_vm) vm_sync_frame_env(vm_ctx);
                return Val::make_void();
            }
            if (cmd == ":a" || cmd == ":abort" || cmd == ":q" || cmd == ":quit") {
                throw BreakAbortError("Aborted from break REPL");
            }
            if (cmd == ":h" || cmd == ":help") {
                print_break_help();
                continue;
            }
            if ((cmd.size() > 3 && cmd.rfind(":h ", 0) == 0) ||
                (cmd.size() > 3 && cmd.rfind(":h\t", 0) == 0)) {
                line = "(help " + cmd.substr(3) + ")";
            } else if ((cmd.size() > 6 && cmd.rfind(":help ", 0) == 0) ||
                       (cmd.size() > 6 && cmd.rfind(":help\t", 0) == 0)) {
                line = "(help " + cmd.substr(6) + ")";
            } else if (cmd == ":l" || cmd == ":locals") {
                if (using_vm) {
                    vm_sync_frame_env(vm_ctx);
                    vm_print_frame_locals(n_vm_frames - 1 - rev_idx);
                } else {
                    print_env_locals(active_env.get());
                }
                continue;
            }
            if (cmd == ":bt" || cmd == ":where") {
                if (using_vm) {
                    auto bt = vm_backtrace();
                    // Limit backtrace to the frames active when this break started
                    if (bt.size() > n_vm_frames) bt.resize(n_vm_frames);
                    print_backtrace(bt, rev_idx);
                } else {
                    print_backtrace({}, 0);
                }
                continue;
            }
            if (cmd == ":up") {
                if (!using_vm || rev_idx + 1 >= n_vm_frames) {
                    std::cout << "Already at outermost frame.\n" << std::flush;
                } else {
                    vm_sync_frame_env(vm_ctx);
                    load_frame(rev_idx + 1);
                    auto bt = vm_backtrace();
                    if (bt.size() > n_vm_frames) bt.resize(n_vm_frames);
                    const auto& f = bt[n_vm_frames - 1 - rev_idx];
                    std::cout << "Switched to frame #" << rev_idx << " ("
                              << (f.name.empty() ? "<lambda>" : f.name) << ")\n" << std::flush;
                }
                continue;
            }
            if (cmd == ":down") {
                if (!using_vm || rev_idx == 0) {
                    std::cout << "Already at innermost frame.\n" << std::flush;
                } else {
                    vm_sync_frame_env(vm_ctx);
                    load_frame(rev_idx - 1);
                    auto bt = vm_backtrace();
                    if (bt.size() > n_vm_frames) bt.resize(n_vm_frames);
                    const auto& f = bt[n_vm_frames - 1 - rev_idx];
                    std::cout << "Switched to frame #" << rev_idx << " ("
                              << (f.name.empty() ? "<lambda>" : f.name) << ")\n" << std::flush;
                }
                continue;
            }
            if (cmd.rfind(":frame ", 0) == 0) {
                std::string num_s = trim_ws(cmd.substr(7));
                try {
                    size_t idx = static_cast<size_t>(std::stoul(num_s));
                    if (!using_vm || idx >= n_vm_frames) {
                        std::cout << "Frame #" << idx << " out of range (0.."
                                  << (n_vm_frames > 0 ? n_vm_frames - 1 : 0) << ").\n" << std::flush;
                    } else {
                        vm_sync_frame_env(vm_ctx);
                        load_frame(idx);
                        auto bt = vm_backtrace();
                        if (bt.size() > n_vm_frames) bt.resize(n_vm_frames);
                        const auto& f = bt[n_vm_frames - 1 - rev_idx];
                        std::cout << "Switched to frame #" << rev_idx << " ("
                                  << (f.name.empty() ? "<lambda>" : f.name) << ")\n" << std::flush;
                    }
                } catch (...) {
                    std::cout << "Usage: :frame <N>\n" << std::flush;
                }
                continue;
            }
            if (cmd == ":gc") {
                line = "(gc-stats)";
            } else if (is_lisp_colon_command(cmd, active_env.get())) {
                colon_wrapped = true;
                line = cmd;
            }
        }

        if (!buffer.empty()) buffer += "\n";
        buffer += line;

        int bal = check_parens_balance(buffer);
        if (bal > 0) continue;
        if (bal < 0) {
            std::cerr << "Read error: unexpected closing delimiter\n";
            buffer.clear();
            colon_wrapped = false;
            continue;
        }
        if (interactive_tty && !buffer.empty()) {
            add_repl_history(buffer);
        }

        std::string to_eval = colon_wrapped ? ("(" + buffer + ")") : buffer;
        try {
            auto forms = read_all(to_eval, "<break>");
            for (auto& form : forms) {
                Val res = eval(std::move(form), active_env);
                if (using_vm) vm_sync_frame_env(vm_ctx);
                if (!res.is_void()) {
                    std::cout << "=> " << res.to_repr() << "\n" << std::flush;
                }
            }
        } catch (const BreakContinueSignal& sig) {
            if (using_vm) vm_sync_frame_env(vm_ctx);
            return sig.value;
        } catch (const BreakAbortError&) {
            throw;
        } catch (const LispError& e) {
            std::cerr << "Error: " << e.format_with_trace() << "\n" << std::flush;
        } catch (const std::exception& e) {
            std::cerr << "Error: " << e.what() << "\n" << std::flush;
        }
        buffer.clear();
        colon_wrapped = false;
    }
}

void run_top_repl(Interpreter& interp) {
    bool interactive_tty = stdin_is_tty();
    g_completion_env = interp.global_env().get();
    if (interactive_tty) {
        ensure_readline_init();
    }

    std::cout << "LiTorch Lisp (Scheme lexical binding + OOP + C/C++ FFI + PyTorch + RefCount GC)\n"
              << "Type (help) or :h <sym> for online docs, :p <obj> to pretty-print, :gc for GC stats, Ctrl-C to break, or Ctrl-D / :quit to exit.\n";

    std::string buffer;
    bool colon_wrapped = false;
    while (true) {
        const char* prompt = buffer.empty() ? "litorch> " : ".......> ";
        std::string line;
        int status = read_repl_line(prompt, interactive_tty, line);
        if (status == -1) {
            buffer.clear();
            colon_wrapped = false;
            continue;
        }
        if (status == 0) {
            break;
        }

        if (buffer.empty()) {
            std::string cmd = trim_ws(line);
            if (cmd.empty()) continue;
            if (cmd == ":quit" || cmd == ":q") break;
            if (cmd == ":help" || cmd == ":h") {
                line = "(help)";
            } else if ((cmd.size() > 3 && cmd.rfind(":h ", 0) == 0) ||
                       (cmd.size() > 3 && cmd.rfind(":h\t", 0) == 0)) {
                line = "(help " + cmd.substr(3) + ")";
            } else if ((cmd.size() > 6 && cmd.rfind(":help ", 0) == 0) ||
                       (cmd.size() > 6 && cmd.rfind(":help\t", 0) == 0)) {
                line = "(help " + cmd.substr(6) + ")";
            } else if (cmd == ":gc") {
                line = "(gc-stats)";
            } else if (is_lisp_colon_command(cmd, interp.global_env().get())) {
                colon_wrapped = true;
                line = cmd;
            }
        }

        if (!buffer.empty()) buffer += "\n";
        buffer += line;

        int bal = check_parens_balance(buffer);
        if (bal > 0) continue;
        if (bal < 0) {
            std::cerr << "Read error: unexpected closing delimiter\n";
            buffer.clear();
            colon_wrapped = false;
            continue;
        }
        if (interactive_tty && !buffer.empty()) {
            add_repl_history(buffer);
        }

        std::string to_eval = colon_wrapped ? ("(" + buffer + ")") : buffer;
        try {
            auto forms = read_all(to_eval, "<repl>");
            for (auto& form : forms) {
                Val res = eval(std::move(form), interp.global_env());
                if (!res.is_void()) {
                    std::cout << "=> " << res.to_repr() << "\n";
                }
            }
        } catch (const BreakAbortError& e) {
            std::cerr << e.what() << ".\n";
        } catch (const LispError& e) {
            std::cerr << "Error: " << e.format_with_trace() << "\n";
        } catch (const std::exception& e) {
            std::cerr << "Error: " << e.what() << "\n";
        }
        buffer.clear();
        colon_wrapped = false;
    }

    if (interactive_tty) {
        save_repl_history();
    }
    g_completion_env = nullptr;
}

void register_debug(EnvObj* env) {
    auto def = [&](const char* name, BuiltinFn fn) {
        env->define(name, make_builtin(name, std::move(fn)));
    };

    def("break", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        std::string reason = "(break)";
        if (!args.empty()) {
            std::ostringstream oss;
            for (size_t i = 0; i < args.size(); ++i) {
                if (i > 0) oss << " ";
                if (args[i].is_string()) {
                    oss << args[i].as_string()->value();
                } else {
                    oss << args[i].to_repr();
                }
            }
            reason = oss.str();
        }
        return enter_break_repl(reason, call_env, /*capture_vm=*/true);
    });

    def("continue", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (g_break_depth <= 0) {
            throw LispError("continue: not currently inside a break REPL");
        }
        if (args.size() > 1) {
            throw LispError("continue: expects 0 or 1 return value");
        }
        Val ret = args.empty() ? Val::make_void() : args[0];
        throw BreakContinueSignal{std::move(ret)};
    });

    def("abort", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::string msg = "Aborted";
        if (!args.empty()) {
            msg = args[0].is_string() ? args[0].as_string()->value() : args[0].to_repr();
        }
        throw BreakAbortError(msg);
    });
}

}  // namespace litorch
