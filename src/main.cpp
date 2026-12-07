#include "eval.hpp"
#include "gc.hpp"
#include "reader.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <poll.h>
#include <readline/history.h>
#include <readline/readline.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

litorch::Interpreter* g_repl_interp = nullptr;

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options] [file.scm [args...]]\n"
              << "Options:\n"
              << "  -e <expr>       Evaluate Scheme expression and exit\n"
              << "  --no-prelude    Do not load lib/prelude.scm\n"
              << "  -h, --help      Show this help message\n";
}

// Non-blocking getc for GNU Readline that pumps any registered GUI event hook
// (e.g. Qt 6 QCoreApplication::processEvents) while waiting for keystrokes.
int litorch_rl_getc(FILE* stream) {
    int fd = fileno(stream);
    while (true) {
        auto hook = litorch::get_repl_event_hook();
        if (hook) {
            hook();
        }
        struct pollfd pfd {};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int timeout_ms = hook ? 10 : -1;
        int ret = poll(&pfd, 1, timeout_ms);
        if (ret > 0) {
            if (pfd.revents & (POLLIN | POLLHUP | POLLERR)) {
                unsigned char c = 0;
                ssize_t n = read(fd, &c, 1);
                if (n <= 0) return EOF;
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

        static const char* kSpecialForms[] = {
            "define", "define-class", "define-method", "define-macro",
            "lambda", "let", "let*", "letrec", "letrec*",
            "if", "cond", "else", "case", "and", "or", "when", "unless",
            "begin", "do", "set!", "setq", "quote", "quasiquote",
            "try", "catch", "fields", "constructor", "method", "self", "super",
            "help", "doc",
            nullptr
        };
        for (int i = 0; kSpecialForms[i]; ++i) {
            std::string s(kSpecialForms[i]);
            if (s.rfind(prefix, 0) == 0) {
                matches.push_back(std::move(s));
            }
        }
        if (g_repl_interp) {
            for (const auto& kv : g_repl_interp->global_env()->bindings()) {
                const std::string& name = kv.first->name();
                if (name.rfind(prefix, 0) == 0) {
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

void eval_repl_buffer(litorch::Interpreter& interp, const std::string& buffer) {
    try {
        auto forms = litorch::read_all(buffer, "<repl>");
        for (auto& form : forms) {
            litorch::Val res = litorch::eval(std::move(form), interp.global_env());
            if (!res.is_void()) {
                std::cout << "=> " << res.to_repr() << "\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
    }
}

void run_repl(litorch::Interpreter& interp) {
    bool interactive_tty = (isatty(STDIN_FILENO) != 0);
    std::string hist_file;

    if (interactive_tty) {
        g_repl_interp = &interp;
        rl_getc_function = litorch_rl_getc;
        rl_attempted_completion_function = litorch_completion;
        rl_completer_word_break_characters = const_cast<char*>(" \t\n()[]\"';,`");
        rl_bind_key('\t', rl_complete);
        using_history();
        hist_file = history_path();
        if (!hist_file.empty()) {
            read_history(hist_file.c_str());
        }
    }

    std::cout << "LiTorch Lisp (Scheme lexical binding + OOP + C/C++ FFI + PyTorch + RefCount GC)\n"
              << "Type (help) for online docs, :gc for GC stats, or Ctrl-D / :quit to exit.\n";

    std::string buffer;
    while (true) {
        const char* prompt = buffer.empty() ? "litorch> " : ".......> ";
        std::string line;

        if (interactive_tty) {
            char* raw = readline(prompt);
            if (!raw) {
                std::cout << "\n";
                break;
            }
            line = raw;
            std::free(raw);
        } else {
            std::cout << prompt << std::flush;
            if (!std::getline(std::cin, line)) {
                std::cout << "\n";
                break;
            }
        }

        if (buffer.empty()) {
            if (line == ":quit" || line == ":q") break;
            if (line == ":help" || line == ":h") {
                eval_repl_buffer(interp, "(help)");
                continue;
            }
            if (line == ":gc") {
                eval_repl_buffer(interp, "(gc-stats)");
                continue;
            }
            if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
                continue;
            }
        }

        if (!buffer.empty()) buffer += "\n";
        buffer += line;

        int bal = litorch::check_parens_balance(buffer);
        if (bal > 0) {
            continue;  // wait for closing delimiters
        }
        if (bal < 0) {
            std::cerr << "Read error: unexpected closing delimiter\n";
            buffer.clear();
            continue;
        }
        if (interactive_tty && !buffer.empty()) {
            add_history(buffer.c_str());
        }
        eval_repl_buffer(interp, buffer);
        buffer.clear();
    }

    if (interactive_tty) {
        if (!hist_file.empty()) {
            write_history(hist_file.c_str());
        }
        g_repl_interp = nullptr;
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool load_prelude = true;
    std::string eval_expr;
    std::string script_path;
    std::vector<litorch::Val> script_args;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--no-prelude") {
            load_prelude = false;
        } else if (arg == "-e") {
            if (i + 1 >= argc) {
                std::cerr << "Error: -e requires an expression argument\n";
                return 1;
            }
            eval_expr = argv[++i];
        } else if (script_path.empty()) {
            script_path = arg;
            for (int j = i + 1; j < argc; ++j) {
                script_args.push_back(litorch::make_string(argv[j]));
            }
            break;
        }
    }

    try {
        litorch::Interpreter interp(load_prelude);
        interp.global_env()->define("*args*", litorch::vec_to_list(script_args));

        if (!eval_expr.empty()) {
            litorch::Val res = interp.eval_code(eval_expr, "<cli>");
            if (!res.is_void()) {
                std::cout << res.to_repr() << "\n";
            }
            return 0;
        }

        if (!script_path.empty()) {
            (void)interp.eval_file(script_path);
            return 0;
        }

        run_repl(interp);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << "\n";
        return 1;
    }
}
