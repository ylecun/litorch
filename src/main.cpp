#include "debug.hpp"
#include "eval.hpp"
#include "gc.hpp"
#include "reader.hpp"
#include "remote.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#if defined(_WIN32)
#  include <fcntl.h>
#  include <io.h>
#else
#  include <unistd.h>
#endif

namespace {

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options] [file.scm [args...]]\n"
              << "Options:\n"
              << "  -e <expr>             Evaluate Scheme expression and exit\n"
              << "  --no-prelude          Do not load lib/prelude.scm\n"
              << "  --worker              Run as a binary RPC remote worker (stdio)\n"
              << "  --serve [host:]port   Run as a binary RPC TCP server\n"
              << "  -h, --help            Show this help message\n";
}

}  // namespace

int main(int argc, char** argv) {
    bool load_prelude = true;
    bool worker_mode = false;
    std::string serve_spec;
    int serve_max_clients = 0;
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
        } else if (arg == "--worker") {
            worker_mode = true;
        } else if (arg == "--serve" || arg == "--serve-once") {
            if (i + 1 >= argc) {
                std::cerr << "Error: " << arg << " requires a [host:]port argument\n";
                return 1;
            }
            serve_spec = argv[++i];
            if (arg == "--serve-once") serve_max_clients = 1;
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

    // In --worker mode, isolate the binary RPC stdout channel BEFORE initializing
    // the interpreter or libtorch, redirecting any normal stdout prints to stderr.
    int rpc_in_fd = -1;
    int rpc_out_fd = -1;
    if (worker_mode) {
#if defined(_WIN32)
        rpc_in_fd = ::_dup(::_fileno(stdin));
        rpc_out_fd = ::_dup(::_fileno(stdout));
        ::_dup2(::_fileno(stderr), ::_fileno(stdout));
        ::_setmode(rpc_in_fd, _O_BINARY);
        ::_setmode(rpc_out_fd, _O_BINARY);
#else
        rpc_in_fd = ::dup(STDIN_FILENO);
        rpc_out_fd = ::dup(STDOUT_FILENO);
        ::dup2(STDERR_FILENO, STDOUT_FILENO);
#endif
    } else if (serve_spec.empty()) {
        // Enable Ctrl-C (SIGINT) -> interactive break REPL in scripts, -e, and REPL
        litorch::install_sigint_handler();
    }

    try {
        litorch::Interpreter interp(load_prelude);
        interp.global_env()->define("*args*", litorch::vec_to_list(script_args));
        bool is_interactive = !worker_mode && serve_spec.empty() && eval_expr.empty() && script_path.empty();
        interp.global_env()->define("*interactive*", litorch::Val::make_bool(is_interactive));

        if (worker_mode) {
            int rc = litorch::run_remote_worker(interp, rpc_in_fd, rpc_out_fd);
#if defined(_WIN32)
            ::_close(rpc_in_fd);
            ::_close(rpc_out_fd);
#else
            ::close(rpc_in_fd);
            ::close(rpc_out_fd);
#endif
            return rc;
        }

        if (!serve_spec.empty()) {
            return litorch::run_remote_server(interp, serve_spec, serve_max_clients);
        }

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

        litorch::run_top_repl(interp);
        return 0;
    } catch (const litorch::BreakAbortError& e) {
        std::cerr << e.what() << ".\n";
        return 130;
    } catch (const litorch::LispError& e) {
        std::cerr << "Fatal error: " << e.format_with_trace() << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << "\n";
        return 1;
    }
}
