// src/os_ext.cpp — Native C++17 POSIX, Process, Filesystem, Socket, Time, Regex & Crypto Extension
//
// Build: `make os` -> `build/liblitorch_os.so` (zero external dependencies; Linux & macOS)
// Loaded automatically by `packages/os/init.scm` via `(import "os")` or `(import "os" as 'os)`.

#include "litorch_ffi_core.hpp"
#include "platform.hpp"

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <glob.h>
#include <grp.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <pwd.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utime.h>

#ifdef __APPLE__
#include <crt_externs.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#else
#include <sys/sysinfo.h>
extern char** environ;
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace litorch_os {

using namespace litorch;
namespace fs = std::filesystem;

namespace {

// ==================== Helpers ====================

inline std::string errno_str(int err) {
    return std::string(std::strerror(err));
}

[[noreturn]] void throw_posix(const std::string& fn, const std::string& target = "", int err = errno) {
    std::ostringstream oss;
    oss << fn;
    if (!target.empty()) oss << " (" << target << ")";
    oss << ": " << errno_str(err) << " [errno=" << err << "]";
    throw LispError(oss.str());
}

void check_arity(const char* name, const std::vector<Val>& args, size_t n) {
    if (args.size() != n) {
        throw LispError(std::string(name) + ": expected " + std::to_string(n) +
                        " argument(s), got " + std::to_string(args.size()));
    }
}

void check_arity_range(const char* name, const std::vector<Val>& args, size_t lo, size_t hi) {
    if (args.size() < lo || args.size() > hi) {
        throw LispError(std::string(name) + ": expected " + std::to_string(lo) + ".." +
                        std::to_string(hi) + " argument(s), got " + std::to_string(args.size()));
    }
}

std::string expect_str(const char* name, const Val& v) {
    if (v.is_string()) return v.as_string()->value();
    if (v.is_symbol()) return v.as_symbol()->name();
    throw LispError(std::string(name) + ": expected string or symbol, got " + v.type_name());
}

int64_t expect_int(const char* name, const Val& v) {
    if (v.is_int()) return v.as_int();
    if (v.is_float()) return static_cast<int64_t>(v.as_float());
    throw LispError(std::string(name) + ": expected integer, got " + v.type_name());
}

double expect_num(const char* name, const Val& v) {
    if (v.is_number()) return v.as_number();
    throw LispError(std::string(name) + ": expected number, got " + v.type_name());
}

char** get_environ_ptr() {
#ifdef __APPLE__
    return *_NSGetEnviron();
#else
    return environ;
#endif
}

std::string mode_to_rwx(mode_t m) {
    std::string s(10, '-');
    if (S_ISDIR(m)) s[0] = 'd';
    else if (S_ISLNK(m)) s[0] = 'l';
    else if (S_ISFIFO(m)) s[0] = 'p';
    else if (S_ISSOCK(m)) s[0] = 's';
    else if (S_ISCHR(m)) s[0] = 'c';
    else if (S_ISBLK(m)) s[0] = 'b';
    s[1] = (m & S_IRUSR) ? 'r' : '-';
    s[2] = (m & S_IWUSR) ? 'w' : '-';
    s[3] = (m & S_ISUID) ? ((m & S_IXUSR) ? 's' : 'S') : ((m & S_IXUSR) ? 'x' : '-');
    s[4] = (m & S_IRGRP) ? 'r' : '-';
    s[5] = (m & S_IWGRP) ? 'w' : '-';
    s[6] = (m & S_ISGID) ? ((m & S_IXGRP) ? 's' : 'S') : ((m & S_IXGRP) ? 'x' : '-');
    s[7] = (m & S_IROTH) ? 'r' : '-';
    s[8] = (m & S_IWOTH) ? 'w' : '-';
    s[9] = (m & S_ISVTX) ? ((m & S_IXOTH) ? 't' : 'T') : ((m & S_IXOTH) ? 'x' : '-');
    return s;
}

const char* mode_to_type_sym(mode_t m) {
    if (S_ISREG(m)) return "file";
    if (S_ISDIR(m)) return "dir";
    if (S_ISLNK(m)) return "symlink";
    if (S_ISFIFO(m)) return "fifo";
    if (S_ISSOCK(m)) return "socket";
    if (S_ISCHR(m)) return "char";
    if (S_ISBLK(m)) return "block";
    return "other";
}

Val stat_to_dict(const struct stat& st) {
    Val d = make_dict();
    auto* dm = d.as_dict();
    dm->set_sym("size", Val::make_int(static_cast<int64_t>(st.st_size)));
    dm->set_sym("mode", Val::make_int(static_cast<int64_t>(st.st_mode & 07777)));
    dm->set_sym("raw-mode", Val::make_int(static_cast<int64_t>(st.st_mode)));
    dm->set_sym("perms", make_string(mode_to_rwx(st.st_mode)));
    dm->set_sym("type", make_symbol(mode_to_type_sym(st.st_mode)));
    dm->set_sym("uid", Val::make_int(static_cast<int64_t>(st.st_uid)));
    dm->set_sym("gid", Val::make_int(static_cast<int64_t>(st.st_gid)));
    struct passwd* pw = ::getpwuid(st.st_uid);
    struct group* gr = ::getgrgid(st.st_gid);
    dm->set_sym("user", make_string(pw ? pw->pw_name : std::to_string(st.st_uid)));
    dm->set_sym("group", make_string(gr ? gr->gr_name : std::to_string(st.st_gid)));
    dm->set_sym("nlink", Val::make_int(static_cast<int64_t>(st.st_nlink)));
    dm->set_sym("ino", Val::make_int(static_cast<int64_t>(st.st_ino)));
    dm->set_sym("dev", Val::make_int(static_cast<int64_t>(st.st_dev)));
    dm->set_sym("blocks", Val::make_int(static_cast<int64_t>(st.st_blocks)));
    dm->set_sym("blksize", Val::make_int(static_cast<int64_t>(st.st_blksize)));
#ifdef __APPLE__
    double atime = static_cast<double>(st.st_atimespec.tv_sec) + static_cast<double>(st.st_atimespec.tv_nsec) * 1e-9;
    double mtime = static_cast<double>(st.st_mtimespec.tv_sec) + static_cast<double>(st.st_mtimespec.tv_nsec) * 1e-9;
    double ctime = static_cast<double>(st.st_ctimespec.tv_sec) + static_cast<double>(st.st_ctimespec.tv_nsec) * 1e-9;
#else
    double atime = static_cast<double>(st.st_atim.tv_sec) + static_cast<double>(st.st_atim.tv_nsec) * 1e-9;
    double mtime = static_cast<double>(st.st_mtim.tv_sec) + static_cast<double>(st.st_mtim.tv_nsec) * 1e-9;
    double ctime = static_cast<double>(st.st_ctim.tv_sec) + static_cast<double>(st.st_ctim.tv_nsec) * 1e-9;
#endif
    dm->set_sym("atime", Val::make_float(atime));
    dm->set_sym("mtime", Val::make_float(mtime));
    dm->set_sym("ctime", Val::make_float(ctime));
    return d;
}

// ==================== Signals ====================

struct SigEntry {
    const char* name;
    int num;
};

const SigEntry kSignals[] = {
    {"SIGHUP", SIGHUP},
    {"SIGINT", SIGINT},
    {"SIGQUIT", SIGQUIT},
    {"SIGILL", SIGILL},
    {"SIGTRAP", SIGTRAP},
    {"SIGABRT", SIGABRT},
    {"SIGFPE", SIGFPE},
    {"SIGKILL", SIGKILL},
    {"SIGBUS", SIGBUS},
    {"SIGSEGV", SIGSEGV},
    {"SIGPIPE", SIGPIPE},
    {"SIGALRM", SIGALRM},
    {"SIGTERM", SIGTERM},
    {"SIGUSR1", SIGUSR1},
    {"SIGUSR2", SIGUSR2},
    {"SIGCHLD", SIGCHLD},
    {"SIGCONT", SIGCONT},
    {"SIGSTOP", SIGSTOP},
    {"SIGTSTP", SIGTSTP},
    {"SIGTTIN", SIGTTIN},
    {"SIGTTOU", SIGTTOU},
    {"SIGURG", SIGURG},
    {"SIGXCPU", SIGXCPU},
    {"SIGXFSZ", SIGXFSZ},
    {"SIGVTALRM", SIGVTALRM},
    {"SIGPROF", SIGPROF},
    {"SIGWINCH", SIGWINCH},
};

int parse_signal_val(const Val& v) {
    if (v.is_int()) return static_cast<int>(v.as_int());
    std::string s = expect_str("signal", v);
    std::string up = s;
    std::transform(up.begin(), up.end(), up.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    if (up.rfind("SIG", 0) != 0) up = "SIG" + up;
    for (const auto& e : kSignals) {
        if (up == e.name) return e.num;
    }
    throw LispError("unknown signal: " + s);
}

std::string signal_to_name(int sig) {
    for (const auto& e : kSignals) {
        if (e.num == sig) return e.name;
    }
    return "SIG" + std::to_string(sig);
}

constexpr int kMaxSig = 64;
std::atomic<int> g_sig_counts[kMaxSig];

void os_signal_handler(int sig) {
    if (sig > 0 && sig < kMaxSig) {
        g_sig_counts[sig].fetch_add(1, std::memory_order_relaxed);
    }
}

void set_cloexec(int fd) {
    if (fd >= 0) {
        int flags = ::fcntl(fd, F_GETFD);
        if (flags >= 0) ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
    }
}

void set_nonblock(int fd, bool nb) {
    if (fd < 0) return;
    int flags = ::fcntl(fd, F_GETFL);
    if (flags < 0) return;
    if (nb) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    else ::fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
}

// ==================== Subprocess Handle ====================

struct OsProcess {
    pid_t pid = -1;
    int stdin_fd = -1;
    int stdout_fd = -1;
    int stderr_fd = -1;
    bool exited = false;
    int exit_code = 0;
    int term_signal = 0;

    void close_fds() {
        if (stdin_fd >= 0) { ::close(stdin_fd); stdin_fd = -1; }
        if (stdout_fd >= 0) { ::close(stdout_fd); stdout_fd = -1; }
        if (stderr_fd >= 0) { ::close(stderr_fd); stderr_fd = -1; }
    }

    bool poll_status() {
        if (exited) return true;
        if (pid <= 0) { exited = true; return true; }
        int st = 0;
        pid_t r = ::waitpid(pid, &st, WNOHANG);
        if (r == pid) {
            record_status(st);
            return true;
        }
        return false;
    }

    void record_status(int st) {
        exited = true;
        if (WIFEXITED(st)) {
            exit_code = WEXITSTATUS(st);
            term_signal = 0;
        } else if (WIFSIGNALED(st)) {
            term_signal = WTERMSIG(st);
            exit_code = 128 + term_signal;
        } else {
            exit_code = st;
        }
    }

    ~OsProcess() {
        close_fds();
        if (!exited && pid > 0) {
            poll_status();
            if (!exited) {
                ::kill(pid, SIGTERM);
                // brief non-blocking reap attempts
                for (int i = 0; i < 10 && !exited; ++i) {
                    if (poll_status()) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                if (!exited) {
                    ::kill(pid, SIGKILL);
                    int st = 0;
                    ::waitpid(pid, &st, 0);
                    record_status(st);
                }
            }
        }
    }
};

OsProcess* get_proc(const char* name, const Val& v) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "OsProcess") {
        throw LispError(std::string(name) + ": expected OsProcess handle");
    }
    auto* p = static_cast<OsProcess*>(v.as_pointer()->ptr());
    if (!p) throw LispError(std::string(name) + ": closed OsProcess handle");
    return p;
}

std::vector<std::string> val_to_str_vec(const char* name, const Val& v) {
    std::vector<std::string> out;
    if (v.is_vector()) {
        for (const auto& e : v.as_vector()->elems()) out.push_back(e.to_display());
    } else {
        auto elems = list_to_vec(v, name);
        out.reserve(elems.size());
        for (const auto& e : elems) out.push_back(e.to_display());
    }
    return out;
}

std::vector<std::string> build_env_strings(const Val& env_val) {
    std::unordered_map<std::string, std::string> merged;
    if (env_val.is_dict()) {
        // Inherit current environment, then overlay dict entries (false/#f removes var)
        char** ep = get_environ_ptr();
        if (ep) {
            for (char** p = ep; *p; ++p) {
                const char* eq = std::strchr(*p, '=');
                if (eq) {
                    merged[std::string(*p, static_cast<size_t>(eq - *p))] = std::string(eq + 1);
                }
            }
        }
        for (const auto& kv : env_val.as_dict()->map()) {
            std::string kstr = kv.first.is_string() ? kv.first.as_string()->value()
                             : (kv.first.is_symbol() ? kv.first.as_symbol()->name() : kv.first.to_display());
            if (kv.second.is_bool() && !kv.second.as_bool()) {
                merged.erase(kstr);
            } else {
                merged[kstr] = kv.second.to_display();
            }
        }
    }
    std::vector<std::string> out;
    out.reserve(merged.size());
    for (const auto& kv : merged) {
        out.push_back(kv.first + "=" + kv.second);
    }
    return out;
}

// Simultaneous poll() communicate loop to avoid stdin/stdout/stderr pipe deadlocks
struct CommResult {
    std::string out;
    std::string err;
    bool timed_out = false;
};

CommResult communicate_fds(OsProcess* proc, const std::string* input, double timeout_ms) {
    CommResult res;
    auto start = std::chrono::steady_clock::now();

    if (proc->stdin_fd >= 0) {
        if (!input || input->empty()) {
            ::close(proc->stdin_fd);
            proc->stdin_fd = -1;
        } else {
            set_nonblock(proc->stdin_fd, true);
        }
    }
    if (proc->stdout_fd >= 0) set_nonblock(proc->stdout_fd, true);
    if (proc->stderr_fd >= 0) set_nonblock(proc->stderr_fd, true);

    size_t in_off = 0;
    std::array<char, 8192> buf{};

    while (proc->stdin_fd >= 0 || proc->stdout_fd >= 0 || proc->stderr_fd >= 0) {
        int poll_to = -1;
        if (timeout_ms >= 0.0) {
            double elapsed = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
            double rem = timeout_ms - elapsed;
            if (rem <= 0.0) {
                res.timed_out = true;
                break;
            }
            poll_to = static_cast<int>(std::ceil(rem));
        }

        struct pollfd fds[3];
        int nfds = 0;
        int idx_in = -1, idx_out = -1, idx_err = -1;
        if (proc->stdin_fd >= 0) {
            idx_in = nfds;
            fds[nfds++] = {proc->stdin_fd, POLLOUT, 0};
        }
        if (proc->stdout_fd >= 0) {
            idx_out = nfds;
            fds[nfds++] = {proc->stdout_fd, POLLIN, 0};
        }
        if (proc->stderr_fd >= 0) {
            idx_err = nfds;
            fds[nfds++] = {proc->stderr_fd, POLLIN, 0};
        }

        int rc = ::poll(fds, static_cast<nfds_t>(nfds), poll_to);
        if (rc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (rc == 0) {
            res.timed_out = true;
            break;
        }

        if (idx_in >= 0 && (fds[idx_in].revents & (POLLOUT | POLLERR | POLLHUP))) {
            if (fds[idx_in].revents & (POLLERR | POLLHUP)) {
                ::close(proc->stdin_fd);
                proc->stdin_fd = -1;
            } else if (input) {
                ssize_t w = ::write(proc->stdin_fd, input->data() + in_off, input->size() - in_off);
                if (w > 0) {
                    in_off += static_cast<size_t>(w);
                    if (in_off >= input->size()) {
                        ::close(proc->stdin_fd);
                        proc->stdin_fd = -1;
                    }
                } else if (w < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                    ::close(proc->stdin_fd);
                    proc->stdin_fd = -1;
                }
            }
        }

        if (idx_out >= 0 && (fds[idx_out].revents & (POLLIN | POLLHUP | POLLERR))) {
            while (true) {
                ssize_t n = ::read(proc->stdout_fd, buf.data(), buf.size());
                if (n > 0) {
                    res.out.append(buf.data(), static_cast<size_t>(n));
                } else if (n == 0) {
                    ::close(proc->stdout_fd);
                    proc->stdout_fd = -1;
                    break;
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    if (errno == EINTR) continue;
                    ::close(proc->stdout_fd);
                    proc->stdout_fd = -1;
                    break;
                }
            }
        }

        if (idx_err >= 0 && (fds[idx_err].revents & (POLLIN | POLLHUP | POLLERR))) {
            while (true) {
                ssize_t n = ::read(proc->stderr_fd, buf.data(), buf.size());
                if (n > 0) {
                    res.err.append(buf.data(), static_cast<size_t>(n));
                } else if (n == 0) {
                    ::close(proc->stderr_fd);
                    proc->stderr_fd = -1;
                    break;
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    if (errno == EINTR) continue;
                    ::close(proc->stderr_fd);
                    proc->stderr_fd = -1;
                    break;
                }
            }
        }
    }

    if (res.timed_out) {
        if (!proc->exited && proc->pid > 0) {
            ::kill(proc->pid, SIGKILL);
        }
        proc->close_fds();
    }

    // Reap process (respecting remaining timeout if not already timed out)
    while (!proc->exited && proc->pid > 0) {
        if (proc->poll_status()) break;
        if (!res.timed_out && timeout_ms >= 0.0) {
            double elapsed = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
            if (elapsed >= timeout_ms) {
                res.timed_out = true;
                ::kill(proc->pid, SIGKILL);
                int st = 0;
                ::waitpid(proc->pid, &st, 0);
                proc->record_status(st);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        } else {
            int st = 0;
            pid_t r = ::waitpid(proc->pid, &st, 0);
            if (r == proc->pid) {
                proc->record_status(st);
                break;
            }
            if (r < 0 && errno != EINTR) break;
        }
    }
    return res;
}

// ==================== Pure C++17 Crypto / Hashing / Encoding ====================

std::string bytes_to_hex(const uint8_t* data, size_t len) {
    static const char hex[] = "0123456789abcdef";
    std::string out(len * 2, '\0');
    for (size_t i = 0; i < len; ++i) {
        out[2 * i] = hex[(data[i] >> 4) & 0x0f];
        out[2 * i + 1] = hex[data[i] & 0x0f];
    }
    return out;
}

// SHA-256 (FIPS 180-4)
struct Sha256 {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t buf[64];
    size_t buflen = 0;

    static constexpr uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    Sha256() {
        state[0] = 0x6a09e667; state[1] = 0xbb67ae85; state[2] = 0x3c6ef372; state[3] = 0xa54ff53a;
        state[4] = 0x510e527f; state[5] = 0x9b05688c; state[6] = 0x1f83d9ab; state[7] = 0x5be0cd19;
    }

    void transform(const uint8_t block[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[4 * i]) << 24) | (uint32_t(block[4 * i + 1]) << 16) |
                   (uint32_t(block[4 * i + 2]) << 8) | uint32_t(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buf[buflen++] = data[i];
            if (buflen == 64) {
                transform(buf);
                bitlen += 512;
                buflen = 0;
            }
        }
    }

    std::string final_hex() {
        bitlen += static_cast<uint64_t>(buflen) * 8;
        buf[buflen++] = 0x80;
        if (buflen > 56) {
            while (buflen < 64) buf[buflen++] = 0;
            transform(buf);
            buflen = 0;
        }
        while (buflen < 56) buf[buflen++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf[buflen++] = static_cast<uint8_t>((bitlen >> (i * 8)) & 0xff);
        }
        transform(buf);
        uint8_t hash[32];
        for (int i = 0; i < 8; ++i) {
            hash[4 * i]     = static_cast<uint8_t>((state[i] >> 24) & 0xff);
            hash[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xff);
            hash[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xff);
            hash[4 * i + 3] = static_cast<uint8_t>(state[i] & 0xff);
        }
        return bytes_to_hex(hash, 32);
    }
};
constexpr uint32_t Sha256::K[64];

// MD5 (RFC 1321)
struct Md5 {
    uint32_t state[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
    uint64_t bitlen = 0;
    uint8_t buf[64];
    size_t buflen = 0;

    static inline uint32_t rotl(uint32_t x, uint32_t n) { return (x << n) | (x >> (32 - n)); }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t s[64] = {
            7,12,17,22,7,12,17,22,7,12,17,22,7,12,17,22,
            5, 9,14,20,5, 9,14,20,5, 9,14,20,5, 9,14,20,
            4,11,16,23,4,11,16,23,4,11,16,23,4,11,16,23,
            6,10,15,21,6,10,15,21,6,10,15,21,6,10,15,21
        };
        static constexpr uint32_t K[64] = {
            0xd76aa478,0xe8c7b756,0x242070db,0xc1bdceee,0xf57c0faf,0x4787c62a,0xa8304613,0xfd469501,
            0x698098d8,0x8b44f7af,0xffff5bb1,0x895cd7be,0x6b901122,0xfd987193,0xa679438e,0x49b40821,
            0xf61e2562,0xc040b340,0x265e5a51,0xe9b6c7aa,0xd62f105d,0x02441453,0xd8a1e681,0xe7d3fbc8,
            0x21e1cde6,0xc33707d6,0xf4d50d87,0x455a14ed,0xa9e3e905,0xfcefa3f8,0x676f02d9,0x8d2a4c8a,
            0xfffa3942,0x8771f681,0x6d9d6122,0xfde5380c,0xa4beea44,0x4bdecfa9,0xf6bb4b60,0xbebfbc70,
            0x289b7ec6,0xeaa127fa,0xd4ef3085,0x04881d05,0xd9d4d039,0xe6db99e5,0x1fa27cf8,0xc4ac5665,
            0xf4292244,0x432aff97,0xab9423a7,0xfc93a039,0x655b59c3,0x8f0ccc92,0xffeff47d,0x85845dd1,
            0x6fa87e4f,0xfe2ce6e0,0xa3014314,0x4e0811a1,0xf7537e82,0xbd3af235,0x2ad7d2bb,0xeb86d391
        };
        uint32_t M[16];
        for (int i = 0; i < 16; ++i) {
            M[i] = uint32_t(block[4 * i]) | (uint32_t(block[4 * i + 1]) << 8) |
                   (uint32_t(block[4 * i + 2]) << 16) | (uint32_t(block[4 * i + 3]) << 24);
        }
        uint32_t A = state[0], B = state[1], C = state[2], D = state[3];
        for (uint32_t i = 0; i < 64; ++i) {
            uint32_t F, g;
            if (i < 16) { F = (B & C) | ((~B) & D); g = i; }
            else if (i < 32) { F = (D & B) | ((~D) & C); g = (5 * i + 1) & 15; }
            else if (i < 48) { F = B ^ C ^ D; g = (3 * i + 5) & 15; }
            else { F = C ^ (B | (~D)); g = (7 * i) & 15; }
            F = F + A + K[i] + M[g];
            A = D; D = C; C = B; B = B + rotl(F, s[i]);
        }
        state[0] += A; state[1] += B; state[2] += C; state[3] += D;
    }

    void update(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buf[buflen++] = data[i];
            if (buflen == 64) { transform(buf); bitlen += 512; buflen = 0; }
        }
    }

    std::string final_hex() {
        bitlen += static_cast<uint64_t>(buflen) * 8;
        buf[buflen++] = 0x80;
        if (buflen > 56) {
            while (buflen < 64) buf[buflen++] = 0;
            transform(buf);
            buflen = 0;
        }
        while (buflen < 56) buf[buflen++] = 0;
        for (int i = 0; i < 8; ++i) buf[buflen++] = static_cast<uint8_t>((bitlen >> (i * 8)) & 0xff);
        transform(buf);
        uint8_t digest[16];
        for (int i = 0; i < 4; ++i) {
            digest[4 * i]     = static_cast<uint8_t>(state[i] & 0xff);
            digest[4 * i + 1] = static_cast<uint8_t>((state[i] >> 8) & 0xff);
            digest[4 * i + 2] = static_cast<uint8_t>((state[i] >> 16) & 0xff);
            digest[4 * i + 3] = static_cast<uint8_t>((state[i] >> 24) & 0xff);
        }
        return bytes_to_hex(digest, 16);
    }
};

uint32_t compute_crc32(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int k = 0; k < 8; ++k) {
            crc = (crc >> 1) ^ (0xEDB88320u & (-(crc & 1u)));
        }
    }
    return ~crc;
}

std::string b64_encode(const std::string& in) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    size_t i = 0;
    while (i + 3 <= in.size()) {
        uint32_t n = (uint8_t(in[i]) << 16) | (uint8_t(in[i + 1]) << 8) | uint8_t(in[i + 2]);
        out.push_back(tbl[(n >> 18) & 63]);
        out.push_back(tbl[(n >> 12) & 63]);
        out.push_back(tbl[(n >> 6) & 63]);
        out.push_back(tbl[n & 63]);
        i += 3;
    }
    if (i < in.size()) {
        uint32_t n = uint8_t(in[i]) << 16;
        if (i + 1 < in.size()) n |= uint8_t(in[i + 1]) << 8;
        out.push_back(tbl[(n >> 18) & 63]);
        out.push_back(tbl[(n >> 12) & 63]);
        out.push_back((i + 1 < in.size()) ? tbl[(n >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

std::string b64_decode(const std::string& in) {
    int T[256];
    std::fill(std::begin(T), std::end(T), -1);
    const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) T[static_cast<unsigned char>(tbl[i])] = i;
    std::string out;
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (T[c] == -1) throw LispError("base64-decode: invalid character");
        val = (val << 6) | static_cast<uint32_t>(T[c]);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return out;
}

// Glob helper supporting recursive ** patterns
bool glob_match_segments(const std::vector<std::string>& pat, size_t pi,
                         const std::vector<std::string>& str, size_t si) {
    while (pi < pat.size() && si < str.size()) {
        if (pat[pi] == "**") {
            if (pi + 1 == pat.size()) return true;
            for (size_t k = si; k <= str.size(); ++k) {
                if (glob_match_segments(pat, pi + 1, str, k)) return true;
            }
            return false;
        }
        if (::fnmatch(pat[pi].c_str(), str[si].c_str(), 0) != 0) return false;
        ++pi; ++si;
    }
    while (pi < pat.size() && pat[pi] == "**") ++pi;
    return pi == pat.size() && si == str.size();
}

std::vector<std::string> split_path_segs(const std::string& p) {
    std::vector<std::string> segs;
    size_t i = 0, n = p.size();
    while (i < n) {
        while (i < n && p[i] == '/') ++i;
        size_t j = i;
        while (j < n && p[j] != '/') ++j;
        if (j > i) segs.push_back(p.substr(i, j - i));
        i = j;
    }
    return segs;
}

std::vector<std::string> expand_glob(const std::string& pattern) {
    std::vector<std::string> results;
    if (pattern.find("**") == std::string::npos) {
        glob_t g{};
        int flags = GLOB_TILDE;
        int rc = ::glob(pattern.c_str(), flags, nullptr, &g);
        if (rc == 0) {
            for (size_t i = 0; i < g.gl_pathc; ++i) {
                results.emplace_back(g.gl_pathv[i]);
            }
        }
        ::globfree(&g);
        std::sort(results.begin(), results.end());
        return results;
    }
    // Recursive ** glob
    bool is_abs = !pattern.empty() && pattern[0] == '/';
    auto pat_segs = split_path_segs(pattern);
    size_t prefix_len = 0;
    while (prefix_len < pat_segs.size() &&
           pat_segs[prefix_len].find_first_of("*?[") == std::string::npos) {
        ++prefix_len;
    }
    std::string root = is_abs ? "/" : ".";
    for (size_t i = 0; i < prefix_len; ++i) {
        if (root == "/") root += pat_segs[i];
        else if (root == ".") root = pat_segs[i];
        else root += "/" + pat_segs[i];
    }
    std::vector<std::string> rel_pat(pat_segs.begin() + static_cast<ptrdiff_t>(prefix_len), pat_segs.end());
    std::error_code ec;
    if (!fs::exists(root, ec)) return results;
    for (auto it = fs::recursive_directory_iterator(
             root, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator();
         it.increment(ec)) {
        fs::path rel = it->path().lexically_relative(root);
        if (rel.empty()) continue;
        auto segs = split_path_segs(rel.string());
        if (glob_match_segments(rel_pat, 0, segs, 0)) {
            std::string p = it->path().lexically_normal().string();
            results.push_back(p);
        }
    }
    std::sort(results.begin(), results.end());
    return results;
}

std::string sockaddr_to_ip(const struct sockaddr* sa, int* port_out = nullptr) {
    char buf[INET6_ADDRSTRLEN] = {};
    if (sa->sa_family == AF_INET) {
        auto* sin = reinterpret_cast<const struct sockaddr_in*>(sa);
        ::inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf));
        if (port_out) *port_out = ntohs(sin->sin_port);
    } else if (sa->sa_family == AF_INET6) {
        auto* sin6 = reinterpret_cast<const struct sockaddr_in6*>(sa);
        ::inet_ntop(AF_INET6, &sin6->sin6_addr, buf, sizeof(buf));
        if (port_out) *port_out = ntohs(sin6->sin6_port);
    }
    return std::string(buf);
}

}  // namespace

}  // namespace litorch_os

extern "C" void litorch_init(litorch::EnvObj* env) {
    using namespace litorch;
    using namespace litorch_os;

    auto def = [env](const std::string& name, BuiltinFn fn) {
        ffi::register_raw(env, name, std::move(fn));
    };

    // ==================== POSIX Constants ====================
    env->define("O_RDONLY", Val::make_int(O_RDONLY));
    env->define("O_WRONLY", Val::make_int(O_WRONLY));
    env->define("O_RDWR", Val::make_int(O_RDWR));
    env->define("O_CREAT", Val::make_int(O_CREAT));
    env->define("O_TRUNC", Val::make_int(O_TRUNC));
    env->define("O_APPEND", Val::make_int(O_APPEND));
    env->define("O_EXCL", Val::make_int(O_EXCL));
    env->define("O_NONBLOCK", Val::make_int(O_NONBLOCK));
    env->define("O_CLOEXEC", Val::make_int(O_CLOEXEC));
    env->define("SEEK_SET", Val::make_int(SEEK_SET));
    env->define("SEEK_CUR", Val::make_int(SEEK_CUR));
    env->define("SEEK_END", Val::make_int(SEEK_END));
    env->define("F_OK", Val::make_int(F_OK));
    env->define("R_OK", Val::make_int(R_OK));
    env->define("W_OK", Val::make_int(W_OK));
    env->define("X_OK", Val::make_int(X_OK));
    env->define("STDIN_FILENO", Val::make_int(STDIN_FILENO));
    env->define("STDOUT_FILENO", Val::make_int(STDOUT_FILENO));
    env->define("STDERR_FILENO", Val::make_int(STDERR_FILENO));

    // ==================== Low-Level POSIX File Descriptors ====================

    def("posix-open", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-open", args, 2, 3);
        std::string path = expect_str("posix-open", args[0]);
        int flags = static_cast<int>(expect_int("posix-open", args[1]));
        mode_t mode = (args.size() >= 3) ? static_cast<mode_t>(expect_int("posix-open", args[2])) : 0644;
        int fd = ::open(path.c_str(), flags, mode);
        if (fd < 0) throw_posix("posix-open", path);
        return Val::make_int(fd);
    });

    def("posix-close", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-close", args, 1);
        int fd = static_cast<int>(expect_int("posix-close", args[0]));
        if (::close(fd) < 0) throw_posix("posix-close");
        return Val::make_bool(true);
    });

    def("posix-read", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-read", args, 1, 2);
        int fd = static_cast<int>(expect_int("posix-read", args[0]));
        size_t count = (args.size() >= 2) ? static_cast<size_t>(std::max<int64_t>(0, expect_int("posix-read", args[1]))) : 4096;
        std::string buf(count, '\0');
        ssize_t n;
        do {
            n = ::read(fd, buf.data(), count);
        } while (n < 0 && errno == EINTR);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) return Val::make_bool(false);
            throw_posix("posix-read");
        }
        buf.resize(static_cast<size_t>(n));
        return make_string(std::move(buf));
    });

    def("posix-write", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-write", args, 2);
        int fd = static_cast<int>(expect_int("posix-write", args[0]));
        const std::string& data = args[1].as_string()->value();
        ssize_t n;
        do {
            n = ::write(fd, data.data(), data.size());
        } while (n < 0 && errno == EINTR);
        if (n < 0) throw_posix("posix-write");
        return Val::make_int(static_cast<int64_t>(n));
    });

    def("posix-lseek", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-lseek", args, 2, 3);
        int fd = static_cast<int>(expect_int("posix-lseek", args[0]));
        off_t off = static_cast<off_t>(expect_int("posix-lseek", args[1]));
        int whence = (args.size() >= 3) ? static_cast<int>(expect_int("posix-lseek", args[2])) : SEEK_SET;
        off_t r = ::lseek(fd, off, whence);
        if (r == static_cast<off_t>(-1)) throw_posix("posix-lseek");
        return Val::make_int(static_cast<int64_t>(r));
    });

    def("posix-fsync", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-fsync", args, 1);
        int fd = static_cast<int>(expect_int("posix-fsync", args[0]));
        if (::fsync(fd) < 0) throw_posix("posix-fsync");
        return Val::make_bool(true);
    });

    def("posix-ftruncate", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-ftruncate", args, 2);
        int fd = static_cast<int>(expect_int("posix-ftruncate", args[0]));
        off_t len = static_cast<off_t>(expect_int("posix-ftruncate", args[1]));
        if (::ftruncate(fd, len) < 0) throw_posix("posix-ftruncate");
        return Val::make_bool(true);
    });

    def("posix-dup", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-dup", args, 1);
        int fd = ::dup(static_cast<int>(expect_int("posix-dup", args[0])));
        if (fd < 0) throw_posix("posix-dup");
        return Val::make_int(fd);
    });

    def("posix-dup2", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-dup2", args, 2);
        int r = ::dup2(static_cast<int>(expect_int("posix-dup2", args[0])),
                       static_cast<int>(expect_int("posix-dup2", args[1])));
        if (r < 0) throw_posix("posix-dup2");
        return Val::make_int(r);
    });

    def("posix-pipe", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-pipe", args, 0);
        int fds[2];
        if (::pipe(fds) < 0) throw_posix("posix-pipe");
        set_cloexec(fds[0]);
        set_cloexec(fds[1]);
        return vec_to_list({Val::make_int(fds[0]), Val::make_int(fds[1])});
    });

    def("posix-isatty", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-isatty", args, 1);
        return Val::make_bool(::isatty(static_cast<int>(expect_int("posix-isatty", args[0]))) == 1);
    });

    def("posix-ttyname", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-ttyname", args, 1);
        const char* s = ::ttyname(static_cast<int>(expect_int("posix-ttyname", args[0])));
        return s ? make_string(s) : Val::make_bool(false);
    });

    def("posix-fcntl-getfl", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-fcntl-getfl", args, 1);
        int r = ::fcntl(static_cast<int>(expect_int("posix-fcntl-getfl", args[0])), F_GETFL);
        if (r < 0) throw_posix("posix-fcntl-getfl");
        return Val::make_int(r);
    });

    def("posix-fcntl-setfl", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-fcntl-setfl", args, 2);
        int r = ::fcntl(static_cast<int>(expect_int("posix-fcntl-setfl", args[0])),
                        F_SETFL, static_cast<int>(expect_int("posix-fcntl-setfl", args[1])));
        if (r < 0) throw_posix("posix-fcntl-setfl");
        return Val::make_bool(true);
    });

    def("posix-flock", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-flock", args, 2);
        int fd = static_cast<int>(expect_int("posix-flock", args[0]));
        std::string mode = expect_str("posix-flock", args[1]);
        int op = 0;
        if (mode == "shared" || mode == "sh") op = LOCK_SH;
        else if (mode == "exclusive" || mode == "ex") op = LOCK_EX;
        else if (mode == "unlock" || mode == "un") op = LOCK_UN;
        else if (mode == "shared-nb" || mode == "sh-nb") op = LOCK_SH | LOCK_NB;
        else if (mode == "exclusive-nb" || mode == "ex-nb") op = LOCK_EX | LOCK_NB;
        else throw LispError("posix-flock: unknown mode '" + mode + "'");
        if (::flock(fd, op) < 0) {
            if (errno == EWOULDBLOCK) return Val::make_bool(false);
            throw_posix("posix-flock");
        }
        return Val::make_bool(true);
    });

    def("posix-poll", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-poll", args, 1, 2);
        auto specs = list_to_vec(args[0], "posix-poll");
        int timeout_ms = (args.size() >= 2) ? static_cast<int>(expect_int("posix-poll", args[1])) : -1;
        std::vector<struct pollfd> pfds(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            if (specs[i].is_int()) {
                pfds[i] = {static_cast<int>(specs[i].as_int()), POLLIN, 0};
            } else if (specs[i].is_cons()) {
                int fd = static_cast<int>(expect_int("posix-poll", specs[i].as_cons()->car()));
                std::string ev = expect_str("posix-poll", specs[i].as_cons()->cdr());
                short mask = 0;
                if (ev == "in" || ev == "read") mask = POLLIN;
                else if (ev == "out" || ev == "write") mask = POLLOUT;
                else if (ev == "both" || ev == "inout") mask = POLLIN | POLLOUT;
                else mask = POLLIN;
                pfds[i] = {fd, mask, 0};
            } else {
                throw LispError("posix-poll: expected list of fd or (fd . event)");
            }
        }
        int rc;
        do {
            rc = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), timeout_ms);
        } while (rc < 0 && errno == EINTR);
        if (rc < 0) throw_posix("posix-poll");
        std::vector<Val> ready;
        for (const auto& p : pfds) {
            if (p.revents != 0) {
                std::vector<Val> evs;
                if (p.revents & POLLIN) evs.push_back(make_symbol("in"));
                if (p.revents & POLLOUT) evs.push_back(make_symbol("out"));
                if (p.revents & POLLHUP) evs.push_back(make_symbol("hup"));
                if (p.revents & POLLERR) evs.push_back(make_symbol("err"));
                if (p.revents & POLLNVAL) evs.push_back(make_symbol("nval"));
                ready.push_back(make_cons(Val::make_int(p.fd), vec_to_list(evs)));
            }
        }
        return vec_to_list(ready);
    });

    // Binary / raw file helpers
    def("os-read-bytes", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-read-bytes", args, 1);
        std::string path = expect_str("os-read-bytes", args[0]);
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw LispError("os-read-bytes: cannot open " + path);
        std::string data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        std::vector<Val> out;
        out.reserve(data.size());
        for (unsigned char c : data) out.push_back(Val::make_int(c));
        return make_vector(std::move(out));
    });

    def("os-write-bytes", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-write-bytes", args, 2);
        std::string path = expect_str("os-write-bytes", args[0]);
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw LispError("os-write-bytes: cannot open " + path);
        if (args[1].is_string()) {
            const auto& s = args[1].as_string()->value();
            ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
            return Val::make_int(static_cast<int64_t>(s.size()));
        }
        auto elems = args[1].is_vector() ? args[1].as_vector()->elems()
                                         : list_to_vec(args[1], "os-write-bytes");
        std::string buf;
        buf.reserve(elems.size());
        for (const auto& e : elems) {
            buf.push_back(static_cast<char>(expect_int("os-write-bytes", e) & 0xFF));
        }
        ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
        return Val::make_int(static_cast<int64_t>(buf.size()));
    });

    def("os-append-file", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-append-file", args, 2);
        std::string path = expect_str("os-append-file", args[0]);
        std::ofstream ofs(path, std::ios::binary | std::ios::app);
        if (!ofs) throw LispError("os-append-file: cannot open " + path);
        const auto& s = args[1].as_string()->value();
        ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
        return Val::make_int(static_cast<int64_t>(s.size()));
    });

    // ==================== Filesystem & Metadata ====================

    def("posix-stat", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-stat", args, 1);
        std::string path = expect_str("posix-stat", args[0]);
        struct stat st{};
        if (::stat(path.c_str(), &st) < 0) throw_posix("posix-stat", path);
        return stat_to_dict(st);
    });

    def("posix-lstat", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-lstat", args, 1);
        std::string path = expect_str("posix-lstat", args[0]);
        struct stat st{};
        if (::lstat(path.c_str(), &st) < 0) throw_posix("posix-lstat", path);
        return stat_to_dict(st);
    });

    def("posix-fstat", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-fstat", args, 1);
        struct stat st{};
        if (::fstat(static_cast<int>(expect_int("posix-fstat", args[0])), &st) < 0) throw_posix("posix-fstat");
        return stat_to_dict(st);
    });

    def("posix-access", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-access", args, 1, 2);
        std::string path = expect_str("posix-access", args[0]);
        int mode = F_OK;
        if (args.size() >= 2) {
            if (args[1].is_int()) {
                mode = static_cast<int>(args[1].as_int());
            } else {
                std::string ms = expect_str("posix-access", args[1]);
                mode = 0;
                if (ms.find('r') != std::string::npos) mode |= R_OK;
                if (ms.find('w') != std::string::npos) mode |= W_OK;
                if (ms.find('x') != std::string::npos) mode |= X_OK;
                if (mode == 0) mode = F_OK;
            }
        }
        return Val::make_bool(::access(path.c_str(), mode) == 0);
    });

    def("posix-chmod", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-chmod", args, 2);
        std::string path = expect_str("posix-chmod", args[0]);
        mode_t mode = static_cast<mode_t>(expect_int("posix-chmod", args[1]));
        if (::chmod(path.c_str(), mode) < 0) throw_posix("posix-chmod", path);
        return Val::make_bool(true);
    });

    def("posix-chown", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-chown", args, 3);
        std::string path = expect_str("posix-chown", args[0]);
        uid_t uid = static_cast<uid_t>(expect_int("posix-chown", args[1]));
        gid_t gid = static_cast<gid_t>(expect_int("posix-chown", args[2]));
        if (::chown(path.c_str(), uid, gid) < 0) throw_posix("posix-chown", path);
        return Val::make_bool(true);
    });

    def("posix-umask", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-umask", args, 1);
        mode_t old = ::umask(static_cast<mode_t>(expect_int("posix-umask", args[0])));
        return Val::make_int(static_cast<int64_t>(old));
    });

    def("posix-utimes", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-utimes", args, 1, 3);
        std::string path = expect_str("posix-utimes", args[0]);
        if (args.size() == 1) {
            if (::utimes(path.c_str(), nullptr) < 0) throw_posix("posix-utimes", path);
            return Val::make_bool(true);
        }
        double at = expect_num("posix-utimes", args[1]);
        double mt = (args.size() >= 3) ? expect_num("posix-utimes", args[2]) : at;
        struct timeval tvs[2];
        tvs[0].tv_sec = static_cast<time_t>(std::floor(at));
        tvs[0].tv_usec = static_cast<suseconds_t>((at - std::floor(at)) * 1e6);
        tvs[1].tv_sec = static_cast<time_t>(std::floor(mt));
        tvs[1].tv_usec = static_cast<suseconds_t>((mt - std::floor(mt)) * 1e6);
        if (::utimes(path.c_str(), tvs) < 0) throw_posix("posix-utimes", path);
        return Val::make_bool(true);
    });

    def("posix-link", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-link", args, 2);
        std::string src = expect_str("posix-link", args[0]);
        std::string dst = expect_str("posix-link", args[1]);
        if (::link(src.c_str(), dst.c_str()) < 0) throw_posix("posix-link", dst);
        return Val::make_bool(true);
    });

    def("posix-symlink", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-symlink", args, 2);
        std::string target = expect_str("posix-symlink", args[0]);
        std::string linkpath = expect_str("posix-symlink", args[1]);
        if (::symlink(target.c_str(), linkpath.c_str()) < 0) throw_posix("posix-symlink", linkpath);
        return Val::make_bool(true);
    });

    def("posix-readlink", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-readlink", args, 1);
        std::string path = expect_str("posix-readlink", args[0]);
        std::vector<char> buf(4096);
        ssize_t n = ::readlink(path.c_str(), buf.data(), buf.size() - 1);
        if (n < 0) throw_posix("posix-readlink", path);
        return make_string(std::string(buf.data(), static_cast<size_t>(n)));
    });

    def("posix-realpath", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-realpath", args, 1);
        std::string path = expect_str("posix-realpath", args[0]);
        char resolved[PATH_MAX];
        if (!::realpath(path.c_str(), resolved)) throw_posix("posix-realpath", path);
        return make_string(std::string(resolved));
    });

    def("posix-unlink", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-unlink", args, 1);
        std::string path = expect_str("posix-unlink", args[0]);
        if (::unlink(path.c_str()) < 0) throw_posix("posix-unlink", path);
        return Val::make_bool(true);
    });

    def("posix-rmdir", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-rmdir", args, 1);
        std::string path = expect_str("posix-rmdir", args[0]);
        if (::rmdir(path.c_str()) < 0) throw_posix("posix-rmdir", path);
        return Val::make_bool(true);
    });

    def("posix-rename", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-rename", args, 2);
        std::string src = expect_str("posix-rename", args[0]);
        std::string dst = expect_str("posix-rename", args[1]);
        if (::rename(src.c_str(), dst.c_str()) < 0) throw_posix("posix-rename", src + " -> " + dst);
        return Val::make_bool(true);
    });

    def("posix-mkdir", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-mkdir", args, 1, 2);
        std::string path = expect_str("posix-mkdir", args[0]);
        mode_t mode = (args.size() >= 2) ? static_cast<mode_t>(expect_int("posix-mkdir", args[1])) : 0755;
        if (::mkdir(path.c_str(), mode) < 0) throw_posix("posix-mkdir", path);
        return Val::make_bool(true);
    });

    def("posix-mkfifo", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-mkfifo", args, 1, 2);
        std::string path = expect_str("posix-mkfifo", args[0]);
        mode_t mode = (args.size() >= 2) ? static_cast<mode_t>(expect_int("posix-mkfifo", args[1])) : 0644;
        if (::mkfifo(path.c_str(), mode) < 0) throw_posix("posix-mkfifo", path);
        return Val::make_bool(true);
    });

    def("posix-listdir", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-listdir", args, 0, 2);
        std::string dir = (args.size() >= 1) ? expect_str("posix-listdir", args[0]) : ".";
        bool include_dots = (args.size() >= 2) ? args[1].is_truthy() : false;
        DIR* dp = ::opendir(dir.c_str());
        if (!dp) throw_posix("posix-listdir", dir);
        std::vector<std::string> names;
        while (struct dirent* ent = ::readdir(dp)) {
            std::string nm = ent->d_name;
            if (!include_dots && (nm == "." || nm == "..")) continue;
            names.push_back(std::move(nm));
        }
        ::closedir(dp);
        std::sort(names.begin(), names.end());
        std::vector<Val> out;
        out.reserve(names.size());
        for (auto& s : names) out.push_back(make_string(std::move(s)));
        return vec_to_list(out);
    });

    def("os-symlink?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-symlink?", args, 1);
        struct stat st{};
        if (::lstat(expect_str("os-symlink?", args[0]).c_str(), &st) < 0) return Val::make_bool(false);
        return Val::make_bool(S_ISLNK(st.st_mode));
    });

    def("os-copy-file", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-copy-file", args, 2, 3);
        std::string src = expect_str("os-copy-file", args[0]);
        std::string dst = expect_str("os-copy-file", args[1]);
        bool overwrite = (args.size() >= 3) ? args[2].is_truthy() : true;
        std::error_code ec;
        auto opts = overwrite ? fs::copy_options::overwrite_existing : fs::copy_options::none;
        bool ok = fs::copy_file(src, dst, opts, ec);
        if (ec) throw LispError("os-copy-file (" + src + " -> " + dst + "): " + ec.message());
        return Val::make_bool(ok);
    });

    def("os-remove-tree", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-remove-tree", args, 1);
        std::string path = expect_str("os-remove-tree", args[0]);
        std::error_code ec;
        auto count = fs::remove_all(path, ec);
        if (ec) throw LispError("os-remove-tree (" + path + "): " + ec.message());
        return Val::make_int(static_cast<int64_t>(count));
    });

    def("os-disk-usage", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-disk-usage", args, 0, 1);
        std::string path = (args.size() >= 1) ? expect_str("os-disk-usage", args[0]) : ".";
        struct statvfs sv{};
        if (::statvfs(path.c_str(), &sv) < 0) throw_posix("os-disk-usage", path);
        uint64_t frsize = sv.f_frsize ? sv.f_frsize : sv.f_bsize;
        uint64_t total = static_cast<uint64_t>(sv.f_blocks) * frsize;
        uint64_t free_b = static_cast<uint64_t>(sv.f_bfree) * frsize;
        uint64_t avail = static_cast<uint64_t>(sv.f_bavail) * frsize;
        uint64_t used = total > free_b ? total - free_b : 0;
        Val d = make_dict();
        auto* dm = d.as_dict();
        dm->set_sym("path", make_string(path));
        dm->set_sym("total", Val::make_int(static_cast<int64_t>(total)));
        dm->set_sym("used", Val::make_int(static_cast<int64_t>(used)));
        dm->set_sym("free", Val::make_int(static_cast<int64_t>(free_b)));
        dm->set_sym("available", Val::make_int(static_cast<int64_t>(avail)));
        dm->set_sym("percent", Val::make_float(total > 0 ? 100.0 * static_cast<double>(used) / static_cast<double>(total) : 0.0));
        dm->set_sym("bsize", Val::make_int(static_cast<int64_t>(frsize)));
        return d;
    });

    def("posix-glob", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-glob", args, 1);
        auto matches = expand_glob(expect_str("posix-glob", args[0]));
        std::vector<Val> out;
        out.reserve(matches.size());
        for (auto& s : matches) out.push_back(make_string(std::move(s)));
        return vec_to_list(out);
    });

    def("posix-fnmatch", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-fnmatch", args, 2, 3);
        std::string pat = expect_str("posix-fnmatch", args[0]);
        std::string str = expect_str("posix-fnmatch", args[1]);
        int flags = 0;
        if (args.size() >= 3 && args[2].is_truthy()) flags |= FNM_PATHNAME;
        return Val::make_bool(::fnmatch(pat.c_str(), str.c_str(), flags) == 0);
    });

    def("os-tmpdir", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-tmpdir", args, 0);
        std::error_code ec;
        auto p = fs::temp_directory_path(ec);
        if (ec) return make_string("/tmp");
        std::string s = p.string();
        while (s.size() > 1 && s.back() == '/') s.pop_back();
        return make_string(std::move(s));
    });

    def("os-mkstemp", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-mkstemp", args, 0, 1);
        std::string tmpl;
        if (args.size() >= 1) {
            tmpl = expect_str("os-mkstemp", args[0]);
            if (tmpl.size() < 6 || tmpl.substr(tmpl.size() - 6) != "XXXXXX") tmpl += "XXXXXX";
        } else {
            std::error_code ec;
            auto td = fs::temp_directory_path(ec);
            tmpl = (ec ? "/tmp" : td.string()) + "/litorch_XXXXXX";
        }
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        int fd = ::mkstemp(buf.data());
        if (fd < 0) throw_posix("os-mkstemp", tmpl);
        return vec_to_list({Val::make_int(fd), make_string(std::string(buf.data()))});
    });

    def("os-mkdtemp", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-mkdtemp", args, 0, 1);
        std::string tmpl;
        if (args.size() >= 1) {
            tmpl = expect_str("os-mkdtemp", args[0]);
            if (tmpl.size() < 6 || tmpl.substr(tmpl.size() - 6) != "XXXXXX") tmpl += "XXXXXX";
        } else {
            std::error_code ec;
            auto td = fs::temp_directory_path(ec);
            tmpl = (ec ? "/tmp" : td.string()) + "/litorch_dir_XXXXXX";
        }
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* r = ::mkdtemp(buf.data());
        if (!r) throw_posix("os-mkdtemp", tmpl);
        return make_string(std::string(r));
    });

    // ==================== Process, Environment, Signals & OS Info ====================

    def("posix-getpid", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-getpid", args, 0);
        return Val::make_int(static_cast<int64_t>(::getpid()));
    });

    def("posix-getppid", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-getppid", args, 0);
        return Val::make_int(static_cast<int64_t>(::getppid()));
    });

    def("posix-getuid", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-getuid", args, 0);
        return Val::make_int(static_cast<int64_t>(::getuid()));
    });

    def("posix-geteuid", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-geteuid", args, 0);
        return Val::make_int(static_cast<int64_t>(::geteuid()));
    });

    def("posix-getgid", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-getgid", args, 0);
        return Val::make_int(static_cast<int64_t>(::getgid()));
    });

    def("posix-getegid", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-getegid", args, 0);
        return Val::make_int(static_cast<int64_t>(::getegid()));
    });

    def("posix-getpgrp", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-getpgrp", args, 0);
        return Val::make_int(static_cast<int64_t>(::getpgrp()));
    });

    def("posix-getcwd", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-getcwd", args, 0);
        char buf[PATH_MAX];
        if (!::getcwd(buf, sizeof(buf))) throw_posix("posix-getcwd");
        return make_string(std::string(buf));
    });

    def("posix-chdir", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-chdir", args, 1);
        std::string dir = expect_str("posix-chdir", args[0]);
        if (::chdir(dir.c_str()) < 0) throw_posix("posix-chdir", dir);
        return Val::make_bool(true);
    });

    def("posix-getenv", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-getenv", args, 1, 2);
        std::string k = expect_str("posix-getenv", args[0]);
        const char* v = std::getenv(k.c_str());
        if (!v) return (args.size() >= 2) ? args[1] : Val::make_bool(false);
        return make_string(v);
    });

    def("posix-setenv", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-setenv", args, 2, 3);
        std::string k = expect_str("posix-setenv", args[0]);
        std::string v = args[1].to_display();
        int overwrite = (args.size() >= 3) ? (args[2].is_truthy() ? 1 : 0) : 1;
        if (::setenv(k.c_str(), v.c_str(), overwrite) < 0) throw_posix("posix-setenv", k);
        return Val::make_bool(true);
    });

    def("posix-unsetenv", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-unsetenv", args, 1);
        std::string k = expect_str("posix-unsetenv", args[0]);
        if (::unsetenv(k.c_str()) < 0) throw_posix("posix-unsetenv", k);
        return Val::make_bool(true);
    });

    def("posix-environ", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-environ", args, 0);
        Val d = make_dict();
        auto* dm = d.as_dict();
        char** ep = get_environ_ptr();
        if (ep) {
            for (char** p = ep; *p; ++p) {
                const char* eq = std::strchr(*p, '=');
                if (eq) {
                    dm->set_str(std::string(*p, static_cast<size_t>(eq - *p)), make_string(std::string(eq + 1)));
                }
            }
        }
        return d;
    });

    def("posix-exit", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-exit", args, 0, 1);
        int code = (args.size() >= 1) ? static_cast<int>(expect_int("posix-exit", args[0])) : 0;
        std::exit(code);
    });

    def("posix-kill", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-kill", args, 1, 2);
        pid_t pid = static_cast<pid_t>(expect_int("posix-kill", args[0]));
        int sig = (args.size() >= 2) ? parse_signal_val(args[1]) : SIGTERM;
        if (::kill(pid, sig) < 0) throw_posix("posix-kill");
        return Val::make_bool(true);
    });

    def("posix-signal-number", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-signal-number", args, 1);
        return Val::make_int(parse_signal_val(args[0]));
    });

    def("posix-signal-name", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-signal-name", args, 1);
        return make_symbol(signal_to_name(static_cast<int>(expect_int("posix-signal-name", args[0]))));
    });

    def("posix-trap!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-trap!", args, 1);
        int sig = parse_signal_val(args[0]);
        if (sig <= 0 || sig >= kMaxSig) throw LispError("posix-trap!: invalid signal");
        g_sig_counts[sig].store(0, std::memory_order_relaxed);
        struct sigaction sa{};
        sa.sa_handler = os_signal_handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        if (::sigaction(sig, &sa, nullptr) < 0) throw_posix("posix-trap!");
        return Val::make_bool(true);
    });

    def("posix-signal-count", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-signal-count", args, 1);
        int sig = parse_signal_val(args[0]);
        if (sig <= 0 || sig >= kMaxSig) return Val::make_int(0);
        return Val::make_int(g_sig_counts[sig].load(std::memory_order_relaxed));
    });

    def("posix-signal-clear!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-signal-clear!", args, 1);
        int sig = parse_signal_val(args[0]);
        if (sig <= 0 || sig >= kMaxSig) return Val::make_int(0);
        return Val::make_int(g_sig_counts[sig].exchange(0, std::memory_order_relaxed));
    });

    def("posix-signal-ignore!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-signal-ignore!", args, 1);
        int sig = parse_signal_val(args[0]);
        struct sigaction sa{};
        sa.sa_handler = SIG_IGN;
        sigemptyset(&sa.sa_mask);
        if (::sigaction(sig, &sa, nullptr) < 0) throw_posix("posix-signal-ignore!");
        return Val::make_bool(true);
    });

    def("posix-signal-default!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-signal-default!", args, 1);
        int sig = parse_signal_val(args[0]);
        struct sigaction sa{};
        sa.sa_handler = SIG_DFL;
        sigemptyset(&sa.sa_mask);
        if (::sigaction(sig, &sa, nullptr) < 0) throw_posix("posix-signal-default!");
        return Val::make_bool(true);
    });

    def("posix-uname", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-uname", args, 0);
        struct utsname u{};
        if (::uname(&u) < 0) throw_posix("posix-uname");
        Val d = make_dict();
        auto* dm = d.as_dict();
        dm->set_sym("sysname", make_string(u.sysname));
        dm->set_sym("nodename", make_string(u.nodename));
        dm->set_sym("release", make_string(u.release));
        dm->set_sym("version", make_string(u.version));
        dm->set_sym("machine", make_string(u.machine));
        return d;
    });

    def("posix-hostname", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-hostname", args, 0);
        char buf[256] = {};
        if (::gethostname(buf, sizeof(buf) - 1) < 0) throw_posix("posix-hostname");
        return make_string(std::string(buf));
    });

    def("posix-username", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("posix-username", args, 0);
        struct passwd* pw = ::getpwuid(::geteuid());
        if (pw && pw->pw_name) return make_string(pw->pw_name);
        const char* envu = std::getenv("USER");
        return make_string(envu ? envu : "");
    });

    def("posix-home-dir", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-home-dir", args, 0, 1);
        if (args.empty()) {
            const char* h = std::getenv("HOME");
            if (h && *h) return make_string(h);
            struct passwd* pw = ::getpwuid(::getuid());
            return pw && pw->pw_dir ? make_string(pw->pw_dir) : make_string("");
        }
        std::string user = expect_str("posix-home-dir", args[0]);
        struct passwd* pw = ::getpwnam(user.c_str());
        return pw && pw->pw_dir ? make_string(pw->pw_dir) : Val::make_bool(false);
    });

    def("posix-user-info", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-user-info", args, 0, 1);
        struct passwd* pw = nullptr;
        if (args.empty()) pw = ::getpwuid(::getuid());
        else if (args[0].is_int()) pw = ::getpwuid(static_cast<uid_t>(args[0].as_int()));
        else pw = ::getpwnam(expect_str("posix-user-info", args[0]).c_str());
        if (!pw) return Val::make_bool(false);
        Val d = make_dict();
        auto* dm = d.as_dict();
        dm->set_sym("name", make_string(pw->pw_name ? pw->pw_name : ""));
        dm->set_sym("uid", Val::make_int(static_cast<int64_t>(pw->pw_uid)));
        dm->set_sym("gid", Val::make_int(static_cast<int64_t>(pw->pw_gid)));
        dm->set_sym("home", make_string(pw->pw_dir ? pw->pw_dir : ""));
        dm->set_sym("shell", make_string(pw->pw_shell ? pw->pw_shell : ""));
        dm->set_sym("gecos", make_string(pw->pw_gecos ? pw->pw_gecos : ""));
        return d;
    });

    def("posix-group-info", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("posix-group-info", args, 0, 1);
        struct group* gr = nullptr;
        if (args.empty()) gr = ::getgrgid(::getgid());
        else if (args[0].is_int()) gr = ::getgrgid(static_cast<gid_t>(args[0].as_int()));
        else gr = ::getgrnam(expect_str("posix-group-info", args[0]).c_str());
        if (!gr) return Val::make_bool(false);
        Val d = make_dict();
        auto* dm = d.as_dict();
        dm->set_sym("name", make_string(gr->gr_name ? gr->gr_name : ""));
        dm->set_sym("gid", Val::make_int(static_cast<int64_t>(gr->gr_gid)));
        std::vector<Val> mems;
        if (gr->gr_mem) {
            for (char** p = gr->gr_mem; *p; ++p) mems.push_back(make_string(*p));
        }
        dm->set_sym("members", vec_to_list(mems));
        return d;
    });

    def("os-cpu-count", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-cpu-count", args, 0);
        unsigned int n = std::thread::hardware_concurrency();
        if (n == 0) {
            long sc = ::sysconf(_SC_NPROCESSORS_ONLN);
            n = sc > 0 ? static_cast<unsigned int>(sc) : 1;
        }
        return Val::make_int(static_cast<int64_t>(n));
    });

    def("os-loadavg", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-loadavg", args, 0);
        double avg[3] = {0.0, 0.0, 0.0};
        if (::getloadavg(avg, 3) < 0) throw_posix("os-loadavg");
        return vec_to_list({Val::make_float(avg[0]), Val::make_float(avg[1]), Val::make_float(avg[2])});
    });

    def("os-memory-info", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-memory-info", args, 0);
        Val d = make_dict();
        auto* dm = d.as_dict();
#ifdef __APPLE__
        uint64_t total = 0;
        size_t sz = sizeof(total);
        ::sysctlbyname("hw.memsize", &total, &sz, nullptr, 0);
        vm_size_t page_size = 4096;
        ::host_page_size(::mach_host_self(), &page_size);
        vm_statistics64_data_t vmst{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        uint64_t free_b = 0, avail_b = 0;
        if (::host_statistics64(::mach_host_self(), HOST_VM_INFO64,
                                reinterpret_cast<host_info64_t>(&vmst), &count) == KERN_SUCCESS) {
            free_b = static_cast<uint64_t>(vmst.free_count) * page_size;
            avail_b = static_cast<uint64_t>(vmst.free_count + vmst.inactive_count) * page_size;
        }
        uint64_t used_b = total > avail_b ? total - avail_b : 0;
        dm->set_sym("total", Val::make_int(static_cast<int64_t>(total)));
        dm->set_sym("available", Val::make_int(static_cast<int64_t>(avail_b)));
        dm->set_sym("free", Val::make_int(static_cast<int64_t>(free_b)));
        dm->set_sym("used", Val::make_int(static_cast<int64_t>(used_b)));
        dm->set_sym("swap-total", Val::make_int(0));
        dm->set_sym("swap-free", Val::make_int(0));
#else
        uint64_t total = 0, free_b = 0, avail_b = 0, buffers = 0, cached = 0, swap_total = 0, swap_free = 0;
        std::ifstream ifs("/proc/meminfo");
        std::string line;
        while (std::getline(ifs, line)) {
            std::istringstream iss(line);
            std::string key;
            uint64_t val = 0;
            iss >> key >> val;
            val *= 1024ULL;
            if (key == "MemTotal:") total = val;
            else if (key == "MemFree:") free_b = val;
            else if (key == "MemAvailable:") avail_b = val;
            else if (key == "Buffers:") buffers = val;
            else if (key == "Cached:") cached = val;
            else if (key == "SwapTotal:") swap_total = val;
            else if (key == "SwapFree:") swap_free = val;
        }
        if (avail_b == 0) avail_b = free_b + buffers + cached;
        uint64_t used_b = total > avail_b ? total - avail_b : 0;
        dm->set_sym("total", Val::make_int(static_cast<int64_t>(total)));
        dm->set_sym("available", Val::make_int(static_cast<int64_t>(avail_b)));
        dm->set_sym("free", Val::make_int(static_cast<int64_t>(free_b)));
        dm->set_sym("used", Val::make_int(static_cast<int64_t>(used_b)));
        dm->set_sym("buffers", Val::make_int(static_cast<int64_t>(buffers)));
        dm->set_sym("cached", Val::make_int(static_cast<int64_t>(cached)));
        dm->set_sym("swap-total", Val::make_int(static_cast<int64_t>(swap_total)));
        dm->set_sym("swap-free", Val::make_int(static_cast<int64_t>(swap_free)));
#endif
        return d;
    });

    def("os-uptime", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-uptime", args, 0);
#ifdef __APPLE__
        struct timeval boottime{};
        size_t len = sizeof(boottime);
        int mib[2] = {CTL_KERN, KERN_BOOTTIME};
        if (::sysctl(mib, 2, &boottime, &len, nullptr, 0) == 0) {
            struct timeval now{};
            ::gettimeofday(&now, nullptr);
            double up = static_cast<double>(now.tv_sec - boottime.tv_sec) +
                        static_cast<double>(now.tv_usec - boottime.tv_usec) * 1e-6;
            return Val::make_float(up);
        }
        return Val::make_float(0.0);
#else
        std::ifstream ifs("/proc/uptime");
        double up = 0.0;
        if (ifs >> up) return Val::make_float(up);
        struct sysinfo si{};
        if (::sysinfo(&si) == 0) return Val::make_float(static_cast<double>(si.uptime));
        return Val::make_float(0.0);
#endif
    });

    def("os-rusage", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-rusage", args, 0, 1);
        int who = RUSAGE_SELF;
        if (args.size() >= 1 && expect_str("os-rusage", args[0]) == "children") {
            who = RUSAGE_CHILDREN;
        }
        struct rusage ru{};
        if (::getrusage(who, &ru) < 0) throw_posix("os-rusage");
        Val d = make_dict();
        auto* dm = d.as_dict();
        dm->set_sym("utime", Val::make_float(ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6));
        dm->set_sym("stime", Val::make_float(ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6));
#ifdef __APPLE__
        dm->set_sym("maxrss-kb", Val::make_int(static_cast<int64_t>(ru.ru_maxrss / 1024)));
#else
        dm->set_sym("maxrss-kb", Val::make_int(static_cast<int64_t>(ru.ru_maxrss)));
#endif
        dm->set_sym("minflt", Val::make_int(static_cast<int64_t>(ru.ru_minflt)));
        dm->set_sym("majflt", Val::make_int(static_cast<int64_t>(ru.ru_majflt)));
        dm->set_sym("nvcsw", Val::make_int(static_cast<int64_t>(ru.ru_nvcsw)));
        dm->set_sym("nivcsw", Val::make_int(static_cast<int64_t>(ru.ru_nivcsw)));
        return d;
    });

    def("os-terminal-size", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-terminal-size", args, 0);
        struct winsize ws{};
        if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
            return vec_to_list({Val::make_int(ws.ws_col), Val::make_int(ws.ws_row)});
        }
        return vec_to_list({Val::make_int(80), Val::make_int(24)});
    });

    def("os-list-processes", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-list-processes", args, 0);
        std::vector<Val> procs;
#ifdef __linux__
        DIR* dp = ::opendir("/proc");
        if (dp) {
            while (struct dirent* ent = ::readdir(dp)) {
                const char* nm = ent->d_name;
                if (!nm || nm[0] < '0' || nm[0] > '9') continue;
                bool all_digits = true;
                for (const char* p = nm; *p; ++p) {
                    if (*p < '0' || *p > '9') { all_digits = false; break; }
                }
                if (!all_digits) continue;
                int64_t pid = std::strtoll(nm, nullptr, 10);
                std::string pdir = std::string("/proc/") + nm;
                std::ifstream stf(pdir + "/status");
                if (!stf) continue;
                std::string pname, state = "?";
                int64_t ppid = 0, uid = 0, rss_kb = 0;
                std::string line;
                while (std::getline(stf, line)) {
                    if (line.rfind("Name:", 0) == 0) {
                        std::istringstream iss(line.substr(5));
                        iss >> pname;
                    } else if (line.rfind("State:", 0) == 0) {
                        std::istringstream iss(line.substr(6));
                        iss >> state;
                    } else if (line.rfind("PPid:", 0) == 0) {
                        std::istringstream iss(line.substr(5));
                        iss >> ppid;
                    } else if (line.rfind("Uid:", 0) == 0) {
                        std::istringstream iss(line.substr(4));
                        iss >> uid;
                    } else if (line.rfind("VmRSS:", 0) == 0) {
                        std::istringstream iss(line.substr(6));
                        iss >> rss_kb;
                    }
                }
                std::string cmdline;
                {
                    std::ifstream cf(pdir + "/cmdline", std::ios::binary);
                    if (cf) {
                        std::string raw((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
                        for (char& c : raw) if (c == '\0') c = ' ';
                        while (!raw.empty() && raw.back() == ' ') raw.pop_back();
                        cmdline = std::move(raw);
                    }
                }
                if (cmdline.empty()) cmdline = "[" + pname + "]";
                struct passwd* pw = ::getpwuid(static_cast<uid_t>(uid));
                Val d = make_dict();
                auto* dm = d.as_dict();
                dm->set_sym("pid", Val::make_int(pid));
                dm->set_sym("ppid", Val::make_int(ppid));
                dm->set_sym("uid", Val::make_int(uid));
                dm->set_sym("user", make_string(pw ? pw->pw_name : std::to_string(uid)));
                dm->set_sym("name", make_string(pname));
                dm->set_sym("state", make_string(state));
                dm->set_sym("rss-kb", Val::make_int(rss_kb));
                dm->set_sym("cmd", make_string(cmdline));
                procs.push_back(std::move(d));
            }
            ::closedir(dp);
        }
#else
        FILE* fp = ::popen("ps -axo pid=,ppid=,uid=,user=,state=,rss=,comm=,args=", "r");
        if (fp) {
            char buf[2048];
            while (std::fgets(buf, sizeof(buf), fp)) {
                std::istringstream iss(buf);
                int64_t pid = 0, ppid = 0, uid = 0, rss_kb = 0;
                std::string user, state, comm;
                if (!(iss >> pid >> ppid >> uid >> user >> state >> rss_kb >> comm)) continue;
                std::string cmd;
                std::getline(iss, cmd);
                size_t p = cmd.find_first_not_of(" \t");
                if (p != std::string::npos) cmd = cmd.substr(p);
                while (!cmd.empty() && (cmd.back() == '\n' || cmd.back() == '\r')) cmd.pop_back();
                Val d = make_dict();
                auto* dm = d.as_dict();
                dm->set_sym("pid", Val::make_int(pid));
                dm->set_sym("ppid", Val::make_int(ppid));
                dm->set_sym("uid", Val::make_int(uid));
                dm->set_sym("user", make_string(user));
                dm->set_sym("name", make_string(comm));
                dm->set_sym("state", make_string(state));
                dm->set_sym("rss-kb", Val::make_int(rss_kb));
                dm->set_sym("cmd", make_string(cmd.empty() ? comm : cmd));
                procs.push_back(std::move(d));
            }
            ::pclose(fp);
        }
#endif
        return vec_to_list(procs);
    });

    // ==================== Subprocesses & POSIX Kernel Pipelines ====================

    // (os-proc-spawn argv cwd env stdin-pipe? stdout-pipe? stderr-pipe? merge-stderr?)
    def("os-proc-spawn", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-proc-spawn", args, 1, 7);
        auto argv_strs = val_to_str_vec("os-proc-spawn", args[0]);
        if (argv_strs.empty()) throw LispError("os-proc-spawn: argv must be non-empty");
        std::string cwd = (args.size() >= 2 && args[1].is_truthy()) ? expect_str("os-proc-spawn", args[1]) : "";
        bool has_env = (args.size() >= 3 && args[2].is_dict());
        std::vector<std::string> env_strs = has_env ? build_env_strings(args[2]) : std::vector<std::string>{};
        bool pipe_in  = (args.size() >= 4) ? args[3].is_truthy() : true;
        bool pipe_out = (args.size() >= 5) ? args[4].is_truthy() : true;
        bool pipe_err = (args.size() >= 6) ? args[5].is_truthy() : true;
        bool merge_err = (args.size() >= 7) ? args[6].is_truthy() : false;

        int in_fds[2] = {-1, -1}, out_fds[2] = {-1, -1}, err_fds[2] = {-1, -1};
        int exec_err_pipe[2] = {-1, -1};

        auto cleanup_pipes = [&]() {
            for (int fd : {in_fds[0], in_fds[1], out_fds[0], out_fds[1], err_fds[0], err_fds[1],
                           exec_err_pipe[0], exec_err_pipe[1]}) {
                if (fd >= 0) ::close(fd);
            }
        };

        if (::pipe(exec_err_pipe) < 0) throw_posix("os-proc-spawn: pipe");
        set_cloexec(exec_err_pipe[0]);
        set_cloexec(exec_err_pipe[1]);

        if (pipe_in && ::pipe(in_fds) < 0) { cleanup_pipes(); throw_posix("os-proc-spawn: pipe stdin"); }
        if (pipe_out && ::pipe(out_fds) < 0) { cleanup_pipes(); throw_posix("os-proc-spawn: pipe stdout"); }
        if (pipe_err && !merge_err && ::pipe(err_fds) < 0) { cleanup_pipes(); throw_posix("os-proc-spawn: pipe stderr"); }

        std::vector<char*> c_argv;
        c_argv.reserve(argv_strs.size() + 1);
        for (auto& s : argv_strs) c_argv.push_back(s.data());
        c_argv.push_back(nullptr);

        std::vector<char*> c_env;
        if (has_env) {
            c_env.reserve(env_strs.size() + 1);
            for (auto& s : env_strs) c_env.push_back(s.data());
            c_env.push_back(nullptr);
        }

        pid_t pid = ::fork();
        if (pid < 0) {
            cleanup_pipes();
            throw_posix("os-proc-spawn: fork");
        }

        if (pid == 0) {
            // Child
            ::close(exec_err_pipe[0]);
            if (pipe_in) {
                ::dup2(in_fds[0], STDIN_FILENO);
                ::close(in_fds[0]); ::close(in_fds[1]);
            }
            if (pipe_out) {
                ::dup2(out_fds[1], STDOUT_FILENO);
                ::close(out_fds[0]); ::close(out_fds[1]);
            }
            if (merge_err) {
                ::dup2(STDOUT_FILENO, STDERR_FILENO);
            } else if (pipe_err) {
                ::dup2(err_fds[1], STDERR_FILENO);
                ::close(err_fds[0]); ::close(err_fds[1]);
            }
            if (!cwd.empty()) {
                if (::chdir(cwd.c_str()) < 0) {
                    int e = errno;
                    if (::write(exec_err_pipe[1], &e, sizeof(e)) < 0) {}
                    ::_exit(127);
                }
            }
            // Reset SIGPIPE to default in child
            ::signal(SIGPIPE, SIG_DFL);
            if (has_env) {
                // Apply env vars then execvp so PATH search still works
                char** ep = get_environ_ptr();
                if (ep) {
                    std::vector<std::string> old_keys;
                    for (char** p = ep; *p; ++p) {
                        const char* eq = std::strchr(*p, '=');
                        if (eq) old_keys.emplace_back(*p, static_cast<size_t>(eq - *p));
                    }
                    for (const auto& k : old_keys) ::unsetenv(k.c_str());
                }
                for (const auto& kv : env_strs) {
                    auto eq = kv.find('=');
                    if (eq != std::string::npos) {
                        ::setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);
                    }
                }
            }
            ::execvp(c_argv[0], c_argv.data());
            int e = errno;
            if (::write(exec_err_pipe[1], &e, sizeof(e)) < 0) {}
            ::_exit(127);
        }

        // Parent
        ::close(exec_err_pipe[1]);
        if (pipe_in) { ::close(in_fds[0]); set_cloexec(in_fds[1]); }
        if (pipe_out) { ::close(out_fds[1]); set_cloexec(out_fds[0]); }
        if (pipe_err && !merge_err) { ::close(err_fds[1]); set_cloexec(err_fds[0]); }

        // Check if execvp failed in child
        int child_err = 0;
        ssize_t n = ::read(exec_err_pipe[0], &child_err, sizeof(child_err));
        ::close(exec_err_pipe[0]);
        if (n == static_cast<ssize_t>(sizeof(child_err)) && child_err != 0) {
            if (in_fds[1] >= 0) ::close(in_fds[1]);
            if (out_fds[0] >= 0) ::close(out_fds[0]);
            if (err_fds[0] >= 0) ::close(err_fds[0]);
            int st = 0;
            ::waitpid(pid, &st, 0);
            throw_posix("os-proc-spawn", argv_strs[0], child_err);
        }

        auto* proc = new OsProcess();
        proc->pid = pid;
        proc->stdin_fd = in_fds[1];
        proc->stdout_fd = out_fds[0];
        proc->stderr_fd = err_fds[0];
        return Val::adopt(new PointerObj(proc, "OsProcess", [](void* p) {
            delete static_cast<OsProcess*>(p);
        }));
    });

    def("os-proc-pid", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-proc-pid", args, 1);
        return Val::make_int(static_cast<int64_t>(get_proc("os-proc-pid", args[0])->pid));
    });

    def("os-proc-poll", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-proc-poll", args, 1);
        auto* p = get_proc("os-proc-poll", args[0]);
        if (p->poll_status()) return Val::make_int(p->exit_code);
        return Val::make_bool(false);
    });

    def("os-proc-alive?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-proc-alive?", args, 1);
        auto* p = get_proc("os-proc-alive?", args[0]);
        return Val::make_bool(!p->poll_status());
    });

    def("os-proc-wait", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-proc-wait", args, 1, 2);
        auto* p = get_proc("os-proc-wait", args[0]);
        double timeout_ms = (args.size() >= 2 && args[1].is_number()) ? args[1].as_number() : -1.0;
        if (p->poll_status()) return Val::make_int(p->exit_code);
        if (timeout_ms < 0.0) {
            int st = 0;
            while (!p->exited) {
                pid_t r = ::waitpid(p->pid, &st, 0);
                if (r == p->pid) { p->record_status(st); break; }
                if (r < 0 && errno != EINTR) throw_posix("os-proc-wait");
            }
            return Val::make_int(p->exit_code);
        }
        auto start = std::chrono::steady_clock::now();
        while (!p->poll_status()) {
            double elapsed = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
            if (elapsed >= timeout_ms) return Val::make_bool(false);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return Val::make_int(p->exit_code);
    });

    def("os-proc-kill", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-proc-kill", args, 1, 2);
        auto* p = get_proc("os-proc-kill", args[0]);
        int sig = (args.size() >= 2) ? parse_signal_val(args[1]) : SIGTERM;
        if (!p->poll_status() && p->pid > 0) {
            if (::kill(p->pid, sig) < 0 && errno != ESRCH) throw_posix("os-proc-kill");
        }
        return Val::make_bool(true);
    });

    def("os-proc-write", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-proc-write", args, 2);
        auto* p = get_proc("os-proc-write", args[0]);
        if (p->stdin_fd < 0) throw LispError("os-proc-write: stdin is closed");
        const std::string& data = args[1].as_string()->value();
        size_t total = 0;
        while (total < data.size()) {
            ssize_t w = ::write(p->stdin_fd, data.data() + total, data.size() - total);
            if (w > 0) total += static_cast<size_t>(w);
            else if (w < 0 && errno == EINTR) continue;
            else throw_posix("os-proc-write");
        }
        return Val::make_int(static_cast<int64_t>(total));
    });

    def("os-proc-close-stdin", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-proc-close-stdin", args, 1);
        auto* p = get_proc("os-proc-close-stdin", args[0]);
        if (p->stdin_fd >= 0) { ::close(p->stdin_fd); p->stdin_fd = -1; }
        return Val::make_bool(true);
    });

    def("os-proc-read-stdout", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-proc-read-stdout", args, 1, 2);
        auto* p = get_proc("os-proc-read-stdout", args[0]);
        if (p->stdout_fd < 0) return make_string("");
        int64_t max_bytes = (args.size() >= 2 && args[1].is_int()) ? args[1].as_int() : -1;
        std::string out;
        std::array<char, 4096> buf{};
        if (max_bytes > 0) {
            buf.fill(0);
            size_t want = static_cast<size_t>(std::min<int64_t>(max_bytes, static_cast<int64_t>(buf.size())));
            ssize_t n;
            do { n = ::read(p->stdout_fd, buf.data(), want); } while (n < 0 && errno == EINTR);
            if (n > 0) out.append(buf.data(), static_cast<size_t>(n));
            else if (n == 0) { ::close(p->stdout_fd); p->stdout_fd = -1; }
            return make_string(std::move(out));
        }
        while (true) {
            ssize_t n = ::read(p->stdout_fd, buf.data(), buf.size());
            if (n > 0) out.append(buf.data(), static_cast<size_t>(n));
            else if (n == 0) { ::close(p->stdout_fd); p->stdout_fd = -1; break; }
            else if (errno == EINTR) continue;
            else break;
        }
        return make_string(std::move(out));
    });

    def("os-proc-read-stderr", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-proc-read-stderr", args, 1, 2);
        auto* p = get_proc("os-proc-read-stderr", args[0]);
        if (p->stderr_fd < 0) return make_string("");
        std::string out;
        std::array<char, 4096> buf{};
        while (true) {
            ssize_t n = ::read(p->stderr_fd, buf.data(), buf.size());
            if (n > 0) out.append(buf.data(), static_cast<size_t>(n));
            else if (n == 0) { ::close(p->stderr_fd); p->stderr_fd = -1; break; }
            else if (errno == EINTR) continue;
            else break;
        }
        return make_string(std::move(out));
    });

    def("os-proc-communicate", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-proc-communicate", args, 1, 3);
        auto* p = get_proc("os-proc-communicate", args[0]);
        std::string in_str;
        const std::string* in_ptr = nullptr;
        if (args.size() >= 2 && args[1].is_string()) {
            in_str = args[1].as_string()->value();
            in_ptr = &in_str;
        }
        double timeout_ms = (args.size() >= 3 && args[2].is_number()) ? args[2].as_number() : -1.0;
        auto r = communicate_fds(p, in_ptr, timeout_ms);
        Val d = make_dict();
        auto* dm = d.as_dict();
        dm->set_sym("status", Val::make_int(p->exit_code));
        dm->set_sym("signal", Val::make_int(p->term_signal));
        dm->set_sym("stdout", make_string(std::move(r.out)));
        dm->set_sym("stderr", make_string(std::move(r.err)));
        dm->set_sym("timed-out?", Val::make_bool(r.timed_out));
        dm->set_sym("pid", Val::make_int(static_cast<int64_t>(p->pid)));
        return d;
    });

    // Real POSIX multi-stage kernel pipeline: (os-proc-pipeline list-of-argvs [cwd [env [input [timeout-ms]]]])
    def("os-proc-pipeline", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-proc-pipeline", args, 1, 5);
        auto stages_vals = list_to_vec(args[0], "os-proc-pipeline");
        if (stages_vals.empty()) throw LispError("os-proc-pipeline: requires at least one command");
        std::vector<std::vector<std::string>> stages;
        for (const auto& sv : stages_vals) {
            auto av = val_to_str_vec("os-proc-pipeline", sv);
            if (av.empty()) throw LispError("os-proc-pipeline: empty command stage");
            stages.push_back(std::move(av));
        }
        std::string cwd = (args.size() >= 2 && args[1].is_truthy()) ? expect_str("os-proc-pipeline", args[1]) : "";
        bool has_env = (args.size() >= 3 && args[2].is_dict());
        std::vector<std::string> env_strs = has_env ? build_env_strings(args[2]) : std::vector<std::string>{};
        std::string in_str;
        const std::string* in_ptr = nullptr;
        if (args.size() >= 4 && args[3].is_string()) {
            in_str = args[3].as_string()->value();
            in_ptr = &in_str;
        }
        double timeout_ms = (args.size() >= 5 && args[4].is_number()) ? args[4].as_number() : -1.0;

        size_t n = stages.size();
        std::vector<std::array<int, 2>> pipes(n + 1, {-1, -1});
        // pipes[0] = parent->stage0 stdin, pipes[i] = stage(i-1)->stage(i), pipes[n] = stage(n-1)->parent stdout
        for (size_t i = 0; i <= n; ++i) {
            if (::pipe(pipes[i].data()) < 0) {
                for (size_t j = 0; j < i; ++j) { ::close(pipes[j][0]); ::close(pipes[j][1]); }
                throw_posix("os-proc-pipeline: pipe");
            }
        }
        int err_pipe[2] = {-1, -1};
        if (::pipe(err_pipe) < 0) {
            for (auto& p : pipes) { ::close(p[0]); ::close(p[1]); }
            throw_posix("os-proc-pipeline: stderr pipe");
        }

        std::vector<pid_t> pids(n, -1);
        for (size_t i = 0; i < n; ++i) {
            std::vector<char*> c_argv;
            for (auto& s : stages[i]) c_argv.push_back(s.data());
            c_argv.push_back(nullptr);

            pid_t pid = ::fork();
            if (pid < 0) {
                for (auto& p : pipes) { ::close(p[0]); ::close(p[1]); }
                ::close(err_pipe[0]); ::close(err_pipe[1]);
                for (size_t j = 0; j < i; ++j) { ::kill(pids[j], SIGKILL); int st; ::waitpid(pids[j], &st, 0); }
                throw_posix("os-proc-pipeline: fork");
            }
            if (pid == 0) {
                ::dup2(pipes[i][0], STDIN_FILENO);
                ::dup2(pipes[i + 1][1], STDOUT_FILENO);
                ::dup2(err_pipe[1], STDERR_FILENO);
                for (auto& p : pipes) { ::close(p[0]); ::close(p[1]); }
                ::close(err_pipe[0]); ::close(err_pipe[1]);
                if (!cwd.empty() && ::chdir(cwd.c_str()) < 0) ::_exit(127);
                ::signal(SIGPIPE, SIG_DFL);
                if (has_env) {
                    char** ep = get_environ_ptr();
                    if (ep) {
                        std::vector<std::string> old_keys;
                        for (char** p = ep; *p; ++p) {
                            const char* eq = std::strchr(*p, '=');
                            if (eq) old_keys.emplace_back(*p, static_cast<size_t>(eq - *p));
                        }
                        for (const auto& k : old_keys) ::unsetenv(k.c_str());
                    }
                    for (const auto& kv : env_strs) {
                        auto eq = kv.find('=');
                        if (eq != std::string::npos) {
                            ::setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);
                        }
                    }
                }
                ::execvp(c_argv[0], c_argv.data());
                ::_exit(127);
            }
            pids[i] = pid;
        }

        // Parent closes intermediate pipe ends
        ::close(pipes[0][0]);
        for (size_t i = 1; i < n; ++i) { ::close(pipes[i][0]); ::close(pipes[i][1]); }
        ::close(pipes[n][1]);
        ::close(err_pipe[1]);

        OsProcess last_proc;
        last_proc.pid = pids.back();
        last_proc.stdin_fd = pipes[0][1];
        last_proc.stdout_fd = pipes[n][0];
        last_proc.stderr_fd = err_pipe[0];

        auto comm = communicate_fds(&last_proc, in_ptr, timeout_ms);
        if (comm.timed_out) {
            for (size_t i = 0; i + 1 < n; ++i) ::kill(pids[i], SIGKILL);
        }
        std::vector<Val> statuses;
        statuses.reserve(n);
        for (size_t i = 0; i + 1 < n; ++i) {
            int st = 0;
            while (::waitpid(pids[i], &st, 0) < 0 && errno == EINTR) {}
            int code = WIFEXITED(st) ? WEXITSTATUS(st) : (WIFSIGNALED(st) ? 128 + WTERMSIG(st) : st);
            statuses.push_back(Val::make_int(code));
        }
        statuses.push_back(Val::make_int(last_proc.exit_code));
        last_proc.pid = -1;  // already reaped

        Val d = make_dict();
        auto* dm = d.as_dict();
        dm->set_sym("status", Val::make_int(last_proc.exit_code));
        dm->set_sym("statuses", vec_to_list(statuses));
        dm->set_sym("stdout", make_string(std::move(comm.out)));
        dm->set_sym("stderr", make_string(std::move(comm.err)));
        dm->set_sym("timed-out?", Val::make_bool(comm.timed_out));
        return d;
    });

    // ==================== Networking (POSIX TCP/UDP Sockets & DNS) ====================

    def("net-resolve", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("net-resolve", args, 1);
        std::string host = expect_str("net-resolve", args[0]);
        struct addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        int rc = ::getaddrinfo(host.c_str(), nullptr, &hints, &res);
        if (rc != 0) throw LispError("net-resolve (" + host + "): " + gai_strerror(rc));
        std::vector<std::string> seen;
        std::vector<Val> out;
        for (auto* p = res; p; p = p->ai_next) {
            std::string ip = sockaddr_to_ip(p->ai_addr);
            if (!ip.empty() && std::find(seen.begin(), seen.end(), ip) == seen.end()) {
                seen.push_back(ip);
                out.push_back(make_string(ip));
            }
        }
        ::freeaddrinfo(res);
        return vec_to_list(out);
    });

    def("net-tcp-connect", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("net-tcp-connect", args, 2, 3);
        std::string host = expect_str("net-tcp-connect", args[0]);
        std::string port = std::to_string(expect_int("net-tcp-connect", args[1]));
        int timeout_ms = (args.size() >= 3) ? static_cast<int>(expect_num("net-tcp-connect", args[2])) : 10000;

        struct addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        int rc = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
        if (rc != 0) throw LispError("net-tcp-connect (" + host + ":" + port + "): " + gai_strerror(rc));

        int fd = -1;
        int last_err = ECONNREFUSED;
        for (auto* p = res; p; p = p->ai_next) {
            fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
            if (fd < 0) { last_err = errno; continue; }
            set_cloexec(fd);
#ifdef SO_NOSIGPIPE
            int one = 1;
            ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
            set_nonblock(fd, true);
            int c = ::connect(fd, p->ai_addr, p->ai_addrlen);
            if (c == 0) {
                set_nonblock(fd, false);
                break;
            }
            if (errno == EINPROGRESS) {
                struct pollfd pfd{fd, POLLOUT, 0};
                int pr = ::poll(&pfd, 1, timeout_ms);
                if (pr > 0) {
                    int so_err = 0;
                    socklen_t len = sizeof(so_err);
                    ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &len);
                    if (so_err == 0) {
                        set_nonblock(fd, false);
                        break;
                    }
                    last_err = so_err;
                } else if (pr == 0) {
                    last_err = ETIMEDOUT;
                } else {
                    last_err = errno;
                }
            } else {
                last_err = errno;
            }
            ::close(fd);
            fd = -1;
        }
        ::freeaddrinfo(res);
        if (fd < 0) throw_posix("net-tcp-connect", host + ":" + port, last_err);
        return Val::make_int(fd);
    });

    def("net-tcp-listen", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("net-tcp-listen", args, 1, 3);
        std::string host = "127.0.0.1";
        int port = 0;
        int backlog = 64;
        if (args.size() == 1) {
            port = static_cast<int>(expect_int("net-tcp-listen", args[0]));
        } else {
            host = expect_str("net-tcp-listen", args[0]);
            port = static_cast<int>(expect_int("net-tcp-listen", args[1]));
            if (args.size() >= 3) backlog = static_cast<int>(expect_int("net-tcp-listen", args[2]));
        }
        struct addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_flags = AI_PASSIVE;
        std::string pstr = std::to_string(port);
        int rc = ::getaddrinfo(host.empty() ? nullptr : host.c_str(), pstr.c_str(), &hints, &res);
        if (rc != 0) throw LispError("net-tcp-listen: " + std::string(gai_strerror(rc)));

        int fd = -1;
        int last_err = 0;
        for (auto* p = res; p; p = p->ai_next) {
            fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
            if (fd < 0) { last_err = errno; continue; }
            set_cloexec(fd);
            int yes = 1;
            ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
            if (::bind(fd, p->ai_addr, p->ai_addrlen) == 0 && ::listen(fd, backlog) == 0) {
                break;
            }
            last_err = errno;
            ::close(fd);
            fd = -1;
        }
        ::freeaddrinfo(res);
        if (fd < 0) throw_posix("net-tcp-listen", host + ":" + pstr, last_err);
        return Val::make_int(fd);
    });

    def("net-tcp-accept", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("net-tcp-accept", args, 1, 2);
        int sfd = static_cast<int>(expect_int("net-tcp-accept", args[0]));
        int timeout_ms = (args.size() >= 2 && args[1].is_number()) ? static_cast<int>(args[1].as_number()) : -1;
        if (timeout_ms >= 0) {
            struct pollfd pfd{sfd, POLLIN, 0};
            int pr;
            do { pr = ::poll(&pfd, 1, timeout_ms); } while (pr < 0 && errno == EINTR);
            if (pr == 0) return Val::make_bool(false);
            if (pr < 0) throw_posix("net-tcp-accept: poll");
        }
        struct sockaddr_storage ss{};
        socklen_t len = sizeof(ss);
        int cfd;
        do {
            cfd = ::accept(sfd, reinterpret_cast<struct sockaddr*>(&ss), &len);
        } while (cfd < 0 && errno == EINTR);
        if (cfd < 0) throw_posix("net-tcp-accept");
        set_cloexec(cfd);
#ifdef SO_NOSIGPIPE
        int one = 1;
        ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        int peer_port = 0;
        std::string peer_ip = sockaddr_to_ip(reinterpret_cast<struct sockaddr*>(&ss), &peer_port);
        return vec_to_list({Val::make_int(cfd), make_string(peer_ip), Val::make_int(peer_port)});
    });

    def("net-sockname", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("net-sockname", args, 1);
        int fd = static_cast<int>(expect_int("net-sockname", args[0]));
        struct sockaddr_storage ss{};
        socklen_t len = sizeof(ss);
        if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&ss), &len) < 0) throw_posix("net-sockname");
        int port = 0;
        std::string ip = sockaddr_to_ip(reinterpret_cast<struct sockaddr*>(&ss), &port);
        return vec_to_list({make_string(ip), Val::make_int(port)});
    });

    def("net-peername", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("net-peername", args, 1);
        int fd = static_cast<int>(expect_int("net-peername", args[0]));
        struct sockaddr_storage ss{};
        socklen_t len = sizeof(ss);
        if (::getpeername(fd, reinterpret_cast<struct sockaddr*>(&ss), &len) < 0) throw_posix("net-peername");
        int port = 0;
        std::string ip = sockaddr_to_ip(reinterpret_cast<struct sockaddr*>(&ss), &port);
        return vec_to_list({make_string(ip), Val::make_int(port)});
    });

    def("net-send", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("net-send", args, 2);
        int fd = static_cast<int>(expect_int("net-send", args[0]));
        const std::string& data = args[1].as_string()->value();
        size_t total = 0;
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags |= MSG_NOSIGNAL;
#endif
        while (total < data.size()) {
            ssize_t w = ::send(fd, data.data() + total, data.size() - total, flags);
            if (w > 0) total += static_cast<size_t>(w);
            else if (w < 0 && errno == EINTR) continue;
            else throw_posix("net-send");
        }
        return Val::make_int(static_cast<int64_t>(total));
    });

    def("net-recv", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("net-recv", args, 1, 3);
        int fd = static_cast<int>(expect_int("net-recv", args[0]));
        size_t max_bytes = (args.size() >= 2) ? static_cast<size_t>(std::max<int64_t>(1, expect_int("net-recv", args[1]))) : 4096;
        int timeout_ms = (args.size() >= 3 && args[2].is_number()) ? static_cast<int>(args[2].as_number()) : -1;
        if (timeout_ms >= 0) {
            struct pollfd pfd{fd, POLLIN, 0};
            int pr;
            do { pr = ::poll(&pfd, 1, timeout_ms); } while (pr < 0 && errno == EINTR);
            if (pr == 0) return Val::make_bool(false);
            if (pr < 0) throw_posix("net-recv: poll");
        }
        std::string buf(max_bytes, '\0');
        ssize_t n;
        do { n = ::recv(fd, buf.data(), max_bytes, 0); } while (n < 0 && errno == EINTR);
        if (n < 0) throw_posix("net-recv");
        buf.resize(static_cast<size_t>(n));
        return make_string(std::move(buf));
    });

    def("net-udp-socket", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("net-udp-socket", args, 0);
        int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (fd < 0) throw_posix("net-udp-socket");
        set_cloexec(fd);
        return Val::make_int(fd);
    });

    def("net-udp-bind", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("net-udp-bind", args, 3);
        int fd = static_cast<int>(expect_int("net-udp-bind", args[0]));
        std::string host = expect_str("net-udp-bind", args[1]);
        int port = static_cast<int>(expect_int("net-udp-bind", args[2]));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (host.empty() || host == "0.0.0.0") addr.sin_addr.s_addr = INADDR_ANY;
        else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            throw LispError("net-udp-bind: invalid IPv4 address " + host);
        }
        int yes = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) throw_posix("net-udp-bind");
        return Val::make_bool(true);
    });

    def("net-udp-sendto", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("net-udp-sendto", args, 4);
        int fd = static_cast<int>(expect_int("net-udp-sendto", args[0]));
        const std::string& data = args[1].as_string()->value();
        std::string host = expect_str("net-udp-sendto", args[2]);
        int port = static_cast<int>(expect_int("net-udp-sendto", args[3]));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            struct addrinfo hints{}, *res = nullptr;
            hints.ai_family = AF_INET;
            hints.ai_socktype = SOCK_DGRAM;
            if (::getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) {
                throw LispError("net-udp-sendto: cannot resolve " + host);
            }
            addr.sin_addr = reinterpret_cast<struct sockaddr_in*>(res->ai_addr)->sin_addr;
            ::freeaddrinfo(res);
        }
        ssize_t n = ::sendto(fd, data.data(), data.size(), 0,
                             reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
        if (n < 0) throw_posix("net-udp-sendto");
        return Val::make_int(static_cast<int64_t>(n));
    });

    def("net-udp-recvfrom", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("net-udp-recvfrom", args, 1, 3);
        int fd = static_cast<int>(expect_int("net-udp-recvfrom", args[0]));
        size_t max_bytes = (args.size() >= 2) ? static_cast<size_t>(std::max<int64_t>(1, expect_int("net-udp-recvfrom", args[1]))) : 65536;
        int timeout_ms = (args.size() >= 3 && args[2].is_number()) ? static_cast<int>(args[2].as_number()) : -1;
        if (timeout_ms >= 0) {
            struct pollfd pfd{fd, POLLIN, 0};
            int pr;
            do { pr = ::poll(&pfd, 1, timeout_ms); } while (pr < 0 && errno == EINTR);
            if (pr == 0) return Val::make_bool(false);
            if (pr < 0) throw_posix("net-udp-recvfrom: poll");
        }
        std::string buf(max_bytes, '\0');
        struct sockaddr_storage ss{};
        socklen_t len = sizeof(ss);
        ssize_t n = ::recvfrom(fd, buf.data(), max_bytes, 0, reinterpret_cast<struct sockaddr*>(&ss), &len);
        if (n < 0) throw_posix("net-udp-recvfrom");
        buf.resize(static_cast<size_t>(n));
        int port = 0;
        std::string ip = sockaddr_to_ip(reinterpret_cast<struct sockaddr*>(&ss), &port);
        return vec_to_list({make_string(std::move(buf)), make_string(ip), Val::make_int(port)});
    });

    def("net-close", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("net-close", args, 1);
        int fd = static_cast<int>(expect_int("net-close", args[0]));
        if (::close(fd) < 0) throw_posix("net-close");
        return Val::make_bool(true);
    });

    // ==================== Time, Dates & Sleep ====================

    def("time-now", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("time-now", args, 0);
        using namespace std::chrono;
        double sec = duration<double>(system_clock::now().time_since_epoch()).count();
        return Val::make_float(sec);
    });

    def("time-monotonic", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("time-monotonic", args, 0);
        using namespace std::chrono;
        double sec = duration<double>(steady_clock::now().time_since_epoch()).count();
        return Val::make_float(sec);
    });

    def("time-sleep", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("time-sleep", args, 1);
        double sec = expect_num("time-sleep", args[0]);
        if (sec <= 0.0) return Val::make_bool(true);
        struct timespec req{}, rem{};
        req.tv_sec = static_cast<time_t>(std::floor(sec));
        req.tv_nsec = static_cast<long>((sec - std::floor(sec)) * 1e9);
        while (::nanosleep(&req, &rem) < 0 && errno == EINTR) {
            req = rem;
        }
        return Val::make_bool(true);
    });

    auto tm_to_dict = [](const struct tm& t) -> Val {
        Val d = make_dict();
        auto* dm = d.as_dict();
        dm->set_sym("year", Val::make_int(t.tm_year + 1900));
        dm->set_sym("month", Val::make_int(t.tm_mon + 1));
        dm->set_sym("day", Val::make_int(t.tm_mday));
        dm->set_sym("hour", Val::make_int(t.tm_hour));
        dm->set_sym("min", Val::make_int(t.tm_min));
        dm->set_sym("sec", Val::make_int(t.tm_sec));
        dm->set_sym("wday", Val::make_int(t.tm_wday));
        dm->set_sym("yday", Val::make_int(t.tm_yday + 1));
        dm->set_sym("isdst", Val::make_bool(t.tm_isdst > 0));
        dm->set_sym("utc-offset", Val::make_int(static_cast<int64_t>(t.tm_gmtoff)));
        dm->set_sym("tz", make_string(t.tm_zone ? t.tm_zone : ""));
        return d;
    };

    def("time-local", [tm_to_dict](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("time-local", args, 0, 1);
        time_t tt = args.empty() ? std::time(nullptr) : static_cast<time_t>(std::floor(expect_num("time-local", args[0])));
        struct tm t{};
        ::localtime_r(&tt, &t);
        return tm_to_dict(t);
    });

    def("time-utc", [tm_to_dict](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("time-utc", args, 0, 1);
        time_t tt = args.empty() ? std::time(nullptr) : static_cast<time_t>(std::floor(expect_num("time-utc", args[0])));
        struct tm t{};
        ::gmtime_r(&tt, &t);
        return tm_to_dict(t);
    });

    def("time-format", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("time-format", args, 1, 3);
        std::string fmt = expect_str("time-format", args[0]);
        double epoch = (args.size() >= 2 && args[1].is_number())
                           ? args[1].as_number()
                           : std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        bool utc = (args.size() >= 3) ? args[2].is_truthy() : false;
        time_t tt = static_cast<time_t>(std::floor(epoch));
        struct tm t{};
        if (utc) ::gmtime_r(&tt, &t);
        else ::localtime_r(&tt, &t);
        char buf[512];
        size_t n = std::strftime(buf, sizeof(buf), fmt.c_str(), &t);
        return make_string(std::string(buf, n));
    });

    def("time-parse", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("time-parse", args, 2, 3);
        std::string str = expect_str("time-parse", args[0]);
        std::string fmt = expect_str("time-parse", args[1]);
        bool utc = (args.size() >= 3) ? args[2].is_truthy() : false;
        struct tm t{};
        t.tm_isdst = -1;
        const char* end = ::strptime(str.c_str(), fmt.c_str(), &t);
        if (!end) return Val::make_bool(false);
        time_t tt = utc ? ::timegm(&t) : ::mktime(&t);
        return Val::make_float(static_cast<double>(tt));
    });

    // ==================== Regex, Hashes & Encoding ====================

    def("regex-match?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("regex-match?", args, 2, 3);
        auto flags = std::regex::ECMAScript;
        if (args.size() >= 3 && args[2].is_truthy()) flags |= std::regex::icase;
        std::regex re(expect_str("regex-match?", args[0]), flags);
        return Val::make_bool(std::regex_match(args[1].as_string()->value(), re));
    });

    def("regex-search", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("regex-search", args, 2, 3);
        auto flags = std::regex::ECMAScript;
        if (args.size() >= 3 && args[2].is_truthy()) flags |= std::regex::icase;
        std::regex re(expect_str("regex-search", args[0]), flags);
        const std::string& s = args[1].as_string()->value();
        std::smatch m;
        if (!std::regex_search(s, m, re)) return Val::make_bool(false);
        std::vector<Val> groups;
        for (size_t i = 0; i < m.size(); ++i) {
            groups.push_back(m[i].matched ? make_string(m[i].str()) : Val::make_bool(false));
        }
        Val d = make_dict();
        auto* dm = d.as_dict();
        dm->set_sym("match", make_string(m[0].str()));
        dm->set_sym("start", Val::make_int(static_cast<int64_t>(m.position(0))));
        dm->set_sym("end", Val::make_int(static_cast<int64_t>(m.position(0) + m.length(0))));
        dm->set_sym("groups", vec_to_list(groups));
        return d;
    });

    def("regex-find-all", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("regex-find-all", args, 2, 3);
        auto flags = std::regex::ECMAScript;
        if (args.size() >= 3 && args[2].is_truthy()) flags |= std::regex::icase;
        std::regex re(expect_str("regex-find-all", args[0]), flags);
        const std::string& s = args[1].as_string()->value();
        std::vector<Val> out;
        for (std::sregex_iterator it(s.begin(), s.end(), re), end; it != end; ++it) {
            out.push_back(make_string((*it)[0].str()));
        }
        return vec_to_list(out);
    });

    def("regex-replace", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("regex-replace", args, 3, 4);
        auto flags = std::regex::ECMAScript;
        if (args.size() >= 4 && args[3].is_truthy()) flags |= std::regex::icase;
        std::regex re(expect_str("regex-replace", args[0]), flags);
        return make_string(std::regex_replace(args[2].as_string()->value(), re, args[1].as_string()->value()));
    });

    def("regex-split", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("regex-split", args, 2, 3);
        auto flags = std::regex::ECMAScript;
        if (args.size() >= 3 && args[2].is_truthy()) flags |= std::regex::icase;
        std::regex re(expect_str("regex-split", args[0]), flags);
        const std::string& s = args[1].as_string()->value();
        std::vector<Val> out;
        for (std::sregex_token_iterator it(s.begin(), s.end(), re, -1), end; it != end; ++it) {
            out.push_back(make_string(it->str()));
        }
        return vec_to_list(out);
    });

    def("hash-sha256", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("hash-sha256", args, 1);
        const std::string& s = args[0].as_string()->value();
        Sha256 h;
        h.update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
        return make_string(h.final_hex());
    });

    def("hash-sha256-file", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("hash-sha256-file", args, 1);
        std::string path = expect_str("hash-sha256-file", args[0]);
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw LispError("hash-sha256-file: cannot open " + path);
        Sha256 h;
        char buf[16384];
        while (ifs) {
            ifs.read(buf, sizeof(buf));
            auto g = ifs.gcount();
            if (g > 0) h.update(reinterpret_cast<const uint8_t*>(buf), static_cast<size_t>(g));
        }
        return make_string(h.final_hex());
    });

    def("hash-md5", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("hash-md5", args, 1);
        const std::string& s = args[0].as_string()->value();
        Md5 h;
        h.update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
        return make_string(h.final_hex());
    });

    def("hash-md5-file", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("hash-md5-file", args, 1);
        std::string path = expect_str("hash-md5-file", args[0]);
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw LispError("hash-md5-file: cannot open " + path);
        Md5 h;
        char buf[16384];
        while (ifs) {
            ifs.read(buf, sizeof(buf));
            auto g = ifs.gcount();
            if (g > 0) h.update(reinterpret_cast<const uint8_t*>(buf), static_cast<size_t>(g));
        }
        return make_string(h.final_hex());
    });

    def("hash-crc32", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("hash-crc32", args, 1);
        const std::string& s = args[0].as_string()->value();
        return Val::make_int(static_cast<int64_t>(
            compute_crc32(reinterpret_cast<const uint8_t*>(s.data()), s.size())));
    });

    def("base64-encode", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("base64-encode", args, 1);
        return make_string(b64_encode(args[0].as_string()->value()));
    });

    def("base64-decode", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("base64-decode", args, 1);
        return make_string(b64_decode(args[0].as_string()->value()));
    });

    def("hex-encode", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("hex-encode", args, 1);
        const std::string& s = args[0].as_string()->value();
        return make_string(bytes_to_hex(reinterpret_cast<const uint8_t*>(s.data()), s.size()));
    });

    def("hex-decode", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("hex-decode", args, 1);
        const std::string& s = args[0].as_string()->value();
        if (s.size() % 2 != 0) throw LispError("hex-decode: odd hex string length");
        auto hval = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
            if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
            throw LispError("hex-decode: invalid hex character");
        };
        std::string out;
        out.reserve(s.size() / 2);
        for (size_t i = 0; i < s.size(); i += 2) {
            out.push_back(static_cast<char>((hval(s[i]) << 4) | hval(s[i + 1])));
        }
        return make_string(std::move(out));
    });

    // ==================== Fast String & Byte Utilities ====================

    def("os-byte-at", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-byte-at", args, 2);
        const auto& s = args[0].as_string()->value();
        int64_t idx = expect_int("os-byte-at", args[1]);
        if (idx < 0 || static_cast<size_t>(idx) >= s.size()) throw LispError("os-byte-at: index out of bounds");
        return Val::make_int(static_cast<unsigned char>(s[static_cast<size_t>(idx)]));
    });

    def("os-byte->str", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-byte->str", args, 1);
        int64_t b = expect_int("os-byte->str", args[0]);
        return make_string(std::string(1, static_cast<char>(b & 0xFF)));
    });

    def("os-str-find", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-str-find", args, 2, 3);
        const auto& hay = args[0].as_string()->value();
        const auto& ned = args[1].as_string()->value();
        size_t pos = (args.size() >= 3) ? static_cast<size_t>(std::max<int64_t>(0, expect_int("os-str-find", args[2]))) : 0;
        size_t p = hay.find(ned, pos);
        return (p == std::string::npos) ? Val::make_bool(false) : Val::make_int(static_cast<int64_t>(p));
    });

    def("os-str-rfind", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-str-rfind", args, 2);
        const auto& hay = args[0].as_string()->value();
        const auto& ned = args[1].as_string()->value();
        size_t p = hay.rfind(ned);
        return (p == std::string::npos) ? Val::make_bool(false) : Val::make_int(static_cast<int64_t>(p));
    });

    def("os-str-starts-with?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-str-starts-with?", args, 2);
        const auto& s = args[0].as_string()->value();
        const auto& p = args[1].as_string()->value();
        return Val::make_bool(s.size() >= p.size() && s.compare(0, p.size(), p) == 0);
    });

    def("os-str-ends-with?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-str-ends-with?", args, 2);
        const auto& s = args[0].as_string()->value();
        const auto& p = args[1].as_string()->value();
        return Val::make_bool(s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0);
    });

    def("os-str-trim", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-str-trim", args, 1, 2);
        const auto& s = args[0].as_string()->value();
        std::string ws = (args.size() >= 2) ? args[1].as_string()->value() : " \t\r\n\f\v";
        size_t a = s.find_first_not_of(ws);
        if (a == std::string::npos) return make_string("");
        size_t b = s.find_last_not_of(ws);
        return make_string(s.substr(a, b - a + 1));
    });

    def("os-str-lower", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-str-lower", args, 1);
        std::string s = args[0].as_string()->value();
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return make_string(std::move(s));
    });

    def("os-str-upper", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-str-upper", args, 1);
        std::string s = args[0].as_string()->value();
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        return make_string(std::move(s));
    });

    def("os-str-replace", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-str-replace", args, 3);
        const auto& s = args[0].as_string()->value();
        const auto& from = args[1].as_string()->value();
        const auto& to = args[2].as_string()->value();
        if (from.empty()) return make_string(s);
        std::string out;
        size_t pos = 0;
        while (true) {
            size_t found = s.find(from, pos);
            if (found == std::string::npos) {
                out.append(s, pos, s.size() - pos);
                break;
            }
            out.append(s, pos, found - pos);
            out.append(to);
            pos = found + from.size();
        }
        return make_string(std::move(out));
    });

    def("os-str-split", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity_range("os-str-split", args, 1, 2);
        const auto& s = args[0].as_string()->value();
        std::vector<Val> out;
        if (args.size() == 1 || (args[1].is_bool() && !args[1].as_bool())) {
            // Split on runs of ASCII whitespace
            size_t i = 0, n = s.size();
            while (i < n) {
                while (i < n && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
                size_t j = i;
                while (j < n && !std::isspace(static_cast<unsigned char>(s[j]))) ++j;
                if (j > i) out.push_back(make_string(s.substr(i, j - i)));
                i = j;
            }
            return vec_to_list(out);
        }
        const auto& sep = args[1].as_string()->value();
        if (sep.empty()) {
            for (char c : s) out.push_back(make_string(std::string(1, c)));
            return vec_to_list(out);
        }
        size_t pos = 0;
        while (true) {
            size_t found = s.find(sep, pos);
            if (found == std::string::npos) {
                out.push_back(make_string(s.substr(pos)));
                break;
            }
            out.push_back(make_string(s.substr(pos, found - pos)));
            pos = found + sep.size();
        }
        return vec_to_list(out);
    });

    def("os-str-lines", [](const std::vector<Val>& args, EnvObj*) -> Val {
        check_arity("os-str-lines", args, 1);
        const auto& s = args[0].as_string()->value();
        std::vector<Val> out;
        size_t pos = 0, n = s.size();
        while (pos < n) {
            size_t nl = s.find('\n', pos);
            if (nl == std::string::npos) {
                std::string line = s.substr(pos);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                out.push_back(make_string(std::move(line)));
                break;
            }
            size_t len = nl - pos;
            if (len > 0 && s[pos + len - 1] == '\r') --len;
            out.push_back(make_string(s.substr(pos, len)));
            pos = nl + 1;
        }
        return vec_to_list(out);
    });
}
