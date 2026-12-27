#pragma once

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <io.h>
#elif defined(__APPLE__)
#  include <dlfcn.h>
#  include <mach-o/dyld.h>
#  include <unistd.h>
#else
#  include <dlfcn.h>
#  include <unistd.h>
#endif

// ---------------- Compiler & DLL Symbol Visibility Macros ----------------

#if defined(_MSC_VER) && !defined(__clang__)
#  ifndef __builtin_expect
#    define __builtin_expect(expr, val) (expr)
#  endif
#endif

#if defined(_WIN32)
#  define LITORCH_EXPORT __declspec(dllexport)
#  if defined(LITORCH_BUILDING_CORE)
#    define LITORCH_API __declspec(dllexport)
#  elif defined(LITORCH_STATIC_CORE)
#    define LITORCH_API
#  else
#    define LITORCH_API __declspec(dllimport)
#  endif
#  if defined(LITORCH_BUILDING_TORCH)
#    define LITORCH_TORCH_API __declspec(dllexport)
#  else
#    define LITORCH_TORCH_API __declspec(dllimport)
#  endif
#else
#  define LITORCH_EXPORT __attribute__((visibility("default")))
#  define LITORCH_API
#  define LITORCH_TORCH_API
#endif

namespace litorch {

inline std::string get_executable_path() {
#if defined(_WIN32)
    char buf[4096];
    DWORD n = ::GetModuleFileNameA(nullptr, buf, static_cast<DWORD>(sizeof(buf) - 1));
    if (n == 0 || n >= sizeof(buf) - 1) return "";
    buf[n] = '\0';
    return std::string(buf);
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    if (size == 0) return "";
    std::string raw(size, '\0');
    if (_NSGetExecutablePath(raw.data(), &size) != 0) return "";
    char resolved[PATH_MAX];
    if (::realpath(raw.c_str(), resolved) != nullptr) {
        return std::string(resolved);
    }
    return std::string(raw.c_str());
#else
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return "";
    buf[n] = '\0';
    return std::string(buf);
#endif
}

inline const char* platform_name() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#else
    return "unknown";
#endif
}

inline const char* host_arch_name() {
#if defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#else
    return "unknown";
#endif
}

inline const char* shared_lib_ext() {
#if defined(_WIN32)
    return ".dll";
#else
    return ".so";
#endif
}

inline bool stdin_is_tty() {
#if defined(_WIN32)
    return ::_isatty(::_fileno(stdin)) != 0;
#else
    return ::isatty(STDIN_FILENO) != 0;
#endif
}

// ---------------- Portable Dynamic Library Helpers ----------------

inline std::string dl_last_error() {
#if defined(_WIN32)
    DWORD code = ::GetLastError();
    if (code == 0) return "unknown Win32 LoadLibrary error";
    char* msg = nullptr;
    DWORD len = ::FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPSTR>(&msg), 0, nullptr);
    std::string out = (len > 0 && msg) ? std::string(msg, len) : ("Win32 error " + std::to_string(code));
    if (msg) ::LocalFree(msg);
    while (!out.empty() && (out.back() == '\r' || out.back() == '\n' || out.back() == ' ')) {
        out.pop_back();
    }
    return out;
#else
    const char* err = ::dlerror();
    return err ? std::string(err) : std::string("unknown dlopen error");
#endif
}

inline void* dl_open_lib(const char* path, bool global_scope, bool now_binding, std::string& err_out) {
#if defined(_WIN32)
    (void)global_scope;
    (void)now_binding;
    HMODULE h = nullptr;
    if (path == nullptr) {
        h = ::GetModuleHandleA(nullptr);
    } else {
        h = ::LoadLibraryA(path);
    }
    if (!h) {
        err_out = dl_last_error();
        return nullptr;
    }
    err_out.clear();
    return static_cast<void*>(h);
#else
    int flags = (now_binding ? RTLD_NOW : RTLD_LAZY) | (global_scope ? RTLD_GLOBAL : RTLD_LOCAL);
    ::dlerror();
    void* h = ::dlopen(path, flags);
    if (!h) {
        err_out = dl_last_error();
        return nullptr;
    }
    err_out.clear();
    return h;
#endif
}

inline void* dl_find_sym(void* handle, const char* name, std::string& err_out) {
#if defined(_WIN32)
    if (!handle) {
        err_out = "null library handle";
        return nullptr;
    }
    FARPROC p = ::GetProcAddress(static_cast<HMODULE>(handle), name);
    if (!p) {
        err_out = dl_last_error();
        return nullptr;
    }
    err_out.clear();
    return reinterpret_cast<void*>(p);
#else
    ::dlerror();
    void* sym = ::dlsym(handle, name);
    const char* err = ::dlerror();
    if (err) {
        err_out = err;
        return nullptr;
    }
    err_out.clear();
    return sym;
#endif
}

inline void dl_close_lib(void* handle) {
    if (!handle) return;
#if defined(_WIN32)
    if (handle != static_cast<void*>(::GetModuleHandleA(nullptr))) {
        ::FreeLibrary(static_cast<HMODULE>(handle));
    }
#else
    ::dlclose(handle);
#endif
}

// Resolve extension and standard C library paths across platforms:
// - Maps portable/Linux C runtime names ("libc.so.6", "libm.so.6", "libc", "libm", ...)
//   to "/usr/lib/libSystem.B.dylib" on macOS and "ucrtbase.dll" on Windows.
// - Resolves relative extension paths (e.g. "build/libcpp_ext_sample.so") against `<exe_dir>`
//   when invoked outside the repository root, and checks ".dylib" / "_macos.so" / ".dll" variants.
inline std::string resolve_native_lib_path(const std::string& path) {
    if (path.empty()) return path;
#if defined(_WIN32)
    if (path == "libc" || path == "libc.so" || path == "libc.so.6" ||
        path == "libm" || path == "libm.so" || path == "libm.so.6") {
        return "ucrtbase.dll";
    }
    std::error_code ec;
    if (std::filesystem::exists(path, ec)) return path;

    std::filesystem::path p(path);
    std::string fname = p.filename().string();
    std::vector<std::string> names;
    names.push_back(fname);

    auto replace_ext_dll = [](const std::string& s) -> std::string {
        if (s.size() > 3 && s.compare(s.size() - 3, 3, ".so") == 0) {
            return s.substr(0, s.size() - 3) + ".dll";
        }
        if (s.size() > 6 && s.compare(s.size() - 6, 6, ".dylib") == 0) {
            return s.substr(0, s.size() - 6) + ".dll";
        }
        return s;
    };

    std::string dll_name = replace_ext_dll(fname);
    if (dll_name != fname) names.push_back(dll_name);
    if (dll_name.rfind("lib", 0) == 0 && dll_name.size() > 3) {
        names.push_back(dll_name.substr(3));  // e.g. liblitorch_qt.so -> litorch_qt.dll
    }

    std::vector<std::filesystem::path> dirs;
    if (p.has_parent_path()) dirs.push_back(p.parent_path());
    std::string exe = get_executable_path();
    if (!exe.empty()) {
        auto exe_dir = std::filesystem::path(exe).parent_path();
        dirs.push_back(exe_dir);
        dirs.push_back(exe_dir / "build");
        dirs.push_back(exe_dir.parent_path());
    }
    dirs.push_back("build");
    dirs.push_back("build/Release");
    dirs.push_back("build-win/Release");
    dirs.push_back("build-win");

    for (const auto& d : dirs) {
        for (const auto& nm : names) {
            auto cand = d / nm;
            if (std::filesystem::exists(cand, ec)) {
                return cand.string();
            }
        }
    }
    return path;
#elif defined(__APPLE__)
    if (path == "libc" || path == "libc.so" || path == "libc.so.6" ||
        path == "libm" || path == "libm.so" || path == "libm.so.6" ||
        path == "libdl" || path == "libdl.so" || path == "libdl.so.2" ||
        path == "libpthread" || path == "libpthread.so" || path == "libpthread.so.0") {
        return "/usr/lib/libSystem.B.dylib";
    }
    std::error_code ec;
    if (std::filesystem::exists(path, ec)) return path;

    std::vector<std::string> rel_cands;
    rel_cands.push_back(path);
    if (path.size() > 3 && path.compare(path.size() - 3, 3, ".so") == 0) {
        std::string stem = path.substr(0, path.size() - 3);
        rel_cands.push_back(stem + ".dylib");
        rel_cands.push_back(stem + "_macos.so");
    } else if (path.size() > 6 && path.compare(path.size() - 6, 6, ".dylib") == 0) {
        rel_cands.push_back(path.substr(0, path.size() - 6) + ".so");
    }

    for (const auto& c : rel_cands) {
        if (std::filesystem::exists(c, ec)) return c;
    }

    std::filesystem::path p(path);
    if (p.is_relative()) {
        std::string exe = get_executable_path();
        if (!exe.empty()) {
            auto exe_dir = std::filesystem::path(exe).parent_path();
            for (const auto& c : rel_cands) {
                auto cand = exe_dir / c;
                if (std::filesystem::exists(cand, ec)) return cand.string();
            }
        }
    }
    return path;
#else
    std::error_code ec;
    if (std::filesystem::exists(path, ec)) return path;
    std::filesystem::path p(path);
    if (p.is_relative() && p.has_parent_path()) {
        std::string exe = get_executable_path();
        if (!exe.empty()) {
            auto cand = std::filesystem::path(exe).parent_path() / p;
            if (std::filesystem::exists(cand, ec)) return cand.string();
        }
    }
    return path;
#endif
}

}  // namespace litorch
