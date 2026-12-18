#pragma once

#include <climits>
#include <cstdlib>
#include <string>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#else
#include <unistd.h>
#endif

namespace litorch {

inline std::string get_executable_path() {
#ifdef __APPLE__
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
#if defined(__APPLE__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#else
    return "unknown";
#endif
}

inline const char* host_arch_name() {
#if defined(__aarch64__) || defined(__arm64__)
    return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#else
    return "unknown";
#endif
}

}  // namespace litorch
