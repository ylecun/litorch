#include "remote.hpp"
#include "tensor.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace litorch {

namespace {

constexpr uint32_t kWireMagic = 0x5052544Cu;  // "LTRP"

enum MsgType : uint8_t {
    REQ_EVAL_STR  = 1,
    REQ_EVAL_EXPR = 2,
    REQ_SET_VAR   = 3,
    REQ_GET_VAR   = 4,
    REQ_CALL_FN   = 5,
    REQ_PING      = 6,
    REQ_SHUTDOWN  = 7,

    RESP_OK       = 100,
    RESP_ERR      = 101,
};

enum ValTag : uint8_t {
    TAG_NIL    = 0,
    TAG_VOID   = 1,
    TAG_BOOL   = 2,
    TAG_INT    = 3,
    TAG_FLOAT  = 4,
    TAG_CHAR   = 5,
    TAG_SYMBOL = 6,
    TAG_STRING = 7,
    TAG_LIST   = 8,
    TAG_PAIR   = 9,
    TAG_VECTOR = 10,
    TAG_DICT   = 11,
    TAG_TENSOR = 12,
};

enum TensorDtypeCode : uint8_t {
    DT_F32 = 0,
    DT_F64 = 1,
    DT_F16 = 2,
    DT_BF16 = 3,
    DT_I8  = 4,
    DT_U8  = 5,
    DT_I16 = 6,
    DT_I32 = 7,
    DT_I64 = 8,
    DT_BOOL = 9,
    DT_C64 = 10,
    DT_C128 = 11,
};

uint8_t scalar_type_to_code(torch::ScalarType st) {
    switch (st) {
        case torch::kFloat32: return DT_F32;
        case torch::kFloat64: return DT_F64;
        case torch::kFloat16: return DT_F16;
        case torch::kBFloat16: return DT_BF16;
        case torch::kInt8: return DT_I8;
        case torch::kUInt8: return DT_U8;
        case torch::kInt16: return DT_I16;
        case torch::kInt32: return DT_I32;
        case torch::kInt64: return DT_I64;
        case torch::kBool: return DT_BOOL;
        case torch::kComplexFloat: return DT_C64;
        case torch::kComplexDouble: return DT_C128;
        default:
            throw LispError("remote: unsupported tensor dtype for serialization");
    }
}

torch::ScalarType code_to_scalar_type(uint8_t code) {
    switch (code) {
        case DT_F32: return torch::kFloat32;
        case DT_F64: return torch::kFloat64;
        case DT_F16: return torch::kFloat16;
        case DT_BF16: return torch::kBFloat16;
        case DT_I8: return torch::kInt8;
        case DT_U8: return torch::kUInt8;
        case DT_I16: return torch::kInt16;
        case DT_I32: return torch::kInt32;
        case DT_I64: return torch::kInt64;
        case DT_BOOL: return torch::kBool;
        case DT_C64: return torch::kComplexFloat;
        case DT_C128: return torch::kComplexDouble;
        default:
            throw LispError("remote: unknown tensor dtype code " + std::to_string(code));
    }
}

// ---------------- Binary Buffer Writer / Reader ----------------

class BinWriter {
public:
    void u8(uint8_t v) { buf_.push_back(v); }

    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) buf_.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }

    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) buf_.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }

    void i64(int64_t v) { u64(static_cast<uint64_t>(v)); }

    void f64(double v) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        u64(bits);
    }

    void bytes(const void* data, size_t n) {
        if (n == 0) return;
        size_t old = buf_.size();
        buf_.resize(old + n);
        std::memcpy(buf_.data() + old, data, n);
    }

    void str(const std::string& s) {
        u32(static_cast<uint32_t>(s.size()));
        bytes(s.data(), s.size());
    }

    const std::vector<uint8_t>& data() const { return buf_; }

private:
    std::vector<uint8_t> buf_;
};

class BinReader {
public:
    BinReader(const uint8_t* data, size_t size) : data_(data), size_(size), pos_(0) {}

    uint8_t u8() {
        need(1);
        return data_[pos_++];
    }

    uint32_t u32() {
        need(4);
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= (static_cast<uint32_t>(data_[pos_++]) << (i * 8));
        return v;
    }

    uint64_t u64() {
        need(8);
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= (static_cast<uint64_t>(data_[pos_++]) << (i * 8));
        return v;
    }

    int64_t i64() { return static_cast<int64_t>(u64()); }

    double f64() {
        uint64_t bits = u64();
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }

    std::string str() {
        uint32_t len = u32();
        need(len);
        std::string s(reinterpret_cast<const char*>(data_ + pos_), len);
        pos_ += len;
        return s;
    }

    void read_bytes(void* dst, size_t n) {
        need(n);
        if (n > 0) std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
    }

private:
    void need(size_t n) {
        if (pos_ + n > size_) {
            throw LispError("remote: truncated binary RPC payload");
        }
    }

    const uint8_t* data_;
    size_t size_;
    size_t pos_;
};

void encode_val(BinWriter& w, const Val& v, int depth = 0) {
    if (depth > 512) {
        throw LispError("remote: maximum serialization nesting depth exceeded (cyclic structure?)");
    }
    if (v.is_nil()) {
        w.u8(TAG_NIL);
        return;
    }
    if (v.is_void()) {
        w.u8(TAG_VOID);
        return;
    }
    if (v.is_bool()) {
        w.u8(TAG_BOOL);
        w.u8(v.as_bool() ? 1 : 0);
        return;
    }
    if (v.is_int()) {
        w.u8(TAG_INT);
        w.i64(v.as_int());
        return;
    }
    if (v.is_float()) {
        w.u8(TAG_FLOAT);
        w.f64(v.as_float());
        return;
    }
    if (v.is_char()) {
        w.u8(TAG_CHAR);
        w.u8(static_cast<uint8_t>(v.as_char()));
        return;
    }
    if (v.is_symbol()) {
        w.u8(TAG_SYMBOL);
        w.str(v.as_symbol()->name());
        return;
    }
    if (v.is_string()) {
        w.u8(TAG_STRING);
        w.str(v.as_string()->value());
        return;
    }
    if (v.is_cons()) {
        // Walk iteratively to distinguish proper lists from dotted pairs (stack-safe on long lists!).
        std::vector<Val> elems;
        Val cur = v;
        while (cur.is_cons()) {
            elems.push_back(cur.as_cons()->car());
            cur = cur.as_cons()->cdr();
            if (elems.size() > 10000000u) {
                throw LispError("remote: list too large or circular during serialization");
            }
        }
        if (cur.is_nil()) {
            w.u8(TAG_LIST);
            w.u32(static_cast<uint32_t>(elems.size()));
            for (const auto& el : elems) encode_val(w, el, depth + 1);
        } else {
            w.u8(TAG_PAIR);
            w.u32(static_cast<uint32_t>(elems.size()));
            for (const auto& el : elems) encode_val(w, el, depth + 1);
            encode_val(w, cur, depth + 1);
        }
        return;
    }
    if (v.is_vector()) {
        const auto& elems = v.as_vector()->elems();
        w.u8(TAG_VECTOR);
        w.u32(static_cast<uint32_t>(elems.size()));
        for (const auto& el : elems) encode_val(w, el, depth + 1);
        return;
    }
    if (v.is_dict()) {
        const auto& mp = v.as_dict()->map();
        w.u8(TAG_DICT);
        w.u32(static_cast<uint32_t>(mp.size()));
        for (const auto& kv : mp) {
            w.str(kv.first);
            encode_val(w, kv.second, depth + 1);
        }
        return;
    }
    if (v.is_tensor()) {
        torch::Tensor t = v.as_tensor()->tensor().detach().to(torch::kCPU).contiguous();
        w.u8(TAG_TENSOR);
        w.u8(scalar_type_to_code(t.scalar_type()));
        w.u8(static_cast<uint8_t>(t.dim()));
        for (int64_t i = 0; i < t.dim(); ++i) {
            w.i64(t.size(i));
        }
        uint64_t nbytes = static_cast<uint64_t>(t.numel()) * static_cast<uint64_t>(t.element_size());
        w.u64(nbytes);
        if (nbytes > 0) {
            w.bytes(t.data_ptr(), static_cast<size_t>(nbytes));
        }
        return;
    }
    throw LispError("remote: cannot serialize value of type '" + v.type_name() + "'");
}

Val decode_val(BinReader& r) {
    uint8_t tag = r.u8();
    switch (tag) {
        case TAG_NIL: return Val::nil();
        case TAG_VOID: return Val::make_void();
        case TAG_BOOL: return Val::make_bool(r.u8() != 0);
        case TAG_INT: return Val::make_int(r.i64());
        case TAG_FLOAT: return Val::make_float(r.f64());
        case TAG_CHAR: return Val::make_char(static_cast<char>(r.u8()));
        case TAG_SYMBOL: return make_symbol(r.str());
        case TAG_STRING: return make_string(r.str());
        case TAG_LIST: {
            uint32_t n = r.u32();
            std::vector<Val> elems;
            elems.reserve(n);
            for (uint32_t i = 0; i < n; ++i) elems.push_back(decode_val(r));
            return vec_to_list(elems);
        }
        case TAG_PAIR: {
            uint32_t n = r.u32();
            std::vector<Val> elems;
            elems.reserve(n);
            for (uint32_t i = 0; i < n; ++i) elems.push_back(decode_val(r));
            Val tail = decode_val(r);
            for (auto it = elems.rbegin(); it != elems.rend(); ++it) {
                tail = make_cons(std::move(*it), std::move(tail));
            }
            return tail;
        }
        case TAG_VECTOR: {
            uint32_t n = r.u32();
            std::vector<Val> elems;
            elems.reserve(n);
            for (uint32_t i = 0; i < n; ++i) elems.push_back(decode_val(r));
            return make_vector(std::move(elems));
        }
        case TAG_DICT: {
            uint32_t n = r.u32();
            Val d = make_dict();
            auto* dm = d.as_dict();
            for (uint32_t i = 0; i < n; ++i) {
                std::string k = r.str();
                Val v = decode_val(r);
                dm->map()[k] = std::move(v);
            }
            return d;
        }
        case TAG_TENSOR: {
            torch::ScalarType st = code_to_scalar_type(r.u8());
            uint8_t ndim = r.u8();
            std::vector<int64_t> shape(ndim);
            for (uint8_t i = 0; i < ndim; ++i) shape[i] = r.i64();
            uint64_t nbytes = r.u64();
            torch::Tensor t = torch::empty(shape, torch::TensorOptions().dtype(st));
            uint64_t expected = static_cast<uint64_t>(t.numel()) * static_cast<uint64_t>(t.element_size());
            if (nbytes != expected) {
                throw LispError("remote: tensor byte size mismatch");
            }
            if (nbytes > 0) {
                r.read_bytes(t.data_ptr(), static_cast<size_t>(nbytes));
            }
            return make_tensor(std::move(t));
        }
        default:
            throw LispError("remote: unknown wire tag " + std::to_string(tag));
    }
}

// ---------------- Low-Level POSIX Framed I/O ----------------

bool write_exact(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = ::write(fd, p + sent, n - sent);
        if (r > 0) {
            sent += static_cast<size_t>(r);
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

bool read_exact(int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, p + got, n - got);
        if (r > 0) {
            got += static_cast<size_t>(r);
        } else if (r == 0) {
            return false;  // EOF
        } else if (errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

void write_frame(int fd, MsgType type, const std::vector<uint8_t>& payload) {
    BinWriter hdr;
    hdr.u32(kWireMagic);
    hdr.u8(static_cast<uint8_t>(type));
    hdr.u64(static_cast<uint64_t>(payload.size()));
    if (!write_exact(fd, hdr.data().data(), hdr.data().size())) {
        throw LispError("remote: failed writing RPC frame header (peer disconnected?)");
    }
    if (!payload.empty() && !write_exact(fd, payload.data(), payload.size())) {
        throw LispError("remote: failed writing RPC payload (peer disconnected?)");
    }
}

bool read_frame(int fd, MsgType& out_type, std::vector<uint8_t>& out_payload) {
    uint8_t hdr_bytes[13];
    if (!read_exact(fd, hdr_bytes, sizeof(hdr_bytes))) {
        return false;
    }
    BinReader hr(hdr_bytes, sizeof(hdr_bytes));
    uint32_t magic = hr.u32();
    if (magic != kWireMagic) {
        throw LispError("remote: invalid RPC frame magic (did remote print non-protocol bytes to stdout?)");
    }
    out_type = static_cast<MsgType>(hr.u8());
    uint64_t len = hr.u64();
    out_payload.resize(static_cast<size_t>(len));
    if (len > 0 && !read_exact(fd, out_payload.data(), static_cast<size_t>(len))) {
        throw LispError("remote: truncated RPC frame payload");
    }
    return true;
}

void set_cloexec(int fd) {
    if (fd >= 0) {
        int flags = ::fcntl(fd, F_GETFD);
        if (flags >= 0) ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
    }
}

std::string self_exe_path() {
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return "./litorch";
    buf[n] = '\0';
    return std::string(buf);
}

std::string sym_or_str(const Val& v, const char* ctx) {
    if (v.is_symbol()) return v.as_symbol()->name();
    if (v.is_string()) return v.as_string()->value();
    throw LispError(std::string(ctx) + ": expected symbol or string, got " + v.type_name());
}

// ---------------- Remote Connection Object ----------------

struct RemoteConn {
    int read_fd = -1;
    int write_fd = -1;
    pid_t child_pid = -1;
    bool is_socket = false;
    std::string label;

    bool alive() const { return read_fd >= 0 && write_fd >= 0; }

    void close_conn(bool graceful = true) {
        if (graceful && write_fd >= 0) {
            try {
                write_frame(write_fd, REQ_SHUTDOWN, {});
            } catch (...) {
            }
        }
        if (is_socket) {
            if (read_fd >= 0) ::close(read_fd);
            read_fd = -1;
            write_fd = -1;
        } else {
            if (write_fd >= 0) { ::close(write_fd); write_fd = -1; }
            if (read_fd >= 0) { ::close(read_fd); read_fd = -1; }
        }
        if (child_pid > 0) {
            int status = 0;
            // Give child a moment to exit cleanly on EOF/SHUTDOWN; otherwise wait.
            ::waitpid(child_pid, &status, 0);
            child_pid = -1;
        }
    }

    ~RemoteConn() {
        close_conn(true);
    }
};

Val wrap_conn(RemoteConn* conn) {
    return Val::adopt(new PointerObj(conn, "remote::Conn", [](void* p) {
        delete static_cast<RemoteConn*>(p);
    }));
}

RemoteConn* expect_conn(const char* ctx, const Val& v) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "remote::Conn" || !v.as_pointer()->ptr()) {
        throw LispError(std::string(ctx) + ": expected remote connection handle");
    }
    auto* c = static_cast<RemoteConn*>(v.as_pointer()->ptr());
    return c;
}

RemoteConn* spawn_subprocess(const std::vector<std::string>& argv_vec, const std::string& label) {
    int p_in[2] = {-1, -1};   // parent writes p_in[1] -> child reads p_in[0]
    int p_out[2] = {-1, -1};  // child writes p_out[1] -> parent reads p_out[0]
    if (::pipe(p_in) != 0 || ::pipe(p_out) != 0) {
        if (p_in[0] >= 0) ::close(p_in[0]);
        if (p_in[1] >= 0) ::close(p_in[1]);
        if (p_out[0] >= 0) ::close(p_out[0]);
        if (p_out[1] >= 0) ::close(p_out[1]);
        throw LispError("remote: pipe() failed");
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(p_in[0]); ::close(p_in[1]);
        ::close(p_out[0]); ::close(p_out[1]);
        throw LispError("remote: fork() failed");
    }

    if (pid == 0) {
        // Child process
        ::dup2(p_in[0], STDIN_FILENO);
        ::dup2(p_out[1], STDOUT_FILENO);
        ::close(p_in[0]); ::close(p_in[1]);
        ::close(p_out[0]); ::close(p_out[1]);

        std::vector<char*> c_argv;
        c_argv.reserve(argv_vec.size() + 1);
        for (const auto& s : argv_vec) {
            c_argv.push_back(const_cast<char*>(s.c_str()));
        }
        c_argv.push_back(nullptr);
        ::execvp(c_argv[0], c_argv.data());
        std::cerr << "remote: execvp failed for '" << c_argv[0] << "': " << std::strerror(errno) << "\n";
        ::_exit(127);
    }

    // Parent process
    ::close(p_in[0]);
    ::close(p_out[1]);
    set_cloexec(p_in[1]);
    set_cloexec(p_out[0]);

    auto* conn = new RemoteConn();
    conn->read_fd = p_out[0];
    conn->write_fd = p_in[1];
    conn->child_pid = pid;
    conn->is_socket = false;
    conn->label = label;
    return conn;
}

RemoteConn* tcp_connect(const std::string& host, int port) {
    struct addrinfo hints {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo* res = nullptr;
    std::string port_str = std::to_string(port);
    int rc = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
    if (rc != 0 || !res) {
        throw LispError("remote-connect: cannot resolve " + host + ":" + port_str + " (" + gai_strerror(rc) + ")");
    }

    int sock = -1;
    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        sock = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (sock < 0) continue;
        if (::connect(sock, ai->ai_addr, ai->ai_addrlen) == 0) {
            break;
        }
        ::close(sock);
        sock = -1;
    }
    ::freeaddrinfo(res);

    if (sock < 0) {
        throw LispError("remote-connect: failed to connect to " + host + ":" + port_str);
    }
    int one = 1;
    ::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    set_cloexec(sock);

    auto* conn = new RemoteConn();
    conn->read_fd = sock;
    conn->write_fd = sock;
    conn->child_pid = -1;
    conn->is_socket = true;
    conn->label = host + ":" + port_str;
    return conn;
}

// ---------------- Worker Request Loop ----------------

int serve_rpc_session_env(Rc<EnvObj> root_env, int read_fd, int write_fd) {
    std::signal(SIGPIPE, SIG_IGN);
    MsgType type;
    std::vector<uint8_t> payload;

    while (true) {
        try {
            if (!read_frame(read_fd, type, payload)) {
                break;  // Clean EOF
            }
        } catch (const std::exception& e) {
            std::cerr << "[remote-worker] protocol error: " << e.what() << "\n";
            return 1;
        }

        if (type == REQ_SHUTDOWN) {
            break;
        }

        try {
            BinReader r(payload.data(), payload.size());
            Val result = Val::make_void();

            switch (type) {
                case REQ_PING: {
                    result = make_symbol("pong");
                    break;
                }
                case REQ_EVAL_STR: {
                    std::string code = r.str();
                    result = eval_string(code, root_env, "<remote>");
                    break;
                }
                case REQ_EVAL_EXPR: {
                    Val expr = decode_val(r);
                    result = eval(std::move(expr), root_env);
                    break;
                }
                case REQ_SET_VAR: {
                    std::string name = r.str();
                    Val val = decode_val(r);
                    root_env->define(name, std::move(val));
                    result = Val::make_void();
                    break;
                }
                case REQ_GET_VAR: {
                    std::string name = r.str();
                    result = root_env->get(intern_symbol(name));
                    break;
                }
                case REQ_CALL_FN: {
                    std::string fn_name = r.str();
                    Val args_list = decode_val(r);
                    Val proc = root_env->get(intern_symbol(fn_name));
                    auto args_vec = list_to_vec(args_list, "remote-call");
                    result = apply_proc(proc, args_vec, root_env.get());
                    break;
                }
                default:
                    throw LispError("unknown RPC request type " + std::to_string(static_cast<int>(type)));
            }

            BinWriter w;
            encode_val(w, result);
            write_frame(write_fd, RESP_OK, w.data());
        } catch (const std::exception& e) {
            BinWriter w;
            w.str(e.what());
            try {
                write_frame(write_fd, RESP_ERR, w.data());
            } catch (...) {
                break;
            }
        }
    }
    return 0;
}

int run_tcp_server_env(Rc<EnvObj> root_env, const std::string& bind_spec, int max_clients) {
    std::signal(SIGPIPE, SIG_IGN);

    std::string host = "127.0.0.1";
    int port = 0;
    auto colon = bind_spec.rfind(':');
    if (colon == std::string::npos) {
        port = std::stoi(bind_spec);
    } else {
        host = bind_spec.substr(0, colon);
        if (host.empty()) host = "0.0.0.0";
        port = std::stoi(bind_spec.substr(colon + 1));
    }

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) throw LispError("remote-serve: socket() failed");
    int one = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    set_cloexec(srv);

    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (host == "0.0.0.0" || host == "*") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
            ::close(srv);
            throw LispError("remote-serve: invalid bind IP address '" + host + "'");
        }
    }

    if (::bind(srv, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::string err = std::strerror(errno);
        ::close(srv);
        throw LispError("remote-serve: bind(" + host + ":" + std::to_string(port) + ") failed: " + err);
    }
    if (::listen(srv, 16) != 0) {
        ::close(srv);
        throw LispError("remote-serve: listen() failed");
    }

    socklen_t alen = sizeof(addr);
    if (::getsockname(srv, reinterpret_cast<struct sockaddr*>(&addr), &alen) == 0) {
        port = ntohs(addr.sin_port);
    }

    std::cout << "[litorch-serve] Listening on " << host << ":" << port << "\n" << std::flush;

    int served = 0;
    while (max_clients <= 0 || served < max_clients) {
        struct sockaddr_in cli_addr {};
        socklen_t cli_len = sizeof(cli_addr);
        int cli = ::accept(srv, reinterpret_cast<struct sockaddr*>(&cli_addr), &cli_len);
        if (cli < 0) {
            if (errno == EINTR) continue;
            break;
        }
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        set_cloexec(cli);
        serve_rpc_session_env(root_env, cli, cli);
        ::close(cli);
        ++served;
    }

    ::close(srv);
    return 0;
}

}  // namespace

int run_remote_worker(Interpreter& interp, int read_fd, int write_fd) {
    set_cloexec(read_fd);
    set_cloexec(write_fd);
    return serve_rpc_session_env(interp.global_env(), read_fd, write_fd);
}

int run_remote_server(Interpreter& interp, const std::string& bind_spec, int max_clients) {
    return run_tcp_server_env(interp.global_env(), bind_spec, max_clients);
}

void register_remote(EnvObj* env) {
    std::signal(SIGPIPE, SIG_IGN);

    auto def = [&](const char* name, BuiltinFn fn) {
        env->define(name, make_builtin(name, std::move(fn)));
    };

    def("remote-spawn-local", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() > 2) {
            throw LispError("remote-spawn-local: expects ([exe-path] [extra-args-list])");
        }
        std::string exe = (args.size() >= 1 && args[0].is_string()) ? args[0].as_string()->value() : self_exe_path();
        std::vector<std::string> argv_vec = {exe};
        if (args.size() == 2 && !args[1].is_nil()) {
            for (const auto& el : list_to_vec(args[1], "remote-spawn-local")) {
                argv_vec.push_back(el.to_display());
            }
        }
        argv_vec.push_back("--worker");
        return wrap_conn(spawn_subprocess(argv_vec, "local:" + exe));
    });

    def("remote-spawn-ssh", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 3) {
            throw LispError("remote-spawn-ssh: expects (host [remote-cmd] [ssh-opts-list])");
        }
        std::string host = args[0].as_string()->value();
        std::string remote_cmd = (args.size() >= 2 && args[1].is_string()) ? args[1].as_string()->value() : "litorch";
        std::vector<std::string> argv_vec = {"ssh", "-T"};
        if (args.size() == 3 && !args[2].is_nil()) {
            for (const auto& el : list_to_vec(args[2], "remote-spawn-ssh")) {
                argv_vec.push_back(el.to_display());
            }
        }
        argv_vec.push_back(host);
        argv_vec.push_back(remote_cmd + " --worker");
        return wrap_conn(spawn_subprocess(argv_vec, "ssh:" + host));
    });

    def("remote-connect", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("remote-connect: expects (host port)");
        std::string host = args[0].as_string()->value();
        int port = static_cast<int>(args[1].as_int());
        return wrap_conn(tcp_connect(host, port));
    });

    def("remote-serve", [env](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        if (args.empty() || args.size() > 2) {
            throw LispError("remote-serve: expects (port-or-host:port [max-clients])");
        }
        std::string spec = args[0].is_int() ? std::to_string(args[0].as_int()) : args[0].as_string()->value();
        int max_cli = (args.size() == 2) ? static_cast<int>(args[1].as_int()) : 0;
        EnvObj* root = call_env ? call_env : env;
        while (root && root->parent()) root = root->parent();
        return Val::make_int(run_tcp_server_env(Rc<EnvObj>::borrow(root), spec, max_cli));
    });

    def("remote-alive?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("remote-alive?: expects 1 conn");
        auto* c = expect_conn("remote-alive?", args[0]);
        return Val::make_bool(c->alive());
    });

    def("remote-label", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("remote-label: expects 1 conn");
        return make_string(expect_conn("remote-label", args[0])->label);
    });

    def("remote-close!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("remote-close!: expects 1 conn");
        expect_conn("remote-close!", args[0])->close_conn(true);
        return Val::make_void();
    });

    def("remote-send-eval!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("remote-send-eval!: expects (conn expr-or-string)");
        auto* c = expect_conn("remote-send-eval!", args[0]);
        if (!c->alive()) throw LispError("remote-send-eval!: connection is closed");
        BinWriter w;
        if (args[1].is_string()) {
            w.str(args[1].as_string()->value());
            write_frame(c->write_fd, REQ_EVAL_STR, w.data());
        } else {
            encode_val(w, args[1]);
            write_frame(c->write_fd, REQ_EVAL_EXPR, w.data());
        }
        return Val::make_void();
    });

    def("remote-send-set!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3) throw LispError("remote-send-set!: expects (conn sym val)");
        auto* c = expect_conn("remote-send-set!", args[0]);
        if (!c->alive()) throw LispError("remote-send-set!: connection is closed");
        BinWriter w;
        w.str(sym_or_str(args[1], "remote-send-set!"));
        encode_val(w, args[2]);
        write_frame(c->write_fd, REQ_SET_VAR, w.data());
        return Val::make_void();
    });

    def("remote-send-get!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("remote-send-get!: expects (conn sym)");
        auto* c = expect_conn("remote-send-get!", args[0]);
        if (!c->alive()) throw LispError("remote-send-get!: connection is closed");
        BinWriter w;
        w.str(sym_or_str(args[1], "remote-send-get!"));
        write_frame(c->write_fd, REQ_GET_VAR, w.data());
        return Val::make_void();
    });

    def("remote-send-call!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3) throw LispError("remote-send-call!: expects (conn fn-sym args-list)");
        auto* c = expect_conn("remote-send-call!", args[0]);
        if (!c->alive()) throw LispError("remote-send-call!: connection is closed");
        BinWriter w;
        w.str(sym_or_str(args[1], "remote-send-call!"));
        encode_val(w, args[2]);
        write_frame(c->write_fd, REQ_CALL_FN, w.data());
        return Val::make_void();
    });

    def("remote-send-ping!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("remote-send-ping!: expects 1 conn");
        auto* c = expect_conn("remote-send-ping!", args[0]);
        if (!c->alive()) throw LispError("remote-send-ping!: connection is closed");
        write_frame(c->write_fd, REQ_PING, {});
        return Val::make_void();
    });

    def("remote-ready?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("remote-ready?: expects (conn [timeout-ms])");
        auto* c = expect_conn("remote-ready?", args[0]);
        if (!c->alive()) return Val::make_bool(false);
        int timeout_ms = (args.size() == 2) ? static_cast<int>(args[1].as_number()) : 0;
        struct pollfd pfd {};
        pfd.fd = c->read_fd;
        pfd.events = POLLIN;
        int rc = ::poll(&pfd, 1, timeout_ms);
        return Val::make_bool(rc > 0 && (pfd.revents & (POLLIN | POLLHUP | POLLERR)));
    });

    def("remote-recv!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("remote-recv!: expects 1 conn");
        auto* c = expect_conn("remote-recv!", args[0]);
        if (!c->alive()) throw LispError("remote-recv!: connection is closed");
        MsgType type;
        std::vector<uint8_t> payload;
        if (!read_frame(c->read_fd, type, payload)) {
            c->close_conn(false);
            throw LispError("remote-recv!: peer closed connection unexpectedly");
        }
        BinReader r(payload.data(), payload.size());
        if (type == RESP_OK) {
            return decode_val(r);
        }
        if (type == RESP_ERR) {
            std::string err = r.str();
            throw LispError("Remote error (" + c->label + "): " + err);
        }
        throw LispError("remote-recv!: unexpected response message type " + std::to_string(static_cast<int>(type)));
    });
}

}  // namespace litorch
