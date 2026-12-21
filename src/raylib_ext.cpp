// src/raylib_ext.cpp — raylib 5.5 Game Engine Native C++17 Extension for LiTorch
//
// Exposes raylib's 2D/3D rendering, cameras, input (keyboard/mouse/gamepad),
// sprites/textures, offscreen RenderTextures (FBOs), 3D models/procedural meshes,
// custom GLSL shaders, collision queries, audio, AND direct PyTorch Tensor interop:
//   - Tensor <-> Image (CPU, works headlessly without an OpenGL window)
//   - Tensor -> Texture2D (live GPU streaming every frame)
//   - RenderTexture2D / Screen -> Tensor (zero-friction RL / JEPA vision observations)
//   - Tensor -> 3D Heightmap Model
//   - Tensor -> Audio Sound (play PyTorch / lib/audio / lib/modular waveforms directly)
//
// Build:       `make raylib` -> `build/liblitorch_raylib.so`
// Install SDK: `./scripts/setup_raylib.sh`

#include "litorch_ffi.hpp"

#include <raylib.h>
#include <raymath.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace litorch_rl {

using namespace litorch;

namespace {

// ==================== Helpers: Parsing Lists, Strings, Colors, Keys ====================

std::string sym_or_str(const Val& v, const char* ctx) {
    if (v.is_symbol()) return v.as_symbol()->name();
    if (v.is_string()) return v.as_string()->value();
    throw LispError(std::string(ctx) + ": expected symbol or string");
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

Val make_list(const std::vector<Val>& items) {
    Val res = Val::nil();
    for (auto it = items.rbegin(); it != items.rend(); ++it) {
        res = make_cons(*it, res);
    }
    return res;
}

std::vector<double> to_num_vec(const Val& v, size_t expected, const char* ctx) {
    std::vector<double> out;
    if (v.is_tensor()) {
        torch::Tensor t = v.as_tensor()->tensor().detach().cpu().to(torch::kFloat64).contiguous();
        int64_t n = t.numel();
        if (expected > 0 && static_cast<size_t>(n) != expected) {
            throw LispError(std::string(ctx) + ": expected " + std::to_string(expected) +
                            " numbers, got tensor with " + std::to_string(n));
        }
        const double* p = t.data_ptr<double>();
        out.assign(p, p + n);
        return out;
    }
    Val cur = v;
    while (cur.is_cons()) {
        out.push_back(cur.as_cons()->car().as_number());
        cur = cur.as_cons()->cdr();
    }
    if (!cur.is_nil()) throw LispError(std::string(ctx) + ": expected proper list of numbers");
    if (expected > 0 && out.size() != expected) {
        throw LispError(std::string(ctx) + ": expected " + std::to_string(expected) +
                        " numbers, got " + std::to_string(out.size()));
    }
    return out;
}

Vector2 parse_vec2(const Val& v, const char* ctx) {
    auto n = to_num_vec(v, 2, ctx);
    return {static_cast<float>(n[0]), static_cast<float>(n[1])};
}

Vector3 parse_vec3(const Val& v, const char* ctx) {
    auto n = to_num_vec(v, 3, ctx);
    return {static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2])};
}

Rectangle parse_rect(const Val& v, const char* ctx) {
    auto n = to_num_vec(v, 4, ctx);
    return {static_cast<float>(n[0]), static_cast<float>(n[1]),
            static_cast<float>(n[2]), static_cast<float>(n[3])};
}

Val make_vec2_val(Vector2 v) {
    return make_list({Val::make_float(v.x), Val::make_float(v.y)});
}

Val make_vec3_val(Vector3 v) {
    return make_list({Val::make_float(v.x), Val::make_float(v.y), Val::make_float(v.z)});
}

uint8_t clamp_u8(double x) {
    if (x < 0.0) return 0;
    if (x > 255.0) return 255;
    return static_cast<uint8_t>(std::lround(x));
}

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

Color parse_color(const Val& v, Color fallback = WHITE) {
    if (v.is_nil() || (v.is_bool() && !v.as_bool())) return BLANK;
    if (v.is_cons()) {
        auto n = to_num_vec(v, 0, "parse_color");
        if (n.size() == 3) return {clamp_u8(n[0]), clamp_u8(n[1]), clamp_u8(n[2]), 255};
        if (n.size() >= 4) return {clamp_u8(n[0]), clamp_u8(n[1]), clamp_u8(n[2]), clamp_u8(n[3])};
        return fallback;
    }
    if (v.is_int()) {
        uint32_t hex = static_cast<uint32_t>(v.as_int());
        return GetColor(hex);
    }
    if (v.is_string() || v.is_symbol()) {
        std::string s = to_lower(v.is_string() ? v.as_string()->value() : v.as_symbol()->name());
        if (!s.empty() && s[0] == '#') {
            auto byte_at = [&](size_t i) -> uint8_t {
                int hi = hex_digit(s[i]), lo = hex_digit(s[i + 1]);
                if (hi < 0 || lo < 0) return 255;
                return static_cast<uint8_t>((hi << 4) | lo);
            };
            if (s.size() == 7) {
                return {byte_at(1), byte_at(3), byte_at(5), 255};
            }
            if (s.size() == 9) {
                return {byte_at(1), byte_at(3), byte_at(5), byte_at(7)};
            }
        }
        if (s == "white")      return WHITE;
        if (s == "raywhite")   return RAYWHITE;
        if (s == "black")      return BLACK;
        if (s == "blank" || s == "transparent") return BLANK;
        if (s == "lightgray" || s == "light-gray") return LIGHTGRAY;
        if (s == "gray" || s == "grey") return GRAY;
        if (s == "darkgray" || s == "dark-gray") return DARKGRAY;
        if (s == "yellow")     return YELLOW;
        if (s == "gold")       return GOLD;
        if (s == "orange")     return ORANGE;
        if (s == "pink")       return PINK;
        if (s == "red")        return RED;
        if (s == "maroon")     return MAROON;
        if (s == "green")      return GREEN;
        if (s == "lime")       return LIME;
        if (s == "darkgreen" || s == "dark-green") return DARKGREEN;
        if (s == "skyblue" || s == "sky-blue") return SKYBLUE;
        if (s == "blue")       return BLUE;
        if (s == "darkblue" || s == "dark-blue") return DARKBLUE;
        if (s == "purple")     return PURPLE;
        if (s == "violet")     return VIOLET;
        if (s == "darkpurple" || s == "dark-purple") return DARKPURPLE;
        if (s == "beige")      return BEIGE;
        if (s == "brown")      return BROWN;
        if (s == "darkbrown" || s == "dark-brown") return DARKBROWN;
        if (s == "magenta")    return MAGENTA;
        if (s == "cyan")       return {56, 189, 248, 255};
    }
    return fallback;
}

int parse_key(const Val& v, const char* ctx) {
    if (v.is_int()) return static_cast<int>(v.as_int());
    std::string s = to_lower(sym_or_str(v, ctx));
    if (s.size() == 1) {
        char c = s[0];
        if (c >= 'a' && c <= 'z') return KEY_A + (c - 'a');
        if (c >= '0' && c <= '9') return KEY_ZERO + (c - '0');
        if (c == '-') return KEY_MINUS;
        if (c == '=') return KEY_EQUAL;
        if (c == '[') return KEY_LEFT_BRACKET;
        if (c == ']') return KEY_RIGHT_BRACKET;
        if (c == ',') return KEY_COMMA;
        if (c == '.') return KEY_PERIOD;
        if (c == '/') return KEY_SLASH;
        if (c == ';') return KEY_SEMICOLON;
    }
    if (s == "space")      return KEY_SPACE;
    if (s == "enter" || s == "return") return KEY_ENTER;
    if (s == "escape" || s == "esc")   return KEY_ESCAPE;
    if (s == "tab")        return KEY_TAB;
    if (s == "backspace")  return KEY_BACKSPACE;
    if (s == "delete")     return KEY_DELETE;
    if (s == "up")         return KEY_UP;
    if (s == "down")       return KEY_DOWN;
    if (s == "left")       return KEY_LEFT;
    if (s == "right")      return KEY_RIGHT;
    if (s == "shift" || s == "lshift") return KEY_LEFT_SHIFT;
    if (s == "rshift")     return KEY_RIGHT_SHIFT;
    if (s == "ctrl" || s == "lctrl")   return KEY_LEFT_CONTROL;
    if (s == "rctrl")      return KEY_RIGHT_CONTROL;
    if (s == "alt" || s == "lalt")     return KEY_LEFT_ALT;
    if (s == "ralt")       return KEY_RIGHT_ALT;
    if (s == "page-up")    return KEY_PAGE_UP;
    if (s == "page-down")  return KEY_PAGE_DOWN;
    if (s == "home")       return KEY_HOME;
    if (s == "end")        return KEY_END;
    if (s == "f1")  return KEY_F1;
    if (s == "f2")  return KEY_F2;
    if (s == "f3")  return KEY_F3;
    if (s == "f4")  return KEY_F4;
    if (s == "f5")  return KEY_F5;
    if (s == "f6")  return KEY_F6;
    if (s == "f7")  return KEY_F7;
    if (s == "f8")  return KEY_F8;
    if (s == "f9")  return KEY_F9;
    if (s == "f10") return KEY_F10;
    if (s == "f11") return KEY_F11;
    if (s == "f12") return KEY_F12;
    if (s == "none" || s == "null") return KEY_NULL;
    throw LispError(std::string(ctx) + ": unknown key '" + s + "'");
}

int parse_mouse_button(const Val& v, const char* ctx) {
    if (v.is_int()) return static_cast<int>(v.as_int());
    std::string s = to_lower(sym_or_str(v, ctx));
    if (s == "left")    return MOUSE_BUTTON_LEFT;
    if (s == "right")   return MOUSE_BUTTON_RIGHT;
    if (s == "middle")  return MOUSE_BUTTON_MIDDLE;
    if (s == "side")    return MOUSE_BUTTON_SIDE;
    if (s == "extra")   return MOUSE_BUTTON_EXTRA;
    throw LispError(std::string(ctx) + ": unknown mouse button '" + s + "'");
}

int parse_config_flag(const Val& v, const char* ctx) {
    if (v.is_int()) return static_cast<int>(v.as_int());
    std::string s = to_lower(sym_or_str(v, ctx));
    if (s == "vsync")        return FLAG_VSYNC_HINT;
    if (s == "fullscreen")   return FLAG_FULLSCREEN_MODE;
    if (s == "resizable")    return FLAG_WINDOW_RESIZABLE;
    if (s == "undecorated")  return FLAG_WINDOW_UNDECORATED;
    if (s == "hidden")       return FLAG_WINDOW_HIDDEN;
    if (s == "minimized")    return FLAG_WINDOW_MINIMIZED;
    if (s == "maximized")    return FLAG_WINDOW_MAXIMIZED;
    if (s == "unfocused")    return FLAG_WINDOW_UNFOCUSED;
    if (s == "topmost")      return FLAG_WINDOW_TOPMOST;
    if (s == "always-run")   return FLAG_WINDOW_ALWAYS_RUN;
    if (s == "transparent")  return FLAG_WINDOW_TRANSPARENT;
    if (s == "highdpi")      return FLAG_WINDOW_HIGHDPI;
    if (s == "msaa" || s == "msaa4x") return FLAG_MSAA_4X_HINT;
    throw LispError(std::string(ctx) + ": unknown config flag '" + s + "'");
}

int parse_log_level(const Val& v, const char* ctx) {
    if (v.is_int()) return static_cast<int>(v.as_int());
    std::string s = to_lower(sym_or_str(v, ctx));
    if (s == "all")     return LOG_ALL;
    if (s == "trace")   return LOG_TRACE;
    if (s == "debug")   return LOG_DEBUG;
    if (s == "info")    return LOG_INFO;
    if (s == "warning") return LOG_WARNING;
    if (s == "error")   return LOG_ERROR;
    if (s == "fatal")   return LOG_FATAL;
    if (s == "none")    return LOG_NONE;
    throw LispError(std::string(ctx) + ": unknown trace log level '" + s + "'");
}

Camera2D parse_camera2d(const Val& v, const char* ctx) {
    // Accepts list: ((off-x off-y) (tgt-x tgt-y) rotation zoom)
    Val cur = v;
    std::vector<Val> elems;
    while (cur.is_cons()) {
        elems.push_back(cur.as_cons()->car());
        cur = cur.as_cons()->cdr();
    }
    if (elems.size() != 4) {
        throw LispError(std::string(ctx) + ": expected ((off-x off-y) (tgt-x tgt-y) rotation zoom)");
    }
    Camera2D cam{};
    cam.offset   = parse_vec2(elems[0], ctx);
    cam.target   = parse_vec2(elems[1], ctx);
    cam.rotation = static_cast<float>(elems[2].as_number());
    cam.zoom     = static_cast<float>(elems[3].as_number());
    return cam;
}

Camera3D parse_camera3d(const Val& v, const char* ctx) {
    // Accepts list: ((px py pz) (tx ty tz) (ux uy uz) fovy [projection])
    Val cur = v;
    std::vector<Val> elems;
    while (cur.is_cons()) {
        elems.push_back(cur.as_cons()->car());
        cur = cur.as_cons()->cdr();
    }
    if (elems.size() < 4 || elems.size() > 5) {
        throw LispError(std::string(ctx) + ": expected ((px py pz) (tx ty tz) (ux uy uz) fovy [proj])");
    }
    Camera3D cam{};
    cam.position = parse_vec3(elems[0], ctx);
    cam.target   = parse_vec3(elems[1], ctx);
    cam.up       = parse_vec3(elems[2], ctx);
    cam.fovy     = static_cast<float>(elems[3].as_number());
    cam.projection = CAMERA_PERSPECTIVE;
    if (elems.size() == 5) {
        std::string p = to_lower(sym_or_str(elems[4], ctx));
        if (p == "ortho" || p == "orthographic") cam.projection = CAMERA_ORTHOGRAPHIC;
    }
    return cam;
}

// ==================== Managed Resource Wrappers ====================

struct RlImageBox {
    Image img{};
    bool valid = false;
    explicit RlImageBox(Image i) : img(i), valid(i.data != nullptr) {}
    void unload() {
        if (valid && img.data) {
            UnloadImage(img);
            img.data = nullptr;
            valid = false;
        }
    }
    ~RlImageBox() { unload(); }
};

struct RlTextureBox {
    Texture2D tex{};
    bool valid = false;
    explicit RlTextureBox(Texture2D t) : tex(t), valid(t.id > 0) {}
    void unload() {
        if (valid && tex.id > 0) {
            if (IsWindowReady()) UnloadTexture(tex);
            tex.id = 0;
            valid = false;
        }
    }
    ~RlTextureBox() { unload(); }
};

struct RlRenderTextureBox {
    RenderTexture2D rt{};
    bool valid = false;
    explicit RlRenderTextureBox(RenderTexture2D r) : rt(r), valid(r.id > 0) {}
    void unload() {
        if (valid && rt.id > 0) {
            if (IsWindowReady()) UnloadRenderTexture(rt);
            rt.id = 0;
            valid = false;
        }
    }
    ~RlRenderTextureBox() { unload(); }
};

struct RlModelBox {
    Model model{};
    bool valid = false;
    explicit RlModelBox(Model m) : model(m), valid(m.meshCount > 0) {}
    void unload() {
        if (valid) {
            if (IsWindowReady()) UnloadModel(model);
            model.meshCount = 0;
            valid = false;
        }
    }
    ~RlModelBox() { unload(); }
};

struct RlShaderBox {
    Shader shader{};
    bool valid = false;
    explicit RlShaderBox(Shader s) : shader(s), valid(s.id > 0) {}
    void unload() {
        if (valid && shader.id > 0) {
            if (IsWindowReady()) UnloadShader(shader);
            shader.id = 0;
            valid = false;
        }
    }
    ~RlShaderBox() { unload(); }
};

struct RlSoundBox {
    Sound sound{};
    bool valid = false;
    explicit RlSoundBox(Sound s) : sound(s), valid(s.frameCount > 0) {}
    void unload() {
        if (valid) {
            if (IsAudioDeviceReady()) UnloadSound(sound);
            sound.frameCount = 0;
            valid = false;
        }
    }
    ~RlSoundBox() { unload(); }
};

struct RlMusicBox {
    Music music{};
    bool valid = false;
    explicit RlMusicBox(Music m) : music(m), valid(m.frameCount > 0) {}
    void unload() {
        if (valid) {
            if (IsAudioDeviceReady()) UnloadMusicStream(music);
            music.frameCount = 0;
            valid = false;
        }
    }
    ~RlMusicBox() { unload(); }
};

template <typename T>
Val wrap_box(T* box, const char* tag) {
    return Val::adopt(new PointerObj(box, tag, [](void* p) { delete static_cast<T*>(p); }));
}

template <typename T>
T* unwrap_box(const Val& v, const char* tag, const char* ctx) {
    if (!v.is_pointer()) throw LispError(std::string(ctx) + ": expected " + tag + " handle");
    auto* p = v.as_pointer();
    if (p->tag() != tag || !p->ptr()) {
        throw LispError(std::string(ctx) + ": invalid " + tag + " handle");
    }
    return static_cast<T*>(p->ptr());
}

// ==================== Tensor <-> Image / RGBA Conversion ====================

// Convert any [H,W], [H,W,1/3/4], or [1/3/4,H,W] tensor (uint8 or float [0,1]) into
// contiguous [H, W, 4] uint8 RGBA tensor on CPU.
torch::Tensor tensor_to_rgba_u8(const torch::Tensor& input, bool auto_scale, const char* ctx) {
    torch::Tensor t = input.detach().cpu();
    if (t.dim() == 2) {
        t = t.unsqueeze(2);  // [H, W, 1]
    } else if (t.dim() == 3) {
        // Detect CHW when dim0 is 1, 3, or 4 and dim2 is not
        if ((t.size(0) == 1 || t.size(0) == 3 || t.size(0) == 4) &&
            !(t.size(2) == 1 || t.size(2) == 3 || t.size(2) == 4)) {
            t = t.permute({1, 2, 0});
        }
    } else {
        throw LispError(std::string(ctx) + ": expected 2D or 3D tensor");
    }

    int64_t h = t.size(0);
    int64_t w = t.size(1);
    int64_t c = t.size(2);
    if (c != 1 && c != 3 && c != 4) {
        throw LispError(std::string(ctx) + ": expected 1, 3, or 4 channels, got " + std::to_string(c));
    }

    torch::Tensor u8;
    if (t.scalar_type() == torch::kUInt8) {
        u8 = t.contiguous();
    } else {
        torch::Tensor f = t.to(torch::kFloat32);
        if (auto_scale) {
            auto mn = f.min().item<float>();
            auto mx = f.max().item<float>();
            if (mx > mn + 1e-12f) {
                f = (f - mn) / (mx - mn);
            } else {
                f = torch::zeros_like(f);
            }
        }
        // If values look like [0, 1], scale to [0, 255]; otherwise clamp [0, 255]
        float maxv = f.numel() > 0 ? f.max().item<float>() : 0.0f;
        if (maxv <= 1.0001f) f = f * 255.0f;
        u8 = f.clamp(0.0f, 255.0f).to(torch::kUInt8).contiguous();
    }

    if (c == 4) return u8;
    if (c == 1) {
        torch::Tensor rgb = u8.repeat({1, 1, 3});
        torch::Tensor alpha = torch::full({h, w, 1}, 255, torch::kUInt8);
        return torch::cat({rgb, alpha}, 2).contiguous();
    }
    // c == 3
    torch::Tensor alpha = torch::full({h, w, 1}, 255, torch::kUInt8);
    return torch::cat({u8, alpha}, 2).contiguous();
}

Image rgba_tensor_to_rl_image(const torch::Tensor& rgba_u8) {
    int w = static_cast<int>(rgba_u8.size(1));
    int h = static_cast<int>(rgba_u8.size(0));
    size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4;
    void* buf = RL_MALLOC(nbytes);
    if (!buf) throw LispError("rl-tensor->image: out of memory");
    std::memcpy(buf, rgba_u8.data_ptr<uint8_t>(), nbytes);
    Image img{};
    img.data = buf;
    img.width = w;
    img.height = h;
    img.mipmaps = 1;
    img.format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8;
    return img;
}

torch::Tensor rl_image_to_tensor(const Image& src) {
    if (!src.data || src.width <= 0 || src.height <= 0) {
        throw LispError("rl-image->tensor: invalid/empty image");
    }
    Image copy = ImageCopy(src);
    if (copy.format != PIXELFORMAT_UNCOMPRESSED_R8G8B8A8) {
        ImageFormat(&copy, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);
    }
    torch::Tensor out = torch::empty({copy.height, copy.width, 4}, torch::kUInt8);
    size_t nbytes = static_cast<size_t>(copy.width) * static_cast<size_t>(copy.height) * 4;
    std::memcpy(out.data_ptr<uint8_t>(), copy.data, nbytes);
    UnloadImage(copy);
    return out;
}

}  // namespace

}  // namespace litorch_rl

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    using namespace litorch;
    using namespace litorch_rl;

    auto def = [&](const char* name, BuiltinFn fn) {
        litorch::ffi::register_raw(env, name, std::move(fn));
    };

    // ==================== 1. Core Window, Timing & Config ====================

    def("rl-set-trace-log-level!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        SetTraceLogLevel(parse_log_level(args.at(0), "rl-set-trace-log-level!"));
        return Val::make_void();
    });

    def("rl-set-config-flags!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unsigned int flags = 0;
        for (const auto& a : args) {
            if (a.is_cons()) {
                Val cur = a;
                while (cur.is_cons()) {
                    flags |= static_cast<unsigned int>(parse_config_flag(cur.as_cons()->car(), "rl-set-config-flags!"));
                    cur = cur.as_cons()->cdr();
                }
            } else {
                flags |= static_cast<unsigned int>(parse_config_flag(a, "rl-set-config-flags!"));
            }
        }
        SetConfigFlags(flags);
        return Val::make_void();
    });

    def("rl-init-window!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        int w = static_cast<int>(args.at(0).as_number());
        int h = static_cast<int>(args.at(1).as_number());
        std::string title = (args.size() >= 3) ? args[2].as_string()->value() : "LiTorch raylib";
        InitWindow(w, h, title.c_str());
        return Val::make_bool(IsWindowReady());
    });

    def("rl-close-window!", [](const std::vector<Val>&, EnvObj*) -> Val {
        if (IsWindowReady()) CloseWindow();
        return Val::make_void();
    });

    def("rl-window-ready?", [](const std::vector<Val>&, EnvObj*) -> Val {
        return Val::make_bool(IsWindowReady());
    });

    def("rl-window-should-close?", [](const std::vector<Val>&, EnvObj*) -> Val {
        return Val::make_bool(WindowShouldClose());
    });

    def("rl-set-window-title!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        SetWindowTitle(args.at(0).as_string()->value().c_str());
        return Val::make_void();
    });

    def("rl-set-window-size!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        SetWindowSize(static_cast<int>(args.at(0).as_number()),
                      static_cast<int>(args.at(1).as_number()));
        return Val::make_void();
    });

    def("rl-toggle-fullscreen!", [](const std::vector<Val>&, EnvObj*) -> Val {
        ToggleFullscreen();
        return Val::make_void();
    });

    def("rl-screen-width", [](const std::vector<Val>&, EnvObj*) -> Val {
        return Val::make_int(GetScreenWidth());
    });

    def("rl-screen-height", [](const std::vector<Val>&, EnvObj*) -> Val {
        return Val::make_int(GetScreenHeight());
    });

    def("rl-set-target-fps!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        SetTargetFPS(static_cast<int>(args.at(0).as_number()));
        return Val::make_void();
    });

    def("rl-fps", [](const std::vector<Val>&, EnvObj*) -> Val {
        return Val::make_int(GetFPS());
    });

    def("rl-frame-time", [](const std::vector<Val>&, EnvObj*) -> Val {
        return Val::make_float(GetFrameTime());
    });

    def("rl-time", [](const std::vector<Val>&, EnvObj*) -> Val {
        return Val::make_float(GetTime());
    });

    def("rl-take-screenshot!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        TakeScreenshot(args.at(0).as_string()->value().c_str());
        return Val::make_void();
    });

    def("rl-begin-drawing!", [](const std::vector<Val>&, EnvObj*) -> Val {
        BeginDrawing();
        return Val::make_void();
    });

    def("rl-end-drawing!", [](const std::vector<Val>&, EnvObj*) -> Val {
        EndDrawing();
        return Val::make_void();
    });

    def("rl-clear-background!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Color c = (args.size() >= 1) ? parse_color(args[0], BLACK) : BLACK;
        ClearBackground(c);
        return Val::make_void();
    });

    def("rl-begin-blend-mode!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::string s = to_lower(sym_or_str(args.at(0), "rl-begin-blend-mode!"));
        int m = BLEND_ALPHA;
        if (s == "additive")      m = BLEND_ADDITIVE;
        else if (s == "multiplied") m = BLEND_MULTIPLIED;
        else if (s == "add-colors") m = BLEND_ADD_COLORS;
        else if (s == "subtract")   m = BLEND_SUBTRACT_COLORS;
        BeginBlendMode(m);
        return Val::make_void();
    });

    def("rl-end-blend-mode!", [](const std::vector<Val>&, EnvObj*) -> Val {
        EndBlendMode();
        return Val::make_void();
    });

    def("rl-begin-scissor-mode!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        BeginScissorMode(static_cast<int>(args.at(0).as_number()),
                         static_cast<int>(args.at(1).as_number()),
                         static_cast<int>(args.at(2).as_number()),
                         static_cast<int>(args.at(3).as_number()));
        return Val::make_void();
    });

    def("rl-end-scissor-mode!", [](const std::vector<Val>&, EnvObj*) -> Val {
        EndScissorMode();
        return Val::make_void();
    });

    // ==================== 2. Color Utilities ====================

    def("rl-color-alpha", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Color c = ColorAlpha(parse_color(args.at(0)), static_cast<float>(args.at(1).as_number()));
        return make_list({Val::make_int(c.r), Val::make_int(c.g), Val::make_int(c.b), Val::make_int(c.a)});
    });

    def("rl-color-from-hsv", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Color c = ColorFromHSV(static_cast<float>(args.at(0).as_number()),
                               static_cast<float>(args.at(1).as_number()),
                               static_cast<float>(args.at(2).as_number()));
        return make_list({Val::make_int(c.r), Val::make_int(c.g), Val::make_int(c.b), Val::make_int(c.a)});
    });

    // ==================== 3. Input (Keyboard, Mouse, Gamepad) ====================

    def("rl-key-down?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(IsKeyDown(parse_key(args.at(0), "rl-key-down?")));
    });
    def("rl-key-pressed?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(IsKeyPressed(parse_key(args.at(0), "rl-key-pressed?")));
    });
    def("rl-key-released?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(IsKeyReleased(parse_key(args.at(0), "rl-key-released?")));
    });
    def("rl-key-up?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(IsKeyUp(parse_key(args.at(0), "rl-key-up?")));
    });
    def("rl-key-pressed-code", [](const std::vector<Val>&, EnvObj*) -> Val {
        return Val::make_int(GetKeyPressed());
    });
    def("rl-char-pressed", [](const std::vector<Val>&, EnvObj*) -> Val {
        return Val::make_int(GetCharPressed());
    });
    def("rl-set-exit-key!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        SetExitKey(parse_key(args.at(0), "rl-set-exit-key!"));
        return Val::make_void();
    });

    def("rl-mouse-pos", [](const std::vector<Val>&, EnvObj*) -> Val {
        return make_vec2_val(GetMousePosition());
    });
    def("rl-mouse-delta", [](const std::vector<Val>&, EnvObj*) -> Val {
        return make_vec2_val(GetMouseDelta());
    });
    def("rl-mouse-wheel", [](const std::vector<Val>&, EnvObj*) -> Val {
        return Val::make_float(GetMouseWheelMove());
    });
    def("rl-mouse-down?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(IsMouseButtonDown(parse_mouse_button(args.at(0), "rl-mouse-down?")));
    });
    def("rl-mouse-pressed?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(IsMouseButtonPressed(parse_mouse_button(args.at(0), "rl-mouse-pressed?")));
    });
    def("rl-mouse-released?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(IsMouseButtonReleased(parse_mouse_button(args.at(0), "rl-mouse-released?")));
    });
    def("rl-show-cursor!", [](const std::vector<Val>&, EnvObj*) -> Val { ShowCursor(); return Val::make_void(); });
    def("rl-hide-cursor!", [](const std::vector<Val>&, EnvObj*) -> Val { HideCursor(); return Val::make_void(); });
    def("rl-disable-cursor!", [](const std::vector<Val>&, EnvObj*) -> Val { DisableCursor(); return Val::make_void(); });
    def("rl-enable-cursor!", [](const std::vector<Val>&, EnvObj*) -> Val { EnableCursor(); return Val::make_void(); });

    def("rl-gamepad-available?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(IsGamepadAvailable(static_cast<int>(args.at(0).as_number())));
    });
    def("rl-gamepad-name", [](const std::vector<Val>& args, EnvObj*) -> Val {
        const char* nm = GetGamepadName(static_cast<int>(args.at(0).as_number()));
        return make_string(nm ? nm : "");
    });
    def("rl-gamepad-button-down?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(IsGamepadButtonDown(static_cast<int>(args.at(0).as_number()),
                                                  static_cast<int>(args.at(1).as_number())));
    });
    def("rl-gamepad-button-pressed?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(IsGamepadButtonPressed(static_cast<int>(args.at(0).as_number()),
                                                     static_cast<int>(args.at(1).as_number())));
    });
    def("rl-gamepad-axis", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_float(GetGamepadAxisMovement(static_cast<int>(args.at(0).as_number()),
                                                      static_cast<int>(args.at(1).as_number())));
    });

    // ==================== 4. 2D Shapes, Text & Collision ====================

    def("rl-draw-pixel!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawPixel(static_cast<int>(args.at(0).as_number()),
                  static_cast<int>(args.at(1).as_number()),
                  parse_color(args.at(2)));
        return Val::make_void();
    });

    def("rl-draw-line!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawLine(static_cast<int>(args.at(0).as_number()),
                 static_cast<int>(args.at(1).as_number()),
                 static_cast<int>(args.at(2).as_number()),
                 static_cast<int>(args.at(3).as_number()),
                 parse_color(args.at(4)));
        return Val::make_void();
    });

    def("rl-draw-line-ex!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawLineEx({static_cast<float>(args.at(0).as_number()), static_cast<float>(args.at(1).as_number())},
                   {static_cast<float>(args.at(2).as_number()), static_cast<float>(args.at(3).as_number())},
                   static_cast<float>(args.at(4).as_number()),
                   parse_color(args.at(5)));
        return Val::make_void();
    });

    def("rl-draw-bezier!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawLineBezier({static_cast<float>(args.at(0).as_number()), static_cast<float>(args.at(1).as_number())},
                       {static_cast<float>(args.at(2).as_number()), static_cast<float>(args.at(3).as_number())},
                       static_cast<float>(args.at(4).as_number()),
                       parse_color(args.at(5)));
        return Val::make_void();
    });

    def("rl-draw-circle!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawCircleV({static_cast<float>(args.at(0).as_number()), static_cast<float>(args.at(1).as_number())},
                    static_cast<float>(args.at(2).as_number()),
                    parse_color(args.at(3)));
        return Val::make_void();
    });

    def("rl-draw-circle-lines!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawCircleLinesV({static_cast<float>(args.at(0).as_number()), static_cast<float>(args.at(1).as_number())},
                         static_cast<float>(args.at(2).as_number()),
                         parse_color(args.at(3)));
        return Val::make_void();
    });

    def("rl-draw-circle-gradient!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawCircleGradient(static_cast<int>(args.at(0).as_number()),
                           static_cast<int>(args.at(1).as_number()),
                           static_cast<float>(args.at(2).as_number()),
                           parse_color(args.at(3)),
                           parse_color(args.at(4)));
        return Val::make_void();
    });

    def("rl-draw-ring!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawRing({static_cast<float>(args.at(0).as_number()), static_cast<float>(args.at(1).as_number())},
                 static_cast<float>(args.at(2).as_number()),
                 static_cast<float>(args.at(3).as_number()),
                 static_cast<float>(args.at(4).as_number()),
                 static_cast<float>(args.at(5).as_number()),
                 static_cast<int>(args.at(6).as_number()),
                 parse_color(args.at(7)));
        return Val::make_void();
    });

    def("rl-draw-ellipse!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawEllipse(static_cast<int>(args.at(0).as_number()),
                    static_cast<int>(args.at(1).as_number()),
                    static_cast<float>(args.at(2).as_number()),
                    static_cast<float>(args.at(3).as_number()),
                    parse_color(args.at(4)));
        return Val::make_void();
    });

    def("rl-draw-rect!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawRectangle(static_cast<int>(args.at(0).as_number()),
                      static_cast<int>(args.at(1).as_number()),
                      static_cast<int>(args.at(2).as_number()),
                      static_cast<int>(args.at(3).as_number()),
                      parse_color(args.at(4)));
        return Val::make_void();
    });

    def("rl-draw-rect-lines!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() >= 6) {
            DrawRectangleLinesEx(
                {static_cast<float>(args[0].as_number()), static_cast<float>(args[1].as_number()),
                 static_cast<float>(args[2].as_number()), static_cast<float>(args[3].as_number())},
                static_cast<float>(args[4].as_number()),
                parse_color(args[5]));
        } else {
            DrawRectangleLines(static_cast<int>(args.at(0).as_number()),
                               static_cast<int>(args.at(1).as_number()),
                               static_cast<int>(args.at(2).as_number()),
                               static_cast<int>(args.at(3).as_number()),
                               parse_color(args.at(4)));
        }
        return Val::make_void();
    });

    def("rl-draw-rect-pro!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Rectangle r{static_cast<float>(args.at(0).as_number()), static_cast<float>(args.at(1).as_number()),
                    static_cast<float>(args.at(2).as_number()), static_cast<float>(args.at(3).as_number())};
        Vector2 origin = parse_vec2(args.at(4), "rl-draw-rect-pro!");
        float rot = static_cast<float>(args.at(5).as_number());
        DrawRectanglePro(r, origin, rot, parse_color(args.at(6)));
        return Val::make_void();
    });

    def("rl-draw-rect-rounded!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Rectangle r{static_cast<float>(args.at(0).as_number()), static_cast<float>(args.at(1).as_number()),
                    static_cast<float>(args.at(2).as_number()), static_cast<float>(args.at(3).as_number())};
        DrawRectangleRounded(r,
                             static_cast<float>(args.at(4).as_number()),
                             static_cast<int>(args.at(5).as_number()),
                             parse_color(args.at(6)));
        return Val::make_void();
    });

    def("rl-draw-rect-gradient-v!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawRectangleGradientV(static_cast<int>(args.at(0).as_number()),
                               static_cast<int>(args.at(1).as_number()),
                               static_cast<int>(args.at(2).as_number()),
                               static_cast<int>(args.at(3).as_number()),
                               parse_color(args.at(4)),
                               parse_color(args.at(5)));
        return Val::make_void();
    });

    def("rl-draw-triangle!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawTriangle(parse_vec2(args.at(0), "rl-draw-triangle!"),
                     parse_vec2(args.at(1), "rl-draw-triangle!"),
                     parse_vec2(args.at(2), "rl-draw-triangle!"),
                     parse_color(args.at(3)));
        return Val::make_void();
    });

    def("rl-draw-poly!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawPoly({static_cast<float>(args.at(0).as_number()), static_cast<float>(args.at(1).as_number())},
                 static_cast<int>(args.at(2).as_number()),
                 static_cast<float>(args.at(3).as_number()),
                 static_cast<float>(args.at(4).as_number()),
                 parse_color(args.at(5)));
        return Val::make_void();
    });

    def("rl-draw-text!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::string txt = args.at(0).as_string()->value();
        int x = static_cast<int>(args.at(1).as_number());
        int y = static_cast<int>(args.at(2).as_number());
        int sz = static_cast<int>(args.at(3).as_number());
        Color c = (args.size() >= 5) ? parse_color(args[4], RAYWHITE) : RAYWHITE;
        DrawText(txt.c_str(), x, y, sz, c);
        return Val::make_void();
    });

    def("rl-measure-text", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(MeasureText(args.at(0).as_string()->value().c_str(),
                                         static_cast<int>(args.at(1).as_number())));
    });

    def("rl-draw-fps!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawFPS(static_cast<int>(args.at(0).as_number()),
                static_cast<int>(args.at(1).as_number()));
        return Val::make_void();
    });

    // 2D Collisions
    def("rl-collide-recs?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(CheckCollisionRecs(parse_rect(args.at(0), "rl-collide-recs?"),
                                                 parse_rect(args.at(1), "rl-collide-recs?")));
    });
    def("rl-collide-circles?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(CheckCollisionCircles(
            parse_vec2(args.at(0), "rl-collide-circles?"), static_cast<float>(args.at(1).as_number()),
            parse_vec2(args.at(2), "rl-collide-circles?"), static_cast<float>(args.at(3).as_number())));
    });
    def("rl-collide-circle-rec?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(CheckCollisionCircleRec(
            parse_vec2(args.at(0), "rl-collide-circle-rec?"),
            static_cast<float>(args.at(1).as_number()),
            parse_rect(args.at(2), "rl-collide-circle-rec?")));
    });
    def("rl-collide-point-rec?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(CheckCollisionPointRec(
            parse_vec2(args.at(0), "rl-collide-point-rec?"),
            parse_rect(args.at(1), "rl-collide-point-rec?")));
    });
    def("rl-collide-point-circle?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(CheckCollisionPointCircle(
            parse_vec2(args.at(0), "rl-collide-point-circle?"),
            parse_vec2(args.at(1), "rl-collide-point-circle?"),
            static_cast<float>(args.at(2).as_number())));
    });

    // ==================== 5. Cameras (2D & 3D) & 3D Primitives ====================

    def("rl-begin-mode-2d!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        BeginMode2D(parse_camera2d(args.at(0), "rl-begin-mode-2d!"));
        return Val::make_void();
    });
    def("rl-end-mode-2d!", [](const std::vector<Val>&, EnvObj*) -> Val {
        EndMode2D();
        return Val::make_void();
    });
    def("rl-screen->world-2d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return make_vec2_val(GetScreenToWorld2D(parse_vec2(args.at(0), "rl-screen->world-2d"),
                                                parse_camera2d(args.at(1), "rl-screen->world-2d")));
    });
    def("rl-world->screen-2d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return make_vec2_val(GetWorldToScreen2D(parse_vec2(args.at(0), "rl-world->screen-2d"),
                                                parse_camera2d(args.at(1), "rl-world->screen-2d")));
    });

    def("rl-begin-mode-3d!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        BeginMode3D(parse_camera3d(args.at(0), "rl-begin-mode-3d!"));
        return Val::make_void();
    });
    def("rl-end-mode-3d!", [](const std::vector<Val>&, EnvObj*) -> Val {
        EndMode3D();
        return Val::make_void();
    });
    def("rl-world->screen-3d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return make_vec2_val(GetWorldToScreen(parse_vec3(args.at(0), "rl-world->screen-3d"),
                                              parse_camera3d(args.at(1), "rl-world->screen-3d")));
    });
    def("rl-mouse-ray", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Ray r = GetScreenToWorldRay(parse_vec2(args.at(0), "rl-mouse-ray"),
                                    parse_camera3d(args.at(1), "rl-mouse-ray"));
        return make_list({make_vec3_val(r.position), make_vec3_val(r.direction)});
    });

    // 3D Primitives
    def("rl-draw-grid!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawGrid(static_cast<int>(args.at(0).as_number()),
                 static_cast<float>(args.at(1).as_number()));
        return Val::make_void();
    });
    def("rl-draw-line-3d!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawLine3D(parse_vec3(args.at(0), "rl-draw-line-3d!"),
                   parse_vec3(args.at(1), "rl-draw-line-3d!"),
                   parse_color(args.at(2)));
        return Val::make_void();
    });
    def("rl-draw-cube!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawCubeV(parse_vec3(args.at(0), "rl-draw-cube!"),
                  parse_vec3(args.at(1), "rl-draw-cube!"),
                  parse_color(args.at(2)));
        return Val::make_void();
    });
    def("rl-draw-cube-wires!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawCubeWiresV(parse_vec3(args.at(0), "rl-draw-cube-wires!"),
                       parse_vec3(args.at(1), "rl-draw-cube-wires!"),
                       parse_color(args.at(2)));
        return Val::make_void();
    });
    def("rl-draw-sphere!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawSphere(parse_vec3(args.at(0), "rl-draw-sphere!"),
                   static_cast<float>(args.at(1).as_number()),
                   parse_color(args.at(2)));
        return Val::make_void();
    });
    def("rl-draw-sphere-wires!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        int rings = (args.size() >= 4) ? static_cast<int>(args[2].as_number()) : 12;
        int slices = (args.size() >= 5) ? static_cast<int>(args[3].as_number()) : 12;
        Color c = (args.size() >= 5) ? parse_color(args[4]) : parse_color(args.at(2));
        DrawSphereWires(parse_vec3(args.at(0), "rl-draw-sphere-wires!"),
                        static_cast<float>(args.at(1).as_number()),
                        rings, slices, c);
        return Val::make_void();
    });
    def("rl-draw-cylinder!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawCylinder(parse_vec3(args.at(0), "rl-draw-cylinder!"),
                     static_cast<float>(args.at(1).as_number()),
                     static_cast<float>(args.at(2).as_number()),
                     static_cast<float>(args.at(3).as_number()),
                     static_cast<int>(args.at(4).as_number()),
                     parse_color(args.at(5)));
        return Val::make_void();
    });
    def("rl-draw-plane!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawPlane(parse_vec3(args.at(0), "rl-draw-plane!"),
                  parse_vec2(args.at(1), "rl-draw-plane!"),
                  parse_color(args.at(2)));
        return Val::make_void();
    });
    def("rl-draw-capsule!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        DrawCapsule(parse_vec3(args.at(0), "rl-draw-capsule!"),
                    parse_vec3(args.at(1), "rl-draw-capsule!"),
                    static_cast<float>(args.at(2).as_number()),
                    static_cast<int>(args.at(3).as_number()),
                    static_cast<int>(args.at(4).as_number()),
                    parse_color(args.at(5)));
        return Val::make_void();
    });

    // 3D Ray collision picking
    def("rl-ray-hit-sphere", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Ray r{parse_vec3(args.at(0), "rl-ray-hit-sphere"), parse_vec3(args.at(1), "rl-ray-hit-sphere")};
        RayCollision col = GetRayCollisionSphere(r, parse_vec3(args.at(2), "rl-ray-hit-sphere"),
                                                 static_cast<float>(args.at(3).as_number()));
        return make_list({Val::make_bool(col.hit), Val::make_float(col.distance),
                          make_vec3_val(col.point), make_vec3_val(col.normal)});
    });
    def("rl-ray-hit-box", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Ray r{parse_vec3(args.at(0), "rl-ray-hit-box"), parse_vec3(args.at(1), "rl-ray-hit-box")};
        BoundingBox b{parse_vec3(args.at(2), "rl-ray-hit-box"), parse_vec3(args.at(3), "rl-ray-hit-box")};
        RayCollision col = GetRayCollisionBox(r, b);
        return make_list({Val::make_bool(col.hit), Val::make_float(col.distance),
                          make_vec3_val(col.point), make_vec3_val(col.normal)});
    });

    // ==================== 6. CPU Images & PyTorch Tensor Interop (Headless-Safe!) ====================

    def("rl-image-load", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Image img = LoadImage(args.at(0).as_string()->value().c_str());
        if (!img.data) throw LispError("rl-image-load: failed to load " + args.at(0).as_string()->value());
        return wrap_box(new RlImageBox(img), "rlImage");
    });

    def("rl-image-gen-color", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Image img = GenImageColor(static_cast<int>(args.at(0).as_number()),
                                  static_cast<int>(args.at(1).as_number()),
                                  parse_color(args.at(2)));
        return wrap_box(new RlImageBox(img), "rlImage");
    });

    def("rl-image-gen-gradient-linear", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Image img = GenImageGradientLinear(static_cast<int>(args.at(0).as_number()),
                                           static_cast<int>(args.at(1).as_number()),
                                           static_cast<int>(args.at(2).as_number()),
                                           parse_color(args.at(3)),
                                           parse_color(args.at(4)));
        return wrap_box(new RlImageBox(img), "rlImage");
    });

    def("rl-image-gen-checked", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Image img = GenImageChecked(static_cast<int>(args.at(0).as_number()),
                                    static_cast<int>(args.at(1).as_number()),
                                    static_cast<int>(args.at(2).as_number()),
                                    static_cast<int>(args.at(3).as_number()),
                                    parse_color(args.at(4)),
                                    parse_color(args.at(5)));
        return wrap_box(new RlImageBox(img), "rlImage");
    });

    def("rl-image-gen-perlin", [](const std::vector<Val>& args, EnvObj*) -> Val {
        int ox = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : 0;
        int oy = (args.size() >= 4) ? static_cast<int>(args[3].as_number()) : 0;
        float sc = (args.size() >= 5) ? static_cast<float>(args[4].as_number()) : 4.0f;
        Image img = GenImagePerlinNoise(static_cast<int>(args.at(0).as_number()),
                                        static_cast<int>(args.at(1).as_number()), ox, oy, sc);
        return wrap_box(new RlImageBox(img), "rlImage");
    });

    def("rl-image-gen-cellular", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Image img = GenImageCellular(static_cast<int>(args.at(0).as_number()),
                                     static_cast<int>(args.at(1).as_number()),
                                     static_cast<int>(args.at(2).as_number()));
        return wrap_box(new RlImageBox(img), "rlImage");
    });

    def("rl-image-size", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlImageBox>(args.at(0), "rlImage", "rl-image-size");
        return make_list({Val::make_int(b->img.width), Val::make_int(b->img.height)});
    });

    def("rl-image-copy", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlImageBox>(args.at(0), "rlImage", "rl-image-copy");
        return wrap_box(new RlImageBox(ImageCopy(b->img)), "rlImage");
    });

    def("rl-image-resize!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlImageBox>(args.at(0), "rlImage", "rl-image-resize!");
        bool nn = (args.size() >= 4) && !args[3].is_truthy();
        if (nn) {
            ImageResizeNN(&b->img, static_cast<int>(args.at(1).as_number()),
                          static_cast<int>(args.at(2).as_number()));
        } else {
            ImageResize(&b->img, static_cast<int>(args.at(1).as_number()),
                        static_cast<int>(args.at(2).as_number()));
        }
        return Val::make_void();
    });

    def("rl-image-crop!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlImageBox>(args.at(0), "rlImage", "rl-image-crop!");
        ImageCrop(&b->img, parse_rect(args.at(1), "rl-image-crop!"));
        return Val::make_void();
    });

    def("rl-image-flip-h!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlImageBox>(args.at(0), "rlImage", "rl-image-flip-h!");
        ImageFlipHorizontal(&b->img);
        return Val::make_void();
    });

    def("rl-image-flip-v!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlImageBox>(args.at(0), "rlImage", "rl-image-flip-v!");
        ImageFlipVertical(&b->img);
        return Val::make_void();
    });

    def("rl-image-rotate!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlImageBox>(args.at(0), "rlImage", "rl-image-rotate!");
        ImageRotate(&b->img, static_cast<int>(args.at(1).as_number()));
        return Val::make_void();
    });

    def("rl-image-export!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlImageBox>(args.at(0), "rlImage", "rl-image-export!");
        return Val::make_bool(ExportImage(b->img, args.at(1).as_string()->value().c_str()));
    });

    def("rl-image-unload!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlImageBox>(args.at(0), "rlImage", "rl-image-unload!");
        b->unload();
        return Val::make_void();
    });

    def("rl-image->tensor", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlImageBox>(args.at(0), "rlImage", "rl-image->tensor");
        return make_tensor(rl_image_to_tensor(b->img));
    });

    def("rl-tensor->image", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.at(0).is_tensor()) throw LispError("rl-tensor->image: expected tensor");
        bool auto_scale = (args.size() >= 2) ? args[1].is_truthy() : false;
        torch::Tensor rgba = tensor_to_rgba_u8(args[0].as_tensor()->tensor(), auto_scale, "rl-tensor->image");
        return wrap_box(new RlImageBox(rgba_tensor_to_rl_image(rgba)), "rlImage");
    });

    // ==================== 7. GPU Textures & Live Tensor Streaming ====================

    def("rl-texture-load", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Texture2D tex = LoadTexture(args.at(0).as_string()->value().c_str());
        if (tex.id == 0) throw LispError("rl-texture-load: failed to load " + args.at(0).as_string()->value());
        return wrap_box(new RlTextureBox(tex), "rlTexture");
    });

    def("rl-texture-from-image", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlImageBox>(args.at(0), "rlImage", "rl-texture-from-image");
        Texture2D tex = LoadTextureFromImage(b->img);
        if (tex.id == 0) throw LispError("rl-texture-from-image: failed (is window initialized?)");
        return wrap_box(new RlTextureBox(tex), "rlTexture");
    });

    def("rl-texture-from-tensor", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.at(0).is_tensor()) throw LispError("rl-texture-from-tensor: expected tensor");
        bool auto_scale = (args.size() >= 2) ? args[1].is_truthy() : false;
        torch::Tensor rgba = tensor_to_rgba_u8(args[0].as_tensor()->tensor(), auto_scale, "rl-texture-from-tensor");
        Image img = rgba_tensor_to_rl_image(rgba);
        Texture2D tex = LoadTextureFromImage(img);
        UnloadImage(img);
        if (tex.id == 0) throw LispError("rl-texture-from-tensor: failed (is window initialized?)");
        return wrap_box(new RlTextureBox(tex), "rlTexture");
    });

    def("rl-texture-update-tensor!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* tb = unwrap_box<RlTextureBox>(args.at(0), "rlTexture", "rl-texture-update-tensor!");
        if (!args.at(1).is_tensor()) throw LispError("rl-texture-update-tensor!: expected tensor");
        bool auto_scale = (args.size() >= 3) ? args[2].is_truthy() : false;
        torch::Tensor rgba = tensor_to_rgba_u8(args[1].as_tensor()->tensor(), auto_scale, "rl-texture-update-tensor!");
        if (rgba.size(1) != tb->tex.width || rgba.size(0) != tb->tex.height) {
            throw LispError("rl-texture-update-tensor!: tensor HxW does not match texture size");
        }
        UpdateTexture(tb->tex, rgba.data_ptr<uint8_t>());
        return Val::make_void();
    });

    def("rl-texture-size", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* tb = unwrap_box<RlTextureBox>(args.at(0), "rlTexture", "rl-texture-size");
        return make_list({Val::make_int(tb->tex.width), Val::make_int(tb->tex.height)});
    });

    def("rl-texture-set-filter!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* tb = unwrap_box<RlTextureBox>(args.at(0), "rlTexture", "rl-texture-set-filter!");
        std::string s = to_lower(sym_or_str(args.at(1), "rl-texture-set-filter!"));
        int f = TEXTURE_FILTER_BILINEAR;
        if (s == "point" || s == "nearest") f = TEXTURE_FILTER_POINT;
        else if (s == "trilinear")          f = TEXTURE_FILTER_TRILINEAR;
        else if (s == "anisotropic")        f = TEXTURE_FILTER_ANISOTROPIC_4X;
        SetTextureFilter(tb->tex, f);
        return Val::make_void();
    });

    def("rl-texture-unload!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* tb = unwrap_box<RlTextureBox>(args.at(0), "rlTexture", "rl-texture-unload!");
        tb->unload();
        return Val::make_void();
    });

    def("rl-draw-texture!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* tb = unwrap_box<RlTextureBox>(args.at(0), "rlTexture", "rl-draw-texture!");
        Color tint = (args.size() >= 4) ? parse_color(args[3], WHITE) : WHITE;
        DrawTexture(tb->tex,
                    static_cast<int>(args.at(1).as_number()),
                    static_cast<int>(args.at(2).as_number()),
                    tint);
        return Val::make_void();
    });

    def("rl-draw-texture-ex!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* tb = unwrap_box<RlTextureBox>(args.at(0), "rlTexture", "rl-draw-texture-ex!");
        Vector2 pos = parse_vec2(args.at(1), "rl-draw-texture-ex!");
        float rot = static_cast<float>(args.at(2).as_number());
        float scale = static_cast<float>(args.at(3).as_number());
        Color tint = (args.size() >= 5) ? parse_color(args[4], WHITE) : WHITE;
        DrawTextureEx(tb->tex, pos, rot, scale, tint);
        return Val::make_void();
    });

    def("rl-draw-texture-pro!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* tb = unwrap_box<RlTextureBox>(args.at(0), "rlTexture", "rl-draw-texture-pro!");
        Rectangle src = parse_rect(args.at(1), "rl-draw-texture-pro!");
        Rectangle dst = parse_rect(args.at(2), "rl-draw-texture-pro!");
        Vector2 orig  = parse_vec2(args.at(3), "rl-draw-texture-pro!");
        float rot     = static_cast<float>(args.at(4).as_number());
        Color tint    = (args.size() >= 6) ? parse_color(args[5], WHITE) : WHITE;
        DrawTexturePro(tb->tex, src, dst, orig, rot, tint);
        return Val::make_void();
    });

    // ==================== 8. Offscreen RenderTexture2D (FBO) & Screen Capture ====================

    def("rl-render-texture-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        RenderTexture2D rt = LoadRenderTexture(static_cast<int>(args.at(0).as_number()),
                                               static_cast<int>(args.at(1).as_number()));
        if (rt.id == 0) throw LispError("rl-render-texture-new: failed (is window initialized?)");
        return wrap_box(new RlRenderTextureBox(rt), "rlRenderTexture");
    });

    def("rl-begin-texture-mode!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlRenderTextureBox>(args.at(0), "rlRenderTexture", "rl-begin-texture-mode!");
        BeginTextureMode(b->rt);
        return Val::make_void();
    });

    def("rl-end-texture-mode!", [](const std::vector<Val>&, EnvObj*) -> Val {
        EndTextureMode();
        return Val::make_void();
    });

    def("rl-render-texture-size", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlRenderTextureBox>(args.at(0), "rlRenderTexture", "rl-render-texture-size");
        return make_list({Val::make_int(b->rt.texture.width), Val::make_int(b->rt.texture.height)});
    });

    def("rl-draw-render-texture!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlRenderTextureBox>(args.at(0), "rlRenderTexture", "rl-draw-render-texture!");
        float x = static_cast<float>(args.at(1).as_number());
        float y = static_cast<float>(args.at(2).as_number());
        float w = (args.size() >= 4) ? static_cast<float>(args[3].as_number())
                                     : static_cast<float>(b->rt.texture.width);
        float h = (args.size() >= 5) ? static_cast<float>(args[4].as_number())
                                     : static_cast<float>(b->rt.texture.height);
        Color tint = (args.size() >= 6) ? parse_color(args[5], WHITE) : WHITE;
        // OpenGL FBOs are Y-inverted, so negative source height flips cleanly upright
        Rectangle src{0.0f, 0.0f, static_cast<float>(b->rt.texture.width),
                      -static_cast<float>(b->rt.texture.height)};
        Rectangle dst{x, y, w, h};
        DrawTexturePro(b->rt.texture, src, dst, {0.0f, 0.0f}, 0.0f, tint);
        return Val::make_void();
    });

    def("rl-render-texture->tensor", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlRenderTextureBox>(args.at(0), "rlRenderTexture", "rl-render-texture->tensor");
        Image img = LoadImageFromTexture(b->rt.texture);
        ImageFlipVertical(&img);  // OpenGL FBO orientation -> standard top-down image
        torch::Tensor out = rl_image_to_tensor(img);
        UnloadImage(img);
        return make_tensor(out);
    });

    def("rl-screen->tensor", [](const std::vector<Val>&, EnvObj*) -> Val {
        Image img = LoadImageFromScreen();
        torch::Tensor out = rl_image_to_tensor(img);
        UnloadImage(img);
        return make_tensor(out);
    });

    def("rl-render-texture-unload!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* b = unwrap_box<RlRenderTextureBox>(args.at(0), "rlRenderTexture", "rl-render-texture-unload!");
        b->unload();
        return Val::make_void();
    });

    // ==================== 9. 3D Models, Procedural Meshes & Tensor Heightmaps ====================

    def("rl-model-load", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Model m = LoadModel(args.at(0).as_string()->value().c_str());
        if (m.meshCount == 0) throw LispError("rl-model-load: failed to load " + args.at(0).as_string()->value());
        return wrap_box(new RlModelBox(m), "rlModel");
    });

    def("rl-model-gen-cube", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Mesh mesh = GenMeshCube(static_cast<float>(args.at(0).as_number()),
                                static_cast<float>(args.at(1).as_number()),
                                static_cast<float>(args.at(2).as_number()));
        return wrap_box(new RlModelBox(LoadModelFromMesh(mesh)), "rlModel");
    });

    def("rl-model-gen-sphere", [](const std::vector<Val>& args, EnvObj*) -> Val {
        float r = static_cast<float>(args.at(0).as_number());
        int rings = (args.size() >= 2) ? static_cast<int>(args[1].as_number()) : 16;
        int slices = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : 24;
        return wrap_box(new RlModelBox(LoadModelFromMesh(GenMeshSphere(r, rings, slices))), "rlModel");
    });

    def("rl-model-gen-cylinder", [](const std::vector<Val>& args, EnvObj*) -> Val {
        float r = static_cast<float>(args.at(0).as_number());
        float h = static_cast<float>(args.at(1).as_number());
        int slices = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : 24;
        return wrap_box(new RlModelBox(LoadModelFromMesh(GenMeshCylinder(r, h, slices))), "rlModel");
    });

    def("rl-model-gen-torus", [](const std::vector<Val>& args, EnvObj*) -> Val {
        float r = static_cast<float>(args.at(0).as_number());
        float sz = static_cast<float>(args.at(1).as_number());
        int rseg = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : 16;
        int sides = (args.size() >= 4) ? static_cast<int>(args[3].as_number()) : 32;
        return wrap_box(new RlModelBox(LoadModelFromMesh(GenMeshTorus(r, sz, rseg, sides))), "rlModel");
    });

    def("rl-model-gen-knot", [](const std::vector<Val>& args, EnvObj*) -> Val {
        float r = static_cast<float>(args.at(0).as_number());
        float sz = static_cast<float>(args.at(1).as_number());
        int rseg = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : 16;
        int sides = (args.size() >= 4) ? static_cast<int>(args[3].as_number()) : 64;
        return wrap_box(new RlModelBox(LoadModelFromMesh(GenMeshKnot(r, sz, rseg, sides))), "rlModel");
    });

    def("rl-model-gen-plane", [](const std::vector<Val>& args, EnvObj*) -> Val {
        float w = static_cast<float>(args.at(0).as_number());
        float l = static_cast<float>(args.at(1).as_number());
        int rx = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : 8;
        int rz = (args.size() >= 4) ? static_cast<int>(args[3].as_number()) : 8;
        return wrap_box(new RlModelBox(LoadModelFromMesh(GenMeshPlane(w, l, rx, rz))), "rlModel");
    });

    def("rl-model-gen-heightmap", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Vector3 sz = parse_vec3(args.at(1), "rl-model-gen-heightmap");
        if (args.at(0).is_tensor()) {
            torch::Tensor rgba = tensor_to_rgba_u8(args[0].as_tensor()->tensor(), true, "rl-model-gen-heightmap");
            Image img = rgba_tensor_to_rl_image(rgba);
            Mesh mesh = GenMeshHeightmap(img, sz);
            UnloadImage(img);
            return wrap_box(new RlModelBox(LoadModelFromMesh(mesh)), "rlModel");
        }
        auto* ib = unwrap_box<RlImageBox>(args.at(0), "rlImage", "rl-model-gen-heightmap");
        Mesh mesh = GenMeshHeightmap(ib->img, sz);
        return wrap_box(new RlModelBox(LoadModelFromMesh(mesh)), "rlModel");
    });

    def("rl-model-set-texture!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* mb = unwrap_box<RlModelBox>(args.at(0), "rlModel", "rl-model-set-texture!");
        auto* tb = unwrap_box<RlTextureBox>(args.at(1), "rlTexture", "rl-model-set-texture!");
        int mat_idx = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : 0;
        if (mat_idx < 0 || mat_idx >= mb->model.materialCount) {
            throw LispError("rl-model-set-texture!: material index out of range");
        }
        SetMaterialTexture(&mb->model.materials[mat_idx], MATERIAL_MAP_DIFFUSE, tb->tex);
        return Val::make_void();
    });

    def("rl-draw-model!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* mb = unwrap_box<RlModelBox>(args.at(0), "rlModel", "rl-draw-model!");
        Vector3 pos = parse_vec3(args.at(1), "rl-draw-model!");
        float scale = (args.size() >= 3) ? static_cast<float>(args[2].as_number()) : 1.0f;
        Color tint  = (args.size() >= 4) ? parse_color(args[3], WHITE) : WHITE;
        DrawModel(mb->model, pos, scale, tint);
        return Val::make_void();
    });

    def("rl-draw-model-ex!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* mb = unwrap_box<RlModelBox>(args.at(0), "rlModel", "rl-draw-model-ex!");
        Vector3 pos   = parse_vec3(args.at(1), "rl-draw-model-ex!");
        Vector3 axis  = parse_vec3(args.at(2), "rl-draw-model-ex!");
        float angle   = static_cast<float>(args.at(3).as_number());
        Vector3 scale = parse_vec3(args.at(4), "rl-draw-model-ex!");
        Color tint    = (args.size() >= 6) ? parse_color(args[5], WHITE) : WHITE;
        DrawModelEx(mb->model, pos, axis, angle, scale, tint);
        return Val::make_void();
    });

    def("rl-draw-model-wires-ex!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* mb = unwrap_box<RlModelBox>(args.at(0), "rlModel", "rl-draw-model-wires-ex!");
        Vector3 pos   = parse_vec3(args.at(1), "rl-draw-model-wires-ex!");
        Vector3 axis  = parse_vec3(args.at(2), "rl-draw-model-wires-ex!");
        float angle   = static_cast<float>(args.at(3).as_number());
        Vector3 scale = parse_vec3(args.at(4), "rl-draw-model-wires-ex!");
        Color tint    = (args.size() >= 6) ? parse_color(args[5], WHITE) : WHITE;
        DrawModelWiresEx(mb->model, pos, axis, angle, scale, tint);
        return Val::make_void();
    });

    def("rl-model-unload!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* mb = unwrap_box<RlModelBox>(args.at(0), "rlModel", "rl-model-unload!");
        mb->unload();
        return Val::make_void();
    });

    // ==================== 10. Custom GLSL Shaders ====================

    def("rl-shader-load", [](const std::vector<Val>& args, EnvObj*) -> Val {
        const char* vs = args.at(0).is_string() ? args[0].as_string()->value().c_str() : nullptr;
        const char* fs = (args.size() >= 2 && args[1].is_string()) ? args[1].as_string()->value().c_str() : nullptr;
        Shader sh = LoadShader(vs, fs);
        return wrap_box(new RlShaderBox(sh), "rlShader");
    });

    def("rl-shader-from-memory", [](const std::vector<Val>& args, EnvObj*) -> Val {
        const char* vs = args.at(0).is_string() ? args[0].as_string()->value().c_str() : nullptr;
        const char* fs = (args.size() >= 2 && args[1].is_string()) ? args[1].as_string()->value().c_str() : nullptr;
        Shader sh = LoadShaderFromMemory(vs, fs);
        return wrap_box(new RlShaderBox(sh), "rlShader");
    });

    def("rl-shader-loc", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* sb = unwrap_box<RlShaderBox>(args.at(0), "rlShader", "rl-shader-loc");
        return Val::make_int(GetShaderLocation(sb->shader, args.at(1).as_string()->value().c_str()));
    });

    def("rl-shader-set-float!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* sb = unwrap_box<RlShaderBox>(args.at(0), "rlShader", "rl-shader-set-float!");
        int loc = static_cast<int>(args.at(1).as_number());
        float v = static_cast<float>(args.at(2).as_number());
        SetShaderValue(sb->shader, loc, &v, SHADER_UNIFORM_FLOAT);
        return Val::make_void();
    });

    def("rl-shader-set-vec2!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* sb = unwrap_box<RlShaderBox>(args.at(0), "rlShader", "rl-shader-set-vec2!");
        int loc = static_cast<int>(args.at(1).as_number());
        auto n = to_num_vec(args.at(2), 2, "rl-shader-set-vec2!");
        float v[2] = {static_cast<float>(n[0]), static_cast<float>(n[1])};
        SetShaderValue(sb->shader, loc, v, SHADER_UNIFORM_VEC2);
        return Val::make_void();
    });

    def("rl-shader-set-vec3!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* sb = unwrap_box<RlShaderBox>(args.at(0), "rlShader", "rl-shader-set-vec3!");
        int loc = static_cast<int>(args.at(1).as_number());
        auto n = to_num_vec(args.at(2), 3, "rl-shader-set-vec3!");
        float v[3] = {static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2])};
        SetShaderValue(sb->shader, loc, v, SHADER_UNIFORM_VEC3);
        return Val::make_void();
    });

    def("rl-shader-set-vec4!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* sb = unwrap_box<RlShaderBox>(args.at(0), "rlShader", "rl-shader-set-vec4!");
        int loc = static_cast<int>(args.at(1).as_number());
        auto n = to_num_vec(args.at(2), 4, "rl-shader-set-vec4!");
        float v[4] = {static_cast<float>(n[0]), static_cast<float>(n[1]),
                      static_cast<float>(n[2]), static_cast<float>(n[3])};
        SetShaderValue(sb->shader, loc, v, SHADER_UNIFORM_VEC4);
        return Val::make_void();
    });

    def("rl-begin-shader-mode!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* sb = unwrap_box<RlShaderBox>(args.at(0), "rlShader", "rl-begin-shader-mode!");
        BeginShaderMode(sb->shader);
        return Val::make_void();
    });

    def("rl-end-shader-mode!", [](const std::vector<Val>&, EnvObj*) -> Val {
        EndShaderMode();
        return Val::make_void();
    });

    def("rl-shader-unload!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* sb = unwrap_box<RlShaderBox>(args.at(0), "rlShader", "rl-shader-unload!");
        sb->unload();
        return Val::make_void();
    });

    // ==================== 11. Audio & PyTorch Tensor -> Sound ====================

    def("rl-init-audio!", [](const std::vector<Val>&, EnvObj*) -> Val {
        InitAudioDevice();
        return Val::make_bool(IsAudioDeviceReady());
    });
    def("rl-close-audio!", [](const std::vector<Val>&, EnvObj*) -> Val {
        if (IsAudioDeviceReady()) CloseAudioDevice();
        return Val::make_void();
    });
    def("rl-audio-ready?", [](const std::vector<Val>&, EnvObj*) -> Val {
        return Val::make_bool(IsAudioDeviceReady());
    });
    def("rl-set-master-volume!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        SetMasterVolume(static_cast<float>(args.at(0).as_number()));
        return Val::make_void();
    });

    def("rl-sound-load", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Sound s = LoadSound(args.at(0).as_string()->value().c_str());
        if (s.frameCount == 0) throw LispError("rl-sound-load: failed to load " + args.at(0).as_string()->value());
        return wrap_box(new RlSoundBox(s), "rlSound");
    });

    // (rl-sound-from-tensor tensor [sample-rate]) -> plays mono [N] or stereo [N,2] float [-1,1] tensor!
    def("rl-sound-from-tensor", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.at(0).is_tensor()) throw LispError("rl-sound-from-tensor: expected tensor");
        int sr = (args.size() >= 2) ? static_cast<int>(args[1].as_number()) : 44100;
        torch::Tensor t = args[0].as_tensor()->tensor().detach().cpu().to(torch::kFloat32).contiguous();
        unsigned int channels = 1;
        unsigned int frames = 0;
        if (t.dim() == 1) {
            frames = static_cast<unsigned int>(t.size(0));
            channels = 1;
        } else if (t.dim() == 2 && t.size(1) <= 2) {
            frames = static_cast<unsigned int>(t.size(0));
            channels = static_cast<unsigned int>(t.size(1));
        } else {
            throw LispError("rl-sound-from-tensor: expected 1D [N] or 2D [N, 2] tensor");
        }
        size_t nsamples = static_cast<size_t>(frames) * channels;
        float* buf = static_cast<float*>(RL_MALLOC(nsamples * sizeof(float)));
        if (!buf) throw LispError("rl-sound-from-tensor: out of memory");
        std::memcpy(buf, t.data_ptr<float>(), nsamples * sizeof(float));
        Wave w{};
        w.frameCount = frames;
        w.sampleRate = static_cast<unsigned int>(sr);
        w.sampleSize = 32;
        w.channels   = channels;
        w.data       = buf;
        Sound s = LoadSoundFromWave(w);
        UnloadWave(w);
        return wrap_box(new RlSoundBox(s), "rlSound");
    });

    def("rl-sound-play!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        PlaySound(unwrap_box<RlSoundBox>(args.at(0), "rlSound", "rl-sound-play!")->sound);
        return Val::make_void();
    });
    def("rl-sound-stop!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        StopSound(unwrap_box<RlSoundBox>(args.at(0), "rlSound", "rl-sound-stop!")->sound);
        return Val::make_void();
    });
    def("rl-sound-playing?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(IsSoundPlaying(unwrap_box<RlSoundBox>(args.at(0), "rlSound", "rl-sound-playing?")->sound));
    });
    def("rl-sound-set-volume!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        SetSoundVolume(unwrap_box<RlSoundBox>(args.at(0), "rlSound", "rl-sound-set-volume!")->sound,
                       static_cast<float>(args.at(1).as_number()));
        return Val::make_void();
    });
    def("rl-sound-set-pitch!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        SetSoundPitch(unwrap_box<RlSoundBox>(args.at(0), "rlSound", "rl-sound-set-pitch!")->sound,
                      static_cast<float>(args.at(1).as_number()));
        return Val::make_void();
    });
    def("rl-sound-unload!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_box<RlSoundBox>(args.at(0), "rlSound", "rl-sound-unload!")->unload();
        return Val::make_void();
    });

    def("rl-music-load", [](const std::vector<Val>& args, EnvObj*) -> Val {
        Music m = LoadMusicStream(args.at(0).as_string()->value().c_str());
        if (m.frameCount == 0) throw LispError("rl-music-load: failed to load " + args.at(0).as_string()->value());
        return wrap_box(new RlMusicBox(m), "rlMusic");
    });
    def("rl-music-play!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        PlayMusicStream(unwrap_box<RlMusicBox>(args.at(0), "rlMusic", "rl-music-play!")->music);
        return Val::make_void();
    });
    def("rl-music-stop!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        StopMusicStream(unwrap_box<RlMusicBox>(args.at(0), "rlMusic", "rl-music-stop!")->music);
        return Val::make_void();
    });
    def("rl-music-update!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        UpdateMusicStream(unwrap_box<RlMusicBox>(args.at(0), "rlMusic", "rl-music-update!")->music);
        return Val::make_void();
    });
    def("rl-music-set-volume!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        SetMusicVolume(unwrap_box<RlMusicBox>(args.at(0), "rlMusic", "rl-music-set-volume!")->music,
                       static_cast<float>(args.at(1).as_number()));
        return Val::make_void();
    });
    def("rl-music-unload!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_box<RlMusicBox>(args.at(0), "rlMusic", "rl-music-unload!")->unload();
        return Val::make_void();
    });
}
