// src/gl3d_qt.cpp — Hardware-Accelerated Qt 6 OpenGL 3.3 Core 3D Rendering Extension
//
// Provides `LiTorchGL3D` (a `QOpenGLWidget` subclass) that embeds directly inside any
// LiTorch Qt 6 layout (`Window`, `VBox`, `HBox`, `Grid`) alongside sliders, buttons,
// timers, and the non-blocking Live REPL.
//
// Features:
//   - OpenGL 3.3 Core Profile with 24-bit depth buffer and 4x MSAA
//   - Built-in Blinn-Phong + hemisphere ambient GLSL shader & custom GLSL shader support
//   - Direct PyTorch Tensor -> GPU VBO (vertices, normals, colors, UVs, indices) & 2D texture upload
//   - Interactive mouse Orbit / Pan / Zoom camera + programmatic camera/light/transform API
//   - Framebuffer capture to PyTorch RGBA Tensor (`->tensor`) & PNG (`save!`), with automatic
//     Z-buffered Blinn-Phong software rasterizer fallback when running headless without GLX/EGL.
//
// Build: `make gl3d` -> `build/liblitorch_gl3d.so`

#include "litorch_ffi.hpp"
#include "qt_handle.hpp"

#include <QApplication>
#include <QImage>
#include <QMatrix4x4>
#include <QMouseEvent>
#include <QOpenGLFunctions_3_3_Core>
#include <QOpenGLShaderProgram>
#include <QOpenGLWidget>
#include <QSurfaceFormat>
#include <QVector3D>
#include <QVector4D>
#include <QWheelEvent>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace litorch_gl3d {

using namespace litorch;
using litorch_qt::unwrap_qobj;
using litorch_qt::wrap_qobj;

namespace {

static const char* kDefaultVertShader = R"(
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in vec2 aUV;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform mat3 uNormalMat;
uniform float uPointSize;

out vec3 vWorldPos;
out vec3 vNormal;
out vec3 vColor;
out vec2 vUV;

void main() {
    vec4 wp = uModel * vec4(aPos, 1.0);
    vWorldPos = wp.xyz;
    vNormal = normalize(uNormalMat * aNormal);
    vColor = aColor;
    vUV = aUV;
    gl_PointSize = uPointSize;
    gl_Position = uProj * uView * wp;
}
)";

static const char* kDefaultFragShader = R"(
#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec3 vColor;
in vec2 vUV;

uniform vec4 uBaseColor;
uniform int  uUseVertColor;
uniform int  uUseTexture;
uniform int  uUnlit;
uniform sampler2D uTex;

uniform vec3  uCamPos;
uniform vec3  uLightPos;
uniform vec3  uLightColor;
uniform float uAmbient;
uniform float uSpecular;
uniform float uShininess;

out vec4 FragColor;

void main() {
    vec3 albedo = (uUseVertColor != 0) ? vColor * uBaseColor.rgb : uBaseColor.rgb;
    float alpha = uBaseColor.a;
    if (uUseTexture != 0) {
        vec4 texel = texture(uTex, vUV);
        albedo *= texel.rgb;
        alpha *= texel.a;
    }
    if (uUnlit != 0) {
        FragColor = vec4(albedo, alpha);
        return;
    }
    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 L = normalize(uLightPos - vWorldPos);
    vec3 V = normalize(uCamPos - vWorldPos);
    vec3 H = normalize(L + V);

    // Hemisphere ambient (cool sky above, warm ground bounce below)
    float hemi = 0.5 * N.y + 0.5;
    vec3 amb = uAmbient * mix(vec3(0.45, 0.42, 0.50), vec3(0.95, 0.98, 1.05), hemi) * albedo;

    float diff = max(dot(N, L), 0.0);
    float spec = (diff > 0.0) ? pow(max(dot(N, H), 0.0), uShininess) : 0.0;

    // Subtle rim fill from opposite side for clear 3D silhouette readability
    vec3 L2 = normalize(vec3(-uLightPos.x, 0.5 * uLightPos.y + 1.5, -uLightPos.z));
    float fill = 0.22 * max(dot(N, L2), 0.0);

    vec3 col = amb + (diff + fill) * uLightColor * albedo + uSpecular * spec * uLightColor;
    FragColor = vec4(clamp(col, 0.0, 1.0), alpha);
}
)";

enum class DrawMode { Triangles = 0, Lines = 1, Points = 2 };

struct CustomUniform {
    enum Kind { Float, Vec3, Mat4 } kind = Float;
    float f = 0.0f;
    QVector3D v3;
    QMatrix4x4 m4;
};

struct SceneObject {
    int id = 0;
    DrawMode mode = DrawMode::Triangles;
    // Interleaved vertex data: 11 floats/vertex: pos(3), normal(3), color(3), uv(2)
    std::vector<float> vdata;
    std::vector<uint32_t> indices;
    int vertex_count = 0;
    bool has_vertex_colors = false;
    bool has_texture = false;
    QImage tex_image;
    bool tex_dirty = false;
    bool gpu_dirty = true;

    // GL handles (0 when not uploaded)
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint ebo = 0;
    GLuint tex_id = 0;

    // Transform & material
    QMatrix4x4 model;
    std::array<float, 4> base_color = {0.75f, 0.80f, 0.90f, 1.0f};
    float shininess = 48.0f;
    float point_size = 4.0f;
    float line_width = 1.5f;
    bool unlit = false;
    bool visible = true;
};

// Parse [r g b] or [r g b a] or hex string "#rrggbb"
std::array<float, 4> parse_rgba(const Val& v, std::array<float, 4> def = {0.8f, 0.8f, 0.85f, 1.0f}) {
    if (v.is_nil() || (v.is_bool() && !v.as_bool())) return def;
    if (v.is_string()) {
        QColor c(QString::fromStdString(v.as_string()->value()));
        if (c.isValid()) return {c.redF(), c.greenF(), c.blueF(), c.alphaF()};
        return def;
    }
    auto xs = list_to_vec(v, "gl3d color");
    if (xs.size() >= 3) {
        float r = static_cast<float>(xs[0].as_number());
        float g = static_cast<float>(xs[1].as_number());
        float b = static_cast<float>(xs[2].as_number());
        float a = (xs.size() >= 4) ? static_cast<float>(xs[3].as_number()) : 1.0f;
        if (r > 1.0f || g > 1.0f || b > 1.0f) {
            r /= 255.0f; g /= 255.0f; b /= 255.0f;
            if (a > 1.0f) a /= 255.0f;
        }
        return {r, g, b, a};
    }
    return def;
}

QVector3D parse_vec3(const Val& v, const char* ctx) {
    if (v.is_tensor()) {
        auto t = v.as_tensor()->tensor().detach().to(torch::kCPU, torch::kFloat32).contiguous();
        if (t.numel() < 3) throw LispError(std::string(ctx) + ": expected 3-element vec3");
        const float* p = t.data_ptr<float>();
        return QVector3D(p[0], p[1], p[2]);
    }
    auto xs = list_to_vec(v, ctx);
    if (xs.size() != 3) throw LispError(std::string(ctx) + ": expected 3-element list (x y z)");
    return QVector3D(static_cast<float>(xs[0].as_number()),
                     static_cast<float>(xs[1].as_number()),
                     static_cast<float>(xs[2].as_number()));
}

QMatrix4x4 tensor_to_mat4(const torch::Tensor& t, const char* ctx) {
    auto c = t.detach().to(torch::kCPU, torch::kFloat32).contiguous();
    if (c.numel() != 16) throw LispError(std::string(ctx) + ": expected 4x4 matrix tensor (16 floats)");
    const float* p = c.data_ptr<float>();
    return QMatrix4x4(p[0],  p[1],  p[2],  p[3],
                      p[4],  p[5],  p[6],  p[7],
                      p[8],  p[9],  p[10], p[11],
                      p[12], p[13], p[14], p[15]);
}

QImage tensor_to_rgba_qimage(const torch::Tensor& input) {
    torch::Tensor t = input.detach().cpu();
    if (t.dim() == 2) t = t.unsqueeze(2);
    else if (t.dim() == 3) {
        if ((t.size(0) == 1 || t.size(0) == 3 || t.size(0) == 4) &&
            !(t.size(2) == 1 || t.size(2) == 3 || t.size(2) == 4)) {
            t = t.permute({1, 2, 0});
        }
    } else {
        throw LispError("gl3d texture: expected 2D or 3D tensor");
    }
    int64_t h = t.size(0), w = t.size(1), c = t.size(2);
    if (t.scalar_type() != torch::kUInt8) {
        t = torch::clamp(t.to(torch::kFloat32) * 255.0f, 0.0f, 255.0f).to(torch::kUInt8);
    }
    if (c == 1) { t = t.repeat({1, 1, 3}); c = 3; }
    if (c == 3) t = torch::cat({t, torch::full({h, w, 1}, 255, torch::kUInt8)}, 2);
    t = t.contiguous();
    QImage img(static_cast<int>(w), static_cast<int>(h), QImage::Format_RGBA8888);
    const uint8_t* src = t.data_ptr<uint8_t>();
    for (int y = 0; y < static_cast<int>(h); ++y) {
        std::memcpy(img.scanLine(y), src + y * w * 4, static_cast<size_t>(w * 4));
    }
    return img;
}

// Pack vertex attributes (verts [N,3], optional normals [N,3], colors [N,3], uvs [N,2], indices [M])
void pack_object_geometry(SceneObject& obj,
                          const torch::Tensor& verts_in,
                          const Val& normals_val,
                          const Val& colors_val,
                          const Val& uvs_val,
                          const Val& indices_val) {
    auto v = verts_in.detach().to(torch::kCPU, torch::kFloat32).contiguous();
    if (v.dim() != 2 || v.size(1) != 3) {
        throw LispError("gl3d: vertices must have shape [N, 3]");
    }
    int64_t N = v.size(0);
    obj.vertex_count = static_cast<int>(N);

    obj.indices.clear();
    if (indices_val.is_tensor()) {
        auto idx = indices_val.as_tensor()->tensor().detach().to(torch::kCPU, torch::kInt64).contiguous();
        const int64_t* ip = idx.data_ptr<int64_t>();
        obj.indices.resize(static_cast<size_t>(idx.numel()));
        for (int64_t i = 0; i < idx.numel(); ++i) {
            obj.indices[static_cast<size_t>(i)] = static_cast<uint32_t>(ip[i]);
        }
    }

    const float* vp = v.data_ptr<float>();
    std::vector<float> nbuf(static_cast<size_t>(N * 3), 0.0f);
    if (normals_val.is_tensor()) {
        auto n = normals_val.as_tensor()->tensor().detach().to(torch::kCPU, torch::kFloat32).contiguous();
        if (n.dim() != 2 || n.size(0) != N || n.size(1) != 3) {
            throw LispError("gl3d: normals must have shape [N, 3]");
        }
        std::memcpy(nbuf.data(), n.data_ptr<float>(), static_cast<size_t>(N * 3) * sizeof(float));
    } else if (obj.mode == DrawMode::Triangles) {
        // Auto-compute smooth area-weighted vertex normals
        auto accum_tri = [&](uint32_t i0, uint32_t i1, uint32_t i2) {
            if (i0 >= static_cast<uint32_t>(N) || i1 >= static_cast<uint32_t>(N) || i2 >= static_cast<uint32_t>(N)) return;
            QVector3D p0(vp[i0 * 3], vp[i0 * 3 + 1], vp[i0 * 3 + 2]);
            QVector3D p1(vp[i1 * 3], vp[i1 * 3 + 1], vp[i1 * 3 + 2]);
            QVector3D p2(vp[i2 * 3], vp[i2 * 3 + 1], vp[i2 * 3 + 2]);
            QVector3D fn = QVector3D::crossProduct(p1 - p0, p2 - p0);
            for (uint32_t idx : {i0, i1, i2}) {
                nbuf[idx * 3 + 0] += fn.x();
                nbuf[idx * 3 + 1] += fn.y();
                nbuf[idx * 3 + 2] += fn.z();
            }
        };
        if (!obj.indices.empty()) {
            for (size_t i = 0; i + 2 < obj.indices.size(); i += 3) {
                accum_tri(obj.indices[i], obj.indices[i + 1], obj.indices[i + 2]);
            }
        } else {
            for (int64_t i = 0; i + 2 < N; i += 3) {
                accum_tri(static_cast<uint32_t>(i), static_cast<uint32_t>(i + 1), static_cast<uint32_t>(i + 2));
            }
        }
        for (int64_t i = 0; i < N; ++i) {
            QVector3D nn(nbuf[i * 3], nbuf[i * 3 + 1], nbuf[i * 3 + 2]);
            float len = nn.length();
            if (len > 1e-8f) {
                nbuf[i * 3 + 0] /= len;
                nbuf[i * 3 + 1] /= len;
                nbuf[i * 3 + 2] /= len;
            } else {
                nbuf[i * 3 + 1] = 1.0f;
            }
        }
    } else {
        for (int64_t i = 0; i < N; ++i) nbuf[i * 3 + 1] = 1.0f;
    }

    obj.has_vertex_colors = false;
    torch::Tensor c_ten;
    const float* cp = nullptr;
    if (colors_val.is_tensor()) {
        c_ten = colors_val.as_tensor()->tensor().detach().to(torch::kCPU, torch::kFloat32).contiguous();
        if (c_ten.dim() != 2 || c_ten.size(0) != N || c_ten.size(1) < 3) {
            throw LispError("gl3d: vertex colors must have shape [N, 3]");
        }
        cp = c_ten.data_ptr<float>();
        obj.has_vertex_colors = true;
    }

    torch::Tensor uv_ten;
    const float* uvp = nullptr;
    if (uvs_val.is_tensor()) {
        uv_ten = uvs_val.as_tensor()->tensor().detach().to(torch::kCPU, torch::kFloat32).contiguous();
        if (uv_ten.dim() != 2 || uv_ten.size(0) != N || uv_ten.size(1) != 2) {
            throw LispError("gl3d: UVs must have shape [N, 2]");
        }
        uvp = uv_ten.data_ptr<float>();
    }

    obj.vdata.resize(static_cast<size_t>(N * 11));
    int64_t c_stride = cp ? c_ten.size(1) : 0;
    for (int64_t i = 0; i < N; ++i) {
        float* dst = obj.vdata.data() + i * 11;
        dst[0] = vp[i * 3 + 0];
        dst[1] = vp[i * 3 + 1];
        dst[2] = vp[i * 3 + 2];
        dst[3] = nbuf[i * 3 + 0];
        dst[4] = nbuf[i * 3 + 1];
        dst[5] = nbuf[i * 3 + 2];
        if (cp) {
            dst[6] = cp[i * c_stride + 0];
            dst[7] = cp[i * c_stride + 1];
            dst[8] = cp[i * c_stride + 2];
        } else {
            dst[6] = 1.0f; dst[7] = 1.0f; dst[8] = 1.0f;
        }
        if (uvp) {
            dst[9]  = uvp[i * 2 + 0];
            dst[10] = uvp[i * 2 + 1];
        } else {
            dst[9] = 0.0f; dst[10] = 0.0f;
        }
    }
    obj.gpu_dirty = true;
}

// ==================== Hardware OpenGL 3.3 Core Widget ====================

class LiTorchGL3D : public QOpenGLWidget, protected QOpenGLFunctions_3_3_Core {
public:
    LiTorchGL3D(int w, int h, QWidget* parent = nullptr)
        : QOpenGLWidget(parent), req_w_(w), req_h_(h) {
        QSurfaceFormat fmt;
        fmt.setVersion(3, 3);
        fmt.setProfile(QSurfaceFormat::CoreProfile);
        fmt.setDepthBufferSize(24);
        fmt.setSamples(4);
        setFormat(fmt);
        setMinimumSize(128, 128);
        resize(w, h);
        setFocusPolicy(Qt::StrongFocus);
        update_orbit_camera();
    }

    ~LiTorchGL3D() override {
        if (gl_ready_ && context() && context()->isValid()) {
            makeCurrent();
            for (auto& kv : objects_) release_obj_gpu(*kv.second);
            shader_.reset();
            doneCurrent();
        }
    }

    // Camera controls
    void set_orbit(float yaw_deg, float pitch_deg, float dist, QVector3D target) {
        yaw_ = yaw_deg;
        pitch_ = std::clamp(pitch_deg, -89.0f, 89.0f);
        dist_ = std::max(0.15f, dist);
        target_ = target;
        use_orbit_ = true;
        update_orbit_camera();
        update();
    }

    // Increment orbit angles without clobbering user's pitch/zoom/pan (paused while dragging)
    void orbit_delta(float dyaw_deg, float dpitch_deg) {
        if (mouse_btn_ != Qt::NoButton) return;
        yaw_ += dyaw_deg;
        pitch_ = std::clamp(pitch_ + dpitch_deg, -89.0f, 89.0f);
        use_orbit_ = true;
        update_orbit_camera();
        update();
    }

    void set_camera(QVector3D eye, QVector3D target, QVector3D up) {
        eye_ = eye;
        target_ = target;
        up_ = up.normalized();
        use_orbit_ = false;
        // Sync orbit params so subsequent mouse dragging is smooth
        QVector3D d = eye_ - target_;
        dist_ = std::max(0.15f, d.length());
        yaw_ = static_cast<float>(std::atan2(d.x(), d.z()) * 180.0 / M_PI);
        pitch_ = static_cast<float>(std::asin(std::clamp(d.y() / dist_, -1.0f, 1.0f)) * 180.0 / M_PI);
        update();
    }

    void set_perspective(float fov, float near_p, float far_p) {
        fov_ = std::clamp(fov, 5.0f, 160.0f);
        near_p_ = std::max(0.001f, near_p);
        far_p_ = std::max(near_p_ + 0.1f, far_p);
        update();
    }

    void set_bg(float r, float g, float b) {
        bg_ = {r, g, b};
        update();
    }

    void set_light(QVector3D pos, QVector3D color, float ambient, float spec, float shininess) {
        light_pos_ = pos;
        light_color_ = color;
        ambient_ = ambient;
        specular_ = spec;
        default_shininess_ = shininess;
        update();
    }

    void set_wireframe(bool wf) {
        wireframe_ = wf;
        update();
    }

    void set_custom_shader(const std::string& vert_src, const std::string& frag_src) {
        custom_vert_ = vert_src;
        custom_frag_ = frag_src;
        shader_dirty_ = true;
        update();
    }

    void clear_custom_shader() {
        custom_vert_.clear();
        custom_frag_.clear();
        shader_dirty_ = true;
        update();
    }

    void set_uniform(const std::string& name, const CustomUniform& u) {
        custom_uniforms_[name] = u;
        update();
    }

    int add_object(std::unique_ptr<SceneObject> obj) {
        int id = next_id_++;
        obj->id = id;
        obj->shininess = default_shininess_;
        order_.push_back(id);
        objects_[id] = std::move(obj);
        update();
        return id;
    }

    SceneObject* find_object(int id, const char* ctx) {
        auto it = objects_.find(id);
        if (it == objects_.end()) {
            throw LispError(std::string(ctx) + ": unknown 3D object id " + std::to_string(id));
        }
        return it->second.get();
    }

    void remove_object(int id) {
        auto it = objects_.find(id);
        if (it == objects_.end()) return;
        if (gl_ready_ && context() && context()->isValid()) {
            makeCurrent();
            release_obj_gpu(*it->second);
            doneCurrent();
        }
        objects_.erase(it);
        order_.erase(std::remove(order_.begin(), order_.end(), id), order_.end());
        update();
    }

    void clear_objects() {
        if (gl_ready_ && context() && context()->isValid()) {
            makeCurrent();
            for (auto& kv : objects_) release_obj_gpu(*kv.second);
            doneCurrent();
        }
        objects_.clear();
        order_.clear();
        update();
    }

    // Capture current 3D view as RGBA QImage (hardware OpenGL when available, else Z-buffered software fallback)
    QImage render_to_qimage() {
        if (gl_ready_ && context() && context()->isValid() && defaultFramebufferObject() != 0) {
            QImage fb = grabFramebuffer();
            if (!fb.isNull() && fb.width() > 0 && fb.height() > 0) {
                return fb.convertToFormat(QImage::Format_RGBA8888);
            }
        }
        return software_render(std::max(1, width() > 0 ? width() : req_w_),
                               std::max(1, height() > 0 ? height() : req_h_));
    }

protected:
    void initializeGL() override {
        if (!initializeOpenGLFunctions()) {
            gl_ready_ = false;
            return;
        }
        gl_ready_ = true;
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_PROGRAM_POINT_SIZE);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glEnable(GL_MULTISAMPLE);
        compile_shader();
    }

    void resizeGL(int w, int h) override {
        if (gl_ready_) glViewport(0, 0, std::max(1, w), std::max(1, h));
    }

    void paintGL() override {
        if (!gl_ready_ || defaultFramebufferObject() == 0) return;
        if (shader_dirty_) compile_shader();
        if (!shader_ || !shader_->isLinked()) return;

        glClearColor(bg_[0], bg_[1], bg_[2], 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glPolygonMode(GL_FRONT_AND_BACK, wireframe_ ? GL_LINE : GL_FILL);

        int w = std::max(1, width()), h = std::max(1, height());
        QMatrix4x4 view = make_view_matrix();
        QMatrix4x4 proj = make_proj_matrix(w, h);

        shader_->bind();
        shader_->setUniformValue("uView", view);
        shader_->setUniformValue("uProj", proj);
        shader_->setUniformValue("uCamPos", eye_);
        shader_->setUniformValue("uLightPos", light_pos_);
        shader_->setUniformValue("uLightColor", light_color_);
        shader_->setUniformValue("uAmbient", ambient_);
        shader_->setUniformValue("uSpecular", specular_);

        for (const auto& kv : custom_uniforms_) {
            const char* uname = kv.first.c_str();
            if (kv.second.kind == CustomUniform::Float) shader_->setUniformValue(uname, kv.second.f);
            else if (kv.second.kind == CustomUniform::Vec3) shader_->setUniformValue(uname, kv.second.v3);
            else if (kv.second.kind == CustomUniform::Mat4) shader_->setUniformValue(uname, kv.second.m4);
        }

        for (int id : order_) {
            auto it = objects_.find(id);
            if (it == objects_.end()) continue;
            SceneObject& obj = *it->second;
            if (!obj.visible || obj.vertex_count == 0) continue;

            if (obj.gpu_dirty) upload_obj_gpu(obj);
            if (obj.tex_dirty) upload_obj_tex(obj);

            shader_->setUniformValue("uModel", obj.model);
            shader_->setUniformValue("uNormalMat", obj.model.normalMatrix());
            shader_->setUniformValue("uBaseColor", QVector4D(obj.base_color[0], obj.base_color[1],
                                                             obj.base_color[2], obj.base_color[3]));
            shader_->setUniformValue("uUseVertColor", obj.has_vertex_colors ? 1 : 0);
            shader_->setUniformValue("uUseTexture", (obj.has_texture && obj.tex_id != 0) ? 1 : 0);
            shader_->setUniformValue("uUnlit", (obj.unlit || obj.mode != DrawMode::Triangles) ? 1 : 0);
            shader_->setUniformValue("uShininess", obj.shininess);
            shader_->setUniformValue("uPointSize", obj.point_size);

            if (obj.has_texture && obj.tex_id != 0) {
                glActiveTexture(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, obj.tex_id);
                shader_->setUniformValue("uTex", 0);
            }

            glBindVertexArray(obj.vao);
            GLenum gl_mode = (obj.mode == DrawMode::Triangles) ? GL_TRIANGLES
                           : (obj.mode == DrawMode::Lines)     ? GL_LINES
                                                               : GL_POINTS;
            if (obj.mode == DrawMode::Lines) glLineWidth(obj.line_width);
            if (!obj.indices.empty()) {
                glDrawElements(gl_mode, static_cast<GLsizei>(obj.indices.size()), GL_UNSIGNED_INT, nullptr);
            } else {
                glDrawArrays(gl_mode, 0, obj.vertex_count);
            }
            glBindVertexArray(0);
        }

        shader_->release();
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    }

    void mousePressEvent(QMouseEvent* ev) override {
        last_mouse_ = ev->position();
        mouse_btn_ = ev->button();
        shift_held_ = (ev->modifiers() & Qt::ShiftModifier) != 0;
        ev->accept();
    }

    void mouseMoveEvent(QMouseEvent* ev) override {
        QPointF delta = ev->position() - last_mouse_;
        last_mouse_ = ev->position();
        if (mouse_btn_ == Qt::LeftButton && !shift_held_) {
            yaw_   -= static_cast<float>(delta.x()) * 0.45f;
            pitch_ += static_cast<float>(delta.y()) * 0.45f;
            pitch_  = std::clamp(pitch_, -89.0f, 89.0f);
            update_orbit_camera();
            update();
            ev->accept();
        } else if (mouse_btn_ == Qt::RightButton || (mouse_btn_ == Qt::LeftButton && shift_held_)) {
            QVector3D fwd = (target_ - eye_).normalized();
            QVector3D right = QVector3D::crossProduct(fwd, up_).normalized();
            QVector3D cam_up = QVector3D::crossProduct(right, fwd).normalized();
            float pan_s = dist_ * 0.0022f;
            target_ -= right * (static_cast<float>(delta.x()) * pan_s);
            target_ += cam_up * (static_cast<float>(delta.y()) * pan_s);
            update_orbit_camera();
            update();
            ev->accept();
        } else {
            QOpenGLWidget::mouseMoveEvent(ev);
        }
    }

    void mouseReleaseEvent(QMouseEvent* ev) override {
        mouse_btn_ = Qt::NoButton;
        ev->accept();
    }

    void wheelEvent(QWheelEvent* ev) override {
        float steps = static_cast<float>(ev->angleDelta().y()) / 120.0f;
        dist_ *= std::pow(0.88f, steps);
        dist_ = std::clamp(dist_, 0.15f, 200.0f);
        update_orbit_camera();
        update();
        ev->accept();
    }

private:
    void update_orbit_camera() {
        float yr = yaw_ * static_cast<float>(M_PI / 180.0);
        float pr = pitch_ * static_cast<float>(M_PI / 180.0);
        eye_ = target_ + QVector3D(
            dist_ * std::cos(pr) * std::sin(yr),
            dist_ * std::sin(pr),
            dist_ * std::cos(pr) * std::cos(yr));
        up_ = QVector3D(0.0f, 1.0f, 0.0f);
    }

    QMatrix4x4 make_view_matrix() const {
        QMatrix4x4 v;
        v.lookAt(eye_, target_, up_);
        return v;
    }

    QMatrix4x4 make_proj_matrix(int w, int h) const {
        QMatrix4x4 p;
        p.perspective(fov_, static_cast<float>(w) / static_cast<float>(std::max(1, h)), near_p_, far_p_);
        return p;
    }

    void compile_shader() {
        shader_dirty_ = false;
        auto prog = std::make_unique<QOpenGLShaderProgram>();
        const char* vs = custom_vert_.empty() ? kDefaultVertShader : custom_vert_.c_str();
        const char* fs = custom_frag_.empty() ? kDefaultFragShader : custom_frag_.c_str();
        if (!prog->addShaderFromSourceCode(QOpenGLShader::Vertex, vs)) {
            std::cerr << "[LiTorch GL3D] vertex shader error: " << prog->log().toStdString() << "\n";
            return;
        }
        if (!prog->addShaderFromSourceCode(QOpenGLShader::Fragment, fs)) {
            std::cerr << "[LiTorch GL3D] fragment shader error: " << prog->log().toStdString() << "\n";
            return;
        }
        if (!prog->link()) {
            std::cerr << "[LiTorch GL3D] shader link error: " << prog->log().toStdString() << "\n";
            return;
        }
        shader_ = std::move(prog);
    }

    void upload_obj_gpu(SceneObject& obj) {
        if (obj.vao == 0) glGenVertexArrays(1, &obj.vao);
        if (obj.vbo == 0) glGenBuffers(1, &obj.vbo);
        glBindVertexArray(obj.vao);
        glBindBuffer(GL_ARRAY_BUFFER, obj.vbo);
        glBufferData(GL_ARRAY_BUFFER,
                     static_cast<GLsizeiptr>(obj.vdata.size() * sizeof(float)),
                     obj.vdata.data(), GL_DYNAMIC_DRAW);

        const GLsizei stride = 11 * sizeof(float);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(0));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(3 * sizeof(float)));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(6 * sizeof(float)));
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(9 * sizeof(float)));

        if (!obj.indices.empty()) {
            if (obj.ebo == 0) glGenBuffers(1, &obj.ebo);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, obj.ebo);
            glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                         static_cast<GLsizeiptr>(obj.indices.size() * sizeof(uint32_t)),
                         obj.indices.data(), GL_DYNAMIC_DRAW);
        }
        glBindVertexArray(0);
        obj.gpu_dirty = false;
    }

    void upload_obj_tex(SceneObject& obj) {
        obj.tex_dirty = false;
        if (!obj.has_texture || obj.tex_image.isNull()) return;
        if (obj.tex_id == 0) glGenTextures(1, &obj.tex_id);
        glBindTexture(GL_TEXTURE_2D, obj.tex_id);
        QImage rgba = obj.tex_image.convertToFormat(QImage::Format_RGBA8888);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, rgba.width(), rgba.height(), 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, rgba.constBits());
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    void release_obj_gpu(SceneObject& obj) {
        if (obj.ebo) { glDeleteBuffers(1, &obj.ebo); obj.ebo = 0; }
        if (obj.vbo) { glDeleteBuffers(1, &obj.vbo); obj.vbo = 0; }
        if (obj.vao) { glDeleteVertexArrays(1, &obj.vao); obj.vao = 0; }
        if (obj.tex_id) { glDeleteTextures(1, &obj.tex_id); obj.tex_id = 0; }
    }

    // Z-buffered Blinn-Phong software rasterizer fallback (used only when headless without GLX/EGL)
    QImage software_render(int W, int H) const {
        QImage img(W, H, QImage::Format_RGBA8888);
        img.fill(QColor::fromRgbF(bg_[0], bg_[1], bg_[2], 1.0f));
        std::vector<float> zbuf(static_cast<size_t>(W * H), 1e9f);

        QMatrix4x4 view = make_view_matrix();
        QMatrix4x4 proj = make_proj_matrix(W, H);
        QMatrix4x4 vp = proj * view;

        auto put_px = [&](int x, int y, float z, float r, float g, float b) {
            if (x < 0 || x >= W || y < 0 || y >= H) return;
            size_t idx = static_cast<size_t>(y * W + x);
            if (z < zbuf[idx]) {
                zbuf[idx] = z;
                uint8_t* px = img.scanLine(y) + x * 4;
                px[0] = static_cast<uint8_t>(std::clamp(r, 0.0f, 1.0f) * 255.0f);
                px[1] = static_cast<uint8_t>(std::clamp(g, 0.0f, 1.0f) * 255.0f);
                px[2] = static_cast<uint8_t>(std::clamp(b, 0.0f, 1.0f) * 255.0f);
                px[3] = 255;
            }
        };

        auto draw_line_2d = [&](float x0, float y0, float z0, float x1, float y1, float z1,
                                QVector3D c0, QVector3D c1) {
            int steps = std::max(1, static_cast<int>(std::ceil(std::max(std::abs(x1 - x0), std::abs(y1 - y0)))));
            steps = std::min(steps, W + H);
            for (int s = 0; s <= steps; ++s) {
                float t = static_cast<float>(s) / static_cast<float>(steps);
                float x = x0 + (x1 - x0) * t;
                float y = y0 + (y1 - y0) * t;
                float z = z0 + (z1 - z0) * t;
                QVector3D c = c0 * (1.0f - t) + c1 * t;
                put_px(static_cast<int>(std::round(x)), static_cast<int>(std::round(y)), z, c.x(), c.y(), c.z());
            }
        };

        struct ProjVert {
            float sx, sy, sz;
            QVector3D wp, wn, col;
            float u, v;
            bool ok;
        };

        for (int id : order_) {
            auto it = objects_.find(id);
            if (it == objects_.end()) continue;
            const SceneObject& obj = *it->second;
            if (!obj.visible || obj.vertex_count == 0) continue;

            QMatrix4x4 mvp = vp * obj.model;
            QMatrix3x3 nmat = obj.model.normalMatrix();
            std::vector<ProjVert> pv(static_cast<size_t>(obj.vertex_count));
            for (int i = 0; i < obj.vertex_count; ++i) {
                const float* d = obj.vdata.data() + i * 11;
                QVector4D pos(d[0], d[1], d[2], 1.0f);
                QVector4D wp4 = obj.model * pos;
                QVector4D clip = mvp * pos;
                if (clip.w() <= 1e-4f) { pv[i].ok = false; continue; }
                float invw = 1.0f / clip.w();
                pv[i].sx = (clip.x() * invw * 0.5f + 0.5f) * static_cast<float>(W - 1);
                pv[i].sy = (0.5f - clip.y() * invw * 0.5f) * static_cast<float>(H - 1);
                pv[i].sz = clip.z() * invw;
                pv[i].wp = QVector3D(wp4.x(), wp4.y(), wp4.z());
                // Transform normal via normal matrix
                QVector3D n(d[3], d[4], d[5]);
                QVector3D wn(
                    nmat(0, 0) * n.x() + nmat(0, 1) * n.y() + nmat(0, 2) * n.z(),
                    nmat(1, 0) * n.x() + nmat(1, 1) * n.y() + nmat(1, 2) * n.z(),
                    nmat(2, 0) * n.x() + nmat(2, 1) * n.y() + nmat(2, 2) * n.z());
                pv[i].wn = wn.normalized();
                pv[i].col = obj.has_vertex_colors
                                ? QVector3D(d[6] * obj.base_color[0], d[7] * obj.base_color[1], d[8] * obj.base_color[2])
                                : QVector3D(obj.base_color[0], obj.base_color[1], obj.base_color[2]);
                pv[i].u = d[9];
                pv[i].v = d[10];
                pv[i].ok = (pv[i].sz >= -1.0f && pv[i].sz <= 1.0f);
            }

            if (obj.mode == DrawMode::Points) {
                int rad = std::max(0, static_cast<int>(obj.point_size * 0.5f));
                for (const auto& v : pv) {
                    if (!v.ok) continue;
                    int cx = static_cast<int>(std::round(v.sx));
                    int cy = static_cast<int>(std::round(v.sy));
                    for (int dy = -rad; dy <= rad; ++dy)
                        for (int dx = -rad; dx <= rad; ++dx)
                            put_px(cx + dx, cy + dy, v.sz, v.col.x(), v.col.y(), v.col.z());
                }
            } else if (obj.mode == DrawMode::Lines) {
                auto emit_line = [&](uint32_t i0, uint32_t i1) {
                    if (i0 >= pv.size() || i1 >= pv.size() || !pv[i0].ok || !pv[i1].ok) return;
                    draw_line_2d(pv[i0].sx, pv[i0].sy, pv[i0].sz, pv[i1].sx, pv[i1].sy, pv[i1].sz, pv[i0].col, pv[i1].col);
                };
                if (!obj.indices.empty()) {
                    for (size_t i = 0; i + 1 < obj.indices.size(); i += 2) emit_line(obj.indices[i], obj.indices[i + 1]);
                } else {
                    for (size_t i = 0; i + 1 < pv.size(); i += 2) emit_line(static_cast<uint32_t>(i), static_cast<uint32_t>(i + 1));
                }
            } else {
                auto shade_tri = [&](uint32_t i0, uint32_t i1, uint32_t i2) {
                    if (i0 >= pv.size() || i1 >= pv.size() || i2 >= pv.size()) return;
                    const auto &a = pv[i0], &b = pv[i1], &c = pv[i2];
                    if (!a.ok || !b.ok || !c.ok) return;
                    if (wireframe_) {
                        draw_line_2d(a.sx, a.sy, a.sz, b.sx, b.sy, b.sz, a.col, b.col);
                        draw_line_2d(b.sx, b.sy, b.sz, c.sx, c.sy, c.sz, b.col, c.col);
                        draw_line_2d(c.sx, c.sy, c.sz, a.sx, a.sy, a.sz, c.col, a.col);
                        return;
                    }
                    int minx = std::max(0, static_cast<int>(std::floor(std::min({a.sx, b.sx, c.sx}))));
                    int maxx = std::min(W - 1, static_cast<int>(std::ceil(std::max({a.sx, b.sx, c.sx}))));
                    int miny = std::max(0, static_cast<int>(std::floor(std::min({a.sy, b.sy, c.sy}))));
                    int maxy = std::min(H - 1, static_cast<int>(std::ceil(std::max({a.sy, b.sy, c.sy}))));
                    float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
                    if (std::abs(area) < 1e-4f) return;
                    float inv_area = 1.0f / area;

                    for (int y = miny; y <= maxy; ++y) {
                        for (int x = minx; x <= maxx; ++x) {
                            float px = static_cast<float>(x) + 0.5f;
                            float py = static_cast<float>(y) + 0.5f;
                            float w0 = ((b.sx - px) * (c.sy - py) - (b.sy - py) * (c.sx - px)) * inv_area;
                            float w1 = ((c.sx - px) * (a.sy - py) - (c.sy - py) * (a.sx - px)) * inv_area;
                            float w2 = 1.0f - w0 - w1;
                            if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) continue;
                            float z = w0 * a.sz + w1 * b.sz + w2 * c.sz;
                            size_t zidx = static_cast<size_t>(y * W + x);
                            if (z >= zbuf[zidx]) continue;

                            QVector3D albedo = a.col * w0 + b.col * w1 + c.col * w2;
                            if (obj.has_texture && !obj.tex_image.isNull()) {
                                float u = std::fmod(std::fmod(w0 * a.u + w1 * b.u + w2 * c.u, 1.0f) + 1.0f, 1.0f);
                                float v = std::fmod(std::fmod(w0 * a.v + w1 * b.v + w2 * c.v, 1.0f) + 1.0f, 1.0f);
                                int tx = std::clamp(static_cast<int>(u * (obj.tex_image.width() - 1)), 0, obj.tex_image.width() - 1);
                                int ty = std::clamp(static_cast<int>(v * (obj.tex_image.height() - 1)), 0, obj.tex_image.height() - 1);
                                QColor tc = obj.tex_image.pixelColor(tx, ty);
                                albedo = QVector3D(albedo.x() * tc.redF(), albedo.y() * tc.greenF(), albedo.z() * tc.blueF());
                            }
                            if (obj.unlit) {
                                put_px(x, y, z, albedo.x(), albedo.y(), albedo.z());
                                continue;
                            }
                            QVector3D wp = a.wp * w0 + b.wp * w1 + c.wp * w2;
                            QVector3D N = (a.wn * w0 + b.wn * w1 + c.wn * w2).normalized();
                            QVector3D V = (eye_ - wp).normalized();
                            if (QVector3D::dotProduct(N, V) < 0.0f) N = -N;
                            QVector3D L = (light_pos_ - wp).normalized();
                            QVector3D Hvec = (L + V).normalized();
                            float hemi = 0.5f * N.y() + 0.5f;
                            QVector3D amb_tint = QVector3D(0.45f, 0.42f, 0.50f) * (1.0f - hemi) +
                                                 QVector3D(0.95f, 0.98f, 1.05f) * hemi;
                            float diff = std::max(0.0f, QVector3D::dotProduct(N, L));
                            float spec = (diff > 0.0f) ? std::pow(std::max(0.0f, QVector3D::dotProduct(N, Hvec)), obj.shininess) : 0.0f;
                            QVector3D L2 = QVector3D(-light_pos_.x(), 0.5f * light_pos_.y() + 1.5f, -light_pos_.z()).normalized();
                            float fill = 0.22f * std::max(0.0f, QVector3D::dotProduct(N, L2));
                            QVector3D out_c = QVector3D(
                                ambient_ * amb_tint.x() * albedo.x() + (diff + fill) * light_color_.x() * albedo.x() + specular_ * spec * light_color_.x(),
                                ambient_ * amb_tint.y() * albedo.y() + (diff + fill) * light_color_.y() * albedo.y() + specular_ * spec * light_color_.y(),
                                ambient_ * amb_tint.z() * albedo.z() + (diff + fill) * light_color_.z() * albedo.z() + specular_ * spec * light_color_.z());
                            put_px(x, y, z, out_c.x(), out_c.y(), out_c.z());
                        }
                    }
                };
                if (!obj.indices.empty()) {
                    for (size_t i = 0; i + 2 < obj.indices.size(); i += 3)
                        shade_tri(obj.indices[i], obj.indices[i + 1], obj.indices[i + 2]);
                } else {
                    for (size_t i = 0; i + 2 < pv.size(); i += 3)
                        shade_tri(static_cast<uint32_t>(i), static_cast<uint32_t>(i + 1), static_cast<uint32_t>(i + 2));
                }
            }
        }
        return img;
    }

    int req_w_ = 640, req_h_ = 480;
    bool gl_ready_ = false;
    bool shader_dirty_ = false;
    std::string custom_vert_;
    std::string custom_frag_;
    std::unique_ptr<QOpenGLShaderProgram> shader_;
    std::unordered_map<std::string, CustomUniform> custom_uniforms_;

    // Camera state
    float yaw_ = 35.0f;
    float pitch_ = 25.0f;
    float dist_ = 6.5f;
    bool use_orbit_ = true;
    QVector3D eye_{3.5f, 2.8f, 4.5f};
    QVector3D target_{0.0f, 0.0f, 0.0f};
    QVector3D up_{0.0f, 1.0f, 0.0f};
    float fov_ = 45.0f;
    float near_p_ = 0.05f;
    float far_p_ = 200.0f;

    // Mouse interaction
    QPointF last_mouse_;
    Qt::MouseButton mouse_btn_ = Qt::NoButton;
    bool shift_held_ = false;

    // Lighting & render state
    std::array<float, 3> bg_ = {0.07f, 0.09f, 0.14f};
    QVector3D light_pos_{6.0f, 9.0f, 7.0f};
    QVector3D light_color_{1.0f, 0.98f, 0.95f};
    float ambient_ = 0.28f;
    float specular_ = 0.45f;
    float default_shininess_ = 48.0f;
    bool wireframe_ = false;

    // Scene objects
    int next_id_ = 1;
    std::vector<int> order_;
    std::unordered_map<int, std::unique_ptr<SceneObject>> objects_;
};

LiTorchGL3D* unwrap_gl3d(const Val& v, const char* ctx) {
    auto* w = unwrap_qobj<QWidget>(v, ctx);
    auto* g = dynamic_cast<LiTorchGL3D*>(w);
    if (!g) throw LispError(std::string(ctx) + ": expected Scene3D widget");
    return g;
}

}  // namespace

}  // namespace litorch_gl3d

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    using namespace litorch;
    using namespace litorch_gl3d;

    auto def = [&](const char* name, BuiltinFn fn) {
        litorch::ffi::register_raw(env, name, std::move(fn));
    };

    // (gl3d-new [w=640] [h=480])
    def("gl3d-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!QApplication::instance()) {
            throw LispError("gl3d-new: Qt Application not initialized — load lib/gui.scm first");
        }
        int w = (args.size() >= 1) ? static_cast<int>(args[0].as_number()) : 640;
        int h = (args.size() >= 2) ? static_cast<int>(args[1].as_number()) : 480;
        return wrap_qobj(new LiTorchGL3D(w, h), "LiTorchGL3D");
    });

    // Camera & scene settings
    def("gl3d-set-orbit!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-set-orbit!");
        float yaw = static_cast<float>(args.at(1).as_number());
        float pitch = static_cast<float>(args.at(2).as_number());
        float dist = static_cast<float>(args.at(3).as_number());
        QVector3D tgt = (args.size() >= 5) ? parse_vec3(args[4], "gl3d-set-orbit! target") : QVector3D(0, 0, 0);
        g->set_orbit(yaw, pitch, dist, tgt);
        return Val::make_void();
    });
    def("gl3d-orbit-delta!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-orbit-delta!");
        float dyaw = static_cast<float>(args.at(1).as_number());
        float dpitch = (args.size() >= 3) ? static_cast<float>(args[2].as_number()) : 0.0f;
        g->orbit_delta(dyaw, dpitch);
        return Val::make_void();
    });
    def("gl3d-set-camera!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-set-camera!");
        QVector3D eye = parse_vec3(args.at(1), "gl3d-set-camera! eye");
        QVector3D tgt = (args.size() >= 3) ? parse_vec3(args[2], "gl3d-set-camera! target") : QVector3D(0, 0, 0);
        QVector3D up  = (args.size() >= 4) ? parse_vec3(args[3], "gl3d-set-camera! up") : QVector3D(0, 1, 0);
        g->set_camera(eye, tgt, up);
        return Val::make_void();
    });
    def("gl3d-set-perspective!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-set-perspective!");
        float fov = static_cast<float>(args.at(1).as_number());
        float np  = (args.size() >= 3) ? static_cast<float>(args[2].as_number()) : 0.05f;
        float fp  = (args.size() >= 4) ? static_cast<float>(args[3].as_number()) : 200.0f;
        g->set_perspective(fov, np, fp);
        return Val::make_void();
    });
    def("gl3d-set-bg!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-set-bg!");
        if (args.size() >= 4) {
            g->set_bg(static_cast<float>(args[1].as_number()),
                      static_cast<float>(args[2].as_number()),
                      static_cast<float>(args[3].as_number()));
        } else {
            auto c = parse_rgba(args.at(1), {0.07f, 0.09f, 0.14f, 1.0f});
            g->set_bg(c[0], c[1], c[2]);
        }
        return Val::make_void();
    });
    def("gl3d-set-light!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-set-light!");
        QVector3D pos = parse_vec3(args.at(1), "gl3d-set-light! pos");
        auto col = (args.size() >= 3) ? parse_rgba(args[2], {1.0f, 0.98f, 0.95f, 1.0f}) : std::array<float, 4>{1.0f, 0.98f, 0.95f, 1.0f};
        float amb = (args.size() >= 4) ? static_cast<float>(args[3].as_number()) : 0.28f;
        float spc = (args.size() >= 5) ? static_cast<float>(args[4].as_number()) : 0.45f;
        float shi = (args.size() >= 6) ? static_cast<float>(args[5].as_number()) : 48.0f;
        g->set_light(pos, QVector3D(col[0], col[1], col[2]), amb, spc, shi);
        return Val::make_void();
    });
    def("gl3d-set-wireframe!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_gl3d(args.at(0), "gl3d-set-wireframe!")->set_wireframe(args.at(1).is_truthy());
        return Val::make_void();
    });

    // Adding objects: (gl3d-add-object! scene mode verts normals colors uvs indices base-color [unlit?] [size])
    def("gl3d-add-object!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-add-object!");
        std::string mstr = args.at(1).is_symbol() ? args.at(1).as_symbol()->name()
                                                  : args.at(1).as_string()->value();
        auto obj = std::make_unique<SceneObject>();
        if (mstr == "triangles") obj->mode = DrawMode::Triangles;
        else if (mstr == "lines") obj->mode = DrawMode::Lines;
        else if (mstr == "points") obj->mode = DrawMode::Points;
        else throw LispError("gl3d-add-object!: mode must be 'triangles, 'lines, or 'points");

        if (!args.at(2).is_tensor()) throw LispError("gl3d-add-object!: vertices must be a [N, 3] tensor");
        Val normals = (args.size() >= 4) ? args[3] : Val::make_bool(false);
        Val colors  = (args.size() >= 5) ? args[4] : Val::make_bool(false);
        Val uvs     = (args.size() >= 6) ? args[5] : Val::make_bool(false);
        Val indices = (args.size() >= 7) ? args[6] : Val::make_bool(false);
        pack_object_geometry(*obj, args.at(2).as_tensor()->tensor(), normals, colors, uvs, indices);

        if (args.size() >= 8) obj->base_color = parse_rgba(args[7], obj->base_color);
        if (args.size() >= 9) obj->unlit = args[8].is_truthy();
        if (args.size() >= 10 && args[9].is_number()) {
            float sz = static_cast<float>(args[9].as_number());
            obj->point_size = sz;
            obj->line_width = sz;
        }
        return Val::make_int(g->add_object(std::move(obj)));
    });

    // Live updates
    def("gl3d-update-vertices!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-update-vertices!");
        auto* obj = g->find_object(static_cast<int>(args.at(1).as_int()), "gl3d-update-vertices!");
        if (!args.at(2).is_tensor()) throw LispError("gl3d-update-vertices!: expected [N,3] tensor");
        Val normals = (args.size() >= 4) ? args[3] : Val::make_bool(false);
        Val colors  = (args.size() >= 5) ? args[4] : Val::make_bool(false);
        Val uvs     = (args.size() >= 6) ? args[5] : Val::make_bool(false);
        // Preserve existing indices if not replaced
        std::vector<uint32_t> saved_idx = obj->indices;
        Val idx_arg = (args.size() >= 7) ? args[6] : Val::make_bool(false);
        pack_object_geometry(*obj, args.at(2).as_tensor()->tensor(), normals, colors, uvs, idx_arg);
        if (!idx_arg.is_tensor() && !saved_idx.empty()) obj->indices = std::move(saved_idx);
        g->update();
        return Val::make_void();
    });
    def("gl3d-set-transform!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-set-transform!");
        auto* obj = g->find_object(static_cast<int>(args.at(1).as_int()), "gl3d-set-transform!");
        QVector3D pos = (args.size() >= 3 && !args[2].is_bool()) ? parse_vec3(args[2], "pos") : QVector3D(0, 0, 0);
        QVector3D rot = (args.size() >= 4 && !args[3].is_bool()) ? parse_vec3(args[3], "rot") : QVector3D(0, 0, 0);
        QVector3D scl = (args.size() >= 5 && !args[4].is_bool())
                            ? (args[4].is_number() ? QVector3D(static_cast<float>(args[4].as_number()),
                                                               static_cast<float>(args[4].as_number()),
                                                               static_cast<float>(args[4].as_number()))
                                                   : parse_vec3(args[4], "scale"))
                            : QVector3D(1, 1, 1);
        QMatrix4x4 m;
        m.translate(pos);
        m.rotate(rot.y(), 0, 1, 0);
        m.rotate(rot.x(), 1, 0, 0);
        m.rotate(rot.z(), 0, 0, 1);
        m.scale(scl);
        obj->model = m;
        g->update();
        return Val::make_void();
    });
    def("gl3d-set-matrix!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-set-matrix!");
        auto* obj = g->find_object(static_cast<int>(args.at(1).as_int()), "gl3d-set-matrix!");
        if (!args.at(2).is_tensor()) throw LispError("gl3d-set-matrix!: expected [4, 4] tensor");
        obj->model = tensor_to_mat4(args.at(2).as_tensor()->tensor(), "gl3d-set-matrix!");
        g->update();
        return Val::make_void();
    });
    def("gl3d-set-color!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-set-color!");
        auto* obj = g->find_object(static_cast<int>(args.at(1).as_int()), "gl3d-set-color!");
        obj->base_color = parse_rgba(args.at(2), obj->base_color);
        g->update();
        return Val::make_void();
    });
    def("gl3d-set-visible!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-set-visible!");
        auto* obj = g->find_object(static_cast<int>(args.at(1).as_int()), "gl3d-set-visible!");
        obj->visible = args.at(2).is_truthy();
        g->update();
        return Val::make_void();
    });
    def("gl3d-set-texture!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-set-texture!");
        auto* obj = g->find_object(static_cast<int>(args.at(1).as_int()), "gl3d-set-texture!");
        if (args.at(2).is_tensor()) {
            obj->tex_image = tensor_to_rgba_qimage(args.at(2).as_tensor()->tensor());
            obj->has_texture = true;
            obj->tex_dirty = true;
        } else if (args.at(2).is_string()) {
            QImage img(QString::fromStdString(args.at(2).as_string()->value()));
            if (img.isNull()) throw LispError("gl3d-set-texture!: failed to load image");
            obj->tex_image = img.convertToFormat(QImage::Format_RGBA8888);
            obj->has_texture = true;
            obj->tex_dirty = true;
        } else {
            obj->has_texture = false;
        }
        g->update();
        return Val::make_void();
    });
    def("gl3d-remove!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_gl3d(args.at(0), "gl3d-remove!")->remove_object(static_cast<int>(args.at(1).as_int()));
        return Val::make_void();
    });
    def("gl3d-clear!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_gl3d(args.at(0), "gl3d-clear!")->clear_objects();
        return Val::make_void();
    });

    // Custom GLSL shaders & uniforms
    def("gl3d-set-shader!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-set-shader!");
        if (args.size() == 2 && (args[1].is_bool() || args[1].is_nil())) {
            g->clear_custom_shader();
        } else {
            g->set_custom_shader(args.at(1).as_string()->value(), args.at(2).as_string()->value());
        }
        return Val::make_void();
    });
    def("gl3d-set-uniform!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_gl3d(args.at(0), "gl3d-set-uniform!");
        std::string uname = args.at(1).is_symbol() ? args.at(1).as_symbol()->name()
                                                   : args.at(1).as_string()->value();
        CustomUniform u;
        if (args.at(2).is_number()) {
            u.kind = CustomUniform::Float;
            u.f = static_cast<float>(args.at(2).as_number());
        } else if (args.at(2).is_tensor() && args.at(2).as_tensor()->tensor().numel() == 16) {
            u.kind = CustomUniform::Mat4;
            u.m4 = tensor_to_mat4(args.at(2).as_tensor()->tensor(), "gl3d-set-uniform!");
        } else {
            u.kind = CustomUniform::Vec3;
            u.v3 = parse_vec3(args.at(2), "gl3d-set-uniform!");
        }
        g->set_uniform(uname, u);
        return Val::make_void();
    });

    // Framebuffer capture -> PyTorch Tensor [H, W, 4] uint8 and PNG save
    def("gl3d->tensor", [](const std::vector<Val>& args, EnvObj*) -> Val {
        QImage img = unwrap_gl3d(args.at(0), "gl3d->tensor")->render_to_qimage();
        QImage rgba = img.convertToFormat(QImage::Format_RGBA8888);
        int h = rgba.height(), w = rgba.width();
        torch::Tensor t = torch::empty({h, w, 4}, torch::kUInt8);
        uint8_t* dst = t.data_ptr<uint8_t>();
        for (int y = 0; y < h; ++y) {
            std::memcpy(dst + y * w * 4, rgba.constScanLine(y), static_cast<size_t>(w * 4));
        }
        return make_tensor(std::move(t));
    });
    def("gl3d-save!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        QImage img = unwrap_gl3d(args.at(0), "gl3d-save!")->render_to_qimage();
        return Val::make_bool(img.save(QString::fromStdString(args.at(1).as_string()->value())));
    });

    // Fast Wavefront .obj loader -> (list verts normals uvs indices)
    def("gl3d-load-obj", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::string path = args.at(0).as_string()->value();
        std::ifstream ifs(path);
        if (!ifs) throw LispError("gl3d-load-obj: cannot open " + path);

        std::vector<std::array<float, 3>> pos_pool;
        std::vector<std::array<float, 3>> norm_pool;
        std::vector<std::array<float, 2>> uv_pool;

        std::vector<float> out_pos;
        std::vector<float> out_norm;
        std::vector<float> out_uv;
        std::vector<int64_t> out_idx;
        std::unordered_map<std::string, int64_t> dedup;
        bool has_any_norm = false;

        auto resolve_idx = [](int idx, size_t n) -> int {
            if (idx > 0) return idx - 1;
            if (idx < 0) return static_cast<int>(n) + idx;
            return -1;
        };

        auto emit_corner = [&](const std::string& tok) -> int64_t {
            auto it = dedup.find(tok);
            if (it != dedup.end()) return it->second;
            int vi = 0, ti = 0, ni = 0;
            size_t s1 = tok.find('/');
            if (s1 == std::string::npos) {
                vi = std::stoi(tok);
            } else {
                vi = std::stoi(tok.substr(0, s1));
                size_t s2 = tok.find('/', s1 + 1);
                if (s2 == std::string::npos) {
                    if (s1 + 1 < tok.size()) ti = std::stoi(tok.substr(s1 + 1));
                } else {
                    if (s2 > s1 + 1) ti = std::stoi(tok.substr(s1 + 1, s2 - s1 - 1));
                    if (s2 + 1 < tok.size()) ni = std::stoi(tok.substr(s2 + 1));
                }
            }
            int p_i = resolve_idx(vi, pos_pool.size());
            int t_i = resolve_idx(ti, uv_pool.size());
            int n_i = resolve_idx(ni, norm_pool.size());
            if (p_i < 0 || static_cast<size_t>(p_i) >= pos_pool.size()) {
                throw LispError("gl3d-load-obj: vertex index out of range in " + path);
            }
            const auto& p = pos_pool[p_i];
            out_pos.push_back(p[0]);
            out_pos.push_back(p[1]);
            out_pos.push_back(p[2]);
            if (n_i >= 0 && static_cast<size_t>(n_i) < norm_pool.size()) {
                has_any_norm = true;
                const auto& n = norm_pool[n_i];
                out_norm.push_back(n[0]);
                out_norm.push_back(n[1]);
                out_norm.push_back(n[2]);
            } else {
                out_norm.push_back(0.0f);
                out_norm.push_back(0.0f);
                out_norm.push_back(0.0f);
            }
            if (t_i >= 0 && static_cast<size_t>(t_i) < uv_pool.size()) {
                const auto& uv = uv_pool[t_i];
                out_uv.push_back(uv[0]);
                out_uv.push_back(uv[1]);
            } else {
                out_uv.push_back(0.0f);
                out_uv.push_back(0.0f);
            }
            int64_t new_id = static_cast<int64_t>(out_pos.size() / 3 - 1);
            dedup[tok] = new_id;
            return new_id;
        };

        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string tag;
            iss >> tag;
            if (tag == "v") {
                float x = 0, y = 0, z = 0;
                iss >> x >> y >> z;
                pos_pool.push_back({x, y, z});
            } else if (tag == "vn") {
                float x = 0, y = 0, z = 0;
                iss >> x >> y >> z;
                norm_pool.push_back({x, y, z});
            } else if (tag == "vt") {
                float u = 0, v = 0;
                iss >> u >> v;
                uv_pool.push_back({u, v});
            } else if (tag == "f") {
                std::vector<int64_t> poly;
                std::string tok;
                while (iss >> tok) poly.push_back(emit_corner(tok));
                for (size_t i = 1; i + 1 < poly.size(); ++i) {
                    out_idx.push_back(poly[0]);
                    out_idx.push_back(poly[i]);
                    out_idx.push_back(poly[i + 1]);
                }
            }
        }

        int64_t nv = static_cast<int64_t>(out_pos.size() / 3);
        int64_t ni = static_cast<int64_t>(out_idx.size());

        // Compute smooth vertex normals if .obj omitted vn
        if (!has_any_norm && nv > 0 && ni >= 3) {
            for (size_t k = 0; k + 2 < out_idx.size(); k += 3) {
                int64_t i0 = out_idx[k], i1 = out_idx[k + 1], i2 = out_idx[k + 2];
                QVector3D p0(out_pos[i0 * 3], out_pos[i0 * 3 + 1], out_pos[i0 * 3 + 2]);
                QVector3D p1(out_pos[i1 * 3], out_pos[i1 * 3 + 1], out_pos[i1 * 3 + 2]);
                QVector3D p2(out_pos[i2 * 3], out_pos[i2 * 3 + 1], out_pos[i2 * 3 + 2]);
                QVector3D fn = QVector3D::crossProduct(p1 - p0, p2 - p0);
                for (int64_t idx : {i0, i1, i2}) {
                    out_norm[idx * 3 + 0] += fn.x();
                    out_norm[idx * 3 + 1] += fn.y();
                    out_norm[idx * 3 + 2] += fn.z();
                }
            }
            for (int64_t i = 0; i < nv; ++i) {
                QVector3D n(out_norm[i * 3], out_norm[i * 3 + 1], out_norm[i * 3 + 2]);
                float len = n.length();
                if (len > 1e-8f) {
                    n /= len;
                    out_norm[i * 3 + 0] = n.x();
                    out_norm[i * 3 + 1] = n.y();
                    out_norm[i * 3 + 2] = n.z();
                } else {
                    out_norm[i * 3 + 1] = 1.0f;
                }
            }
        }

        torch::Tensor vt = torch::empty({nv, 3}, torch::kFloat32);
        torch::Tensor nt = torch::empty({nv, 3}, torch::kFloat32);
        torch::Tensor uvt = torch::empty({nv, 2}, torch::kFloat32);
        torch::Tensor it = torch::empty({ni}, torch::kInt64);
        if (nv > 0) {
            std::memcpy(vt.data_ptr<float>(), out_pos.data(), out_pos.size() * sizeof(float));
            std::memcpy(nt.data_ptr<float>(), out_norm.data(), out_norm.size() * sizeof(float));
            std::memcpy(uvt.data_ptr<float>(), out_uv.data(), out_uv.size() * sizeof(float));
        }
        if (ni > 0) {
            std::memcpy(it.data_ptr<int64_t>(), out_idx.data(), out_idx.size() * sizeof(int64_t));
        }
        return vec_to_list({make_tensor(std::move(vt)),
                            make_tensor(std::move(nt)),
                            make_tensor(std::move(uvt)),
                            make_tensor(std::move(it))});
    });
}
