// src/opencsg_ext.cpp — Native C++17 OpenCSG 1.8.2 + Qt 6 Hardware CSG Rendering Extension
//
// Provides:
//   - `LiTorchCSGWidget` (a Qt 6 `QOpenGLWidget` subclass) embedding real-time hardware
//     OpenCSG (Goldfeather / SCS depth-stencil CSG) directly inside any LiTorch Qt 6 GUI
//     and non-blocking Live REPL.
//   - Direct PyTorch Tensor geometry ingestion (`[V, 3]` float32 vertices/normals, `[T, 3]` indices)
//   - Interactive mouse Orbit / Pan / Zoom camera + floor grid + RGB axes + wireframe toggle
//   - Pixel-exact C++17 CSG ray-interval software renderer fallback for headless / offscreen capture
//   - Vectorized CSG ray-casting returning PyTorch tensors (hit mask, distances, surface normals)
//   - Direct binary STL export + CSG Surface-Nets watertight STL mesh extraction for 3D printing!
//
// Build: `./scripts/setup_opencsg.sh` or `make opencsg` -> `build/liblitorch_opencsg.so`

#include "litorch_ffi.hpp"
#include "qt_handle.hpp"

#include <opencsg.h>

#include <QApplication>
#include <QImage>
#include <QMatrix4x4>
#include <QMouseEvent>
#include <QOpenGLWidget>
#include <QSurfaceFormat>
#include <QVector3D>
#include <QVector4D>
#include <QWheelEvent>

#include <GL/gl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace litorch_opencsg {

using namespace litorch;
using litorch_qt::unwrap_qobj;
using litorch_qt::wrap_qobj;

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3() = default;
    Vec3(float a, float b, float c) : x(a), y(b), z(c) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
};

inline float dot3(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const Vec3& a) { return std::sqrt(dot3(a, a)); }
inline Vec3 norm3(const Vec3& a) {
    float l = len3(a);
    return (l > 1e-12f) ? (a * (1.0f / l)) : Vec3{0, 1, 0};
}

// ==================== OpenCSG Mesh Primitive ====================

class MeshPrimitive : public OpenCSG::Primitive {
public:
    std::vector<float> pos;        // 3 * V
    std::vector<float> norm;       // 3 * V (outward normals)
    std::vector<float> neg_norm;   // 3 * V (inward normals for subtracted cavities)
    std::vector<uint32_t> idx;     // 3 * T
    float color[3] = {0.35f, 0.65f, 0.92f};
    Vec3 bmin{1e30f, 1e30f, 1e30f};
    Vec3 bmax{-1e30f, -1e30f, -1e30f};

    MeshPrimitive(OpenCSG::Operation op, unsigned int convexity,
                  std::vector<float>&& p, std::vector<float>&& n, std::vector<uint32_t>&& ix,
                  float r, float g, float b)
        : OpenCSG::Primitive(op, convexity),
          pos(std::move(p)), norm(std::move(n)), idx(std::move(ix)) {
        color[0] = r; color[1] = g; color[2] = b;
        neg_norm.resize(norm.size());
        for (size_t i = 0; i < norm.size(); ++i) neg_norm[i] = -norm[i];
        size_t nv = pos.size() / 3;
        for (size_t i = 0; i < nv; ++i) {
            float x = pos[3 * i + 0], y = pos[3 * i + 1], z = pos[3 * i + 2];
            bmin.x = std::min(bmin.x, x); bmax.x = std::max(bmax.x, x);
            bmin.y = std::min(bmin.y, y); bmax.y = std::max(bmax.y, y);
            bmin.z = std::min(bmin.z, z); bmax.z = std::max(bmax.z, z);
        }
    }

    // OpenCSG depth/stencil pass: transmit vertex positions ONLY (never touch color/matrices)
    void render() override {
        if (idx.empty()) return;
        glEnableClientState(GL_VERTEX_ARRAY);
        glVertexPointer(3, GL_FLOAT, 0, pos.data());
        glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(idx.size()), GL_UNSIGNED_INT, idx.data());
        glDisableClientState(GL_VERTEX_ARRAY);
    }

    // Color shading pass (called with GL_EQUAL depth test after OpenCSG::render)
    void renderShaded(bool wireframe) const {
        if (idx.empty()) return;
        const bool sub = (getOperation() == OpenCSG::Subtraction);
        glColor3f(color[0], color[1], color[2]);
        glEnableClientState(GL_VERTEX_ARRAY);
        glEnableClientState(GL_NORMAL_ARRAY);
        glVertexPointer(3, GL_FLOAT, 0, pos.data());
        glNormalPointer(GL_FLOAT, 0, sub ? neg_norm.data() : norm.data());
        if (wireframe) glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
        if (sub) glFrontFace(GL_CW);
        glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(idx.size()), GL_UNSIGNED_INT, idx.data());
        if (sub) glFrontFace(GL_CCW);
        if (wireframe) glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        glDisableClientState(GL_NORMAL_ARRAY);
        glDisableClientState(GL_VERTEX_ARRAY);
    }

    // Compute projected NDC bounding box for OpenCSG scissor optimization
    void updateNdcBounds(const QMatrix4x4& mvp) {
        if (bmin.x > bmax.x) {
            setBoundingBox(-1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f);
            return;
        }
        float minx = 1e30f, miny = 1e30f, minz = 1e30f;
        float maxx = -1e30f, maxy = -1e30f, maxz = -1e30f;
        for (int cx = 0; cx < 2; ++cx) {
            for (int cy = 0; cy < 2; ++cy) {
                for (int cz = 0; cz < 2; ++cz) {
                    QVector4D p(cx ? bmax.x : bmin.x, cy ? bmax.y : bmin.y, cz ? bmax.z : bmin.z, 1.0f);
                    QVector4D q = mvp * p;
                    if (q.w() <= 1e-4f) {
                        setBoundingBox(-1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f);
                        return;
                    }
                    float invw = 1.0f / q.w();
                    float nx = q.x() * invw, ny = q.y() * invw, nz = q.z() * invw;
                    minx = std::min(minx, nx); maxx = std::max(maxx, nx);
                    miny = std::min(miny, ny); maxy = std::max(maxy, ny);
                    minz = std::min(minz, nz); maxz = std::max(maxz, nz);
                }
            }
        }
        setBoundingBox(std::max(-1.0f, minx), std::max(-1.0f, miny), std::max(-1.0f, minz),
                       std::min(1.0f, maxx),  std::min(1.0f, maxy),  std::min(1.0f, maxz));
    }
};

// ==================== Exact 1D Ray-Interval CSG Evaluator ====================
// Used for headless/offscreen CSG rendering, vectorized ray-casting, and STL extraction!

struct SurfaceHit {
    float t;
    Vec3 normal;
    float color[3];
};

struct Interval {
    float t0, t1;
    Vec3 n0, n1;
    float c0[3], c1[3];
};

inline bool ray_aabb_hit(const Vec3& o, const Vec3& inv_d, const Vec3& bmin, const Vec3& bmax) {
    float t1 = (bmin.x - o.x) * inv_d.x, t2 = (bmax.x - o.x) * inv_d.x;
    float tmin = std::min(t1, t2), tmax = std::max(t1, t2);
    t1 = (bmin.y - o.y) * inv_d.y; t2 = (bmax.y - o.y) * inv_d.y;
    tmin = std::max(tmin, std::min(t1, t2)); tmax = std::min(tmax, std::max(t1, t2));
    t1 = (bmin.z - o.z) * inv_d.z; t2 = (bmax.z - o.z) * inv_d.z;
    tmin = std::max(tmin, std::min(t1, t2)); tmax = std::min(tmax, std::max(t1, t2));
    return tmax >= std::max(tmin, 0.0f);
}

// Compute sorted solid intervals [t_in, t_out] of ray (o + t*d) intersecting closed MeshPrimitive
void intersect_primitive_intervals(const MeshPrimitive& prim, const Vec3& o, const Vec3& d,
                                   const Vec3& inv_d, std::vector<Interval>& out) {
    out.clear();
    if (prim.idx.empty() || !ray_aabb_hit(o, inv_d, prim.bmin, prim.bmax)) return;

    struct RawHit { float t; Vec3 n; bool entering; };
    std::vector<RawHit> hits;
    const size_t ntri = prim.idx.size() / 3;
    const float* P = prim.pos.data();
    const float* N = prim.norm.data();
    const uint32_t* I = prim.idx.data();

    for (size_t ti = 0; ti < ntri; ++ti) {
        uint32_t i0 = I[3 * ti + 0], i1 = I[3 * ti + 1], i2 = I[3 * ti + 2];
        Vec3 v0(P[3 * i0], P[3 * i0 + 1], P[3 * i0 + 2]);
        Vec3 v1(P[3 * i1], P[3 * i1 + 1], P[3 * i1 + 2]);
        Vec3 v2(P[3 * i2], P[3 * i2 + 1], P[3 * i2 + 2]);
        Vec3 e1 = v1 - v0, e2 = v2 - v0;
        Vec3 pvec = cross3(d, e2);
        float det = dot3(e1, pvec);
        if (std::fabs(det) < 1e-9f) continue;
        float inv_det = 1.0f / det;
        Vec3 tvec = o - v0;
        float u = dot3(tvec, pvec) * inv_det;
        if (u < -1e-6f || u > 1.0f + 1e-6f) continue;
        Vec3 qvec = cross3(tvec, e1);
        float v = dot3(d, qvec) * inv_det;
        if (v < -1e-6f || u + v > 1.0f + 1e-6f) continue;
        float t = dot3(e2, qvec) * inv_det;
        float w = 1.0f - u - v;
        Vec3 n0(N[3 * i0], N[3 * i0 + 1], N[3 * i0 + 2]);
        Vec3 n1(N[3 * i1], N[3 * i1 + 1], N[3 * i1 + 2]);
        Vec3 n2(N[3 * i2], N[3 * i2 + 1], N[3 * i2 + 2]);
        Vec3 n = norm3(n0 * w + n1 * u + n2 * v);
        Vec3 face_n = cross3(e1, e2);
        bool entering = (dot3(d, face_n) < 0.0f);
        hits.push_back({t, n, entering});
    }
    if (hits.empty()) return;
    std::sort(hits.begin(), hits.end(), [](const RawHit& a, const RawHit& b) { return a.t < b.t; });

    // Deduplicate grazing edge hits with identical t and same orientation
    std::vector<RawHit> clean;
    clean.reserve(hits.size());
    for (const auto& h : hits) {
        if (!clean.empty() && std::fabs(h.t - clean.back().t) < 1e-5f && h.entering == clean.back().entering) {
            continue;
        }
        clean.push_back(h);
    }

    // Pair enter/exit transitions into intervals
    int depth = 0;
    bool have_start = false;
    float t0 = -1e30f;
    Vec3 n0{0, 1, 0};
    // If first hit is an exit, ray started inside the solid
    if (!clean.empty() && !clean[0].entering) {
        depth = 1;
        have_start = true;
        t0 = -1e30f;
        n0 = -d;
    }
    for (const auto& h : clean) {
        if (h.entering) {
            if (depth == 0) {
                t0 = h.t;
                n0 = h.n;
                have_start = true;
            }
            ++depth;
        } else {
            if (depth > 0) --depth;
            if (depth == 0 && have_start) {
                if (h.t > t0 + 1e-6f) {
                    Interval iv;
                    iv.t0 = t0; iv.t1 = h.t;
                    iv.n0 = n0; iv.n1 = h.n;
                    std::memcpy(iv.c0, prim.color, sizeof(iv.c0));
                    std::memcpy(iv.c1, prim.color, sizeof(iv.c1));
                    out.push_back(iv);
                }
                have_start = false;
            }
        }
    }
}

void interval_intersect(const std::vector<Interval>& A, const std::vector<Interval>& B, std::vector<Interval>& out) {
    out.clear();
    for (const auto& a : A) {
        for (const auto& b : B) {
            float lo = std::max(a.t0, b.t0);
            float hi = std::min(a.t1, b.t1);
            if (hi > lo + 1e-6f) {
                Interval iv;
                iv.t0 = lo; iv.t1 = hi;
                if (a.t0 >= b.t0) { iv.n0 = a.n0; std::memcpy(iv.c0, a.c0, 12); }
                else              { iv.n0 = b.n0; std::memcpy(iv.c0, b.c0, 12); }
                if (a.t1 <= b.t1) { iv.n1 = a.n1; std::memcpy(iv.c1, a.c1, 12); }
                else              { iv.n1 = b.n1; std::memcpy(iv.c1, b.c1, 12); }
                out.push_back(iv);
            }
        }
    }
}

void interval_subtract(const std::vector<Interval>& A, const std::vector<Interval>& B, std::vector<Interval>& out) {
    out = A;
    std::vector<Interval> next;
    for (const auto& b : B) {
        next.clear();
        for (const auto& a : out) {
            if (b.t1 <= a.t0 + 1e-6f || b.t0 >= a.t1 - 1e-6f) {
                next.push_back(a);
                continue;
            }
            if (b.t0 > a.t0 + 1e-6f) {
                Interval left = a;
                left.t1 = b.t0;
                left.n1 = -b.n0;
                std::memcpy(left.c1, b.c0, 12);
                next.push_back(left);
            }
            if (b.t1 < a.t1 - 1e-6f) {
                Interval right = a;
                right.t0 = b.t1;
                right.n0 = -b.n1;  // cavity surface normal faces inward (negated exit normal!)
                std::memcpy(right.c0, b.c1, 12);
                next.push_back(right);
            }
        }
        out.swap(next);
        if (out.empty()) break;
    }
}

using ProductVec = std::vector<std::unique_ptr<MeshPrimitive>>;

bool raycast_csg_scene(const std::vector<ProductVec>& products, const Vec3& o, const Vec3& d, SurfaceHit& best) {
    Vec3 inv_d(std::fabs(d.x) > 1e-12f ? 1.0f / d.x : 1e12f,
               std::fabs(d.y) > 1e-12f ? 1.0f / d.y : 1e12f,
               std::fabs(d.z) > 1e-12f ? 1.0f / d.z : 1e12f);
    bool found = false;
    best.t = 1e30f;
    std::vector<Interval> acc, cur, tmp;

    for (const auto& prod : products) {
        if (prod.empty()) continue;
        bool initialized = false;
        acc.clear();
        // Intersected primitives first
        for (const auto& p : prod) {
            if (p->getOperation() != OpenCSG::Intersection) continue;
            intersect_primitive_intervals(*p, o, d, inv_d, cur);
            if (!initialized) {
                acc.swap(cur);
                initialized = true;
            } else {
                interval_intersect(acc, cur, tmp);
                acc.swap(tmp);
            }
            if (acc.empty()) break;
        }
        if (!initialized || acc.empty()) continue;
        // Subtracted primitives
        for (const auto& p : prod) {
            if (p->getOperation() != OpenCSG::Subtraction) continue;
            intersect_primitive_intervals(*p, o, d, inv_d, cur);
            if (!cur.empty()) {
                interval_subtract(acc, cur, tmp);
                acc.swap(tmp);
                if (acc.empty()) break;
            }
        }
        for (const auto& iv : acc) {
            if (iv.t0 > 1e-4f && iv.t0 < best.t) {
                best.t = iv.t0;
                best.normal = iv.n0;
                std::memcpy(best.color, iv.c0, 12);
                found = true;
                break;
            }
        }
    }
    return found;
}

// Exact point-in-CSG test via ray parity (used for CSG Surface-Nets STL extraction!)
bool point_in_csg(const std::vector<ProductVec>& products, const Vec3& pt) {
    // Slightly perturbed ray direction avoids axis-aligned triangle edges
    static const Vec3 dir = norm3(Vec3(0.57735f, 0.71321f, 0.39762f));
    static const Vec3 inv_d(1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z);
    std::vector<Interval> acc, cur, tmp;

    for (const auto& prod : products) {
        if (prod.empty()) continue;
        bool initialized = false;
        acc.clear();
        for (const auto& p : prod) {
            if (p->getOperation() != OpenCSG::Intersection) continue;
            if (pt.x < p->bmin.x || pt.x > p->bmax.x ||
                pt.y < p->bmin.y || pt.y > p->bmax.y ||
                pt.z < p->bmin.z || pt.z > p->bmax.z) {
                acc.clear();
                initialized = true;
                break;
            }
            intersect_primitive_intervals(*p, pt, dir, inv_d, cur);
            if (!initialized) { acc.swap(cur); initialized = true; }
            else { interval_intersect(acc, cur, tmp); acc.swap(tmp); }
            if (acc.empty()) break;
        }
        if (!initialized || acc.empty()) continue;
        for (const auto& p : prod) {
            if (p->getOperation() != OpenCSG::Subtraction) continue;
            if (pt.x < p->bmin.x || pt.x > p->bmax.x ||
                pt.y < p->bmin.y || pt.y > p->bmax.y ||
                pt.z < p->bmin.z || pt.z > p->bmax.z) continue;
            intersect_primitive_intervals(*p, pt, dir, inv_d, cur);
            if (!cur.empty()) {
                interval_subtract(acc, cur, tmp);
                acc.swap(tmp);
                if (acc.empty()) break;
            }
        }
        for (const auto& iv : acc) {
            if (iv.t0 <= 0.0f && iv.t1 > 0.0f) return true;
        }
    }
    return false;
}

// ==================== Binary STL Writer & Surface-Nets Mesher ====================

void write_binary_stl_triangles(const std::string& path, const std::vector<Vec3>& tri_verts) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw LispError("opencsg-write-stl!: cannot open file for writing: " + path);
    char header[80];
    std::memset(header, 0, sizeof(header));
    std::strncpy(header, "LiTorch OpenCSG Binary STL", sizeof(header) - 1);
    f.write(header, 80);
    uint32_t ntri = static_cast<uint32_t>(tri_verts.size() / 3);
    f.write(reinterpret_cast<const char*>(&ntri), 4);
    uint16_t attr = 0;
    for (uint32_t i = 0; i < ntri; ++i) {
        const Vec3& v0 = tri_verts[3 * i + 0];
        const Vec3& v1 = tri_verts[3 * i + 1];
        const Vec3& v2 = tri_verts[3 * i + 2];
        Vec3 n = norm3(cross3(v1 - v0, v2 - v0));
        float buf[12] = {n.x, n.y, n.z, v0.x, v0.y, v0.z, v1.x, v1.y, v1.z, v2.x, v2.y, v2.z};
        f.write(reinterpret_cast<const char*>(buf), sizeof(buf));
        f.write(reinterpret_cast<const char*>(&attr), 2);
    }
    f.close();
}

// Extract watertight CSG mesh using Dual Surface Nets over an N x N x N grid
size_t export_csg_surface_nets_stl(const std::vector<ProductVec>& products,
                                   const std::string& path, int res, float pad) {
    Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
    for (const auto& prod : products) {
        for (const auto& p : prod) {
            if (p->getOperation() == OpenCSG::Intersection) {
                bmin.x = std::min(bmin.x, p->bmin.x); bmax.x = std::max(bmax.x, p->bmax.x);
                bmin.y = std::min(bmin.y, p->bmin.y); bmax.y = std::max(bmax.y, p->bmax.y);
                bmin.z = std::min(bmin.z, p->bmin.z); bmax.z = std::max(bmax.z, p->bmax.z);
            }
        }
    }
    if (bmin.x > bmax.x) {
        write_binary_stl_triangles(path, {});
        return 0;
    }
    Vec3 ext = bmax - bmin;
    float margin = std::max({ext.x, ext.y, ext.z, 1e-3f}) * pad;
    bmin = bmin - Vec3(margin, margin, margin);
    bmax = bmax + Vec3(margin, margin, margin);
    Vec3 step = (bmax - bmin) * (1.0f / static_cast<float>(res - 1));

    const int N = res;
    std::vector<uint8_t> inside(size_t(N) * N * N, 0);
    auto gidx = [N](int ix, int iy, int iz) -> size_t {
        return (size_t(iz) * N + iy) * N + ix;
    };
    auto gpos = [&](int ix, int iy, int iz) -> Vec3 {
        return {bmin.x + ix * step.x, bmin.y + iy * step.y, bmin.z + iz * step.z};
    };

    for (int iz = 0; iz < N; ++iz) {
        for (int iy = 0; iy < N; ++iy) {
            for (int ix = 0; ix < N; ++ix) {
                inside[gidx(ix, iy, iz)] = point_in_csg(products, gpos(ix, iy, iz)) ? 1 : 0;
            }
        }
    }

    // Dual vertex per sign-change cell (averaged edge midpoints -> smooth crisp Surface Nets!)
    const int M = N - 1;
    std::vector<int32_t> cell_vid(size_t(M) * M * M, -1);
    std::vector<Vec3> verts;
    auto cidx = [M](int ix, int iy, int iz) -> size_t {
        return (size_t(iz) * M + iy) * M + ix;
    };

    static const int edges[12][2][3] = {
        {{0,0,0},{1,0,0}}, {{0,1,0},{1,1,0}}, {{0,0,1},{1,0,1}}, {{0,1,1},{1,1,1}},
        {{0,0,0},{0,1,0}}, {{1,0,0},{1,1,0}}, {{0,0,1},{0,1,1}}, {{1,0,1},{1,1,1}},
        {{0,0,0},{0,0,1}}, {{1,0,0},{1,0,1}}, {{0,1,0},{0,1,1}}, {{1,1,0},{1,1,1}},
    };

    for (int iz = 0; iz < M; ++iz) {
        for (int iy = 0; iy < M; ++iy) {
            for (int ix = 0; ix < M; ++ix) {
                uint8_t s0 = inside[gidx(ix, iy, iz)];
                bool mixed = false;
                for (int dz = 0; dz < 2 && !mixed; ++dz)
                    for (int dy = 0; dy < 2 && !mixed; ++dy)
                        for (int dx = 0; dx < 2 && !mixed; ++dx)
                            if (inside[gidx(ix + dx, iy + dy, iz + dz)] != s0) mixed = true;
                if (!mixed) continue;

                Vec3 avg(0, 0, 0);
                int cnt = 0;
                for (int e = 0; e < 12; ++e) {
                    int a0 = ix + edges[e][0][0], a1 = iy + edges[e][0][1], a2 = iz + edges[e][0][2];
                    int b0 = ix + edges[e][1][0], b1 = iy + edges[e][1][1], b2 = iz + edges[e][1][2];
                    if (inside[gidx(a0, a1, a2)] != inside[gidx(b0, b1, b2)]) {
                        avg = avg + (gpos(a0, a1, a2) + gpos(b0, b1, b2)) * 0.5f;
                        ++cnt;
                    }
                }
                if (cnt > 0) {
                    cell_vid[cidx(ix, iy, iz)] = static_cast<int32_t>(verts.size());
                    verts.push_back(avg * (1.0f / cnt));
                }
            }
        }
    }

    // Emit quads (2 triangles each) across every interior grid edge that crosses the boundary
    std::vector<Vec3> tris;
    auto emit_quad = [&](int32_t v0, int32_t v1, int32_t v2, int32_t v3, bool flip) {
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return;
        if (!flip) {
            tris.push_back(verts[v0]); tris.push_back(verts[v1]); tris.push_back(verts[v2]);
            tris.push_back(verts[v0]); tris.push_back(verts[v2]); tris.push_back(verts[v3]);
        } else {
            tris.push_back(verts[v0]); tris.push_back(verts[v2]); tris.push_back(verts[v1]);
            tris.push_back(verts[v0]); tris.push_back(verts[v3]); tris.push_back(verts[v2]);
        }
    };

    for (int iz = 1; iz < M; ++iz) {
        for (int iy = 1; iy < M; ++iy) {
            for (int ix = 1; ix < M; ++ix) {
                uint8_t s = inside[gidx(ix, iy, iz)];
                // X-edge: (ix, iy, iz) -> (ix+1, iy, iz)
                if (ix + 1 < N && s != inside[gidx(ix + 1, iy, iz)]) {
                    emit_quad(cell_vid[cidx(ix, iy - 1, iz - 1)],
                              cell_vid[cidx(ix, iy,     iz - 1)],
                              cell_vid[cidx(ix, iy,     iz)],
                              cell_vid[cidx(ix, iy - 1, iz)], s == 0);
                }
                // Y-edge: (ix, iy, iz) -> (ix, iy+1, iz)
                if (iy + 1 < N && s != inside[gidx(ix, iy + 1, iz)]) {
                    emit_quad(cell_vid[cidx(ix - 1, iy, iz - 1)],
                              cell_vid[cidx(ix - 1, iy, iz)],
                              cell_vid[cidx(ix,     iy, iz)],
                              cell_vid[cidx(ix,     iy, iz - 1)], s == 0);
                }
                // Z-edge: (ix, iy, iz) -> (ix, iy, iz+1)
                if (iz + 1 < N && s != inside[gidx(ix, iy, iz + 1)]) {
                    emit_quad(cell_vid[cidx(ix - 1, iy - 1, iz)],
                              cell_vid[cidx(ix,     iy - 1, iz)],
                              cell_vid[cidx(ix,     iy,     iz)],
                              cell_vid[cidx(ix - 1, iy,     iz)], s == 0);
                }
            }
        }
    }

    write_binary_stl_triangles(path, tris);
    return tris.size() / 3;
}

// ==================== Qt 6 Hardware OpenCSG Widget ====================

class LiTorchCSGWidget : public QOpenGLWidget {
public:
    std::vector<ProductVec> products;
    float cam_yaw   = 0.65f;
    float cam_pitch = 0.45f;
    float cam_dist  = 5.5f;
    Vec3  cam_target{0.0f, 0.0f, 0.0f};
    float fov_deg   = 42.0f;
    float bg[3]     = {0.09f, 0.11f, 0.15f};
    bool  show_grid = true;
    bool  show_axes = true;
    bool  wireframe = false;
    bool  gl_ready  = false;
    int   csg_ctx_id = 0;

    int algo_setting  = OpenCSG::Automatic;
    int depth_setting = OpenCSG::NoDepthComplexitySampling;
    int cam_out_opt   = OpenCSG::OptimizationDefault;
    int db_opt        = OpenCSG::OptimizationDefault;

    QPoint last_mouse;
    Qt::MouseButton drag_btn = Qt::NoButton;

    static int next_ctx_id() {
        static int counter = 1;
        return counter++;
    }

    explicit LiTorchCSGWidget(QWidget* parent = nullptr) : QOpenGLWidget(parent) {
        csg_ctx_id = next_ctx_id();
        QSurfaceFormat fmt = QSurfaceFormat::defaultFormat();
        fmt.setProfile(QSurfaceFormat::CompatibilityProfile);
        fmt.setDepthBufferSize(24);
        fmt.setStencilBufferSize(8);
        fmt.setSamples(0);  // clean stencil buffer for OpenCSG offscreen FBOs
        setFormat(fmt);
        setMinimumSize(360, 280);
        setFocusPolicy(Qt::StrongFocus);
    }

    ~LiTorchCSGWidget() override {
        if (gl_ready) {
            makeCurrent();
            OpenCSG::setContext(csg_ctx_id);
            OpenCSG::freeResources();
            doneCurrent();
        }
    }

    Vec3 cameraPos() const {
        float cp = std::cos(cam_pitch), sp = std::sin(cam_pitch);
        float cy = std::cos(cam_yaw),   sy = std::sin(cam_yaw);
        return {cam_target.x + cam_dist * cp * sy,
                cam_target.y + cam_dist * sp,
                cam_target.z + cam_dist * cp * cy};
    }

    void computeCameraMatrices(int w, int h, QMatrix4x4& proj, QMatrix4x4& view) const {
        float aspect = (h > 0) ? (static_cast<float>(w) / static_cast<float>(h)) : 1.0f;
        proj.setToIdentity();
        proj.perspective(fov_deg, aspect, 0.05f, 200.0f);
        view.setToIdentity();
        Vec3 eye = cameraPos();
        view.lookAt(QVector3D(eye.x, eye.y, eye.z),
                    QVector3D(cam_target.x, cam_target.y, cam_target.z),
                    QVector3D(0.0f, 1.0f, 0.0f));
    }

    void initializeGL() override {
        gl_ready = true;
        OpenCSG::setContext(csg_ctx_id);
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_NORMALIZE);
        glShadeModel(GL_SMOOTH);
    }

    void resizeGL(int w, int h) override {
        glViewport(0, 0, w, h);
    }

    void drawGridAndAxes() {
        glDisable(GL_LIGHTING);
        glLineWidth(1.0f);
        if (show_grid) {
            glBegin(GL_LINES);
            for (int i = -6; i <= 6; ++i) {
                float c = (i == 0) ? 0.32f : 0.20f;
                glColor3f(c, c + 0.02f, c + 0.05f);
                glVertex3f(static_cast<float>(i), 0.0f, -6.0f);
                glVertex3f(static_cast<float>(i), 0.0f,  6.0f);
                glVertex3f(-6.0f, 0.0f, static_cast<float>(i));
                glVertex3f( 6.0f, 0.0f, static_cast<float>(i));
            }
            glEnd();
        }
        if (show_axes) {
            glLineWidth(2.0f);
            glBegin(GL_LINES);
            glColor3f(0.95f, 0.28f, 0.28f); glVertex3f(0, 0.002f, 0); glVertex3f(1.8f, 0.002f, 0);
            glColor3f(0.30f, 0.90f, 0.40f); glVertex3f(0, 0.002f, 0); glVertex3f(0, 1.8f, 0);
            glColor3f(0.32f, 0.58f, 0.98f); glVertex3f(0, 0.002f, 0); glVertex3f(0, 0.002f, 1.8f);
            glEnd();
            glLineWidth(1.0f);
        }
    }

    void paintGL() override {
        int w = std::max(1, width());
        int h = std::max(1, height());
        OpenCSG::setContext(csg_ctx_id);
        OpenCSG::setOption(OpenCSG::AlgorithmSetting, algo_setting);
        OpenCSG::setOption(OpenCSG::DepthComplexitySetting, depth_setting);
        OpenCSG::setOption(OpenCSG::CameraOutsideOptimization, cam_out_opt);
        OpenCSG::setOption(OpenCSG::DepthBoundsOptimization, db_opt);

        glClearColor(bg[0], bg[1], bg[2], 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

        QMatrix4x4 proj, view;
        computeCameraMatrices(w, h, proj, view);
        QMatrix4x4 mvp = proj * view;

        glMatrixMode(GL_PROJECTION);
        glLoadMatrixf(proj.constData());
        glMatrixMode(GL_MODELVIEW);
        glLoadMatrixf(view.constData());

        drawGridAndAxes();

        // Setup crisp two-sided Blinn-Phong studio lighting
        glEnable(GL_LIGHTING);
        glEnable(GL_LIGHT0);
        glEnable(GL_LIGHT1);
        glEnable(GL_COLOR_MATERIAL);
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);
        glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE);

        Vec3 eye = cameraPos();
        GLfloat l0_pos[4]  = {eye.x + 4.0f, eye.y + 6.0f, eye.z + 5.0f, 1.0f};
        GLfloat l0_diff[4] = {0.88f, 0.88f, 0.90f, 1.0f};
        GLfloat l0_amb[4]  = {0.22f, 0.24f, 0.28f, 1.0f};
        GLfloat l0_spec[4] = {0.55f, 0.55f, 0.58f, 1.0f};
        glLightfv(GL_LIGHT0, GL_POSITION, l0_pos);
        glLightfv(GL_LIGHT0, GL_DIFFUSE,  l0_diff);
        glLightfv(GL_LIGHT0, GL_AMBIENT,  l0_amb);
        glLightfv(GL_LIGHT0, GL_SPECULAR, l0_spec);

        GLfloat l1_pos[4]  = {-eye.x - 3.0f, -eye.y - 2.0f, -eye.z - 4.0f, 1.0f};
        GLfloat l1_diff[4] = {0.26f, 0.30f, 0.38f, 1.0f};
        GLfloat l1_zero[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        glLightfv(GL_LIGHT1, GL_POSITION, l1_pos);
        glLightfv(GL_LIGHT1, GL_DIFFUSE,  l1_diff);
        glLightfv(GL_LIGHT1, GL_AMBIENT,  l1_zero);
        glLightfv(GL_LIGHT1, GL_SPECULAR, l1_zero);

        GLfloat mat_spec[4] = {0.35f, 0.35f, 0.38f, 1.0f};
        glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, mat_spec);
        glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 42.0f);

        // Render each CSG product via OpenCSG (depth-buffer merge computes their union!)
        std::vector<OpenCSG::Primitive*> raw;
        for (auto& prod : products) {
            if (prod.empty()) continue;
            if (prod.size() == 1 && prod[0]->getOperation() == OpenCSG::Intersection) {
                glEnable(GL_DEPTH_TEST);
                glDepthFunc(GL_LESS);
                glDepthMask(GL_TRUE);
                prod[0]->renderShaded(wireframe);
                continue;
            }
            raw.clear();
            raw.reserve(prod.size());
            for (auto& p : prod) {
                p->updateNdcBounds(mvp);
                raw.push_back(p.get());
            }
            // Step 1: OpenCSG initializes/updates the Z-buffer for this CSG product
            glDisable(GL_LIGHTING);
            OpenCSG::render(raw);
            // Step 2: Shade exact visible CSG pixels where depth == Z-buffer
            glEnable(GL_LIGHTING);
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_EQUAL);
            glDepthMask(GL_FALSE);
            for (const auto& p : prod) {
                p->renderShaded(wireframe);
            }
            glDepthMask(GL_TRUE);
            glDepthFunc(GL_LESS);
        }
        glDisable(GL_LIGHTING);
    }

    // Exact software CSG ray-caster for offscreen / headless capture
    QImage renderSoftwareCSG(int w, int h) const {
        QImage img(w, h, QImage::Format_RGBA8888);
        Vec3 eye = cameraPos();
        Vec3 fwd = norm3(cam_target - eye);
        Vec3 right = norm3(cross3(fwd, Vec3(0, 1, 0)));
        Vec3 up = cross3(right, fwd);
        float aspect = static_cast<float>(w) / static_cast<float>(std::max(1, h));
        float half_h = std::tan(fov_deg * 0.5f * kPi / 180.0f);
        float half_w = half_h * aspect;
        Vec3 light_dir = norm3(Vec3(0.45f, 0.78f, 0.52f));
        Vec3 fill_dir  = norm3(Vec3(-0.5f, -0.3f, -0.6f));

        for (int py = 0; py < h; ++py) {
            uint8_t* row = img.scanLine(py);
            float ndc_y = 1.0f - 2.0f * (py + 0.5f) / static_cast<float>(h);
            for (int px = 0; px < w; ++px) {
                float ndc_x = 2.0f * (px + 0.5f) / static_cast<float>(w) - 1.0f;
                Vec3 d = norm3(fwd + right * (ndc_x * half_w) + up * (ndc_y * half_h));
                SurfaceHit hit;
                float r = bg[0], g = bg[1], b = bg[2];
                // Subtle floor grid on y = 0
                float grid_t = 1e30f;
                if (show_grid && std::fabs(d.y) > 1e-5f) {
                    float tg = -eye.y / d.y;
                    if (tg > 0.05f && tg < 80.0f) {
                        Vec3 gp = eye + d * tg;
                        if (std::fabs(gp.x) <= 6.0f && std::fabs(gp.z) <= 6.0f) {
                            float fx = std::fabs(gp.x - std::round(gp.x));
                            float fz = std::fabs(gp.z - std::round(gp.z));
                            if (fx < 0.025f || fz < 0.025f) {
                                grid_t = tg;
                                r = 0.22f; g = 0.25f; b = 0.30f;
                            }
                        }
                    }
                }
                if (raycast_csg_scene(products, eye, d, hit) && hit.t < grid_t) {
                    Vec3 n = norm3(hit.normal);
                    if (dot3(n, d) > 0.0f) n = -n;
                    float ndl = std::max(0.0f, dot3(n, light_dir));
                    float fill = std::max(0.0f, dot3(n, fill_dir)) * 0.25f;
                    Vec3 hvec = norm3(light_dir - d);
                    float spec = std::pow(std::max(0.0f, dot3(n, hvec)), 40.0f) * 0.38f;
                    float amb = 0.24f + 0.08f * n.y;
                    float lit = amb + 0.80f * ndl + fill;
                    r = std::min(1.0f, hit.color[0] * lit + spec);
                    g = std::min(1.0f, hit.color[1] * lit + spec);
                    b = std::min(1.0f, hit.color[2] * lit + spec);
                }
                row[4 * px + 0] = static_cast<uint8_t>(std::clamp(r, 0.0f, 1.0f) * 255.0f);
                row[4 * px + 1] = static_cast<uint8_t>(std::clamp(g, 0.0f, 1.0f) * 255.0f);
                row[4 * px + 2] = static_cast<uint8_t>(std::clamp(b, 0.0f, 1.0f) * 255.0f);
                row[4 * px + 3] = 255;
            }
        }
        return img;
    }

    QImage captureImage(int req_w, int req_h) {
        int w = (req_w > 0) ? req_w : std::max(width(), 512);
        int h = (req_h > 0) ? req_h : std::max(height(), 384);
        const char* qpa = std::getenv("QT_QPA_PLATFORM");
        bool headless = (qpa && std::string(qpa) == "offscreen");
        if (gl_ready && isVisible() && !headless && req_w <= 0 && req_h <= 0) {
            QImage fb = grabFramebuffer();
            if (!fb.isNull()) return fb.convertToFormat(QImage::Format_RGBA8888);
        }
        return renderSoftwareCSG(w, h);
    }

    void mousePressEvent(QMouseEvent* ev) override {
        last_mouse = ev->pos();
        drag_btn = ev->button();
        ev->accept();
    }

    void mouseMoveEvent(QMouseEvent* ev) override {
        QPoint delta = ev->pos() - last_mouse;
        last_mouse = ev->pos();
        if (drag_btn == Qt::LeftButton && !(ev->modifiers() & Qt::ShiftModifier)) {
            cam_yaw   -= delta.x() * 0.008f;
            cam_pitch += delta.y() * 0.008f;
            cam_pitch = std::clamp(cam_pitch, -1.52f, 1.52f);
            update();
        } else if (drag_btn == Qt::RightButton || drag_btn == Qt::MiddleButton ||
                   (drag_btn == Qt::LeftButton && (ev->modifiers() & Qt::ShiftModifier))) {
            Vec3 eye = cameraPos();
            Vec3 fwd = norm3(cam_target - eye);
            Vec3 right = norm3(cross3(fwd, Vec3(0, 1, 0)));
            Vec3 up = cross3(right, fwd);
            float scale = cam_dist * 0.0022f;
            cam_target = cam_target - right * (delta.x() * scale) + up * (delta.y() * scale);
            update();
        }
        ev->accept();
    }

    void mouseReleaseEvent(QMouseEvent* ev) override {
        drag_btn = Qt::NoButton;
        ev->accept();
    }

    void wheelEvent(QWheelEvent* ev) override {
        float steps = ev->angleDelta().y() / 120.0f;
        cam_dist *= std::pow(0.88f, steps);
        cam_dist = std::clamp(cam_dist, 0.35f, 80.0f);
        update();
        ev->accept();
    }
};

LiTorchCSGWidget* expect_widget(const Val& v, const char* ctx) {
    QOpenGLWidget* base = unwrap_qobj<QOpenGLWidget>(v, ctx);
    auto* w = dynamic_cast<LiTorchCSGWidget*>(base);
    if (!w) throw LispError(std::string(ctx) + ": expected OpenCSG widget handle");
    return w;
}

}  // namespace

}  // namespace litorch_opencsg

// ==================== LiTorch Extension Entrypoint ====================

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    using namespace litorch;
    using namespace litorch_opencsg;

    auto def = [&](const char* name, BuiltinFn fn) {
        env->define(intern_symbol(name), Val::adopt(new BuiltinObj(name, std::move(fn))));
    };

    def("opencsg-version", [](const std::vector<Val>&, EnvObj*) -> Val {
        return make_string(OPENCSG_VERSION_STRING);
    });

    def("opencsg-widget-create", [](const std::vector<Val>&, EnvObj*) -> Val {
        if (!QApplication::instance()) {
            throw LispError("opencsg-widget-create: Qt not initialized (load lib/gui.scm first)");
        }
        auto* w = new LiTorchCSGWidget();
        return wrap_qobj(w, "CSGWidget");
    });

    def("opencsg-clear!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("opencsg-clear!: expects (widget)");
        auto* w = expect_widget(args[0], "opencsg-clear!");
        w->products.clear();
        w->update();
        return Val::make_void();
    });

    def("opencsg-begin-product!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("opencsg-begin-product!: expects (widget)");
        auto* w = expect_widget(args[0], "opencsg-begin-product!");
        w->products.emplace_back();
        return Val::make_int(static_cast<int64_t>(w->products.size() - 1));
    });

    def("opencsg-add-primitive!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        // (opencsg-add-primitive! w verts normals indices op convexity r g b)
        if (args.size() != 9) {
            throw LispError("opencsg-add-primitive!: expects (w verts normals indices op convexity r g b)");
        }
        auto* w = expect_widget(args[0], "opencsg-add-primitive!");
        if (w->products.empty()) w->products.emplace_back();

        torch::Tensor vt = args[1].as_tensor()->tensor().to(torch::kCPU, torch::kFloat32).contiguous();
        torch::Tensor nt = args[2].as_tensor()->tensor().to(torch::kCPU, torch::kFloat32).contiguous();
        torch::Tensor it = args[3].as_tensor()->tensor().to(torch::kCPU, torch::kInt64).contiguous();
        if (vt.dim() != 2 || vt.size(1) != 3) throw LispError("opencsg-add-primitive!: verts must be [V, 3]");
        if (nt.dim() != 2 || nt.size(1) != 3 || nt.size(0) != vt.size(0)) {
            throw LispError("opencsg-add-primitive!: normals must match verts [V, 3]");
        }
        if (it.dim() != 2 || it.size(1) != 3) throw LispError("opencsg-add-primitive!: indices must be [T, 3]");

        std::vector<float> pos(vt.numel());
        std::memcpy(pos.data(), vt.data_ptr<float>(), pos.size() * sizeof(float));
        std::vector<float> nrm(nt.numel());
        std::memcpy(nrm.data(), nt.data_ptr<float>(), nrm.size() * sizeof(float));
        std::vector<uint32_t> idx(it.numel());
        const int64_t* ip = it.data_ptr<int64_t>();
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<uint32_t>(ip[i]);

        std::string op_s = args[4].is_symbol() ? args[4].as_symbol()->name() : args[4].as_string()->value();
        OpenCSG::Operation op = (op_s == "subtraction" || op_s == "sub" || op_s == "-")
                                ? OpenCSG::Subtraction : OpenCSG::Intersection;
        unsigned int conv = static_cast<unsigned int>(std::max<int64_t>(1, args[5].as_int()));
        float r = static_cast<float>(args[6].as_number());
        float g = static_cast<float>(args[7].as_number());
        float b = static_cast<float>(args[8].as_number());

        w->products.back().push_back(
            std::make_unique<MeshPrimitive>(op, conv, std::move(pos), std::move(nrm), std::move(idx), r, g, b));
        return Val::make_int(static_cast<int64_t>(w->products.back().size()));
    });

    def("opencsg-set-option!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3) throw LispError("opencsg-set-option!: expects (w option val)");
        auto* w = expect_widget(args[0], "opencsg-set-option!");
        std::string opt = args[1].is_symbol() ? args[1].as_symbol()->name() : args[1].as_string()->value();
        std::string val = args[2].is_symbol() ? args[2].as_symbol()->name() : args[2].as_string()->value();
        if (opt == "algorithm") {
            if (val == "automatic") w->algo_setting = OpenCSG::Automatic;
            else if (val == "goldfeather") w->algo_setting = OpenCSG::Goldfeather;
            else if (val == "scs") w->algo_setting = OpenCSG::SCS;
            else throw LispError("opencsg-set-option!: unknown algorithm: " + val);
        } else if (opt == "depth-complexity") {
            if (val == "no-sampling") w->depth_setting = OpenCSG::NoDepthComplexitySampling;
            else if (val == "occlusion-query") w->depth_setting = OpenCSG::OcclusionQuery;
            else if (val == "depth-complexity") w->depth_setting = OpenCSG::DepthComplexitySampling;
            else throw LispError("opencsg-set-option!: unknown depth-complexity: " + val);
        } else if (opt == "camera-outside") {
            if (val == "default") w->cam_out_opt = OpenCSG::OptimizationDefault;
            else if (val == "on") w->cam_out_opt = OpenCSG::OptimizationOn;
            else if (val == "off") w->cam_out_opt = OpenCSG::OptimizationOff;
            else throw LispError("opencsg-set-option!: unknown camera-outside: " + val);
        } else if (opt == "depth-bounds") {
            if (val == "default") w->db_opt = OpenCSG::OptimizationDefault;
            else if (val == "on") w->db_opt = OpenCSG::OptimizationOn;
            else if (val == "off") w->db_opt = OpenCSG::OptimizationOff;
            else throw LispError("opencsg-set-option!: unknown depth-bounds: " + val);
        } else {
            throw LispError("opencsg-set-option!: unknown option: " + opt);
        }
        w->update();
        return Val::make_void();
    });

    def("opencsg-set-camera!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 7 || args.size() > 8) {
            throw LispError("opencsg-set-camera!: expects (w yaw pitch dist tx ty tz [fov])");
        }
        auto* w = expect_widget(args[0], "opencsg-set-camera!");
        w->cam_yaw      = static_cast<float>(args[1].as_number());
        w->cam_pitch    = std::clamp(static_cast<float>(args[2].as_number()), -1.52f, 1.52f);
        w->cam_dist     = std::max(0.2f, static_cast<float>(args[3].as_number()));
        w->cam_target.x = static_cast<float>(args[4].as_number());
        w->cam_target.y = static_cast<float>(args[5].as_number());
        w->cam_target.z = static_cast<float>(args[6].as_number());
        if (args.size() == 8) w->fov_deg = static_cast<float>(args[7].as_number());
        w->update();
        return Val::make_void();
    });

    def("opencsg-orbit-delta!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) throw LispError("opencsg-orbit-delta!: expects (w dyaw [dpitch])");
        auto* w = expect_widget(args[0], "opencsg-orbit-delta!");
        w->cam_yaw += static_cast<float>(args[1].as_number());
        if (args.size() == 3) {
            w->cam_pitch = std::clamp(w->cam_pitch + static_cast<float>(args[2].as_number()), -1.52f, 1.52f);
        }
        w->update();
        return Val::make_void();
    });

    def("opencsg-set-bg!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 4) throw LispError("opencsg-set-bg!: expects (w r g b)");
        auto* w = expect_widget(args[0], "opencsg-set-bg!");
        w->bg[0] = static_cast<float>(args[1].as_number());
        w->bg[1] = static_cast<float>(args[2].as_number());
        w->bg[2] = static_cast<float>(args[3].as_number());
        w->update();
        return Val::make_void();
    });

    def("opencsg-set-grid!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3) throw LispError("opencsg-set-grid!: expects (w grid? axes?)");
        auto* w = expect_widget(args[0], "opencsg-set-grid!");
        w->show_grid = args[1].is_truthy();
        w->show_axes = args[2].is_truthy();
        w->update();
        return Val::make_void();
    });

    def("opencsg-set-wireframe!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("opencsg-set-wireframe!: expects (w wire?)");
        auto* w = expect_widget(args[0], "opencsg-set-wireframe!");
        w->wireframe = args[1].is_truthy();
        w->update();
        return Val::make_void();
    });

    def("opencsg-update!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("opencsg-update!: expects (w)");
        expect_widget(args[0], "opencsg-update!")->update();
        return Val::make_void();
    });

    def("opencsg-stats", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("opencsg-stats: expects (w)");
        auto* w = expect_widget(args[0], "opencsg-stats");
        int64_t nprim = 0, ntri = 0;
        for (const auto& prod : w->products) {
            nprim += static_cast<int64_t>(prod.size());
            for (const auto& p : prod) ntri += static_cast<int64_t>(p->idx.size() / 3);
        }
        Val d = make_dict();
        auto& m = d.as_dict()->map();
        m["products"]   = Val::make_int(static_cast<int64_t>(w->products.size()));
        m["primitives"] = Val::make_int(nprim);
        m["triangles"]  = Val::make_int(ntri);
        const char* aname = (w->algo_setting == OpenCSG::Goldfeather) ? "goldfeather"
                          : (w->algo_setting == OpenCSG::SCS) ? "scs" : "automatic";
        m["algorithm"]  = make_symbol(aname);
        return d;
    });

    def("opencsg-capture-tensor", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 1 || args.size() > 3) throw LispError("opencsg-capture-tensor: expects (w [width height])");
        auto* w = expect_widget(args[0], "opencsg-capture-tensor");
        int rw = (args.size() >= 2) ? static_cast<int>(args[1].as_int()) : 0;
        int rh = (args.size() >= 3) ? static_cast<int>(args[2].as_int()) : 0;
        QImage img = w->captureImage(rw, rh);
        auto t = torch::empty({img.height(), img.width(), 4}, torch::TensorOptions().dtype(torch::kUInt8));
        uint8_t* dst = t.data_ptr<uint8_t>();
        for (int y = 0; y < img.height(); ++y) {
            std::memcpy(dst + size_t(y) * img.width() * 4, img.constScanLine(y), size_t(img.width()) * 4);
        }
        return make_tensor(std::move(t));
    });

    def("opencsg-save-png!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) throw LispError("opencsg-save-png!: expects (w path [width height])");
        auto* w = expect_widget(args[0], "opencsg-save-png!");
        std::string path = args[1].as_string()->value();
        int rw = (args.size() >= 3) ? static_cast<int>(args[2].as_int()) : 0;
        int rh = (args.size() >= 4) ? static_cast<int>(args[3].as_int()) : 0;
        QImage img = w->captureImage(rw, rh);
        bool ok = img.save(QString::fromStdString(path), "PNG");
        if (!ok) throw LispError("opencsg-save-png!: failed saving " + path);
        return Val::make_bool(true);
    });

    def("opencsg-raycast", [](const std::vector<Val>& args, EnvObj*) -> Val {
        // (opencsg-raycast w origins [N,3] dirs [N,3]) -> (list hits[N] dists[N] normals[N,3])
        if (args.size() != 3) throw LispError("opencsg-raycast: expects (w origins dirs)");
        auto* w = expect_widget(args[0], "opencsg-raycast");
        torch::Tensor orig = args[1].as_tensor()->tensor().to(torch::kCPU, torch::kFloat32).contiguous();
        torch::Tensor dirs = args[2].as_tensor()->tensor().to(torch::kCPU, torch::kFloat32).contiguous();
        if (orig.dim() != 2 || orig.size(1) != 3 || dirs.sizes() != orig.sizes()) {
            throw LispError("opencsg-raycast: origins and dirs must both be [N, 3]");
        }
        int64_t N = orig.size(0);
        auto hits_t = torch::zeros({N}, torch::TensorOptions().dtype(torch::kBool));
        auto dist_t = torch::full({N}, -1.0f, torch::TensorOptions().dtype(torch::kFloat32));
        auto nrm_t  = torch::zeros({N, 3}, torch::TensorOptions().dtype(torch::kFloat32));

        const float* op = orig.data_ptr<float>();
        const float* dp = dirs.data_ptr<float>();
        bool*  hp = hits_t.data_ptr<bool>();
        float* tp = dist_t.data_ptr<float>();
        float* np = nrm_t.data_ptr<float>();

        for (int64_t i = 0; i < N; ++i) {
            Vec3 o(op[3 * i], op[3 * i + 1], op[3 * i + 2]);
            Vec3 d = norm3(Vec3(dp[3 * i], dp[3 * i + 1], dp[3 * i + 2]));
            SurfaceHit hit;
            if (raycast_csg_scene(w->products, o, d, hit)) {
                hp[i] = true;
                tp[i] = hit.t;
                np[3 * i + 0] = hit.normal.x;
                np[3 * i + 1] = hit.normal.y;
                np[3 * i + 2] = hit.normal.z;
            }
        }
        return vec_to_list({make_tensor(std::move(hits_t)),
                            make_tensor(std::move(dist_t)),
                            make_tensor(std::move(nrm_t))});
    });

    def("opencsg-write-stl!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3) throw LispError("opencsg-write-stl!: expects (path verts indices)");
        std::string path = args[0].as_string()->value();
        torch::Tensor vt = args[1].as_tensor()->tensor().to(torch::kCPU, torch::kFloat32).contiguous();
        torch::Tensor it = args[2].as_tensor()->tensor().to(torch::kCPU, torch::kInt64).contiguous();
        const float* vp = vt.data_ptr<float>();
        const int64_t* ip = it.data_ptr<int64_t>();
        size_t ntri = static_cast<size_t>(it.size(0));
        std::vector<Vec3> tris;
        tris.reserve(ntri * 3);
        for (size_t i = 0; i < ntri; ++i) {
            for (int k = 0; k < 3; ++k) {
                int64_t v = ip[3 * i + k];
                tris.emplace_back(vp[3 * v], vp[3 * v + 1], vp[3 * v + 2]);
            }
        }
        write_binary_stl_triangles(path, tris);
        return Val::make_int(static_cast<int64_t>(ntri));
    });

    def("opencsg-export-stl!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) {
            throw LispError("opencsg-export-stl!: expects (w path [resolution=48] [padding=0.08])");
        }
        auto* w = expect_widget(args[0], "opencsg-export-stl!");
        std::string path = args[1].as_string()->value();
        int res = (args.size() >= 3) ? static_cast<int>(args[2].as_int()) : 48;
        float pad = (args.size() >= 4) ? static_cast<float>(args[3].as_number()) : 0.08f;
        res = std::clamp(res, 8, 192);
        size_t ntri = export_csg_surface_nets_stl(w->products, path, res, pad);
        return Val::make_int(static_cast<int64_t>(ntri));
    });
}
