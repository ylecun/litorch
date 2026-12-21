// src/cgal_ext.cpp — Native C++17 CGAL 6.x Exact Computational Geometry Extension for LiTorch
//
// Provides exact Boundary-Representation (B-Rep) 3D solid modeling, exact boolean
// operations (PMP corefinement + Nef_polyhedron_3 fallback), 3D Convex Hull,
// exact 3D Minkowski Sum, plane clipping, isotropic remeshing, Lindstrom-Turk
// simplification, curvature-flow smoothing, subdivision, hole filling, exact
// AABB-tree Signed Distance Fields (SDF) & ray-casting, exact physical properties
// (volume, area, centroid, inertia tensor), 2D straight-skeleton polygon offsetting,
// and watertight binary STL/OBJ/OFF/PLY I/O — all bridged cleanly to PyTorch Tensors.
//
// Build:       `make cgal` -> `build/liblitorch_cgal.so`
// Install SDK: `bash scripts/setup_cgal.sh`

#ifndef CGAL_EIGEN3_ENABLED
#define CGAL_EIGEN3_ENABLED 1
#endif

#include "litorch_ffi.hpp"

#include <CGAL/version.h>
#include <CGAL/version_macros.h>
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Exact_predicates_exact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Nef_polyhedron_3.h>
#include <CGAL/minkowski_sum_3.h>
#include <CGAL/convex_hull_3.h>
#include <CGAL/boost/graph/convert_nef_polyhedron_to_polygon_mesh.h>
#include <CGAL/boost/graph/copy_face_graph.h>
#include <CGAL/boost/graph/border.h>
#include <CGAL/boost/graph/IO/polygon_mesh_io.h>
#include <CGAL/IO/polygon_soup_io.h>
#include <CGAL/Polygon_mesh_processing/corefinement.h>
#include <CGAL/Polygon_mesh_processing/clip.h>
#include <CGAL/Polygon_mesh_processing/measure.h>
#include <CGAL/Polygon_mesh_processing/orientation.h>
#include <CGAL/Polygon_mesh_processing/polygon_soup_to_polygon_mesh.h>
#include <CGAL/Polygon_mesh_processing/repair_polygon_soup.h>
#include <CGAL/Polygon_mesh_processing/repair.h>
#include <CGAL/Polygon_mesh_processing/remesh.h>
#include <CGAL/Polygon_mesh_processing/smooth_shape.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/Polygon_mesh_processing/triangulate_faces.h>
#include <CGAL/Polygon_mesh_processing/triangulate_hole.h>
#include <CGAL/Polygon_mesh_processing/connected_components.h>
#include <CGAL/Polygon_mesh_processing/compute_normal.h>
#include <CGAL/Polygon_mesh_processing/bbox.h>
#include <CGAL/Polygon_mesh_processing/transform.h>
#include <CGAL/Side_of_triangle_mesh.h>
#include <CGAL/AABB_tree.h>
#include <CGAL/AABB_traits_3.h>
#include <CGAL/AABB_face_graph_triangle_primitive.h>
#include <CGAL/Surface_mesh_simplification/edge_collapse.h>
#include <CGAL/Surface_mesh_simplification/Policies/Edge_collapse/Edge_count_ratio_stop_predicate.h>
#include <CGAL/Subdivision_method_3/subdivision_methods_3.h>
#include <CGAL/Polygon_2.h>
#include <CGAL/create_offset_polygons_2.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace litorch_cgal {

using namespace litorch;

using Epik      = CGAL::Exact_predicates_inexact_constructions_kernel;
using Epeck     = CGAL::Exact_predicates_exact_constructions_kernel;
using Point3    = Epik::Point_3;
using Vector3   = Epik::Vector_3;
using Plane3    = Epik::Plane_3;
using Ray3      = Epik::Ray_3;
using Aff3      = Epik::Aff_transformation_3;
using Mesh      = CGAL::Surface_mesh<Point3>;
using ExactMesh = CGAL::Surface_mesh<Epeck::Point_3>;
using Nef3      = CGAL::Nef_polyhedron_3<Epeck>;
using Point2    = Epik::Point_2;
using Polygon2  = CGAL::Polygon_2<Epik>;

namespace PMP = CGAL::Polygon_mesh_processing;
namespace SMS = CGAL::Surface_mesh_simplification;

namespace {

// ==================== Helpers ====================

struct MeshBox {
    Mesh mesh;
};

static const char* kMeshTag = "CGALMesh";

Val wrap_mesh(std::unique_ptr<MeshBox> box) {
    MeshBox* raw = box.release();
    return Val::adopt(new PointerObj(raw, kMeshTag, [](void* p) {
        delete static_cast<MeshBox*>(p);
    }));
}

MeshBox* unwrap_mesh(const Val& v, const char* ctx) {
    if (!v.is_pointer() || v.as_pointer()->tag() != kMeshTag) {
        throw LispError(std::string(ctx) + ": expected CGALMesh handle");
    }
    auto* p = static_cast<MeshBox*>(v.as_pointer()->ptr());
    if (!p) throw LispError(std::string(ctx) + ": null CGALMesh handle");
    return p;
}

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

torch::Tensor ensure_f32_n3(const Val& v, const char* ctx) {
    if (!v.is_tensor()) throw LispError(std::string(ctx) + ": expected Tensor");
    torch::Tensor t = v.as_tensor()->tensor().to(torch::kCPU, torch::kFloat32).contiguous();
    if (t.dim() == 1 && t.size(0) == 3) t = t.unsqueeze(0);
    if (t.dim() != 2 || t.size(1) != 3) {
        throw LispError(std::string(ctx) + ": expected [N, 3] float32 Tensor");
    }
    return t;
}

std::array<double, 3> parse_vec3(const Val& v, const char* ctx) {
    if (v.is_tensor()) {
        torch::Tensor t = v.as_tensor()->tensor().to(torch::kCPU, torch::kFloat64).contiguous().view({-1});
        if (t.size(0) != 3) throw LispError(std::string(ctx) + ": expected 3-element vector");
        const double* d = t.data_ptr<double>();
        return {d[0], d[1], d[2]};
    }
    if (v.is_cons()) {
        std::vector<double> vals;
        Val cur = v;
        while (cur.is_cons()) {
            vals.push_back(cur.as_cons()->car().as_number());
            cur = cur.as_cons()->cdr();
        }
        if (vals.size() == 3) return {vals[0], vals[1], vals[2]};
    }
    throw LispError(std::string(ctx) + ": expected 3-element list or Tensor");
}

// Convert Surface_mesh<Epik::Point_3> <-> Surface_mesh<Epeck::Point_3>
ExactMesh to_exact_mesh(const Mesh& src) {
    ExactMesh dst;
    std::unordered_map<Mesh::Vertex_index, ExactMesh::Vertex_index> vmap;
    vmap.reserve(src.number_of_vertices());
    for (auto vi : src.vertices()) {
        const Point3& p = src.point(vi);
        vmap[vi] = dst.add_vertex(Epeck::Point_3(p.x(), p.y(), p.z()));
    }
    std::vector<ExactMesh::Vertex_index> face;
    for (auto fi : src.faces()) {
        face.clear();
        for (auto vi : CGAL::vertices_around_face(src.halfedge(fi), src)) {
            face.push_back(vmap[vi]);
        }
        if (face.size() >= 3) dst.add_face(face);
    }
    if (!CGAL::is_triangle_mesh(dst)) PMP::triangulate_faces(dst);
    if (CGAL::is_closed(dst) && !PMP::is_outward_oriented(dst)) {
        PMP::reverse_face_orientations(dst);
    }
    return dst;
}

Mesh from_exact_mesh(const ExactMesh& src) {
    Mesh dst;
    std::unordered_map<ExactMesh::Vertex_index, Mesh::Vertex_index> vmap;
    vmap.reserve(src.number_of_vertices());
    for (auto vi : src.vertices()) {
        const Epeck::Point_3& p = src.point(vi);
        vmap[vi] = dst.add_vertex(Point3(
            CGAL::to_double(p.x()),
            CGAL::to_double(p.y()),
            CGAL::to_double(p.z())));
    }
    std::vector<Mesh::Vertex_index> face;
    for (auto fi : src.faces()) {
        face.clear();
        for (auto vi : CGAL::vertices_around_face(src.halfedge(fi), src)) {
            face.push_back(vmap[vi]);
        }
        if (face.size() >= 3) dst.add_face(face);
    }
    if (!CGAL::is_triangle_mesh(dst)) PMP::triangulate_faces(dst);
    PMP::remove_isolated_vertices(dst);
    return dst;
}

// Normalize a triangle mesh so booleans always get a clean, closed, outward-oriented mesh when possible
void sanitize_mesh(Mesh& m) {
    PMP::remove_isolated_vertices(m);
    if (!m.is_empty() && !CGAL::is_triangle_mesh(m)) {
        PMP::triangulate_faces(m);
    }
    if (!m.is_empty() && CGAL::is_closed(m) && !PMP::is_outward_oriented(m)) {
        PMP::reverse_face_orientations(m);
    }
}

enum class BoolOp { Union, Difference, Intersection };

Mesh run_boolean(const Mesh& a_in, const Mesh& b_in, BoolOp op, bool force_nef) {
    Mesh a = a_in;
    Mesh b = b_in;
    sanitize_mesh(a);
    sanitize_mesh(b);

    if (a.is_empty()) {
        if (op == BoolOp::Union) return b;
        return Mesh{};
    }
    if (b.is_empty()) {
        if (op == BoolOp::Intersection) return Mesh{};
        return a;
    }

    if (!force_nef && CGAL::is_closed(a) && CGAL::is_closed(b)) {
        try {
            Mesh out;
            bool ok = false;
            switch (op) {
                case BoolOp::Union:
                    ok = PMP::corefine_and_compute_union(a, b, out);
                    break;
                case BoolOp::Difference:
                    ok = PMP::corefine_and_compute_difference(a, b, out);
                    break;
                case BoolOp::Intersection:
                    ok = PMP::corefine_and_compute_intersection(a, b, out);
                    break;
            }
            if (ok) {
                sanitize_mesh(out);
                return out;
            }
        } catch (...) {
            // Fall through to exact Nef_polyhedron_3
        }
    }

    // Exact Nef_polyhedron_3 fallback (handles coplanar/touching/degenerate cases exactly)
    ExactMesh ea = to_exact_mesh(a_in);
    ExactMesh eb = to_exact_mesh(b_in);
    Nef3 na(ea);
    Nef3 nb(eb);
    Nef3 nr;
    switch (op) {
        case BoolOp::Union:        nr = na + nb; break;
        case BoolOp::Difference:   nr = na - nb; break;
        case BoolOp::Intersection: nr = na * nb; break;
    }
    ExactMesh er;
    if (nr.number_of_volumes() > 1 && nr.is_simple()) {
        CGAL::convert_nef_polyhedron_to_polygon_mesh(nr, er, true);
    } else if (nr.number_of_volumes() > 1) {
        // Non-manifold Nef result: triangulate via polygon soup
        std::vector<Epeck::Point_3> pts;
        std::vector<std::vector<std::size_t>> polys;
        CGAL::convert_nef_polyhedron_to_polygon_soup(nr, pts, polys, true);
        PMP::repair_polygon_soup(pts, polys);
        PMP::orient_polygon_soup(pts, polys);
        PMP::polygon_soup_to_polygon_mesh(pts, polys, er);
    }
    Mesh out = from_exact_mesh(er);
    sanitize_mesh(out);
    return out;
}

// Compute exact volume, centroid, and unit-density 3x3 inertia tensor about the centroid
// using signed tetrahedra from the origin (exact for any closed outward-oriented triangle mesh).
struct MassProps {
    double volume = 0.0;
    std::array<double, 3> centroid = {0.0, 0.0, 0.0};
    double inertia[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
};

MassProps compute_mass_props(const Mesh& m) {
    MassProps mp;
    if (m.is_empty() || !CGAL::is_closed(m)) return mp;

    double vol = 0.0;
    double cx = 0.0, cy = 0.0, cz = 0.0;
    // Second moments about origin: integral of x^2, y^2, z^2, xy, xz, yz dV
    double xx = 0.0, yy = 0.0, zz = 0.0;
    double xy = 0.0, xz = 0.0, yz = 0.0;

    for (auto fi : m.faces()) {
        auto h = m.halfedge(fi);
        const Point3& p0 = m.point(m.source(h));
        const Point3& p1 = m.point(m.target(h));
        const Point3& p2 = m.point(m.target(m.next(h)));

        double x0 = p0.x(), y0 = p0.y(), z0 = p0.z();
        double x1 = p1.x(), y1 = p1.y(), z1 = p1.z();
        double x2 = p2.x(), y2 = p2.y(), z2 = p2.z();

        // Signed 6 * V_tet = det([p0, p1, p2])
        double det = x0 * (y1 * z2 - y2 * z1)
                   - y0 * (x1 * z2 - x2 * z1)
                   + z0 * (x1 * y2 - x2 * y1);
        double v6 = det;
        vol += v6;
        cx += v6 * (x0 + x1 + x2);
        cy += v6 * (y0 + y1 + y2);
        cz += v6 * (z0 + z1 + z2);

        // Exact covariance integral over tetrahedron (0, p0, p1, p2):
        // \int x_i x_j dV = (det / 120) * (2*(a_i a_j + b_i b_j + c_i c_j) + (a_i b_j + a_j b_i + ...))
        auto cov = [&](double a0, double a1, double a2, double b0, double b1, double b2) {
            return (v6 / 120.0) * (
                2.0 * (a0 * b0 + a1 * b1 + a2 * b2)
                + a0 * b1 + a1 * b0
                + a0 * b2 + a2 * b0
                + a1 * b2 + a2 * b1);
        };
        xx += cov(x0, x1, x2, x0, x1, x2);
        yy += cov(y0, y1, y2, y0, y1, y2);
        zz += cov(z0, z1, z2, z0, z1, z2);
        xy += cov(x0, x1, x2, y0, y1, y2);
        xz += cov(x0, x1, x2, z0, z1, z2);
        yz += cov(y0, y1, y2, z0, z1, z2);
    }

    mp.volume = vol / 6.0;
    if (std::abs(mp.volume) > 1e-12) {
        double inv = 1.0 / (4.0 * vol);
        mp.centroid = {cx * inv, cy * inv, cz * inv};
        double mx = mp.centroid[0], my = mp.centroid[1], mz = mp.centroid[2];
        double V = mp.volume;
        // Shift covariance matrix to centroid by parallel-axis theorem
        double cxx = xx - V * mx * mx;
        double cyy = yy - V * my * my;
        double czz = zz - V * mz * mz;
        double cxy = xy - V * mx * my;
        double cxz = xz - V * mx * mz;
        double cyz = yz - V * my * mz;
        // Inertia tensor I = tr(C)*E - C
        mp.inertia[0][0] = cyy + czz;
        mp.inertia[1][1] = cxx + czz;
        mp.inertia[2][2] = cxx + cyy;
        mp.inertia[0][1] = mp.inertia[1][0] = -cxy;
        mp.inertia[0][2] = mp.inertia[2][0] = -cxz;
        mp.inertia[1][2] = mp.inertia[2][1] = -cyz;
    }
    return mp;
}

// ==================== Builtin Bindings ====================

Val fn_cgal_version(const std::vector<Val>& args) {
    if (!args.empty()) throw LispError("cgal-version: takes 0 arguments");
    return make_string(std::string("CGAL ") + CGAL_VERSION_STR);
}

// (cgal-mesh-from-tensors verts[V,3] faces[F,3]) -> CGALMesh
Val fn_mesh_from_tensors(const std::vector<Val>& args) {
    if (args.size() != 2) {
        throw LispError("cgal-mesh-from-tensors: expects (verts[V,3] faces[F,3])");
    }
    torch::Tensor vt = ensure_f32_n3(args[0], "cgal-mesh-from-tensors");
    if (!args[1].is_tensor()) {
        throw LispError("cgal-mesh-from-tensors: faces must be an [F, 3] Tensor");
    }
    torch::Tensor ft = args[1].as_tensor()->tensor().to(torch::kCPU, torch::kInt64).contiguous();
    if (ft.dim() != 2 || ft.size(1) != 3) {
        throw LispError("cgal-mesh-from-tensors: faces must be [F, 3] int64 Tensor");
    }

    int64_t nv = vt.size(0);
    int64_t nf = ft.size(0);
    const float* vp = vt.data_ptr<float>();
    const int64_t* fp = ft.data_ptr<int64_t>();

    std::vector<Point3> pts;
    pts.reserve(static_cast<size_t>(nv));
    for (int64_t i = 0; i < nv; ++i) {
        pts.emplace_back(vp[3 * i + 0], vp[3 * i + 1], vp[3 * i + 2]);
    }
    std::vector<std::vector<std::size_t>> polys;
    polys.reserve(static_cast<size_t>(nf));
    for (int64_t i = 0; i < nf; ++i) {
        int64_t a = fp[3 * i + 0];
        int64_t b = fp[3 * i + 1];
        int64_t c = fp[3 * i + 2];
        if (a < 0 || b < 0 || c < 0 || a >= nv || b >= nv || c >= nv) {
            throw LispError("cgal-mesh-from-tensors: face index out of range");
        }
        if (a != b && b != c && c != a) {
            polys.push_back({static_cast<std::size_t>(a),
                             static_cast<std::size_t>(b),
                             static_cast<std::size_t>(c)});
        }
    }

    PMP::repair_polygon_soup(pts, polys);
    PMP::orient_polygon_soup(pts, polys);

    auto box = std::make_unique<MeshBox>();
    PMP::polygon_soup_to_polygon_mesh(pts, polys, box->mesh);
    sanitize_mesh(box->mesh);
    return wrap_mesh(std::move(box));
}

// (cgal-mesh-to-tensors mesh [smooth?=#f]) -> (list verts[V,3] normals[V,3] faces[F,3])
Val fn_mesh_to_tensors(const std::vector<Val>& args) {
    if (args.empty() || args.size() > 2) {
        throw LispError("cgal-mesh-to-tensors: expects (mesh [smooth?])");
    }
    MeshBox* box = unwrap_mesh(args[0], "cgal-mesh-to-tensors");
    bool smooth = (args.size() >= 2) ? args[1].is_truthy() : false;

    Mesh m = box->mesh;
    if (!m.is_empty() && !CGAL::is_triangle_mesh(m)) {
        PMP::triangulate_faces(m);
    }

    int64_t nf = static_cast<int64_t>(m.number_of_faces());
    if (nf == 0) {
        auto ev = torch::zeros({0, 3}, torch::kFloat32);
        auto en = torch::zeros({0, 3}, torch::kFloat32);
        auto ef = torch::zeros({0, 3}, torch::kInt64);
        return make_list({make_tensor(ev), make_tensor(en), make_tensor(ef)});
    }

    if (!smooth) {
        // Flat-shaded exploded vertices so sharp CAD creases stay razor-sharp
        auto vt = torch::empty({nf * 3, 3}, torch::kFloat32);
        auto nt = torch::empty({nf * 3, 3}, torch::kFloat32);
        auto ft = torch::empty({nf, 3}, torch::kInt64);
        float* vp = vt.data_ptr<float>();
        float* np = nt.data_ptr<float>();
        int64_t* fp = ft.data_ptr<int64_t>();

        int64_t fi_idx = 0;
        for (auto fi : m.faces()) {
            auto h = m.halfedge(fi);
            const Point3& p0 = m.point(m.source(h));
            const Point3& p1 = m.point(m.target(h));
            const Point3& p2 = m.point(m.target(m.next(h)));
            Vector3 fn = CGAL::cross_product(p1 - p0, p2 - p0);
            double len = std::sqrt(fn.squared_length());
            float nx = 0.0f, ny = 1.0f, nz = 0.0f;
            if (len > 1e-12) {
                nx = static_cast<float>(fn.x() / len);
                ny = static_cast<float>(fn.y() / len);
                nz = static_cast<float>(fn.z() / len);
            }
            const Point3 pts[3] = {p0, p1, p2};
            for (int k = 0; k < 3; ++k) {
                int64_t vi = fi_idx * 3 + k;
                vp[3 * vi + 0] = static_cast<float>(pts[k].x());
                vp[3 * vi + 1] = static_cast<float>(pts[k].y());
                vp[3 * vi + 2] = static_cast<float>(pts[k].z());
                np[3 * vi + 0] = nx;
                np[3 * vi + 1] = ny;
                np[3 * vi + 2] = nz;
            }
            fp[3 * fi_idx + 0] = fi_idx * 3 + 0;
            fp[3 * fi_idx + 1] = fi_idx * 3 + 1;
            fp[3 * fi_idx + 2] = fi_idx * 3 + 2;
            ++fi_idx;
        }
        return make_list({make_tensor(vt), make_tensor(nt), make_tensor(ft)});
    }

    // Smooth vertex normals (shared vertices)
    int64_t nv = static_cast<int64_t>(m.number_of_vertices());
    auto vt = torch::empty({nv, 3}, torch::kFloat32);
    auto nt = torch::empty({nv, 3}, torch::kFloat32);
    auto ft = torch::empty({nf, 3}, torch::kInt64);
    float* vp = vt.data_ptr<float>();
    float* np = nt.data_ptr<float>();
    int64_t* fp = ft.data_ptr<int64_t>();

    auto vnormals = m.add_property_map<Mesh::Vertex_index, Vector3>(
        "v:normal", CGAL::NULL_VECTOR).first;
    PMP::compute_vertex_normals(m, vnormals);

    std::unordered_map<Mesh::Vertex_index, int64_t> idx_map;
    idx_map.reserve(static_cast<size_t>(nv));
    int64_t v_idx = 0;
    for (auto vi : m.vertices()) {
        idx_map[vi] = v_idx;
        const Point3& p = m.point(vi);
        const Vector3& n = vnormals[vi];
        vp[3 * v_idx + 0] = static_cast<float>(p.x());
        vp[3 * v_idx + 1] = static_cast<float>(p.y());
        vp[3 * v_idx + 2] = static_cast<float>(p.z());
        np[3 * v_idx + 0] = static_cast<float>(n.x());
        np[3 * v_idx + 1] = static_cast<float>(n.y());
        np[3 * v_idx + 2] = static_cast<float>(n.z());
        ++v_idx;
    }
    int64_t f_idx = 0;
    for (auto fi : m.faces()) {
        auto h = m.halfedge(fi);
        fp[3 * f_idx + 0] = idx_map[m.source(h)];
        fp[3 * f_idx + 1] = idx_map[m.target(h)];
        fp[3 * f_idx + 2] = idx_map[m.target(m.next(h))];
        ++f_idx;
    }
    return make_list({make_tensor(vt), make_tensor(nt), make_tensor(ft)});
}

Val fn_mesh_copy(const std::vector<Val>& args) {
    if (args.size() != 1) throw LispError("cgal-mesh-copy: expects (mesh)");
    MeshBox* src = unwrap_mesh(args[0], "cgal-mesh-copy");
    auto dst = std::make_unique<MeshBox>();
    dst->mesh = src->mesh;
    return wrap_mesh(std::move(dst));
}

// (cgal-mesh-transform mesh mat4x4) -> CGALMesh
Val fn_mesh_transform(const std::vector<Val>& args) {
    if (args.size() != 2) throw LispError("cgal-mesh-transform: expects (mesh mat4x4)");
    MeshBox* src = unwrap_mesh(args[0], "cgal-mesh-transform");
    if (!args[1].is_tensor()) throw LispError("cgal-mesh-transform: mat4x4 must be a [4,4] Tensor");
    torch::Tensor mt = args[1].as_tensor()->tensor().to(torch::kCPU, torch::kFloat64).contiguous();
    if (mt.dim() != 2 || mt.size(0) != 4 || mt.size(1) != 4) {
        throw LispError("cgal-mesh-transform: mat4x4 must be [4, 4] Tensor");
    }
    const double* d = mt.data_ptr<double>();
    Aff3 aff(d[0], d[1], d[2],  d[3],
             d[4], d[5], d[6],  d[7],
             d[8], d[9], d[10], d[11]);

    double det = d[0] * (d[5] * d[10] - d[6] * d[9])
               - d[1] * (d[4] * d[10] - d[6] * d[8])
               + d[2] * (d[4] * d[9]  - d[5] * d[8]);

    auto dst = std::make_unique<MeshBox>();
    dst->mesh = src->mesh;
    PMP::transform(aff, dst->mesh);
    if (det < 0.0) {
        PMP::reverse_face_orientations(dst->mesh);
    }
    return wrap_mesh(std::move(dst));
}

// (cgal-mesh-merge m1 m2 ...) -> CGALMesh (disjoint concatenation)
Val fn_mesh_merge(const std::vector<Val>& args) {
    if (args.empty()) throw LispError("cgal-mesh-merge: expects at least 1 mesh");
    auto dst = std::make_unique<MeshBox>();
    for (const auto& a : args) {
        MeshBox* mb = unwrap_mesh(a, "cgal-mesh-merge");
        dst->mesh += mb->mesh;
    }
    return wrap_mesh(std::move(dst));
}

// Exact booleans: (cgal-union a b [exact-nef?]), (cgal-difference a b [exact-nef?]), (cgal-intersection a b [exact-nef?])
Val fn_bool_impl(const std::vector<Val>& args, BoolOp op, const char* name) {
    if (args.size() < 2 || args.size() > 3) {
        throw LispError(std::string(name) + ": expects (mesh-a mesh-b [exact-nef?])");
    }
    MeshBox* a = unwrap_mesh(args[0], name);
    MeshBox* b = unwrap_mesh(args[1], name);
    bool force_nef = (args.size() == 3) ? args[2].is_truthy() : false;
    auto dst = std::make_unique<MeshBox>();
    dst->mesh = run_boolean(a->mesh, b->mesh, op, force_nef);
    return wrap_mesh(std::move(dst));
}

Val fn_cgal_union(const std::vector<Val>& args) {
    return fn_bool_impl(args, BoolOp::Union, "cgal-union");
}
Val fn_cgal_difference(const std::vector<Val>& args) {
    return fn_bool_impl(args, BoolOp::Difference, "cgal-difference");
}
Val fn_cgal_intersection(const std::vector<Val>& args) {
    return fn_bool_impl(args, BoolOp::Intersection, "cgal-intersection");
}

// (cgal-clip mesh plane-point plane-normal [close?=#t]) -> CGALMesh
// Keeps the negative half-space (dot(x - p, n) <= 0), matching CGAL::PMP::clip.
Val fn_cgal_clip(const std::vector<Val>& args) {
    if (args.size() < 3 || args.size() > 4) {
        throw LispError("cgal-clip: expects (mesh plane-point plane-normal [close?])");
    }
    MeshBox* src = unwrap_mesh(args[0], "cgal-clip");
    auto p = parse_vec3(args[1], "cgal-clip");
    auto n = parse_vec3(args[2], "cgal-clip");
    bool close_vol = (args.size() >= 4) ? args[3].is_truthy() : true;

    Plane3 plane(Point3(p[0], p[1], p[2]), Vector3(n[0], n[1], n[2]));
    auto dst = std::make_unique<MeshBox>();
    dst->mesh = src->mesh;
    sanitize_mesh(dst->mesh);
    PMP::clip(dst->mesh, plane, CGAL::parameters::clip_volume(close_vol));
    sanitize_mesh(dst->mesh);
    return wrap_mesh(std::move(dst));
}

// (cgal-convex-hull points-or-mesh ...) -> CGALMesh
Val fn_cgal_convex_hull(const std::vector<Val>& args) {
    if (args.empty()) {
        throw LispError("cgal-convex-hull: expects [N,3] Tensor or 1+ CGALMesh");
    }
    std::vector<Point3> pts;
    for (const auto& a : args) {
        if (a.is_tensor()) {
            torch::Tensor t = ensure_f32_n3(a, "cgal-convex-hull");
            const float* d = t.data_ptr<float>();
            int64_t n = t.size(0);
            pts.reserve(pts.size() + static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                pts.emplace_back(d[3 * i + 0], d[3 * i + 1], d[3 * i + 2]);
            }
        } else {
            MeshBox* mb = unwrap_mesh(a, "cgal-convex-hull");
            pts.reserve(pts.size() + mb->mesh.number_of_vertices());
            for (auto vi : mb->mesh.vertices()) {
                pts.push_back(mb->mesh.point(vi));
            }
        }
    }
    if (pts.size() < 4) {
        throw LispError("cgal-convex-hull: need at least 4 non-coplanar points");
    }
    auto dst = std::make_unique<MeshBox>();
    CGAL::convex_hull_3(pts.begin(), pts.end(), dst->mesh);
    sanitize_mesh(dst->mesh);
    return wrap_mesh(std::move(dst));
}

// (cgal-minkowski-sum mesh-a mesh-b) -> CGALMesh (exact 3D Minkowski sum A ⊕ B via Nef_polyhedron_3)
Val fn_cgal_minkowski_sum(const std::vector<Val>& args) {
    if (args.size() != 2) {
        throw LispError("cgal-minkowski-sum: expects (mesh-a mesh-b)");
    }
    MeshBox* a = unwrap_mesh(args[0], "cgal-minkowski-sum");
    MeshBox* b = unwrap_mesh(args[1], "cgal-minkowski-sum");

    ExactMesh ea = to_exact_mesh(a->mesh);
    ExactMesh eb = to_exact_mesh(b->mesh);
    if (!CGAL::is_closed(ea) || !CGAL::is_closed(eb)) {
        throw LispError("cgal-minkowski-sum: both input meshes must be closed solids");
    }

    Nef3 na(ea);
    Nef3 nb(eb);
    Nef3 nsum = CGAL::minkowski_sum_3(na, nb);

    ExactMesh er;
    CGAL::convert_nef_polyhedron_to_polygon_mesh(nsum, er, true);
    auto dst = std::make_unique<MeshBox>();
    dst->mesh = from_exact_mesh(er);
    sanitize_mesh(dst->mesh);
    return wrap_mesh(std::move(dst));
}

// (cgal-isotropic-remesh mesh target-edge-len [iters=3]) -> CGALMesh
Val fn_cgal_remesh(const std::vector<Val>& args) {
    if (args.size() < 2 || args.size() > 3) {
        throw LispError("cgal-isotropic-remesh: expects (mesh target-edge-len [iters])");
    }
    MeshBox* src = unwrap_mesh(args[0], "cgal-isotropic-remesh");
    double target_len = args[1].as_number();
    if (target_len <= 0.0) throw LispError("cgal-isotropic-remesh: target-edge-len must be > 0");
    unsigned int iters = (args.size() >= 3) ? static_cast<unsigned int>(std::max<int64_t>(1, args[2].as_int())) : 3;

    auto dst = std::make_unique<MeshBox>();
    dst->mesh = src->mesh;
    sanitize_mesh(dst->mesh);
    PMP::isotropic_remeshing(
        CGAL::faces(dst->mesh), target_len, dst->mesh,
        CGAL::parameters::number_of_iterations(iters));
    return wrap_mesh(std::move(dst));
}

// (cgal-simplify mesh stop-ratio) -> CGALMesh (Lindstrom-Turk edge collapse)
Val fn_cgal_simplify(const std::vector<Val>& args) {
    if (args.size() != 2) {
        throw LispError("cgal-simplify: expects (mesh stop-ratio)");
    }
    MeshBox* src = unwrap_mesh(args[0], "cgal-simplify");
    double ratio = args[1].as_number();
    if (ratio <= 0.0 || ratio >= 1.0) {
        throw LispError("cgal-simplify: stop-ratio must be in (0, 1)");
    }
    auto dst = std::make_unique<MeshBox>();
    dst->mesh = src->mesh;
    sanitize_mesh(dst->mesh);
    SMS::Edge_count_ratio_stop_predicate<Mesh> stop(ratio);
    SMS::edge_collapse(dst->mesh, stop);
    dst->mesh.collect_garbage();
    return wrap_mesh(std::move(dst));
}

// (cgal-smooth mesh [iters=3] [time-step=0.001]) -> CGALMesh (mean-curvature flow)
Val fn_cgal_smooth(const std::vector<Val>& args) {
    if (args.empty() || args.size() > 3) {
        throw LispError("cgal-smooth: expects (mesh [iters] [time-step])");
    }
    MeshBox* src = unwrap_mesh(args[0], "cgal-smooth");
    unsigned int iters = (args.size() >= 2) ? static_cast<unsigned int>(std::max<int64_t>(1, args[1].as_int())) : 3;
    double time_step = (args.size() >= 3) ? args[2].as_number() : 0.001;

    auto dst = std::make_unique<MeshBox>();
    dst->mesh = src->mesh;
    sanitize_mesh(dst->mesh);
    PMP::smooth_shape(dst->mesh, time_step,
                      CGAL::parameters::number_of_iterations(iters));
    return wrap_mesh(std::move(dst));
}

// (cgal-subdivide mesh [iters=1] [method='loop]) -> CGALMesh
Val fn_cgal_subdivide(const std::vector<Val>& args) {
    if (args.empty() || args.size() > 3) {
        throw LispError("cgal-subdivide: expects (mesh [iters] [method])");
    }
    MeshBox* src = unwrap_mesh(args[0], "cgal-subdivide");
    unsigned int iters = (args.size() >= 2) ? static_cast<unsigned int>(std::max<int64_t>(1, args[1].as_int())) : 1;
    std::string method = (args.size() >= 3) ? to_lower(sym_or_str(args[2], "cgal-subdivide")) : "loop";

    auto dst = std::make_unique<MeshBox>();
    dst->mesh = src->mesh;
    sanitize_mesh(dst->mesh);
    auto params = CGAL::parameters::number_of_iterations(iters);
    if (method == "loop") {
        CGAL::Subdivision_method_3::Loop_subdivision(dst->mesh, params);
    } else if (method == "catmull-clark" || method == "catmull") {
        CGAL::Subdivision_method_3::CatmullClark_subdivision(dst->mesh, params);
        PMP::triangulate_faces(dst->mesh);
    } else if (method == "sqrt3") {
        CGAL::Subdivision_method_3::Sqrt3_subdivision(dst->mesh, params);
    } else {
        throw LispError("cgal-subdivide: method must be 'loop, 'catmull-clark, or 'sqrt3");
    }
    return wrap_mesh(std::move(dst));
}

// (cgal-fill-holes mesh) -> CGALMesh
Val fn_cgal_fill_holes(const std::vector<Val>& args) {
    if (args.size() != 1) throw LispError("cgal-fill-holes: expects (mesh)");
    MeshBox* src = unwrap_mesh(args[0], "cgal-fill-holes");
    auto dst = std::make_unique<MeshBox>();
    dst->mesh = src->mesh;

    std::vector<Mesh::Halfedge_index> border_cycles;
    CGAL::extract_boundary_cycles(dst->mesh, std::back_inserter(border_cycles));
    for (auto h : border_cycles) {
        std::vector<Mesh::Face_index> patch_facets;
        std::vector<Mesh::Vertex_index> patch_verts;
        PMP::triangulate_refine_and_fair_hole(
            dst->mesh, h,
            CGAL::parameters::face_output_iterator(std::back_inserter(patch_facets))
                             .vertex_output_iterator(std::back_inserter(patch_verts)));
    }
    sanitize_mesh(dst->mesh);
    return wrap_mesh(std::move(dst));
}

// (cgal-split-components mesh) -> list of CGALMesh
Val fn_cgal_split_components(const std::vector<Val>& args) {
    if (args.size() != 1) throw LispError("cgal-split-components: expects (mesh)");
    MeshBox* src = unwrap_mesh(args[0], "cgal-split-components");
    std::vector<Mesh> parts;
    PMP::split_connected_components(src->mesh, parts);
    std::vector<Val> out;
    out.reserve(parts.size());
    for (auto& pm : parts) {
        auto box = std::make_unique<MeshBox>();
        box->mesh = std::move(pm);
        out.push_back(wrap_mesh(std::move(box)));
    }
    return make_list(out);
}

// (cgal-stats mesh) -> #dict with exact geometric & physical properties
Val fn_cgal_stats(const std::vector<Val>& args) {
    if (args.size() != 1) throw LispError("cgal-stats: expects (mesh)");
    MeshBox* box = unwrap_mesh(args[0], "cgal-stats");
    const Mesh& m = box->mesh;

    bool closed = !m.is_empty() && CGAL::is_closed(m);
    bool valid  = CGAL::is_valid_polygon_mesh(m);
    bool self_int = (!m.is_empty() && CGAL::is_triangle_mesh(m))
                  ? PMP::does_self_intersect(m) : false;
    double area = (!m.is_empty() && CGAL::is_triangle_mesh(m)) ? PMP::area(m) : 0.0;
    MassProps mp = compute_mass_props(m);

    CGAL::Bbox_3 bb = m.is_empty() ? CGAL::Bbox_3(0, 0, 0, 0, 0, 0) : PMP::bbox(m);
    auto bmin = torch::tensor({static_cast<float>(bb.xmin()),
                               static_cast<float>(bb.ymin()),
                               static_cast<float>(bb.zmin())}, torch::kFloat32);
    auto bmax = torch::tensor({static_cast<float>(bb.xmax()),
                               static_cast<float>(bb.ymax()),
                               static_cast<float>(bb.zmax())}, torch::kFloat32);
    auto cent = torch::tensor({static_cast<float>(mp.centroid[0]),
                               static_cast<float>(mp.centroid[1]),
                               static_cast<float>(mp.centroid[2])}, torch::kFloat32);
    auto iner = torch::empty({3, 3}, torch::kFloat32);
    float* ip = iner.data_ptr<float>();
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            ip[3 * r + c] = static_cast<float>(mp.inertia[r][c]);

    Val dict = make_dict();
    auto& dm = dict.as_dict()->map();
    dm["vertices"]         = Val::make_int(static_cast<int64_t>(m.number_of_vertices()));
    dm["faces"]            = Val::make_int(static_cast<int64_t>(m.number_of_faces()));
    dm["edges"]            = Val::make_int(static_cast<int64_t>(m.number_of_edges()));
    dm["closed?"]          = Val::make_bool(closed);
    dm["valid?"]           = Val::make_bool(valid);
    dm["self-intersects?"] = Val::make_bool(self_int);
    dm["area"]             = Val::make_float(area);
    dm["volume"]           = Val::make_float(mp.volume);
    dm["centroid"]         = make_tensor(cent);
    dm["bbox-min"]         = make_tensor(bmin);
    dm["bbox-max"]         = make_tensor(bmax);
    dm["inertia"]          = make_tensor(iner);
    return dict;
}

// (cgal-signed-distance mesh points[N,3]) -> (list sdf[N] closest[N,3])
Val fn_cgal_sdf(const std::vector<Val>& args) {
    if (args.size() != 2) {
        throw LispError("cgal-signed-distance: expects (mesh points[N,3])");
    }
    MeshBox* box = unwrap_mesh(args[0], "cgal-signed-distance");
    const Mesh& m = box->mesh;
    if (m.is_empty()) throw LispError("cgal-signed-distance: empty mesh");
    bool closed = CGAL::is_closed(m);

    torch::Tensor pts = ensure_f32_n3(args[1], "cgal-signed-distance");
    int64_t n = pts.size(0);
    const float* pp = pts.data_ptr<float>();

    using Primitive = CGAL::AABB_face_graph_triangle_primitive<Mesh>;
    using Traits    = CGAL::AABB_traits_3<Epik, Primitive>;
    using Tree      = CGAL::AABB_tree<Traits>;
    Tree tree(CGAL::faces(m).first, CGAL::faces(m).second, m);
    tree.accelerate_distance_queries();

    std::unique_ptr<CGAL::Side_of_triangle_mesh<Mesh, Epik>> inside_tester;
    if (closed) {
        inside_tester = std::make_unique<CGAL::Side_of_triangle_mesh<Mesh, Epik>>(tree);
    }

    auto sdf_t = torch::empty({n}, torch::kFloat32);
    auto cls_t = torch::empty({n, 3}, torch::kFloat32);
    float* sp = sdf_t.data_ptr<float>();
    float* cp = cls_t.data_ptr<float>();

    for (int64_t i = 0; i < n; ++i) {
        Point3 q(pp[3 * i + 0], pp[3 * i + 1], pp[3 * i + 2]);
        Point3 cl = tree.closest_point(q);
        double dist = std::sqrt(CGAL::squared_distance(q, cl));
        if (closed && (*inside_tester)(q) == CGAL::ON_BOUNDED_SIDE) {
            dist = -dist;
        }
        sp[i] = static_cast<float>(dist);
        cp[3 * i + 0] = static_cast<float>(cl.x());
        cp[3 * i + 1] = static_cast<float>(cl.y());
        cp[3 * i + 2] = static_cast<float>(cl.z());
    }
    return make_list({make_tensor(sdf_t), make_tensor(cls_t)});
}

// (cgal-inside? mesh points[N,3]) -> bool Tensor [N]
Val fn_cgal_inside(const std::vector<Val>& args) {
    if (args.size() != 2) throw LispError("cgal-inside?: expects (mesh points[N,3])");
    MeshBox* box = unwrap_mesh(args[0], "cgal-inside?");
    const Mesh& m = box->mesh;
    if (m.is_empty() || !CGAL::is_closed(m)) {
        throw LispError("cgal-inside?: mesh must be non-empty and closed");
    }
    torch::Tensor pts = ensure_f32_n3(args[1], "cgal-inside?");
    int64_t n = pts.size(0);
    const float* pp = pts.data_ptr<float>();

    CGAL::Side_of_triangle_mesh<Mesh, Epik> inside(m);
    auto out = torch::empty({n}, torch::kBool);
    bool* op = out.data_ptr<bool>();
    for (int64_t i = 0; i < n; ++i) {
        Point3 q(pp[3 * i + 0], pp[3 * i + 1], pp[3 * i + 2]);
        auto res = inside(q);
        op[i] = (res == CGAL::ON_BOUNDED_SIDE || res == CGAL::ON_BOUNDARY);
    }
    return make_tensor(out);
}

// (cgal-raycast mesh origins[N,3] dirs[N,3]) -> (list hits[N] dists[N] normals[N,3])
Val fn_cgal_raycast(const std::vector<Val>& args) {
    if (args.size() != 3) {
        throw LispError("cgal-raycast: expects (mesh origins[N,3] dirs[N,3])");
    }
    MeshBox* box = unwrap_mesh(args[0], "cgal-raycast");
    const Mesh& m = box->mesh;
    torch::Tensor org = ensure_f32_n3(args[1], "cgal-raycast");
    torch::Tensor dir = ensure_f32_n3(args[2], "cgal-raycast");
    if (org.size(0) != dir.size(0)) {
        throw LispError("cgal-raycast: origins and dirs must have same batch size N");
    }
    int64_t n = org.size(0);
    auto hits_t = torch::zeros({n}, torch::kBool);
    auto dist_t = torch::full({n}, std::numeric_limits<float>::infinity(), torch::kFloat32);
    auto norm_t = torch::zeros({n, 3}, torch::kFloat32);
    if (m.is_empty() || n == 0) {
        return make_list({make_tensor(hits_t), make_tensor(dist_t), make_tensor(norm_t)});
    }

    using Primitive = CGAL::AABB_face_graph_triangle_primitive<Mesh>;
    using Traits    = CGAL::AABB_traits_3<Epik, Primitive>;
    using Tree      = CGAL::AABB_tree<Traits>;

    Tree tree(CGAL::faces(m).first, CGAL::faces(m).second, m);
    const float* op = org.data_ptr<float>();
    const float* dp = dir.data_ptr<float>();
    bool* hp = hits_t.data_ptr<bool>();
    float* tp = dist_t.data_ptr<float>();
    float* np = norm_t.data_ptr<float>();

    std::vector<Tree::Intersection_and_primitive_id<Ray3>::Type> isects;
    for (int64_t i = 0; i < n; ++i) {
        Point3 ro(op[3 * i + 0], op[3 * i + 1], op[3 * i + 2]);
        Vector3 rd(dp[3 * i + 0], dp[3 * i + 1], dp[3 * i + 2]);
        double rlen = std::sqrt(rd.squared_length());
        if (rlen < 1e-12) continue;
        Vector3 unit_d = rd / rlen;
        Ray3 ray(ro, unit_d);

        isects.clear();
        tree.all_intersections(ray, std::back_inserter(isects));
        double best_t = std::numeric_limits<double>::infinity();
        Mesh::Face_index best_f = Mesh::null_face();
        for (const auto& hit : isects) {
            if (const Point3* ip = std::get_if<Point3>(&hit.first)) {
                double t = (*ip - ro) * unit_d;
                if (t >= 0.0 && t < best_t) {
                    best_t = t;
                    best_f = hit.second;
                }
            }
        }
        if (best_f != Mesh::null_face()) {
            hp[i] = true;
            tp[i] = static_cast<float>(best_t);
            Vector3 fn = PMP::compute_face_normal(best_f, m);
            double flen = std::sqrt(fn.squared_length());
            if (flen > 1e-12) {
                np[3 * i + 0] = static_cast<float>(fn.x() / flen);
                np[3 * i + 1] = static_cast<float>(fn.y() / flen);
                np[3 * i + 2] = static_cast<float>(fn.z() / flen);
            }
        }
    }
    return make_list({make_tensor(hits_t), make_tensor(dist_t), make_tensor(norm_t)});
}

// (cgal-poly2d-offset poly-2d offset) -> list of offset 2D polygons '(((x y) ...) ...)
// Positive offset expands outward; negative offset shrinks inward (straight skeleton).
Val fn_cgal_poly2d_offset(const std::vector<Val>& args) {
    if (args.size() != 2) {
        throw LispError("cgal-poly2d-offset: expects (poly-2d offset)");
    }
    Polygon2 poly;
    Val cur = args[0];
    while (cur.is_cons()) {
        Val pt = cur.as_cons()->car();
        if (!pt.is_cons() || !pt.as_cons()->cdr().is_cons()) {
            throw LispError("cgal-poly2d-offset: expected list of (x y) pairs");
        }
        double x = pt.as_cons()->car().as_number();
        double y = pt.as_cons()->cdr().as_cons()->car().as_number();
        poly.push_back(Point2(x, y));
        cur = cur.as_cons()->cdr();
    }
    if (poly.size() < 3) throw LispError("cgal-poly2d-offset: polygon needs >= 3 vertices");
    if (poly.is_clockwise_oriented()) poly.reverse_orientation();

    double offset = args[1].as_number();
    if (std::abs(offset) < 1e-9) {
        std::vector<Val> single;
        for (auto it = poly.vertices_begin(); it != poly.vertices_end(); ++it) {
            single.push_back(make_list({Val::make_float(it->x()), Val::make_float(it->y())}));
        }
        return make_list({make_list(single)});
    }

    std::vector<std::shared_ptr<Polygon2>> polys;
    if (offset > 0.0) {
        auto res = CGAL::create_exterior_skeleton_and_offset_polygons_2(offset, poly);
        // First polygon in exterior offset is the outer bounding frame; skip index 0
        for (size_t i = 1; i < res.size(); ++i) polys.push_back(res[i]);
    } else {
        auto res = CGAL::create_interior_skeleton_and_offset_polygons_2(-offset, poly);
        for (auto& p : res) polys.push_back(p);
    }

    std::vector<Val> out;
    for (const auto& sp : polys) {
        Polygon2 p = *sp;
        if (p.is_clockwise_oriented()) p.reverse_orientation();
        std::vector<Val> pts;
        for (auto it = p.vertices_begin(); it != p.vertices_end(); ++it) {
            pts.push_back(make_list({Val::make_float(it->x()), Val::make_float(it->y())}));
        }
        out.push_back(make_list(pts));
    }
    return make_list(out);
}

// (cgal-read-mesh path) -> CGALMesh (supports .stl, .obj, .off, .ply)
Val fn_cgal_read_mesh(const std::vector<Val>& args) {
    if (args.size() != 1 || !args[0].is_string()) {
        throw LispError("cgal-read-mesh: expects (path)");
    }
    std::string path = args[0].as_string()->value();
    auto box = std::make_unique<MeshBox>();
    bool ok = CGAL::IO::read_polygon_mesh(path, box->mesh);
    if (!ok) {
        // Fallback: clear any partial mesh, read as polygon soup, repair & orient
        box->mesh.clear();
        std::vector<Point3> pts;
        std::vector<std::vector<std::size_t>> polys;
        if (!CGAL::IO::read_polygon_soup(path, pts, polys)) {
            throw LispError("cgal-read-mesh: failed to read mesh from '" + path + "'");
        }
        PMP::repair_polygon_soup(pts, polys);
        PMP::orient_polygon_soup(pts, polys);
        PMP::polygon_soup_to_polygon_mesh(pts, polys, box->mesh);
    }
    PMP::stitch_borders(box->mesh);
    sanitize_mesh(box->mesh);
    return wrap_mesh(std::move(box));
}

// (cgal-write-mesh mesh path [binary?=#t]) -> face-count
Val fn_cgal_write_mesh(const std::vector<Val>& args) {
    if (args.size() < 2 || args.size() > 3 || !args[1].is_string()) {
        throw LispError("cgal-write-mesh: expects (mesh path [binary?])");
    }
    MeshBox* box = unwrap_mesh(args[0], "cgal-write-mesh");
    std::string path = args[1].as_string()->value();
    bool binary = (args.size() >= 3) ? args[2].is_truthy() : true;

    Mesh m = box->mesh;
    sanitize_mesh(m);

    bool ok = false;
    if (binary) {
        ok = CGAL::IO::write_polygon_mesh(path, m, CGAL::parameters::use_binary_mode(true));
    } else {
        ok = CGAL::IO::write_polygon_mesh(path, m, CGAL::parameters::stream_precision(9));
    }
    if (!ok) {
        throw LispError("cgal-write-mesh: failed to write mesh to '" + path + "'");
    }
    return Val::make_int(static_cast<int64_t>(m.number_of_faces()));
}

void def_builtin(EnvObj* env, const char* name, Val (*fn)(const std::vector<Val>&)) {
    env->define(name, make_builtin(name, [fn](const std::vector<Val>& args, EnvObj*) {
        return fn(args);
    }));
}

}  // namespace

}  // namespace litorch_cgal

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    using namespace litorch_cgal;
    def_builtin(env, "cgal-version",            fn_cgal_version);
    def_builtin(env, "cgal-mesh-from-tensors",  fn_mesh_from_tensors);
    def_builtin(env, "cgal-mesh-to-tensors",    fn_mesh_to_tensors);
    def_builtin(env, "cgal-mesh-copy",          fn_mesh_copy);
    def_builtin(env, "cgal-mesh-transform",     fn_mesh_transform);
    def_builtin(env, "cgal-mesh-merge",         fn_mesh_merge);
    def_builtin(env, "cgal-union",              fn_cgal_union);
    def_builtin(env, "cgal-difference",         fn_cgal_difference);
    def_builtin(env, "cgal-intersection",       fn_cgal_intersection);
    def_builtin(env, "cgal-clip",               fn_cgal_clip);
    def_builtin(env, "cgal-convex-hull",        fn_cgal_convex_hull);
    def_builtin(env, "cgal-minkowski-sum",      fn_cgal_minkowski_sum);
    def_builtin(env, "cgal-isotropic-remesh",   fn_cgal_remesh);
    def_builtin(env, "cgal-simplify",           fn_cgal_simplify);
    def_builtin(env, "cgal-smooth",             fn_cgal_smooth);
    def_builtin(env, "cgal-subdivide",          fn_cgal_subdivide);
    def_builtin(env, "cgal-fill-holes",         fn_cgal_fill_holes);
    def_builtin(env, "cgal-split-components",   fn_cgal_split_components);
    def_builtin(env, "cgal-stats",              fn_cgal_stats);
    def_builtin(env, "cgal-signed-distance",    fn_cgal_sdf);
    def_builtin(env, "cgal-inside?",            fn_cgal_inside);
    def_builtin(env, "cgal-raycast",            fn_cgal_raycast);
    def_builtin(env, "cgal-poly2d-offset",      fn_cgal_poly2d_offset);
    def_builtin(env, "cgal-read-mesh",          fn_cgal_read_mesh);
    def_builtin(env, "cgal-write-mesh",         fn_cgal_write_mesh);
}
