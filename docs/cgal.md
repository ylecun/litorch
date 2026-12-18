# CGAL Exact Computational Geometry & 3D Solid Modeling (`packages/cgal`)

LiTorch includes a native C++17 **CGAL 6.x** extension (`src/cgal_ext.cpp` → `build/liblitorch_cgal.so`) paired with an OOP & functional exact solid modeling library (`packages/cgal`). Whereas [`packages/opencsg`](opencsg.md) provides instant image-space CSG preview, **`packages/cgal`** computes **exact, watertight, sharp-edged Boundary-Representation (B-Rep) triangle meshes**—including 3D Minkowski sums, 3D convex hulls, exact mass/inertia properties, AABB-tree Signed Distance Fields (SDF), mesh processing, and seamless `csg->cgal` / `mesh.->csg` interoperability with OpenCSG.

---

## 1. Installation & Building

```bash
# 1. Install header-only CGAL 6.x + Boost + GMP + MPFR + Eigen into .opt/cgal/
bash scripts/setup_cgal.sh

# 2. Build the native C++17 extension (already invoked by setup_cgal.sh)
make -j$(nproc) cgal           # or: make USE_XPU=1 cgal

# 3. Verify with the automated test suite & interactive CAD studio
./litorch tests/test_cgal.scm
./litorch examples/graphics/cgal_demo.scm
```

---

## 2. Quick Start (Hybrid OpenCSG + CGAL Workflow)

```scheme
(import "cgal")

;; Exact CSG Widget with razor-sharp boolean creases:
(define drill (cgal-cylinder 0.55 3.0 'segments 32))
(define widget
  (cgal- (cgal& (cgal-cube 2.0) (cgal-sphere 1.34))
         drill
         (drill.rotate 90 0 0)
         (drill.rotate 0 0 90)))

;; Exact physical measurements (ready for robotics / MuJoCo!):
(println "Watertight:" (widget.closed?) "Volume:" (widget.volume) "Area:" (widget.area))
(println "Unit-density 3x3 inertia tensor:\n" (widget.inertia))

;; Export crisp, watertight binary STL / OBJ / OFF / PLY:
(widget.save! "/tmp/widget_exact.stl")

;; Or compile ANY existing packages/opencsg CSG tree straight to exact CGAL B-Rep:
(import "opencsg")
(define part (csg-difference (csg-cube 2.0) (csg-cylinder 0.6 3.0)))
(define exact (csg->cgal part))          ; exact B-Rep CGALMesh
(define ui (csg-show (exact.->csg 'color '(0.3 0.7 0.9))))
```

---

## 3. Primitives & Extrusions

| Function | Signature / Options | Description |
|---|---|---|
| `cgal-cube` | `(cgal-cube size ['center #t])` | Exact box (`size` = scalar or `(sx sy sz)`). |
| `cgal-sphere` | `(cgal-sphere r ['segments 28] ['rings 18])` | Watertight UV sphere. |
| `cgal-cylinder` | `(cgal-cylinder r h ...)` or `(cgal-cylinder r1 r2 h ['segments 32] ['center #t])` | Cylinder or frustum along Y. |
| `cgal-cone` | `(cgal-cone r h ['segments 32] ['center #t])` | Pointed cone along Y. |
| `cgal-prism` | `(cgal-prism n r h ['center #t])` | Regular $n$-sided prism along Y. |
| `cgal-torus` | `(cgal-torus R r ['major-seg 36] ['minor-seg 18])` | Watertight torus in the XZ plane. |
| `cgal-extrude-linear` | `(cgal-extrude-linear poly-2d h ['twist 0] ['slices 1] ['scale 1.0] ['center #t])` | 2D polygon extrusion along Y (with optional twist/taper). |
| `cgal-extrude-rotate` | `(cgal-extrude-rotate profile-2d ['segments 32])` | 2D profile rotational lathe around Y. |
| `(CGALMesh verts faces)` | `[V,3]` float32 & `[F,3]` int64 Tensors or lists | Build & auto-repair/orient a `CGALMesh` from raw geometry. |
| `(cgal-load path)` | `.stl`, `.obj`, `.off`, `.ply` | Load and orient an existing 3D mesh file. |

---

## 4. Exact Booleans, Convex Hull, 3D Minkowski Sum & Clipping

- **Exact 3D Booleans** (`PMP::corefine_and_compute_*` with automatic `Nef_polyhedron_3<Epeck>` exact fallback for coplanar/degenerate cases):
  - `(m.union other [exact-nef?])` / `(cgal+ a b ...)` / `(cgal-union* a b ...)`
  - `(m.difference other [exact-nef?])` / `(cgal- a b ...)` / `(cgal-difference* a b ...)`
  - `(m.intersection other [exact-nef?])` / `(cgal& a b ...)` / `(cgal-intersection* a b ...)`
- **Exact Half-Space Clipping**:
  - `(m.clip plane-point plane-normal [close?=#t])` — slices the solid by $\langle x - p, n \rangle \le 0$ and caps the cross-section when `close?` is `#t`.
- **Exact 3D Convex Hull**:
  - `(cgal-hull item1 item2 ...)` / `(m.hull others...)` — accepts any mix of `CGALMesh`es and `[N, 3]` PyTorch point-cloud Tensors.
- **Exact 3D Minkowski Sum ($A \oplus B$)**:
  - `(cgal-minkowski a b)` / `(a.minkowski b)` — computed via exact `CGAL::Nef_polyhedron_3<Epeck>` + `CGAL::minkowski_sum_3`. Ideal for rounding/beveling CAD edges (`cube ⊕ sphere`) and robotics configuration-space obstacle inflation.
- **Transforms & Patterns** (non-mutating):
  - `(m.translate dx dy dz)`, `(m.rotate rx ry rz)`, `(m.scale s)` / `(m.scale sx sy sz)`, `(m.mirror nx ny nz)` (auto-flips face orientation), `(m.transform mat4)`, `(cgal-polar-array ...)`, `(cgal-linear-array ...)`.

---

## 5. Mesh Processing, Repair & 2D Offsetting

| Method / Function | Description |
|---|---|
| `(m.remesh target-edge-len [iters=3])` | Isotropic remeshing (`PMP::isotropic_remeshing`) for uniform-quality triangles. |
| `(m.simplify stop-ratio)` | Lindstrom-Turk edge-collapse decimation retaining `stop-ratio` $\in (0, 1)$ of edges. |
| `(m.smooth [iters=3] [time-step=0.001])` | Mean-curvature flow smoothing (`PMP::smooth_shape` with Eigen). |
| `(m.subdivide [iters=1] [method='loop])` | `'loop`, `'catmull-clark`, or `'sqrt3` surface subdivision. |
| `(m.fill-holes)` | Triangulate, refine, and fair all boundary holes to restore watertightness. |
| `(m.split-components)` | Split disconnected shells into a list of `CGALMesh`es. |
| `(cgal-poly2d-offset poly-2d offset)` | Exact 2D straight-skeleton inward (`offset < 0`) or outward (`offset > 0`) polygon offsetting. |

---

## 6. Exact Physical Properties & Vectorized PyTorch Spatial Queries

- **Mass & Topology Inspection**:
  - `(m.stats)` → `#dict` containing `'vertices`, `'faces`, `'edges`, `'closed?`, `'valid?`, `'self-intersects?`, `'area`, `'volume`, `'centroid` (`[3]` Tensor), `'bbox-min` (`[3]` Tensor), `'bbox-max` (`[3]` Tensor), and `'inertia` (`[3, 3]` unit-density inertia Tensor about the centroid).
  - Shorthand methods: `(m.volume)`, `(m.area)`, `(m.centroid)`, `(m.inertia)`, `(m.bbox)`, `(m.closed?)`, `(m.valid?)`, `(m.self-intersects?)`.
- **AABB-Tree Spatial Queries (PyTorch Tensors)**:
  - `(m.sdf points)` — exact Signed Distance Field for `[N, 3]` float32 `points` → `(list sdf[N] closest_pts[N,3])` (negative inside, positive outside).
  - `(m.inside? points)` — exact point-in-solid test → `[N]` `bool` Tensor.
  - `(m.raycast origins dirs)` — exact ray intersections for `[N, 3]` rays → `(list hits[N] dists[N] normals[N,3])`.
- **Tensor & File Export**:
  - `(m.->tensors [smooth?=#f])` → `(list verts[V,3] normals[V,3] faces[F,3])` PyTorch Tensors (`smooth?=#f` preserves razor-sharp CAD creases).
  - `(m.save! path [binary?=#t])` — writes exact `.stl`, `.obj`, `.off`, or `.ply`.
  - `(csg->cgal solid [exact-nef?])` & `(m.->csg ['color ...] ['smooth? #f])` — lossless bridge with `packages/opencsg`.
  - `(cgal-show mesh-or-csg ['title ...] ['color ...] ['smooth? #f])` — quick non-blocking Qt 6 + OpenGL preview.

<!-- doc-nav -->
---

← Previous: [OpenCSG Solid Modeling](opencsg.md) · [Documentation Index](README.md) · Next: [MuJoCo Physics & Robotics](mujoco.md) →
