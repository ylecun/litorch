# OpenCSG Programmatic 3D Solid Modeling (`packages/opencsg`)

LiTorch includes a native C++17 **OpenCSG 1.8.2** interface (`src/opencsg_ext.cpp` → `build/liblitorch_opencsg.so`) paired with an OpenSCAD-style functional/OOP CAD library (`packages/opencsg`). You can build arbitrarily nested parametric 3D solids using Constructive Solid Geometry (CSG), inspect them live in an interactive Qt 6 + OpenGL viewport (non-blocking from the REPL!), cast vectorized PyTorch rays against the exact CSG solid, render images to PyTorch tensors, and export watertight binary `.stl` meshes for 3D printing or downstream simulation.

---

## 1. Installation & Building

```bash
# 1. Download and compile OpenCSG 1.8.2 locally into .opt/opencsg/
bash scripts/setup_opencsg.sh

# 2. Build the native C++17 Qt 6 + OpenGL + OpenCSG extension
make -j$(nproc) opencsg        # or: make USE_XPU=1 opencsg

# 3. Verify with the automated test suite & interactive CAD studio
QT_QPA_PLATFORM=offscreen ./litorch tests/test_opencsg.scm
./litorch examples/graphics/opencsg_demo.scm
```

---

## 2. Quick Start

```scheme
(import "opencsg")

;; Classic CSG Widget: (Cube ∩ Sphere) \ (3 orthogonal drilled cylinders)
(define cyl (csg-cylinder 0.55 3.0 'segments 32))
(define widget
  (csg-difference
    (csg-intersection
      (csg-cube 2.0 'color '(0.24 0.62 0.94))
      (csg-sphere 1.34 'segments 32 'rings 20 'color '(0.95 0.72 0.24)))
    (csg-color 0.92 0.34 0.32 cyl)
    (csg-color 0.30 0.84 0.48 (csg-rotate 90 0 0 cyl))
    (csg-color 0.74 0.44 0.94 (csg-rotate 0 0 90 cyl))))

;; Display interactively (returns (list win viewer); non-blocking in the REPL!)
(define ui (csg-show widget 'title "CSG Widget"))
(define viewer (cadr ui))

;; Live REPL updates, PNG/Tensor snapshots, and 3D-printable STL export:
(viewer.save! "/tmp/widget.png" 640 480)
(define img (viewer.->tensor 320 240))         ; [240, 320, 4] uint8 Tensor
(viewer.export-stl! "/tmp/widget.stl" 48)      ; Watertight binary STL
```

---

## 3. Primitives & Extrusions

All primitives return immutable CSG AST nodes that can be freely reused across transforms and booleans.

| Function | Signature / Options | Description |
|---|---|---|
| `csg-cube` | `(csg-cube size ['center #t] ['color '(r g b)])` | Axis-aligned box (`size` = scalar or `(sx sy sz)`). |
| `csg-sphere` | `(csg-sphere radius ['segments 28] ['rings 18] ['color ...])` | UV sphere centered at origin. |
| `csg-cylinder` | `(csg-cylinder r h ...)` or `(csg-cylinder r1 r2 h ['segments 32] ['center #t] ['color ...])` | Cylinder or frustum aligned along Y. |
| `csg-cone` | `(csg-cone r h ['segments 32] ['center #t] ['color ...])` | Pointed cone aligned along Y. |
| `csg-prism` | `(csg-prism n r h ['center #t] ['color ...])` | Regular $n$-sided prism along Y. |
| `csg-torus` | `(csg-torus major-r minor-r ['major-seg 36] ['minor-seg 18] ['color ...])` | Concave torus in XZ plane (`convexity=2`). |
| `csg-polyhedron` | `(csg-polyhedron verts indices ['convexity 2] ['color ...])` | Custom closed mesh from `[V,3]` float32 vertices & `[T,3]` int64 triangles (lists or Tensors). |
| `csg-extrude-linear` | `(csg-extrude-linear poly-2d h ['twist 0] ['slices 16] ['scale 1.0] ['center #t] ['color ...])` | OpenSCAD-style 2D polygon extrusion along Y with optional twist & top scaling. |
| `csg-extrude-rotate` | `(csg-extrude-rotate profile-2d ['segments 32] ['convexity 2] ['color ...])` | Rotational lathe of a 2D closed profile `((r0 y0) (r1 y1) ...)` around Y. |

---

## 4. CSG Boolean Operations & DNF Normalization

OpenCSG renders sums of products (Disjunctive Normal Form: unions of intersections/subtractions of primitives). `packages/opencsg` automatically normalizes **arbitrarily nested** unions, differences, and intersections—including De Morgan expansion of `A \ (B ∩ C)` and `A ∩ (B \ C)`—via `csg-compile-dnf`.

| Operator | Alias | Semantics |
|---|---|---|
| `(csg-union a b ...)` | `(csg+ a b ...)` | Set union $A \cup B \cup \dots$ |
| `(csg-difference a b ...)` | `(csg- a b ...)` | Set difference $A \setminus (B \cup C \cup \dots)$ |
| `(csg-intersection a b ...)` | `(csg& a b ...)` | Set intersection $A \cap B \cap \dots$ |

---

## 5. Affine Transforms, Coloring & Parametric Arrays

Transforms accept one or more child solids (multiple children are implicitly unioned) and bake their $4 \times 4$ matrices & inverse-transpose normals cleanly down to the leaf primitives:

- `(csg-translate tx ty tz solid ...)` — translate by $(t_x, t_y, t_z)$.
- `(csg-rotate rx ry rz solid ...)` — Euler XYZ rotation in **degrees**.
- `(csg-scale s solid ...)` or `(csg-scale sx sy sz solid ...)` — uniform or anisotropic scale.
- `(csg-mirror nx ny nz solid ...)` — reflect across the plane through the origin with normal $(n_x, n_y, n_z)$ (automatically flips triangle winding to preserve outward normals!).
- `(csg-matrix m4x4 solid ...)` — apply an arbitrary $4 \times 4$ transform matrix (PyTorch Tensor or nested list).
- `(csg-color r g b solid ...)` — override RGB color `(0..1)` for a subtree.
- `(csg-polar-array n radius solid ['axis 'y] ['start-deg 0] ['span-deg 360] ['rotate-items? #t])` — circular bolt-hole, gear-tooth, or fin pattern.
- `(csg-linear-array n dx dy dz solid)` — repeated linear array with step `(dx, dy, dz)`.

---

## 6. `CSGViewer` Widget, Camera, Ray-Casting & STL Export

`CSGViewer` is a `Widget` subclass (embeddable in any Qt 6 `Window` / `VBox` / `HBox` layout) backed by `QOpenGLWidget` + `OpenCSG::render` on desktop OpenGL, with an automatic exact CSG ray-interval software renderer fallback in headless/offscreen mode (`QT_QPA_PLATFORM=offscreen`).

### Interactive Controls
- **Left-drag**: Orbit camera (yaw / pitch)
- **Right-drag** or **Shift + Left-drag**: Pan target
- **Mouse wheel**: Zoom

### Methods on `CSGViewer`
| Method | Description |
|---|---|
| `(v.set-solid! solid)` | Compile `solid` to DNF and upload all CSG products to the viewer. |
| `(v.clear!)` | Remove all solids from the viewport. |
| `(v.set-camera! yaw pitch dist tx ty tz [fov])` | Position orbit camera (radians, distance, look-at target, optional FOV degrees). |
| `(v.orbit-delta! dyaw [dpitch])` | Smoothly increment camera orbit angles (great inside a `Timer`). |
| `(v.set-algorithm! algo)` | Choose OpenCSG algorithm: `'automatic` (default), `'goldfeather`, or `'scs`. |
| `(v.set-depth-complexity! mode)` | Choose depth-complexity sampling: `'no-sampling`, `'occlusion-query`, or `'depth-complexity`. |
| `(v.set-bg! r g b)` | Set background color `(0..1)`. |
| `(v.set-grid! grid? axes?)` | Toggle the reference floor grid and RGB XYZ axes. |
| `(v.set-wireframe! wire?)` | Toggle wireframe display mode. |
| `(v.stats)` | Return dict `#dict((products . P) (primitives . M) (triangles . T) (algorithm . sym))`. |
| `(v.raycast origins dirs)` | Cast `[N, 3]` float32 rays against the exact CSG solid → `(list hits[N] dists[N] normals[N,3])`. |
| `(v.->tensor [w h])` | Capture rendered viewport as `[H, W, 4]` `uint8` PyTorch RGBA Tensor. |
| `(v.save! path [w h])` | Render and save PNG image to `path`. |
| `(v.export-stl! path [resolution=48])` | Extract a watertight binary STL triangle mesh via dual Surface Nets and return triangle count. |

---

## 7. Exact Vectorized CSG Ray-Casting (PyTorch Integration)

`(viewer.raycast origins dirs)` evaluates exact boolean ray-interval arithmetic (union, intersection, subtraction) across all DNF products in C++ and returns PyTorch tensors directly—useful for differentiable/synthetic LiDAR, depth maps, collision queries, and robotic grasp planning:

```scheme
(define origins (tensor '((0.0 0.0 5.0) (0.75 0.0 5.0)) 'dtype 'float32))
(define dirs    (tensor '((0.0 0.0 -1.0) (0.0 0.0 -1.0)) 'dtype 'float32))
(define rc      (viewer.raycast origins dirs))
;; (car rc)   -> hits    [2] bool   (#f for center hole, #t for solid face)
;; (cadr rc)  -> dists   [2] float32 (exact distance = 4.0 to front face at z = +1.0)
;; (caddr rc) -> normals [2, 3] float32 ([0, 0, +1])
```

<!-- doc-nav -->
---

← Previous: [3D Graphics (OpenGL 3.3)](gl3d.md) · [Documentation Index](README.md) · Next: [CGAL Exact B-Rep CAD](cgal.md) →
