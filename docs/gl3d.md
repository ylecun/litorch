# LiTorch 3D Graphics Library (`packages/gl3d`)

Hardware-accelerated 3D rendering for LiTorch backed by **Qt 6 `QOpenGLWidget` + OpenGL 3.3 Core** (`src/gl3d_qt.cpp` → `build/liblitorch_gl3d.so`, wrapped by `packages/gl3d`).

Because `Scene3D` inherits from `Widget` (`packages/gui`), it embeds natively inside any Qt 6 layout (`Window`, `VBox`, `HBox`, `Grid`) alongside buttons, sliders, timers, and LiTorch's non-blocking Live REPL.

---

## Building & Loading

`build/liblitorch_gl3d.so` is built automatically by `make` when Qt 6 OpenGL Widgets headers are installed (or explicitly via `make gl3d`):

```bash
make -j$(nproc) gl3d
```

Load from Scheme with:

```scheme
(import "gl3d")
```

*(Automatically imports `packages/gui` and initializes Qt 6.)*

---

## Quick Start

```scheme
(import "gl3d")

(define app (Application))
(define win (Window "Hello 3D" 800 600))
(define scene (Scene3D 800 600))
(win 'set-layout! (VBox scene))

(scene 'set-bg! "#0b1120")
(scene 'set-orbit! 35.0 25.0 7.0 '(0 0.5 0))
(scene 'add-grid! 4.0 1.0 "#334155")
(scene 'add-axes! 2.0)

;; Shaded primitives
(scene 'add-mesh! (mesh-cube 1.2) 'color "#38bdf8" 'pos '(-1.6 0.6 0) 'rot '(0 30 0))
(scene 'add-mesh! (mesh-sphere 0.8 24 36) 'color "#f43f5e" 'pos '(1.6 0.8 0))
(scene 'add-mesh! (mesh-torus 0.9 0.28) 'color "#a78bfa" 'pos '(0 1.4 -1.4) 'rot '(55 0 0))

;; 2D PyTorch tensor heightfield surface
(let* ((x (tensor-linspace -3 3 40))
       (xx ((x 'unsqueeze 0) 'expand '(40 40)))
       (zz ((x 'unsqueeze 1) 'expand '(40 40)))
       (r  (sqrt (+ (* xx xx) (* zz zz) 0.1)))
       (h  (* 0.6 (/ (sin (* r 2.5)) (+ 1.0 (* 0.3 r))))))
  (scene 'add-surface! h 'x-min -3 'x-max 3 'z-min -3 'z-max 3 'colormap 'viridis))

(win 'show)
(app 'run) ;; Omit when running interactively inside the live REPL!
```

### Interactive Mouse Camera Controls
- **Left-drag**: Orbit yaw & pitch around the camera target.
- **Right-drag** or **Shift + Left-drag**: Pan camera target.
- **Mouse wheel**: Smooth exponential zoom.

---

## `Scene3D` Widget API

`Scene3D` inherits all `Widget` methods (`show`, `hide`, `resize!`, `set-min-size!`, `set-style!`, `update!`, etc.).

### Camera, Lighting & Viewport
| Method | Description |
|---|---|
| `(Scene3D [w=640] [h=480])` | Create a 3D viewport widget with OpenGL 3.3 Core, 24-bit depth buffer, and 4× MSAA. |
| `(s 'set-orbit! yaw pitch dist [target])` | Position camera in spherical orbit (degrees) around `target` (default `'(0 0 0)`). |
| `(s 'set-camera! eye [target] [up])` | Set explicit look-at camera vectors (lists or 3-element tensors). |
| `(s 'set-perspective! fov [near=0.05] [far=200])` | Set vertical field-of-view (degrees) and clipping planes. |
| `(s 'set-bg! r g b)` / `(s 'set-bg! "#hex")` | Set viewport clear color. |
| `(s 'set-light! pos [color] [ambient] [specular] [shininess])` | Configure primary Blinn-Phong + hemisphere ambient lighting. |
| `(s 'set-wireframe! bool)` | Toggle wireframe polygon mode (`GL_LINE` vs `GL_FILL`). |

### Adding & Updating 3D Objects
| Method | Description |
|---|---|
| `(s 'add-mesh! mesh-or-verts . opts)` | Add a triangle mesh and return its integer object ID. Keyword opts: `'color`, `'pos`, `'rot`, `'scale`, `'matrix`, `'texture`, `'unlit`, `'vertex-colors`, `'normals`, `'uvs`, `'indices`. |
| `(s 'add-surface! z-grid . opts)` | Add a 2D `[H, W]` PyTorch heightfield tensor with auto-normals & colormap (`'x-min`, `'x-max`, `'z-min`, `'z-max`, `'colormap`). |
| `(s 'add-points! verts . opts)` | Add a `[N, 3]` 3D point cloud (`'color`, `'vertex-colors`, `'size`, `'pos`, `'rot`, `'scale`). |
| `(s 'add-lines! verts . opts)` | Add 3D line segments (`'indices`, `'color`, `'vertex-colors`, `'width`, `'pos`, `'rot`, `'scale`). |
| `(s 'add-grid! [half=5] [step=1] [color])` | Add an XZ ground reference grid. |
| `(s 'add-axes! [len=2])` | Add RGB X/Y/Z coordinate axes at the origin. |
| `(s 'update-vertices! id mesh-or-verts ...)` | Stream updated PyTorch vertex/normal/color buffers into an existing object's GPU VBO (for real-time 30–60 FPS animation). |
| `(s 'set-transform! id pos [rot-deg] [scale])` | Set translation, Euler rotation (degrees), and uniform/XYZ scale. |
| `(s 'set-matrix! id mat4)` | Set an explicit `[4, 4]` homogeneous model matrix tensor. |
| `(s 'set-color! id color)` | Update object base color (`"#hex"`, `'(r g b)`, or `'(r g b a)`). |
| `(s 'set-texture! id tensor-or-path-or-#f)` | Bind a 2D texture from a PyTorch tensor (`[H,W,3/4]`, `[3/4,H,W]`, or `[H,W]`), an image file path, or `#f` to unbind. |
| `(s 'set-visible! id bool)` | Show or hide an object without destroying its GPU buffers. |
| `(s 'remove! id)` / `(s 'clear!)` | Remove one object or clear the entire scene. |

### Custom GLSL Shaders & Framebuffer Capture
| Method | Description |
|---|---|
| `(s 'set-shader! vert-src frag-src)` | Compile and activate custom GLSL 3.30 shaders (or `(s 'set-shader! #f)` to restore the built-in Blinn-Phong shader). |
| `(s 'set-uniform! name val)` | Bind a custom GLSL uniform (`float`, 3-element `vec3`, or `[4, 4]` `mat4` tensor). |
| `(s '->tensor)` | Capture the rendered 3D viewport as an `[H, W, 4]` `uint8` RGBA PyTorch tensor. |
| `(s 'save! path)` | Render and save the viewport directly to an image file (e.g. PNG). |

> **Headless / Offscreen Mode**: When run under `QT_QPA_PLATFORM=offscreen` (without a display server or GLX/EGL FBO), `->tensor` and `save!` automatically fall back to a built-in Z-buffered Blinn-Phong software rasterizer so automated scripts and CI tests work seamlessly.

---

## Procedural Meshes, Colormaps & `.obj` Loading

All procedural meshes are generated via vectorized PyTorch tensor operations and return a mesh record inspected via `(mesh? m)`, `(mesh-vertices m)`, `(mesh-normals m)`, `(mesh-uvs m)`, `(mesh-indices m)`, `(mesh-colors m)`, or constructed via `(mesh-make verts normals uvs indices [colors])`:

- `(mesh-cube [size=1.0])` — Flat-shaded cube with per-face normals and UVs.
- `(mesh-plane [w=4.0] [d=4.0] [nx=1] [nz=1])` — Subdivided XZ plane.
- `(mesh-sphere [radius=1.0] [stacks=24] [slices=36])` — Smooth UV sphere with analytical normals.
- `(mesh-cylinder [radius=0.5] [height=1.5] [segments=32] [caps?=#t])` — Smooth barrel with optional flat end-caps.
- `(mesh-torus [R=1.0] [r=0.35] [major-seg=40] [minor-seg=24])` — Smooth torus with exact analytical normals.
- `(mesh-surface z-grid [x-min=-3] [x-max=3] [z-min=-3] [z-max=3] [colormap='viridis])` — Converts any `[H, W]` PyTorch tensor into a smooth-shaded heightfield mesh (`'viridis`, `'plasma`, `'coolwarm`, `'terrain`, or `#f`).
- `(mesh-load-obj path)` — Fast C++ Wavefront `.obj` loader supporting `v`, `vn`, `vt`, triangles/quads/N-gons (fan triangulation), negative relative indices, and automatic smooth normal computation when `vn` is absent.
- `(gl3d-colormap t [cmap='viridis])` — Maps normalized `[0, 1]` tensor values to `[..., 3]` RGB colors.

---

## 4×4 Transform Matrix Helpers

All return `[4, 4]` `float32` PyTorch tensors compatible with `(scene 'set-matrix! id M)`:

- `(mat4-identity)`
- `(mat4-translate tx ty tz)`
- `(mat4-scale s)` / `(mat4-scale sx sy sz)`
- `(mat4-rotate-x deg)` / `(mat4-rotate-y deg)` / `(mat4-rotate-z deg)`
- `(mat4-mul m1 m2 ...)`

---

## Interactive Studio Example

```bash
./litorch examples/graphics/gl3d_demo.scm
```

Launches a Qt 6 + OpenGL 3.3 Core studio animating a real-time PyTorch two-source wave-interference heightfield alongside a textured rotating cube, specular sphere, tilting torus, and orbiting 3D point cloud, with live sliders for frequency, amplitude, orbit speed, colormap selection, wireframe toggle, and PNG snapshots.

<!-- doc-nav -->
---

← Previous: [Qt 6 OOP GUI Toolkit](gui.md) · [Documentation Index](README.md) · Next: [OpenCSG Solid Modeling](opencsg.md) →
