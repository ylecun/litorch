# raylib 5.5 Game Engine Interface (`packages/raylib`)

LiTorch includes a native C++17 binding to **[raylib 5.5](https://www.raylib.com/)** (`src/raylib_ext.cpp` → `build/liblitorch_raylib.so`) paired with an ergonomic OOP & functional Scheme wrapper (`packages/raylib`).

Because **LiTorch owns the main loop**, you get fast 60+ FPS OpenGL 2D/3D rendering, hardware sprites, custom GLSL shaders, gamepads, and audio—with **direct PyTorch Tensor interoperability** for procedural textures, 3D heightmaps, synthesized sound, and RL/JEPA visual observations.

---

## Installation & Building

Run the one-command setup script to download the official raylib 5.5 Linux SDK into `.opt/raylib` and compile `build/liblitorch_raylib.so`:

```bash
./scripts/setup_raylib.sh
```

Or build against a system-installed raylib (`RAYLIB_PREFIX=/usr/local` by default when `.opt/raylib` is absent):

```bash
make raylib
./litorch tests/test_raylib.scm
./litorch examples/simulation-games/raylib_demo.scm
```

---

## Quick Start

```scheme
(import "raylib")

(rl-set-config-flags! 'msaa 'vsync)
(rl-init-window! 800 500 "LiTorch + raylib")
(rl-set-target-fps! 60)

(let ((cam (RlCamera3D '(6.0 5.0 6.0) '(0.0 0.0 0.0) '(0.0 1.0 0.0) 45.0))
      (t 0.0))
  (while (not (rl-window-should-close?))
    (setq t (+ t (rl-frame-time)))
    (cam 'orbit! 8.0 (* t 0.5) 0.45)
    (rl-with-drawing
      (rl-clear-background! "#0b1326")
      (rl-with-mode-3d cam
        (rl-draw-grid! 12 1.0)
        (rl-draw-cube! '(0.0 1.0 0.0) '(1.5 1.5 1.5) "#38bdf8")
        (rl-draw-cube-wires! '(0.0 1.0 0.0) '(1.52 1.52 1.52) 'white))
      (rl-draw-fps! 12 12))))

(rl-close-window!)
```

---

## PyTorch Tensor Interoperability

| Direction | API | Use Case |
| :--- | :--- | :--- |
| **Tensor → CPU `RlImage`** | `(RlImage tensor [auto-scale?])` | Headless PNG export, image generation (`[H,W]`, `[H,W,3/4]`, `[C,H,W]`) |
| **CPU `RlImage` → Tensor** | `(img '->tensor)` | Load PNG/JPG/TGA/BMP as `[H, W, 4]` uint8 PyTorch Tensor |
| **Tensor → GPU `RlTexture`** | `(RlTexture tensor [auto-scale?])` | Upload neural outputs or procedural textures to GPU |
| **Live Tensor → GPU Stream** | `(tex 'update-tensor! tensor)` | Stream live PyTorch frames/heatmaps to GPU at 60+ FPS |
| **GPU FBO → Tensor** | `(rt '->tensor)` / `(rl-screen->tensor)` | Read rendered 2D/3D camera views upright into `[H, W, 4]` Tensor (RL / JEPA!) |
| **Tensor → 3D Terrain** | `(RlModel 'heightmap tensor '(w h l))` | Generate a 3D heightfield mesh directly from a 2D PyTorch Tensor |
| **Tensor → Audio `RlSound`** | `(RlSound tensor [sample-rate])` | Play mono `[N]` or stereo `[N,2]` PyTorch / `lib/audio` / `lib/modular` audio |

---

## OOP Classes (`packages/raylib`)

- **`RlImage`**: CPU image (works headlessly without an OpenGL window). Constructors accept file paths, PyTorch Tensors, solid color `(w h col)`, or procedural generators (`'checked`, `'perlin`, `'cellular`, `'gradient`). Methods: `'size`, `'copy`, `'resize!`, `'crop!`, `'flip-h!`, `'flip-v!`, `'rotate!`, `'save!`, `'->tensor`, `'->texture`, `'unload!`.
- **`RlTexture`**: GPU `Texture2D`. Constructors accept file paths, `RlImage`, or PyTorch Tensors. Methods: `'size`, `'set-filter!` (`'point`, `'bilinear`, `'trilinear`, `'anisotropic`), `'update-tensor!`, `'draw`, `'draw-ex`, `'draw-centered`, `'draw-pro`, `'unload!`.
- **`RlRenderTexture`**: Offscreen GPU framebuffer (FBO). Methods: `'size`, `'begin!`, `'end!`, `'draw`, `'->tensor`, `'unload!`.
- **`RlCamera2D`**: 2D camera with `'set-offset!`, `'set-target!`, `'set-rotation!`, `'set-zoom!`, `'screen->world`, `'world->screen`.
- **`RlCamera3D`**: 3D camera with `'set-pos!`, `'set-target!`, `'set-fovy!`, `'orbit!` (spherical coordinates), `'world->screen`, `'mouse-ray` (3D ray picking).
- **`RlModel`**: 3D meshes loaded from `.glb`/`.gltf`/`.obj` or generated via `'cube`, `'sphere`, `'cylinder`, `'torus`, `'knot`, `'plane`, `'heightmap`. Methods: `'set-texture!`, `'draw`, `'draw-ex`, `'draw-wires`, `'unload!`.
- **`RlShader`**: Custom GLSL 330 shaders (`'from-files` or `'from-memory`). Methods: `'loc`, `'set-float!`, `'set-vec2!`, `'set-vec3!`, `'set-vec4!`, `'begin!`, `'end!`, `'unload!`.
- **`RlSound` / `RlMusic`**: Audio effects (WAV/OGG/MP3 or PyTorch Tensor) and streaming music (`'play!`, `'stop!`, `'update!`, `'set-volume!`, `'set-pitch!`, `'unload!`).

---

## Scoping Macros

- `(rl-with-drawing body ...)` — wraps `rl-begin-drawing!` / `rl-end-drawing!`
- `(rl-with-mode-2d cam body ...)` — wraps `RlCamera2D`
- `(rl-with-mode-3d cam body ...)` — wraps `RlCamera3D`
- `(rl-with-texture rt body ...)` — renders into an offscreen `RlRenderTexture`
- `(rl-with-shader sh body ...)` — activates a custom GLSL `RlShader`
- `(rl-with-blend mode body ...)` — sets blend mode (`'alpha`, `'additive`, `'multiplied`, `'add-colors`)

---

## Colors & Input

- **Colors** accept named symbols (`'white`, `'red`, `'sky-blue`, `'gold`, `'cyan`, `'blank`, ...), CSS hex strings (`"#RRGGBB"` or `"#RRGGBBAA"`), or `'(r g b)` / `'(r g b a)` lists (0–255).
- **Keyboard** (`rl-key-down?`, `rl-key-pressed?`, `rl-key-released?`) accepts symbols `'a`..`'z`, `'0`..`'9`, `'up`, `'down`, `'left`, `'right`, `'space`, `'enter`, `'escape`, `'shift`, `'ctrl`, `'f1`..`'f12`, or integer keycodes.
- **Mouse** (`rl-mouse-pos`, `rl-mouse-delta`, `rl-mouse-wheel`, `rl-mouse-down?`, `rl-mouse-pressed?`) accepts `'left`, `'right`, `'middle`.
- **Gamepads**: `rl-gamepad-available?`, `rl-gamepad-name`, `rl-gamepad-button-down?`, `rl-gamepad-axis`.
- **Collisions**: `rl-collide-recs?`, `rl-collide-circles?`, `rl-collide-circle-rec?`, `rl-collide-point-rec?`, `rl-collide-point-circle?`, `rl-ray-hit-sphere`, `rl-ray-hit-box`.

---

## Demo

See [`examples/simulation-games/raylib_demo.scm`](../examples/simulation-games/raylib_demo.scm) for a full 60 FPS interactive demo combining a 3D PyTorch heightmap terrain, a live GPU-streamed PyTorch plasma texture on a spinning torus knot, 3D mouse ray-picking with PyTorch-synthesized FM audio, a custom GLSL post-processing shader, and a Picture-in-Picture Vision FBO read back as a PyTorch Tensor every frame.

<!-- doc-nav -->
---

← Previous: [MuJoCo Physics & Robotics](mujoco.md) · [Documentation Index](README.md) · Next: [Real-Time Audio & MIDI](music.md) →
