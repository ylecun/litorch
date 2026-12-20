# LiTorch MuJoCo Physics & Robotics Interface (`packages/mujoco`)

Native C++17 interface to **Google DeepMind's MuJoCo** physics engine (`src/mujoco_ext.cpp` → `build/liblitorch_mujoco.so`, wrapped by `packages/mujoco`) with first-class **PyTorch Tensor** state/action/kinematics/dynamics/linearization I/O and a hardware-accelerated **Qt 6 + OpenGL 3.3 Core** 3D viewer (`MjViewer`).

---

## Setup & Building

Run the bundled setup helper to download the official MuJoCo C SDK into `.opt/mujoco` and compile `build/liblitorch_mujoco.so`:

```bash
./scripts/setup_mujoco.sh
```

Or point `Makefile` at an existing MuJoCo installation:

```bash
make mujoco MUJOCO_PREFIX=/path/to/mujoco
```

Once `.opt/mujoco` (or `MUJOCO_PREFIX`) is present, `make` builds `build/liblitorch_mujoco.so` automatically.

---

## Quick Start

```scheme
(import "mujoco")
(import "gl3d")

;; Load from an MJCF/URDF .xml file, a compiled .mjb file, or an inline XML string!
(define sim (MjSim ".opt/mujoco/model/humanoid/humanoid.xml"))

;; Step physics and read PyTorch tensors directly
(sim 'set-ctrl! (tensor-zeros (list (sim 'nu)) 'dtype 'float64))
(sim 'step! 10)
(println "t =" (sim 'time) "| qpos shape =" ((sim 'qpos) 'shape))

;; Live hardware-accelerated Qt 6 + OpenGL 3.3 Core 3D viewer
(define app (Application))
(define viewer (MjViewer sim 760 540))
(viewer 'set-orbit! 40.0 18.0 3.4 '(0 0.9 0))
(viewer 'show "MuJoCo Humanoid")
(app 'run) ;; Omit when running interactively inside the live REPL!
```

---

## `MjModel` API

| Method | Description |
|---|---|
| `(MjModel source)` | Load from `.xml` file path, `.mjb` binary path, or inline MJCF XML string. |
| `(m 'info)` | `#dict` of dimensions (`nq`, `nv`, `nu`, `na`, `nbody`, `njnt`, `ngeom`, `nsite`, `nsensordata`, `nkey`, `timestep`, `gravity`). |
| `(m 'nq)` / `'nv` / `'nu` / `'na` / `'nbody` / `'njnt` / `'ngeom` / `'nsite` / `'nsensordata` / `'nkey` | Dimension accessors. |
| `(m 'timestep)` / `(m 'set-timestep! dt)` | Get or set integration timestep in seconds. |
| `(m 'set-gravity! '(gx gy gz))` | Set gravity vector. |
| `(m 'enable-energy! #t)` | Enable potential & kinetic energy computation (`mjENBL_ENERGY`). |
| `(m 'name->id type name)` / `(m 'id->name type id)` / `(m 'names type)` | Lookup names/IDs for `'body`, `'joint`, `'geom`, `'site`, `'actuator`, `'sensor`, `'camera`, `'key`, `'tendon`. |
| `(m 'ctrl-range)` / `(m 'jnt-range)` | Actuator control limits `[nu, 2]` and joint limits `[njnt, 2]` as PyTorch tensors. |
| `(m 'geoms)` / `(m 'mesh-data mesh-id)` | Geom metadata and mesh vertex/index tensors. |
| `(m 'save-binary! path)` | Save compiled `.mjb` binary model. |
| `(m 'make-sim)` | Create a new `MjSim` simulation instance. |

---

## `MjSim` API

| Category | Methods |
|---|---|
| **Stepping** | `(s 'reset! [keyframe-id-or-name])`, `(s 'step! [nsteps=1])`, `(s 'step1!)`, `(s 'step2!)`, `(s 'forward!)`, `(s 'inverse!)`, `(s 'kinematics!)` |
| **State & Controls (PyTorch Tensors)** | `qpos`, `set-qpos!`, `qvel`, `set-qvel!`, `qacc`, `ctrl`, `set-ctrl!`, `set-actuator!`, `qfrc-applied`, `set-qfrc-applied!`, `xfrc-applied`, `set-xfrc-applied!`, `sensordata`, `time`, `set-time!`, `energy` |
| **World Kinematics** | `xpos`, `xquat`, `xmat`, `cvel`, `subtree-com`, `geom-xpos`, `geom-xmat`, `site-xpos`, `site-xmat`, plus name-aware `body-pos`, `site-pos`, `geom-pos` |
| **Robotics & Dynamics** | `(s 'jac-body id-or-name)` → `(Jp Jr)`, `(s 'jac-site id-or-name)` → `(Jp Jr)`, `(s 'mass-matrix)` → `M(q) [nv, nv]`, `(s 'qfrc-bias)` → `C(q,qdot)+g(q)`, `(s 'qfrc-inverse)`, `(s 'contacts)` |
| **LQR / MPC / RL** | `(s 'transition-fd [eps=1e-6] [centered?=#t])` → `(list A B)` discrete transition Jacobians via `mjd_transitionFD`; `(s 'get-state)` / `(s 'set-state! st)` deterministic full-physics snapshot & restore (`mjSTATE_FULLPHYSICS`) |

All tensor getters accept an optional dtype (`'float64` default, or `'float32` for direct neural-network policy input).

---

## `MjViewer` (Qt 6 + OpenGL 3.3 Core 3D Renderer)

`MjViewer` renders every geom (`plane`, `sphere`, `box`, `cylinder`, `capsule`, `ellipsoid`, `mesh`) into LiTorch's `Scene3D` widget (`packages/gl3d`), converting MuJoCo's Z-up world frame cleanly into OpenGL's Y-up camera space:

- `(MjViewer sim [w=760] [h=540])`
- `(v 'sync!)` — push updated geom world poses to the GPU
- `(v 'rebuild-scene!)` — rebuild 3D meshes after swapping models
- `(v 'set-orbit! yaw pitch dist [target])` / `(v 'set-wireframe! bool)`
- `(v 'show [title])` / `(v 'close)` — standalone window (or embed `(field v 'scene)` directly inside any `Window`/`HBox`/`VBox`)
- `(v '->tensor)` / `(v 'save! path)` — capture `[H, W, 4]` `uint8` RGBA PyTorch tensor or PNG (works both on hardware OpenGL and headlessly under `QT_QPA_PLATFORM=offscreen`)

---

## Interactive Robotics & PyTorch LQR Demo

```bash
./litorch examples/simulation-games/mujoco_demo.scm
```

Computes an optimal **Discrete-Time Algebraic Riccati Equation (DARE) LQR** controller directly in PyTorch from MuJoCo's `(sim 'transition-fd)` linearization to balance a 3D Cart-Pole in real time — with live **Impulse Kick**, **Target X** tracking slider, **LQR ON/OFF**, **Double Pendulum**, and **MuJoCo Humanoid** switching.

<!-- doc-nav -->
---

← Previous: [CGAL Exact B-Rep CAD](cgal.md) · [Documentation Index](README.md) · Next: [raylib 5.5 Game Engine](raylib.md) →
