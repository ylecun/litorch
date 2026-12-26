# Qt 6 OOP GUI Toolkit & Live REPL Guide

LiTorch ships with an object-oriented GUI toolkit backed by **Qt 6** ([src/gui_qt.cpp](../src/gui_qt.cpp) → `build/liblitorch_qt.so`) wrapped in idiomatic Scheme classes ([packages/gui](../packages/gui/init.scm)).

Load it with:
```scheme
(import "gui")
```

---

## 1. Non-Blocking Live REPL + Reactive GUI

When `packages/gui` loads `build/liblitorch_qt.so`, the extension automatically creates the `QApplication` singleton and registers a non-blocking event pump via `litorch::set_repl_event_hook()`.

While the interactive GNU Readline REPL waits for your next keystroke at `litorch> `, it calls `poll()` on `stdin` with a 10 ms timeout and pumps `QCoreApplication::processEvents()` on the same thread:
- **In the interactive REPL**: You do **not** need to call `(app 'run)`. Windows, buttons, sliders, keyboard/mouse handlers, and 60 FPS `Timer`s are immediately live while you keep typing in the REPL—with zero multithreading races against the reference-counting GC.
- **In standalone scripts** (`./litorch myapp.scm`): Call `(app 'run)` at the end so the process stays open until the last window closes.
- **During long compute loops** (e.g., neural network training): Call `(app 'process-events)` once per iteration to keep plots and canvases updating live.
- **Headless testing / CI**: Set `QT_QPA_PLATFORM=offscreen` to run GUI scripts and save `Canvas` PNGs without a display server.

---

## 2. Class Hierarchy & Reference (`packages/gui`)

```text
Application
Timer
Image (alias: Sprite)
Layout
 ├── VBox
 ├── HBox
 └── Grid
Widget
 ├── Window
 ├── Label
 ├── Button
 ├── LineEdit
 ├── TextEdit
 ├── CheckBox
 ├── Slider
 ├── SpinBox
 ├── ProgressBar
 ├── ComboBox
 └── Canvas
      └── PlotCanvas
```

### `Application`
- `(Application)` — wrapper around the global Qt 6 application instance.
- `(app 'run)` — enters Qt's blocking event loop (`QApplication::exec()`); returns exit status.
- `(app 'quit)` — exits the Qt event loop.
- `(app 'process-events)` — pumps all pending Qt events immediately without blocking.

### `Layout`, `VBox`, `HBox`, `Grid`
- `(VBox w1 w2 ...)` / `(HBox w1 w2 ...)` — vertical / horizontal box layouts accepting optional initial child widgets or nested layouts.
- `(Grid)` — 2D grid layout.
- Methods:
  - `(lay 'add widget-or-layout [stretch])`
  - `(lay 'add-stretch [stretch])`
  - `(lay 'set-spacing! px)`
  - `(lay 'set-margins! all)` or `(lay 'set-margins! left top right bottom)`
  - `(grid 'add-at widget row col [row-span] [col-span])`

### `Widget` & `Window`
- `(Window [title] [width height])` — top-level window subclass of `Widget`.
- Common `Widget` methods (mutators return `self` for chaining):
  - `(w 'show)`, `(w 'hide)`, `(w 'close)`, `(w 'visible?)`
  - `(w 'title)`, `(w 'set-title! str)`
  - `(w 'width)`, `(w 'height)`, `(w 'resize! width height)`, `(w 'set-min-size! w h)`, `(w 'set-fixed-size! w h)`
  - `(w 'enabled?)`, `(w 'set-enabled! bool)`
  - `(w 'set-tooltip! str)`, `(w 'set-style! qt-css-str)`
  - `(w 'set-layout! layout)`, `(w 'update!)`, `(w 'set-focus!)`
- Dialog methods on `Window`:
  - `(win 'message-box title text)`
  - `(win 'open-file-dialog [title] [filter])` → path string or `'()`
  - `(win 'save-file-dialog [title] [filter])` → path string or `'()`

### Standard Controls
| Class | Constructor | Methods |
|---|---|---|
| `Label` | `(Label [text])` | `text`, `set-text!` |
| `Button` | `(Button [text])` | `text`, `set-text!`, `(on-click (lambda () ...))`, `click!` |
| `LineEdit` | `(LineEdit [text])` | `text`, `set-text!`, `set-placeholder!`, `(on-change (lambda (s) ...))`, `(on-return (lambda () ...))` |
| `TextEdit` | `(TextEdit [text])` | `text`, `set-text!`, `append!`, `set-readonly!` |
| `CheckBox` | `(CheckBox [text])` | `checked?`, `set-checked!`, `(on-toggle (lambda (bool) ...))` |
| `Slider` | `(Slider lo hi [val])` or `(Slider 'vertical)` | `set-range!`, `value`, `set-value!`, `(on-change (lambda (int) ...))` |
| `SpinBox` | `(SpinBox [lo hi [val]])` | `set-range!`, `set-step!`, `set-decimals!`, `value`, `set-value!`, `(on-change (lambda (float) ...))` |
| `ProgressBar` | `(ProgressBar [lo hi])` | `set-range!`, `value`, `set-value!` |
| `ComboBox` | `(ComboBox item1 item2 ...)` | `add-item!`, `add-items!`, `current-index`, `current-text`, `set-current-index!`, `(on-change (lambda (idx text) ...))` |

### `Canvas` & `PlotCanvas` (2D Vector Drawing + PyTorch `Tensor` Display)
`Canvas` renders onto an RGBA8888 backing `QImage`, so drawing calls can happen at any time (REPL, timers, callbacks) and automatically repaint.

Colors accept CSS hex strings (`"#38e898"`), color names (`"cyan"` / `'cyan`), RGBA lists (`'(255 128 0)` or `'(255 128 0 180)`), or `#f`/`'()` for transparent.

- `(Canvas [width height])` (default `320 x 240`)
- Drawing methods:
  - `(c 'clear [color])`
  - `(c 'draw-line x1 y1 x2 y2 [color] [line-width])`
  - `(c 'draw-rect x y w h [fill-color] [stroke-color] [line-width])`
  - `(c 'draw-circle cx cy radius [fill-color] [stroke-color] [line-width])`
  - `(c 'draw-text x y text [color] [point-size])`
  - `(c 'draw-polyline '((x0 y0) (x1 y1) ...) [color] [line-width])`
  - `(c 'draw-polygon '((x0 y0) (x1 y1) (x2 y2) ...) [fill-color] [stroke-color] [line-width])`
- **PyTorch `Tensor` Display**:
  - `(c 'set-tensor! tensor [auto-scale?])` — replaces the full canvas buffer.
  - `(c 'draw-tensor tensor x y [w h] [auto-scale?] [angle-deg] [opacity] [smooth?])` — composites a PyTorch `Tensor` (with alpha if 4-channel RGBA) onto a region of the canvas.
  - Accepts `[H, W]` grayscale, `[H, W, 1]`, `[H, W, 3]` RGB, `[H, W, 4]` RGBA, or PyTorch CHW `[1, H, W]` / `[3, H, W]` / `[4, H, W]`.
  - Handles `uint8` (`0..255`) or float tensors (`0..1`, or min-max normalized when `auto-scale?` is `#t`).
- **Images & Sprites (Alpha-Blended Blitting)**:
  - `(c 'draw-image img x y [w h] [angle-deg] [opacity] [smooth?])` — paints an `Image`/`Sprite` at `(x, y)` with optional scaling, rotation around its center, opacity (`0.0..1.0`), and smoothing (`#f` for crisp pixel art).
  - `(c 'draw-sprite sheet sx sy sw sh dx dy [dw dh] [angle-deg] [opacity] [smooth?])` — blits a sub-rectangle `(sx, sy, sw, sh)` from a sprite sheet `Image` onto `(dx, dy)`.
  - `(c '->image)` — returns a snapshot `Image` of the current canvas.
- Export:
  - `(c 'save! "out.png")` → `#t` on success.

### `Image` / `Sprite` (Offscreen RGBA8888 Buffers & Sprite Sheets)
`Sprite` is an alias for `Image`.
- Constructors:
  - `(Image "ship.png")` — load PNG / JPG / BMP / GIF / WebP (preserving alpha).
  - `(Image tensor [auto-scale?])` — create from a PyTorch `Tensor`.
  - `(Image width height [fill-color])` — blank offscreen sprite buffer (default transparent).
- Inspection & I/O: `(img 'width)`, `(img 'height)`, `(img 'size)`, `(img '->tensor)` (`[H, W, 4]` `uint8` Tensor), `(img 'save! "out.png")`.
- Non-mutating transforms (return a new `Image`):
  - `(img 'crop x y w h)`, `(img 'scale w h [smooth?])`, `(img 'flip [horiz?] [vert?])`, `(img 'rotate angle-deg [smooth?])`.
- Procedural drawing directly onto an offscreen sprite:
  - `(img 'clear [color])`, `(img 'draw-line ...)`, `(img 'draw-rect ...)`, `(img 'draw-circle ...)`, `(img 'draw-polygon ...)`, `(img 'draw-text ...)`, `(img 'draw-image other x y ...)`.
- Input events (coordinates automatically scaled to backing image space; auto-repeat key events filtered out for smooth arcade controls):
  - `(c 'on-mouse-press (lambda (x y button) ...))`
  - `(c 'on-mouse-move (lambda (x y buttons) ...))`
  - `(c 'on-mouse-release (lambda (x y button) ...))`
  - `(c 'on-key-press (lambda (key-sym) ...))` — symbols: `'left`, `'right`, `'up`, `'down`, `'space`, `'return`, `'escape`, `'a`..`'z`, `'0`..`'9`
  - `(c 'on-key-release (lambda (key-sym) ...))`
- **`PlotCanvas`** (subclass of `Canvas`):
  - `(PlotCanvas [width height])`
  - `(pc 'plot! ys-list [color] [title])` — auto-scales Y-axis and draws axes, labels, and curve.

### `Timer`
- `(Timer)`
- `(t 'start! interval-ms)`, `(t 'stop!)`, `(t 'active?)`, `(t 'set-single-shot! bool)`
- `(t 'on-timeout (lambda () ...))`

---

## 3. Included GUI Examples

1. **Qt 6 Widgets, Timed Drawings & Callbacks Showcase** ([examples/gui-plotting/qt_widgets_demo.scm](../examples/gui-plotting/qt_widgets_demo.scm)):
   Showcases all standard widgets and layouts (`VBox`, `HBox`, `Grid`, `ComboBox`, `LineEdit`, `Slider`, `SpinBox`, `CheckBox`, `ProgressBar`, `Button`, read-only `TextEdit` event log, modal `message-box`), 30 FPS `Timer`-driven 2D vector drawing on `Canvas` (Harmonic Orbit, Lissajous Curve, Bouncing Particles), live scrolling `PlotCanvas`, and Scheme closure callbacks (`on-click`, `on-change`, `on-return`, `on-toggle`, `on-timeout`, `on-mouse-press`/`move`/`release`, `on-key-press`).
   ```bash
   ./litorch examples/gui-plotting/qt_widgets_demo.scm
   ```
   Or load interactively inside the REPL without blocking:
   ```scheme
   litorch> (load "examples/gui-plotting/qt_widgets_demo.scm")
   litorch> (win 'log! "Hello from REPL!")
   ```

2. **PyTorch Live Tensor Wave Visualizer** ([examples/gui-plotting/gui_tensor_demo.scm](../examples/gui-plotting/gui_tensor_demo.scm)):
   Computes a 2D interference wave field on `libtorch`, renders the RGB `[160, 160, 3]` tensor onto a `Canvas` at 30 FPS, plots a 1D slice on `PlotCanvas`, and exposes live controls.
   ```bash
   ./litorch examples/gui-plotting/gui_tensor_demo.scm
   ```

3. **Lunar Lander Arcade Game** ([`lunar_lander.scm`](https://github.com/ylecun/litorch-sim/blob/main/examples/simulation-games/lunar_lander.scm) in `litorch-sim`, install via `./lipip install raylib`):
   Complete OOP game (`Particle`, `Terrain`, `Lander`, `LunarLanderGame`) with 60 FPS flight physics, procedural lunar terrain & blinking `LZ-1` pad, exhaust/crash particle system, keyboard controls (`Up`/`W`/`Space`, `Left`/`A`, `Right`/`D`, `R`, `P`, `G`), and an optional PD Autopilot.
   ```bash
   ./lipip install raylib
   ./litorch local/examples/raylib/lunar_lander.scm --run
   ```
   Or launch live from the REPL and tweak gravity or autopilot interactively:
   ```scheme
   litorch> (load "local/examples/raylib/lunar_lander.scm")
   litorch> (game 'set-gravity! 18.0)
   litorch> (game 'set-autopilot! #t)
   ```

4. **LeNet-5 MNIST Live Trainer & Hyperparameter Dashboard** ([examples/deep-learning/lenet_mnist_gui.scm](../examples/deep-learning/lenet_mnist_gui.scm)):
   Trains a LeNet-5 convolutional neural network on real MNIST (using a `define-native-module` C++17 IDX binary loader and tensor visualization kernels), with dual Train/Test Loss & Accuracy curves, a 10-digit live prediction grid, Conv1 5×5 filter heatmaps, an interactive mouse digit drawing pad with live softmax probabilities, and live hyperparameter controls (Optimizer `Adam`/`AdamW`/`SGD`, Learning Rate, Weight Decay, SGD Momentum, Batch Size, Activation, Pooling, Dropout).
   ```bash
   ./litorch examples/deep-learning/lenet_mnist_gui.scm --run
   ```
   Or load live inside the REPL:
   ```scheme
   litorch> (load "examples/deep-learning/lenet_mnist_gui.scm")
   litorch> (dash 'start!)
   litorch> (dash 'set-lr! 0.0005)
   litorch> (dash 'set-optimizer! "SGD")
   ```

<!-- doc-nav -->
---

← Previous: [LiTorch IDE](ide.md) · [Documentation Index](README.md) · Next: [Matplotlib-Style Plotting](plot.md) →
