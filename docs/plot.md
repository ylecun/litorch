# Matplotlib-Style Plotting Package (`packages/plot`)

`packages/plot` brings the familiar **Python `matplotlib.pyplot` & OOP `Figure`/`Axes` workflow** directly to LiTorch — accepting PyTorch `Tensor`s (auto-detached) and Scheme lists/vectors seamlessly, with **dual backends**:
- **Interactive Qt 6 Viewer + Antialiased PNG/JPG Export** (`plt.show`, `plt.savefig "fig.png"`)
- **Pure Vector SVG Export** (`plt.savefig "fig.svg"` — zero GUI dependency, crisp at any zoom!)

```scheme
(import "plot" as 'plt)   ; just like `import matplotlib.pyplot as plt`!
```

Run the multi-panel Matplotlib-style gallery demo:
```bash
./litorch examples/gui-plotting/plot_gallery_demo.scm
```

---

## Side-by-Side: Matplotlib (Python) vs. LiTorch (`packages/plot`)

| Python (`import matplotlib.pyplot as plt`) | LiTorch (`(import "plot" as 'plt)`) |
| :--- | :--- |
| `plt.figure(figsize=(8, 5))` | `(plt.figure 'figsize '(8 5))` |
| `fig, axes = plt.subplots(2, 2, figsize=(10, 7))` | `(define fa (plt.subplots 2 2 'figsize '(10 7)))` |
| `plt.subplot(2, 2, 1)` | `(plt.subplot 2 2 1)` |
| `plt.plot(x, y, "r--", lw=2, label="sin")` | `(plt.plot x y "r--" 'lw 2 'label "sin")` |
| `plt.scatter(x, y, c=z, s=40, cmap="viridis")` | `(plt.scatter x y 'c z 's 40 'cmap 'viridis)` |
| `plt.bar(names, vals, color="tab:blue")` | `(plt.bar names vals 'color "tab:blue")` |
| `plt.hist(data, bins=25, density=True, alpha=0.7)` | `(plt.hist data 'bins 25 'density? #t 'alpha 0.7)` |
| `plt.fill_between(x, lo, hi, alpha=0.25)` | `(plt.fill-between x lo hi 'alpha 0.25)` |
| `plt.errorbar(x, y, yerr=err, fmt="o-")` | `(plt.errorbar x y 'yerr err 'fmt "o-")` |
| `plt.imshow(img, cmap="plasma", origin="lower")` | `(plt.imshow img 'cmap 'plasma 'origin 'lower)` |
| `plt.contourf(x, y, Z, levels=12, cmap="coolwarm")` | `(plt.contourf x y Z 'levels 12 'cmap 'coolwarm)` |
| `plt.quiver(X, Y, U, V)` | `(plt.quiver X Y U V)` |
| `ax.plot_surface(X, Y, Z, cmap="viridis")` | `(plt.plot-surface X Y Z 'cmap 'viridis)` |
| `plt.semilogy(x, loss)` / `plt.yscale("log")` | `(plt.semilogy x loss)` / `(plt.yscale 'log)` |
| `plt.title("...")`, `plt.xlabel("...")`, `plt.legend()` | `(plt.title "...")`, `(plt.xlabel "...")`, `(plt.legend)` |
| `plt.colorbar(label="Temp")` | `(plt.colorbar 'label "Temp")` |
| `plt.style.use("dark_background")` | `(plt.use-style 'dark)` (also `'default`, `'seaborn`, `'ggplot`, `'classic`) |
| `plt.savefig("out.png")` / `plt.savefig("out.svg")` | `(plt.savefig "out.png")` / `(plt.savefig "out.svg")` |
| `plt.show()` | `(plt.show)` (non-blocking in REPL; pass `'block? #t` in scripts) |

---

## Complete Feature Reference

- **1D & Statistical Plots**: `plot`, `semilogy`, `semilogx`, `loglog`, `scatter`, `bar`, `barh`, `hist`, `fill-between`, `errorbar`, `stem`, `step`, `boxplot`, `pie`.
- **2D Field, Matrix & Vector Plots**: `imshow`, `heatmap` (with auto-contrasting cell annotations `'annot? #t`), `contour` (Marching Squares), `contourf` (filled contour bands), `quiver`.
- **3D Projection Plots**: `plot-surface` (Painter's Z-sorted shaded quads), `plot-wireframe`, `scatter3d` (configurable `'elev` and `'azim`).
- **Format Strings & Colors**: Full support for `"r--"`, `"bo-"`, `"g:^"`, `"k-."`, `"c*"`, Tableau-10 default color cycle, named colors (`"tab:blue"`, `"orange"`, `"crimson"`, ...), hex `"#rrggbb"`, and `'alpha` transparency.
- **Colormaps**: `'viridis`, `'plasma`, `'inferno`, `'magma`, `'coolwarm`, `'rdbu`, `'hot`, `'gray`, `'jet`.
- **Themes (`use-style`)**: `'default`, `'seaborn`, `'ggplot`, `'dark` (`'dark_background`), `'classic`.
- **Annotations & Framing**: `axvline`, `axhline`, `axvspan`, `axhspan`, `text`, `annotate` (with pointer), `title`, `suptitle`, `xlabel`, `ylabel`, `xlim`, `ylim`, `xscale`/`yscale` (`'linear`/`'log`), `xticks`/`yticks`, `grid`, `legend`, `colorbar`.

---

## Optional Qt 6 Interactivity (Controls Panel, Sliders, Buttons & `plt.interact`)

Pure-SVG export (`plt.savefig "out.svg"`, `plt.to-svg`) stays 100% Qt-free. When displaying figures in Qt 6 (`plt.show` / `fig.show`), you get optional built-in and custom interactive controls:

### 1. Built-In View, Scale & Color Inspector

Pass `'controls? #t` to open the side inspector immediately (or click the **Controls** button in any figure toolbar at any time):

```scheme
(plt.show 'controls? #t)              ; non-blocking in Live REPL!
(plt.show 'controls? #t 'block? #t)   ; standalone script
```

- **Direct Canvas Mouse Controls** (`'interactive? #t`, default):
  - **2D plots**: **scroll mouse wheel** to zoom smoothly in/out anchored at the cursor, left-drag to **pan**, and hover for live `(x, y)` coordinate readout in the status bar.
  - **3D plots**: left-drag anywhere on the 3D panel to **rotate** elevation & azimuth smoothly in real time.
- **View & Style Inspector Panel**:
  - **Axes selector** (for multi-panel figures — target a single subplot or `All Subplots`).
  - **Theme dropdown** (`default`, `seaborn`, `ggplot`, `dark`, `classic`).
  - **Colormap dropdown** (`viridis`, `plasma`, `inferno`, `magma`, `coolwarm`, `rdbu`, `hot`, `gray`, `jet`) — dynamically recolors `imshow`, `heatmap`, `contourf`, `contour`, colormapped `scatter`, `plot-surface`, and colorbars.
  - **Primary Color** quick swatches + native Qt **Color Picker** dialog (`Pick...`).
  - **Log X / Log Y** scale checkboxes, **Grid** & **Legend** checkboxes.
  - **2D Zoom slider** (`0.25x`–`4.0x`) + `+`/`-`/pan (`<-`, `->`, `^`, `v`) & **Reset View** buttons.
  - **3D Camera sliders** (`Elev -85°..85°`, `Azim -180°..180°`).

### 2. Live REPL View / Color Mutations

While a figure window is open, call any mutation helper from the REPL to update and redraw live:

```scheme
(plt.set-cmap! 'inferno)
(plt.set-color! "#ff7f0e")
(plt.zoom! 2.0)
(plt.pan! 0.15 0.0)
(plt.set-view! 35 -30)   ; 3D elev & azim
(plt.reset-view!)
```

### 3. Custom Sliders, Buttons, Checkboxes, Dropdowns & `plt.interact`

Attach custom Qt controls to any `Figure` (`add-slider!`, `add-button!`, `add-checkbox!`, `add-dropdown!`) — works both before `(fig 'show)` and live while the window is open:

```scheme
(fig 'add-slider!   "Frequency" 0.5 6.0 2.0 (lambda (v) (setq freq v) (replot!)))
(fig 'add-checkbox! "Show Envelope" #t      (lambda (b) (setq env? b) (replot!)))
(fig 'add-dropdown! "Wave:" '("Sin" "Chirp") 0 (lambda (i txt) (setq mode txt) (replot!)))
(fig 'add-button!   "Reset Phase"           (lambda () (setq phase 0.0) (replot!)))
(fig 'show 'controls? #t)
```

Or build an interactive parameter explorer in a single call with **`plt.interact`** (like `ipywidgets.interact`):

```scheme
(import "plot" as 'plt)
(plt.interact
  (lambda (ax vals)
    (let* ((f  (dict-ref vals 'freq))
           (d  (dict-ref vals 'damp))
           (x  (tensor-linspace 0.0 10.0 160)))
      (ax 'plot x (* (exp (* (- d) x)) (sin (* f x))) 'lw 2.4)
      (ax 'set-title! (format "f=~a, damp=~a" f d))))
  (list (list 'freq 'slider 0.5 6.0 2.2 "Frequency")
        (list 'damp 'slider 0.0 0.8 0.2 "Damping")
        (list 'grid 'check  #t "Grid"))
  'title "Interactive Damped Wave"
  'block? #t)
```

Run the interactive 2D + 3D studio demo:
```bash
./litorch examples/gui-plotting/plot_interactive_demo.scm
```

---

## Automated Tests

```bash
QT_QPA_PLATFORM=offscreen ./litorch tests/test_plot.scm
```
