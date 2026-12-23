# Python-Style Module & Package System (`lib/pkg.scm` & `lipip`)

LiTorch provides a first-class, Python-style **module namespace system** and a **`pip`-like package manager**—available both inside LiTorch (`(install-package ...)`) and as a standalone command-line tool (`./lipip`).

---

## 1. Python-Style Namespaced Imports

Every module imported via `(import ... as ...)` or `(import-module ...)` evaluates in an **isolated child environment (`EnvObj`)**—meaning libraries no longer need manual name prefixes like `nn-linear` or `vecmath-dot`, and importing a module never pollutes global scope.

```scheme
;; Python-style aliased import (both quoted `'nn` and unquoted `nn` work!)
(import "nnlib" as 'nn)
(import "optim" as opt)
(import vecmath as vm)         ; symbol package name also works
(import vecmath)               ; bare symbol binds `vecmath` as module

;; Access functions, classes, and constants via dot-notation:
(define y   (nn.linear x w b))                     ; PyTorch functional op (no `nn-` prefix!)
(define act (nn.relu y))
(define net (nn.Sequential (nn.Linear 4 8) (nn.ReLU) (nn.Linear 8 2)))
(define loss (nn.mse-loss (net x) target))

;; Selective & aliased imports (`from-import`):
(from-import "nnlib" Linear ReLU Sequential)
(from-import "nnlib" (Linear as Dense) (linear as f-linear))
(from-import "vecmath" *)                          ; import all public exports

;; Legacy backwards-compatible form (loads once into global scope via `libload`):
(import "nnlib")
```

### Module Introspection, Live State & Hot Reload

```scheme
(module? nn)               ; => #t
(module-name nn)           ; => "nnlib"
(module-file nn)           ; => "/.../lib/nnlib/nnlib.scm"
(module-dir nn)            ; => sorted list of public exported symbols (like Python `dir(nn)`)
(help nn)                  ; list module file, docstring, and exported attributes
(help nn.Linear)           ; inspect a class or function inside a module
:p nn                      ; pretty-print module summary in the REPL

;; Live module variables & hot reloading:
(set! vm.scale 10.0)       ; mutates the live binding inside `vm`
(reload-module! vm)        ; re-evaluates `vm` from disk in place (like `importlib.reload`)
```

---

## 2. Writing a Clean Unprefixed Package

Packages use a Python-like directory layout with an optional S-expression manifest `package.scm` and entry file `init.scm`:

```text
my-pkg/
├── package.scm            ; metadata, entry file, dependencies, optional build command
└── init.scm               ; module entry point (can `(load "helper.scm")` into same namespace!)
```

**`package.scm`**:
```scheme
((name . "vecmath")
 (version . "0.1.0")
 (description . "Clean unprefixed 2D/3D vector math package")
 (entry . "init.scm")
 (dependencies . ()))
```

**`init.scm`**:
```scheme
(define __doc__ "Clean 2D/3D vector math library.")
(define (%sq x) (* x x))                        ; private (leading `%` hidden from `module-dir`)
(define (dot a b) (fold-left + 0 (map * a b)))  ; clean unprefixed name!
(define (norm v) (sqrt (fold-left (lambda (acc x) (+ acc (%sq x))) 0.0 v)))
(export dot norm)                               ; optional explicit export list (`__all__`)
```

Nested `(load "subfile.scm")` calls inside a package automatically evaluate into that package's isolated module environment rather than leaking into global scope. When `(export ...)` is omitted, `module-exports`, `module-dir`, `(help mod)`, and `:p mod` automatically treat all top-level bindings as public **except** names starting with `%` (the Lisp convention for private/internal helpers, analogous to Python's `_helper`) or `__` (module metadata like `__doc__` and `__exports__`). Those private bindings remain ordinary symbols accessible directly when debugging. See [packages/vecmath/](../packages/vecmath/) for a complete working example.

---

## 3. Installing & Managing Packages (Inside LiTorch & via `./lipip`)

By default, `lipip` / `(install-package ...)` installs packages into a visible, gitignored **`local/`** directory at the LiTorch root (mirroring the core repository layout, similar to Lush's `local/` convention):

```text
local/
├── packages/<pkg>/          # installed package code (+ compiled .so if native)
├── examples/<pkg>/          # runnable demos: ./litorch local/examples/<pkg>/<demo>.scm
├── examples/assets/         # shared demo assets (sprites, etc.) when needed by demos
├── docs/                    # installed package documentation (.md)
└── installed.scm            # S-expression database of locally-installed packages
```

If LiTorch is installed in a read-only system path (e.g. `/usr/...`), or if you pass `--user` (or set `$LITORCH_HOME` / `$LITORCH_PACKAGES` / `--target`), packages install into **`~/.litorch/`** instead. Installed packages are immediately importable via `(import "<name>" as 'alias)`.

### Inside LiTorch (REPL or Scripts)
```scheme
;; Install from registry (including sibling-repo packages, their examples & docs!)
(install-package "nnlib")
(install-package "llm")                               ; installs local/packages/llm + local/examples/llm/ + local/docs/llm.md
(install-package "vecmath")
(install-package "cgal")                              ; runs native SDK setup if not yet built

;; Install from GitHub, Git URL, tarball/zip, single .scm file, or local directory:
(install-package "gh:owner/repo")                     ; GitHub shorthand
(install-package "gh:owner/repo@v1.0")                ; pinned tag or branch
(install-package "https://github.com/user/pkg.git")
(install-package "https://example.com/pkg.tar.gz")
(install-package "./my-local-pkg" 'editable? #t)      ; editable symlink install (dev mode)
(install-package "vecmath" 'upgrade? #t)              ; reinstall / upgrade

;; Inspect, find examples, search, scaffold, and uninstall:
(list-packages)
(package-examples)                                    ; list all locally-installed demos
(package-examples "llm")                              ; list demos for a specific package
(search-packages "vision")
(package-info "llm")                                  ; shows location, examples, docs & system deps
(create-package! "my-new-pkg")                        ; scaffold package.scm + init.scm
(uninstall-package "llm")                             ; removes package, examples & unshared docs
```

### Standalone `lipip` CLI (Like Python's `pip`)
```bash
./lipip list                                          # list locally-installed, bundled & remote packages
./lipip search vector                                 # search package registry
./lipip show llm                                      # show package metadata, examples, docs & entry file
./lipip examples                                      # list all runnable demos in local/examples/
./lipip examples llm                                  # list runnable demos for a specific package
./lipip install llm                                   # install into local/ (packages + examples + docs)
./lipip install llm --user                            # install into user-global ~/.litorch/ instead
./lipip install gh:owner/repo@v1.0                    # install from GitHub
./lipip install -e ./my-local-pkg                     # editable dev install (symlink)
./lipip install --upgrade llm                         # upgrade / reinstall
./lipip uninstall llm                                 # remove package + its local/examples/llm/
./lipip init my-pkg                                   # scaffold a new package directory
```

### Package Search Order (`resolve-package-path`)
1. Current working directory (`.`)
2. Directory of the file currently being loaded
3. `$LITORCH_PACKAGE_PATH` directories
4. Local install directory (`local/packages/` and `<litorch-root>/local/packages/`)
5. Project-local `.litorch/packages/` (if present)
6. Active `*package-dir*` (`$LITORCH_PACKAGES` if set)
7. User-global `~/.litorch/packages/` (if present, e.g. from `--user`)
8. Bundled repository packages (`packages/` / `<litorch-root>/packages/`)
9. `*load-path*` (`lib/`, `lib/nnlib/`, `$LITORCH_PATH`, etc.)

---

## 4. Core Libraries (`lib/`), Core Packages (`packages/`) & Official Sibling Repositories

LiTorch keeps the **core runtime, PyTorch/autograd stack, Qt 6 GUI/plotting/IDE, and homoiconic compiler** inside `ylecun/litorch`, while specialized domain ecosystems live in 5 official `lipip`-managed sibling repositories (indexed in `packages/registry.scm`):

- **Core Libraries (`lib/`)**: `prelude`, `docs`, `compiler`, `pretty`, `infix`, `match`, `pkg`, `nnlib`, `data`, `audio`, `image`, `video`, `openvino`, `profile`, `remote`.
- **Core Bundled Packages (`packages/`, 18 packages)**:
  - **GUI, Plotting, IDE & Cluster UI**: `gui`, `plot`, `ide`, `remote_session`
  - **Homoiconic DL Compiler & Symbolic/SMT**: `sym`, `z3`, `dl_opt`, `shape_verify`, `ad_compile`
  - **Deep Learning Architectures**: `jepa`, `diffusion`, `fixedpoint`
  - **Translators, Synthesis, Tracing & OS**: `translate`, `py_compat`, `trace`, `dwim`, `os`, `vecmath`
- **Official Sibling Repositories (29 packages, installable via `./lipip install <pkg>` or `./lipip install gh:ylecun/<repo>`)**:
  - [`ylecun/litorch-cad`](https://github.com/ylecun/litorch-cad) — `gl3d`, `opencsg`, `cgal`
  - [`ylecun/litorch-music`](https://github.com/ylecun/litorch-music) — `music`, `midi_tracker`, `analog_synth`, `modular`, `eurorack_gui`, `neural_synth`, `jazz_composer`, `jazz_chords`
  - [`ylecun/litorch-sim`](https://github.com/ylecun/litorch-sim) — `mujoco`, `raylib`, `control`, `rl`
  - [`ylecun/litorch-math`](https://github.com/ylecun/litorch-math) — `nummath`, `optim`, `pde`, `sat`, `combopt`, `graph`, `nevergrad`, `symreg`, `prob`, `gofai`, `lean`, `proof_world_model`, `faiss`
  - [`ylecun/litorch-modelzoo`](https://github.com/ylecun/litorch-modelzoo) — `llm`

Core bundled packages are immediately importable (`(import "gui")`, `(import "plot" as 'plt)`, `(import "sym" as 'sym)`). Sibling-repo packages are installed explicitly via `lipip` (`./lipip install nummath`, `./lipip install gl3d --sys-deps`, or `./lipip install gh:ylecun/litorch-music`).

---

## Multi-Package Git Repositories & Out-of-Tree Native Extensions

`lipip` supports installing both individual subpackages and whole multi-package sibling repositories from Git or archives:

### 1. Installing Subdirectories (`#subdir`) & Multi-Package Bundles

```bash
# Install any official sibling package by name (resolved via packages/registry.scm)
./lipip install nummath
./lipip install gui --sys-deps

# Install a single package directly from a Git subdirectory
./lipip install gh:ylecun/litorch-math#packages/nummath
./lipip install gh:ylecun/litorch-math@main#packages/nummath

# Install all subpackages declared in a bundle repo's root `package.scm`
./lipip install gh:ylecun/litorch-math
```

A multi-package bundle repository simply places a root `package.scm` declaring `(packages . (...))`:

```scheme
((name . "litorch-math")
 (version . "1.0.0")
 (description . "Applied math, PDE, SAT, and combinatorial optimization bundle")
 (packages . ("packages/nummath" "packages/pde" "packages/sat" "packages/combopt")))
```

Registry entries in `packages/registry.scm` point directly to subpackages in external Git repositories:

```scheme
((name . "nummath")
 (version . "1.0.0")
 (kind . git)
 (url . "https://github.com/ylecun/litorch-math.git")
 (ref . "main")
 (subdir . "packages/nummath")
 (alias . "nm")
 (description . "Applied mathematics & numerical methods"))
```

### 2. Out-of-Tree C++ Native Extension Builds

When a package's `package.scm` specifies a `(build . "...")` command string or `(build . ("bash" "build.sh"))` argv list, `lipip` runs it via `exec-argv` inside the installed package directory with the following environment variables exported automatically:

| Variable | Value |
|---|---|
| `LITORCH_ROOT` | Canonical path to the active LiTorch installation root |
| `LITORCH_SRC_DIR` | `$LITORCH_ROOT/src` (core runtime headers) |
| `LITORCH_INCLUDE_DIR` | `$LITORCH_ROOT/include` (`litorch_ffi.hpp` / `litorch_ffi_core.hpp`) |
| `LITORCH_TORCH_PREFIX` | Active `libtorch` prefix (`(torch-prefix)`) |
| `LITORCH_CXX_STD` | Host binary C++ standard (`c++17` or `c++20`) |
| `LITORCH_CXX11_ABI` | Host binary `_GLIBCXX_USE_CXX11_ABI` (`0` or `1`) |

At runtime, an out-of-tree package locates its own directory and compiled `.so`/`.dylib`/`.dll` cleanly using `(package-dir "my_pkg")`:

```scheme
(ffi-load-extension (%path-join (package-dir "my_ext") "build/libmy_ext.so"))
```

### 3. External System Dependencies (`system-deps`)

Native C/C++ packages declare external OS library prerequisites in `package.scm` and `packages/registry.scm` using `(system-deps . (...))`:

```scheme
((name . "my_audio_ext")
 (version . "0.1.0")
 (entry . "init.scm")
 (build . ("bash" "build.sh"))
 (system-deps . (
   ((name . "ALSA sound headers")
    (os . (linux))
    (pkg-config . "alsa")
    (header . "alsa/asoundlib.h")
    (apt . ("libasound2-dev"))
    (dnf . ("alsa-lib-devel"))
    (pacman . ("alsa-lib"))))))
```

`lipip` probes each dependency using `pkg-config`, standard include directories (`header`), `PATH` (`cmd`), or file paths (`file`), filtered by optional `(os . (linux macos windows))`:

```bash
# Inspect missing system libraries and suggested install commands
./lipip sysdeps gui
./lipip sysdeps cgal --dry-run

# Install missing OS libraries (apt/brew/dnf/pacman/vcpkg/pip) and build the native backend
./lipip install gui --sys-deps           # prompts [y/N] before invoking apt/brew/...
./lipip install music --sys-deps -y      # non-interactive install + out-of-tree build
./lipip install gl3d --no-sys-deps       # bypass system dependency check
```

From Scheme, use `(check-system-deps "gui")`, `(install-system-deps! "gui" 'dry-run? #t)`, or `(install-package "gui" 'sys-deps 'install 'yes? #t)`.

### 4. Official Sibling-Repository Map

For full descriptions, aliases, system dependencies, and install commands for every registered package, see the **[Installable Package Catalog](package_catalog.md)**.

| Repository | Owned Packages | Install Bundle |
|---|---|---|
| [`ylecun/litorch`](https://github.com/ylecun/litorch) (Core) | Runtime VM/GC/FFI/LibTorch (`src/`, `lib/`), `gui`, `plot`, `ide`, `remote_session`, `dl_opt`, `shape_verify`, `ad_compile`, `triton`, `sym`, `z3`, `jepa`, `diffusion`, `fixedpoint`, `translate`, `py_compat`, `trace`, `dwim`, `os`, `vecmath` | *(built-in)* |
| [`ylecun/litorch-cad`](https://github.com/ylecun/litorch-cad) | `gl3d`, `opencsg`, `cgal` | `./lipip install gh:ylecun/litorch-cad --sys-deps` |
| [`ylecun/litorch-music`](https://github.com/ylecun/litorch-music) | `music`, `midi_tracker`, `analog_synth`, `modular`, `eurorack_gui`, `neural_synth`, `jazz_composer`, `jazz_chords` | `./lipip install gh:ylecun/litorch-music --sys-deps` |
| [`ylecun/litorch-sim`](https://github.com/ylecun/litorch-sim) | `mujoco`, `raylib`, `control`, `rl` | `./lipip install gh:ylecun/litorch-sim` |
| [`ylecun/litorch-math`](https://github.com/ylecun/litorch-math) | `nummath`, `optim`, `pde`, `sat`, `combopt`, `graph`, `nevergrad`, `symreg`, `prob`, `gofai`, `lean`, `proof_world_model`, `faiss` | `./lipip install gh:ylecun/litorch-math` |
| [`ylecun/litorch-modelzoo`](https://github.com/ylecun/litorch-modelzoo) | `llm` | `./lipip install gh:ylecun/litorch-modelzoo` |

<!-- doc-nav -->
---

← Previous: [Object / Class System](oop.md) · [Documentation Index](README.md) · Next: [Compilers & Performance](compiler.md) →
