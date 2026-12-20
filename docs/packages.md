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

User packages install into **`~/.litorch/packages/`** (overridable via `$LITORCH_PACKAGES` or `'dest`), with metadata recorded in `~/.litorch/installed.scm`. Installed packages are immediately importable via `(import "<name>" as 'alias)`.

### Inside LiTorch (REPL or Scripts)
```scheme
;; Install from registry (including built-in & optional native SDK packages!)
(install-package "nnlib")
(install-package "vecmath")
(install-package "cgal")                              ; runs native SDK setup if not yet built

;; Install from GitHub, Git URL, tarball/zip, single .scm file, or local directory:
(install-package "gh:owner/repo")                     ; GitHub shorthand
(install-package "gh:owner/repo@v1.0")                ; pinned tag or branch
(install-package "https://github.com/user/pkg.git")
(install-package "https://example.com/pkg.tar.gz")
(install-package "./my-local-pkg" 'editable? #t)      ; editable symlink install (dev mode)
(install-package "vecmath" 'upgrade? #t)              ; reinstall / upgrade

;; Inspect, search, scaffold, and uninstall:
(list-packages)
(search-packages "vision")
(package-info "nnlib")
(create-package! "my-new-pkg")                        ; scaffold package.scm + init.scm
(uninstall-package "vecmath")
```

### Standalone `lipip` CLI (Like Python's `pip`)
```bash
./lipip list                                          # list installed & built-in packages
./lipip search vector                                 # search package registry
./lipip show nnlib                                    # show package metadata & entry file
./lipip install vecmath                               # install from registry
./lipip install gh:owner/repo@v1.0                    # install from GitHub
./lipip install -e ./my-local-pkg                     # editable dev install (symlink)
./lipip install --upgrade vecmath                     # upgrade / reinstall
./lipip uninstall vecmath                             # remove user-installed package
./lipip init my-pkg                                   # scaffold a new package directory
```

### Package Search Order (`resolve-package-path`)
1. Current working directory (`.`)
2. Directory of the file currently being loaded
3. Project-local `.litorch/packages/` (if present)
4. User package directory `*package-dir*` (`~/.litorch/packages/` or `$LITORCH_PACKAGES`)
5. `*load-path*` (`lib/`, `lib/nnlib/`, `$LITORCH_PATH`, etc.)
6. Bundled repository packages (`packages/` / `<litorch-root>/packages/`)

---

## 4. Core Libraries (`lib/`) vs. Bundled Packages (`packages/`)

LiTorch separates its **core runtime libraries** (kept lean in `lib/`) from **optional domain packages** (organized as self-contained packages with `package.scm` manifests in `packages/` and listed in `packages/registry.scm`):

- **Core Libraries (`lib/`)**: `prelude`, `docs`, `compiler`, `pretty`, `infix`, `match`, `pkg`, `nnlib`, `data`, `audio`, `image`, `video`, `openvino`, `profile`, `remote`.
- **Bundled Packages (`packages/`)**:
  - **Applied Math & Optimization**: `nummath` (including `nummath.optim` for CG/BFGS/L-BFGS/Newton-CG)
  - **GUI, IDE, 3D & Games**: `gui`, `gl3d`, `opencsg`, `cgal`, `raylib`, `ide`
  - **Music & Synthesizers**: `music`, `analog_synth`, `modular`, `eurorack_gui`, `neural_synth`, `jazz_composer`, `jazz_chords`
  - **Robotics, Control & Search**: `mujoco`, `control`, `faiss`
  - **Symbolic, PPL, SMT, GOFAI & Lean**: `sym`, `prob`, `z3`, `gofai`, `lean`, `proof_world_model`
  - **Homoiconic DL Compiler & AD**: `dl_opt`, `shape_verify`, `ad_compile`
  - **Code Synthesis, Translators & Tracing**: `dwim`, `translate`, `py_compat`, `trace`, `vecmath`

Every bundled package is immediately importable (`(import "gui")`, `(import "sym" as 'sym)`) and also installable/manageable with `(install-package "<name>")` or `./lipip install <name>`.

<!-- doc-nav -->
---

← Previous: [Object / Class System](oop.md) · [Documentation Index](README.md) · Next: [Compilers & Performance](compiler.md) →
