# `vecmath` — 2D/3D Vector & Geometry Math (Example Package)

`packages/vecmath` ([init.scm](init.scm)) is a minimal reference example of a clean, unprefixed LiTorch package with an explicit `(export ...)` list and isolated module namespace.

## Quick Start

```scheme
(import "vecmath" as 'vm)

(vm.dot '(1 2 3) '(4 5 6))       ; => 32
(vm.norm '(3 4))                 ; => 5.0
(vm.normalize '(3 4 0))          ; => (0.6 0.8 0.0)
(vm.cross '(1 0 0) '(0 1 0))     ; => (0 0 1)
(vm.lerp '(0 0) '(10 20) 0.25)   ; => (2.5 5.0)

(define p (vm.Vec3 3 4 0))
(p.length)                       ; => 5.0
((p.add (vm.Vec3 1 2 3)).to-list) ; => (4.0 6.0 3.0)
```

## Exported API

| Symbol | Description |
| :--- | :--- |
| `dot` | `(dot a b)` — Euclidean dot product of numeric lists `a` and `b`. |
| `norm` | `(norm v)` — Euclidean $L_2$ norm of numeric list `v`. |
| `normalize` | `(normalize v)` — Unit vector in the direction of `v`. |
| `cross` | `(cross a b)` — 3D cross product of 3-element lists `a` and `b`. |
| `lerp` | `(lerp a b t)` — Linear interpolation between lists `a` and `b` at parameter `t`. |
| `scaled-norm` | `(scaled-norm v)` — Returns `(* scale (norm v))` (demonstrates mutable module variable `scale`). |
| `Vec3` | 3D vector class `(Vec3 x y z)` with methods `length`, `add`, and `to-list`. |
| `pi`, `scale` | Module constants/variables (`pi = 3.141592653589793`, `scale = 1.0`). |

---

← Back to [Package Catalog](../../docs/package_catalog.md) · [Module & Package System (`docs/packages.md`)](../../docs/packages.md)
