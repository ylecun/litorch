# Symbolic Codegen & Z3 SMT (`packages/sym`, `packages/z3`)

This chapter documents the two bundled symbolic algebra and SMT verification packages in `packages/` (immediately importable via `(import "<name>")` and manageable via `./lipip`).

*(For standard library pattern matching, `PrefetchDataLoader`, AMP, OpenMP, and profiling in `lib/`, see [Pattern Matching & Deep Learning Systems](systems.md). For sibling-repo packages previously grouped here, see [`packages/prob`](https://github.com/ylecun/litorch-math/blob/main/packages/prob/README.md) in `litorch-math` (`./lipip install prob`) and [`packages/control`](https://github.com/ylecun/litorch-sim/blob/main/packages/control/README.md) in `litorch-sim` (`./lipip install control`).)*

---

## 1. Symbolic Algebra → Auto-Compiled C++17 Native & Autograd Kernels (`packages/sym`)

Because LiTorch code *is* Lisp AST data, `packages/sym` performs algebraic simplification, symbolic calculus (`sym-diff`, `sym-grad`, `sym-jacobian`, `sym-hessian`, `sym-taylor`, `sym->latex`), and JIT-compiles expressions directly into fused C++17 native & PyTorch autograd kernels:

```scheme
(import "sym")

(sym-diff '(exp (- (expt x 2))) 'x)             ; symbolic derivative
(sym-hessian '(+ (* 3 (expt x 2)) (* 2 x y)) '(x y))
(sym->latex '(/ x (+ y 1)))                     ; "\\frac{x}{(y + 1)}"

;; Compile symbolic expression -> fused OpenMP C++17 Tensor kernel
(sym->native-tensor 'fast-swish '(* x (sigmoid (* b x))) '(x b))

;; Symbolically derive analytical partial derivatives AND compile a fused C++17 PyTorch autograd kernel!
(sym->native-autograd 'fused-gelu-like '(* x (sigmoid (* 1.702 x))) '(x))
```

Test: `./litorch tests/test_sym.scm`

---

## 2. Microsoft Z3 SMT Solver Bridge (`packages/z3`)

`packages/z3` ([packages/z3/init.scm](../packages/z3/init.scm)) is a **zero-compilation dynamic C FFI bridge** (`ffi-open` / `ffi-fn` over `libffi`) to **Microsoft's Z3 Satisfiability Modulo Theories (SMT) solver**.

Because Z3's standard input language (**SMT-LIB2**) is itself a Lisp S-expression dialect, LiTorch expressions translate directly into Z3 constraints with no C++ wrapper compilation and no syntax friction. You can construct formulas programmatically with ordinary Scheme lists, quasiquotes, and macros, pass them straight to Z3, and get native Scheme values (`#t`, `#f`, integers, floats, and `dict` models) back.

### 2.1 Setup & Loading

Install the prebuilt Z3 shared library locally into `.opt/z3` (no sudo required), or use a system/Homebrew installation:

```bash
# Self-contained local install into .opt/z3/z3/lib/libz3.{so,dylib}
bash scripts/setup_z3.sh

# Or via lipip
./lipip install z3
```

At import time, `packages/z3` automatically searches `.opt/z3/z3/lib/libz3.so` (or `.dylib`), Homebrew `/opt/homebrew/lib`, `/usr/local/lib`, and standard system library paths:

```scheme
(import "z3")
(println (z3-version))   ; prints loaded libz3 version string
```

---

### 2.2 Theories, Sorts & S-Expression Syntax

Z3 goes far beyond propositional SAT: it decides formulas combining multiple mathematical theories simultaneously.

| Sort / Theory | Declaration | Representative Operators |
| :--- | :--- | :--- |
| **Booleans** | `(s.bool 'p)` or `'Bool` | `and`, `or`, `not`, `=>` (or `implies`), `xor`, `=`, `distinct` (or `!=`), `ite` |
| **Integers (LIA / NIA)** | `(s.int 'x)` or `'Int` | `+`, `-`, `*`, `div`, `mod`, `abs`, `<`, `<=`, `>`, `>=`, `=`, `distinct` |
| **Reals (LRA / NRA)** | `(s.real 'r)` or `'Real` | `+`, `-`, `*`, `/`, `<`, `<=`, `>`, `>=`, `=`, `to_real`, `to_int` |
| **Bit-Vectors (QF_BV)** | `(s.bv 'w 32)` or `'(_ BitVec 32)` | `bvadd`, `bvsub`, `bvmul`, `bvudiv`, `bvand`, `bvor`, `bvxor`, `bvnot`, `bvshl`, `bvlshr`, `bvashr`, `bvult`, `bvuge`, `bvslt`, `bvsge`, `concat`, `extract` |
| **Arrays, Uninterpreted Functions, Quantifiers & Optimization** | `(s.declare ...)` / `(s.eval-smt2 ...)` | `(Array Int Int)`, `select`, `store`, `declare-fun`, `forall`, `exists`, `maximize`, `minimize` |

**Automatic LiTorch ↔ SMT-LIB2 conversions:**
- **Formatting inputs:** Scheme `#t`/`#f` map to `true`/`false`; negative numbers like `-5` format as `(- 5)`; convenience aliases `!=` and `implies` map to `distinct` and `=>`; raw SMT-LIB2 strings pass through verbatim.
- **Parsing models:** Z3 model values are parsed automatically back into Scheme booleans (`#t`/`#f`), signed integers (`(- 7)` → `-7`), floats from exact rationals (`(/ 3 2)` → `1.5`, `(- (/ 5 2))` → `-2.5`), and parsed bit-vector values (falling back to the raw string for complex symbolic terms).

---

### 2.3 API Reference

#### High-Level Functional Helpers
| Function | Description |
| :--- | :--- |
| `(z3-version)` | Returns the loaded `libz3` shared library version string. |
| `(z3-solve constraints vars)` | One-shot solver over `vars` (`'((x Int) (y Real) ...)`). Returns a satisfying model `dict` mapping each variable symbol to its value, or `#f` if UNSAT. Automatically allocates and closes its Z3 context. |
| `(z3-prove formula vars [assumptions])` | Formally proves that `formula` holds for **all** assignments to `vars` (optionally subject to a list of `assumptions`) by checking UNSAT of `(not formula)`. Returns `#t` if valid (**QED**), or a concrete **counterexample model `dict`** disproving the conjecture. |

#### Incremental OOP Solver (`Z3Solver`)
| Method | Description |
| :--- | :--- |
| `(Z3Solver)` | Creates an isolated Z3 config, context, and incremental solver. |
| `(s.declare name sort)` | Declares a symbolic constant with any SMT-LIB2 sort (e.g. `'Int`, `'Real`, `'Bool`, `'(_ BitVec 8)`, `'(Array Int Int)`). |
| `(s.int name)` / `(s.real name)` / `(s.bool name)` / `(s.bv name bits)` | Shorthand variable declarations. |
| `(s.assert! expr)` | Asserts a Scheme S-expression constraint (or raw SMT-LIB2 string). Returns `self`. |
| `(s.push!)` / `(s.pop! [n=1])` | Pushes or pops incremental backtracking scopes without losing prior learned clauses or declarations. Returns `self`. |
| `(s.reset!)` | Clears all assertions in the solver. Returns `self`. |
| `(s.check)` | Runs SMT solving and returns `'sat`, `'unsat`, or `'unknown`. |
| `(s.model)` | Extracts a Scheme `dict` of variable assignments after `'sat` (or `#f` if unavailable). |
| `(s.model-string)` | Returns Z3's raw formatted SMT-LIB2 model string. |
| `(s.eval-smt2 script-str)` | Evaluates an arbitrary raw SMT-LIB2 script directly in this Z3 context (unlocking `declare-fun`, `forall`/`exists`, `maximize`/`minimize`, `get-unsat-core`, etc.) and returns Z3's output string. |
| `(s.close!)` | Explicitly frees the underlying Z3 solver, context, and config pointers. |

---

### 2.4 What `packages/z3` Can Do (Worked Examples)

#### 1. Incremental Constraint Solving, Backtracking & Solution Enumeration
Use `push!` / `pop!` to test hypothetical constraints without rebuilding the solver, or add blocking clauses in a loop to enumerate every valid solution:

```scheme
(import "z3")

;; Incremental linear integer arithmetic with push!/pop!
(define s (Z3Solver))
(s.int 'x)
(s.int 'y)
(s.assert! '(= (+ (* 2 x) y) 10))
(s.assert! '(and (> x 2) (> y 0)))

(s.check)               ; => 'sat
(s.model)               ; => #dict((x . 3) (y . 4))

;; Explore a temporary hypothesis, observe UNSAT, then backtrack cleanly
(s.push!)
(s.assert! '(> x 10))
(s.check)               ; => 'unsat
(s.pop!)
(s.check)               ; => 'sat
(s.close!)

;; Enumerate ALL positive integer solutions to a + b = 4 using blocking clauses
(define e (Z3Solver))
(e.int 'a) (e.int 'b)
(e.assert! '(and (>= a 1) (>= b 1) (= (+ a b) 4)))
(let loop ((sols '()))
  (if (eq? (e.check) 'sat)
      (let* ((m  (e.model))
             (av (dict-ref m 'a))
             (bv (dict-ref m 'b)))
        (e.assert! (list 'not (list 'and (list '= 'a av) (list '= 'b bv))))
        (loop (cons (list av bv) sols)))
      (println "All solutions:" (reverse sols))))
;; => All solutions: ((3 1) (1 3) (2 2))
(e.close!)
```

#### 2. Formal Theorem Proving & Automatic Counterexamples (`z3-prove`)
`z3-prove` negates your claim and asks Z3 for a counterexample. If none exists (`unsat`), the theorem holds universally (`#t`); otherwise Z3 hands you a concrete failing input:

```scheme
(import "z3")

;; Propositional logic: De Morgan's Law
(z3-prove '(= (not (and p q)) (or (not p) (not q)))
          '((p Bool) (q Bool)))
;; => #t (QED)

;; Nonlinear real algebra: x^2 + y^2 >= 2xy for all Reals
(z3-prove '(>= (+ (* x x) (* y y)) (* 2 x y))
          '((x Real) (y Real)))
;; => #t (QED)

;; Conditional proof with explicit assumptions: a > 0, x >= 0, b > 0 => a*x + b > 0
(z3-prove '(> (+ (* a x) b) 0)
          '((a Real) (x Real) (b Real))
          '((> a 0) (>= x 0) (> b 0)))
;; => #t (QED)

;; False conjecture: is x^2 > x for all integers?
(z3-prove '(> (* x x) x) '((x Int)))
;; => #dict((x . 0))   (concrete counterexample!)
```

#### 3. Exact Real Systems & Combinatorial Constraint Solving (N-Queens)
`z3-solve` solves exact rational/real linear systems and declarative combinatorial puzzles in a few lines:

```scheme
(import "z3")

;; Exact real linear system
(z3-solve '((= (+ x y) 7.5) (= (- x y) 2.5))
          '((x Real) (y Real)))
;; => #dict((x . 5.0) (y . 2.5))

;; 4-Queens via all-different (`distinct`) constraints on columns & diagonals
(z3-solve
  '((and (>= q0 0) (< q0 4)) (and (>= q1 0) (< q1 4))
    (and (>= q2 0) (< q2 4)) (and (>= q3 0) (< q3 4))
    (distinct q0 q1 q2 q3)
    (distinct (+ q0 0) (+ q1 1) (+ q2 2) (+ q3 3))
    (distinct (- q0 0) (- q1 1) (- q2 2) (- q3 3)))
  '((q0 Int) (q1 Int) (q2 Int) (q3 Int)))
;; => #dict((q0 . 1) (q1 . 3) (q2 . 0) (q3 . 2))
```

#### 4. Fixed-Width Bit-Vector Verification & Overflow Bug Detection
Bit-vectors model exact machine-word arithmetic (wrap-around overflow, bitwise masking, shifts), making Z3 ideal for verifying low-level algorithms and catching subtle integer-overflow bugs:

```scheme
(import "z3")

;; Prove 32-bit XOR identity: (x ^ y) ^ y == x for ALL 2^64 input pairs
(z3-prove '(= (bvxor (bvxor x y) y) x)
          '((x (_ BitVec 32)) (y (_ BitVec 32))))
;; => #t (QED)

;; Bug hunt: does unsigned 8-bit addition always satisfy (x + y) >= x?
(z3-prove '(bvuge (bvadd x y) x)
          '((x (_ BitVec 8)) (y (_ BitVec 8))))
;; => #dict((x . 1) (y . 255))   (1 + 255 wraps around to 0 < 1!)
```

#### 5. Full SMT-LIB2 Power via `eval-smt2` (Optimization & Quantified Logic)
For advanced Z3 features — such as **exact integer/real optimization** (`maximize` / `minimize`, Z3's `Opt` engine), **uninterpreted functions**, **quantifiers** (`forall` / `exists`), or **arrays** — call `(s.eval-smt2 script-str)` directly:

```scheme
(import "z3")

;; (a) Exact Integer Linear Optimization via Z3's built-in Optimize engine
(define opt (Z3Solver))
(println
  (opt.eval-smt2 "
    (declare-const x Int)
    (declare-const y Int)
    (assert (>= x 0)) (assert (>= y 0))
    (assert (<= (+ (* 2 x) y) 10))
    (assert (<= (+ x (* 3 y)) 12))
    (maximize (+ (* 3 x) (* 2 y)))
    (check-sat)
    (get-objectives)
    (get-model)"))
;; => sat, objective = 16 at (x = 4, y = 2)
(opt.close!)

;; (b) Quantified theorem over an uninterpreted involution f(f(x)) = x => f(f(f(a))) = f(a)
(define uf (Z3Solver))
(println
  (uf.eval-smt2 "
    (declare-fun f (Int) Int)
    (assert (forall ((x Int)) (= (f (f x)) x)))
    (declare-const a Int)
    (assert (not (= (f (f (f a))) (f a))))
    (check-sat)"))
;; => unsat  (theorem holds for every possible function f!)
(uf.close!)
```

#### 6. Integration in LiTorch: Static Tensor Shape Verification & Neuro-Symbolic Workflows
`packages/z3` is not just a standalone math solver — it is a core building block of LiTorch's homoiconic deep learning stack:
- **Static Tensor Shape Verification (`packages/shape_verify`):** translates neural network architectures (`Conv2d`, `Linear`, `MaxPool2d`, `Reshape`, residual connections) into integer arithmetic constraints over symbolic batch/spatial dimensions `(B, C, H, W)` and calls `packages/z3` to either **prove** that no shape mismatch can ever occur for any valid input size (`verify-model-shapes`), synthesize an exact **counterexample shape** that triggers a crash, or **solve backwards** for valid input dimensions (`solve-valid-input-shape`). See [Homoiconic Deep Learning Compiler Suite](dl_compiler.md).
- **Verified Symbolic Codegen (`packages/sym` + `packages/z3`):** prove algebraic equivalence or safety bounds (`z3-prove`) on S-expression formulas before JIT-compiling them into fused C++17 autograd kernels (`sym->native-autograd`).

---

### 2.5 Resource Management & Automated Tests

`z3-solve` and `z3-prove` automatically clean up their Z3 context on return. When using `Z3Solver` directly in long-running loops or searches, call `(s.close!)` when finished to release the native Z3 context immediately.

Run the automated test suite:

```bash
./litorch tests/test_z3.scm
```

<!-- doc-nav -->
---

← Previous: [Homoiconic DL Compiler](dl_compiler.md) · [Documentation Index](README.md) · Next: [Execution Tracing for CWM](tracing.md) →
