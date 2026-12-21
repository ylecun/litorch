# Language & Standard Library Reference

LiTorch implements a Scheme-family Lisp with strict lexical scoping, first-class closures, proper tail-call optimization (TCO), hygienic-style `quasiquote`, Lisp macros, and structured exception handling.

---

## 1. Lexical Syntax & Reader

| Construct | Syntax Examples | Notes |
|---|---|---|
| Comments | `; line comment`, `#| nested block |#`, `#; (ignored expr)` | Block comments nest arbitrarily |
| Lists & Slices | `(a b c)`, `(a . b)`, `[2:6, :]` | `(...)` for lists & calls; `[...]` for PyTorch/NumPy tensor slicing |
| Curly Infix | `{(a+b)*c}`, `{W @ x + b}` | Reader sugar for `(infix "(a+b)*c")` — expands at compile time |
| Booleans | `#t`, `#f`, `#true`, `#false` | **Only `#f` is falsy**; `0`, `'()`, and `""` are truthy (Scheme semantics) |
| Integers | `42`, `-7`, `0xFF`, `#xFF`, `#b1010` | 64-bit signed immediate (`int64_t`) |
| Floats | `3.14`, `-1e-5`, `+inf.0`, `-inf.0`, `+nan.0` | 64-bit IEEE-754 immediate (`double`) |
| Characters | `#\a`, `#\space`, `#\newline`, `#\tab`, `#\return` | Immediate `char` |
| Strings | `"hello\n\"world\""` | Escapes: `\n`, `\t`, `\r`, `\"`, `\\`, `\0` |
| Symbols | `foo`, `set-field!`, `exact->inexact`, `λ` | Interned globally (`eq?` is O(1) pointer identity) |
| Vectors | `#(1 2 3)` | Mutable contiguous array |
| Quote shorthands | `'x`, `` `x ``, `,x`, `,@xs` | Expands to `quote`, `quasiquote`, `unquote`, `unquote-splicing` |

### Symbol Naming Conventions

LiTorch follows standard Scheme / Common Lisp identifier conventions — and actively enforces `%` and `__` privacy in its module & help systems:

| Pattern | Meaning | Examples |
|---|---|---|
| `%name` | **Private / internal helper** or low-level runtime primitive (Lisp equivalent of Python's `_name`). Automatically hidden from `module-exports`, `module-dir`, `(help mod)`, and `:p mod`, though still callable directly for debugging. | `%hub-find-cached`, `%nn-parse-opts`, `%raw-load`, `%compile-context` |
| `__name__` | **Module metadata / dunder** (also hidden from `module-exports`, `module-dir`, and `(help mod)`). | `__doc__`, `__exports__` |
| `name?` | **Boolean predicate** returning `#t` or `#f`. | `tensor?`, `null?`, `module?`, `torch-loaded?` |
| `name!` | **Mutating / side-effecting** operation (modifies state or a tensor in place). | `set!`, `dict-set!`, `tensor-add!`, `optim-step!` |
| `a->b` | **Type / representation conversion**. | `tensor->list`, `symbol->string`, `string->number` |
| `*name*` | **Dynamic / global configuration variable** ("earmuffs"). | `*load-path*`, `*args*`, `*dwim-model*`, `*native-cache-dir*` |

---

## 2. Data Types

Immediate (zero heap allocation, `(rc-count x) => 0`):
- `null` (`'()`), `void` (`#<void>`), `boolean`, `integer`, `float`, `char`

Heap-allocated (intrusively reference-counted):
- `symbol`, `string`, `pair` (`cons`), `vector`, `dict`, `environment`, `procedure` (closure), `macro`, `primitive` (C++ builtin), `class`, `instance`, `super`, `tensor`, `optimizer`, `pointer`, `ffi-library`, `ffi-function`, `ffi-callback`.

Inspect any value's type with `(type-of x)`.

---

## 3. Scheme Lexical Binding & Special Forms

All procedures capture the **lexical environment** where they were defined, not where they are called.

### Definitions & Mutation
- `(define sym expr)` — binds `sym` in the current lexical frame.
- `(define (f a b) body...)` — function shorthand.
- `(define (f a b . rest) body...)` — dotted rest parameter (remaining args collected as a list).
- `(define (f . args) body...)` — variadic function.
- `(define ((curried a) b) body...)` — curried function shorthand.
- `(set! sym expr)` — mutates the nearest enclosing lexical binding (or `self` field inside a method). Returns `#<void>`. Throws if unbound.
- `(setq sym1 expr1 [sym2 expr2 ...])` — evaluates and assigns one or more pairs sequentially to existing lexical bindings or `self` fields inside methods, returning the **last assigned value**.
- **Global Symbol Protection**: All core syntax keywords (`if`, `lambda`, `let`, `define`, `set!`, `cond`, `begin`, `quote`, ...), C++ builtins (`+`, `car`, `map`, `tensor`, ...), and startup macros (`while`, `for`, `for*`, `repeat`, `import`, `match`, ...) are automatically **protected** against accidental top-level redefinition or mutation (mutable `*earmuff*` dynamic variables like `*load-path*` remain writable, and local lexical shadowing via `let`/`lambda` still works normally):
  - `(define-constant sym expr ["doc"])` — defines `sym` and immediately protects it.
  - `(protect! 'sym ...)` / `(unprotect! 'sym ...)` — protect or explicitly unlock global/module symbols (hardwired syntax keywords cannot be unprotected).
  - `(protected? 'sym)` / `(protected-symbols)` — inspect protection status.

### Functions & Closures
- `(lambda (a b) body...)` / `(λ (a b) body...)`
- `(lambda args body...)` — all arguments bound as a list to `args`.
- `(lambda (a b . rest) body...)` — fixed prefix + rest list.

### Local Binding Forms
- `(let ((x e1) (y e2)) body...)` — evaluates `e1`, `e2` in the **outer** environment, then binds `x`, `y` in a new child frame.
- `(let loop ((i 0) (acc 0)) body...)` — **named `let`**: binds `loop` recursively to `(lambda (i acc) body...)` and immediately invokes it in tail position.
- `(let* ((x e1) (y e2)) body...)` — sequential binding; each initializer sees earlier bindings.
- `(letrec ((even? ...) (odd? ...)) body...)` / `(letrec* ...)` — mutually recursive lexical bindings.

### Control Flow
- `(if test consequent [alternate])` — evaluates `consequent` if `test` is truthy (anything other than `#f`), else `alternate` (or `#<void>`).
- `(cond (test expr...) (test => proc) (else expr...))` — multi-branch conditional; a bare `(test)` returns `test`'s truthy value.
- `(case key ((d1 d2) expr...) (else expr...))` — compares `key` against quoted datums using `equal?`.
- `(and e1 e2 ...)`, `(or e1 e2 ...)` — short-circuiting; final subexpression is in tail position.
- `(when test body...)`, `(unless test body...)` — one-armed multi-expression conditionals.
- `(begin e1 e2 ...)` — sequential evaluation; last expression is in tail position.
- `(do ((var init [step]) ...) (test result...) body...)` — R5RS iteration loop.
- `(for (var start end [step]) body...)` — Lush-style **inclusive** numerical loop (`var` from `start` through `end` by `step`, default `1`; supports positive/negative integer & float steps; returns the last body expression of the final iteration, or `'()` if 0 iterations).
- `(for* (var start end [step]) body...)` — Lush-style **exclusive** numerical loop (stops before `end`).
- `(while cond body...)` — Lush-style loop evaluating `body...` while `cond` is truthy (returns the last body value, or `'()` if 0 iterations).
- `(repeat n body...)` — Lush-style counted loop evaluating `body...` `n` times (returns the last body value, or `'()` if `n <= 0`).

### Quoting, Macros, Infix Math & Exceptions
- `(quote datum)` / `'datum`
- `(quasiquote template)` / `` `template `` — supports nested quasiquotes, `,expr`, `,@list-expr`, and vector templates.
- `(define-macro (name args...) body...)` — receives unevaluated syntax arguments, returns a transformed S-expression which is immediately evaluated in the caller's environment.
- **Infix Mathematical Expressions** ([lib/infix.scm](../lib/infix.scm), loaded automatically):
  - **Curly-brace reader sugar**: `{(a+b)*c}`, `{W @ x + b}`, `{sin(x)**2 + cos(x)**2}`, `{t[1:4, :] * 2 + 1}`, `{t[(t > 0) & (t < 5)]}`, `{x.grad}`
  - **String macro**: `(infix "(a+b)*c")` → expands at compile time to `(* (+ a b) c)`
  - **Unquoted S-expr macro**: `(infix (a + b) * c)` or `(infix learning-rate * grad + bias)` (great for hyphenated Scheme names & nested Lisp calls)
  - **Lisp escapes inside strings / `{...}`**: `$learning-rate` or `$(tensor-sum x)`
  - **Inspection**: `(infix-expand "(a+b)*c")` → `'(* (+ a b) c)`
  - Uses Python/PyTorch precedence (`=`, `or`/`and`/`not`, chained `==`/`!=`/`<`/`<=`/`>`/`>=`, `|`, `^`, `&`, `<<`/`>>`, `+`/`-`, `*`/`/`/`//`/`%`/`@`, unary `+`/`-`/`~`, right-associative `**`, postfix `f(x)` / `t[...]` / `x.m`).
- `(try expr (catch err-sym handler-body...))` — catches any `LispError` or `std::exception` (including PyTorch errors), binding `err-sym` to the error message string.

### Proper Tail-Call Optimization (TCO)
The evaluator uses an explicit trampoline loop in `eval()`. Calls in tail position—the last expression of `lambda`, `define`, `let`, named `let`, `let*`, `letrec`, `begin`, `when`, `unless`, `cond`, `case`, `if` branches, and the final operand of `and`/`or`—reuse the C++ stack frame and immediately drop the previous `EnvObj`, running arbitrarily deep tail recursion in **O(1) stack and O(1) heap memory**.

---

## 4. Standard Library Reference

### Arithmetic & Math
| Procedure | Description |
|---|---|
| `(+ x ...)`, `(* x ...)` | Variadic sum / product (exact `int` if all args are `int`, else `float`) |
| `(- x y ...)`, `(/ x y ...)` | Unary negation/reciprocal or left-associative subtraction/division |
| `(quotient a b)`, `(remainder a b)`, `(modulo a b)` | Integer division, C-style remainder, floored modulo |
| `(abs x)`, `(min x ...)`, `(max x ...)` | Absolute value and variadic extrema |
| `(expt b e)`, `(sqrt x)`, `(exp x)`, `(log x)` | Exponentiation, square root, natural exponential & log |
| `(sin x)`, `(cos x)`, `(tan x)` | Trigonometric functions (radians) |
| `(floor x)`, `(ceiling x)`, `(round x)` | Rounding to integer |
| `(exact->inexact x)`, `(inexact->exact x)` | Convert between `int` and `float` |
| `(= a b ...)`, `(< ...)`, `(> ...)`, `(<= ...)`, `(>= ...)` | Variadic chained numeric comparisons |
| `(zero? x)`, `(positive? x)`, `(negative? x)`, `(even? n)`, `(odd? n)` | Numeric predicates |

### Equivalence & Type Predicates
- `(eq? a b)` — pointer / immediate identity
- `(eqv? a b)` — value identity
- `(equal? a b)` — deep structural equality (cycle-safe on pairs/instances; uses `torch::equal` on tensors)
- `(not x)` — `#t` iff `x` is `#f`
- `(null? x)`, `(boolean? x)`, `(number? x)`, `(integer? x)`, `(real? x)`, `(char? x)`, `(symbol? x)`, `(string? x)`, `(pair? x)`, `(list? x)`, `(vector? x)`, `(dict? x)`, `(procedure? x)`, `(tensor? x)`, `(pointer? x)`, `(class? x)`, `(instance? x)`, `(type-of x)`

### Pairs & Lists
- `(cons a d)`, `(car p)`, `(cdr p)`, `(set-car! p v)`, `(set-cdr! p v)`
- `(list x ...)`, `(length lst)`, `(append l1 ... tail)`, `(reverse lst)`
- `(list-ref lst idx)`, `(list-tail lst k)`, `(range [start] end [step])`
- `(apply proc arg1 ... arg-list)`
- `(map proc l1 ...)`, `(for-each proc l1 ...)`, `(filter pred lst)`
- `(fold-left proc init lst)` (aliases: `foldl`, `reduce`), `(fold-right proc init lst)` (alias: `foldr`)

### Vectors
- `(make-vector n [fill])`, `(vector x ...)`, `(vector-length v)`
- `(vector-ref v idx)`, `(vector-set! v idx val)`
- `(vector->list v)`, `(list->vector lst)`

### Dictionaries (Hash Maps)
Keys may be strings or symbols.
- `(make-dict k1 v1 k2 v2 ...)`
- `(dict-ref d key [default])`, `(dict-set! d key val)`
- `(dict-has? d key)`, `(dict-delete! d key)`, `(dict-keys d)`, `(dict-length d)`

### Strings & Symbols
- `(string-length s)`, `(string-ref s idx)`, `(string-append s ...)`
- `(substring s start [end])`, `(string=? a b)`, `(string<? a b)`
- `(string->symbol s)`, `(symbol->string sym)`
- `(number->string n)`, `(string->number s)`
- `(format fmt args...)` — supports `~a` (display), `~s` (repr), `~%` (newline), `~~` (literal `~`)

### I/O, Evaluation, System & Introspection
- `(display x)`, `(write x)`, `(newline)`, `(println x ...)`
- `(error msg ...)`, `(assert cond [msg])`
- `(eval expr [env])`, `(read-string str)`, `(load path)`
- `(read-file path)`, `(write-file path str)`, `(file-exists? path)`, `(mkdir-p path)`
- `(shell-exec cmd)` — run shell command, returning `(exit-code combined-output-str)`
- `(hash-string str)` — 64-bit FNV-1a hex digest string
- `(string-join list sep)`, `(torch-prefix)`
- `(time-ms)` — monotonic steady-clock time in milliseconds (`float`)
- `(send obj method args...)` — invokes `(obj method args...)` on any callable object (instances, tensors, optimizers)
- `(disassemble proc)` — print VM bytecode disassembly of a compiled procedure

---

## 5. Online Documentation & Docstrings (`help`, `doc`, `apropos`)

Documentation can be written directly inside `.scm` files where objects are defined; LiTorch automatically records the defining `.scm` filename (`Defined in: ...`).

### Writing Docstrings in `.scm` Files
- **Functions, lambdas, macros, constructors, methods, `define-method`, `define-native`**: place a leading string literal as the first form of a multi-form body (a single-form body like `(define (hi) "hello")` is treated as a return value, not a docstring):
  ```scheme
  (define (square x)
    "Return the square of x."
    (* x x))

  (define-class Point ()
    "A 2D Cartesian point."
    (fields (x 0) (y 0))
    (constructor (x0 y0) "Initialize at (x0, y0)." (setq x x0 y y0))
    (method (norm2) "Return x^2 + y^2." (+ (* x x) (* y y))))
  ```
- **Variables**: pass an optional 3rd string argument to `define`:
  ```scheme
  (define PI 3.141592653589793 "Ratio of circumference to diameter.")
  ```
- **Programmatic registration**: `(set-doc! 'sym "docstring")` or `(set-doc! obj "docstring")`.

### Querying Online Help in the REPL
| Form | Description |
|---|---|
| `(help)` / `:help` | Print online help overview and topic list (`language`, `oop`, `compiler`, `tensor`, `ffi`, `gui`, `gc`) |
| `(help symb)` / `(help 'symb)` | Print signature, defining file, and docstring for functions, macros, variables, primitives, special forms, classes (with fields & all methods), instances, and tensors |
| `(help Class method)` | Print detailed documentation for a method on a class, instance, or `tensor` |
| `(help "keyword")` / `(apropos "keyword")` | Case-insensitive search across all defined symbols and docstrings |
| `(doc symb)` / `(doc Class method)` | Return the docstring as a string, or `'()` if undocumented |
| `(set-doc! target str)` | Attach or update documentation for a symbol, function, macro, primitive, or class |

Built-in documentation for all core forms, primitives, PyTorch ops, FFI, GC, and compiler tools is loaded automatically from [lib/docs.scm](../lib/docs.scm).

---

## 6. Standard Prelude (`lib/prelude.scm`)
Loaded automatically unless `--no-prelude` is passed:
- Accessors: `caar`, `cadr`, `cdar`, `cddr`, `caaar`..`cdddr`, `cadddr`, `first`, `second`, `third`, `fourth`, `rest`
- Functional utilities: `identity`, `constantly`, `compose`, `flip`, `foldl`, `foldr`
- List utilities: `memq`, `member`, `assq`, `assoc`, `iota`, `any`, `every`, `zip`, `flatten`
- PyTorch macro: `(no-grad body...)` (expands to `(with-no-grad (lambda () body...))`)
- Library loader & search path: `*load-path*` (defaults to `LITORCH_PATH`, `lib`, all subdirectories under `lib` such as `lib/nnlib`, and `<exe-dir>/lib`), `(load path)` (searches current directory → directory of the currently loading file → `*load-path*`, auto-appending `.scm`), `(libload path)` / `(import path)` (load-once), `(resolve-load-path name)`, and `(add-load-path! dir ['recursive])` (alias `addpath`)
- Test helpers: `(assert-equal actual expected [msg])`, `(assert-near actual expected tol [msg])`

<!-- doc-nav -->
---

← Start: [Tutorial](tutorial.md) · [Documentation Index](README.md) · Next: [Object / Class System](oop.md) →
