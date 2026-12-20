# Object / Class System Guide

LiTorch includes a first-class object-oriented class system integrated with Scheme lexical scoping, direct instance-slot scope (`setq`), multi-level `super` dispatch, callable objects, and the reference-counting GC.

---

## 1. Defining Classes (`define-class`)

```scheme
(define-class Name (Super)          ; use () for a root class; (Super) or Super for inheritance
  (fields a (b 0) (tags (list)))    ; field declarations with optional default expressions
  (constructor (x y)                ; optional explicit constructor (alias: init)
    (setq a x b y))
  (method (describe)
    (format "Name(~a, ~a)" a b)))
```

### Clauses Inside `define-class`
- **`(fields spec ...)`** (alias: `field`; may appear multiple times):
  - `sym` — declares field `sym`, initialized to `'()`.
  - `(sym default-expr)` — wraps `default-expr` in a 0-argument closure capturing the class's lexical environment and evaluates it **fresh on every instantiation**. Mutable defaults like `(list)`, `(make-dict)`, or `(tensor-zeros '(2 2))` are never shared across instances.
  - Subclasses inherit all superclass fields in superclass-to-subclass order and may override a superclass field's default expression.
- **`(constructor formals body...)`** (alias: `init`):
  - Defines the class's `init` method. Supports fixed `(a b)`, dotted `(a . rest)`, or variadic `args` parameter lists.
  - Field defaults are evaluated *before* `constructor` runs.
  - If no `constructor` is defined (and none is inherited), LiTorch provides a **default positional constructor** that assigns up to `N` positional arguments to fields in declaration order (unprovided fields keep their defaults).
- **`(method (name . formals) body...)`**:
  - Defines a method on the class. Supports fixed, dotted, and variadic formals.
  - Methods are true Scheme lexical closures: a class defined inside a `(let ((secret 42)) ...)` can access `secret` from all of its methods.

---

## 2. Instantiation & Dispatch

All three instantiation forms are equivalent:
```scheme
(define p1 (Point 3 4))        ; call the class directly
(define p2 (new Point 3 4))    ; explicit new
(define p3 (make Point 3 4))   ; Scheme-style make
```

Calling an instance `(obj arg0 arg1 ...)` (or `(send obj arg0 arg1 ...)`) resolves in this order:
1. If `arg0` is a symbol matching a **method** on `obj`'s class (or any ancestor), invoke that method with `(arg1 ...)`.
2. Else if `arg0` is a symbol, no extra args were passed, and `obj` has a **field** named `arg0`, return that field's value (convenient field getter: `(p1 'x)`).
3. Else if `arg0` is `'class` and no extra args were passed, return `obj`'s `ClassObj`.
4. Else if `obj`'s class defines a **`call` method**, forward **all** arguments `(arg0 arg1 ...)` to `call` (making instances directly callable, like Python's `__call__` or PyTorch `nn.Module`).

---

## 3. Implicit `self`, Direct Field Access, and `setq`

Inside every `constructor`, `method`, and `define-method`:
- `self` is bound to the receiver instance.
- `super` is bound to a superclass dispatcher starting at the **parent of the defining class** (or `'()` for root classes).
- An instance-slot environment frame sits directly between the method's parameter frame and its enclosing lexical scope.

### Variable & Field Lookup Precedence
1. **Method locals** (`let` bindings and method/constructor parameters)
2. **Implicit `self` fields** (declared fields of the current instance)
3. **Enclosing lexical scopes & globals**

Both reading (`x`) and writing (`(setq x val)` or `(set! x val)`) follow this exact chain:
```scheme
(define-class BankAccount ()
  (fields (owner "") (balance 0))
  (constructor (who initial)
    (setq owner who balance initial))
  (method (deposit amount)
    (setq balance (+ balance amount)))       ; mutates self's balance & returns new value
  (method (make-withdrawer)
    (lambda (amount)
      (setq balance (- balance amount)))))   ; returned closure stays bound to self's slots!
```

> **Shadowing note:** If a parameter shares a field's name (e.g., `(constructor (balance) ...)`), `(setq balance ...)` targets the parameter rather than the field. Either use distinct parameter names (`(constructor (b) (setq balance b))`) or write `(set-field! self 'balance balance)`.

---

## 4. Inheritance & Multi-Level `super`

`super` dispatches starting at the **superclass of the class that defined the currently running method**, so arbitrarily deep chains (`A -> B -> C`) work without infinite recursion:

```scheme
(define-class Animal ()
  (fields name (sound "..."))
  (constructor (n s)
    (setq name n sound s))
  (method (speak)
    (format "~a:~a" name sound)))

(define-class Dog (Animal)
  (fields breed)
  (constructor (n b)
    (super 'init n "woof")
    (setq breed b))
  (method (speak)
    (string-append (super 'speak) "/" breed)))

(define-class GuideDog (Dog)
  (fields handler)
  (constructor (n b h)
    (super 'init n b)
    (setq handler h))
  (method (speak)
    (string-append (super 'speak) "@" handler)))

((GuideDog "Rex" "Labrador" "Ada") 'speak)
; => "Rex:woof/Labrador@Ada"
```

---

## 5. Extending Classes Dynamically

- **`(define-method (ClassName method-name args...) body...)`** — adds or overrides a method on an existing class with full `self`, `super`, and direct field scope:
  ```scheme
  (define-method (Point scale k)
    (Point (* x k) (* y k)))
  ```
- **`(class-add-method! cls 'name (lambda (self args...) ...))`** — attaches an ordinary Scheme procedure taking explicit `self` as its first argument.

---

## 6. Callable Objects & PyTorch `nn.Module` Pattern

Defining a `call` method lets instances behave like functions (see [examples/deep-learning/oop_nn.scm](../examples/deep-learning/oop_nn.scm)):

```scheme
(define-class Module ()
  (method (call . args) (apply send self 'forward args))
  (method (parameters) '()))

(define-class Linear (Module)
  (fields weight bias)
  (constructor (in-f out-f)
    (setq weight (tensor-requires-grad! (tensor-randn (list out-f in-f)) #t)
          bias   (tensor-zeros (list out-f) 'requires-grad #t)))
  (method (forward x) (nn-linear x weight bias))
  (method (parameters) (list weight bias)))

(define fc (Linear 4 8))
(fc x)              ; invokes call -> forward
(fc 'parameters)    ; invokes parameters
(is-a? fc Module)   ; => #t
```

---

## 7. Dot-Notation (`(obj.method args...)`, `obj.field`, Chaining & Mutation)

In addition to message-passing `(obj 'method args...)` and `(field obj 'f)`, LiTorch supports concise **dot notation** across OOP instances, PyTorch `Tensor`s, optimizers, `super`, and `dict`s:

| Syntax | Behavior | Equivalent |
|---|---|---|
| `(obj.method arg1 arg2)` | Invoke method `method` (or call a callable field like `(model.fc x)`) | `(obj 'method arg1 arg2)` |
| `obj.field` | Read instance field (or bound method closure if no field exists) | `(field obj 'field)` |
| `a.b.c` / `(a.b.m arg)` | Arbitrary chained field & method access (`model.fc.weight`, `(model.fc.weight.to 'xpu)`) | nested `field` / `send` |
| `(set! obj.field val)` / `(setq obj.field val ...)` | Mutate instance field or dict key in place | `(set-field! obj 'field val)` |
| `(super.init ...)` / `(self.method ...)` | Superclass and `self` calls via dot syntax | `(super 'init ...)` |
| `t.shape`, `t.grad`, `t.dtype`, `t.T`, `(t.reshape '(2 3))` | Zero-arg tensor properties & method calls | `(t 'shape)`, `(t 'reshape '(2 3))` |
| `d.key` / `(set! d.key val)` | Read/write dictionary entries by symbol name | `(dict-ref d 'key)` |

> **Notes:**
> - Dotted pairs `(a . b)` and variadic args `(define (f x . rest) ...)` are unaffected because they require whitespace around `.`.
> - Floating-point numbers (`3.14`, `.5`), slice ellipses (`...`), and quoted symbols (`'foo.bar`) are unaffected.
> - When a class has both a field and a method of the same name, call position `(obj.foo)` calls the method while value position `obj.foo` reads the field.

---

## 8. OOP Builtins & Introspection Reference

| Procedure | Description |
|---|---|
| `(class? x)` | `#t` if `x` is a class |
| `(instance? x)` | `#t` if `x` is an instance |
| `(is-a? obj cls)` | `#t` if `obj` is an instance of `cls` or any subclass of `cls` |
| `(subclass? sub sup)` | `#t` if `sub` equals `sup` or inherits from `sup` |
| `(class-of obj)` | Returns the `ClassObj` of `obj` |
| `(class-name cls)` | Returns class name as a symbol |
| `(class-parent cls)` | Returns parent class or `'()` |
| `(class-fields cls)` | Returns list of all field names (inherited + own) in order |
| `(class-methods cls)` | Returns list of all method names (inherited + own) |
| `(new cls args...)` / `(make cls args...)` | Instantiate `cls` |
| `(field obj 'sym)` / `(get-field obj 'sym)` | Read field `'sym` from `obj` |
| `(set-field! obj 'sym val)` | Write field `'sym` on `obj` |
| `(has-field? obj 'sym)` | `#t` if `obj` has field `'sym` |
| `(responds-to? obj 'sym)` | `#t` if `obj` has method `'sym` |
| `(class-add-method! cls 'sym proc)` | Register raw `(lambda (self ...) ...)` method on `cls` |
| `(equal? a b)` | Structural equality across same-class instances (cycle-safe) |

<!-- doc-nav -->
---

← Previous: [Language & Standard Library](language.md) · [Documentation Index](README.md) · Next: [Module & Package System](packages.md) →
