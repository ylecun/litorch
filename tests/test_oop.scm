;; Object / Class System Test Suite

(println "=== Running test_oop.scm ===")

;; 1. Basic class, per-instance default field evaluation, direct field access, and setq
(define-class Point ()
  (fields (x 0) (y 0) (tags (list 'pt)))
  (method (norm2)
    (+ (* x x) (* y y)))
  (method (translate dx dy)
    (setq x (+ x dx)
          y (+ y dy))
    self))

(assert-equal (class? Point) #t "class?")
(assert-equal (class-name Point) 'Point "class-name")
(assert-equal (class-parent Point) '() "root class-parent is ()")

(define p0 (Point))
(define p1 (new Point 3 4))
(define p2 (make Point 3 4))

(assert-equal (instance? p1) #t "instance?")
(assert-equal (is-a? p1 Point) #t "is-a?")
(assert-equal (eq? (class-of p1) Point) #t "class-of")
(assert-equal (p0 'x) 0 "default field x")
(assert-equal (p1 'x) 3 "positional default constructor x")
(assert-equal (p1 'y) 4 "positional default constructor y")
(assert-equal (p1 'norm2) 25 "method call")
(assert-equal (equal? p1 p2) #t "structural equal? on same-class instances")
(assert-equal (eq? p1 p2) #f "eq? checks identity")

;; Verify default field expressions are evaluated fresh per instance (no shared mutable defaults!)
(set-car! (p0 'tags) 'modified)
(assert-equal (p1 'tags) '(pt) "per-instance fresh default field evaluation")

(p1 'translate 1 -1)
(assert-equal (list (p1 'x) (p1 'y)) '(4 3) "mutating method")

;; 2. Inheritance, constructors, overriding, and 3-level `super` chain (A -> B -> C)
(define-class Animal ()
  (fields name (sound "..."))
  (constructor (name sound)
    (set-field! self 'name name)
    (set-field! self 'sound sound))
  (method (speak)
    (format "~a:~a" (field self 'name) (field self 'sound)))
  (method (lineage)
    (list 'Animal)))

(define-class Dog (Animal)
  (fields breed)
  (constructor (name breed)
    (super 'init name "woof")
    (set-field! self 'breed breed))
  (method (speak)
    (string-append (super 'speak) "/" (field self 'breed)))
  (method (lineage)
    (cons 'Dog (super 'lineage))))

(define-class GuideDog (Dog)
  (fields handler)
  (constructor (name breed handler)
    (super 'init name breed)
    (set-field! self 'handler handler))
  (method (speak)
    (string-append (super 'speak) "@" (field self 'handler)))
  (method (lineage)
    (cons 'GuideDog (super 'lineage))))

(define gd (GuideDog "Rex" "Labrador" "Ada"))
(assert-equal (is-a? gd GuideDog) #t "is-a? GuideDog")
(assert-equal (is-a? gd Dog) #t "is-a? Dog")
(assert-equal (is-a? gd Animal) #t "is-a? Animal")
(assert-equal (is-a? gd Point) #f "not is-a? unrelated Point")
(assert-equal (subclass? GuideDog Animal) #t "subclass? transitive")
(assert-equal (subclass? Animal GuideDog) #f "subclass? not symmetric")
(assert-equal (gd 'speak) "Rex:woof/Labrador@Ada" "3-level super method chain")
(assert-equal (gd 'lineage) '(GuideDog Dog Animal) "3-level super lineage")
(assert-equal (class-fields GuideDog) '(name sound breed handler) "inherited + own field order")
(assert-equal (responds-to? gd 'speak) #t "responds-to? true")
(assert-equal (responds-to? gd 'fly) #f "responds-to? false")
(assert-equal (has-field? gd 'handler) #t "has-field? true")

;; 3. Dynamic method extension via define-method and class-add-method!
(define-method (Point scale k)
  (Point (* (field self 'x) k) (* (field self 'y) k)))

(define p3 (p2 'scale 10))
(assert-equal (list (p3 'x) (p3 'y)) '(30 40) "define-method can construct class instances")

(class-add-method! Point 'manhattan
  (lambda (self) (+ (abs (field self 'x)) (abs (field self 'y)))))
(assert-equal (p3 'manhattan) 70 "class-add-method!")

;; 4. Lexical scoping inside classes (private state captured by class definition)
(define Counter
  (let ((step 10))
    (define-class LocalCounter ()
      (fields (val 0))
      (method (bump)
        (set-field! self 'val (+ (field self 'val) step))
        (field self 'val)))
    LocalCounter))

(define cnt (Counter))
(assert-equal (cnt 'bump) 10 "method captures lexical variable from enclosing let")
(assert-equal (cnt 'bump) 20 "lexical variable persists across method calls")

;; 5. Callable objects (`call` method) + PyTorch Module hierarchy
(define-class Module ()
  (method (call . args)
    (apply send self 'forward args))
  (method (parameters) '()))

(define-class Linear (Module)
  (fields weight bias)
  (constructor (in-f out-f)
    (set-field! self 'weight
      (tensor-requires-grad! (tensor-ones (list out-f in-f)) #t))
    (set-field! self 'bias
      (tensor-zeros (list out-f) 'requires-grad #t)))
  (method (forward x)
    (nn-linear x (field self 'weight) (field self 'bias)))
  (method (parameters)
    (list (field self 'weight) (field self 'bias))))

(define layer (Linear 3 2))
(assert-equal (is-a? layer Module) #t "Linear is-a Module")
(define out (layer (tensor '((1.0 2.0 3.0)))))
(assert-equal (out '->list) '((6.0 6.0)) "callable instance invokes call -> forward")
(assert-equal (length (layer 'parameters)) 2 "layer parameters")

;; 5b. Compact setq return value, closures capturing instance fields, and multi-pair setq
(define-class BankAccount ()
  (fields (owner "") (balance 0))
  (constructor (who initial)
    (setq owner who balance initial))
  (method (deposit amount)
    (setq balance (+ balance amount)))
  (method (make-withdrawer)
    (lambda (amount)
      (setq balance (- balance amount)))))

(define acct (BankAccount "Ada" 100))
(assert-equal (acct 'owner) "Ada" "setq multi-pair in constructor")
(assert-equal (acct 'deposit 50) 150 "setq returns assigned value and mutates field")
(define withdraw (acct 'make-withdrawer))
(assert-equal (withdraw 30) 120 "closure returned from method mutates instance field via setq")
(assert-equal (acct 'balance) 120 "instance field updated by returned closure")

;; setq also works on ordinary lexical variables
(assert-equal
  (let ((a 1) (b 2))
    (setq a (+ a 10) b (+ a b))
    (list a b))
  '(11 13)
  "setq sequential multi-pair on lexical variables")

;; 6. RefCount GC determinism & cycle collection for instances (including self-cycle + super closure)
(gc-set-auto-cycle! #f)
(define (live-count) (dict-ref (gc-stats) 'live-objects))

(define-class Node ()
  (fields val next cb))

(define-class SubNode (Node)
  (method (capture-super)
    (set-field! self 'cb (lambda () super))
    self))

(define (test-oop-gc)
  (gc-collect-cycles)
  (let ((base 0) (freed 0))
    (set! base (live-count))
    ;; Acyclic instance holding a tensor -> immediately freed on scope exit
    (let ((n (SubNode (tensor-zeros '(32 32)) '() '())))
      (assert (> (live-count) base) "instance allocated"))
    (assert-equal (live-count) base "acyclic instance + tensor freed immediately")

    ;; Cyclic instances + closure capturing real SuperObj stored on `self`
    (let ((a (SubNode (tensor-ones '(8 8)) '() '()))
          (b (SubNode (tensor-ones '(8 8)) '() '())))
      (set-field! a 'next b)
      (set-field! b 'next a)
      (a 'capture-super)
      #t)
    (assert (> (live-count) base) "cyclic instances buffered before cycle collection")
    (set! freed (gc-collect-cycles))
    (assert (> freed 0) "cycle collector reclaimed cyclic instances")
    (assert-equal (live-count) base "cyclic instances + tensors + super proxies reclaimed to exact baseline")))

(test-oop-gc)
(gc-set-auto-cycle! #t)

;; 7. Dot-notation: `(obj.method args...)`, `obj.field`, chaining, `set!`/`setq`,
;;    callable fields, bound methods, `super.init`, Tensor props & Dict keys!
(define-class DotVec ()
  (fields (x 0.0) (y 0.0) (fn #f))
  (constructor (x0 y0)
    (setq x x0 y y0
          fn (lambda (k) (+ (* x k) y))))
  (method (norm2) (+ (* x x) (* y y)))
  (method (scale k) (DotVec (* x k) (* y k)))
  (method (add-x dx) (setq self.x (+ self.x dx)) self.x))

(define-class DotSubVec (DotVec)
  (fields (tag "sub") (child #f))
  (constructor (t x0 y0)
    (super.init x0 y0)
    (setq self.tag t)))

(let* ((v (DotVec 3.0 4.0))
       (s (DotSubVec "hello" 1.0 2.0)))
  ;; Method calls (0-arg and multi-arg)
  (assert-near (v.norm2) 25.0 1e-6 "dot 0-arg method (v.norm2)")
  (assert-near ((v.scale 2.0) 'norm2) 100.0 1e-6 "dot 1-arg method (v.scale 2.0)")
  ;; Field reads
  (assert-near v.x 3.0 1e-6 "dot field read v.x")
  (assert-near v.y 4.0 1e-6 "dot field read v.y")
  (assert-equal s.tag "hello" "dot inherited constructor super.init + self.tag")
  (assert-near (s.norm2) 5.0 1e-6 "dot inherited method call (s.norm2)")
  ;; Callable field invocation: `(v.fn 10.0)`
  (assert-near (v.fn 10.0) 34.0 1e-6 "dot callable field (v.fn 10.0)")
  ;; Bound method in value position: `(map v.scale '(2.0 3.0))`
  (let ((scaled (map v.scale '(2.0 3.0))))
    (assert-near ((car scaled) 'x) 6.0 1e-6 "dot bound method 0")
    (assert-near ((cadr scaled) 'y) 12.0 1e-6 "dot bound method 1"))
  ;; Chained field & method access + mutation via `set!` and `setq`
  (set! s.child v)
  (assert-near s.child.x 3.0 1e-6 "chained field read s.child.x")
  (assert-near (s.child.norm2) 25.0 1e-6 "chained method call (s.child.norm2)")
  (set! s.child.x 6.0)
  (assert-near v.x 6.0 1e-6 "chained set! s.child.x")
  (assert-equal (setq s.child.y 8.0 s.tag "world") "world" "chained setq multi-pair")
  (assert-near (v.norm2) 100.0 1e-6 "mutated fields reflected in (v.norm2)")
  (assert-equal s.tag "world" "setq updated s.tag")
  ;; Closure capturing dotted variable inside compiled VM lambda!
  (let ((inc (lambda (d) (set! v.x (+ v.x d)) v.x)))
    (assert-near (inc 4.0) 10.0 1e-6 "dot inside VM closure captures root local"))
  ;; Inside method using `self.x`
  (assert-near (v.add-x 2.0) 12.0 1e-6 "self.x inside method"))

;; Dot notation on PyTorch Tensors (properties & method calls)
(let* ((t (tensor '((1.0 2.0 3.0) (4.0 5.0 6.0)) 'dtype 'float32 'requires-grad #t))
       (loss (t.sum)))
  (assert-equal t.shape '(2 3) "tensor property t.shape")
  (assert-equal t.ndim 2 "tensor property t.ndim")
  (assert-equal t.numel 6 "tensor property t.numel")
  (assert-equal t.dtype 'float32 "tensor property t.dtype")
  (assert-equal t.T.shape '(3 2) "chained tensor transpose property t.T.shape")
  (assert-equal ((t.reshape '(3 2)) 'shape) '(3 2) "tensor method call (t.reshape '(3 2))")
  (loss.backward!)
  (assert-equal t.grad.shape '(2 3) "chained tensor grad property t.grad.shape")
  (assert-near ((t.grad.sum) 'item) 6.0 1e-5 "chained tensor grad method (t.grad.sum)"))

;; Dot notation on Dicts (read, set!, setq)
(let ((d (make-dict)))
  (set! d.lr 0.01)
  (setq d.epochs 10 d.name "demo")
  (assert-near d.lr 0.01 1e-8 "dict dot read d.lr")
  (assert-equal d.epochs 10 "dict dot read d.epochs")
  (assert-equal d.name "demo" "dict dot read d.name"))

;; Quoted symbols with dots remain untouched plain symbols!
(assert-equal (symbol->string 'foo.bar) "foo.bar" "quoted dotted symbol untouched")

;; 8. OOP Hot-Path Optimizations:
;;    (a) Subclass methods not referencing `super` elide SuperObj allocation completely
;;    (b) Subclass methods referencing `super` (direct, dotted, or inside nested lambda) still work
;;    (c) Polymorphic inherited method field inline cache switches cleanly across distinct subclass layouts
;;    (d) Dynamic ad-hoc fields via `set-field!` work alongside indexed class slots
(define-class BaseCounter ()
  (fields (count 0) (step 1))
  (method (inc) (set! count (+ count step)) count)
  (method (get-count) count)
  (method (describe) (list 'base count)))

(define-class FastCounter (BaseCounter)
  (fields (label "fast"))
  (method (bump) (set! count (+ count step)) count)
  (method (super-desc) (cons label (super 'describe)))
  (method (super-dot-desc) (cons label (super.describe)))
  (method (super-lambda-desc)
    (let ((f (lambda () (super 'describe))))
      (cons label (f)))))

(define-class AltCounter (BaseCounter)
  (fields (extra 100) (count 5) (step 2)))

(let ((fc (FastCounter))
      (ac (AltCounter)))
  ;; Verify super-using methods work in all 3 forms
  (fc 'bump)
  (assert-equal (fc 'super-desc) '("fast" base 1) "direct (super 'method) works")
  (assert-equal (fc 'super-dot-desc) '("fast" base 1) "dotted (super.method) works")
  (assert-equal (fc 'super-lambda-desc) '("fast" base 1) "super captured in nested lambda works")

  ;; Verify zero SuperObj heap allocations in tight loop of non-super subclass method
  (fc 'bump) ; warm up IC
  (let* ((before (dict-ref (gc-stats) 'total-allocs))
         (res (let loop ((i 0) (acc 0))
                (if (= i 200) acc (loop (+ i 1) (fc 'bump)))))
         (after (dict-ref (gc-stats) 'total-allocs)))
    (assert-equal res 202 "FastCounter.bump loop sum")
    (assert (< (- after before) 10)
            (format "non-super subclass method elides SuperObj allocations (allocs=~a)" (- after before))))

  ;; Polymorphic inherited method across two subclasses with different layouts / defaults
  (assert-equal (fc 'inc) 203 "inherited BaseCounter.inc on FastCounter")
  (assert-equal (ac 'inc) 7 "inherited BaseCounter.inc on AltCounter (IC layout switch)")
  (assert-equal (fc 'inc) 204 "inherited BaseCounter.inc back to FastCounter")
  (assert-equal (ac 'get-count) 7 "AltCounter slot preserved after polymorphic IC switch")

  ;; Dynamic ad-hoc field via set-field! alongside indexed slots
  (set-field! fc 'adhoc 999)
  (assert (has-field? fc 'adhoc) "has-field? sees dynamic extra field")
  (assert-equal (get-field fc 'adhoc) 999 "get-field reads dynamic extra field")
  (set-field! fc 'adhoc 1000)
  (assert-equal (get-field fc 'adhoc) 1000 "set-field! updates dynamic extra field")
  (let ((fc2 (FastCounter)))
    (assert (not (equal? fc fc2)) "equal? distinguishes instances with extra fields")))

(println "PASS: test_oop.scm")
