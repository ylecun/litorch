;; Automated test suite for `lib/pretty.scm` (`pretty`, `:p`) & extensible `:cmd` REPL macros

(println "=== Running test_pretty.scm ===")

(define (str-contains? hay needle)
  (let ((hlen (string-length hay))
        (nlen (string-length needle)))
    (let loop ((i 0))
      (cond ((> (+ i nlen) hlen) #f)
            ((equal? (substring hay i (+ i nlen)) needle) #t)
            (else (loop (+ i 1)))))))

;; 1. Pretty-printing a compiled VM function shows metadata + indented Scheme source
(define (fibo-test n)
  "Return the n-th Fibonacci number iteratively."
  (let ((a 0) (b 1))
    (repeat n
      (let ((tmp (+ a b)))
        (set! a b)
        (set! b tmp)))
    a))

(let ((s (pretty-string fibo-test)))
  (assert (str-contains? s "Function: fibo-test") "shows function name")
  (assert (str-contains? s "compiled VM bytecode") "shows VM metadata")
  (assert (str-contains? s "(define (fibo-test n)") "shows reconstructed define header")
  (assert (str-contains? s "(repeat n") "shows original loop source code")
  (assert (str-contains? s "Return the n-th Fibonacci") "shows docstring"))

;; 2. Pretty-printing a closure with captured upvalues
(define (make-scale k)
  (lambda (x) (* x k)))
(let ((s (pretty-string (make-scale 7))))
  (assert (str-contains? s "Captured upvalues: k=7") "shows captured upvalues")
  (assert (str-contains? s "(lambda (x)") "shows lambda formals"))

;; 3. Pretty-printing a macro (`for`)
(let ((s (pretty-string for)))
  (assert (str-contains? s "Macro: for") "shows macro header")
  (assert (str-contains? s "(define-macro (for spec . body)") "shows macro definition"))

;; 4. Pretty-printing a class and an instance
(define-class DemoVec ()
  "A 2D vector."
  (fields (x 0) (y 0))
  (constructor (x0 y0)
    (setq x x0 y y0))
  (method (norm2)
    (+ (* x x) (* y y))))

(let ((cs (pretty-string DemoVec)))
  (assert (str-contains? cs "Class: DemoVec") "shows class header")
  (assert (str-contains? cs "(define-class DemoVec ()") "shows define-class form")
  (assert (str-contains? cs "(fields (x 0) (y 0))") "shows field default expressions")
  (assert (str-contains? cs "(constructor (x0 y0)") "shows constructor source")
  (assert (str-contains? cs "(method (norm2)") "shows method source"))

(let ((is (pretty-string (DemoVec 3 4))))
  (assert (str-contains? is "#<DemoVec") "shows instance header")
  (assert (str-contains? is "x = 3") "shows field x")
  (assert (str-contains? is "y = 4") "shows field y"))

;; 5. Pretty-printing PyTorch Tensors (small 2D matrix & large preview) and Optimizer
(let ((ts (pretty-string (tensor-eye 3))))
  (assert (str-contains? ts "#<Tensor shape=(3 3)") "shows tensor shape")
  (assert (str-contains? ts "min=0") "shows tensor stats")
  (assert (str-contains? ts "(1.0 0.0 0.0)") "shows aligned 2D rows"))

(let ((ts-big (pretty-string (tensor-zeros '(10 10)))))
  (assert (str-contains? ts-big "(100 elements)") "truncates large tensor cleanly"))

(let* ((p (tensor-requires-grad! (tensor '(1.0 2.0)) #t))
       (os (pretty-string (optim-adam (list p) 0.01))))
  (assert (str-contains? os "#<Optimizer") "shows optimizer header")
  (assert (str-contains? os "lr=0.01") "shows optimizer lr"))

;; 6. Pretty-printing builtins, dicts, vectors, nested lists, and circular lists (cycle-safe!)
(assert (str-contains? (pretty-string car) "Primitive: car") "shows builtin info")
(let ((ds (pretty-string (make-dict 'alpha 1 'beta '(10 20 30)) 25)))
  (assert (str-contains? ds "#dict(") "formats dict")
  (assert (str-contains? ds "alpha") "dict contains key"))

(let ((circ (list 1 2 3)))
  (set-cdr! (cddr circ) circ)
  (let ((cs (pretty-string circ)))
    (assert (str-contains? cs "<cycle>") "circular list does not infinite-loop")))

;; 7. Parenthesized (:p ...) returns #<void>
(assert-equal (type-of (:p (+ 1 2))) 'void "(:p ...) returns #<void>")

;; 8. Bare `:p fibo` and user-defined Lisp colon macro `:double` at the REPL!
(let* ((cmd
        "./litorch <<'__REPL_IN__'
(define (fibo n) (let ((a 0) (b 1)) (repeat n (let ((t (+ a b))) (set! a b) (set! b t))) a))
:p fibo
(define-macro (:double x) `(* 2 ,x))
:double (+ 10 11)
:quit
__REPL_IN__")
       (out (cadr (shell-exec cmd))))
  (assert (str-contains? out "Function: fibo") "bare `:p fibo` dispatches in REPL")
  (assert (str-contains? out "(define (fibo n)") "bare `:p fibo` prints source code")
  (assert (str-contains? out "=> 42") "user-defined Lisp colon macro `:double (+ 10 11)` dispatches in REPL!"))

(println "PASS: test_pretty.scm")
