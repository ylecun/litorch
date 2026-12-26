;; Online Documentation & Docstring System Test Suite

(println "=== Running test_help.scm ===")

;; 1. Function docstring vs single-string-returning function
(define (square x)
  "Return the square of x."
  (* x x))

(define (greeting)
  "hello world")

(assert-equal (square 5) 25 "documented function still evaluates normally")
(assert-equal (doc square) "Return the square of x." "doc retrieves function docstring")
(assert-equal (doc 'square) "Return the square of x." "doc accepts quoted symbol too")
(assert-equal (greeting) "hello world" "single-string body is return value, not docstring")
(assert-equal (doc greeting) '() "single-string-return function has no docstring")

;; 2. Variable docstring via 3-arg define
(define GRAVITY 9.81 "Standard Earth surface gravity in m/s^2.")
(assert-near GRAVITY 9.81 1e-12 "documented variable holds value")
(assert-equal (doc GRAVITY) "Standard Earth surface gravity in m/s^2." "doc retrieves variable docstring")

;; 3. Lambda and Macro docstrings
(define inc
  (lambda (n)
    "Increment n by 1."
    (+ n 1)))
(assert-equal (inc 41) 42 "documented lambda works")
(assert-equal (doc inc) "Increment n by 1." "doc retrieves lambda docstring")

(define-macro (double-val x)
  "Expand to (* 2 x)."
  `(* 2 ,x))
(assert-equal (double-val 21) 42 "documented macro works")
(assert-equal (doc double-val) "Expand to (* 2 x)." "doc retrieves macro docstring")

;; 4. Class, constructor, method, and define-method docstrings
(define-class Vec2 ()
  "A 2D Euclidean vector."
  (fields (x 0) (y 0))
  (constructor (x0 y0)
    "Create a Vec2 at (x0, y0)."
    (setq x x0 y y0))
  (method (norm2)
    "Return squared length x^2 + y^2."
    (+ (* x x) (* y y))))

(define-method (Vec2 scale k)
  "Return a new Vec2 scaled by k."
  (Vec2 (* x k) (* y k)))

(define v (Vec2 3 4))
(assert-equal (v 'norm2) 25 "documented class method works")
(assert-equal (doc Vec2) "A 2D Euclidean vector." "class docstring")
(assert-equal (doc v) "A 2D Euclidean vector." "instance resolves to class docstring")
(assert-equal (doc Vec2 init) "Create a Vec2 at (x0, y0)." "constructor docstring")
(assert-equal (doc Vec2 norm2) "Return squared length x^2 + y^2." "method docstring")
(assert-equal (doc v 'scale) "Return a new Vec2 scaled by k." "define-method docstring via instance")

;; 5. Built-in docs loaded from lib/docs.scm and lib/prelude.scm
(assert (string? (doc define-class)) "special form define-class is documented")
(assert (string? (doc setq)) "special form setq is documented")
(assert (string? (doc tensor-matmul)) "PyTorch tensor-matmul is documented")
(assert (string? (doc ffi-callback)) "FFI ffi-callback is documented")
(assert (string? (doc gc-stats)) "GC gc-stats is documented")
(assert (string? (doc compose)) "prelude compose has inline docstring")
(assert (string? (doc no-grad)) "prelude no-grad macro has inline docstring")

;; 6. set-doc! updates documentation dynamically
(set-doc! 'custom-topic "A custom runtime help topic.")
(assert-equal (doc custom-topic) "A custom runtime help topic." "set-doc! registers symbol doc")

;; 7. Smoke-test (help ...) and (apropos ...) output without errors
(help)
(help Vec2)
(help Vec2 norm2)
(help define-class)
(help tensor matmul)
(apropos "matmul")

;; 7. Shorthand :h macro & REPL `:h <symbol>` / `:help <symbol>` meta-command
(assert-equal (type-of (:h map)) 'void "(:h map) returns #<void>")
(assert-equal (type-of (:h Vec2 norm2)) 'void "(:h Class method) returns #<void>")

(let* ((str-has? (lambda (hay needle)
                   (let ((nh (string-length hay)) (nn (string-length needle)))
                     (let loop ((i 0))
                       (cond ((> (+ i nn) nh) #f)
                             ((string=? (substring hay i (+ i nn)) needle) #t)
                             (else (loop (+ i 1))))))))
       (res  (shell-exec "./litorch << 'EOF'\n:h map\n:h \"matmul\"\n:help car\n:quit\nEOF"))
       (code (car res))
       (out  (cadr res)))
  (assert-equal code 0 "REPL :h <symbol> exited cleanly")
  (assert (str-has? out "Primitive: map") "REPL `:h map` printed docs for map")
  (assert (str-has? out "tensor-matmul") "REPL `:h \"matmul\"` ran apropos search")
  (assert (str-has? out "Primitive: car") "REPL `:help car` printed docs for car"))

(println "PASS: test_help.scm")
