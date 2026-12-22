;; Automated test suite for `packages/dwim` (DWIM Antigravity code synthesis)
;;
;; Uses a deterministic mock `*dwim-backend*` so `make test` runs offline and
;; instantaneously while exercising the full macro-expansion, compile-context,
;; markdown-fence stripping, defensive lambda/define unwrapping, retry-on-syntax-error,
;; `define-dwim`, and inspection pipeline.

(import "dwim")
(println "=== Running test_dwim.scm ===")

(define *mock-calls* 0)
(define *mock-last-prompt* "")
(define *mock-response-queue* '())

(define (set-mock-responses! resps)
  (set! *mock-response-queue* resps))

(set! *dwim-verbose* #f)
(set! *dwim-backend*
  (lambda (prompt)
    (set! *mock-calls* (+ *mock-calls* 1))
    (set! *mock-last-prompt* prompt)
    (if (null? *mock-response-queue*)
        (error "mock dwim backend: unexpected extra call")
        (let ((r (car *mock-response-queue*)))
          (set! *mock-response-queue* (cdr *mock-response-queue*))
          r))))

(define (str-contains? hay needle)
  (let ((hlen (string-length hay))
        (nlen (string-length needle)))
    (let loop ((i 0))
      (cond ((> (+ i nlen) hlen) #f)
            ((equal? (substring hay i (+ i nlen)) needle) #t)
            (else (loop (+ i 1)))))))

;; 1. User's exact form: (define (fibo n) (dwim "...")) — synthesizes ONCE at define time!
(set-mock-responses!
  (list "```scheme\n(let ((a 0) (b 1) (t 0))\n  (for* (i 0 n)\n    (set! t (+ a b))\n    (set! a b)\n    (set! b t))\n  a)\n```"))

(define (fibo n)
  (dwim "a function that returns the n-th Fibonacci number using a loop, not recursion"))

(assert-equal *mock-calls* 1 "dwim synthesizes ONCE at define time")
(assert (str-contains? *mock-last-prompt* "(fibo n)") "prompt includes enclosing function signature (fibo n)")
(assert-equal (fibo 0) 0 "fibo(0) = 0")
(assert-equal (fibo 1) 1 "fibo(1) = 1")
(assert-equal (fibo 10) 55 "fibo(10) = 55")
(assert-equal (fibo 20) 6765 "fibo(20) = 6765")
(assert-equal *mock-calls* 1 "calling fibo repeatedly never re-invokes Antigravity!")
(assert (pair? (dwim-source 'fibo)) "dwim-source records generated AST for fibo")
(assert (pair? (dwim-last)) "dwim-last records generated AST")

;; 2. Defensive unwrapping if backend still wraps body in (lambda (n) ...) or (define (f n) ...)
(set-mock-responses! (list "(lambda (n) (* n n))"))
(define (sq-wrap n) (dwim "square of n"))
(assert-equal (sq-wrap 7) 49 "defensively unwraps matching (lambda (n) ...) inside (define (f n) ...)")

(set-mock-responses! (list "(define (cube-wrap x) (* x x x))"))
(define (cube-wrap x) (dwim "cube of x"))
(assert-equal (cube-wrap 3) 27 "defensively unwraps (define (f x) ...) inside function body")

;; 3. Higher-order function returning a lambda with DIFFERENT param name is NOT unwrapped!
(set-mock-responses! (list "(lambda (x) (+ x k))"))
(define (make-adder k) (dwim "return a lambda taking x that adds k"))
(assert-equal ((make-adder 10) 5) 15 "higher-order lambda return is preserved")

;; 4. Top-level form: (define fibo2 (dwim "...")) and standalone expression (dwim "...")
(set-mock-responses! (list "(define (fibo2 n) (if (< n 2) n (+ (fibo2 (- n 1)) (fibo2 (- n 2)))))"))
(define fibo2 (dwim "recursive fibonacci"))
(assert-equal (fibo2 8) 21 "top-level (define f (dwim ...)) unwraps define to lambda")

(set-mock-responses! (list "(list 2 3 5 7 11)"))
(assert-equal (dwim "first 5 primes") '(2 3 5 7 11) "standalone top-level (dwim ...) evaluates expression")

;; 5. Auto-retry on syntax error in first response
(let ((prev-calls *mock-calls*))
  (set-mock-responses! (list "(+ 1 2" "(+ a b)"))
  (define (safe-add a b) (dwim "add a and b"))
  (assert-equal (safe-add 19 23) 42 "auto-retry recovers from syntax error")
  (assert-equal (- *mock-calls* prev-calls) 2 "exactly 1 retry was made"))

;; 6. define-dwim shorthand attaches docstring and passes options cleanly
(set-mock-responses! (list "(* x 2)"))
(define-dwim (double-it x) "double x" 'verbose #f 'effort "low")
(assert-equal (double-it 21) 42 "define-dwim works")
(assert (str-contains? (doc double-it) "double x") "define-dwim attaches docstring")

;; 7. dwim-expand returns AST without evaluating
(set-mock-responses! (list "(+ 100 200)"))
(assert-equal (dwim-expand "100 plus 200") '(+ 100 200) "dwim-expand returns raw AST")

;; 8. Inside OOP method: %compile-context marks is-method and exposes params
(set-mock-responses! (list "(+ x dx)"))
(define-class Pt ()
  (fields (x 10))
  (method (shifted dx)
    (dwim "return x plus dx")))
(assert-equal ((Pt) 'shifted 5) 15 "dwim inside OOP method sees fields and params")
(assert (str-contains? *mock-last-prompt* "OOP method") "prompt mentions OOP method context")

;; 9. Top-level `(define cls (dwim "..."))` returning a `define-class` binds the ClassObj cleanly
;;    and injects live runtime docstrings for referenced symbols!
(import "nnlib")
(set-mock-responses!
  (list "(define-class TinyMod (Module) (fields fc) (constructor () (setq fc (Linear 4 2))) (method (submodules) (list fc)) (method (forward x) (fc x)))"))
(define tiny-cls (dwim "a subclass of Module with one Linear layer"))
(assert (class? tiny-cls) "top-level define-class from dwim returns ClassObj")
(assert (subclass? tiny-cls Module) "returned class inherits Module")
(assert (str-contains? *mock-last-prompt* "LIVE RUNTIME DOCS") "prompt injects live docs for Module/Linear")
(assert-equal (((tiny-cls) (tensor-zeros '(3 4))) 'shape) '(3 2) "synthesized Module subclass runs forward pass")

;; 10. Backtick references `` `obj` `` inspect live Lisp objects (including 1-char names,
;;     undocumented functions, tensors, classes, dotted members, and unimported packages)
(define (f x) (* x x))
(define xs (tensor-linspace -5.0 5.0 10))
(set-mock-responses! (list "(f xs)"))
(define res-bt (dwim "using the `plot` package, evaluate function `f` on `xs`"))
(assert (str-contains? *mock-last-prompt* "REFERENCED LISP OBJECTS")
        "backtick refs inject REFERENCED LISP OBJECTS section")
(assert (str-contains? *mock-last-prompt* "(define (f x) (* x x))")
        "backtick `f` injects live source definition even for 1-char undocumented function")
(assert (str-contains? *mock-last-prompt* "shape=(10)")
        "backtick `xs` injects live tensor shape metadata")
(assert (str-contains? *mock-last-prompt* "(import \"plot\")")
        "backtick `plot` resolves unimported package with import hint and API summary")
(assert (str-contains? *mock-last-prompt* "plt.plot")
        "backtick `plot` injects quick-start API comments from packages/plot/init.scm")
(assert-equal (res-bt 'shape) '(10) "synthesized code invokes live function `f` on `xs`")
(assert-near ((res-bt 'ref 0) 'item) 25.0 1e-4 "f(-5.0) = 25.0")

;; Verify redefining `f` updates the resolved backtick reference block (invalidating cache key)
(define %refs-before (%dwim-collect-backtick-refs "plot `f`" #f))
(define (f x y) (+ (* x x) (* y y)))
(define %refs-after (%dwim-collect-backtick-refs "plot `f`" #f))
(assert (not (string=? %refs-before %refs-after))
        "redefining `f` changes backtick ref summary so cache key invalidates")

;; Restore default backend
(set! *dwim-backend* #f)

;; 11. Shell-free `exec-argv`, `system-temp-dir`, `remove-path!`, and `%dwim-call-agy` hardening
(let ((td (system-temp-dir)))
  (assert (and (string? td) (> (string-length td) 0) (directory? td))
          "system-temp-dir returns a valid existing directory"))

(let* ((sandbox (%path-join (system-temp-dir) (format "litorch_dwim_exec_test_~a" (hash-string (format "~a" (time-ms))))))
       (nested  (%path-join sandbox "sub/deep"))
       (sentinel (%path-join sandbox "pwned.txt")))
  (remove-path! sandbox)
  (mkdir-p nested)
  (write-file (%path-join nested "hello.txt") "world")
  (assert (regular-file? (%path-join nested "hello.txt")) "nested test file created")

  ;; exec-argv passes shell metacharacters literally without invoking /bin/sh
  (let* ((tricky (string-append "hello 'world' \"quoted\" $(touch " sentinel ") `touch " sentinel "` ; echo nope"))
         (r (exec-argv (list "printf" "%s" tricky))))
    (assert-equal (car r) 0 "exec-argv printf exits 0")
    (assert-equal (cadr r) tricky "exec-argv preserves metacharacters verbatim")
    (assert (not (file-exists? sentinel)) "exec-argv never executes shell substitutions"))

  ;; exec-argv supports stdin, cwd, and env options
  (let* ((opts (make-dict))
         (envd (make-dict)))
    (dict-set! envd "LITORCH_TEST_VAR" "val_42")
    (dict-set! opts 'cwd nested)
    (dict-set! opts 'env envd)
    (dict-set! opts 'stdin "from-stdin")
    (let ((r (exec-argv (list "/bin/sh" "-c" "printf '%s|%s|%s' \"$(basename \"$PWD\")\" \"$LITORCH_TEST_VAR\" \"$(cat)\"") opts)))
      (assert-equal (car r) 0 "exec-argv with cwd/env/stdin exits 0")
      (assert-equal (cadr r) "deep|val_42|from-stdin" "exec-argv honors cwd, env, and stdin")))

  ;; `%dwim-call-agy` invokes `*dwim-cmd*` via exec-argv with zero shell interpolation
  (let* ((stub (%path-join sandbox "fake_agy.sh"))
         (saved-cmd *dwim-cmd*)
         (saved-backend *dwim-backend*)
         (saved-cache-dir *dwim-cache-dir*)
         (prompt-payload (string-append "compute '(ok)' with $(touch " sentinel ") and 'quotes'")))
    (write-file stub "#!/bin/sh\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"-p\" ]; then\n    printf 'PROMPT_OK:%s' \"$2\"\n    exit 0\n  fi\n  shift\ndone\nexit 2\n")
    (exec-argv (list "chmod" "+x" stub))
    (try
      (begin
        (set! *dwim-backend* #f)
        (set! *dwim-cmd* stub)
        (set! *dwim-cache-dir* #f)
        (let ((out (%dwim-call-agy prompt-payload #f "low" "10s")))
          (assert-equal out (string-append "PROMPT_OK:" prompt-payload)
                        "%dwim-call-agy passes metacharacter prompt verbatim via argv")
          (assert (not (file-exists? sentinel))
                  "%dwim-call-agy never triggers shell execution")))
      (catch err
        (set! *dwim-cmd* saved-cmd)
        (set! *dwim-backend* saved-backend)
        (set! *dwim-cache-dir* saved-cache-dir)
        (remove-path! sandbox)
        (error err)))
    (set! *dwim-cmd* saved-cmd)
    (set! *dwim-backend* saved-backend)
    (set! *dwim-cache-dir* saved-cache-dir))

  ;; remove-path! cleans up recursively and is idempotent on missing paths (like rm -rf)
  (assert (remove-path! sandbox) "remove-path! returns #t when deleting existing directory")
  (assert (not (directory? sandbox)) "remove-path! removed directory recursively")
  (assert (remove-path! sandbox) "remove-path! is idempotent (#t) on nonexistent path"))

(println "PASS: test_dwim.scm")

