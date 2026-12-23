;; Comprehensive Scheme & Lexical Binding Test Suite

(println "=== Running test_scheme.scm ===")

;; 1. Lexical scoping vs dynamic scoping
(define x 10)
(define (make-adder n)
  (lambda (y) (+ n y)))
(define add5 (make-adder 5))
(let ((n 999) (x 999))
  (assert-equal (add5 7) 12 "lexical capture ignores caller bindings")
  (assert-equal x 999 "inner let shadows outer binding"))
(assert-equal x 10 "outer binding untouched after let")

;; Classic lexical vs dynamic binding test
(define (get-x) x)
(let ((x 42))
  (assert-equal (get-x) 10 "procedure sees lexical x=10, not dynamic x=42"))

;; 2. Mutable lexical state via set!
(define (make-counter init)
  (let ((count init))
    (lambda (msg)
      (cond ((eq? msg 'inc) (set! count (+ count 1)) count)
            ((eq? msg 'get) count)
            (else (error "unknown msg"))))))

(define c1 (make-counter 0))
(define c2 (make-counter 100))
(assert-equal (c1 'inc) 1 "c1 inc 1")
(assert-equal (c1 'inc) 2 "c1 inc 2")
(assert-equal (c2 'inc) 101 "c2 independent state")
(assert-equal (c1 'get) 2 "c1 unaffected by c2")

;; 3. let, let*, letrec, named let
(assert-equal
  (let ((a 2) (b 3))
    (let ((a b) (b (+ a 10)))
      (list a b)))
  '(3 12)
  "parallel let evaluates all inits in outer scope")

(assert-equal
  (let* ((a 2) (b (+ a 3)) (c (* b 4)))
    (list a b c))
  '(2 5 20)
  "sequential let*")

;; Mutual recursion with letrec
(assert-equal
  (letrec ((my-even? (lambda (n) (if (= n 0) #t (my-odd? (- n 1)))))
           (my-odd?  (lambda (n) (if (= n 0) #f (my-even? (- n 1))))))
    (list (my-even? 10) (my-odd? 10) (my-even? 7) (my-odd? 7)))
  '(#t #f #f #t)
  "letrec mutual recursion")

;; Named let
(assert-equal
  (let fact ((n 10) (acc 1))
    (if (<= n 1) acc (fact (- n 1) (* acc n))))
  3628800
  "named let factorial")

;; 4. Proper Tail-Call Optimization (TCO) — 200,000 iterations must not overflow stack
(define (tco-sum n acc)
  (if (= n 0)
      acc
      (tco-sum (- n 1) (+ acc n))))
(assert-equal (tco-sum 200000 0) 20000100000 "TCO 200k recursive calls")

;; 5. Variadic, dotted, and curried define
(define (variadic a b . rest) (list a b rest))
(assert-equal (variadic 1 2 3 4 5) '(1 2 (3 4 5)) "dotted rest param")
(assert-equal (variadic 1 2) '(1 2 ()) "empty rest param")

(define ((curried-mul a) b) (* a b))
(assert-equal ((curried-mul 6) 7) 42 "curried define")

;; 6. Quasiquote, unquote, unquote-splicing, and macros
(define ys '(2 3 4))
(assert-equal `(1 ,@ys 5) '(1 2 3 4 5) "quasiquote splicing")
(assert-equal `(a ,(+ 1 2) `(b ,(+ 3 4))) '(a 3 (quasiquote (b (unquote (+ 3 4))))) "nested quasiquote")

(define-macro (my-let1 binding . body)
  `((lambda (,(car binding)) ,@body) ,(cadr binding)))
(assert-equal (my-let1 (z 21) (* z 2)) 42 "define-macro")

;; 7. cond (with =>), case, do, try/catch
(assert-equal
  (cond ((assq 'b '((a . 1) (b . 20))) => cdr)
        (else 0))
  20
  "cond => recipient")

(assert-equal
  (case (+ 1 2)
    ((1 2) 'small)
    ((3 4) 'medium)
    (else 'large))
  'medium
  "case dispatch")

(assert-equal
  (do ((i 0 (+ i 1))
       (s 0 (+ s i)))
      ((= i 10) s))
  45
  "do loop")

(assert-equal
  (try (/ 1 0)
       (catch err (string? err)))
  #t
  "try/catch catches runtime error")

;; 8. Data structures & higher-order functions
(assert-equal (map + '(1 2 3) '(10 20 30)) '(11 22 33) "multi-list map")
(assert-equal (filter even? (range 10)) '(0 2 4 6 8) "filter + range")
(assert-equal (fold-left + 0 (iota 10 1)) 55 "fold-left + iota")
(assert-equal (reduce + 0 (iota 10 1)) 55 "reduce alias of fold-left")
(assert-equal (reduce (lambda (acc x) (cons x acc)) '() '(1 2 3)) '(3 2 1) "reduce left-to-right order")

(define v #(10 20 30))
(vector-set! v 1 99)
(assert-equal (vector->list v) '(10 99 30) "vector mutation")

(define d (make-dict 'a 1 'b 2))
(dict-set! d 'c 3)
(assert-equal (dict-ref d 'c) 3 "dict set/ref")
(assert-equal (dict-length d) 3 "dict length")

;; 9. Search-path `load` (cwd -> current file dir -> *load-path*, optional .scm)
(assert (pair? (member "lib" *load-path*)) "*load-path* includes lib")
(assert (pair? (member "lib/nnlib" *load-path*)) "*load-path* includes lib/nnlib")
(assert (string? (resolve-load-path "nnlib")) "resolve-load-path finds nnlib without lib/ or .scm")
(assert (string? (resolve-load-path "sym")) "resolve-load-path finds sym package")
(assert (string? (resolve-load-path "data_mnist")) "resolve-load-path finds data_mnist in lib/nnlib/")

;; Verify nested current-file-dir lookup and addpath
(mkdir-p "/tmp/litorch_lp_test/sub")
(mkdir-p "/tmp/litorch_lp_extra")
(write-file "/tmp/litorch_lp_test/sub/sibling.scm" "(define *lp-sibling-val* 42)")
(write-file "/tmp/litorch_lp_test/sub/outer.scm" "(load \"sibling\") (define *lp-outer-val* (+ *lp-sibling-val* 1))")
(write-file "/tmp/litorch_lp_extra/custom_mod.scm" "(define *lp-custom-val* 99)")
(load "/tmp/litorch_lp_test/sub/outer.scm")
(assert-equal *lp-sibling-val* 42 "nested load resolves sibling in currently loading file's dir")
(assert-equal *lp-outer-val* 43 "outer file sees sibling definitions")
(addpath "/tmp/litorch_lp_extra")
(assert-equal (libload "custom_mod") #t "libload loads custom_mod via addpath")
(assert-equal *lp-custom-val* 99 "libload defines custom_mod binding")
(assert-equal (libload "custom_mod") #f "second libload is a no-op")
(assert-equal (import "custom_mod") #f "import aliases libload (already loaded)")
(shell-exec "rm -rf /tmp/litorch_lp_test /tmp/litorch_lp_extra")

;; Lush-style `for`, `for*`, `while`, and `repeat` loops
(let ((xs '()))
  (define r (for (i 1 5) (set! xs (cons i xs)) (* i 10)))
  (assert-equal (reverse xs) '(1 2 3 4 5) "for inclusive default step 1")
  (assert-equal r 50 "for returns last iteration value"))

(assert-equal (for (i 5 1) i) '() "for 0 iterations returns ()")

(let ((xs '()))
  (define r (for (i 0 10 2) (set! xs (cons i xs)) i))
  (assert-equal (reverse xs) '(0 2 4 6 8 10) "for positive step inclusive")
  (assert-equal r 10 "for positive step return value"))

(let ((xs '()))
  (define r (for (i 5 1 -1) (set! xs (cons i xs)) i))
  (assert-equal (reverse xs) '(5 4 3 2 1) "for negative step inclusive")
  (assert-equal r 1 "for negative step return value"))

(let ((xs '()))
  (for (x 0.0 1.0 0.25) (set! xs (cons x xs)))
  (assert-equal (reverse xs) '(0.0 0.25 0.5 0.75 1.0) "for supports float step"))

(let ((xs '()))
  (define r (for* (i 0 5) (set! xs (cons i xs)) i))
  (assert-equal (reverse xs) '(0 1 2 3 4) "for* exclusive default step")
  (assert-equal r 4 "for* return value"))

(let ((xs '()))
  (for* (i 5 0 -2) (set! xs (cons i xs)))
  (assert-equal (reverse xs) '(5 3 1) "for* exclusive negative step"))

(assert-equal (for* (i 5 5) i) '() "for* 0 iterations returns ()")

;; While loop (normal, 0 iterations, and return value)
(let ((i 0) (sum 0))
  (define r (while (< i 5) (set! i (+ i 1)) (set! sum (+ sum i)) sum))
  (assert-equal sum 15 "while loop accumulation")
  (assert-equal r 15 "while returns last body value"))
(assert-equal (while #f 123) '() "while 0 iterations returns ()")

;; Repeat loop
(let ((c 0))
  (define r (repeat 4 (set! c (+ c 1)) (* c c)))
  (assert-equal c 4 "repeat runs n times")
  (assert-equal r 16 "repeat returns last body value"))
(assert-equal (repeat 0 99) '() "repeat 0 iterations returns ()")

;; Hygiene, nested loops, single evaluation of end/step, closures capturing loop var, and VM compilation
(let ((end-calls 0) (step-calls 0))
  (define (get-end)  (set! end-calls (+ end-calls 1)) 4)
  (define (get-step) (set! step-calls (+ step-calls 1)) 2)
  (let ((acc 0))
    (for (i 0 (get-end) (get-step)) (set! acc (+ acc i)))
    (assert-equal acc 6 "for evaluates end and step once")
    (assert-equal end-calls 1 "end evaluated exactly once")
    (assert-equal step-calls 1 "step evaluated exactly once")))

(define (vm-loop-test n)
  (let ((s 0) (k 0))
    (for (i 1 n)
      (for* (j 0 2)
        (set! s (+ s i j))))
    (while (< k n)
      (set! k (+ k 1)))
    (list s k)))
(assert-equal (vm-loop-test 4) '(24 4) "nested for/for*/while inside VM-compiled function")

;; Closures capturing `for` loop variable get distinct per-iteration bindings
(let ((fns '()))
  (for (i 1 3)
    (set! fns (cons (lambda () i) fns)))
  (assert-equal (map (lambda (f) (f)) (reverse fns)) '(1 2 3)
                "closures capture distinct per-iteration for variable"))

;; Step = 0 raises error
(assert (try (begin (for (i 0 5 0) i) #f) (catch e #t)) "for step=0 throws error")

;; ==================== Global Symbol Protection ====================

;; Core macros, builtins, and special-form keywords are protected automatically at startup
(assert (protected? 'while)  "while is protected")
(assert (protected? 'for)    "for is protected")
(assert (protected? 'for*)   "for* is protected")
(assert (protected? 'repeat) "repeat is protected")
(assert (protected? 'if)     "if is protected")
(assert (protected? 'define) "define is protected")
(assert (protected? '+)      "+ is protected")
(assert (protected? 'car)    "car is protected")
(assert (protected? 'load)   "load is protected")
(assert (protected? 'import) "import is protected")
(assert (protected? 'tensor) "lazy-autoloaded tensor is protected")
(assert (not (protected? '*load-path*)) "earmuff dynamic var *load-path* remains mutable")
(assert (> (length (protected-symbols)) 100) "protected-symbols lists core protected bindings")

;; Attempting to trash core globals via define / set! / setq / define-macro / define-class raises error
(assert (try (begin (eval '(define while 42)) #f)              (catch e #t)) "cannot define while")
(assert (try (begin (eval '(set! while 42)) #f)                (catch e #t)) "cannot set! while")
(assert (try (begin (eval '(setq for 10)) #f)                  (catch e #t)) "cannot setq for")
(assert (try (begin (eval '(define (for* x) x)) #f)            (catch e #t)) "cannot redefine for* as fn")
(assert (try (begin (eval '(define-macro (repeat x) x)) #f)    (catch e #t)) "cannot redefine repeat macro")
(assert (try (begin (eval '(define-class while () )) #f)       (catch e #t)) "cannot redefine while as class")
(assert (try (begin (eval '(define if 123)) #f)                (catch e #t)) "cannot define syntax keyword if")
(assert (try (begin (eval '(set! if 123)) #f)                  (catch e #t)) "cannot set! syntax keyword if")
(assert (try (begin (eval '(define + 999)) #f)                 (catch e #t)) "cannot redefine +")
(assert (try (begin (eval '(set! car 999)) #f)                 (catch e #t)) "cannot set! car")
;; Even inside a local scope, mutating a protected global is blocked!
(assert (try (begin (let ((x 1)) (set! while x)) #f)           (catch e #t)) "cannot set! protected global from inside let")
;; Hardwired core syntax keywords cannot be unprotected
(assert (try (begin (unprotect! 'if) #f)                       (catch e #t)) "cannot unprotect core syntax keyword if")
(assert (try (begin (unprotect! 'define) #f)                   (catch e #t)) "cannot unprotect core syntax keyword define")

;; Local lexical shadowing (let / lambda) still works without touching protected globals!
(assert-equal (let ((min 10) (max 20)) (+ min max)) 30 "local let shadowing of builtin names still works")
(assert-equal ((lambda (list) (* list 2)) 21) 42 "local lambda param shadowing still works")
;; And global while / for / + remain completely intact after failed trashing attempts!
(let ((s 0))
  (for (i 1 4) (set! s (+ s i)))
  (assert-equal s 10 "for and + remain intact after blocked redefinitions"))

;; User-defined constants via define-constant, protect!, unprotect!
(define-constant *test-const-val* 31415 "Test protected constant")
(assert (protected? '*test-const-val*) "define-constant protects symbol")
(assert (try (begin (eval '(define *test-const-val* 0)) #f) (catch e #t)) "cannot redefine define-constant")
(assert (try (begin (set! *test-const-val* 0) #f)           (catch e #t)) "cannot set! define-constant")
(unprotect! '*test-const-val*)
(assert (not (protected? '*test-const-val*)) "unprotect! clears protection")
(set! *test-const-val* 27182)
(assert-equal *test-const-val* 27182 "unprotected symbol can be mutated")
(protect! '*test-const-val*)
(assert (try (begin (set! *test-const-val* 0) #f) (catch e #t)) "re-protected symbol blocks mutation again")

;; ==================== VM GlobalCache Shadowing Invalidation ====================
(define *vm-cache-shadow-var* 'from-root)
(let ((mod (%make-module "shadow_test" "")))
  ;; Define a VM-compiled reader inside `mod` that initially resolves `*vm-cache-shadow-var*` from root_env
  (eval '(define (read-shadowed) *vm-cache-shadow-var*) mod)
  (assert-equal ((module-ref mod 'read-shadowed)) 'from-root
                "VM global cache initially resolves binding from parent root env")
  ;; Now define a local shadowing binding inside `mod` — must invalidate the inline cache!
  (eval '(define *vm-cache-shadow-var* 'from-module) mod)
  (assert-equal ((module-ref mod 'read-shadowed)) 'from-module
                "VM global cache invalidates cleanly when child module shadows parent binding")
  ;; Mutating the shadowed local binding stays reflected
  (eval '(set! *vm-cache-shadow-var* 'updated-module) mod)
  (assert-equal ((module-ref mod 'read-shadowed)) 'updated-module
                "VM global cache reflects set! on shadowed binding")
  (assert-equal *vm-cache-shadow-var* 'from-root
                "root binding remains unchanged"))

;; ==================== Checked int64 Overflow -> Float Promotion (No UB) ====================
(let* ((i64-max 9223372036854775807)
       (i64-min (- (- 9223372036854775807) 1))
       (is-flt?      (lambda (v) (and (real? v) (not (integer? v)))))
       ;; Compiled VM functions exercising ADD2, SUB2, MUL2, DIV2, NEG1, ADD_IMM, SUB_IMM, ADD_LOCAL_IMM, SUB_LOCAL_IMM, ADD_LOCAL_LOCAL
       (vm-add2      (lambda (a b) (+ a b)))
       (vm-sub2      (lambda (a b) (- a b)))
       (vm-mul2      (lambda (a b) (* a b)))
       (vm-div2      (lambda (a b) (/ a b)))
       (vm-neg1      (lambda (a) (- a)))
       (vm-add-imm   (lambda (a) (+ a 1)))
       (vm-sub-imm   (lambda (a) (- a 1)))
       (vm-add-ll    (lambda (a b) (let ((x a) (y b)) (+ x y)))))
  (assert (and (is-flt? (vm-add2 i64-max 1)) (> (vm-add2 i64-max 1) 9.0e18))
          "VM ADD2 promotes int64 overflow to positive float")
  (assert (and (is-flt? (vm-sub2 i64-min 1)) (< (vm-sub2 i64-min 1) -9.0e18))
          "VM SUB2 promotes int64 underflow to negative float")
  (assert (and (is-flt? (vm-mul2 10000000000 10000000000)) (> (vm-mul2 10000000000 10000000000) 9.9e19))
          "VM MUL2 promotes int64 overflow to float")
  (assert (and (is-flt? (vm-div2 i64-min -1)) (> (vm-div2 i64-min -1) 9.0e18))
          "VM DIV2 promotes INT64_MIN / -1 to positive float")
  (assert (and (is-flt? (vm-neg1 i64-min)) (> (vm-neg1 i64-min) 9.0e18))
          "VM NEG1 promotes -INT64_MIN to positive float")
  (assert (and (is-flt? (vm-add-imm i64-max)) (> (vm-add-imm i64-max) 9.0e18))
          "VM ADD_LOCAL_IMM promotes int64 overflow to float")
  (assert (and (is-flt? (vm-sub-imm i64-min)) (< (vm-sub-imm i64-min) -9.0e18))
          "VM SUB_LOCAL_IMM promotes int64 underflow to float")
  (assert (and (is-flt? (vm-add-ll i64-max i64-max)) (> (vm-add-ll i64-max i64-max) 1.8e19))
          "VM ADD_LOCAL_LOCAL promotes int64 overflow to float")
  ;; Variadic builtin paths (applied via `apply`)
  (assert (and (is-flt? (apply + (list i64-max 1 1))) (> (apply + (list i64-max 1 1)) 9.0e18))
          "builtin + promotes int64 overflow to float")
  (assert (and (is-flt? (apply * (list 10000000000 10000000000))) (> (apply * (list 10000000000 10000000000)) 9.9e19))
          "builtin * promotes int64 overflow to float")
  (assert (and (is-flt? (abs i64-min)) (> (abs i64-min) 9.0e18))
          "builtin abs promotes INT64_MIN to positive float")
  (assert (and (is-flt? (quotient i64-min -1)) (> (quotient i64-min -1) 9.0e18))
          "builtin quotient promotes INT64_MIN / -1 to positive float")
  (assert-equal (remainder i64-min -1) 0 "builtin remainder INT64_MIN % -1 == 0")
  (assert-equal (modulo i64-min -1) 0 "builtin modulo INT64_MIN mod -1 == 0"))

;; Lazy PyTorch loading works seamlessly and keeps tensor protected after loading!
(when (or (file-exists? "build/liblitorch_torch.so")
          (file-exists? "build/liblitorch_torch.dylib")
          (file-exists? "build/litorch_torch.dll"))
  (let ((t (tensor '(1.0 2.0 3.0))))
    (assert-equal (t 'shape) '(3) "lazy PyTorch autoload replaces stub cleanly")
    (assert (protected? 'tensor) "tensor stays protected after PyTorch loads")
    (assert (try (begin (set! tensor 42) #f) (catch e #t)) "cannot set! tensor after PyTorch loads"))
  (assert (try (begin (eval '(define tensor 42)) #f) (catch e #t)) "cannot redefine tensor at top-level after PyTorch loads"))

(println "PASS: test_scheme.scm")
