;; tests/test_infix.scm — Tests for infix macro, curly-brace syntax {...}, and unquoted (infix ...)

(println "=== Running test_infix.scm ===")

;; 1. Expansion structure checks (infix-expand)
(assert-equal (infix-expand "(a+b)*c") '(* (+ a b) c) "basic expansion (a+b)*c")
(assert-equal (infix-expand "a + b * c") '(+ a (* b c)) "precedence * over +")
(assert-equal (infix-expand "a - b - c") '(- (- a b) c) "left-associative -")
(assert-equal (infix-expand "2**3**2") '(** 2 (** 3 2)) "right-associative **")
(assert-equal (infix-expand "-x**2") '(- (** x 2)) "unary - looser than ** on left")
(assert-equal (infix-expand "2**-3") '(** 2 (- 3)) "unary - allowed on RHS of **")
(assert-equal (infix-expand "W @ x + b") '(+ (@ W x) b) "matmul @ precedence")
(assert-equal (infix-expand "sin(x)**2 + cos(x)**2")
              '(+ (** (sin x) 2) (** (cos x) 2))
              "function calls and **")
(assert-equal (infix-expand "0 < x < 1") '(< 0 x 1) "same-op comparison chain")
(assert-equal (infix-expand "x.grad") '(x 'grad) "method/property access")
(assert-equal (infix-expand "x.to('float64)") '(x 'to 'float64) "method call with quoted symbol")
(assert-equal (infix-expand "x = a + b") '(set! x (+ a b)) "assignment")
(assert-equal (infix-expand "x += 2") '(set! x (+ x 2)) "compound assignment +=")
(assert-equal (infix-expand '((a + b) * c)) '(* (+ a b) c) "unquoted S-expr expand")

;; 2. String mode evaluation: (infix "...")
(let ((a 2) (b 3) (c 4))
  (assert-equal (infix "(a+b)*c") 20 "string (a+b)*c")
  (assert-equal (infix "a + b * c") 14 "string a + b * c")
  (assert-equal (infix "2**3**2") 512 "string 2**3**2")
  (assert-equal (infix "-b**2") -9 "string -b**2")
  (assert-near  (infix "2**-3") 0.125 1e-9 "string 2**-3")
  (assert-equal (infix "-7 // 3") -3 "string floor division //")
  (assert-equal (infix "-7 % 3") 2 "string Python modulo %")
  (assert-equal (infix "1 << 4 | 3") 19 "string bitwise << and |")
  (assert-equal (infix "0 < a < b < c") #t "string chained < true")
  (assert-equal (infix "0 <= a < 2") #f "string mixed comparison chain false")
  (assert-equal (infix "0 <= a < 3") #t "string mixed comparison chain true")
  (assert-equal (infix "a == 2 and b != 5") #t "string logical and")
  (assert-equal (infix "not (a == 9)") #t "string logical not")
  (assert-near  (infix ".5 + 1.5e1") 15.5 1e-9 "leading dot and scientific notation"))

;; 3. Curly-brace reader sugar: {...}
(let ((a 2) (b 3) (c 4))
  (assert-equal {(a+b)*c} 20 "curly {(a+b)*c}")
  (assert-equal {a + b * c} 14 "curly {a + b * c}")
  (assert-near  {sin(0.7)**2 + cos(0.7)**2} 1.0 1e-9 "curly trig identity")
  (assert-equal {max(a, b, c) - min(a, b, c)} 2 "curly multi-arg calls"))

;; 4. Lisp escapes ($ident and $(expr)) inside string & curly-brace infix
(let ((learning-rate 0.1)
      (base-val 10.0))
  (assert-near {$learning-rate * $base-val + $(+ 1.0 2.0)} 4.0 1e-9 "curly $ escapes"))

;; 5. Unquoted S-expression mode: (infix ...)
(let ((a 2) (b 3) (c 4) (learning-rate 0.5) (grad 4.0) (bias 1.0))
  (assert-equal (infix (a + b) * c) 20 "unquoted (a + b) * c")
  (assert-equal (infix a + b * c) 14 "unquoted a + b * c")
  (assert-near  (infix learning-rate * grad + bias) 3.0 1e-9 "unquoted hyphenated symbols")
  (assert-near  (infix (sin 0.7) ** 2 + (cos 0.7) ** 2) 1.0 1e-9 "unquoted nested prefix calls")
  (assert-equal (infix - a + b * c) 10 "unquoted unary -"))

;; 6. Full PyTorch Tensor integration (arithmetic, @, slicing, masking, methods, autograd)
(let ((W (tensor '((1.0 2.0) (3.0 4.0))))
      (x (tensor '(5.0 6.0)))
      (b (tensor '(10.0 20.0))))
  (assert-equal ({W @ x + b} '->list) '(27.0 59.0) "curly W @ x + b")
  (assert-equal {(W @ x + b).sum().item} 86.0 "curly chained methods .sum().item"))

(let ((t (tensor '(1 2 3 4 5 6) 'dtype 'int64)))
  (assert-equal ({t[1:5] * 2 + 1} '->list) '(5 7 9 11) "curly tensor slice + math")
  (assert-equal ({t[::-1]} '->list) '(6 5 4 3 2 1) "curly reverse slice")
  (assert-equal ({t[(t > 1) & (t < 5)]} '->list) '(2 3 4) "curly boolean mask indexing")
  (assert-equal ({t[~(t == 3)]} '->list) '(1 2 4 5 6) "curly negated mask indexing")
  (assert-equal ({t[0 <= t < 4]} '->list) '(1 2 3) "curly mixed comparison chain on tensor")
  ;; Curly infix inside bracket slice itself!
  (let ((i 1) (j 3))
    (assert-equal ((t [{i+1}:{j+2}]) '->list) '(3 4 5) "curly infix inside [...] slice")))

;; In-place slice assignment and variable assignment
(let ((w (tensor '((1.0 2.0 3.0) (4.0 5.0 6.0))))
      (acc 10))
  {acc += 5}
  (assert-equal acc 15 "curly compound assignment +=")
  {w[0, 1:3] = 99.0}
  (assert-equal ((w [0, :]) '->list) '(1.0 99.0 99.0) "curly tensor slice assignment"))

;; Autograd through curly-brace infix expression
(let* ((x (tensor '(1.0 2.0 3.0) 'requires-grad #t))
       (loss {(2.0*x**2 + 3.0*x + 1.0).sum()}))
  {loss.backward!()}
  (assert (tensor-allclose? {x.grad} (tensor '(7.0 11.0 15.0))) "autograd through curly infix"))

;; 7. Compile-time macro expansion inside VM-compiled function (zero runtime parsing!)
(define (quad a b c x)
  {a*x**2 + b*x + c})
(assert-equal (quad 2 3 1 5) 66 "VM-compiled curly quadratic on scalars")
(assert-equal ((quad 2.0 3.0 1.0 (tensor '(1.0 2.0 3.0))) '->list)
              '(6.0 15.0 28.0)
              "VM-compiled curly quadratic on tensors")

(println "PASS: test_infix.scm")
