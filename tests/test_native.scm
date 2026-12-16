;; Lush-Style C/C++ Transpiler (`define-native`) Test Suite

(println "=== Running test_native.scm ===")

;; 1. Simple recursive scalar function with docstring
(define-native (fib-native (n int64) -> int64)
  "Native C-compiled recursive Fibonacci."
  (if (< n 2)
      n
      (+ (fib-native (- n 1)) (fib-native (- n 2)))))

(assert-equal (fib-native 0) 0 "fib-native 0")
(assert-equal (fib-native 10) 55 "fib-native 10")
(assert-equal (fib-native 25) 75025 "fib-native 25")
(assert-equal (doc fib-native) "Native C-compiled recursive Fibonacci." "docstring attached to native fn")
(assert (string? (c-source-string 'fib-native)) "c-source-string recorded")

;; 2. Iterative while / for loops, let, setq, cond, and math library
(define-native (sum-squares (n int64) -> int64)
  "Sum of i^2 for 0 <= i < n."
  (let (((acc int64) 0))
    (for (i 0 n)
      (setq acc (+ acc (* i i))))
    acc))

(assert-equal (sum-squares 10) 285 "for loop sum-squares(10)")

(define-native (newton-sqrt (x double) -> double)
  "Compute sqrt(x) via Newton's method."
  (let (((g double) (* 0.5 x))
        ((i int64) 0))
    (while (< i 20)
      (setq g (* 0.5 (+ g (/ x g)))
            i (+ i 1)))
    g))

(assert-near (newton-sqrt 2.0) (sqrt 2.0) 1e-12 "while loop Newton sqrt")

;; 3. Mutually recursive functions compiled into one .so module
(define-native-module
  ((nat-even? (n int64) -> bool)
   "Return #t if non-negative n is even."
   (if (= n 0) #t (nat-odd? (- n 1))))
  ((nat-odd? (n int64) -> bool)
   "Return #t if non-negative n is odd."
   (if (= n 0) #f (nat-even? (- n 1)))))

(assert-equal (nat-even? 100) #t "mutual recursion nat-even?")
(assert-equal (nat-odd? 101) #t "mutual recursion nat-odd?")
(assert-equal (nat-even? 101) #f "mutual recursion nat-even? false")

;; 4. Lush-style inline C++ escape hatch (`c-inline`)
(define-native (popcount64 (x int64) -> int64)
  "Count set bits using GCC __builtin_popcountll."
  (c-inline "__builtin_popcountll(static_cast<unsigned long long>(v_x))"))

(assert-equal (popcount64 255) 8 "c-inline popcount(255) = 8")
(assert-equal (popcount64 1023) 10 "c-inline popcount(1023) = 10")

;; 5. Zero-copy SIMD-vectorized PyTorch Tensor kernel!
(define-native (native-saxpy! (a float32) (x tensor) (y tensor) -> void)
  "In-place y[i] += a * x[i] on contiguous float32 PyTorch tensors."
  (let ((px (tensor-data-f32 x))
        (py (tensor-data-f32 y))
        (n  (tensor-numel x)))
    (for (i 0 n)
      (aset! py i (+ (aref py i) (* a (aref px i)))))))

(define tx (tensor '(1.0 2.0 3.0 4.0) 'dtype 'float32))
(define ty (tensor '(10.0 20.0 30.0 40.0) 'dtype 'float32))
(native-saxpy! 2.5 tx ty)
(assert-equal (tensor-allclose? ty (tensor '(12.5 25.0 37.5 50.0) 'dtype 'float32)) #t
              "native-saxpy! mutated PyTorch tensor in-place")

;; 6. Native function creating and returning a new PyTorch Tensor
(define-native (native-relu-add (a tensor) (b tensor) -> tensor)
  "Elementwise max(0, a + b) returning a new float32 PyTorch tensor."
  (let* ((n (tensor-numel a))
         (out (tensor-zeros-f32 n))
         (pa (tensor-data-f32 a))
         (pb (tensor-data-f32 b))
         (po (tensor-data-f32 out)))
    (for (i 0 n)
      (let ((s (+ (aref pa i) (aref pb i))))
        (aset! po i (if (> s (float32 0.0)) s (float32 0.0)))))
    out))

(define res-t (native-relu-add (tensor '(-2.0 1.0 -0.5 3.0) 'dtype 'float32)
                               (tensor '(1.0 2.0 0.5 -1.0) 'dtype 'float32)))
(assert-equal (tensor-allclose? res-t (tensor '(0.0 3.0 0.0 2.0) 'dtype 'float32)) #t
              "native-relu-add returns new PyTorch tensor")

;; 7. Differentiable custom C++ kernel via define-native-autograd (single tensor input)
(define-native-autograd (native-cube (x tensor) -> tensor)
  "Compute x^3 with custom C++ forward and backward loops."
  (forward
    (let* ((xc  (tensor-contiguous x))
           (n   (tensor-numel xc))
           (out (tensor-empty-like xc))
           (px  (tensor-data-f32 xc))
           (po  (tensor-data-f32 out)))
      (for (i 0 n)
        (let ((v (aref px i)))
          (aset! po i (* v v v))))
      out))
  (backward (grad-out)
    (let* ((xc (tensor-contiguous x))
           (gc (tensor-contiguous grad-out))
           (n  (tensor-numel xc))
           (gx (tensor-empty-like xc))
           (px (tensor-data-f32 xc))
           (pg (tensor-data-f32 gc))
           (po (tensor-data-f32 gx)))
      (for (i 0 n)
        (let ((v (aref px i)))
          (aset! po i (* (aref pg i) (float32 3.0) v v))))
      gx)))

(let* ((x (tensor '(1.0 2.0 3.0) 'dtype 'float32 'requires-grad #t))
       (y (native-cube x))
       (loss (tensor-sum y)))
  (assert (tensor-allclose? y (tensor '(1.0 8.0 27.0))) "native-cube forward")
  (assert (y 'grad-fn?) "native-cube output has grad_fn")
  (loss 'backward!)
  (assert (tensor-allclose? (x 'grad) (tensor '(3.0 12.0 27.0))) "native-cube backward"))
(assert (string? (c-source-string 'native-cube)) "c-source-string works for define-native-autograd")

;; 8. define-native-autograd with multiple tensors + scalar parameter + (save out)
(define-native-autograd (native-scaled-mul (a tensor) (b tensor) (scale float64) -> tensor)
  "Compute scale * a * b with custom C++ forward and backward."
  (save a b)
  (forward
    (let* ((ac  (tensor-contiguous a))
           (bc  (tensor-contiguous b))
           (n   (tensor-numel ac))
           (out (tensor-empty-like ac))
           (pa  (tensor-data-f32 ac))
           (pb  (tensor-data-f32 bc))
           (po  (tensor-data-f32 out))
           (s   (float32 scale)))
      (for (i 0 n)
        (aset! po i (* s (aref pa i) (aref pb i))))
      out))
  (backward (go)
    (let* ((ac (tensor-contiguous a))
           (bc (tensor-contiguous b))
           (gc (tensor-contiguous go))
           (n  (tensor-numel ac))
           (ga (tensor-empty-like ac))
           (gb (tensor-empty-like bc))
           (pa (tensor-data-f32 ac))
           (pb (tensor-data-f32 bc))
           (pg (tensor-data-f32 gc))
           (pga (tensor-data-f32 ga))
           (pgb (tensor-data-f32 gb))
           (s  (float32 scale)))
      (for (i 0 n)
        (let ((g (aref pg i)))
          (aset! pga i (* g s (aref pb i)))
          (aset! pgb i (* g s (aref pa i)))))
      (grads ga gb))))

(let* ((a (tensor '(1.0 2.0 3.0) 'requires-grad #t))
       (b (tensor '(4.0 5.0 6.0) 'requires-grad #t))
       (y (native-scaled-mul a b 2.5))
       (loss (tensor-sum y)))
  (assert (tensor-allclose? y (tensor '(10.0 25.0 45.0))) "native-scaled-mul forward")
  (loss 'backward!)
  (assert (tensor-allclose? (a 'grad) (tensor '(10.0 12.5 15.0))) "native-scaled-mul grad a")
  (assert (tensor-allclose? (b 'grad) (tensor '(2.5 5.0 7.5))) "native-scaled-mul grad b"))

;; 9. define-native-autograd saving `out` (forward output) for exp-like derivative
(define-native-autograd (native-fast-exp (x tensor) -> tensor)
  "Compute exp(x) saving only `out` for backward (d/dx exp(x) = out)."
  (save out)
  (forward
    (let* ((xc  (tensor-contiguous x))
           (n   (tensor-numel xc))
           (out (tensor-empty-like xc))
           (px  (tensor-data-f32 xc))
           (po  (tensor-data-f32 out)))
      (for (i 0 n)
        (aset! po i (float32 (exp (float64 (aref px i))))))
      out))
  (backward (go)
    (let* ((oc (tensor-contiguous out))
           (gc (tensor-contiguous go))
           (n  (tensor-numel oc))
           (gx (tensor-empty-like oc))
           (po (tensor-data-f32 oc))
           (pg (tensor-data-f32 gc))
           (px (tensor-data-f32 gx)))
      (for (i 0 n)
        (aset! px i (* (aref pg i) (aref po i))))
      gx)))

(let* ((x (tensor '(0.0 1.0 2.0) 'requires-grad #t))
       (y (native-fast-exp x)))
  ((tensor-sum y) 'backward!)
  (assert (tensor-allclose? (x 'grad) (exp (tensor '(0.0 1.0 2.0))) 1e-5 1e-5)
          "native-fast-exp backward using saved `out`"))

;; 10. Bridging existing define-native kernels with (autograd-function fwd bwd)
(define-native (sq-fwd-raw (x tensor) -> tensor)
  (let* ((xc (tensor-contiguous x))
         (n  (tensor-numel xc))
         (out (tensor-empty-like xc))
         (px (tensor-data-f32 xc))
         (po (tensor-data-f32 out)))
    (for (i 0 n) (aset! po i (* (aref px i) (aref px i))))
    out))

(define-native (sq-bwd-raw (go tensor) (x tensor) -> tensor)
  (let* ((xc (tensor-contiguous x))
         (gc (tensor-contiguous go))
         (n  (tensor-numel xc))
         (gx (tensor-empty-like xc))
         (px (tensor-data-f32 xc))
         (pg (tensor-data-f32 gc))
         (po (tensor-data-f32 gx)))
    (for (i 0 n) (aset! po i (* (float32 2.0) (aref pg i) (aref px i))))
    gx))

(define native-square
  (autograd-function
    (lambda (ctx x)
      (autograd-save! ctx x)
      (sq-fwd-raw x))
    (lambda (ctx go)
      (sq-bwd-raw go (car (autograd-saved ctx))))))

(let* ((x (tensor '(2.0 -3.0 4.0) 'requires-grad #t))
       (y (native-square x)))
  (assert (tensor-allclose? y (tensor '(4.0 9.0 16.0))) "autograd-function + define-native forward")
  ((tensor-sum y) 'backward!)
  (assert (tensor-allclose? (x 'grad) (tensor '(4.0 -6.0 8.0))) "autograd-function + define-native backward"))

(println "PASS: test_native.scm")
