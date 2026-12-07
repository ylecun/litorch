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

(println "PASS: test_native.scm")
