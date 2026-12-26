;; Fibonacci Benchmark:
;;   1) LiTorch Bytecode VM (plain Scheme)
;;   2) LiTorch `define-native` (typed Scheme -> compiled C++17 -O3 -march=native)
;;   3) LiTorch `define-native` + `c-inline` (embedded raw C++17)

;; --- 1. Bytecode VM ---
(define (fib-rec n)
  "Naive recursive Fibonacci (Bytecode VM)."
  (if (< n 2)
      n
      (+ (fib-rec (- n 1)) (fib-rec (- n 2)))))

(define (fib-iter n)
  "Tail-recursive O(n) Fibonacci (Bytecode VM)."
  (let loop ((i n) (a 0) (b 1))
    (if (= i 0)
        a
        (loop (- i 1) b (+ a b)))))

;; --- 2. Lush-style Native C++17 Transpiler (define-native) ---
(define-native (fib-rec-native (n int64) -> int64)
  "Naive recursive Fibonacci compiled to native C++17 (-O3 -march=native)."
  (if (< n 2)
      n
      (+ (fib-rec-native (- n 1)) (fib-rec-native (- n 2)))))

(define-native (fib-iter-native-batch (n int64) (reps int64) -> int64)
  "Iterative O(n) Fibonacci repeated reps times in native C++17."
  (let (((last int64) 0))
    (for (k 0 reps)
      (let (((a int64) 0) ((b int64) 1))
        (for (i 0 n)
          (let ((tmp (+ a b)))
            (setq a b b tmp)))
        (setq last a)))
    last))

;; --- 3. Inline C++17 inside Scheme (define-native + c-inline) ---
(define-native (fib-rec-cpp (n int64) -> int64)
  "Naive recursive Fibonacci using raw inline C++17 (`c-inline`)."
  (c-inline
    "([](int64_t x) {
       struct S {
         static int64_t f(int64_t k) { return k < 2 ? k : f(k - 1) + f(k - 2); }
       };
       return S::f(x);
     })(v_n)"))

(define-native (fib-iter-cpp-batch (n int64) (reps int64) -> int64)
  "Iterative O(n) Fibonacci repeated reps times using raw inline C++17 (`c-inline`)."
  (let (((last int64) 0))
    (c-inline "
      for (int64_t k = 0; k < v_reps; ++k) {
        int64_t a = 0, b = 1;
        for (int64_t i = 0; i < v_n; ++i) {
          int64_t tmp = a + b;
          a = b;
          b = tmp;
        }
        v_last = a;
      }")
    last))

;; --- Run Benchmarks ---
(define t0 (time-ms))
(define r1 (fib-rec 30))
(define t1 (time-ms))

(define t2 (time-ms))
(define r2
  (let loop ((k 10000) (last 0))
    (if (= k 0)
        last
        (loop (- k 1) (fib-iter 80)))))
(define t3 (time-ms))

(define t4 (time-ms))
(define r3 (fib-rec-native 30))
(define t5 (time-ms))

(define t6 (time-ms))
(define r4 (fib-iter-native-batch 80 10000))
(define t7 (time-ms))

(define t8 (time-ms))
(define r5 (fib-rec-cpp 30))
(define t9 (time-ms))

(define t10 (time-ms))
(define r6 (fib-iter-cpp-batch 80 10000))
(define t11 (time-ms))

(assert-equal r1 r3 "recursive native result matches VM")
(assert-equal r1 r5 "recursive c-inline result matches VM")
(assert-equal r2 r4 "iterative native result matches VM")
(assert-equal r2 r6 "iterative c-inline result matches VM")

(println (format "LiTorch VM       fib-rec(30)          = ~a  (~a ms)" r1 (- t1 t0)))
(println (format "LiTorch Native   fib-rec(30)          = ~a  (~a ms)" r3 (- t5 t4)))
(println (format "LiTorch c-inline fib-rec(30)          = ~a  (~a ms)" r5 (- t9 t8)))
(println (format "LiTorch VM       fib-iter(80) x10,000 = ~a  (~a ms)" r2 (- t3 t2)))
(println (format "LiTorch Native   fib-iter(80) x10,000 = ~a  (~a ms)" r4 (- t7 t6)))
(println (format "LiTorch c-inline fib-iter(80) x10,000 = ~a  (~a ms)" r6 (- t11 t10)))
