;; Fibonacci Benchmark: LiTorch Bytecode VM vs LiTorch Native C-Transpiler

;; --- Bytecode VM ---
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

;; --- Lush-style Native C++ Transpiler ---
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

(assert-equal r1 r3 "recursive results match")
(assert-equal r2 r4 "iterative results match")

(println (format "LiTorch VM     fib-rec(30)          = ~a  (~a ms)" r1 (- t1 t0)))
(println (format "LiTorch Native fib-rec(30)          = ~a  (~a ms)" r3 (- t5 t4)))
(println (format "LiTorch VM     fib-iter(80) x10,000 = ~a  (~a ms)" r2 (- t3 t2)))
(println (format "LiTorch Native fib-iter(80) x10,000 = ~a  (~a ms)" r4 (- t7 t6)))
