;; Reference-Counting Garbage Collector Verification Suite

(println "=== Running test_gc.scm ===")

;; Disable automatic cycle collection during pure refcount determinism tests
(gc-set-auto-cycle! #f)

;; 1. Exact reference count inspection
(define pair1 (cons 1 2))
(assert-equal (rc-count pair1) 1 "fresh cons has refcount 1")
(define pair2 pair1)
(assert-equal (rc-count pair1) 2 "aliasing increments refcount to 2")
(set! pair2 '())
(assert-equal (rc-count pair1) 1 "dropping alias immediately decrements refcount to 1")
(set! pair1 '())

;; Immediate values (ints, bools, floats, nil) allocate ZERO heap objects
(assert-equal (rc-count 12345) 0 "immediate int has rc 0")
(assert-equal (rc-count 3.14) 0 "immediate float has rc 0")
(assert-equal (rc-count #t) 0 "immediate bool has rc 0")

;; Helper to measure exact live object delta inside a stable closure frame
(define (live-count) (dict-ref (gc-stats) 'live-objects))
(define (free-count) (dict-ref (gc-stats) 'total-frees))

;; 2. Immediate deterministic reclamation of tensors and lists (no GC pause!)
(define (test-immediate-reclaim)
  (gc-collect-cycles)
  (let ((base-live 0) (base-frees 0))
    (set! base-live (live-count))
    (set! base-frees (free-count))
    (let ((big-t (tensor-zeros '(256 256)))
          (lst   (range 1000)))
      (assert (>= (live-count) (+ base-live 1001))
              "live objects increased while tensor and 1000-element list are in scope")
      (assert-equal (rc-count big-t) 1 "tensor refcount is 1"))
    ;; The instant inner `let` exits, ALL 1000 cons cells + big tensor + Env frame are immediately freed!
    (assert-equal (live-count) base-live
                  "immediate deterministic reclamation back to exact baseline")
    (assert (>= (free-count) (+ base-frees 1001))
            "all temporary objects immediately freed")))

(test-immediate-reclaim)

;; 3. Deep list destruction (iterative free worklist — no C++ stack overflow on 50k cons cells)
(define (test-deep-list)
  (let ((base 0))
    (set! base (live-count))
    (let ((deep (range 50000)))
      (assert-equal (length deep) 50000 "built 50,000-element list"))
    (assert-equal (live-count) base "50,000-element list freed iteratively without leak")))

(test-deep-list)

;; 4. Constant memory across 100,000 tail calls
(define (test-tco-memory)
  (gc-collect-cycles)
  (let ((base 0))
    (set! base (live-count))
    (let loop ((i 0) (acc 0))
      (if (< i 100000)
          (loop (+ i 1) (+ acc i))
          acc))
    ;; Collect the single named-let loop closure cycle
    (gc-collect-cycles)
    (assert-equal (live-count) base "100k tail calls leak zero objects")))

(test-tco-memory)

;; 5. Cycle collection for circular pairs (set-cdr!) and recursive letrec closures holding tensors
(define (test-cycle-collection)
  (gc-collect-cycles)
  (let ((base 0))
    (set! base (live-count))
    ;; Circular pair cycle: a -> b -> a, plus an attached PyTorch tensor
    (let ((a (cons (tensor-ones '(4 4)) '()))
          (b (cons 'hello '())))
      (set-cdr! a b)
      (set-cdr! b a)
      #t)
    ;; Local recursive letrec closure cycle capturing a PyTorch tensor
    (letrec ((t (tensor-randn '(8 8)))
             (f (lambda (n) (if (= n 0) (t 'numel) (f (- n 1))))))
      (assert-equal (f 5) 64 "local letrec closure works"))
    ;; Without cycle collection, those cycles are buffered in the purple list
    (assert (> (live-count) base) "cycles retained before cycle collection")
    (let ((freed (gc-collect-cycles)))
      (assert (> freed 0) "cycle collector reclaimed cyclic garbage"))
    (assert-equal (live-count) base
                  "all cycles AND attached tensors reclaimed back to exact baseline")))

(test-cycle-collection)

;; 6. Re-enable auto cycle collection
(gc-set-auto-cycle! #t)
(println "GC stats:" (gc-stats))
(println "PASS: test_gc.scm")
