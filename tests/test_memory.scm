;; tests/test_memory.scm — Comprehensive Unit Tests for AssociativeMemory (lib/nnlib/memory.scm)
(println "=== Running test_memory.scm ===")

(torch-manual-seed! 42)
(import "nnlib")

(define (assert-true cond msg)
  (when (not cond)
    (error (string-append "ASSERT FAILED: " msg))))

(define (max-abs-diff a b)
  ((((- a b) 'abs) 'max) 'item))

(define (has-nan? t)
  (let ((vals ((t 'reshape (list -1)) '->list)))
    (any (lambda (v) (not (= v v))) vals)))

;; ----------------------------------------------------------------------------
;; 1. Exact formula & shape handling (1D, 2D, 3D queries)
;; ----------------------------------------------------------------------------
(let* ((K (tensor '((1.0 0.0 0.0)
                    (0.0 1.0 0.0)
                    (0.0 0.0 1.0)
                    (-1.0 0.0 0.0)) 'dtype 'float32))
       (V (tensor '((10.0 1.0)
                    (20.0 2.0)
                    (30.0 3.0)
                    (40.0 4.0)) 'dtype 'float32))
       (mem (AssociativeMemory 'from-tensors K V
              'similarity 'dot 'normalization 'softmax 'temperature 0.05)))
  (assert-equal (mem 'size) 4 "memory size")
  (assert-equal (mem 'key-dim) 3 "key-dim")
  (assert-equal (mem 'value-dim) 2 "value-dim")

  ;; 1D query -> 1D output
  (let ((y1 (mem (tensor '(0.0 1.0 0.0) 'dtype 'float32))))
    (assert-equal (y1 'shape) '(2) "1D output shape")
    (assert-near ((y1 'select 0 0) 'item) 20.0 1e-4 "1D exact recall v0")
    (assert-near ((y1 'select 0 1) 'item) 2.0  1e-4 "1D exact recall v1"))

  ;; 2D query -> 2D output + manual check y = softmax(q @ K^T / tau) @ V
  (let* ((q2 (tensor '((1.0 0.0 0.0) (0.0 0.0 1.0)) 'dtype 'float32))
         (ret (mem 'retrieve q2))
         (y2  (dict-ref ret 'output))
         (w2  (dict-ref ret 'weights))
         (ref-w (nn-softmax (/ (@ q2 (K 't)) 0.05) -1))
         (ref-y (@ ref-w V)))
    (assert-equal (y2 'shape) '(2 2) "2D output shape")
    (assert-equal (w2 'shape) '(2 4) "2D weights shape")
    (assert-true (< (max-abs-diff w2 ref-w) 1e-5) "2D weights match exact formula")
    (assert-true (< (max-abs-diff y2 ref-y) 1e-4) "2D output matches exact formula"))

  ;; 3D sequence query [B, T, Dk] -> [B, T, Dv]
  (let* ((q3 (tensor-randn '(2 5 3)))
         (ret (mem 'retrieve q3)))
    (assert-equal ((dict-ref ret 'output) 'shape) '(2 5 2) "3D output shape")
    (assert-equal ((dict-ref ret 'weights) 'shape) '(2 5 4) "3D weights shape")))

;; ----------------------------------------------------------------------------
;; 2. All similarity measures: dense vs batched parity + custom lambda
;; ----------------------------------------------------------------------------
(let* ((q (tensor-randn '(6 8)))
       (K (tensor-randn '(12 8)))
       (idx ((tensor-arange 0 12 'dtype 'int64) 'reshape '(1 12)))
       (idx-b (idx 'expand '(6 12)))
       (k-batched (nn-embedding idx-b K))) ; [6, 12, 8]
  (for-each
    (lambda (sim)
      (let ((sd (mem-similarity-dense q K sim 'sigma 1.5))
            (sb (mem-similarity-batched q k-batched sim 'sigma 1.5)))
        (assert-equal (sd 'shape) '(6 12) (format "sim ~a dense shape" sim))
        (assert-equal (sb 'shape) '(6 12) (format "sim ~a batched shape" sim))
        (assert-true (< (max-abs-diff sd sb) 1e-4)
                     (format "sim ~a dense vs batched parity" sim))))
    '(scaled-dot dot cosine neg-l2 neg-l2-sq rbf neg-l1))

  ;; Custom similarity function (negative L4 norm / polynomial kernel (q.k + 1)^2)
  (let* ((poly-sim (lambda (qa kb)
                     (let ((dp (if (= (kb 'ndim) 2)
                                   (@ qa (kb 't))
                                   ((* qa kb) 'sum -1))))
                       (* (+ dp 1.0) (+ dp 1.0)))))
         (sd (mem-similarity-dense q K poly-sim))
         (sb (mem-similarity-batched q k-batched poly-sim)))
    (assert-true (< (max-abs-diff sd sb) 1e-4) "custom similarity dense vs batched parity")))

;; ----------------------------------------------------------------------------
;; 3. Normalization schemes: exact math, simplex sums, sparsity & STE gradients
;; ----------------------------------------------------------------------------
;; Hand-checked Sparsemax: scores = [3.0, 1.0, 0.0] -> tau = 2.0 -> [1.0, 0.0, 0.0]
;; scores = [2.0, 1.5, -1.0] -> support k=2: (2+1.5-1)/2 = 1.25 -> [0.75, 0.25, 0.0]
(let* ((s1 (tensor '((3.0 1.0 0.0) (2.0 1.5 -1.0)) 'dtype 'float32))
       (w1 (mem-sparsemax s1)))
  (assert-near (((w1 'select 0 0) 'select 0 0) 'item) 1.0  1e-5 "sparsemax row0[0]")
  (assert-near (((w1 'select 0 0) 'select 0 1) 'item) 0.0  1e-5 "sparsemax row0[1] exact zero")
  (assert-near (((w1 'select 0 1) 'select 0 0) 'item) 0.75 1e-5 "sparsemax row1[0]")
  (assert-near (((w1 'select 0 1) 'select 0 1) 'item) 0.25 1e-5 "sparsemax row1[1]")
  (assert-near (((w1 'select 0 1) 'select 0 2) 'item) 0.0  1e-5 "sparsemax row1[2] exact zero"))

;; Hand-checked 1.5-Entmax: z = 0.5*scores; for scores=[10.0, 9.0, 0.0] -> z=[5.0, 4.5, 0.0]
;; k=2 -> mu=4.75, var=0.0625, theta=4.75 - sqrt(0.4375) = 4.088562 -> p^2 = [0.83072, 0.16928, 0.0]
(let* ((s2 (tensor '((10.0 9.0 0.0) (5.0 5.0 -5.0)) 'dtype 'float32))
       (w2 (mem-entmax15 s2)))
  (assert-near (((w2 'select 0 0) 'sum) 'item) 1.0 1e-5 "entmax15 row0 sum=1")
  (assert-near (((w2 'select 0 0) 'select 0 0) 'item) 0.83072 1e-3 "entmax15 row0[0]")
  (assert-near (((w2 'select 0 0) 'select 0 1) 'item) 0.16928 1e-3 "entmax15 row0[1]")
  (assert-near (((w2 'select 0 0) 'select 0 2) 'item) 0.0     1e-5 "entmax15 row0[2] exact zero")
  (assert-near (((w2 'select 0 1) 'select 0 0) 'item) 0.5     1e-4 "entmax15 symmetric tie")
  (assert-near (((w2 'select 0 1) 'select 0 2) 'item) 0.0     1e-5 "entmax15 row1[2] exact zero"))

;; Simplex sum = 1 check across all probability normalizers + custom normalizer
(let ((s (tensor-randn '(4 10))))
  (for-each
    (lambda (scheme)
      (let* ((w (mem-normalize s scheme))
             (sums (w 'sum -1)))
        (assert-true (< (max-abs-diff sums (tensor-ones '(4))) 1e-4)
                     (format "norm ~a rows sum to 1" scheme))))
    '(softmax sparsemax entmax15 sigmoid-l1 hardmax))

  ;; Non-negative RBF + 'l1 normalization sums to 1 (Nadaraya-Watson kernel regression)
  (let* ((rbf-s (tensor-exp (- 0.0 (tensor-rand '(4 10)))))
         (w-l1  (mem-normalize rbf-s 'l1)))
    (assert-true (< (max-abs-diff (w-l1 'sum -1) (tensor-ones '(4))) 1e-4) "RBF + l1 sum=1"))

  ;; 'abs-l1 has L1 norm = 1, 'l2 has L2 norm = 1, 'none = identity
  (let ((w-abs (mem-normalize s 'abs-l1))
        (w-l2  (mem-normalize s 'l2))
        (w-id  (mem-normalize s 'none))
        (w-sig (mem-normalize s 'sigmoid)))
    (assert-true (< (max-abs-diff ((w-abs 'abs) 'sum -1) (tensor-ones '(4))) 1e-4) "abs-l1 unit L1 norm")
    (assert-true (< (max-abs-diff (tensor-sqrt ((* w-l2 w-l2) 'sum -1)) (tensor-ones '(4))) 1e-4) "l2 unit L2 norm")
    (assert-true (< (max-abs-diff w-id s) 1e-6) "none normalization is identity")
    (assert-true (and (>= ((w-sig 'min) 'item) 0.0) (<= ((w-sig 'max) 'item) 1.0)) "sigmoid in [0,1]"))

  ;; Custom normalization function (squared softmax)
  (let* ((sq-norm (lambda (sc)
                    (let ((p (nn-softmax sc -1)))
                      (/ (* p p) (+ ((* p p) 'sum -1 #t) 1e-8)))))
         (wc (mem-normalize s sq-norm)))
    (assert-true (< (max-abs-diff (wc 'sum -1) (tensor-ones '(4))) 1e-4) "custom normalization sum=1")))

;; ----------------------------------------------------------------------------
;; 4. Autograd differentiability (dense, sparsemax, entmax15, hardmax STE, neg-l2 at 0)
;; ----------------------------------------------------------------------------
(for-each
  (lambda (pair)
    (let* ((sim  (car pair))
           (norm (cdr pair))
           (mem  (AssociativeMemory 16 6 4
                   'similarity sim 'normalization norm
                   'learnable-temp #t 'query-dim 5 'out-dim 3))
           (q    (tensor-requires-grad! (tensor-randn '(4 5)) #t))
           (y    (mem q))
           (loss ((* y y) 'mean)))
      (loss 'backward!)
      (assert-true (and (q 'grad) (not (has-nan? (q 'grad))))
                   (format "grad(q) finite for ~a/~a" sim norm))
      (assert-true (and ((mem 'keys) 'grad) (not (has-nan? ((mem 'keys) 'grad))))
                   (format "grad(keys) finite for ~a/~a" sim norm))
      (assert-true (and ((mem 'values) 'grad) (not (has-nan? ((mem 'values) 'grad))))
                   (format "grad(values) finite for ~a/~a" sim norm))))
  '((scaled-dot . softmax)
    (cosine     . sparsemax)
    (neg-l2-sq  . entmax15)
    (rbf        . l1)
    (dot        . hardmax)
    (neg-l2     . softmax)
    (neg-l1     . sigmoid-l1)))

;; Zero-distance gradient safety for neg-l2 (q == k_0 exactly!)
(let* ((K   (tensor-requires-grad! (tensor '((1.0 2.0 3.0) (-1.0 0.5 2.0)) 'dtype 'float32) #t))
       (V   (tensor-requires-grad! (tensor '((1.0 0.0) (0.0 1.0)) 'dtype 'float32) #t))
       (mem (AssociativeMemory 'from-tensors K V
              'similarity 'neg-l2 'normalization 'softmax
              'trainable-keys #t 'trainable-values #t))
       (q   (tensor-requires-grad! (tensor '((1.0 2.0 3.0)) 'dtype 'float32) #t))
       (y   (mem q))
       (loss (y 'sum)))
  (loss 'backward!)
  (assert-true (not (has-nan? (q 'grad))) "neg-l2 zero-distance grad(q) has no NaN")
  (assert-true (not (has-nan? ((mem 'keys) 'grad))) "neg-l2 zero-distance grad(keys) has no NaN"))

;; ----------------------------------------------------------------------------
;; 5. Top-m FAISS vs PyTorch topk exact parity + sparse gradient verification
;; ----------------------------------------------------------------------------
(define has-faiss? (%mem-ensure-faiss! #f))
(unless has-faiss?
  (println "  [SKIP] packages/faiss not installed — testing PyTorch topk top-m path ('use-faiss 'auto)"))

(when has-faiss?
  (let* ((N 200) (Dk 16) (Dv 8) (m 12)
         (K (tensor-randn (list N Dk)))
         (V (tensor-randn (list N Dv)))
         (q (tensor-randn (list 5 Dk))))
    (for-each
      (lambda (sim)
        (let* ((mem-pt (AssociativeMemory 'from-tensors K V
                         'similarity sim 'normalization 'softmax
                         'top-m m 'use-faiss #f))
               (mem-fa (AssociativeMemory 'from-tensors K V
                         'similarity sim 'normalization 'softmax
                         'top-m m 'use-faiss #t 'faiss-factory "Flat"))
               (y-pt (mem-pt q))
               (y-fa (mem-fa q)))
          (assert-true (not (eq? (mem-fa 'faiss-index) #f)) "FAISS index built")
          (assert-true (< (max-abs-diff y-pt y-fa) 1e-4)
                       (format "FAISS Flat top-m matches PyTorch topk for ~a" sim))))
      '(dot scaled-dot cosine neg-l2 neg-l2-sq rbf neg-l1))))

;; Verify autograd through top-m flows accurately into q, retrieved keys & retrieved values
;; AND leaves unretrieved key/value rows with EXACTLY zero gradient!
(let* ((N 100) (Dk 8) (Dv 4) (m 6)
       (mem (AssociativeMemory N Dk Dv
              'similarity 'cosine 'normalization 'softmax 'temperature 0.5
              'learnable-temp #t
              'top-m m 'use-faiss (if has-faiss? #t #f) 'faiss-factory "Flat"))
       (q   (tensor-requires-grad! (tensor-randn (list 2 Dk)) #t))
       (ret (mem 'retrieve q))
       (y   (dict-ref ret 'output))
       (idx (dict-ref ret 'indices))
       (loss ((* y y) 'sum)))
  (assert-equal (idx 'shape) '(2 6) "FAISS top-m indices shape")
  (loss 'backward!)
  (let* ((kg ((mem 'keys) 'grad))
         (vg ((mem 'values) 'grad))
         (k-row-norms (((* kg kg) 'sum -1) '->list))
         (v-row-norms (((* vg vg) 'sum -1) '->list))
         (k-nonzero   (length (filter (lambda (x) (> x 1e-12)) k-row-norms)))
         (v-nonzero   (length (filter (lambda (x) (> x 1e-12)) v-row-norms))))
    (assert-true (and (q 'grad) (> (((* (q 'grad) (q 'grad)) 'sum) 'item) 1e-8))
                 "FAISS top-m nonzero grad(q)")
    (assert-true (and (> k-nonzero 0) (<= k-nonzero 12))
                 (format "FAISS top-m sparse grad(keys) only on retrieved slots (got ~a)" k-nonzero))
    (assert-true (and (> v-nonzero 0) (<= v-nonzero 12))
                 (format "FAISS top-m sparse grad(values) only on retrieved slots (got ~a)" v-nonzero))))

;; Numerical finite-difference gradient check for top-m wrt query q!
(let* ((mem (AssociativeMemory 64 6 4
              'similarity 'neg-l2-sq 'normalization 'softmax 'temperature 1.0
              'top-m 8 'use-faiss (if has-faiss? #t #f) 'faiss-factory "Flat"))
       (q0  (tensor-randn '(1 6)))
       (q   (tensor-requires-grad! (q0 'clone) #t))
       (y   (mem q))
       (loss ((* y y) 'sum))
       (_   (loss 'backward!))
       (ag  (((q 'grad) 'select 0 0) '->list))
       (h   1e-3))
  (let loop ((j 0))
    (when (< j 6)
      (let* ((qp (q0 'clone))
             (qm (q0 'clone))
             (v0 (((q0 'select 0 0) 'select 0 j) 'item)))
        ((qp 'select 0 0) 'select 0 j) ; verify select
        (((qp 'select 0 0) 'select 0 j) 'fill! (+ v0 h))
        (((qm 'select 0 0) 'select 0 j) 'fill! (- v0 h))
        (let* ((lp (((* (mem qp) (mem qp)) 'sum) 'item))
               (lm (((* (mem qm) (mem qm)) 'sum) 'item))
               (fd (/ (- lp lm) (* 2.0 h)))
               (g  (list-ref ag j)))
          (assert-near g fd 1e-2 (format "FAISS top-m gradcheck q[~a]" j))))
      (loop (+ j 1)))))

;; ----------------------------------------------------------------------------
;; 6. Large-scale approximate FAISS backends (HNSW32 & IVF32,Flat) + dynamic ops
;; ----------------------------------------------------------------------------
(when has-faiss?
  (let* ((N 1500) (Dk 16) (Dv 8)
         (K (tensor-randn (list N Dk)))
         (V (tensor-randn (list N Dv)))
         (q (tensor-randn (list 8 Dk)))
         (mem-hnsw (AssociativeMemory 'from-tensors K V
                     'similarity 'neg-l2-sq 'normalization 'softmax 'temperature 0.5
                     'top-m 16 'use-faiss #t 'faiss-factory "HNSW32" 'faiss-ef-search 64))
         (mem-ivf  (AssociativeMemory 'from-tensors K V
                     'similarity 'cosine 'normalization 'sparsemax
                     'top-m 16 'use-faiss #t 'faiss-factory "IVF32,Flat" 'faiss-nprobe 16)))
    (assert-equal ((mem-hnsw q) 'shape) '(8 8) "HNSW32 output shape")
    (assert-equal ((mem-ivf  q) 'shape) '(8 8) "IVF32,Flat output shape")))

;; Dynamic append!, write!, clear! (incremental FAISS add when available, else PyTorch topk)
(let ((mem-dyn (AssociativeMemory 0 4 2 'similarity 'cosine 'normalization 'softmax
                 'temperature 0.05 'top-m 2 'use-faiss (if has-faiss? #t #f) 'faiss-factory "Flat")))
  (assert-equal (mem-dyn 'size) 0 "empty dynamic memory")
  (mem-dyn 'append! (tensor '((1.0 0.0 0.0 0.0) (0.0 1.0 0.0 0.0) (0.0 0.0 1.0 0.0)) 'dtype 'float32)
                    (tensor '((10.0 0.0) (20.0 0.0) (30.0 0.0)) 'dtype 'float32))
  (assert-equal (mem-dyn 'size) 3 "size after first append")
  ;; Query builds FAISS index (since N=3 > top-m=2) when FAISS is installed
  (assert-near (((mem-dyn (tensor '(1.0 0.0 0.0 0.0) 'dtype 'float32)) 'select 0 0) 'item)
               10.0 1e-3 "dynamic query before incremental append")
  (when has-faiss?
    (assert-equal ((mem-dyn 'faiss-index) 'ntotal) 3 "FAISS ntotal built on first query"))
  ;; Second append updates index incrementally!
  (mem-dyn 'append! (tensor '((0.0 0.0 0.0 1.0)) 'dtype 'float32)
                    (tensor '((40.0 0.0)) 'dtype 'float32))
  (assert-equal (mem-dyn 'size) 4 "size after incremental append")
  (when has-faiss?
    (assert-equal ((mem-dyn 'faiss-index) 'ntotal) 4 "FAISS ntotal updated incrementally"))
  (assert-near (((mem-dyn (tensor '(0.0 0.0 0.0 1.0) 'dtype 'float32)) 'select 0 0) 'item)
               40.0 1e-3 "incremental append retrievable")
  ;; Overwrite slot 3 via write!
  (mem-dyn 'write! '(3) (tensor '((0.0 0.0 0.0 1.0)) 'dtype 'float32)
                        (tensor '((99.0 0.0)) 'dtype 'float32))
  (assert-near (((mem-dyn (tensor '(0.0 0.0 0.0 1.0) 'dtype 'float32)) 'select 0 0) 'item)
               99.0 1e-3 "write! updated slot value")
  (mem-dyn 'clear!)
  (assert-equal (mem-dyn 'size) 0 "clear! resets size to 0"))

;; ----------------------------------------------------------------------------
;; 7. Stateless external K/V query & Modern Hopfield energy decrease
;; ----------------------------------------------------------------------------
(let* ((mem (AssociativeMemory 8 4 4 'similarity 'dot 'normalization 'softmax 'temperature 0.25))
       (ext-k (tensor '((1.0 0.0 0.0 0.0) (0.0 1.0 0.0 0.0)) 'dtype 'float32))
       (ext-v (tensor '((5.0 0.0 0.0 0.0) (0.0 7.0 0.0 0.0)) 'dtype 'float32))
       (y-ext (mem (tensor '(0.0 1.0 0.0 0.0) 'dtype 'float32) ext-k ext-v)))
  (assert-near ((y-ext 'select 0 1) 'item) 7.0 0.2 "stateless external K/V query")
  ;; Modern Hopfield energy decreases after one associative update when V = K
  (let* ((patterns (tensor '((1.0 0.0 0.0 0.0) (0.0 1.0 0.0 0.0) (0.0 0.0 1.0 0.0)) 'dtype 'float32))
         (hop (AssociativeMemory 'from-tensors patterns patterns
                'similarity 'dot 'normalization 'softmax 'temperature 0.2))
         (q0  (tensor '(0.7 0.2 0.1 0.0) 'dtype 'float32))
         (e0  ((hop 'energy q0) 'item))
         (q1  (hop q0))
         (e1  ((hop 'energy q1) 'item)))
    (assert-true (< e1 e0) "Modern Hopfield retrieval lowers energy")))

;; ----------------------------------------------------------------------------
;; 8. End-to-end differentiable training (keys + values learned via AdamW + top-m)
;; ----------------------------------------------------------------------------
(let* ((N 64) (Dk 4) (Dv 2)
       (mem (AssociativeMemory N Dk Dv
              'similarity 'scaled-dot 'normalization 'softmax 'temperature 0.5
              'top-m 8 'use-faiss (if has-faiss? #t #f) 'faiss-factory "Flat" 'sync-every 10))
       (opt (optim-adamw (mem 'parameters) 0.08))
       ;; Learn a nonlinear 2D regression function f(x) = [sin(x0)+cos(x1), x2*x3]
       (X   (tensor-randn '(32 4)))
       (x0  (X 'select 1 0)) (x1 (X 'select 1 1))
       (x2  (X 'select 1 2)) (x3 (X 'select 1 3))
       (Y   (tensor-stack (list (+ (tensor-sin x0) (tensor-cos x1)) (* x2 x3)) 1))
       (loss0 ((nn-mse-loss (mem X) Y) 'item)))
  (for (step 0 79)
    (opt 'zero-grad!)
    (let* ((pred (mem X))
           (loss (nn-mse-loss pred Y)))
      (loss 'backward!)
      (opt 'step!)))
  (when has-faiss? (mem 'rebuild-index!))
  (let ((loss1 ((nn-mse-loss (mem X) Y) 'item)))
    (println (format "Trainable top-m memory MSE: ~a -> ~a" loss0 loss1))
    (assert-true (< loss1 (* 0.25 loss0)) "trainable top-m memory reduces MSE > 4x")))

(println "PASS: test_memory.scm")
