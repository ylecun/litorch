;; examples/deep-learning/associative_memory_demo.scm — Differentiable Key-Value Associative Memory Demo
;;
;; Demonstrates `AssociativeMemory` (`lib/nnlib/memory.scm`):
;;   y = SUM_{i in S(q)} a_i * v_i,   a = normalize( sim(q, k_i) / tau )
;;
;;   1. Configurable similarity measures & normalization schemes (softmax, sparsemax,
;;      entmax15, RBF+L1 Nadaraya-Watson, STE hardmax, custom functions)
;;   2. Differentiable end-to-end training of an Encoder + FAISS-backed top-m
;;      AssociativeMemory (exact PyTorch autograd through q, retrieved keys & values)
;;   3. Large-scale 50,000-slot memory benchmark: dense full scan vs FAISS top-m
;;      (Flat, IVF128+Flat, HNSW32) — latency, speedup, and approximation error
;;
;; Run:
;;   ./litorch examples/deep-learning/associative_memory_demo.scm

(import "nnlib")
(torch-manual-seed! 42)

(define *has-faiss?*
  (try (begin (import "faiss") #t)
       (catch _ #f)))

(define (pad-right s width)
  (let loop ((cur s))
    (if (>= (string-length cur) width) cur
        (loop (string-append cur " ")))))

(define (fmt-num x decimals)
  (let* ((p (expt 10 decimals))
         (r (/ (round (* x p)) p)))
    (format "~a" r)))

(define (count-nonzero t eps)
  (length (filter (lambda (x) (> (abs x) eps))
                  ((t 'reshape (list -1)) '->list))))

;; ============================================================================
;; 1. Similarity & Normalization Comparison (Sparsity & Noisy Recall)
;; ============================================================================
(println "=== 1. Configurable Similarities & Normalizations (N=64 slots, noisy queries) ===")
(let* ((N 64) (Dk 16) (Dv 8)
       ;; Unit-norm prototype keys and associated target values
       (raw-k (tensor-randn (list N Dk)))
       (K (/ raw-k (+ (tensor-sqrt ((* raw-k raw-k) 'sum -1 #t)) 1e-8)))
       (V (tensor-randn (list N Dv)))
       ;; Noisy queries near the first 16 stored keys
       (q-clean (K 'narrow 0 0 16))
       (q-noisy (+ q-clean (* 0.25 (tensor-randn '(16 16)))))
       (v-true  (V 'narrow 0 0 16))
       (configs (list
                  (list "scaled-dot / softmax (t=0.1)" 'scaled-dot 'softmax   0.10 1.0)
                  (list "cosine     / softmax (t=0.1)" 'cosine     'softmax   0.10 1.0)
                  (list "cosine     / sparsemax     " 'cosine     'sparsemax 0.20 1.0)
                  (list "cosine     / entmax15      " 'cosine     'entmax15  0.15 1.0)
                  (list "rbf (s=0.4)/ l1 (Nadaraya-W) " 'rbf        'l1        1.00 0.4)
                  (list "neg-l2-sq  / softmax (t=0.2)" 'neg-l2-sq  'softmax   0.20 1.0)
                  (list "cosine     / hardmax (STE)   " 'cosine     'hardmax   0.10 1.0))))
  (println "Config                        | Active / 64 | Recall MSE")
  (println "------------------------------+-------------+-----------")
  (for-each
    (lambda (c)
      (let* ((name (car c))
             (sim  (cadr c))
             (norm (caddr c))
             (tau  (cadddr c))
             (sig  (list-ref c 4))
             (mem  (AssociativeMemory 'from-tensors K V
                     'similarity sim 'normalization norm
                     'temperature tau 'sigma sig))
             (ret  (mem 'retrieve q-noisy))
             (y    (dict-ref ret 'output))
             (w    (dict-ref ret 'weights))
             (mse  ((nn-mse-loss y v-true) 'item))
             (nz   (/ (* 1.0 (count-nonzero w 1e-5)) 16.0)))
        (println (format "~a | ~a | ~a"
                         (pad-right name 29)
                         (pad-right (fmt-num nz 1) 11)
                         (fmt-num mse 5)))))
    configs))

;; ============================================================================
;; 2. End-to-End Differentiable Training with Top-m Retrieval (FAISS or PyTorch topk)
;; ============================================================================
(println "")
(println (if *has-faiss?*
             "=== 2. Training Encoder + Learnable FAISS Top-m AssociativeMemory ==="
             "=== 2. Training Encoder + Learnable Top-m AssociativeMemory (PyTorch topk fallback) ==="))
(when (not *has-faiss?*)
  (println "  [note] Optional `faiss` package not installed; using exact PyTorch topk.")
  (println "         Install FAISS with `./lipip install faiss --sys-deps` for ANN indexing."))
(let* ((B 128) (Din 8) (Dk 16) (Dv 4) (N 256) (m 16)
       ;; Synthetic nonlinear regression task in R^8 -> R^4
       (X (tensor-randn (list B Din)))
       (W1 (tensor-randn (list Din 4)))
       (W2 (tensor-randn (list Din 4)))
       (Y (+ (tensor-sin (@ X W1)) (* 0.5 (tensor-cos (@ X W2)))))
       ;; Pipeline: Linear(8->16) -> GELU -> AssociativeMemory(256 slots, top-16, learnable temp)
       (model (Sequential
                (Linear Din Dk)
                (GELU)
                (AssociativeMemory N Dk Dv
                  'similarity 'cosine
                  'normalization 'entmax15
                  'temperature 0.3
                  'learnable-temp #t
                  'top-m m
                  'use-faiss 'auto
                  'faiss-factory "Flat"
                  'sync-every 15)))
       (mem (model 'ref 2))
       (opt (optim-adamw (model 'parameters) 0.03))
       (loss0 ((nn-mse-loss (model X) Y) 'item)))
  (for (epoch 1 120)
    (opt 'zero-grad!)
    (let* ((pred (model X))
           (loss (nn-mse-loss pred Y)))
      (loss 'backward!)
      (opt 'step!))
    (when (= (modulo epoch 40) 0)
      (println (format "  Epoch ~a | MSE = ~a | learned temp = ~a"
                       (pad-right (format "~a" epoch) 3)
                       (fmt-num ((nn-mse-loss (model X) Y) 'item) 5)
                       (fmt-num ((mem 'effective-temperature) 'item) 4)))))
  (when (mem 'faiss-active?)
    (mem 'rebuild-index!))
  (let ((loss1 ((nn-mse-loss (model X) Y) 'item)))
    (println (format "Trained ~a params (~a): MSE ~a -> ~a"
                     (model 'num-parameters)
                     (if (mem 'faiss-active?) "FAISS Flat" "PyTorch topk")
                     (fmt-num loss0 5) (fmt-num loss1 5)))))

;; ============================================================================
;; 3. Large-Scale 50,000-Slot Memory Benchmark: Dense vs Top-m (PyTorch & FAISS)
;; ============================================================================
(println "")
(println "=== 3. Large-Scale Memory Benchmark (N=50,000 x 64-D, Dv=32, Q=64, top-m=32) ===")
(let* ((N 50000) (Dk 64) (Dv 32) (Q 64) (m 32)
       ;; Clustered keys + structured values (realistic embedding distribution)
       (n-clusters 64)
       (centers (* 2.5 (tensor-randn (list n-clusters Dk))))
       (c-ids   (tensor-randint 0 n-clusters (list N) 'dtype 'int64))
       (K       (+ (nn-embedding c-ids centers) (* 0.45 (tensor-randn (list N Dk)))))
       (c-vals  (tensor-randn (list n-clusters Dv)))
       (V       (+ (nn-embedding c-ids c-vals) (* 0.15 (tensor-randn (list N Dv)))))
       (q-ids   (tensor-randint 0 n-clusters (list Q) 'dtype 'int64))
       (queries (+ (nn-embedding q-ids centers) (* 0.45 (tensor-randn (list Q Dk)))))
       (tau     1.0)
       ;; Exact full dense baseline
       (mem-dense (AssociativeMemory 'from-tensors K V
                    'similarity 'neg-l2-sq 'normalization 'softmax 'temperature tau))
       (t0 (time-ms))
       (y-exact (mem-dense queries))
       (t-dense (- (time-ms) t0))
       (y-norm  ((tensor-sqrt ((* y-exact y-exact) 'sum)) 'item))
       ;; Exact PyTorch top-m baseline (no FAISS required)
       (mem-topk (AssociativeMemory 'from-tensors K V
                   'similarity 'neg-l2-sq 'normalization 'softmax 'temperature tau
                   'top-m m 'use-faiss #f))
       (_        (mem-topk queries))
       (ttk0     (time-ms))
       (y-topk   (mem-topk queries))
       (t-topk   (- (time-ms) ttk0))
       (err-topk (/ ((tensor-sqrt ((* (- y-topk y-exact) (- y-topk y-exact)) 'sum)) 'item)
                    (+ y-norm 1e-8)))
       (specs   (list
                  (list "FAISS Flat (top-32)      " "Flat"        16 64)
                  (list "FAISS IVF128,Flat (np=16)" "IVF128,Flat" 16 64)
                  (list "FAISS HNSW32 (ef=64)     " "HNSW32"      16 64))))
  (println "Backend                   | Build (ms) | Query (ms) | Speedup | Rel. Error vs Exact")
  (println "--------------------------+------------+------------+---------+--------------------")
  (println (format "~a | ~a | ~a | ~a | 0.00000"
                   (pad-right "Dense Full Scan (50,000)" 25)
                   (pad-right "0.0" 10)
                   (pad-right (fmt-num t-dense 2) 10)
                   (pad-right "1.0x" 7)))
  (println (format "~a | ~a | ~a | ~a | ~a"
                   (pad-right "PyTorch topk (top-32)" 25)
                   (pad-right "0.0" 10)
                   (pad-right (fmt-num t-topk 2) 10)
                   (pad-right (string-append (fmt-num (/ t-dense (max t-topk 0.01)) 1) "x") 7)
                   (fmt-num err-topk 5)))
  (if *has-faiss?*
      (for-each
        (lambda (sp)
          (let* ((name    (car sp))
                 (factory (cadr sp))
                 (np      (caddr sp))
                 (efs     (cadddr sp))
                 (tb0     (time-ms))
                 (mem-f   (AssociativeMemory 'from-tensors K V
                            'similarity 'neg-l2-sq 'normalization 'softmax 'temperature tau
                            'top-m m 'use-faiss #t
                            'faiss-factory factory 'faiss-nprobe np 'faiss-ef-search efs))
                 (t-build (- (time-ms) tb0))
                 ;; Warmup + timed forward (including PyTorch gather & softmax)
                 (_       (mem-f queries))
                 (tq0     (time-ms))
                 (y-f     (mem-f queries))
                 (t-query (- (time-ms) tq0))
                 (err     (/ ((tensor-sqrt ((* (- y-f y-exact) (- y-f y-exact)) 'sum)) 'item)
                             (+ y-norm 1e-8)))
                 (speedup (/ t-dense (max t-query 0.01))))
            (println (format "~a | ~a | ~a | ~a | ~a"
                             (pad-right name 25)
                             (pad-right (fmt-num t-build 1) 10)
                             (pad-right (fmt-num t-query 2) 10)
                             (pad-right (string-append (fmt-num speedup 1) "x") 7)
                             (fmt-num err 5)))))
        specs)
      (println "  [note] Skipped FAISS Flat / IVF128,Flat / HNSW32 rows (install with `./lipip install faiss --sys-deps`).")))
