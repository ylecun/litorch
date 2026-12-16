;; Automated test suite for `lib/faiss.scm` (Meta FAISS 1.14+ C++17 Extension)

(import "faiss")

(println "=== Running test_faiss.scm ===")
(println "FAISS version:" (faiss-version) "| OpenMP threads:" (faiss-num-threads))
(torch-manual-seed! 42)

(define (approx= a b tol) (< (abs (- a b)) tol))

;; ==================== 1. Exact FlatL2, FlatIP, FlatCosine & Reconstruction ====================

(let* ((d  32)
       (nb 500)
       (nq 10)
       (xb (tensor-randn (list nb d)))
       (xq (xb 'narrow 0 0 nq))
       (idx (FaissFlatL2 d)))
  (assert (= (idx 'dim) d) "FlatL2 dim")
  (assert (idx 'trained?) "FlatL2 is pre-trained")
  (idx 'add! xb)
  (assert (= (idx 'ntotal) nb) "FlatL2 ntotal == nb")
  ;; Searching exact database items should return self at rank 0 with distance ~0!
  (let* ((res (idx 'search xq 5))
         (D   (car res))
         (I   (cadr res)))
    (assert-equal (D 'shape) (list nq 5) "search D shape [nq, k]")
    (assert-equal (I 'shape) (list nq 5) "search I shape [nq, k]")
    (for* (i 0 nq)
      (assert (= ((I [i, 0]) 'item) i) "exact nearest neighbor is self")
      (assert (< ((D [i, 0]) 'item) 1e-5) "exact self distance ~0")))
  ;; Single 1D query vector [D]
  (let* ((res1 (idx 'search (xb 'select 0 7) 3))
         (D1   (car res1))
         (I1   (cadr res1)))
    (assert-equal (I1 'shape) '(3) "1D query returns 1D [k] indices")
    (assert (= ((I1 [0]) 'item) 7) "1D query matches exact item 7"))
  ;; Reconstruct & reconstruct-n
  (let ((r7  (idx 'reconstruct 7))
        (r3  (idx 'reconstruct-n 5 3)))
    (assert (< ((((r7 'sub (xb 'select 0 7)) 'abs) 'max) 'item) 1e-6) "reconstruct exact")
    (assert-equal (r3 'shape) (list 3 d) "reconstruct-n shape"))
  ;; Reset clears vectors
  (idx 'reset!)
  (assert (= (idx 'ntotal) 0) "reset! clears index"))

;; Cosine similarity index (scale-invariant!)
(let* ((idx (FaissFlatCosine 8))
       (v0  (tensor '((1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0)
                      (0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0)
                      (0.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0))))
       (q   (tensor '((5.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0)))))
  (idx 'add! v0)
  (let* ((res (idx 'search q 2))
         (D   (car res))
         (I   (cadr res)))
    (assert (= ((I [0, 0]) 'item) 0) "Cosine index matches scaled parallel vector")
    (assert (approx= ((D [0, 0]) 'item) 1.0 1e-5) "Cosine similarity == 1.0")))

;; ==================== 2. Custom IDs & Deletions (`FaissIDMap`) ====================

(let* ((base (FaissFlatL2 8))
       (idm  (FaissIDMap base))
       (xb   (tensor-randn '(20 8)))
       (ids  (tensor-arange 100 120 1 'dtype 'int64)))
  (idm 'add-with-ids! xb ids)
  (assert (= (idm 'ntotal) 20) "IDMap ntotal == 20")
  (let* ((res (idm 'search (xb 'select 0 3) 1))
         (I   (cadr res)))
    (assert (= ((I [0]) 'item) 103) "IDMap returns custom ID 103"))
  ;; Reconstruct by custom ID
  (let ((rec (idm 'reconstruct 103)))
    (assert (< ((((rec 'sub (xb 'select 0 3)) 'abs) 'max) 'item) 1e-6) "IDMap reconstruct by custom ID"))
  ;; Remove ID 103 and verify it is no longer returned
  (let ((nrem (idm 'remove-ids! (tensor '(103 105) 'dtype 'int64))))
    (assert (= nrem 2) "remove-ids! removed 2 entries")
    (assert (= (idm 'ntotal) 18) "ntotal decremented to 18")
    (let* ((res2 (idm 'search (xb 'select 0 3) 1))
           (I2   (cadr res2)))
      (assert (not (= ((I2 [0]) 'item) 103)) "removed ID 103 no longer returned"))))

;; ==================== 3. Approximate Search: IVFFlat, IVFPQ, HNSW & Factory ====================

(let* ((d  32)
       (nb 2000)
       (nq 50)
       (k  10)
       (xb (tensor-randn (list nb d)))
       (xq (tensor-randn (list nq d)))
       ;; Exact ground truth
       (gt-res (faiss-knn xq xb k 'l2))
       (gt-I   (cadr gt-res)))

  ;; 3a. FaissIVFFlat
  (let ((ivf (FaissIVFFlat d 32 'nprobe 16)))
    (assert (not (ivf 'trained?)) "IVFFlat starts untrained")
    (ivf 'train! xb)
    (assert (ivf 'trained?) "IVFFlat trained after train!")
    (ivf 'add! xb)
    (let* ((res (ivf 'search xq k))
           (rec (faiss-recall@k (cadr res) gt-I)))
      (assert (> rec 0.85) (format "IVFFlat Recall@10 (~a > 0.85)" rec))))

  ;; 3b. FaissIVFPQ (compressed Product Quantization)
  (let ((pq (FaissIVFPQ d 32 8 'nbits 6 'nprobe 12)))
    (pq 'train! xb)
    (pq 'add! xb)
    (let* ((res (pq 'search xq k))
           (I   (cadr res)))
      (assert-equal (I 'shape) (list nq k) "IVFPQ search output shape")))

  ;; 3c. FaissHNSW (high-recall graph ANN without training!)
  (let ((hnsw (FaissHNSW d 'M 24 'ef-search 80 'ef-construction 64)))
    (hnsw 'add! xb)
    (let* ((res (hnsw 'search xq k))
           (rec (faiss-recall@k (cadr res) gt-I)))
      (assert (> rec 0.90) (format "HNSW Recall@10 (~a > 0.90)" rec))))

  ;; 3d. Universal index_factory ("PCA16,Flat" & "IVF32,SQ8")
  (let ((pca-idx (FaissIndex d "PCA16,Flat")))
    (pca-idx 'train! xb)
    (pca-idx 'add! xb)
    (assert-equal ((cadr (pca-idx 'search xq 5)) 'shape) (list nq 5) "PCA16,Flat factory search")))

;; ==================== 4. Range Search & On-Disk Persistence ====================

(let* ((idx (FaissFlatL2 4))
       (xb  (tensor '((0.0 0.0 0.0 0.0)
                      (0.5 0.0 0.0 0.0)
                      (3.0 0.0 0.0 0.0)
                      (0.0 0.5 0.0 0.0))))
       (q   (tensor '((0.0 0.0 0.0 0.0)))))
  (idx 'add! xb)
  ;; L2^2 <= 0.5 should match indices 0, 1, 3 (dists 0.0, 0.25, 0.25) and exclude 2 (dist 9.0)
  (let* ((rr    (idx 'range-search q 0.5))
         (lims  (dict-ref rr 'lims))
         (dists (dict-ref rr 'distances))
         (lbls  (dict-ref rr 'labels)))
    (assert (= ((lims [1]) 'item) 3) "range-search found 3 neighbors within r^2 <= 0.5")
    (assert (<= ((dists 'max) 'item) 0.5) "all range-search distances <= radius"))

  ;; Save & reload from disk
  (let ((path "/tmp/litorch_test_faiss.index"))
    (assert (idx 'save! path) "save! succeeded")
    (let* ((loaded (FaissIndex 'load path))
           (r1 (idx 'search q 3))
           (r2 (loaded 'search q 3)))
      (assert (= (loaded 'ntotal) 4) "loaded index preserves ntotal")
      (assert (tensor-equal? (cadr r1) (cadr r2)) "loaded index returns identical neighbor IDs"))))

;; ==================== 5. Fast K-Means Clustering (`FaissKMeans`) ====================

(let* ((n-per 100)
       (c0 (((tensor-randn (list n-per 8)) 'mul 0.25) 'add (tensor '( 4.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0))))
       (c1 (((tensor-randn (list n-per 8)) 'mul 0.25) 'add (tensor '(-4.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0))))
       (c2 (((tensor-randn (list n-per 8)) 'mul 0.25) 'add (tensor '( 0.0  4.0  0.0  0.0  0.0  0.0  0.0  0.0))))
       (c3 (((tensor-randn (list n-per 8)) 'mul 0.25) 'add (tensor '( 0.0 -4.0  0.0  0.0  0.0  0.0  0.0  0.0))))
       (X  (tensor-cat (list c0 c1 c2 c3) 0))
       (km (FaissKMeans 4 'niter 25 'nredo 2)))
  (km 'fit! X)
  (assert-equal ((field km 'centroids) 'shape) '(4 8) "FaissKMeans centroids shape [4, 8]")
  (assert-equal ((field km 'labels) 'shape) '(400) "FaissKMeans labels shape [400]")
  ;; Predict on the 4 true centers should yield 4 distinct cluster IDs!
  (let* ((centers (tensor '(( 4.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0)
                            (-4.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0)
                            ( 0.0 4.0 0.0 0.0 0.0 0.0 0.0 0.0)
                            ( 0.0 -4.0 0.0 0.0 0.0 0.0 0.0 0.0))))
         (pred (km 'predict centers))
         (lbls ((cadr pred) '->list)))
    (assert (= (length lbls) 4) "FaissKMeans predict returns 4 labels")
    (assert (not (= (list-ref lbls 0) (list-ref lbls 1))) "distinct clusters get distinct IDs")
    (assert (not (= (list-ref lbls 2) (list-ref lbls 3))) "distinct clusters get distinct IDs")))

;; ==================== 6. Stateless Pairwise Distances & In-Place L2 Norm ====================

(let* ((a (tensor '((1.0 0.0) (0.0 2.0))))
       (b (tensor '((1.0 0.0) (3.0 4.0))))
       (p-l2 (faiss-pairwise-distances a b 'l2))
       (p-ip (faiss-pairwise-distances a b 'ip)))
  (assert (approx= ((p-l2 [0, 0]) 'item) 0.0 1e-5) "pairwise L2(a0, b0) == 0")
  (assert (approx= ((p-l2 [0, 1]) 'item) 20.0 1e-5) "pairwise L2(a0, b1) == 4+16 = 20")
  (assert (approx= ((p-ip [1, 1]) 'item) 8.0 1e-5) "pairwise IP(a1, b1) == 8"))

(let ((v (tensor '((3.0 4.0) (0.0 5.0)))))
  (faiss-normalize-l2! v)
  (assert (approx= ((v [0, 0]) 'item) 0.6 1e-5) "faiss-normalize-l2! row 0 x == 0.6")
  (assert (approx= ((v [0, 1]) 'item) 0.8 1e-5) "faiss-normalize-l2! row 0 y == 0.8")
  (assert (approx= ((v [1, 1]) 'item) 1.0 1e-5) "faiss-normalize-l2! row 1 y == 1.0"))

(println "PASS: test_faiss.scm")
