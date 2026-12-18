;; lib/faiss.scm — Object-Oriented & Functional Meta FAISS Vector Search Library for LiTorch
;;
;; Provides direct PyTorch Tensor I/O to Meta's FAISS (Facebook AI Similarity Search):
;;   - Exact search: `FaissFlatL2`, `FaissFlatIP`, `FaissFlatCosine`, `faiss-knn`
;;   - Approximate search: `FaissIVFFlat`, `FaissIVFPQ`, `FaissHNSW`, plus universal
;;     `FaissIndex` factory ("IVF256,PQ16", "OPQ16_64,IVF100,PQ16", "HNSW32,SQ8", "IDMap2,HNSW32", ...)
;;   - Custom IDs & deletions: `FaissIDMap` (`add-with-ids!`, `remove-ids!`, `reconstruct`)
;;   - Clustering: `FaissKMeans` / `faiss-kmeans`
;;   - Range search, on-disk persistence (`save!` / `'load`), pairwise distances, L2 normalization
;;
;; Build extension:
;;   ./scripts/setup_faiss.sh    ; installs libfaiss into .opt/faiss & compiles
;;   make faiss                  ; builds build/liblitorch_faiss.so

(try faiss-version
     (catch _
       (ffi-load-extension (or (resolve-load-path "build/liblitorch_faiss.so")
                               "build/liblitorch_faiss.so"))))

;; ==================== Internal Helpers ====================

(define (%faiss-parse-opts args defaults)
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs args))
      (when (not (null? xs))
        (when (null? (cdr xs))
          (error "faiss: option missing value:" (car xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

(define (%faiss-prep-vec x cosine?)
  (if (not cosine?)
      x
      (let ((c ((x 'detach) 'clone)))
        (faiss-normalize-l2! c)
        c)))

;; ==================== Universal FaissIndex Class ====================

(define-class FaissIndex ()
  "Meta FAISS vector similarity search index wrapping any `faiss::Index` handle.

Constructors:
  (FaissIndex dim description ['metric 'l2])  ; universal FAISS index_factory string!
                                              ; e.g. \"Flat\", \"IVF100,Flat\", \"IVF256,PQ16\",
                                              ;      \"HNSW32\", \"OPQ16_64,IVF64,PQ16\", \"IDMap2,Flat\"
                                              ; metric: 'l2 (default) | 'ip | 'cosine | 'l1 | 'linf
  (FaissIndex 'load path ['cosine? #f])       ; load saved FAISS index from disk
  (FaissIndex 'from-handle raw-ptr [cosine?]) ; wrap an existing faissIndex handle

Key Methods:
  (idx 'dim) / (idx 'ntotal) / (idx 'trained?) / (idx 'metric) / (idx 'info)
  (idx 'train! x)                     ; train index on [N, D] float Tensor
  (idx 'add! x)                       ; add [N, D] float Tensor vectors
  (idx 'add-with-ids! x ids)          ; add with [N] int64 IDs (requires IDMap/IVF)
  (idx 'remove-ids! ids)              ; remove vectors by [M] int64 IDs -> count removed
  (idx 'search q k)                   ; -> (list distances [Q,k] indices [Q,k])
  (idx 'range-search q radius)        ; -> dict('lims, 'distances, 'labels)
  (idx 'reconstruct id)               ; reconstruct stored [D] vector
  (idx 'reconstruct-n i0 n)           ; reconstruct [n, D] vectors
  (idx 'set-param! name val)          ; ParameterSpace tuning (\"nprobe\", \"efSearch\", ...)
  (idx 'set-nprobe! n) / (idx 'set-ef-search! ef)
  (idx 'reset!) / (idx 'save! path)"
  (fields handle (cosine? #f))

  (constructor args
    (cond
      ((and (>= (length args) 2) (eq? (car args) 'from-handle))
       (setq handle  (cadr args)
             cosine? (if (>= (length args) 3) (caddr args) #f)))
      ((and (>= (length args) 2) (eq? (car args) 'load))
       (let ((cfg (%faiss-parse-opts (cddr args) '((cosine? . #f)))))
         (setq handle  (faiss-read-index (cadr args))
               cosine? (dict-ref cfg 'cosine? #f))))
      ((and (>= (length args) 2) (number? (car args)) (string? (cadr args)))
       (let* ((d    (car args))
              (desc (cadr args))
              (cfg  (%faiss-parse-opts (cddr args) '((metric . l2))))
              (m    (dict-ref cfg 'metric 'l2)))
         (setq cosine? (eq? m 'cosine)
               handle  (faiss-index-factory d desc (if (eq? m 'cosine) 'ip m)))))
      (else
       (error "FaissIndex: expected (FaissIndex dim desc ['metric ...]) or (FaissIndex 'load path)"))))

  (method (dim)      "Return vector dimensionality D." (faiss-index-dim handle))
  (method (ntotal)   "Return total number of indexed vectors." (faiss-index-ntotal handle))
  (method (trained?) "Return #t if index is trained and ready for add/search." (faiss-index-trained? handle))
  (method (metric)   "Return metric symbol ('l2, 'ip, 'cosine, ...)." (if cosine? 'cosine (faiss-index-metric handle)))
  (method (info)
    "Return summary dict with dim, ntotal, trained?, metric."
    (let ((d (make-dict)))
      (dict-set! d 'dim      (self 'dim))
      (dict-set! d 'ntotal   (self 'ntotal))
      (dict-set! d 'trained? (self 'trained?))
      (dict-set! d 'metric   (self 'metric))
      d))

  (method (train! x)
    "Train quantizer / IVF centroids / PQ codebooks on [N, D] Tensor."
    (faiss-index-train! handle (%faiss-prep-vec x cosine?))
    self)

  (method (add! x)
    "Add [N, D] (or 1D [D]) Tensor vectors to the index."
    (faiss-index-add! handle (%faiss-prep-vec x cosine?))
    self)

  (method (add-with-ids! x ids)
    "Add [N, D] vectors with custom [N] int64 IDs."
    (faiss-index-add-with-ids! handle (%faiss-prep-vec x cosine?) ids)
    self)

  (method (remove-ids! ids)
    "Remove vectors matching [M] int64 IDs; returns number of removed vectors."
    (faiss-index-remove-ids! handle ids))

  (method (reset!)
    "Remove all indexed vectors while retaining trained structure."
    (faiss-index-reset! handle)
    self)

  (method (search queries k)
    "Find k nearest neighbors for [Q, D] (or [D]) queries -> (list distances indices)."
    (faiss-index-search handle (%faiss-prep-vec queries cosine?) k))

  (method (range-search queries radius)
    "Find all neighbors within `radius` (L2^2 <= radius, or IP >= radius) -> dict('lims, 'distances, 'labels)."
    (faiss-index-range-search handle (%faiss-prep-vec queries cosine?) radius))

  (method (reconstruct id)
    "Reconstruct stored [D] float32 vector by ID."
    (faiss-index-reconstruct handle id))

  (method (reconstruct-n i0 n)
    "Reconstruct `n` contiguous vectors starting at `i0` -> [n, D] float32 Tensor."
    (faiss-index-reconstruct-n handle i0 n))

  (method (set-param! name val)
    "Tune any FAISS ParameterSpace parameter (e.g. \"nprobe\", \"efSearch\", \"efConstruction\")."
    (faiss-index-set-param! handle name val)
    self)

  (method (set-nprobe! n)
    "Set number of inverted lists probed at search time (for IVF indexes)."
    (faiss-index-set-param! handle "nprobe" n)
    self)

  (method (set-ef-search! ef)
    "Set graph search expansion factor efSearch (for HNSW indexes)."
    (faiss-index-set-param! handle "efSearch" ef)
    self)

  (method (save! path)
    "Serialize this FAISS index to `path` on disk."
    (faiss-write-index! handle path)))

;; ==================== Specialized Index Subclasses ====================

(define-class FaissFlatL2 (FaissIndex)
  "Exact brute-force L2 (squared Euclidean) FAISS index (`IndexFlatL2`).
Usage: (FaissFlatL2 dim)"
  (constructor (d)
    (super 'init 'from-handle (faiss-index-flat-l2 d) #f)))

(define-class FaissFlatIP (FaissIndex)
  "Exact brute-force Inner Product (dot product) FAISS index (`IndexFlatIP`).
Usage: (FaissFlatIP dim)"
  (constructor (d)
    (super 'init 'from-handle (faiss-index-flat-ip d) #f)))

(define-class FaissFlatCosine (FaissIndex)
  "Exact brute-force Cosine similarity FAISS index (auto L2-normalizes inputs + `IndexFlatIP`).
Usage: (FaissFlatCosine dim)"
  (constructor (d)
    (super 'init 'from-handle (faiss-index-flat-ip d) #t)))

(define-class FaissIVFFlat (FaissIndex)
  "Inverted File Flat index (`IndexIVFFlat`) partitioning space into `nlist` Voronoi cells.
Call `(idx 'train! x-train)` before `(idx 'add! x)`.
Usage: (FaissIVFFlat dim nlist ['metric 'l2] ['nprobe 8])"
  (constructor (d nlist . opts)
    (let* ((cfg (%faiss-parse-opts opts '((metric . l2) (nprobe . 8))))
           (m   (dict-ref cfg 'metric 'l2))
           (np  (dict-ref cfg 'nprobe 8))
           (cos (eq? m 'cosine))
           (h   (faiss-index-ivf-flat d nlist (if cos 'ip m))))
      (super 'init 'from-handle h cos)
      (self 'set-nprobe! np))))

(define-class FaissIVFPQ (FaissIndex)
  "Memory-compressed Inverted File Product Quantization index (`IndexIVFPQ`).
Splits each D-dim vector into `m` subvectors quantized to `nbits` bits each.
Call `(idx 'train! x-train)` before `(idx 'add! x)`.
Usage: (FaissIVFPQ dim nlist m ['nbits 8] ['metric 'l2] ['nprobe 8])"
  (constructor (d nlist m . opts)
    (let* ((cfg (%faiss-parse-opts opts '((nbits . 8) (metric . l2) (nprobe . 8))))
           (nb  (dict-ref cfg 'nbits 8))
           (met (dict-ref cfg 'metric 'l2))
           (np  (dict-ref cfg 'nprobe 8))
           (cos (eq? met 'cosine))
           (h   (faiss-index-ivf-pq d nlist m nb (if cos 'ip met))))
      (super 'init 'from-handle h cos)
      (self 'set-nprobe! np))))

(define-class FaissHNSW (FaissIndex)
  "Hierarchical Navigable Small World graph index (`IndexHNSWFlat`) — fast, high-recall ANN without training!
Usage: (FaissHNSW dim ['M 32] ['metric 'l2] ['ef-search 64] ['ef-construction 40])"
  (constructor (d . opts)
    (let* ((cfg (%faiss-parse-opts opts '((M . 32) (metric . l2) (ef-search . 64) (ef-construction . 40))))
           (M   (dict-ref cfg 'M 32))
           (met (dict-ref cfg 'metric 'l2))
           (efs (dict-ref cfg 'ef-search 64))
           (efc (dict-ref cfg 'ef-construction 40))
           (cos (eq? met 'cosine))
           (h   (faiss-index-hnsw d M (if cos 'ip met))))
      (super 'init 'from-handle h cos)
      (self 'set-param! "efSearch" efs)
      (self 'set-param! "efConstruction" efc))))

(define-class FaissIDMap (FaissIndex)
  "Wraps any `FaissIndex` in `IndexIDMap2` to support custom int64 IDs, `add-with-ids!`, `remove-ids!`, and `reconstruct` by ID.
Usage: (FaissIDMap inner-index)"
  (constructor (inner)
    (let* ((h   (if (is-a? inner FaissIndex) (field inner 'handle) inner))
           (cos (if (is-a? inner FaissIndex) (field inner 'cosine?) #f)))
      (super 'init 'from-handle (faiss-index-id-map h) cos))))

;; ==================== K-Means Clustering Class ====================

(define-class FaissKMeans ()
  "Fast SIMD + OpenMP K-Means clustering backed by FAISS (`faiss::Clustering`).
Usage:
  (define km (FaissKMeans k ['niter 20] ['nredo 1] ['spherical? #f] ['seed 1234]))
  (km 'fit! X)
  (km 'centroids)     ; [k, D] float32 Tensor
  (km 'labels)        ; [N] int64 cluster assignments
  (km 'predict Q)     ; -> (list distances labels) for new queries Q"
  (fields k (niter 20) (nredo 1) (spherical? #f) (seed 1234)
          (centroids #f) (labels #f) (distances #f) (objective 0.0) (index #f))

  (constructor (num-k . opts)
    (let ((cfg (%faiss-parse-opts opts '((niter . 20) (nredo . 1) (spherical? . #f) (seed . 1234)))))
      (setq k          num-k
            niter      (dict-ref cfg 'niter 20)
            nredo      (dict-ref cfg 'nredo 1)
            spherical? (dict-ref cfg 'spherical? #f)
            seed       (dict-ref cfg 'seed 1234))))

  (method (fit! x)
    "Run FAISS K-Means on [N, D] Tensor `x` and populate centroids, labels, distances, objective."
    (let* ((res (faiss-kmeans x k niter nredo spherical? seed #f))
           (c   (dict-ref res 'centroids))
           (d   (c 'size 1))
           (idx (if spherical? (FaissFlatIP d) (FaissFlatL2 d))))
      (idx 'add! c)
      (setq centroids c
            labels    (dict-ref res 'labels)
            distances (dict-ref res 'distances)
            objective (dict-ref res 'objective)
            index     idx)
      self))

  (method (predict queries)
    "Assign new [Q, D] queries to nearest centroids -> (list distances labels)."
    (when (not index) (error "FaissKMeans.predict: call (km 'fit! X) first"))
    (let* ((res (index 'search queries 1))
           (ds  ((car res) 'squeeze -1))
           (ls  ((cadr res) 'squeeze -1)))
      (list ds ls))))

;; ==================== Recall@K Evaluation Helper ====================

(define (faiss-recall@k approx-ids exact-ids)
  "Compute mean Recall@K in [0.0, 1.0] comparing [Q, k] approximate IDs against [Q, k] exact ground-truth IDs."
  (let* ((nq (exact-ids 'size 0))
         (k  (exact-ids 'size 1))
         (a-list (approx-ids '->list))
         (e-list (exact-ids '->list))
         (hits 0))
    (let loop ((as a-list) (es e-list))
      (when (pair? as)
        (let ((gt (car es)))
          (for-each (lambda (id) (when (member id gt) (set! hits (+ hits 1)))) (car as)))
        (loop (cdr as) (cdr es))))
    (/ (* 1.0 hits) (* nq k))))
