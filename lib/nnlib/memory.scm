;; ============================================================================
;; lib/nnlib/memory.scm — Differentiable Key-Value Associative Memory
;; ============================================================================
;;
;; Implements a differentiable Key-Value Associative Memory module:
;;
;;     y = SUM_{i in S(q)} a_i * v_i
;;     a = normalize( sim(q, k_i) / tau )
;;
;; Features:
;;   - Configurable similarity measures:
;;       'scaled-dot (default), 'dot, 'cosine, 'neg-l2 ('l2/'euclidean),
;;       'neg-l2-sq ('l2-sq), 'rbf ('gaussian), 'neg-l1 ('l1/'manhattan),
;;       or any custom differentiable Scheme function `(lambda (q k) -> scores)`
;;   - Configurable normalization schemes:
;;       'softmax (default), 'sparsemax, 'entmax15, 'l1 ('relu-l1/'sum),
;;       'abs-l1, 'l2, 'sigmoid, 'sigmoid-l1, 'hardmax ('ste-argmax),
;;       'none ('identity), or any custom function `(lambda (scores) -> weights)`
;;   - Exact full memory OR top-m sparse retrieval (exact PyTorch `topk` or
;;     large-scale Meta FAISS: Flat, IVF, IVFPQ, SQ8, HNSW, or custom FaissIndex)
;;   - Exact PyTorch autograd through queries, retrieved keys, retrieved values,
;;     and optional learnable temperature & projections (even when FAISS selects
;;     the top-m candidate indices!)
;;   - Supports both parametric trainable memory slots and dynamic episodic memory
;;     (`set-memory!`, `append!`, `write!`, `clear!`, `rebuild-index!`).

;; ==================== Lazy FAISS Loader ====================

(define *mem-faiss-state* 'unloaded) ; 'unloaded | 'available | 'unavailable

(define (%mem-ensure-faiss! required?)
  (when (eq? *mem-faiss-state* 'unloaded)
    (try
      (begin
        (import "faiss")
        (setq *mem-faiss-state* 'available))
      (catch _
        (setq *mem-faiss-state* 'unavailable))))
  (when (and required? (not (eq? *mem-faiss-state* 'available)))
    (error "AssociativeMemory: FAISS requested but unavailable. Run `./scripts/setup_faiss.sh` or `make faiss`, or pass `'use-faiss #f`."))
  (eq? *mem-faiss-state* 'available))

;; ==================== Small Self-Contained Helpers ====================

(define (%mem-make-list n val)
  (let loop ((i 0) (acc '()))
    (if (>= i n) acc (loop (+ i 1) (cons val acc)))))

(define (%mem-take lst n)
  (let loop ((xs lst) (k n) (acc '()))
    (if (or (<= k 0) (null? xs))
        (reverse acc)
        (loop (cdr xs) (- k 1) (cons (car xs) acc)))))

(define (%mem-str-contains? hay needle)
  (let ((hlen (string-length hay))
        (nlen (string-length needle)))
    (cond
      ((= nlen 0) #t)
      ((> nlen hlen) #f)
      (else
       (let loop ((i 0))
         (cond
           ((> (+ i nlen) hlen) #f)
           ((string=? (substring hay i (+ i nlen)) needle) #t)
           (else (loop (+ i 1)))))))))

;; ==================== Normalization Schemes ====================

(define (%mem-apply-mask scores valid-mask fill-val)
  (if valid-mask
      (tensor-where valid-mask scores fill-val)
      scores))

(define (mem-sparsemax scores)
  "Differentiable Sparsemax (Martins & Astudillo, 2016) along the last dimension.
Projects `scores` onto the probability simplex, yielding exact sparse weights summing to 1."
  (let* ((shape  (scores 'shape))
         (m      (list-ref shape (- (length shape) 1)))
         (dev    (scores 'device))
         ;; Shift by max for numerical stability (translation invariant on simplex)
         (z      (- scores (car (scores 'max -1 #t))))
         (sorted (car (z 'sort -1 #t)))                       ; [..., m] descending
         (cumsum (sorted 'cumsum -1))                         ; [..., m]
         (ks     ((tensor-arange 1 (+ m 1) 'dtype 'float32 'device dev)
                  'reshape (append (%mem-make-list (- (length shape) 1) 1) (list m))))
         ;; Support mask: 1 + k * z_(k) > cumsum_k
         (support (tensor-gt (+ 1.0 (* ks sorted)) cumsum))
         (k-z     ((support 'to 'float32) 'sum -1 #t))        ; [..., 1] >= 1
         (k-idx   (((- (k-z 'to 'int64) 1) 'clamp 0 (- m 1)) 'to 'int64)) ; [..., 1]
         (c-kz    (cumsum 'gather -1 k-idx))                  ; [..., 1]
         (tau     (/ (- c-kz 1.0) (k-z 'clamp 1.0 (* 1.0 m)))))
    (nn-relu (- z tau))))

(define (mem-entmax15 scores)
  "Differentiable 1.5-Entmax (Peters, Niculae & Martins, 2019) along the last dimension.
Exact closed-form sparse normalization interpolating between softmax (alpha=1) and sparsemax (alpha=2)."
  (let* ((shape  (scores 'shape))
         (m      (list-ref shape (- (length shape) 1)))
         (dev    (scores 'device))
         ;; Rescale z = (alpha - 1) * scores = 0.5 * scores; shift by max (translation invariant)
         (z0     (* 0.5 scores))
         (z      (- z0 (car (z0 'max -1 #t))))
         (sorted (car (z 'sort -1 #t)))                       ; [..., m] descending
         (ks     ((tensor-arange 1 (+ m 1) 'dtype 'float32 'device dev)
                  'reshape (append (%mem-make-list (- (length shape) 1) 1) (list m))))
         (mean-k (/ (sorted 'cumsum -1) ks))                  ; mu_k
         (sq-k   (/ ((* sorted sorted) 'cumsum -1) ks))       ; E[z^2]_k
         (var-k  (nn-relu (- sq-k (* mean-k mean-k))))        ; Var_k >= 0
         (delta  (- (/ 1.0 ks) var-k))                        ; 1/k - Var_k
         ;; Threshold candidate theta_k = mu_k - sqrt(max(1/k - Var_k, 0))
         (theta-k (- mean-k (tensor-sqrt (+ (nn-relu delta) 1e-12))))
         ;; Support: delta >= 0 and z_(k) > theta_k (k=1 always holds)
         (support (tensor-logical-and (tensor-ge delta -1e-7) (tensor-gt sorted theta-k)))
         (k-z     (((support 'to 'float32) 'sum -1 #t) 'clamp 1.0 (* 1.0 m)))
         (k-idx   (((- (k-z 'to 'int64) 1) 'clamp 0 (- m 1)) 'to 'int64))
         (theta   (theta-k 'gather -1 k-idx))
         (p       (nn-relu (- z theta))))
    (* p p)))

(define (mem-normalize scores scheme . opts)
  "Normalize similarity `scores` ([..., M]) into attention weights `a` ([..., M]).
`scheme` may be a symbol:
  'softmax | 'sparsemax | 'entmax15 | 'l1 ('relu-l1/'sum) | 'abs-l1 | 'l2 |
  'sigmoid | 'sigmoid-l1 | 'hardmax ('argmax/'ste-argmax) | 'none ('identity)
or a custom function `(lambda (scores) -> weights)`.
Optional keyword args: `'eps` (default 1e-8), `'mask` (optional bool validity mask)."
  (let* ((cfg  (%nn-parse-opts opts '((eps . 1e-8) (mask . #f))))
         (eps  (dict-ref cfg 'eps 1e-8))
         (mask (dict-ref cfg 'mask #f)))
    (cond
      ((procedure? scheme)
       (let ((w (scheme (%mem-apply-mask scores mask -1e9))))
         (if mask (* w (mask 'to (w 'dtype))) w)))
      ((eq? scheme 'softmax)
       (nn-softmax (%mem-apply-mask scores mask -1e9) -1))
      ((eq? scheme 'sparsemax)
       (mem-sparsemax (%mem-apply-mask scores mask -1e9)))
      ((eq? scheme 'entmax15)
       (mem-entmax15 (%mem-apply-mask scores mask -1e9)))
      ((or (eq? scheme 'l1) (eq? scheme 'relu-l1) (eq? scheme 'sum))
       (let* ((pos (nn-relu (%mem-apply-mask scores mask 0.0)))
              (pos (if mask (* pos (mask 'to (pos 'dtype))) pos))
              (den (+ (pos 'sum -1 #t) eps)))
         (/ pos den)))
      ((eq? scheme 'abs-l1)
       (let* ((s   (if mask (* scores (mask 'to (scores 'dtype))) scores))
              (den (+ ((s 'abs) 'sum -1 #t) eps)))
         (/ s den)))
      ((eq? scheme 'l2)
       (let* ((s   (if mask (* scores (mask 'to (scores 'dtype))) scores))
              (den (+ (tensor-sqrt (+ ((* s s) 'sum -1 #t) (* eps eps))) eps)))
         (/ s den)))
      ((eq? scheme 'sigmoid)
       (let ((g (nn-sigmoid (%mem-apply-mask scores mask -1e9))))
         (if mask (* g (mask 'to (g 'dtype))) g)))
      ((eq? scheme 'sigmoid-l1)
       (let* ((g   (nn-sigmoid (%mem-apply-mask scores mask -1e9)))
              (g   (if mask (* g (mask 'to (g 'dtype))) g))
              (den (+ (g 'sum -1 #t) eps)))
         (/ g den)))
      ((or (eq? scheme 'hardmax) (eq? scheme 'argmax) (eq? scheme 'ste-argmax))
       ;; Straight-Through Estimator: exact 1-hot forward, softmax backward
       (let* ((ms    (%mem-apply-mask scores mask -1e9))
              (soft  (nn-softmax ms -1))
              (mx    (car (ms 'max -1 #t)))
              (hard0 ((tensor-ge ms mx) 'to (soft 'dtype)))
              ;; Break ties uniformly if multiple maxima exist
              (hard  (/ hard0 (+ (hard0 'sum -1 #t) 1e-12))))
         (+ soft ((- hard soft) 'detach))))
      ((or (eq? scheme 'none) (eq? scheme 'identity))
       (if mask (* scores (mask 'to (scores 'dtype))) scores))
      (else
       (error "mem-normalize: unknown normalization scheme:" scheme)))))

;; ==================== Similarity Measures ====================

(define (%mem-infer-faiss-metric sim)
  (cond
    ((or (eq? sim 'dot) (eq? sim 'scaled-dot)) 'ip)
    ((eq? sim 'cosine) 'cosine)
    ((or (eq? sim 'neg-l2) (eq? sim 'l2) (eq? sim 'euclidean)
         (eq? sim 'neg-l2-sq) (eq? sim 'l2-sq)
         (eq? sim 'rbf) (eq? sim 'gaussian)) 'l2)
    ((or (eq? sim 'neg-l1) (eq? sim 'l1) (eq? sim 'manhattan)) 'l1)
    (else 'l2)))

(define (mem-similarity-dense q keys sim . opts)
  "Compute dense pairwise similarity between queries `q` ([B, Dk]) and `keys` ([N, Dk]) -> [B, N].
`sim` may be:
  'scaled-dot | 'dot | 'cosine | 'neg-l2 ('l2/'euclidean) | 'neg-l2-sq ('l2-sq) |
  'rbf ('gaussian) | 'neg-l1 ('l1/'manhattan) | custom function `(lambda (q k) -> [B, N])`."
  (let* ((cfg   (%nn-parse-opts opts '((eps . 1e-8) (sigma . 1.0))))
         (eps   (dict-ref cfg 'eps 1e-8))
         (sigma (dict-ref cfg 'sigma 1.0))
         (dk    (cadr (q 'shape))))
    (cond
      ((procedure? sim) (sim q keys))
      ((eq? sim 'dot)
       (@ q (keys 't)))
      ((eq? sim 'scaled-dot)
       (* (@ q (keys 't)) (/ 1.0 (sqrt (* 1.0 dk)))))
      ((eq? sim 'cosine)
       (let* ((qn (/ q (+ (tensor-sqrt (+ ((* q q) 'sum -1 #t) (* eps eps))) eps)))
              (kn (/ keys (+ (tensor-sqrt (+ ((* keys keys) 'sum -1 #t) (* eps eps))) eps))))
         (@ qn (kn 't))))
      ((or (eq? sim 'neg-l2-sq) (eq? sim 'l2-sq))
       ;; Exact differentiable ||q - k||^2 via (||q||^2 + ||k||^2 - 2 q k^T), clamped >= 0
       (let* ((q2 ((* q q) 'sum -1 #t))                  ; [B, 1]
              (k2 (((* keys keys) 'sum -1 #t) 't))       ; [1, N]
              (d2 (nn-relu (+ q2 k2 (* -2.0 (@ q (keys 't)))))))
         (- 0.0 d2)))
      ((or (eq? sim 'neg-l2) (eq? sim 'l2) (eq? sim 'euclidean))
       (let* ((q2 ((* q q) 'sum -1 #t))
              (k2 (((* keys keys) 'sum -1 #t) 't))
              (d2 (nn-relu (+ q2 k2 (* -2.0 (@ q (keys 't)))))))
         (- 0.0 (tensor-sqrt (+ d2 1e-12)))))
      ((or (eq? sim 'rbf) (eq? sim 'gaussian))
       (let* ((q2 ((* q q) 'sum -1 #t))
              (k2 (((* keys keys) 'sum -1 #t) 't))
              (d2 (nn-relu (+ q2 k2 (* -2.0 (@ q (keys 't))))))
              (denom (* 2.0 sigma sigma)))
         (tensor-exp (- 0.0 (/ d2 denom)))))
      ((or (eq? sim 'neg-l1) (eq? sim 'l1) (eq? sim 'manhattan))
       ;; [B, 1, Dk] - [1, N, Dk] -> [B, N]
       (let ((diff (- (q 'unsqueeze 1) (keys 'unsqueeze 0))))
         (- 0.0 ((diff 'abs) 'sum -1))))
      (else
       (error "mem-similarity-dense: unknown similarity measure:" sim)))))

(define (mem-similarity-batched q k-top sim . opts)
  "Compute differentiable batched similarity between queries `q` ([B, Dk]) and
per-query retrieved keys `k-top` ([B, M, Dk]) -> [B, M]."
  (let* ((cfg   (%nn-parse-opts opts '((eps . 1e-8) (sigma . 1.0))))
         (eps   (dict-ref cfg 'eps 1e-8))
         (sigma (dict-ref cfg 'sigma 1.0))
         (dk    (cadr (q 'shape)))
         (q3    (q 'unsqueeze 1)))                       ; [B, 1, Dk]
    (cond
      ((procedure? sim)
       (let ((res (sim q3 k-top)))
         (if (= (res 'ndim) 3) (res 'squeeze 1) res)))
      ((eq? sim 'dot)
       ((* q3 k-top) 'sum -1))
      ((eq? sim 'scaled-dot)
       (* ((* q3 k-top) 'sum -1) (/ 1.0 (sqrt (* 1.0 dk)))))
      ((eq? sim 'cosine)
       (let* ((qn (/ q3 (+ (tensor-sqrt (+ ((* q3 q3) 'sum -1 #t) (* eps eps))) eps)))
              (kn (/ k-top (+ (tensor-sqrt (+ ((* k-top k-top) 'sum -1 #t) (* eps eps))) eps))))
         ((* qn kn) 'sum -1)))
      ((or (eq? sim 'neg-l2-sq) (eq? sim 'l2-sq))
       (let ((diff (- q3 k-top)))
         (- 0.0 ((* diff diff) 'sum -1))))
      ((or (eq? sim 'neg-l2) (eq? sim 'l2) (eq? sim 'euclidean))
       (let* ((diff (- q3 k-top))
              (d2   ((* diff diff) 'sum -1)))
         (- 0.0 (tensor-sqrt (+ d2 1e-12)))))
      ((or (eq? sim 'rbf) (eq? sim 'gaussian))
       (let* ((diff  (- q3 k-top))
              (d2    ((* diff diff) 'sum -1))
              (denom (* 2.0 sigma sigma)))
         (tensor-exp (- 0.0 (/ d2 denom)))))
      ((or (eq? sim 'neg-l1) (eq? sim 'l1) (eq? sim 'manhattan))
       (let ((diff (- q3 k-top)))
         (- 0.0 ((diff 'abs) 'sum -1))))
      (else
       (error "mem-similarity-batched: unknown similarity measure:" sim)))))

;; ==================== AssociativeMemory Module ====================

(define-class AssociativeMemory (Module)
  "Differentiable Key-Value Associative Memory (`Module` subclass):
    y = SUM_{i in S(q)} a_i * v_i,   where a = normalize( sim(q, k_i) / temperature )

Constructors:
  (AssociativeMemory num-slots key-dim value-dim [opts...])
  (AssociativeMemory 'from-tensors keys-tensor values-tensor [opts...])

Options:
  'similarity        'scaled-dot (default) | 'dot | 'cosine | 'neg-l2 | 'neg-l2-sq |
                     'rbf | 'neg-l1 | (lambda (q k) -> scores)
  'normalization     'softmax (default) | 'sparsemax | 'entmax15 | 'l1 | 'abs-l1 |
                     'l2 | 'sigmoid | 'sigmoid-l1 | 'hardmax | 'none | (lambda (s) -> a)
  'temperature       positive scalar (default 1.0)
  'learnable-temp    #t/#f (default #f; makes log-temperature a trainable parameter)
  'sigma             RBF bandwidth when 'similarity is 'rbf (default 1.0)
  'eps               numerical stability epsilon (default 1e-8)
  'trainable-keys    #t/#f (default #t for parametric ctor, #f for 'from-tensors)
  'trainable-values  #t/#f (default #t for parametric ctor, #f for 'from-tensors)
  'query-dim         optional input query dim; adds a trainable Linear(query-dim -> key-dim)
  'out-dim           optional output dim; adds a trainable Linear(value-dim -> out-dim)
  'init-scale        stddev for random key/value initialization (default (/ 1.0 (sqrt key-dim)))
  'top-m             #f (full exact sum) or integer m (use only top-m matches)
  'use-faiss         'auto (default: use FAISS if top-m is set & FAISS is built) | #t | #f
  'faiss-factory     FAISS index_factory string (default \"Flat\"; e.g. \"HNSW32\", \"IVF128,Flat\", \"IVF256,SQ8\")
  'faiss-metric      'auto (default, inferred from 'similarity) | 'l2 | 'ip | 'cosine | 'l1
  'faiss-nprobe      IVF nprobe (default 16)
  'faiss-ef-search   HNSW efSearch (default 64)
  'faiss-index       optional pre-built `FaissIndex` instance
  'sync-every        #f (default) or integer k: auto-rebuild FAISS index every k forward calls
                     when keys are trainable
  'device            'cpu (default) | 'xpu | 'cuda

Key Methods:
  (mem q) / (mem 'forward q [ext-keys ext-values]) -> y ([..., out-dim/value-dim])
  (mem 'retrieve q [ext-keys ext-values])          -> dict('output, 'weights, 'scores, 'indices)
  (mem 'energy q)                                  -> Modern Hopfield energy scalar/batch
  (mem 'size) / (mem 'key-dim) / (mem 'value-dim) / (mem 'keys) / (mem 'values)
  (mem 'set-memory! new-keys new-values)           ; replace keys & values
  (mem 'append! new-keys new-values)               ; append entries (updates FAISS index)
  (mem 'write! indices new-keys new-values)        ; overwrite selected slots in place
  (mem 'clear!)                                    ; empty dynamic memory
  (mem 'rebuild-index!)                            ; sync/rebuild FAISS index from current keys
  (mem 'faiss-index)                               ; return underlying FaissIndex or #f
  (mem 'set-top-m! m) / (mem 'set-similarity! s) / (mem 'set-normalization! n) / (mem 'set-temperature! t)"

  (fields (key-dim 0) (value-dim 0)
          (keys #f) (values #f)
          (trainable-keys? #t) (trainable-values? #t)
          (similarity 'scaled-dot)
          (normalization 'softmax)
          (temperature 1.0)
          (learnable-temp? #f)
          (log-temp #f)
          (sigma 1.0)
          (eps 1e-8)
          (q-proj #f) (out-proj #f)
          (top-m #f)
          (use-faiss 'auto)
          (faiss-factory "Flat")
          (faiss-metric 'auto)
          (faiss-nprobe 16)
          (faiss-ef-search 64)
          (faiss-idx #f)
          (faiss-custom? #f)
          (index-dirty? #t)
          (sync-every #f)
          (step-count 0))

  (constructor args
    (let* ((from-t? (and (not (null? args)) (eq? (car args) 'from-tensors)))
           (opts    (if from-t?
                        (begin
                          (when (< (length args) 3)
                            (error "AssociativeMemory 'from-tensors expects (keys values [opts...])"))
                          (cdddr args))
                        (begin
                          (when (< (length args) 3)
                            (error "AssociativeMemory expects (num-slots key-dim value-dim [opts...])"))
                          (cdddr args))))
           (def-tr  (not from-t?))
           (cfg     (%nn-parse-opts opts
                      (list (cons 'similarity 'scaled-dot)
                            (cons 'normalization 'softmax)
                            (cons 'temperature 1.0)
                            (cons 'learnable-temp #f)
                            (cons 'sigma 1.0)
                            (cons 'eps 1e-8)
                            (cons 'trainable-keys def-tr)
                            (cons 'trainable-values def-tr)
                            (cons 'query-dim #f)
                            (cons 'out-dim #f)
                            (cons 'init-scale #f)
                            (cons 'top-m #f)
                            (cons 'use-faiss 'auto)
                            (cons 'faiss-factory "Flat")
                            (cons 'faiss-metric 'auto)
                            (cons 'faiss-nprobe 16)
                            (cons 'faiss-ef-search 64)
                            (cons 'faiss-index #f)
                            (cons 'sync-every #f)
                            (cons 'device 'cpu))))
           (dev     (dict-ref cfg 'device 'cpu)))
      (setq device            dev
            similarity        (dict-ref cfg 'similarity 'scaled-dot)
            normalization     (dict-ref cfg 'normalization 'softmax)
            temperature       (dict-ref cfg 'temperature 1.0)
            learnable-temp?   (dict-ref cfg 'learnable-temp #f)
            sigma             (dict-ref cfg 'sigma 1.0)
            eps               (dict-ref cfg 'eps 1e-8)
            trainable-keys?   (dict-ref cfg 'trainable-keys def-tr)
            trainable-values? (dict-ref cfg 'trainable-values def-tr)
            top-m             (dict-ref cfg 'top-m #f)
            use-faiss         (dict-ref cfg 'use-faiss 'auto)
            faiss-factory     (dict-ref cfg 'faiss-factory "Flat")
            faiss-metric      (dict-ref cfg 'faiss-metric 'auto)
            faiss-nprobe      (dict-ref cfg 'faiss-nprobe 16)
            faiss-ef-search   (dict-ref cfg 'faiss-ef-search 64)
            faiss-idx         (dict-ref cfg 'faiss-index #f)
            faiss-custom?     (if (dict-ref cfg 'faiss-index #f) #t #f)
            sync-every        (dict-ref cfg 'sync-every #f)
            index-dirty?      (not faiss-custom?))
      (when (<= temperature 0)
        (error "AssociativeMemory: temperature must be > 0"))
      (when learnable-temp?
        (setq log-temp (%nn-leaf-tensor (tensor (list (log (* 1.0 temperature))) 'dtype 'float32) dev)))
      (if from-t?
          (let* ((kt (cadr args))
                 (vt (caddr args))
                 (ks (kt 'shape))
                 (vs (vt 'shape)))
            (when (or (not (= (length ks) 2)) (not (= (length vs) 2)))
              (error "AssociativeMemory 'from-tensors: keys [N, Dk] and values [N, Dv] must be 2D"))
            (when (not (= (car ks) (car vs)))
              (error "AssociativeMemory 'from-tensors: keys and values must have same row count N"))
            (setq key-dim   (cadr ks)
                  value-dim (cadr vs)
                  keys      (if trainable-keys?
                                (%nn-leaf-tensor (kt 'to 'float32) dev)
                                (((kt 'detach) 'to 'float32) 'to dev))
                  values    (if trainable-values?
                                (%nn-leaf-tensor (vt 'to 'float32) dev)
                                (((vt 'detach) 'to 'float32) 'to dev))))
          (let* ((n     (car args))
                 (dk    (cadr args))
                 (dv    (caddr args))
                 (scale (or (dict-ref cfg 'init-scale #f) (/ 1.0 (sqrt (max 1.0 (* 1.0 dk)))))))
            (setq key-dim   dk
                  value-dim dv)
            (if (> n 0)
                (let ((k0 (* (tensor-randn (list n dk) 'dtype 'float32 'device dev) scale))
                      (v0 (* (tensor-randn (list n dv) 'dtype 'float32 'device dev) scale)))
                  (setq keys   (if trainable-keys?   (%nn-leaf-tensor k0 dev) k0)
                        values (if trainable-values? (%nn-leaf-tensor v0 dev) v0)))
                (setq keys   (tensor-zeros (list 0 dk) 'dtype 'float32 'device dev)
                      values (tensor-zeros (list 0 dv) 'dtype 'float32 'device dev)))))
      (let ((qd (dict-ref cfg 'query-dim #f))
            (od (dict-ref cfg 'out-dim #f)))
        (when qd (setq q-proj   (Linear qd key-dim 'device dev)))
        (when od (setq out-proj (Linear value-dim od 'device dev))))
      ;; Build FAISS index upfront if explicitly requested and non-empty
      (when (and top-m (not faiss-custom?) (self 'faiss-active?) (> (self 'size) 0))
        (self 'rebuild-index!))))

  ;; ---- Module protocol hooks ----

  (method (own-parameters)
    (let ((ps '()))
      (when (and trainable-keys? keys (> (self 'size) 0))
        (setq ps (cons keys ps)))
      (when (and trainable-values? values (> (self 'size) 0))
        (setq ps (cons values ps)))
      (when (and learnable-temp? log-temp)
        (setq ps (cons log-temp ps)))
      (reverse ps)))

  (method (submodules)
    (let ((ms '()))
      (when q-proj   (setq ms (cons q-proj ms)))
      (when out-proj (setq ms (cons out-proj ms)))
      (reverse ms)))

  (method (move-own-parameters! dev)
    (when (and trainable-keys? keys)
      (setq keys (%nn-leaf-tensor keys dev)))
    (when (and trainable-values? values)
      (setq values (%nn-leaf-tensor values dev)))
    (when (and learnable-temp? log-temp)
      (setq log-temp (%nn-leaf-tensor log-temp dev)))
    self)

  (method (move-buffers! dev)
    (when (and (not trainable-keys?) keys)
      (setq keys (keys 'to dev)))
    (when (and (not trainable-values?) values)
      (setq values (values 'to dev)))
    self)

  ;; ---- Introspection & Configuration ----

  (method (size)      "Return number of stored key-value slots N." (if keys (car (keys 'shape)) 0))
  (method (key-dim)   "Return key dimensionality Dk." key-dim)
  (method (value-dim) "Return value dimensionality Dv." value-dim)
  (method (keys)      "Return memory keys tensor [N, Dk]." keys)
  (method (values)    "Return memory values tensor [N, Dv]." values)
  (method (faiss-index) "Return underlying FaissIndex (or #f if not using FAISS)." faiss-idx)

  (method (effective-temperature)
    "Return current positive temperature (tensor if learnable, else scalar)."
    (if learnable-temp?
        (tensor-exp log-temp)
        temperature))

  (method (faiss-active?)
    "Return #t if FAISS will be used for top-m retrieval."
    (cond
      ((eq? use-faiss #f) #f)
      ((eq? use-faiss #t) (%mem-ensure-faiss! #t))
      (else (and top-m (%mem-ensure-faiss! #f)))))

  (method (set-similarity! sim)
    "Change similarity measure dynamically."
    (setq similarity sim)
    (when (and (eq? faiss-metric 'auto) (not faiss-custom?))
      (setq index-dirty? #t))
    self)

  (method (set-normalization! norm)
    "Change normalization scheme dynamically."
    (setq normalization norm)
    self)

  (method (set-temperature! t)
    "Set temperature (must be > 0)."
    (when (<= t 0) (error "AssociativeMemory: temperature must be > 0"))
    (setq temperature t)
    (when learnable-temp?
      (no-grad (log-temp 'copy! (tensor (list (log (* 1.0 t))) 'dtype 'float32 'device device))))
    self)

  (method (set-top-m! m)
    "Set top-m retrieval count (`#f` for exact full memory, or positive integer `m`)."
    (setq top-m m)
    (when (and top-m (not faiss-custom?) (not faiss-idx) (self 'faiss-active?) (> (self 'size) 0))
      (setq index-dirty? #t))
    self)

  ;; ---- Dynamic Memory Mutation & FAISS Indexing ----

  (method (set-memory! new-keys new-values)
    "Replace memory keys [N, Dk] and values [N, Dv]; marks FAISS index dirty."
    (let ((ks (new-keys 'shape))
          (vs (new-values 'shape)))
      (when (or (not (= (length ks) 2)) (not (= (length vs) 2))
                (not (= (car ks) (car vs))))
        (error "AssociativeMemory set-memory!: expected matching 2D [N, Dk] and [N, Dv] tensors"))
      (setq key-dim      (cadr ks)
            value-dim    (cadr vs)
            keys         (if trainable-keys?
                             (%nn-leaf-tensor (new-keys 'to 'float32) device)
                             (((new-keys 'detach) 'to 'float32) 'to device))
            values       (if trainable-values?
                             (%nn-leaf-tensor (new-values 'to 'float32) device)
                             (((new-values 'detach) 'to 'float32) 'to device))
            index-dirty? #t)
      self))

  (method (append! new-keys new-values)
    "Append new key-value pairs [M, Dk] and [M, Dv] to memory (updates FAISS incrementally when possible)."
    (let* ((nk (if (= (new-keys 'ndim) 1) (new-keys 'unsqueeze 0) new-keys))
           (nv (if (= (new-values 'ndim) 1) (new-values 'unsqueeze 0) new-values))
           (nk-dev (((nk 'detach) 'to 'float32) 'to device))
           (nv-dev (((nv 'detach) 'to 'float32) 'to device))
           (old-n  (self 'size))
           (cat-k  (if (> old-n 0) (tensor-cat (list (keys 'detach) nk-dev) 0) nk-dev))
           (cat-v  (if (> old-n 0) (tensor-cat (list (values 'detach) nv-dev) 0) nv-dev)))
      (setq keys   (if trainable-keys?   (%nn-leaf-tensor cat-k device) cat-k)
            values (if trainable-values? (%nn-leaf-tensor cat-v device) cat-v))
      ;; Incrementally add to an already-synced trained FAISS index, else mark dirty
      (if (and faiss-idx (not index-dirty?) (faiss-idx 'trained?))
          (faiss-idx 'add! ((nk-dev 'to 'cpu) 'contiguous))
          (setq index-dirty? #t))
      self))

  (method (write! indices new-keys new-values)
    "Overwrite memory slots at 1D int64 `indices` with `new-keys` and `new-values` (in-place)."
    (no-grad
      (let* ((idx-list (if (tensor? indices) (indices '->list)
                           (if (list? indices) indices (list indices))))
             (nk (if (= (new-keys 'ndim) 1) (new-keys 'unsqueeze 0) new-keys))
             (nv (if (= (new-values 'ndim) 1) (new-values 'unsqueeze 0) new-values))
             (nk-dev ((nk 'to 'float32) 'to device))
             (nv-dev ((nv 'to 'float32) 'to device)))
        (let loop ((i 0) (rem idx-list))
          (when (not (null? rem))
            (let ((slot (car rem)))
              ((keys 'select 0 slot) 'copy! (nk-dev 'select 0 i))
              ((values 'select 0 slot) 'copy! (nv-dev 'select 0 i)))
            (loop (+ i 1) (cdr rem))))))
    (setq index-dirty? #t)
    self)

  (method (clear!)
    "Clear all entries from dynamic memory and reset any FAISS index."
    (setq keys         (tensor-zeros (list 0 key-dim) 'dtype 'float32 'device device)
          values       (tensor-zeros (list 0 value-dim) 'dtype 'float32 'device device)
          index-dirty? #t)
    (when faiss-idx (faiss-idx 'reset!))
    self)

  (method (rebuild-index!)
    "Rebuild (and train if needed) the FAISS index from the current `keys` tensor."
    (%mem-ensure-faiss! #t)
    (let ((n (self 'size)))
      (when (= n 0)
        (error "AssociativeMemory rebuild-index!: cannot index empty memory (N = 0)"))
      (let* ((k-cpu  (((keys 'detach) 'to 'cpu) 'contiguous))
             (metric (if (eq? faiss-metric 'auto)
                         (%mem-infer-faiss-metric similarity)
                         faiss-metric)))
        (if faiss-custom?
            (begin
              (faiss-idx 'reset!)
              (when (not (faiss-idx 'trained?))
                (faiss-idx 'train! k-cpu))
              (faiss-idx 'add! k-cpu))
            (let ((idx (FaissIndex key-dim faiss-factory 'metric metric)))
              (when (not (idx 'trained?))
                (idx 'train! k-cpu))
              (idx 'add! k-cpu)
              (when (%mem-str-contains? faiss-factory "IVF")
                (idx 'set-nprobe! faiss-nprobe))
              (when (%mem-str-contains? faiss-factory "HNSW")
                (idx 'set-ef-search! faiss-ef-search))
              (setq faiss-idx idx)))
        (setq index-dirty? #f)
        self)))

  ;; ---- Core Retrieval & Forward Pass ----

  (method (retrieve q . ext)
    "Query memory and return a dict with keys `'output` (y), `'weights` (a), `'scores` (s), `'indices` (idx or #f).
Supports 1D `[Dk]`, 2D `[B, Dk]`, or N-D `[..., Dk]` queries.
Optional arguments `(mem 'retrieve q ext-keys ext-values)` query external tensors directly."
    (let* ((use-ext? (not (null? ext)))
           (K        (if use-ext? (car ext) keys))
           (V        (if use-ext? (cadr ext) values))
           (n        (car (K 'shape)))
           (q-orig   (if q-proj (q-proj q) q))
           (q-shape  (q-orig 'shape))
           (q-ndim   (length q-shape))
           (lead     (if (= q-ndim 1) '() (%mem-take q-shape (- q-ndim 1))))
           (q2d      (if (= q-ndim 1)
                         (q-orig 'unsqueeze 0)
                         (q-orig 'reshape (list -1 (list-ref q-shape (- q-ndim 1))))))
           (B        (car (q2d 'shape)))
           (temp     (self 'effective-temperature))
           (do-topm? (and top-m (> top-m 0) (< top-m n)))
           (m        (if do-topm? top-m n))
           (use-f?   (and do-topm? (not use-ext?) (self 'faiss-active?))))
      (when (= n 0)
        (error "AssociativeMemory: cannot query empty memory (N = 0)"))
      ;; Periodic auto-sync of FAISS index during trainable-keys optimization
      (when use-f?
        (setq step-count (+ step-count 1))
        (when (or index-dirty?
                  (not faiss-idx)
                  (and sync-every trainable-keys? (= (modulo step-count sync-every) 0)))
          (self 'rebuild-index!)))
      (let* ((res
               (cond
                 ;; Case 1: Large-scale sparse top-m via FAISS + exact differentiable PyTorch gather & re-score
                 (use-f?
                  (let* ((q-cpu   (((q2d 'detach) 'to 'cpu) 'contiguous))
                         (search  (faiss-idx 'search q-cpu m))
                         (raw-idx (cadr search))                        ; [B, m] int64 on CPU
                         (idx-dev (raw-idx 'to device))
                         (valid   (tensor-ge idx-dev 0))                ; [B, m] bool (guard IVF/HNSW -1)
                         (safe-i  ((idx-dev 'clamp 0 (- n 1)) 'to 'int64)) ; [B, m] int64
                         ;; Differentiable sparse gather of keys & values via torch::embedding
                         (k-top   (nn-embedding safe-i K))              ; [B, m, Dk]
                         (v-top   (nn-embedding safe-i V))              ; [B, m, Dv]
                         ;; Exact differentiable similarity on retrieved keys
                         (scores  (mem-similarity-batched q2d k-top similarity 'eps eps 'sigma sigma))
                         (scaled  (/ scores temp))
                         (weights (mem-normalize scaled normalization 'eps eps 'mask valid))
                         ;; y = SUM_j a_j v_j : [B, 1, m] @ [B, m, Dv] -> [B, Dv]
                         (y2d     ((tensor-bmm (weights 'unsqueeze 1) v-top) 'squeeze 1)))
                    (list y2d weights scores idx-dev)))

                 ;; Case 2: Exact PyTorch top-m without FAISS (works for any device, external K/V, or custom sim)
                 (do-topm?
                  (let* ((all-s   (mem-similarity-dense q2d K similarity 'eps eps 'sigma sigma)) ; [B, N]
                         (tk      (tensor-topk all-s m -1 #t))
                         (top-s   (car tk))                             ; [B, m]
                         (top-idx (cadr tk))                            ; [B, m] int64
                         (v-top   (nn-embedding top-idx V))             ; [B, m, Dv]
                         (scaled  (/ top-s temp))
                         (weights (mem-normalize scaled normalization 'eps eps))
                         (y2d     ((tensor-bmm (weights 'unsqueeze 1) v-top) 'squeeze 1)))
                    (list y2d weights top-s top-idx)))

                 ;; Case 3: Exact full associative memory y = a @ V
                 (else
                  (let* ((scores  (mem-similarity-dense q2d K similarity 'eps eps 'sigma sigma)) ; [B, N]
                         (scaled  (/ scores temp))
                         (weights (mem-normalize scaled normalization 'eps eps))                ; [B, N]
                         (y2d     (@ weights V)))                                               ; [B, Dv]
                    (list y2d weights scores #f)))))
             (y2d     (car res))
             (y2d-out (if out-proj (out-proj y2d) y2d))
             (out-d   (cadr (y2d-out 'shape)))
             (weights (cadr res))
             (scores  (caddr res))
             (indices (cadddr res))
             (y-final (if (= q-ndim 1)
                          (y2d-out 'squeeze 0)
                          (y2d-out 'reshape (append lead (list out-d)))))
             (w-final (if (= q-ndim 1)
                          (weights 'squeeze 0)
                          (weights 'reshape (append lead (list m)))))
             (s-final (if (= q-ndim 1)
                          (scores 'squeeze 0)
                          (scores 'reshape (append lead (list m)))))
             (i-final (if (not indices) #f
                          (if (= q-ndim 1)
                              (indices 'squeeze 0)
                              (indices 'reshape (append lead (list m))))))
             (out (make-dict)))
        (dict-set! out 'output  y-final)
        (dict-set! out 'weights w-final)
        (dict-set! out 'scores  s-final)
        (dict-set! out 'indices i-final)
        out)))

  (method (forward q . ext)
    "Forward pass returning retrieved output tensor `y` ([..., value-dim/out-dim])."
    (dict-ref (apply send self 'retrieve (cons q ext)) 'output))

  (method (energy q . ext)
    "Compute Modern Hopfield energy E(q) = -tau * logsumexp(sim(q, k_i) / tau) + 0.5 * ||q||^2.
Useful for EBM / iterative Hopfield retrieval (`q_{t+1} = mem(q_t)`)."
    (let* ((ret    (apply send self 'retrieve (cons q ext)))
           (scores (dict-ref ret 'scores))
           (temp   (self 'effective-temperature))
           (scaled (/ scores temp))
           (mx     (car (scaled 'max -1 #t)))
           (lse    (+ (mx 'squeeze -1) (tensor-log ((tensor-exp (- scaled mx)) 'sum -1))))
           (q-norm (* 0.5 ((* q q) 'sum -1))))
      (- q-norm (* temp lse)))))

;; Convenience alias
(define KeyValueMemory AssociativeMemory)
