;; ============================================================================
;; packages/jepa/diagnostics.scm — Content–Geometry & Collapse Diagnostics
;; ============================================================================
;;
;; Exact evaluation metrics from Ren, Wang, Hoang, Kuang, LeCun (arXiv:2611.35007,
;; Section 3 & Appendix C.5) for evaluating JEPA world model representations:
;;
;;   Content Metrics (linear / ridge readouts on held-out episodes):
;;     - `ridge-probe-fit`            : Closed-form Ridge regression (X^T X + alpha I)^-1 X^T Y
;;     - `ridge-probe-predict`        : Predict target state factors from latents
;;     - `ridge-probe-r2`             : Held-out R^2 (fit on train split, scored on test split)
;;     - `roc-auc-score`              : Exact Mann-Whitney / Wilcoxon ROC-AUC for binary labels
;;     - `linear-probe-auc`           : Ridge-fitted linear binary probe ROC-AUC (e.g. contact detection)
;;
;;   Geometry Metrics:
;;     - `spearman-correlation`       : Spearman rank correlation rho in [-1, 1]
;;     - `distance-rank-correlation`  : Spearman rho between pairwise latent L2 & true state distances
;;     - `knn-overlap`                : Mean k-NN neighborhood overlap between latent & true state spaces
;;     - `trajectory-jaggedness`      : Eq. 4 moving-average path-length ratio J (>= 1, ~1 = smooth)
;;     - `covariance-eigenvalues`     : Descending eigenvalues of latent covariance matrix
;;     - `participation-ratio`        : Eq. 5 effective dimension PR = (sum mu_i)^2 / (sum mu_i^2)
;;     - `effective-rank`             : Roy-Vetterli spectral entropy rank exp(-sum p_i log p_i)
;;     - `singular-value-spectrum`    : Normalized singular values of centered latent matrix
;;
;;   Combined Diagnostics:
;;     - `collapse-diagnostics`       : One-call `#dict` checking collapse & spectrum health
;;     - `evaluate-world-model`       : Complete Content + Geometry evaluation report `#dict`

;; ==================== 0. State-to-Tensor Adapter ====================

(define (%diag->tensor x)
  "Accept either a `State` (flattening to `[B, T, D]`), a raw 5D `[B, T, C, H, W]` tensor, or any raw `Tensor`."
  (cond
    ((is-a? x State)
     (let* ((B   (field x 'batch-size))
            (T   (field x 'seq-len))
            (parts (map (lambda (m)
                          (let ((t5 (x 'get m)))
                            (t5 'reshape (list B T -1))))
                        (x 'modalities))))
       (if (= (length parts) 1) (car parts) (tensor-cat parts 2))))
    ((and (tensor? x) (= (x 'ndim) 5))
     (x 'reshape (list (x 'size 0) (x 'size 1) -1)))
    (else x)))

;; ==================== 1. Content Metrics: Ridge Probe R^2 & ROC-AUC ====================

(define (ridge-probe-fit z y . opts)
  "Fit a closed-form Ridge regression readout `y_hat = z @ W + b` with L2 penalty `alpha` (default 1.0).
`z`: `State` or `[N, D]` latent matrix; `y`: `State` or `[N, K]` / `[N]` target state factors.
Returns `#dict` with `'weight` `[D, K]` and `'bias` `[1, K]`."
  (let* ((cfg   (%nn-parse-opts opts '((alpha . 1.0))))
         (alpha (dict-ref cfg 'alpha 1.0))
         (z2    (no-grad ((%jepa-flatten-tokens (%diag->tensor z)) 'detach)))
         (y0    (no-grad ((%diag->tensor y) 'detach)))
         (y2    (if (= (y0 'ndim) 1) (y0 'unsqueeze 1) (y0 'reshape (list (z2 'size 0) -1))))
         (N     (z2 'size 0))
         (D     (z2 'size 1))
         (dev   (z2 'device))
         (dt    (z2 'dtype))
         (z-mu  (z2 'mean 0 #t))
         (y-mu  (y2 'mean 0 #t))
         (zc    (z2 'sub z-mu))
         (yc    (y2 'sub y-mu))
         (ztz   ((zc 'transpose 0 1) 'matmul zc))
         (reg   (((tensor-eye D 'device dev) 'to dt) 'mul (exact->inexact alpha)))
         (rhs   ((zc 'transpose 0 1) 'matmul yc))
         (W     (linalg-solve (ztz 'add reg) rhs))
         (b     (y-mu 'sub (z-mu 'matmul W)))
         (d     (make-dict)))
    (dict-set! d 'weight W)
    (dict-set! d 'bias   b)
    (dict-set! d 'alpha  alpha)
    d))

(define (ridge-probe-predict probe z)
  "Apply a fitted Ridge probe (`ridge-probe-fit`) to latents `z` (`State` or `[N, D]`) -> `[N, K]`."
  (no-grad
    (let ((z2 ((%jepa-flatten-tokens (%diag->tensor z)) 'detach))
          (W  (dict-ref probe 'weight))
          (b  (dict-ref probe 'bias)))
      ((z2 'matmul W) 'add b))))

(define (ridge-probe-r2 z-train y-train z-test y-test . opts)
  "Fit Ridge regression (default `alpha=1.0`, arXiv:2611.35007 Appendix C.5) on `(z-train, y-train)`
and return held-out coefficient of determination `R^2` (scalar float) on `(z-test, y-test)`.
  R^2 = 1 - sum((y - y_hat)^2) / sum((y - mean(y))^2)."
  (no-grad
    (let* ((probe (apply ridge-probe-fit z-train y-train opts))
           (pred  (ridge-probe-predict probe z-test))
           (y0    ((%diag->tensor y-test) 'detach))
           (y2    (if (= (y0 'ndim) 1) (y0 'unsqueeze 1) (y0 'reshape (list (pred 'size 0) -1))))
           (err   (y2 'sub pred))
           (ss-res ((err 'mul err) 'sum))
           (yc     (y2 'sub (y2 'mean 0 #t)))
           (ss-tot (((yc 'mul yc) 'sum) 'add 1e-12)))
      (- 1.0 ((ss-res 'div ss-tot) 'item)))))

(define (roc-auc-score scores labels)
  "Compute exact ROC-AUC for binary labels `{0, 1}` given continuous prediction `scores` (1D tensors).
Returns scalar float in `[0, 1]` (`0.5` = chance, `1.0` = perfect separation)."
  (no-grad
    (let* ((s    ((tensor-to (scores 'detach) 'cpu) 'reshape '(-1)))
           (y    ((tensor-to (labels 'detach) 'cpu) 'reshape '(-1)))
           (n    (s 'size 0))
           ;; Sort ascending by score and compute average ranks for ties
           (ord  (tensor-argsort s 0 #f))
           (s-l  (let lp ((i 0) (acc '()))
                   (if (>= i n) (reverse acc)
                       (let ((idx ((ord 'select 0 i) 'item)))
                         (lp (+ i 1) (cons (list ((s 'select 0 idx) 'item)
                                                 ((y 'select 0 idx) 'item))
                                           acc))))))
           (n-pos 0)
           (n-neg 0)
           (rank-sum 0.0)
           (v (list->vector s-l)))
      ;; Walk sorted vector, averaging ranks across tied scores
      (let loop ((i 0))
        (when (< i n)
          (let ((sc (car (vector-ref v i))))
            (let find-end ((j (+ i 1)))
              (if (and (< j n) (= (car (vector-ref v j)) sc))
                  (find-end (+ j 1))
                  (let ((avg-rank (* 0.5 (+ (+ i 1) j)))) ;; 1-based average rank
                    (for* (k i j)
                      (if (> (cadr (vector-ref v k)) 0.5)
                          (begin (set! n-pos (+ n-pos 1))
                                 (set! rank-sum (+ rank-sum avg-rank)))
                          (set! n-neg (+ n-neg 1))))
                    (loop j)))))))
      (if (or (= n-pos 0) (= n-neg 0))
          0.5
          (/ (- rank-sum (* 0.5 n-pos (+ n-pos 1)))
             (exact->inexact (* n-pos n-neg)))))))

(define (linear-probe-auc z-train y-train z-test y-test . opts)
  "Fit a Ridge linear readout on `(z-train, y-train)` and return held-out ROC-AUC on `(z-test, y-test)`."
  (no-grad
    (let* ((probe (apply ridge-probe-fit z-train y-train opts))
           (pred  ((ridge-probe-predict probe z-test) 'reshape '(-1))))
      (roc-auc-score pred y-test))))

;; ==================== 2. Geometry Metrics: Spearman rho, k-NN, Jaggedness, PR ====================

(define (%tensor-ranks x)
  "Convert a 1D tensor `x` of length `N` into float32 ranks in `[0, N-1]`."
  (let* ((n   (x 'size 0))
         (dev (x 'device))
         (ord (tensor-argsort x 0 #f))
         (inv (tensor-argsort ord 0 #f)))
    (inv 'to 'float32)))

(define (spearman-correlation x y)
  "Compute Spearman rank correlation coefficient `rho` in `[-1, 1]` between two 1D tensors."
  (no-grad
    (let* ((rx (%tensor-ranks (x 'reshape '(-1))))
           (ry (%tensor-ranks (y 'reshape '(-1))))
           (xc (rx 'sub (rx 'mean)))
           (yc (ry 'sub (ry 'mean)))
           (num ((xc 'mul yc) 'sum))
           (den (((((xc 'mul xc) 'sum) 'mul ((yc 'mul yc) 'sum)) 'add 1e-12) 'sqrt)))
      ((num 'div den) 'item))))

(define (%pairwise-l2 a b)
  "Compute pairwise Euclidean distance matrix `[M, N]` between `a` `[M, D]` and `b` `[N, D]`."
  (let* ((aa ((a 'mul a) 'sum 1 #t))              ;; [M, 1]
         (bb (((b 'mul b) 'sum 1 #t) 'transpose 0 1)) ;; [1, N]
         (sq ((aa 'add bb) 'sub ((a 'matmul (b 'transpose 0 1)) 'mul 2.0))))
    (((nn-relu sq) 'add 1e-12) 'sqrt)))

(define (distance-rank-correlation z s . opts)
  "Geometry metric from arXiv:2611.35007 Sec. 3 & App. C.5:
Spearman rank correlation `rho` between pairwise latent L2 distances `||z_i - z_j||_2`
and pairwise ground-truth state distances `||s_i - s_j||_2` (or custom `'true-dist-matrix` `[N, N]`).
Options: `'max-samples 400`, `'true-dist-matrix #f`."
  (no-grad
    (let* ((cfg   (%nn-parse-opts opts '((max-samples . 400) (true-dist-matrix . #f))))
           (maxs  (dict-ref cfg 'max-samples 400))
           (tdm   (dict-ref cfg 'true-dist-matrix #f))
           (zf0   ((%jepa-flatten-tokens (%diag->tensor z)) 'detach))
           (n0    (zf0 'size 0))
           (n     (min n0 maxs))
           (zf    (if (< n n0) (zf0 'slice 0 0 n) zf0))
           (dz    (%pairwise-l2 zf zf))
           (ds    (if tdm
                      (let ((m (tdm 'detach)))
                        (if (< n n0) ((m 'slice 0 0 n) 'slice 1 0 n) m))
                      (let* ((sf0 ((%jepa-flatten-tokens (%diag->tensor s)) 'detach))
                             (sf  (if (< n n0) (sf0 'slice 0 0 n) sf0)))
                        (%pairwise-l2 sf sf)))))
      ;; Extract upper triangle pairs (i < j) via simple flattened mask
      (let* ((dev  (zf 'device))
             (idx  (tensor-arange n 'device dev))
             (ri   (idx 'unsqueeze 1))
             (ci   (idx 'unsqueeze 0))
             (off  (%off-diag-upper-indices n dev))
             (vz   (tensor-index-select (dz 'reshape '(-1)) 0 off))
             (vs   (tensor-index-select (ds 'reshape '(-1)) 0 off)))
        (spearman-correlation vz vs)))))

(define (%off-diag-upper-indices n dev)
  ;; Return 1D int64 indices of upper-triangle entries (i < j) of an n x n flattened matrix
  (let ((acc '()))
    (for* (i 0 n)
      (for* (j (+ i 1) n)
        (set! acc (cons (+ (* i n) j) acc))))
    (tensor (reverse acc) 'dtype 'int64 'device dev)))

(define (knn-overlap z s . opts)
  "Geometry metric from arXiv:2611.35007 App. C.5 (Reacher 10-NN):
Mean fraction of `k` nearest neighbors (default `k=10`) shared between latent space `z`
and true state space `s` across held-out frames (returns float in `[0, 1]`).
Options: `'k 10`, `'max-samples 400`."
  (no-grad
    (let* ((cfg  (%nn-parse-opts opts '((k . 10) (max-samples . 400))))
           (k0   (dict-ref cfg 'k 10))
           (maxs (dict-ref cfg 'max-samples 400))
           (zf0  ((%jepa-flatten-tokens (%diag->tensor z)) 'detach))
           (sf0  ((%jepa-flatten-tokens (%diag->tensor s)) 'detach))
           (n    (min (zf0 'size 0) maxs))
           (k    (min k0 (max 1 (- n 1))))
           (zf   (if (< n (zf0 'size 0)) (zf0 'slice 0 0 n) zf0))
           (sf   (if (< n (sf0 'size 0)) (sf0 'slice 0 0 n) sf0))
           (dz   (%pairwise-l2 zf zf))
           (ds   (%pairwise-l2 sf sf))
           ;; Add huge diagonal to exclude self
           (eye  (((tensor-eye n 'device (zf 'device)) 'to (zf 'dtype)) 'mul 1e9))
           (iz   (tensor-to (cadr (tensor-topk (dz 'add eye) k 1 #f)) 'cpu))
           (is   (tensor-to (cadr (tensor-topk (ds 'add eye) k 1 #f)) 'cpu))
           (tot  0.0))
      (for* (i 0 n)
        (let ((s-dict (make-dict))
              (hits   0))
          (for* (j 0 k)
            (dict-set! s-dict (number->string (((is 'select 0 i) 'select 0 j) 'item)) #t))
          (for* (j 0 k)
            (when (dict-ref s-dict (number->string (((iz 'select 0 i) 'select 0 j) 'item)) #f)
              (set! hits (+ hits 1))))
          (set! tot (+ tot (/ (exact->inexact hits) (exact->inexact k))))))
      (/ tot (exact->inexact (max 1 n))))))

(define (trajectory-jaggedness z-seq . opts)
  "Geometry smoothness metric from arXiv:2611.35007 Eq. 4:
  J = (sum_t ||z_{t+1} - z_t||_2) / (sum_t ||z_bar_{t+1} - z_bar_t||_2)
where `z_bar_t` is a centered moving average of window `window` (default 9, paper App. C.5).
Smooth latent paths give `J ≈ 1.0`; noisy/jagged paths give `J >> 1.0`.
Input `z-seq`: `[B, T, D]` or `[T, D]`. Returns mean jaggedness float across batch."
  (no-grad
    (let* ((cfg (%nn-parse-opts opts '((window . 9) (eps . 1e-8))))
           (win (max 2 (dict-ref cfg 'window 9)))
           (eps (dict-ref cfg 'eps 1e-8))
           (z3  (let ((zd ((%diag->tensor z-seq) 'detach)))
                  (if (= (zd 'ndim) 2) (zd 'unsqueeze 0) zd)))
           (B   (z3 'size 0))
           (T   (z3 'size 1))
           (W   (min win (max 2 (- T 1)))))
      (if (< T 3)
          1.0
          (let* ((half (// W 2))
                 ;; Compute moving average z_bar over valid range [0 .. T - W]
                 (m-len (+ (- T W) 1))
                 (zbar  (tensor-stack
                          (let lp ((t 0) (acc '()))
                            (if (>= t m-len)
                                (reverse acc)
                                (lp (+ t 1) (cons ((z3 'slice 1 t (+ t W)) 'mean 1) acc))))
                          1))
                 ;; Compare on the aligned interior window [half .. half + m-len]
                 (z-al  (z3 'slice 1 half (+ half m-len)))
                 (dz    ((z-al 'slice 1 1 m-len) 'sub (z-al 'slice 1 0 (- m-len 1))))
                 (dzb   ((zbar 'slice 1 1 m-len) 'sub (zbar 'slice 1 0 (- m-len 1))))
                 (len-raw ((((dz  'mul dz)  'sum 2) 'add eps) 'sqrt))
                 (len-sm  ((((dzb 'mul dzb) 'sum 2) 'add eps) 'sqrt))
                 (num     (len-raw 'sum 1))
                 (den     ((len-sm 'sum 1) 'add eps)))
            (((num 'div den) 'mean) 'item))))))

;; ==================== 3. Spectral & Collapse Diagnostics ====================

(define (covariance-eigenvalues z)
  "Compute non-negative eigenvalues of the sample covariance matrix of `z` ([N, D] or [B, T, D]),
returned as a 1D tensor sorted descending."
  (no-grad
    (let* ((zf   ((%jepa-flatten-tokens (%diag->tensor z)) 'detach))
           (n    (zf 'size 0))
           (mu   (zf 'mean 0 #t))
           (zc   (zf 'sub mu))
           (cov  (((zc 'transpose 0 1) 'matmul zc) 'div (exact->inexact (max 1 (- n 1)))))
           (sym  ((cov 'add (cov 'transpose 0 1)) 'mul 0.5))
           (eigs (car (linalg-eigh (tensor-to sym 'cpu))))
           (pos  (nn-relu eigs)))
      (car (tensor-sort pos 0 #t)))))

(define (participation-ratio z)
  "Effective dimensionality (Participation Ratio) from arXiv:2611.35007 Eq. 5:
  PR = (sum_i mu_i)^2 / (sum_i mu_i^2) in [1, D]
where `mu_1..mu_D` are the eigenvalues of the latent covariance matrix."
  (no-grad
    (let* ((eigs (covariance-eigenvalues z))
           (s1   (eigs 'sum))
           (s2   ((eigs 'mul eigs) 'sum)))
      (if (< (s2 'item) 1e-18)
          0.0
          (((s1 'mul s1) 'div (s2 'add 1e-18)) 'item)))))

(define (effective-rank z)
  "Roy–Vetterli (2007) spectral entropy effective rank of centered embeddings `z`:
  erank(Z) = exp( -sum_i p_i log(p_i) ),  p_i = sigma_i / sum_j sigma_j,
where `sigma_i` are the singular values of the centered latent matrix."
  (no-grad
    (let* ((eigs (covariance-eigenvalues z))
           (svs  ((eigs 'add 1e-18) 'sqrt))
           (tot  ((svs 'sum) 'add 1e-18))
           (p    (svs 'div tot))
           (ent  (((p 'mul ((p 'add 1e-18) 'log)) 'sum) 'neg)))
      ((ent 'exp) 'item))))

(define (singular-value-spectrum z)
  "Return 1D CPU tensor of normalized singular values (sqrt of covariance eigenvalues, normalized by max)."
  (no-grad
    (let* ((eigs (covariance-eigenvalues z))
           (svs  ((eigs 'add 1e-18) 'sqrt))
           (mx   ((svs 'max) 'add 1e-12)))
      (svs 'div mx))))

(define (collapse-diagnostics z . opts)
  "Comprehensive representation health & collapse check for `z` ([B, T, D] or [N, D]).
Returns `#dict` with:
  `'min-std`, `'mean-std`, `'max-offdiag-cov`, `'participation-ratio`, `'effective-rank`,
  `'svreg-score`, `'slowness-score`, `'collapsed?`."
  (no-grad
    (let* ((cfg (%nn-parse-opts opts '((collapse-std-thresh . 0.05) (svreg-slices . 128))))
           (thr (dict-ref cfg 'collapse-std-thresh 0.05))
           (ns  (dict-ref cfg 'svreg-slices 128))
           (zd  ((%diag->tensor z) 'detach))
           (zf  (%jepa-flatten-tokens zd))
           (n   (zf 'size 0))
           (D   (zf 'size 1))
           (mu  (zf 'mean 0 #t))
           (zc  (zf 'sub mu))
           (cov (((zc 'transpose 0 1) 'matmul zc) 'div (exact->inexact (max 1 (- n 1)))))
           (var (((zc 'mul zc) 'sum 0) 'div (exact->inexact (max 1 (- n 1)))))
           (std ((var 'add 1e-12) 'sqrt))
           (eye ((tensor-eye D 'device (zf 'device)) 'to (zf 'dtype)))
           (off ((cov 'mul ((eye 'neg) 'add 1.0)) 'abs))
           (min-s ((std 'min) 'item))
           (avg-s ((std 'mean) 'item))
           (max-c ((off 'max) 'item))
           (pr    (participation-ratio zd))
           (er    (effective-rank zd))
           (sv    ((svreg-loss zd 'num-slices ns) 'item))
           (sl    (if (>= (zd 'ndim) 3) ((slowness-loss zd) 'item) 0.0))
           (d     (make-dict)))
      (dict-set! d 'min-std             min-s)
      (dict-set! d 'mean-std            avg-s)
      (dict-set! d 'max-offdiag-cov     max-c)
      (dict-set! d 'participation-ratio pr)
      (dict-set! d 'effective-rank      er)
      (dict-set! d 'svreg-score         sv)
      (dict-set! d 'slowness-score      sl)
      (dict-set! d 'collapsed?          (or (< avg-s thr) (< pr 1.05)))
      d)))

(define (evaluate-world-model z-train s-train z-test s-test . opts)
  "Full Content–Geometry benchmark evaluation (arXiv:2611.35007 Section 3).
Given held-out latent/state splits `(z-train, s-train)` and `(z-test, s-test)` (and optional
`'z-trajs` `[B, T, D]` for trajectory jaggedness and `'alpha 1.0` for ridge probe), returns `#dict`:
  - `'content-r2`          : held-out Ridge readout R^2 (content)
  - `'dist-rho`            : Spearman distance rank correlation (geometry)
  - `'knn-overlap`         : k-NN neighborhood overlap (geometry)
  - `'jaggedness`          : trajectory jaggedness J (geometry; if `z-trajs` given or `z-test` is 3D)
  - `'participation-ratio` : effective latent dimension PR
  - `'effective-rank`      : Roy-Vetterli spectral entropy rank
  - `'mean-std`            : mean per-channel std
  - `'collapsed?`          : boolean collapse indicator"
  (let* ((cfg    (%nn-parse-opts opts '((alpha . 1.0) (k . 10) (window . 9) (max-samples . 300) (z-trajs . #f))))
         (alpha  (dict-ref cfg 'alpha 1.0))
         (k      (dict-ref cfg 'k 10))
         (win    (dict-ref cfg 'window 9))
         (maxs   (dict-ref cfg 'max-samples 300))
         (zt-t   (%diag->tensor z-test))
         (ztr    (or (dict-ref cfg 'z-trajs #f) (if (>= (zt-t 'ndim) 3) zt-t #f)))
         (r2     (ridge-probe-r2 z-train s-train z-test s-test 'alpha alpha))
         (rho    (distance-rank-correlation z-test s-test 'max-samples maxs))
         (knn    (knn-overlap z-test s-test 'k k 'max-samples maxs))
         (jag    (if ztr (trajectory-jaggedness ztr 'window win) 1.0))
         (diag   (collapse-diagnostics z-test))
         (d      (make-dict)))
    (dict-set! d 'content-r2          r2)
    (dict-set! d 'dist-rho            rho)
    (dict-set! d 'knn-overlap         knn)
    (dict-set! d 'jaggedness          jag)
    (dict-set! d 'participation-ratio (dict-ref diag 'participation-ratio))
    (dict-set! d 'effective-rank      (dict-ref diag 'effective-rank))
    (dict-set! d 'mean-std            (dict-ref diag 'mean-std))
    (dict-set! d 'collapsed?          (dict-ref diag 'collapsed?))
    d))
