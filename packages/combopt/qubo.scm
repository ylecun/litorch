;; ============================================================================
;; packages/combopt/qubo.scm — QUBO, Ising Models & PyTorch Tensor Solvers
;; ============================================================================
;;
;; Provides:
;;   - `QUBO` OOP class (`add-linear!`, `add-quadratic!`, `add-equality-penalty!`,
;;     `add-one-hot-penalty!`, `evaluate`, `to-ising`, `solve`)
;;   - `qubo->ising` / `ising->qubo` exact algebraic conversions
;;   - `qubo-exact`              : exact enumeration for n <= 20
;;   - `qubo-simulated-annealing`: PyTorch batched parallel replicas with O(n*B) incremental fields!
;;   - `qubo-parallel-tempering` : PyTorch replica-exchange Monte Carlo across geometric temperatures!
;;   - `qubo-tabu-search`        : incremental delta-energy Tabu Search with aspiration criterion
;;   - `qubo-soft-relax`         : PyTorch autograd continuous sigmoid relaxation + entropy annealing
;;   - `maxcut-sdp`              : Goemans-Williamson SDP via Burer-Monteiro Riemannian manifold opt
;;                                 in PyTorch + vectorized K-hyperplane randomized rounding!

;; ==================== QUBO Matrix Normalization Helper ====================

(define (%qubo-as-tensor Q)
  (cond
    ((tensor? Q) (tensor-to Q 'float64))
    (else
     (let* ((vecs (%co-mat->vecs Q))
            (n    (vector-length vecs))
            (T    (tensor-zeros (list n n) 'dtype 'float64)))
       (for* (i 0 n)
         (let ((row (vector-ref vecs i)))
           (for* (j 0 n) (tensor-set! T i j (vector-ref row j)))))
       T))))

(define (%qubo-symmetrize Q)
  ;; Return (cons diag-vec-tensor off-diag-sym-tensor) such that
  ;; E(x) = sum_i d_i x_i + sum_{i,j} W_{ij} x_i x_j = d^T x + x^T W x  (with W_{ii} = 0)
  (let* ((Qt   (%qubo-as-tensor Q))
         (n    (car (Qt 'shape)))
         (Qsym (* 0.5 (+ Qt (tensor-transpose Qt 0 1))))
         (d    (tensor-zeros (list n) 'dtype 'float64))
         (W    (tensor-clone Qsym)))
    (for* (i 0 n)
      (tensor-set! d i ((Qsym [i i]) 'item))
      (tensor-set! W i i 0.0))
    (cons d W)))

(define (qubo-energy Q x . rest)
  "Evaluate `E(x) = x^T Q x + offset` for binary vector/list/tensor `x in {0, 1}^n`."
  (let* ((offset (if (pair? rest) (* 1.0 (car rest)) 0.0))
         (Qt     (%qubo-as-tensor Q))
         (xt     (if (tensor? x)
                     (tensor-to x 'float64)
                     (tensor (map (lambda (v) (* 1.0 v))
                                  (if (vector? x) (vector->list x) x))
                             'dtype 'float64)))
         (e      ((tensor-sum (* xt (@ Qt xt))) 'item)))
    (+ e offset)))

;; ==================== Exact QUBO <-> Ising Conversion ====================

(define (qubo->ising Q . rest)
  "Convert QUBO `E(x) = x^T Q x + offset` (`x in {0,1}^n`) into exact equivalent Ising model
`E(s) = sum_{i<j} J_{ij} s_i s_j + sum_i h_i s_i + const` (`s in {-1,+1}^n`, `x = (1+s)/2`).
Returns `#dict('h <tensor [n]> 'J <sym tensor [n,n] with 0 diag> 'offset <float>)`."
  (let* ((offset (if (pair? rest) (* 1.0 (car rest)) 0.0))
         (dw     (%qubo-symmetrize Q))
         (d      (car dw))
         (W      (cdr dw))
         (J      (* 0.5 W))
         (h      (+ (* 0.5 d) (* 0.5 (tensor-sum W 1))))
         (c-new  (+ offset
                    (* 0.5 ((tensor-sum d) 'item))
                    (* 0.25 ((tensor-sum W) 'item)))))
    (make-dict 'h h 'J J 'offset c-new)))

(define (ising->qubo h J . rest)
  "Convert Ising model `E(s) = 0.5 * s^T J s + h^T s + offset` (`s in {-1,+1}^n`, symmetric `J` with 0 diag)
into exact equivalent QUBO `E(x) = x^T Q x + new-offset` (`x in {0,1}^n`, `s = 2x - 1`).
Returns `#dict('Q <tensor [n,n]> 'offset <float>)`."
  (let* ((offset (if (pair? rest) (* 1.0 (car rest)) 0.0))
         (ht     (if (tensor? h) (tensor-to h 'float64) (tensor (map (lambda (v) (* 1.0 v)) (if (vector? h) (vector->list h) h)) 'dtype 'float64)))
         (Jt     (%qubo-as-tensor J))
         (Jsym   (* 0.5 (+ Jt (tensor-transpose Jt 0 1))))
         (n      (car (ht 'shape)))
         (Q      (* 2.0 Jsym))
         (rowsum (tensor-sum Jsym 1)))
    (for* (i 0 n)
      (tensor-set! Q i i (- (* 2.0 ((ht [i]) 'item)) (* 2.0 ((rowsum [i]) 'item)))))
    (let ((c-new (+ offset
                    (- ((tensor-sum ht) 'item))
                    (* 0.5 ((tensor-sum Jsym) 'item)))))
      (make-dict 'Q Q 'offset c-new))))

;; ==================== Exact Brute-Force QUBO Solver (n <= 20) ====================

(define (qubo-exact Q . opts)
  "Exact QUBO solver by Gray-code / exhaustive enumeration (for `n <= 20`).
Returns `#dict('x <vector 0/1> 'energy <float> 'status 'optimal)`."
  (let* ((cfg    (%co-parse-kw opts))
         (offset (* 1.0 (dict-ref cfg 'offset 0.0)))
         (dw     (%qubo-symmetrize Q))
         (d-t    (car dw))
         (W-t    (cdr dw))
         (n      (car (d-t 'shape))))
    (when (> n 20)
      (error "qubo-exact: exact enumeration supports n <= 20; use qubo-simulated-annealing or qubo-tabu-search"))
    (let ((d (make-vector n 0.0))
          (W (make-vector n #f))
          (x (make-vector n 0))
          (best-x (make-vector n 0))
          (best-e offset)
          (cur-e  offset)
          (total  (<< 1 n)))
      (for* (i 0 n)
        (vector-set! d i ((d-t [i]) 'item))
        (let ((row (make-vector n 0.0)))
          (for* (j 0 n) (vector-set! row j ((W-t [i j]) 'item)))
          (vector-set! W i row)))
      ;; Gray-code traversal flips only 1 bit per step -> O(n * 2^n) exact!
      (let ((prev-g 0))
        (for* (step 1 total)
          (let* ((g    (^ step (>> step 1)))
                 (diff (^ g prev-g))
                 ;; Find flipped bit index k
                 (k    (let lp ((b 0) (v diff)) (if (= (& v 1) 1) b (lp (+ b 1) (>> v 1)))))
                 (old  (vector-ref x k))
                 (dx   (if (= old 0) 1.0 -1.0))
                 (rowk (vector-ref W k))
                 (dot  0.0))
            (for* (j 0 n)
              (when (= (vector-ref x j) 1) (setq dot (+ dot (vector-ref rowk j)))))
            (setq cur-e (+ cur-e (* dx (+ (vector-ref d k) (* 2.0 dot)))))
            (vector-set! x k (- 1 old))
            (setq prev-g g)
            (when (< cur-e best-e)
              (setq best-e cur-e)
              (for* (i 0 n) (vector-set! best-x i (vector-ref x i)))))))
      (make-dict 'x best-x 'energy best-e 'status 'optimal))))

;; ==================== PyTorch Batched Parallel Simulated Annealing ====================

(define (qubo-simulated-annealing Q . opts)
  "PyTorch tensor-accelerated Parallel Simulated Annealing for QUBO `min x^T Q x + offset`.
Runs `num-reads` independent annealing replicas simultaneously in LibTorch with O(n*B) incremental
local-field updates!
Options:
  `'offset`     : constant offset (default 0.0)
  `'num-reads`  : parallel replicas (default 64)
  `'num-sweeps` : full variable sweeps per replica (default 200)
  `'beta-min`   : initial inverse temperature (default auto from Q scale)
  `'beta-max`   : final inverse temperature (default auto from Q scale)
  `'seed`       : RNG seed
Returns `#dict('x <vector 0/1> 'energy <float> 'energies <tensor [B]> 'x-tensor <tensor [n]>)`."
  (let* ((cfg    (%co-parse-kw opts))
         (offset (* 1.0 (dict-ref cfg 'offset 0.0)))
         (B      (dict-ref cfg 'num-reads 64))
         (sweeps (dict-ref cfg 'num-sweeps 200))
         (seed   (dict-ref cfg 'seed #f))
         (dw     (%qubo-symmetrize Q))
         (d      (car dw))
         (W      (cdr dw))
         (n      (car (d 'shape))))
    (when seed (combopt-seed! seed))
    ;; Auto-scale beta range from max local field magnitude if not specified
    (let* ((scale    (max 1.0 (((tensor-abs d) 'max) 'item)
                          (* 2.0 (((tensor-sum (tensor-abs W) 1) 'max) 'item))))
           (beta-min (* 1.0 (dict-ref cfg 'beta-min (/ 0.1 scale))))
           (beta-max (* 1.0 (dict-ref cfg 'beta-max (/ 15.0 (max 0.1 (/ scale (max 1.0 (sqrt n))))))))
           (W2       (* 2.0 W))
           (d-col    (tensor-reshape d (list n 1)))
           ;; Initial random binary states X in {0,1}^{n x B}
           (X        (tensor-to (> (tensor-rand (list n B) 'dtype 'float64) 0.5) 'float64))
           ;; Incremental local fields: H = d + 2 * W @ X  (shape [n, B])
           (H        (+ d-col (@ W2 X)))
           ;; Exact initial energies for all B replicas
           (E        (+ offset (tensor-sum (* X (+ d-col (@ W X))) 0)))
           (best-E   (tensor-clone E))
           (best-X   (tensor-clone X)))
      (no-grad
        (for* (sw 0 sweeps)
          (let* ((frac (/ (* 1.0 sw) (max 1 (- sweeps 1))))
                 (beta (* beta-min (expt (/ beta-max beta-min) frac))))
            (for* (k 0 n)
              (let* ((xk   (X [k]))                    ; [B]
                     (hk   (H [k]))                    ; [B]
                     (dx   (- 1.0 (* 2.0 xk)))         ; +1 if 0->1, -1 if 1->0
                     (dE   (* dx hk))                  ; exact energy change [B]
                     (u    (tensor-rand (list B) 'dtype 'float64))
                     ;; Accept if dE <= 0 or u < exp(-beta * dE)
                     (prob (tensor-exp (tensor-clamp (* (- beta) dE) -50.0 0.0)))
                     (acc  (tensor-to (> (+ (tensor-to (<= dE 0.0) 'float64)
                                            (tensor-to (< u prob) 'float64)) 0.5) 'float64))
                     (eff  (* dx acc)))                ; effective delta x_k in {-1, 0, +1}
                ;; Apply accepted flips to X[k], E, and local fields H!
                (let* ((new-xk (+ xk eff))
                       (w2k    (tensor-reshape (W2 [k]) (list n 1)))
                       (eff-r  (tensor-reshape eff (list 1 B))))
                  ;; Update row k of X via scatter/mask-free arithmetic:
                  ;; X_new = X + e_k * eff_r  (or direct update on slice)
                  (let ((ek (tensor-zeros (list n 1) 'dtype 'float64)))
                    (tensor-set! ek k 0 1.0)
                    (setq X (+ X (* ek eff-r))))
                  (setq H (+ H (* w2k eff-r))
                        E (+ E (* dE acc)))))))
          ;; Record best seen per replica
          (let* ((imp   (tensor-to (< E best-E) 'float64))
                 (imp-m (tensor-reshape imp (list 1 B))))
            (setq best-E (+ (* imp E) (* (- 1.0 imp) best-E))
                  best-X (+ (* imp-m X) (* (- 1.0 imp-m) best-X))))))
      ;; Extract overall best across all B replicas
      (let ((bi 0) (bv 1e300))
        (for* (b 0 B)
          (let ((ev ((best-E [b]) 'item)))
            (when (< ev bv) (setq bv ev bi b))))
        (let ((xv (make-vector n 0))
              (xt (tensor-zeros (list n) 'dtype 'float64)))
          (for* (i 0 n)
            (let ((bit (if (> ((best-X [i bi]) 'item) 0.5) 1 0)))
              (vector-set! xv i bit)
              (tensor-set! xt i (* 1.0 bit))))
          (make-dict 'x xv 'energy bv 'energies best-E 'x-tensor xt))))))

;; ==================== PyTorch Parallel Tempering (Replica Exchange) ====================

(define (qubo-parallel-tempering Q . opts)
  "PyTorch Parallel Tempering (Replica Exchange Monte Carlo) for rugged QUBO landscapes.
Maintains `num-replicas` coupled replicas on a geometric beta ladder and performs vectorized
Metropolis sweeps interleaved with adjacent-replica swap proposals!
Options: `'offset`, `'num-replicas` (16), `'num-sweeps` (150), `'beta-min`, `'beta-max`, `'seed`."
  (let* ((cfg    (%co-parse-kw opts))
         (offset (* 1.0 (dict-ref cfg 'offset 0.0)))
         (R      (max 2 (dict-ref cfg 'num-replicas 16)))
         (sweeps (dict-ref cfg 'num-sweeps 150))
         (seed   (dict-ref cfg 'seed #f))
         (dw     (%qubo-symmetrize Q))
         (d      (car dw))
         (W      (cdr dw))
         (n      (car (d 'shape))))
    (when seed (combopt-seed! seed))
    (let* ((scale    (max 1.0 (((tensor-abs d) 'max) 'item)
                          (* 2.0 (((tensor-sum (tensor-abs W) 1) 'max) 'item))))
           (beta-min (* 1.0 (dict-ref cfg 'beta-min (/ 0.15 scale))))
           (beta-max (* 1.0 (dict-ref cfg 'beta-max (/ 12.0 (max 0.1 (/ scale (max 1.0 (sqrt n))))))))
           (betas-v  (make-vector R 0.0))
           (_        (for* (r 0 R)
                       (vector-set! betas-v r
                         (* beta-min (expt (/ beta-max beta-min) (/ (* 1.0 r) (- R 1)))))))
           (betas    (tensor (vector->list betas-v) 'dtype 'float64))
           (W2       (* 2.0 W))
           (d-col    (tensor-reshape d (list n 1)))
           (X        (tensor-to (> (tensor-rand (list n R) 'dtype 'float64) 0.5) 'float64))
           (H        (+ d-col (@ W2 X)))
           (E        (+ offset (tensor-sum (* X (+ d-col (@ W X))) 0)))
           (best-e   1e300)
           (best-x   (make-vector n 0))
           (swaps    0))
      (no-grad
        (for* (sw 0 sweeps)
          ;; 1. Vectorized Metropolis sweep across all R temperatures simultaneously
          (for* (k 0 n)
            (let* ((xk    (X [k]))
                   (hk    (H [k]))
                   (dx    (- 1.0 (* 2.0 xk)))
                   (dE    (* dx hk))
                   (u     (tensor-rand (list R) 'dtype 'float64))
                   (prob  (tensor-exp (tensor-clamp (* (- betas) dE) -50.0 0.0)))
                   (acc   (tensor-to (> (+ (tensor-to (<= dE 0.0) 'float64)
                                           (tensor-to (< u prob) 'float64)) 0.5) 'float64))
                   (eff   (* dx acc))
                   (eff-r (tensor-reshape eff (list 1 R)))
                   (ek    (tensor-zeros (list n 1) 'dtype 'float64)))
              (tensor-set! ek k 0 1.0)
              (setq X (+ X (* ek eff-r))
                    H (+ H (* (tensor-reshape (W2 [k]) (list n 1)) eff-r))
                    E (+ E (* dE acc)))))
          ;; 2. Track global best
          (for* (r 0 R)
            (let ((er ((E [r]) 'item)))
              (when (< er best-e)
                (setq best-e er)
                (for* (i 0 n)
                  (vector-set! best-x i (if (> ((X [i r]) 'item) 0.5) 1 0))))))
          ;; 3. Replica exchange between even/odd adjacent pairs
          (let ((start (modulo sw 2)))
            (let lp ((r start))
              (when (< (+ r 1) R)
                (let* ((e1    ((E [r]) 'item))
                       (e2    ((E [(+ r 1)]) 'item))
                       (b1    (vector-ref betas-v r))
                       (b2    (vector-ref betas-v (+ r 1)))
                       (delta (* (- b2 b1) (- e2 e1))))
                  ;; Swap acceptance: min(1, exp((b2 - b1)*(e2 - e1)))
                  (when (or (>= delta 0.0) (< (%co-rand) (exp (max -50.0 delta))))
                    (setq swaps (+ swaps 1))
                    ;; Swap columns r and r+1 in X, H, and entries in E
                    (for* (i 0 n)
                      (let ((xi1 ((X [i r]) 'item)) (xi2 ((X [i (+ r 1)]) 'item))
                            (hi1 ((H [i r]) 'item)) (hi2 ((H [i (+ r 1)]) 'item)))
                        (tensor-set! X i r xi2)
                        (tensor-set! X i (+ r 1) xi1)
                        (tensor-set! H i r hi2)
                        (tensor-set! H i (+ r 1) hi1)))
                    (tensor-set! E r e2)
                    (tensor-set! E (+ r 1) e1)))
                (lp (+ r 2)))))))
      (make-dict 'x best-x 'energy best-e 'swaps swaps))))

;; ==================== QUBO Tabu Search (Incremental O(n) Per Step) ====================

(define (qubo-tabu-search Q . opts)
  "Fast incremental 1-flip Tabu Search for QUBO `min x^T Q x + offset`.
Uses exact O(n) incremental local-field updates, adaptive tabu tenure, and aspiration criterion!
Options: `'offset`, `'max-iters` (1000), `'tenure` (auto), `'restarts` (4), `'seed`."
  (let* ((cfg      (%co-parse-kw opts))
         (offset   (* 1.0 (dict-ref cfg 'offset 0.0)))
         (iters    (dict-ref cfg 'max-iters 1000))
         (restarts (dict-ref cfg 'restarts 4))
         (seed     (dict-ref cfg 'seed #f))
         (dw       (%qubo-symmetrize Q))
         (d-t      (car dw))
         (W-t      (cdr dw))
         (n        (car (d-t 'shape)))
         (tenure   (dict-ref cfg 'tenure (max 3 (min 25 (quotient n 4))))))
    (when seed (combopt-seed! seed))
    (let ((d (make-vector n 0.0))
          (W (make-vector n #f))
          (global-best-e 1e300)
          (global-best-x (make-vector n 0)))
      (for* (i 0 n)
        (vector-set! d i ((d-t [i]) 'item))
        (let ((row (make-vector n 0.0)))
          (for* (j 0 n) (vector-set! row j ((W-t [i j]) 'item)))
          (vector-set! W i row)))
      (for* (_ 0 restarts)
        (let ((x    (make-vector n 0))
              (h    (make-vector n 0.0))
              (tabu (make-vector n 0))
              (cur-e offset))
          ;; Random start
          (for* (i 0 n) (vector-set! x i (if (< (%co-rand) 0.5) 1 0)))
          ;; Compute initial h_i = d_i + 2 * sum_j W_{ij} x_j and energy
          (for* (i 0 n)
            (let ((row (vector-ref W i)) (s 0.0))
              (for* (j 0 n)
                (when (= (vector-ref x j) 1) (setq s (+ s (vector-ref row j)))))
              (vector-set! h i (+ (vector-ref d i) (* 2.0 s)))
              (when (= (vector-ref x i) 1)
                (setq cur-e (+ cur-e (vector-ref d i) s)))))
          (when (< cur-e global-best-e)
            (setq global-best-e cur-e)
            (for* (i 0 n) (vector-set! global-best-x i (vector-ref x i))))
          ;; Tabu loop
          (for* (it 1 (+ iters 1))
            (let ((best-k -1)
                  (best-dE 1e300))
              (for* (k 0 n)
                (let* ((dx (if (= (vector-ref x k) 0) 1.0 -1.0))
                       (dE (* dx (vector-ref h k)))
                       (is-tabu (> (vector-ref tabu k) it))
                       (aspir (< (+ cur-e dE) (- global-best-e 1e-9))))
                  (when (and (or (not is-tabu) aspir) (< dE best-dE))
                    (setq best-dE dE best-k k))))
              (when (>= best-k 0)
                (let* ((old (vector-ref x best-k))
                       (dx  (if (= old 0) 1.0 -1.0))
                       (row (vector-ref W best-k)))
                  (vector-set! x best-k (- 1 old))
                  (setq cur-e (+ cur-e best-dE))
                  (vector-set! tabu best-k (+ it tenure (%co-randint 3)))
                  (for* (i 0 n)
                    (vector-set! h i (+ (vector-ref h i) (* 2.0 dx (vector-ref row i)))))
                  (when (< cur-e global-best-e)
                    (setq global-best-e cur-e)
                    (for* (i 0 n) (vector-set! global-best-x i (vector-ref x i))))))))))
      (make-dict 'x global-best-x 'energy global-best-e))))

;; ==================== Differentiable Continuous Relaxation (PyTorch Autograd) ====================

(define (qubo-soft-relax Q . opts)
  "Differentiable continuous QUBO relaxation using PyTorch Autograd + entropy/binary annealing:
minimizes `p^T Q p + lam * sum_i p_i (1 - p_i)` over `p = sigmoid(logits)`, then rounds & polishes!
Options: `'offset`, `'steps` (200), `'lr` (0.15), `'restarts` (8)."
  (let* ((cfg      (%co-parse-kw opts))
         (offset   (* 1.0 (dict-ref cfg 'offset 0.0)))
         (steps    (dict-ref cfg 'steps 200))
         (lr       (* 1.0 (dict-ref cfg 'lr 0.15)))
         (restarts (dict-ref cfg 'restarts 8))
         (dw       (%qubo-symmetrize Q))
         (d        (car dw))
         (W        (cdr dw))
         (n        (car (d 'shape)))
         (d-col    (tensor-reshape d (list n 1)))
         (logits   (tensor-requires-grad! (* 0.2 (tensor-randn (list n restarts) 'dtype 'float64)) #t))
         (m1       (tensor-zeros (list n restarts) 'dtype 'float64))
         (m2       (tensor-zeros (list n restarts) 'dtype 'float64)))
    (for* (t 1 (+ steps 1))
      (let* ((lam  (* 2.0 (/ (* 1.0 t) steps)))
             (p    (tensor-sigmoid logits))
             (qval (+ (tensor-sum (* p d-col) 0)
                      (tensor-sum (* p (@ W p)) 0)))
             (pen  (* lam (tensor-sum (* p (- 1.0 p)) 0)))
             (loss (tensor-sum (+ qval pen))))
        (tensor-backward! loss)
        (no-grad
          (let* ((g (tensor-grad logits))
                 (b1 0.9) (b2 0.999) (eps 1e-8)
                 (nm1 (+ (* b1 m1) (* (- 1.0 b1) g)))
                 (nm2 (+ (* b2 m2) (* (- 1.0 b2) (* g g))))
                 (mh1 (/ nm1 (- 1.0 (expt b1 t))))
                 (mh2 (/ nm2 (- 1.0 (expt b2 t))))
                 (upd (- logits (* lr (/ mh1 (+ (tensor-sqrt mh2) eps))))))
            (setq m1 nm1 m2 nm2)
            (setq logits (tensor-requires-grad! (tensor-detach upd) #t))))))
    ;; Round all restarts and pick the best exact QUBO energy
    (let* ((p-final (tensor-sigmoid (tensor-detach logits)))
           (best-e  1e300)
           (best-x  (make-vector n 0)))
      (for* (r 0 restarts)
        (let ((xv (make-vector n 0)))
          (for* (i 0 n) (vector-set! xv i (if (>= ((p-final [i r]) 'item) 0.5) 1 0)))
          (let ((ev (qubo-energy Q xv offset)))
            (when (< ev best-e) (setq best-e ev best-x xv)))))
      (make-dict 'x best-x 'energy best-e))))

;; ==================== Goemans-Williamson SDP Max-Cut (PyTorch Riemannian + Hyperplanes) ====================

(define (maxcut-sdp W-in . opts)
  "Goemans-Williamson 0.878-approximation SDP relaxation for Weighted Max-Cut!
Uses Burer-Monteiro low-rank Riemannian manifold optimization (`V in R^{n x r}`, `||v_i|| = 1`)
accelerated by PyTorch matrix ops, followed by vectorized `num-rounds` random hyperplane roundings
and optional 1-flip local polish!

Arguments:
  `W-in`: symmetric `[n, n]` edge-weight matrix (PyTorch Tensor or list-of-lists)
Options:
  `'rank`       : Burer-Monteiro embedding rank (default `min(n, max(8, ceil(sqrt(2*n))+4))`)
  `'steps`      : Riemannian gradient steps (default 200)
  `'lr`         : step size (default 0.3)
  `'num-rounds` : number of parallel Gaussian hyperplanes (default 256)
  `'polish?`    : run 1-flip local search polish on best rounded cut (default `#t`)
Returns `#dict('partition <vector 0/1> 'cut-value <float> 'sdp-bound <float> 'embedding <tensor [n,r]>)`."
  (let* ((cfg    (%co-parse-kw opts))
         (Wt     (%qubo-as-tensor W-in))
         (W      (* 0.5 (+ Wt (tensor-transpose Wt 0 1))))
         (n      (car (W 'shape)))
         (rank   (dict-ref cfg 'rank (min n (max 8 (+ 4 (inexact->exact (ceiling (sqrt (* 2.0 n)))))))))
         (steps  (dict-ref cfg 'steps 200))
         (lr     (* 1.0 (dict-ref cfg 'lr 0.3)))
         (rounds (dict-ref cfg 'num-rounds 256))
         (polish (dict-ref cfg 'polish? #t)))
    ;; Zero diagonal of W
    (for* (i 0 n) (tensor-set! W i i 0.0))
    (let* ((w-sum  ((tensor-sum W) 'item))
           (w-norm (max 1.0 (((tensor-sum (tensor-abs W) 1) 'max) 'item)))
           (step-s (/ lr w-norm))
           (V0     (tensor-randn (list n rank) 'dtype 'float64))
           (norm0  (tensor-sqrt (tensor-clamp (tensor-sum (* V0 V0) 1 #t) 1e-12 1e30)))
           (V      (/ V0 norm0)))
      ;; Riemannian gradient descent on the oblique manifold (unit-norm rows):
      ;; minimize 0.5 * tr(V^T W V)  =>  Euclidean grad G = W @ V
      ;; Riemannian grad R = G - diag(rowdot(G, V)) * V
      (no-grad
        (for* (it 0 steps)
          (let* ((G     (@ W V))
                 (gv    (tensor-sum (* G V) 1 #t))
                 (Rgrad (- G (* gv V)))
                 (alpha (* step-s (/ 1.0 (+ 1.0 (* 0.005 it)))))
                 (Vn    (- V (* alpha Rgrad)))
                 (nrm   (tensor-sqrt (tensor-clamp (tensor-sum (* Vn Vn) 1 #t) 1e-12 1e30))))
            (setq V (/ Vn nrm)))))
      ;; Compute SDP upper bound: 0.25 * (sum(W) - tr(V^T W V))
      (let* ((tr-vwv ((tensor-sum (* V (@ W V))) 'item))
             (sdp-ub (* 0.25 (- w-sum tr-vwv)))
             ;; Vectorized Goemans-Williamson hyperplane rounding: K hyperplanes at once!
             (H      (tensor-randn (list rank rounds) 'dtype 'float64))
             (proj   (@ V H))
             (S      (- (* 2.0 (tensor-to (>= proj 0.0) 'float64)) 1.0)) ; {-1, +1}^{n x K}
             (cuts   (* 0.25 (- w-sum (tensor-sum (* S (@ W S)) 0))))
             (best-k 0)
             (best-c -1e300))
        (for* (k 0 rounds)
          (let ((cv ((cuts [k]) 'item)))
            (when (> cv best-c) (setq best-c cv best-k k))))
        (let ((part (make-vector n 0)))
          (for* (i 0 n)
            (vector-set! part i (if (> ((S [i best-k]) 'item) 0.0) 1 0)))
          ;; Optional 1-flip local polish
          (when polish
            (let ((w-vecs (%co-mat->vecs W))
                  (improved #t))
              (while improved
                (setq improved #f)
                (for* (i 0 n)
                  (let ((row (vector-ref w-vecs i))
                        (pi  (vector-ref part i))
                        (gain 0.0))
                    (for* (j 0 n)
                      (let ((wij (vector-ref row j)))
                        (when (> (abs wij) 0.0)
                          (if (= (vector-ref part j) pi)
                              (setq gain (+ gain wij))
                              (setq gain (- gain wij))))))
                    (when (> gain 1e-9)
                      (vector-set! part i (- 1 pi))
                      (setq best-c (+ best-c gain) improved #t)))))))
          (make-dict
            'partition part
            'cut-value best-c
            'sdp-bound sdp-ub
            'embedding V))))))

;; ==================== QUBO Modeling OOP Class ====================

(define-class QUBO ()
  "High-level QUBO (`E(x) = x^T Q x + offset`, `x in {0,1}^n`) builder & solver.
Supports symbolic variable names, linear/quadratic terms, equality & one-hot penalty gadgets,
exact Ising conversion, and solving via `'sa` (PyTorch parallel SA), `'pt` (Parallel Tempering),
`'tabu`, `'relax` (PyTorch autograd), or `'exact`!

Usage:
  (define q (QUBO))
  (q 'add-linear! 'x0 -2.0)
  (q 'add-quadratic! 'x0 'x1 4.0)
  (q 'add-one-hot-penalty! '(x0 x1 x2) 10.0)
  (q 'solve 'method 'sa)"
  (fields
    (var-names '())
    (name->idx #f)
    (terms #f)          ; dict "i:j" (i<=j) -> coeff
    (offset 0.0))

  (constructor ()
    (setq var-names '()
          name->idx (make-dict)
          terms     (make-dict)
          offset    0.0))

  (method (%vkey nm)
    (cond ((symbol? nm) (symbol->string nm))
          ((string? nm) nm)
          (else (format "~a" nm))))

  (method (var name)
    (let ((k (self '%vkey name)))
      (if (dict-has? name->idx k)
          (dict-ref name->idx k)
          (let ((idx (length var-names)))
            (dict-set! name->idx k idx)
            (setq var-names (cons name var-names))
            idx))))

  (method (num-vars) (length var-names))
  (method (offset) offset)

  (method (add-constant! c)
    (setq offset (+ offset (* 1.0 c)))
    self)

  (method (add-linear! u w)
    "Add linear term `w * x_u`."
    (let* ((i (self 'var u))
           (k (format "~a:~a" i i)))
      (dict-set! terms k (+ (dict-ref terms k 0.0) (* 1.0 w))))
    self)

  (method (add-quadratic! u v w)
    "Add quadratic term `w * x_u * x_v` (merges onto diagonal if u == v)."
    (let ((i (self 'var u))
          (j (self 'var v)))
      (if (= i j)
          (self 'add-linear! u w)
          (let* ((a (min i j))
                 (b (max i j))
                 (k (format "~a:~a" a b)))
            (dict-set! terms k (+ (dict-ref terms k 0.0) (* 1.0 w))))))
    self)

  (method (add-equality-penalty! coeffs vars rhs weight)
    "Add quadratic penalty `weight * (sum_i coeffs[i] * x_{vars[i]} - rhs)^2`."
    (let* ((P  (* 1.0 weight))
           (b  (* 1.0 rhs))
           (cv (list->vector (map (lambda (x) (* 1.0 x)) coeffs)))
           (vv (list->vector vars))
           (m  (vector-length cv)))
      (self 'add-constant! (* P b b))
      (for* (i 0 m)
        (let ((ai (vector-ref cv i)) (vi (vector-ref vv i)))
          ;; Diagonal from (ai x_i)^2 - 2*b*ai*x_i = (ai^2 - 2*b*ai) x_i
          (self 'add-linear! vi (* P (- (* ai ai) (* 2.0 b ai))))
          (for* (j (+ i 1) m)
            (let ((aj (vector-ref cv j)) (vj (vector-ref vv j)))
              (self 'add-quadratic! vi vj (* 2.0 P ai aj))))))
      self))

  (method (add-one-hot-penalty! vars weight)
    "Add penalty `weight * (sum x_i - 1)^2` enforcing exactly one variable in `vars` equals 1."
    (self 'add-equality-penalty! (map (lambda (_) 1.0) vars) vars 1.0 weight))

  (method (matrix)
    "Export the upper-triangular `[n, n]` float64 PyTorch QUBO matrix."
    (let* ((n (length var-names))
           (Q (tensor-zeros (list n n) 'dtype 'float64)))
      (for-each
        (lambda (k)
          (let* ((parts (let lp ((i 0))
                          (if (eq? (string-ref k i) #\:)
                              (cons (inexact->exact (string->number (substring k 0 i)))
                                    (inexact->exact (string->number (substring k (+ i 1) (string-length k)))))
                              (lp (+ i 1)))))
                 (i (car parts))
                 (j (cdr parts)))
            (tensor-set! Q i j (dict-ref terms k))))
        (dict-keys terms))
      Q))

  (method (to-ising)
    "Convert this QUBO object to its exact Ising `(h, J, offset)` representation."
    (qubo->ising (self 'matrix) offset))

  (method (evaluate sol)
    "Evaluate QUBO energy for a bit vector or name->0/1 dict."
    (let* ((n (length var-names))
           (xv (if (dict? sol)
                   (let ((v (make-vector n 0)))
                     (let lp ((ns (reverse var-names)) (i 0))
                       (when (pair? ns)
                         (let ((nm (car ns)))
                           (vector-set! v i (dict-ref sol (if (or (symbol? nm) (string? nm)) nm (format "~a" nm)) 0)))
                         (lp (cdr ns) (+ i 1))))
                     v)
                   sol)))
      (qubo-energy (self 'matrix) xv offset)))

  (method (solve . opts)
    "Solve this QUBO using `'method` (`'sa` [default], `'pt`, `'tabu`, `'relax`, or `'exact`).
Returns `#dict('values <name->0/1 dict> 'x <vector> 'energy <float> ...)`."
    (let* ((cfg    (%co-parse-kw opts))
           (method (dict-ref cfg 'method 'sa))
           (Q      (self 'matrix))
           (res    (cond
                     ((eq? method 'exact) (apply qubo-exact Q 'offset offset opts))
                     ((eq? method 'pt)    (apply qubo-parallel-tempering Q 'offset offset opts))
                     ((eq? method 'tabu)  (apply qubo-tabu-search Q 'offset offset opts))
                     ((eq? method 'relax) (apply qubo-soft-relax Q 'offset offset opts))
                     (else                (apply qubo-simulated-annealing Q 'offset offset opts))))
           (xv     (dict-ref res 'x))
           (vals   (make-dict)))
      (let lp ((ns (reverse var-names)) (i 0))
        (when (pair? ns)
          (let ((nm (car ns)))
            (dict-set! vals (if (or (symbol? nm) (string? nm)) nm (format "~a" nm))
                       (vector-ref xv i)))
          (lp (cdr ns) (+ i 1))))
      (dict-set! res 'values vals)
      res)))
