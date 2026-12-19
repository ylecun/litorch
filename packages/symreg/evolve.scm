;; ============================================================================
;; packages/symreg/evolve.scm — PySR-Style Evolutionary GP + PyTorch Autograd
;; ============================================================================
;;
;; Combines homoiconic Genetic Programming over native Lisp S-expressions with
;; vectorized PyTorch Autograd constant optimization (`optim-adam`) and a
;; PySR-style complexity-vs-accuracy Pareto Frontier (Hall of Fame).

;; ==================== 1. Differentiable PyTorch Constant Optimization ====================

(define (%sr-extract-constants e)
  "Replace every numeric leaf in `e` with `'(const-slot i)` and return `(cons template init-vals-list)`."
  (let ((vals '()) (idx 0))
    (let ((tmpl
           (let walk ((node e))
             (cond
               ((number? node)
                (let ((k idx))
                  (setq vals (cons (* 1.0 node) vals)
                        idx  (+ idx 1))
                  (list 'const-slot k)))
               ((pair? node) (cons (car node) (map walk (cdr node))))
               (else node)))))
      (cons tmpl (reverse vals)))))

(define (%sr-plug-constants tmpl vals-vec)
  "Substitute `vals-vec` (Scheme vector of floats) into `'(const-slot i)` placeholders."
  (let walk ((node tmpl))
    (cond
      ((and (pair? node) (eq? (car node) 'const-slot))
       (vector-ref vals-vec (cadr node)))
      ((pair? node) (cons (car node) (map walk (cdr node))))
      (else node))))

(define (%sr-mse-and-r2 pred y-true y-var)
  "Compute `(cons mse r2)` safely (returning `(cons 1e30 -1e30)` on NaN/Inf)."
  (let* ((d    (- pred y-true))
         (mse  ((tensor-mean (* d d)) 'item)))
    (if (%sr-finite? mse)
        (cons mse (- 1.0 (/ mse (max 1e-15 y-var))))
        (cons 1e30 -1e30))))

(define (eval-loss e var-env y-true y-var)
  "Evaluate `(cons mse r2)` of S-expression `e` without gradients."
  (with-no-grad
    (lambda ()
      (try
        (let ((pred (eval-expr e var-env #f #t)))
          (%sr-mse-and-r2 pred y-true y-var))
        (catch _ (cons 1e30 -1e30))))))

(define (%sr-lm-polish tmpl init-vs var-env y-true y-var max-steps)
  "Fast damped Levenberg-Marquardt nonlinear least-squares polish on `K` symbolic constants!
Uses vectorized libtorch evaluations + `linalg-solve` on the `K x K` Gauss-Newton normal equations
for quadratic convergence to machine precision (`1e-15`). Returns `(list best-vec best-mse best-r2)`."
  (with-no-grad
    (lambda ()
      (let* ((K        (vector-length init-vs))
             (cur      (list->vector (vector->list init-vs)))
             (N        (car (y-true 'shape)))
             (eval-at  (lambda (v)
                         (eval-expr tmpl var-env (tensor (vector->list v) 'dtype 'float64) #f #t)))
             (r0       (try (- (eval-at cur) y-true) (catch _ #f)))
             (best-mse (if r0
                           (let ((m ((tensor-mean (* r0 r0)) 'item))) (if (%sr-finite? m) m 1e30))
                           1e30))
             (best-v   (list->vector (vector->list cur)))
             (lam      1e-3))
        (when (and r0 (< best-mse 1e20))
          (let lp ((it 0) (r r0) (mse best-mse) (l lam))
            (when (and (< it max-steps) (> mse 1e-15) (< l 1e8))
              (try
                (let ((cols '()) (ok? #t))
                  ;; Compute [N, K] Jacobian via centered finite differences
                  (for* (j 0 K)
                    (let* ((vj (vector-ref cur j))
                           (h  (max 1e-6 (* 1e-5 (abs vj))))
                           (vp (list->vector (vector->list cur)))
                           (vm (list->vector (vector->list cur))))
                      (vector-set! vp j (+ vj h))
                      (vector-set! vm j (- vj h))
                      (let* ((fp (eval-at vp))
                             (fm (eval-at vm))
                             (dj (/ (- fp fm) (* 2.0 h))))
                        (if (or (> ((tensor-sum (tensor-isnan dj)) 'item) 0)
                                (> ((tensor-sum (tensor-isinf dj)) 'item) 0))
                            (setq ok? #f)
                            (setq cols (cons dj cols))))))
                  (if (not ok?)
                      (lp (+ it 1) r mse (* l 10.0))
                      (let* ((J   (tensor-stack (reverse cols) 1))            ; [N, K]
                             (Jt  (tensor-t J))                               ; [K, N]
                             (H   (tensor-mm Jt J))                           ; [K, K]
                             (g   (tensor-mm Jt (r 'view (list N 1))))        ; [K, 1]
                             (A   (+ H (* l (+ (tensor-eye K 'dtype 'float64)
                                               (* 1e-6 (tensor-eye K 'dtype 'float64))))))
                             (dx  (((linalg-solve A (- g)) 'reshape (list K)) '->list))
                             (nxt (list->vector (vector->list cur))))
                        (for* (j 0 K) (vector-set! nxt j (+ (vector-ref cur j) (list-ref dx j))))
                        (let* ((rn   (- (eval-at nxt) y-true))
                               (msen ((tensor-mean (* rn rn)) 'item)))
                          (if (and (%sr-finite? msen) (< msen mse))
                              (begin
                                (setq cur nxt)
                                (when (< msen best-mse)
                                  (setq best-mse msen best-v (list->vector (vector->list nxt))))
                                (lp (+ it 1) rn msen (max 1e-9 (* l 0.3))))
                              (lp (+ it 1) r mse (* l 5.0)))))))
                (catch _ (lp (+ it 1) r mse (* l 10.0)))))))
        (list best-v best-mse (- 1.0 (/ best-mse (max 1e-15 y-var))))))))

(define (optimize-constants e var-env y-true y-var . opts)
  "Optimize all numeric constants inside S-expression `e` using PyTorch Autograd (`optim-adam`)
warm-start + Damped Levenberg-Marquardt quadratic polish!
Options: `'steps 20`, `'lm-steps 12`, `'lr 0.14`, `'restarts 1`.
Returns `(list opt-expr mse r2)`."
  (let* ((cfg      (%sr-parse-kw opts))
         (steps    (dict-ref cfg 'steps 20))
         (lm-steps (dict-ref cfg 'lm-steps 12))
         (lr0      (* 1.0 (dict-ref cfg 'lr 0.14)))
         (restarts (dict-ref cfg 'restarts 1))
         (ext      (%sr-extract-constants e))
         (tmpl     (car ext))
         (init-vs  (cdr ext)))
    (if (null? init-vs)
        (let ((mr (eval-loss e var-env y-true y-var)))
          (list e (car mr) (cdr mr)))
        (let ((best-vs  (list->vector init-vs))
              (best-mse 1e30)
              (best-r2  -1e30))
          ;; Evaluate initial constants first
          (let ((mr0 (eval-loss e var-env y-true y-var)))
            (setq best-mse (car mr0) best-r2 (cdr mr0)))
          (for* (r 0 restarts)
            (let* ((start-vs (cond
                               ((= r 0) init-vs)
                               ((and (= r 1) (> best-mse (* 10.0 y-var)))
                                ;; Escape denominator poles by trying strictly positive initial constants
                                (map (lambda (v) (+ (abs v) 0.8)) init-vs))
                               (else
                                (map (lambda (v) (+ v (* 0.8 (%sr-randn)))) init-vs))))
                   (c        (tensor start-vs 'dtype 'float64 'requires-grad #t))
                   (opt      (optim-adam (list c) lr0))
                   (loc-vs   (list->vector start-vs))
                   (loc-mse  1e30))
              ;; Phase 1: PyTorch Autograd Adam warm-start (escapes nonlinear local traps)
              (let loop ((it 0))
                (when (and (< it steps) (> best-mse 1e-14))
                  (try
                    (begin
                      (let* ((prog (/ (* 1.0 it) (max 1 steps)))
                             (lr   (* lr0 (+ 0.05 (* 0.95 (* 0.5 (+ 1.0 (cos (* 3.141592653589793 prog)))))))))
                        (opt 'set-lr! lr))
                      (opt 'zero-grad!)
                      (let* ((pred (eval-expr tmpl var-env c #t))
                             (diff (- pred y-true))
                             (loss (tensor-mean (* diff diff)))
                             (lv   (loss 'item)))
                        (when (%sr-finite? lv)
                          (when (< lv loc-mse)
                            (setq loc-mse lv loc-vs (list->vector ((c 'detach) '->list))))
                          (when (< lv best-mse)
                            (setq best-mse lv
                                  best-r2  (- 1.0 (/ lv (max 1e-15 y-var)))
                                  best-vs  (list->vector ((c 'detach) '->list))))
                          (loss 'backward!)
                          (let ((g (c 'grad)))
                            (when (and g (= ((tensor-sum (tensor-isnan g)) 'item) 0)
                                         (= ((tensor-sum (tensor-isinf g)) 'item) 0))
                              (opt 'step!))))))
                    (catch _ #f))
                  (loop (+ it 1))))
              ;; Phase 2: Quadratic Levenberg-Marquardt polish from best Adam iterate!
              (when (and (> lm-steps 0) (> best-mse 1e-14))
                (let ((lm-res (%sr-lm-polish tmpl loc-vs var-env y-true y-var lm-steps)))
                  (when (< (cadr lm-res) best-mse)
                    (setq best-vs  (car lm-res)
                          best-mse (cadr lm-res)
                          best-r2  (caddr lm-res)))))))
          (let ((opt-e (%sr-plug-constants tmpl best-vs)))
            (list opt-e best-mse best-r2))))))

;; ==================== 2. Random Expression Trees & Homoiconic Genetic Operators ====================

(define (%sr-rand-const)
  (let ((u (%sr-rand)))
    (cond
      ((< u 0.20) (* 1.0 (- (%sr-randint 7) 3)))  ; small integers -3..3
      ((< u 0.55) (* 2.0 (%sr-randn)))
      (else       (* 0.5 (%sr-randn))))))

(define (%sr-rand-leaf vars)
  (if (and (pair? vars) (< (%sr-rand) 0.65))
      (%sr-choice vars)
      (%sr-rand-const)))

(define (random-expr max-depth vars unary-ops binary-ops . rest)
  "Generate a random symbolic S-expression (`method` `'grow` or `'full`)."
  (let ((method (if (pair? rest) (car rest) 'grow)))
    (let gen ((d max-depth))
      (let ((has-u (pair? unary-ops))
            (has-b (pair? binary-ops)))
        (cond
          ((or (<= d 0) (and (not has-u) (not has-b)))
           (%sr-rand-leaf vars))
          ((and (eq? method 'grow) (< (%sr-rand) 0.30))
           (%sr-rand-leaf vars))
          ((and has-u (or (not has-b) (< (%sr-rand) 0.32)))
           (list (%sr-choice unary-ops) (gen (- d 1))))
          (else
           (list (%sr-choice binary-ops) (gen (- d 1)) (gen (- d 1)))))))))

(define (sr-crossover e1 e2 max-size max-depth)
  "Subtree crossover between two symbolic S-expressions `e1` and `e2`."
  (let* ((s1 (expr-subtrees e1))
         (s2 (expr-subtrees e2))
         (p1 (car (%sr-choice s1)))
         (sub2 (cdr (%sr-choice s2)))
         (child (expr-replace-at e1 p1 sub2)))
    (if (and (<= (expr-size child) max-size) (<= (expr-depth child) max-depth))
        child
        e1)))

(define (sr-mutate e vars unary-ops binary-ops max-size max-depth)
  "Apply one of 7 homoiconic tree mutations to S-expression `e`."
  (let* ((subs (expr-subtrees e))
         (pick (%sr-choice subs))
         (path (car pick))
         (node (cdr pick))
         (r    (%sr-rand))
         (cand
          (cond
            ;; 1. Point mutation (swap op of same arity, or leaf <-> var/const)
            ((< r 0.24)
             (cond
               ((not (pair? node))
                (if (and (number? node) (< (%sr-rand) 0.65))
                    (+ (* node (+ 0.8 (* 0.4 (%sr-rand)))) (* 0.3 (%sr-randn)))
                    (%sr-rand-leaf vars)))
               ((and (= (length node) 2) (pair? unary-ops))
                (expr-replace-at e path (list (%sr-choice unary-ops) (cadr node))))
               ((and (= (length node) 3) (pair? binary-ops))
                (expr-replace-at e path (list (%sr-choice binary-ops) (cadr node) (caddr node))))
               (else e)))

            ;; 2. Subtree replacement (grow fresh subtree up to depth 2)
            ((< r 0.46)
             (expr-replace-at e path (random-expr 2 vars unary-ops binary-ops 'grow)))

            ;; 3. Insert unary wrapper or binary sibling around random node
            ((< r 0.64)
             (if (and (pair? unary-ops) (< (%sr-rand) 0.5))
                 (expr-replace-at e path (list (%sr-choice unary-ops) node))
                 (if (pair? binary-ops)
                     (let ((op (%sr-choice binary-ops))
                           (sib (%sr-rand-leaf vars)))
                       (expr-replace-at e path (if (< (%sr-rand) 0.5) (list op node sib) (list op sib node))))
                     e)))

            ;; 4. Hoist / unwrap mutation (fights tree bloat!)
            ((< r 0.78)
             (if (and (pair? node) (>= (length node) 2))
                 (let ((child (if (= (length node) 2) (cadr node)
                                  (if (< (%sr-rand) 0.5) (cadr node) (caddr node)))))
                   (expr-replace-at e path child))
                 e))

            ;; 5. Affine wrap (`(+ c0 (* c1 node))`) — unlocks instant autograd scaling/shifting!
            ((< r 0.88)
             (let ((wrapped (list '+ (%sr-rand-const) (list '* (%sr-rand-const) node))))
               (expr-replace-at e path wrapped)))

            ;; 6. Constant perturbation across whole tree
            ((< r 0.95)
             (let walk ((nd e))
               (cond
                 ((number? nd) (+ (* nd (+ 0.7 (* 0.6 (%sr-rand)))) (* 0.25 (%sr-randn))))
                 ((pair? nd)   (cons (car nd) (map walk (cdr nd))))
                 (else nd))))

            ;; 7. Algebraic simplification
            (else (simplify-expr e)))))
    (if (and (<= (expr-size cand) max-size) (<= (expr-depth cand) max-depth))
        cand
        e)))

;; ==================== 3. Pareto Frontier (Hall of Fame) ====================

(define (%sr-make-entry expr mse r2)
  (let ((d (make-dict)))
    (dict-set! d 'expr expr)
    (dict-set! d 'size (expr-size expr))
    (dict-set! d 'mse  (* 1.0 mse))
    (dict-set! d 'r2   (* 1.0 r2))
    (dict-set! d 'score 0.0)
    d))

(define (%sr-hof-update! hof expr mse r2 max-size)
  "Update complexity-indexed hall-of-fame dict `hof` with candidate `(expr, mse, r2)`."
  (when (%sr-finite? mse)
    (let* ((se  (simplify-expr expr))
           (sz  (expr-size se))
           (key (format "~a" sz)))
      (when (<= sz max-size)
        (let ((prev (dict-ref hof key #f)))
          (when (or (not prev) (< mse (dict-ref prev 'mse 1e30)))
            (dict-set! hof key (%sr-make-entry se mse r2))))))))

(define (%sr-build-pareto-front hof)
  "Extract strictly non-dominated Pareto frontier sorted by increasing complexity, with PySR drop scores."
  (let* ((entries (map (lambda (k) (dict-ref hof k)) (dict-keys hof)))
         (sorted  (let ms ((lst entries))
                    (let ((len (length lst)))
                      (if (<= len 1) lst
                          (let* ((mid (quotient len 2))
                                 (l (let lp ((i 0) (s lst) (a '())) (if (>= i mid) (reverse a) (lp (+ i 1) (cdr s) (cons (car s) a)))))
                                 (r (let lp ((i 0) (s lst)) (if (>= i mid) s (lp (+ i 1) (cdr s))))))
                            (let mg ((a (ms l)) (b (ms r)) (ac '()))
                              (cond ((null? a) (append (reverse ac) b))
                                    ((null? b) (append (reverse ac) a))
                                    ((<= (dict-ref (car a) 'size) (dict-ref (car b) 'size))
                                     (mg (cdr a) b (cons (car a) ac)))
                                    (else (mg a (cdr b) (cons (car b) ac))))))))))
         (front '())
         (best-mse 1e300))
    ;; Keep strictly improving MSE entries as complexity increases
    (for-each
      (lambda (ent)
        (let ((m (dict-ref ent 'mse)))
          (when (< m (* best-mse 0.999999))
            (setq best-mse m
                  front (cons ent front)))))
      sorted)
    (let ((ord (reverse front)))
      ;; Compute PySR score = -d(log(mse + 1e-15)) / d(size)
      (when (pair? ord)
        (dict-set! (car ord) 'score 0.0)
        (let lp ((prev (car ord)) (rest (cdr ord)))
          (when (pair? rest)
            (let* ((cur (car rest))
                   (dc  (max 1.0 (* 1.0 (- (dict-ref cur 'size) (dict-ref prev 'size)))))
                   (m0  (+ (dict-ref prev 'mse) 1e-15))
                   (m1  (+ (dict-ref cur  'mse) 1e-15))
                   (sc  (/ (- (log m0) (log m1)) dc)))
              (dict-set! cur 'score sc)
              (lp cur (cdr rest))))))
      ord)))

(define (symreg-best front . opts)
  "Select the best entry from a Pareto frontier `front`.
Options: `'criterion 'score` (default PySR knee score among accurate models), `'mse` (lowest MSE), or `'r2`."
  (let* ((cfg  (%sr-parse-kw opts))
         (crit (dict-ref cfg 'criterion 'score)))
    (cond
      ((null? front) #f)
      ((= (length front) 1) (car front))
      ((or (eq? crit 'mse) (eq? crit 'r2))
       (list-ref front (- (length front) 1)))
      (else
       ;; Pick highest score among entries within 1.5x of min MSE or MSE < 1e-6 (exact recovery wins!)
       (let* ((min-mse (fold-left min 1e300 (map (lambda (e) (dict-ref e 'mse)) front)))
              ;; If an entry achieves near-exact fit (< 1e-8), prefer the simplest such entry!
              (exact-hits (filter (lambda (e) (<= (dict-ref e 'mse) (max 1e-8 (* 10.0 min-mse)))) front)))
         (if (and (pair? exact-hits) (< min-mse 1e-6))
             (car exact-hits)
             (let ((best (car front)) (best-sc -1e300))
               (for-each
                 (lambda (e)
                   (when (<= (dict-ref e 'mse) (max 1e-6 (* 5.0 min-mse)))
                     (let ((sc (dict-ref e 'score)))
                       (when (> sc best-sc)
                         (setq best e best-sc sc)))))
                 front)
               best)))))))

(define (symreg-pareto-report front)
  "Format a PySR-style Hall-of-Fame ASCII table of the Pareto frontier."
  (let ((lines (list
                 "Complexity |      MSE     |    R^2   |  Score | Equation"
                 "-----------+--------------+----------+--------+------------------------------------------")))
    (for-each
      (lambda (e)
        (let* ((sz  (dict-ref e 'size))
               (mse (dict-ref e 'mse))
               (r2  (dict-ref e 'r2))
               (sc  (dict-ref e 'score 0.0))
               (eqs (expr->infix (dict-ref e 'expr)))
               (ms  (if (< mse 1e-3)
                        (let* ((ex (inexact->exact (floor (/ (log (max 1e-30 mse)) (log 10.0)))))
                               (mn (/ (round (* (/ mse (expt 10.0 ex)) 100.0)) 100.0)))
                          (format "~ae~a" mn ex))
                        (format "~a" (/ (round (* mse 100000.0)) 100000.0))))
               (r2s (format "~a" (/ (round (* r2 10000.0)) 10000.0)))
               (scs (format "~a" (/ (round (* sc 100.0)) 100.0))))
          (setq lines (append lines (list (format "    ~a\t   | ~a\t  | ~a\t | ~a\t| ~a" sz ms r2s scs eqs))))))
      front)
    (string-join lines "\n")))

;; ==================== 4. Evolutionary GP + Autograd Engine (`symreg-evolve`) ====================

(define (symreg-evolve X y . opts)
  "Discover analytical S-expression equations from `(X, y)` via Hybrid Evolutionary GP + PyTorch Autograd!
Options:
  - `'n-generations 30`   — evolutionary generations
  - `'pop-size 40`        — population size
  - `'max-size 18`        — maximum expression node count
  - `'max-depth 4`        — maximum expression tree depth
  - `'unary-ops '(sin cos exp log sqrt sq neg)`
  - `'binary-ops '(+ - * /)`
  - `'var-names #f`       — list of variable symbols (default `'(x0 x1 ...)`)
  - `'opt-steps 22`       — PyTorch Adam steps per constant optimization
  - `'opt-prob 0.35`      — probability of running autograd optimization on a new offspring
  - `'parsimony 0.002`    — complexity penalty weight during tournament selection
  - `'target-mse 1e-9`    — early-stopping threshold when exact formula is discovered
  - `'seed #f`            — optional deterministic PRNG seed
  - `'verbose? #f`        — print progress per generation
Returns dict: `'pareto-front`, `'best`, `'var-names`, `'history`."
  (let* ((cfg       (%sr-parse-kw opts))
         (n-gen     (dict-ref cfg 'n-generations 30))
         (pop-sz    (dict-ref cfg 'pop-size 40))
         (max-size  (dict-ref cfg 'max-size 18))
         (max-depth (dict-ref cfg 'max-depth 4))
         (u-ops     (dict-ref cfg 'unary-ops '(sin cos exp sq neg)))
         (b-ops     (dict-ref cfg 'binary-ops '(+ - * /)))
         (opt-steps (dict-ref cfg 'opt-steps 14))
         (opt-prob  (* 1.0 (dict-ref cfg 'opt-prob 0.55)))
         (pars      (* 1.0 (dict-ref cfg 'parsimony 0.001)))
         (tgt-mse   (* 1.0 (dict-ref cfg 'target-mse 1e-9)))
         (verb?     (dict-ref cfg 'verbose? #f))
         (seed      (dict-ref cfg 'seed #f))
         (env-pair  (%sr-make-var-env X (dict-ref cfg 'var-names #f)))
         (var-env   (car env-pair))
         (vars      (cdr env-pair))
         (yt        (let ((t (if (tensor? y) (tensor-to (y 'detach) 'float64) (tensor y 'dtype 'float64))))
                      (t 'reshape (list (t 'numel)))))
         (y-var     (max 1e-12 ((tensor-var yt) 'item)))
         (hof       (make-dict))
         (history   '()))

    (when seed (symreg-seed! seed))

    ;; Helper: evaluate individual (optionally optimizing constants via PyTorch autograd!)
    (define (eval-ind e do-opt?)
      (let* ((se (simplify-expr e))
             (res (if (and do-opt? (> (expr-count-constants se) 0) (<= (expr-size se) max-size))
                      (optimize-constants se var-env yt y-var 'steps opt-steps 'lr 0.14)
                      (let ((mr (eval-loss se var-env yt y-var)))
                        (list se (car mr) (cdr mr)))))
             (fe  (simplify-expr (car res)))
             (mse (cadr res))
             (r2  (caddr res))
             (fit (+ (/ mse y-var) (* pars (expr-size fe)))))
        (%sr-hof-update! hof fe mse r2 max-size)
        (list fe mse r2 fit)))

    ;; Initialize population: seeded building blocks + ramped half-and-half random trees
    (let ((pop (make-vector pop-sz #f)))
      ;; Seed clean low-complexity primitives (variables, unary(var), c*var, affine, rational)
      (let ((seeds '()))
        (for-each (lambda (v)
                    (setq seeds (cons v seeds))
                    (setq seeds (cons (list '* 1.0 v) seeds))
                    (setq seeds (cons (list '+ 1.0 (list '* 1.0 v)) seeds))
                    (when (memq 'sq u-ops)
                      (setq seeds (cons (list '+ 1.0 (list 'sq v)) seeds))
                      (when (or (memq 'inv u-ops) (memq '/ b-ops))
                        (setq seeds (cons (list '/ 1.0 (list '+ 1.0 (list 'sq v))) seeds))))
                    (for-each (lambda (u)
                                (setq seeds (cons (list u v) seeds))
                                (setq seeds (cons (list '* 1.0 (list u v)) seeds)))
                              u-ops))
                  vars)
        (for* (i 0 pop-sz)
          (let ((e (if (< i (length seeds))
                       (list-ref seeds i)
                       (random-expr (+ 1 (modulo i max-depth)) vars u-ops b-ops
                                    (if (= (modulo i 2) 0) 'grow 'full)))))
            (vector-set! pop i (eval-ind e (< i (min 20 pop-sz)))))))

      ;; Tournament selection helper
      (define (tournament k)
        (let ((best (vector-ref pop (%sr-randint pop-sz))))
          (for* (_ 1 k)
            (let ((cand (vector-ref pop (%sr-randint pop-sz))))
              (when (< (list-ref cand 3) (list-ref best 3))
                (setq best cand))))
          best))

      ;; Main evolutionary loop
      (let gen-loop ((g 0))
        (let* ((front   (%sr-build-pareto-front hof))
               (cur-best (if (pair? front) (list-ref front (- (length front) 1)) #f))
               (min-mse  (if cur-best (dict-ref cur-best 'mse) 1e30)))
          (setq history (cons min-mse history))
          (when verb?
            (display (format "  [GP gen ~a/~a] best MSE=~a | ~a\n"
                             g n-gen min-mse (if cur-best (expr->infix (dict-ref cur-best 'expr)) "none"))))
          (when (and (< g n-gen) (> min-mse tgt-mse))
            ;; Elitism: preserve top Pareto entries into next generation
            (let ((next-pop (make-vector pop-sz #f))
                  (idx 0))
              (for-each
                (lambda (ent)
                  (when (< idx (min 4 pop-sz))
                    (let ((e (dict-ref ent 'expr)))
                      (vector-set! next-pop idx (list e (dict-ref ent 'mse) (dict-ref ent 'r2)
                                                      (+ (/ (dict-ref ent 'mse) y-var) (* pars (expr-size e)))))
                      (setq idx (+ idx 1)))))
                (reverse front))
              ;; Fill rest with crossover / mutation / fresh immigrants (tournament k=2 preserves diversity!)
              (while (< idx pop-sz)
                (let* ((r (%sr-rand))
                       (child-e
                        (cond
                          ((< r 0.38)
                           (sr-crossover (car (tournament 2)) (car (tournament 2)) max-size max-depth))
                          ((< r 0.82)
                           (sr-mutate (car (tournament 2)) vars u-ops b-ops max-size max-depth))
                          (else
                           (random-expr (+ 1 (%sr-randint max-depth)) vars u-ops b-ops 'grow))))
                       (do-opt? (< (%sr-rand) opt-prob)))
                  (vector-set! next-pop idx (eval-ind child-e do-opt?))
                  (setq idx (+ idx 1))))
              (setq pop next-pop))
            (gen-loop (+ g 1)))))

      ;; Final high-precision Autograd polish + constant snapping on all Pareto front entries!
      (let ((raw-front (%sr-build-pareto-front hof))
            (polished  (make-dict)))
        (for-each
          (lambda (ent)
            (let* ((e0   (dict-ref ent 'expr))
                   (res  (optimize-constants e0 var-env yt y-var 'steps 75 'lr 0.08 'restarts 2))
                   (pe   (simplify-expr (car res)))
                   (pmse (cadr res))
                   (pr2  (caddr res))
                   ;; Try snapping near-integers/near-zero constants if it preserves accuracy!
                   (se   (snap-constants pe 2e-3))
                   (smr  (eval-loss se var-env yt y-var)))
              (%sr-hof-update! polished pe pmse pr2 max-size)
              (when (<= (car smr) (max 1e-10 (* 1.02 pmse)))
                (%sr-hof-update! polished se (car smr) (cdr smr) max-size))))
          raw-front)
        (let* ((final-front (%sr-build-pareto-front polished))
               (best        (symreg-best final-front))
               (out         (make-dict)))
          (dict-set! out 'pareto-front final-front)
          (dict-set! out 'best         best)
          (dict-set! out 'var-names    vars)
          (dict-set! out 'history      (reverse history))
          out)))))

;; ==================== 5. Scikit-Learn / PySR-Style `SymbolicRegressor` Class ====================

(define-class SymbolicRegressor ()
  "PySR / scikit-learn style Symbolic Regression estimator backed by Evolutionary GP + PyTorch Autograd (or SINDy / hybrid)!
Usage:
  (define model (SymbolicRegressor 'n-generations 30 'pop-size 45 'seed 42))
  (model 'fit! X y)
  (display (model 'report))
  (define y-hat (model 'predict X-test))
  (model 'equation)   ; -> \"2.5*sin(x0) + 0.5*x1^2\"
  (model 'to-latex)   ; -> \"2.5 \\cdot \\sin\\left(x_0\\right) + ...\""
  (fields
    (config '())
    (method-kind 'gp)
    (front '())
    (best-entry #f)
    (vars '())
    (loss-history '()))

  (constructor opts
    (let ((cfg (%sr-parse-kw opts)))
      (setq config opts
            method-kind (dict-ref cfg 'method 'gp))))

  (method (fit! X y . extra-opts)
    "Fit symbolic model to dataset `(X, y)` and populate Pareto frontier."
    (let* ((all-opts (append config extra-opts))
           (res (cond
                  ((eq? method-kind 'sindy) (apply symreg-sindy X y all-opts))
                  ((eq? method-kind 'auto)  (apply symreg-auto  X y all-opts))
                  (else                     (apply symreg-evolve X y all-opts)))))
      (setq front        (dict-ref res 'pareto-front '())
            best-entry   (dict-ref res 'best #f)
            vars         (dict-ref res 'var-names '())
            loss-history (dict-ref res 'history '()))
      self))

  (method (pareto-front) front)
  (method (history) loss-history)
  (method (var-names) vars)
  (method (best . opts) (if (pair? opts) (apply symreg-best front opts) best-entry))
  (method (best-expr) (if best-entry (dict-ref best-entry 'expr) 0.0))
  (method (equation)  (expr->infix (self 'best-expr)))
  (method (to-latex)  (expr->latex (self 'best-expr)))
  (method (to-pytorch)(expr->pytorch (self 'best-expr)))
  (method (diff var)  (diff-expr (self 'best-expr) var))
  (method (report)    (symreg-pareto-report front))
  (method (predict X . rest)
    "Evaluate discovered equation (or optional specific expression `expr`) on tensor `X`."
    (let* ((e (if (pair? rest) (car rest) (self 'best-expr)))
           (fn (expr->fn e vars)))
      (fn X))))
