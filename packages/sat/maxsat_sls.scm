;; ============================================================================
;; packages/sat/maxsat_sls.scm — WalkSAT, ProbSAT, PyTorch Parallel MaxSAT &
;;                               Core-Guided Weighted Partial MaxSAT (WPM1)
;; ============================================================================

;; ==================== Incremental SLS Core (WalkSAT & ProbSAT) ====================

(define (%sls-solve clauses mode cfg)
  (let* ((max-flips (dict-ref cfg 'max-flips 50000))
         (max-tries (dict-ref cfg 'max-tries 20))
         (noise     (dict-ref cfg 'noise 0.5))
         (cb        (dict-ref cfg 'cb 2.3))
         (eps       (dict-ref cfg 'eps 1.0))
         (seed      (dict-ref cfg 'seed #f))
         (num-vars  (dict-ref cfg 'num-vars 0)))
    (when seed (sat-seed! seed))
    ;; Convert clauses to vectors and determine num-vars
    (let* ((cvecs (list->vector
                    (map (lambda (cl)
                           (let ((v (if (vector? cl) cl (list->vector cl))))
                             (for* (i 0 (vector-length v))
                               (let ((av (abs (vector-ref v i))))
                                 (when (> av num-vars) (setq num-vars av))))
                             v))
                         clauses)))
           (m (vector-length cvecs)))
      (cond
        ((= m 0)
         (let ((d (make-dict)))
           (for* (v 1 (+ num-vars 1)) (dict-set! d (format "~a" v) #f))
           d))
        ((let ((has-empty #f))
           (for* (i 0 m) (when (= (vector-length (vector-ref cvecs i)) 0) (setq has-empty #t)))
           has-empty)
         #f)
        (else
         ;; Build positive & negative occurrence lists per variable
         (let ((pos-occ (make-vector (+ num-vars 1) '()))
               (neg-occ (make-vector (+ num-vars 1) '())))
           (for* (ci 0 m)
             (let* ((cl (vector-ref cvecs ci))
                    (clen (vector-length cl)))
               (for* (j 0 clen)
                 (let ((lit (vector-ref cl j)))
                   (if (> lit 0)
                       (vector-set! pos-occ lit (cons ci (vector-ref pos-occ lit)))
                       (vector-set! neg-occ (- lit) (cons ci (vector-ref neg-occ (- lit)))))))))
           ;; Convert occ lists to vectors for fast inner-loop scanning
           (for* (v 1 (+ num-vars 1))
             (vector-set! pos-occ v (list->vector (vector-ref pos-occ v)))
             (vector-set! neg-occ v (list->vector (vector-ref neg-occ v))))

           (let ((assign     (make-vector (+ num-vars 1) #f))
                 (true-cnt   (make-vector m 0))
                 (unsat-list (make-vector m 0))
                 (unsat-pos  (make-vector m -1))
                 (unsat-len  0)
                 (solved     #f))

             (define (add-unsat! ci)
               (when (= (vector-ref unsat-pos ci) -1)
                 (vector-set! unsat-list unsat-len ci)
                 (vector-set! unsat-pos ci unsat-len)
                 (setq unsat-len (+ unsat-len 1))))

             (define (rem-unsat! ci)
               (let ((pos (vector-ref unsat-pos ci)))
                 (when (>= pos 0)
                   (setq unsat-len (- unsat-len 1))
                   (let ((last (vector-ref unsat-list unsat-len)))
                     (vector-set! unsat-list pos last)
                     (vector-set! unsat-pos last pos)
                     (vector-set! unsat-pos ci -1)))))

             (define (init-random!)
               (setq unsat-len 0)
               (for* (v 1 (+ num-vars 1))
                 (vector-set! assign v (< (%sat-rand) 0.5)))
               (for* (ci 0 m)
                 (vector-set! unsat-pos ci -1)
                 (let* ((cl (vector-ref cvecs ci))
                        (clen (vector-length cl))
                        (tc 0))
                   (for* (j 0 clen)
                     (let* ((l (vector-ref cl j))
                            (av (vector-ref assign (abs l))))
                       (when (if (> l 0) av (not av))
                         (setq tc (+ tc 1)))))
                   (vector-set! true-cnt ci tc)
                   (when (= tc 0) (add-unsat! ci)))))

             (define (break-count v)
               (let* ((currently-true (vector-ref assign v))
                      (losing (if currently-true (vector-ref pos-occ v) (vector-ref neg-occ v)))
                      (len (vector-length losing))
                      (brk 0))
                 (for* (i 0 len)
                   (when (= (vector-ref true-cnt (vector-ref losing i)) 1)
                     (setq brk (+ brk 1))))
                 brk))

             (define (flip-var! v)
               (let* ((was-true (vector-ref assign v))
                      (losing  (if was-true (vector-ref pos-occ v) (vector-ref neg-occ v)))
                      (gaining (if was-true (vector-ref neg-occ v) (vector-ref pos-occ v)))
                      (llen (vector-length losing))
                      (glen (vector-length gaining)))
                 (vector-set! assign v (not was-true))
                 (for* (i 0 llen)
                   (let* ((ci (vector-ref losing i))
                          (ntc (- (vector-ref true-cnt ci) 1)))
                     (vector-set! true-cnt ci ntc)
                     (when (= ntc 0) (add-unsat! ci))))
                 (for* (i 0 glen)
                   (let* ((ci (vector-ref gaining i))
                          (ntc (+ (vector-ref true-cnt ci) 1)))
                     (vector-set! true-cnt ci ntc)
                     (when (= ntc 1) (rem-unsat! ci))))))

             ;; Main multi-try SLS loop
             (let try-loop ((t 0))
               (when (and (< t max-tries) (not solved))
                 (init-random!)
                 (let flip-loop ((f 0))
                   (cond
                     ((= unsat-len 0) (setq solved #t))
                     ((>= f max-flips) #f)
                     (else
                      (let* ((ci   (vector-ref unsat-list (%sat-randint unsat-len)))
                             (cl   (vector-ref cvecs ci))
                             (clen (vector-length cl))
                             (pick 0))
                        (if (eq? mode 'probsat)
                            ;; ProbSAT: sample variable proportional to (eps + break)^{-cb}
                            (let ((ws (make-vector clen 0.0))
                                  (wsum 0.0))
                              (for* (j 0 clen)
                                (let* ((v (abs (vector-ref cl j)))
                                       (b (break-count v))
                                       (w (expt (+ eps (* 1.0 b)) (- cb))))
                                  (vector-set! ws j w)
                                  (setq wsum (+ wsum w))))
                              (let ((r (* (%sat-rand) wsum))
                                    (acc 0.0))
                                (let lp ((j 0))
                                  (setq acc (+ acc (vector-ref ws j)))
                                  (if (or (>= acc r) (= j (- clen 1)))
                                      (setq pick (abs (vector-ref cl j)))
                                      (lp (+ j 1))))))
                            ;; WalkSAT: freebie (break=0), else random w.p. noise, else min-break
                            (let ((best-b 1000000000)
                                  (best-vars '())
                                  (zero-vars '()))
                              (for* (j 0 clen)
                                (let* ((v (abs (vector-ref cl j)))
                                       (b (break-count v)))
                                  (when (= b 0) (setq zero-vars (cons v zero-vars)))
                                  (cond
                                    ((< b best-b)
                                     (setq best-b b best-vars (list v)))
                                    ((= b best-b)
                                     (setq best-vars (cons v best-vars))))))
                              (setq pick
                                    (cond
                                      ((pair? zero-vars)
                                       (list-ref zero-vars (%sat-randint (length zero-vars))))
                                      ((< (%sat-rand) noise)
                                       (abs (vector-ref cl (%sat-randint clen))))
                                      (else
                                       (list-ref best-vars (%sat-randint (length best-vars))))))))
                        (flip-var! pick)
                        (flip-loop (+ f 1))))))
                 (try-loop (+ t 1))))

             (if solved
                 (let ((res (make-dict)))
                   (for* (v 1 (+ num-vars 1))
                     (dict-set! res (format "~a" v) (vector-ref assign v)))
                   res)
                 #f))))))))

(define (walksat clauses . opts)
  "Stochastic Local Search (WalkSAT) for satisfiability of CNF `clauses`.
Options: `'max-flips` (50000), `'max-tries` (20), `'noise` (0.5), `'seed`, `'num-vars`."
  (%sls-solve clauses 'walksat (%sat-parse-kw opts)))

(define (probsat clauses . opts)
  "ProbSAT stochastic local search (`P(v) ~ (eps + break(v))^{-cb}`).
Options: `'max-flips` (50000), `'max-tries` (20), `'cb` (2.3), `'eps` (1.0), `'seed`, `'num-vars`."
  (%sls-solve clauses 'probsat (%sat-parse-kw opts)))

;; ==================== PyTorch Vectorized Parallel MaxSAT Search ====================

(define (tensor-maxsat-search clauses . opts)
  "PyTorch tensor-accelerated parallel batched MaxSAT local search / simulated annealing.
Evaluates `batch` candidate truth assignments simultaneously via LibTorch matrix ops!
Options:
  'weights   list of clause weights (default all 1.0)
  'batch     number of parallel replicas (default 64)
  'steps     number of parallel sweep steps (default 200)
  't-start   initial temperature (default 2.0)
  't-end     final temperature (default 0.05)
  'num-vars  variable count
Returns `#dict('model dict 'satisfied-weight w 'total-weight W 'unsat-cost c 'assignment-tensor t)`."
  (let* ((cfg     (%sat-parse-kw opts))
         (batch   (dict-ref cfg 'batch 64))
         (steps   (dict-ref cfg 'steps 200))
         (t-start (* 1.0 (dict-ref cfg 't-start 2.0)))
         (t-end   (* 1.0 (dict-ref cfg 't-end 0.05)))
         (wlist   (dict-ref cfg 'weights #f))
         (nv      (dict-ref cfg 'num-vars 0))
         (m       (length clauses)))
    (for-each (lambda (cl)
                (for-each (lambda (l) (when (> (abs l) nv) (setq nv (abs l)))) cl))
              clauses)
    (let* ((P (tensor-zeros (list m nv) 'dtype 'float64))
           (Q (tensor-zeros (list m nv) 'dtype 'float64))
           (W (if wlist
                  (tensor (map (lambda (x) (* 1.0 x)) wlist) 'dtype 'float64)
                  (tensor-ones (list m) 'dtype 'float64))))
      (let lp ((cs clauses) (i 0))
        (when (pair? cs)
          (for-each (lambda (l)
                      (let ((j (- (abs l) 1)))
                        (if (> l 0) (tensor-set! P i j 1.0) (tensor-set! Q i j 1.0))))
                    (car cs))
          (lp (cdr cs) (+ i 1))))
      (let* ((total-w ((tensor-sum W) 'item))
             (W-col   (tensor-reshape W (list m 1)))
             (X       (tensor-to (> (tensor-rand (list nv batch) 'dtype 'float64) 0.5) 'float64))
             (eval-sat (lambda (Xm)
                         (let* ((cnt (+ (@ P Xm) (@ Q (- 1.0 Xm))))
                                (sat (tensor-to (> cnt 0.5) 'float64)))
                           (tensor-sum (* W-col sat) 0))))
             (cur-sat (eval-sat X))
             (best-x  (tensor-clone X))
             (best-s  (tensor-clone cur-sat)))
        (for* (step 0 steps)
          (let* ((frac (/ (* 1.0 step) (max 1 (- steps 1))))
                 (temp (* t-start (expt (/ t-end t-start) frac)))
                 ;; Flip one random variable per replica in parallel
                 (v-idx (%sat-randint nv))
                 (X-prop (tensor-clone X))
                 (row    (X-prop [v-idx]))
                 (_      (tensor-set-slice! X-prop (list v-idx) (- 1.0 row)))
                 (prop-s (eval-sat X-prop))
                 (delta  (- prop-s cur-sat))
                 (u      (tensor-rand (list batch) 'dtype 'float64))
                 (accept (or-tensor (>= delta 0.0)
                                    (< u (tensor-exp (/ delta (max 1e-9 temp)))))))
            ;; Update accepted replicas
            (let* ((acc-f (tensor-to accept 'float64))
                   (acc-m (tensor-reshape acc-f (list 1 batch))))
              (setq X (+ (* acc-m X-prop) (* (- 1.0 acc-m) X))
                    cur-sat (+ (* acc-f prop-s) (* (- 1.0 acc-f) cur-sat)))
              ;; Track best per replica
              (let* ((imp-f (tensor-to (> cur-sat best-s) 'float64))
                     (imp-m (tensor-reshape imp-f (list 1 batch))))
                (setq best-x (+ (* imp-m X) (* (- 1.0 imp-m) best-x))
                      best-s (+ (* imp-f cur-sat) (* (- 1.0 imp-f) best-s)))))))
        ;; Extract overall best replica
        (let ((best-idx 0)
              (best-val -1e30))
          (for* (b 0 batch)
            (let ((v ((best-s [b]) 'item)))
              (when (> v best-val) (setq best-val v best-idx b))))
          (let ((md (make-dict))
                (xv (tensor-zeros (list nv) 'dtype 'float64)))
            (for* (i 0 nv)
              (let ((val (> ((best-x [i best-idx]) 'item) 0.5)))
                (dict-set! md (format "~a" (+ i 1)) val)
                (tensor-set! xv i (if val 1.0 0.0))))
            (make-dict
              'model md
              'satisfied-weight best-val
              'total-weight total-w
              'unsat-cost (- total-w best-val)
              'assignment-tensor xv)))))))

;; Helper for elementwise logical OR on boolean tensors without assuming builtin name
(define (or-tensor a b)
  (> (+ (tensor-to a 'float64) (tensor-to b 'float64)) 0.5))

;; Helper to assign a single row in a 2D tensor cleanly
(define (tensor-set-slice! mat idxs new-row)
  (let* ((r (car idxs))
         (cols (cadr (mat 'shape))))
    (for* (c 0 cols)
      (tensor-set! mat r c ((new-row [c]) 'item)))))

;; ==================== Core-Guided Weighted Partial MaxSAT (WPM1 / Fu-Malik) ====================

(define (maxsat-solve hard-clauses soft-clauses . opts)
  "Exact Core-Guided Weighted Partial MaxSAT solver (Weighted Fu-Malik / WPM1)
built directly on `CDCLSolver` incremental assumptions & UNSAT core extraction!

Arguments:
  `hard-clauses`: list of integer-literal clauses that MUST be satisfied.
  `soft-clauses`: list of `(weight . clause)` pairs (or plain clauses for weight 1).
Options:
  `'num-vars`      : number of original variables (auto-detected if omitted)
  `'max-iterations`: safety cap on core-guided iterations (default 10000)
Returns:
  - `#f` if `hard-clauses` are UNSAT
  - `#dict('status 'optimal 'cost <min-violated-weight> 'satisfied-weight <w> 'total-weight <W> 'model <dict> 'cores <k>)`"
  (let* ((cfg      (%sat-parse-kw opts))
         (max-iter (dict-ref cfg 'max-iterations 10000))
         (nv       (dict-ref cfg 'num-vars 0))
         ;; Normalize soft clauses to list of (weight . clause-list)
         (norm-soft
           (map (lambda (sc)
                  (if (and (pair? sc) (number? (car sc)) (list? (cdr sc)))
                      (cons (car sc) (cdr sc))
                      (cons 1 sc)))
                soft-clauses)))
    ;; Auto-detect max variable ID
    (for-each (lambda (cl)
                (for-each (lambda (l) (when (> (abs l) nv) (setq nv (abs l)))) cl))
              hard-clauses)
    (for-each (lambda (sc)
                (for-each (lambda (l) (when (> (abs l) nv) (setq nv (abs l)))) (cdr sc)))
              norm-soft)

    (let* ((m      (SatModel (max 32 (+ nv (length norm-soft)))))
           (solver (m 'solver))
           (total-w 0))
      (when (> nv 0) (solver '%ensure-var! nv))
      ;; Add hard clauses
      (for-each (lambda (cl) (solver 'add-clause! cl)) hard-clauses)

      ;; Check hard satisfiability first
      (if (not (solver 'solve))
          #f
          ;; Register soft clauses with assumption literals b_i: (- b_i) v C_i
          (let ((active (make-dict))   ; key(string(b)) -> #(b weight clause)
                (cost 0)
                (cores-found 0)
                (best-mv #f))
            (for-each
              (lambda (sc)
                (let ((w  (car sc))
                      (cl (cdr sc)))
                  (when (> w 0)
                    (setq total-w (+ total-w w))
                    (let ((b (solver 'new-var!)))
                      (solver 'add-clause! (cons (- b) cl))
                      (dict-set! active (format "~a" b) (vector b w cl))))))
              norm-soft)

            ;; Core-guided Fu-Malik / WPM1 loop
            (let lp ((iter 0))
              (if (>= iter max-iter)
                  (error "maxsat-solve: exceeded max-iterations")
                  (let* ((assumps (map (lambda (k) (vector-ref (dict-ref active k) 0))
                                       (dict-keys active)))
                         (mv      (solver 'solve 'assumptions assumps 'return-vector? #t)))
                    (if (vector? mv)
                        ;; Optimal!
                        (setq best-mv mv)
                        ;; Extract UNSAT core & relax
                        (let ((core (solver 'unsat-core)))
                          (if (null? core)
                              (setq best-mv #f)
                              (begin
                                (setq cores-found (+ cores-found 1))
                                ;; Find minimum weight across assumptions in the core
                                (let ((w-min #f))
                                  (for-each
                                    (lambda (b)
                                      (let ((k (format "~a" b)))
                                        (when (dict-has? active k)
                                          (let ((w (vector-ref (dict-ref active k) 1)))
                                            (when (or (not w-min) (< w w-min))
                                              (setq w-min w))))))
                                    core)
                                  (setq cost (+ cost w-min))
                                  ;; Deduplicate core literals that are currently active
                                  (let ((core-entries '())
                                        (seen-k (make-dict)))
                                    (for-each
                                      (lambda (b)
                                        (let ((k (format "~a" b)))
                                          (when (and (dict-has? active k) (not (dict-has? seen-k k)))
                                            (dict-set! seen-k k #t)
                                            (setq core-entries (cons (dict-ref active k) core-entries))
                                            (dict-delete! active k))))
                                      core)
                                    ;; If core has >1 clauses, relax each with fresh r_i and enforce exactly-one(r_1..r_k)
                                    ;; If core has 1 clause, its w-min slice is simply dropped (cannot be satisfied)!
                                    (if (= (length core-entries) 1)
                                        (let* ((e  (car core-entries))
                                               (w  (vector-ref e 1))
                                               (cl (vector-ref e 2)))
                                          (when (> w w-min)
                                            ;; Residual weight remains active
                                            (let ((brem (solver 'new-var!)))
                                              (solver 'add-clause! (cons (- brem) cl))
                                              (dict-set! active (format "~a" brem) (vector brem (- w w-min) cl)))))
                                        (let ((rel-vars '()))
                                          (for-each
                                            (lambda (e)
                                              (let ((w  (vector-ref e 1))
                                                    (cl (vector-ref e 2))
                                                    (r  (solver 'new-var!))
                                                    (bn (solver 'new-var!)))
                                                (setq rel-vars (cons r rel-vars))
                                                ;; Relaxed copy of weight w-min
                                                (let ((rcl (cons r cl)))
                                                  (solver 'add-clause! (cons (- bn) rcl))
                                                  (dict-set! active (format "~a" bn) (vector bn w-min rcl)))
                                                ;; Residual split if w > w-min
                                                (when (> w w-min)
                                                  (let ((brem (solver 'new-var!)))
                                                    (solver 'add-clause! (cons (- brem) cl))
                                                    (dict-set! active (format "~a" brem) (vector brem (- w w-min) cl))))))
                                            core-entries)
                                          ;; Exactly one relaxation variable in this core may be true!
                                          (m 'exactly-one! rel-vars)))
                                    (lp (+ iter 1))))))))))

            (if (not best-mv)
                #f
                (let ((md (make-dict)))
                  (for* (v 1 (+ nv 1))
                    (dict-set! md (format "~a" v) (vector-ref best-mv v)))
                  (make-dict
                    'status 'optimal
                    'cost cost
                    'satisfied-weight (- total-w cost)
                    'total-weight total-w
                    'model md
                    'cores cores-found)))))))))

;; ==================== MaxSATModel (Symbolic OOP Frontend) ====================

(define-class MaxSATModel ()
  "High-level symbolic Weighted Partial MaxSAT modeler.
Supports arbitrary Boolean S-expressions as both hard and weighted soft constraints!

Usage:
  (define m (MaxSATModel))
  (m 'add-hard! '(or a b))
  (m 'add-soft! '(not a) 3)
  (m 'add-soft! '(not b) 1)
  (m 'solve)  ; => #dict('status 'optimal 'cost 1 'model #dict(a -> #f, b -> #t))"
  (fields
    (sat-model #f)
    (soft-items '()))     ; list of (weight . lit)

  (constructor ()
    (setq sat-model  (SatModel)
          soft-items '()))

  (method (var name) (sat-model 'var name))
  (method (lit x)    (sat-model 'lit x))

  (method (add-hard! expr)
    "Add a hard Boolean S-expression formula (must be satisfied)."
    (sat-model 'add-formula! expr)
    self)

  (method (add-hard-clause! lits)
    "Add a hard clause of symbolic or integer literals."
    (sat-model 'add-clause! lits)
    self)

  (method (at-most-k! lits k)  (sat-model 'at-most-k! lits k) self)
  (method (at-least-k! lits k) (sat-model 'at-least-k! lits k) self)
  (method (exactly-k! lits k)  (sat-model 'exactly-k! lits k) self)
  (method (exactly-one! lits)  (sat-model 'exactly-one! lits) self)
  (method (pb-le! ws lits rhs) (sat-model 'pb-le! ws lits rhs) self)

  (method (add-soft! expr . rest)
    "Add a soft Boolean S-expression formula with optional `weight` (default 1)."
    (let ((w (if (pair? rest) (car rest) 1))
          (r (sat-model '%tseitin expr)))
      (cond
        ((eq? r #t) self)
        ((eq? r #f)
         ;; Always violated soft constraint: represent via fresh false literal
         (let ((d (sat-model 'fresh-var!)))
           ((sat-model 'solver) 'add-clause! (list (- d)))
           (setq soft-items (cons (cons w (list d)) soft-items))
           self))
        (else
         (setq soft-items (cons (cons w (list r)) soft-items))
         self))))

  (method (add-soft-clause! lits . rest)
    "Add a soft clause with optional `weight` (default 1)."
    (let ((w  (if (pair? rest) (car rest) 1))
          (ls (map (lambda (x) (sat-model 'lit x)) lits)))
      (setq soft-items (cons (cons w ls) soft-items))
      self))

  (method (solve . opts)
    "Solve the symbolic Weighted Partial MaxSAT instance and decode user variable names."
    (let* ((solver   (sat-model 'solver))
           (hard-cls (solver 'export-clauses)))
      (let ((res (apply maxsat-solve hard-cls (reverse soft-items)
                        'num-vars (solver 'num-vars) opts)))
        (if (not res)
            #f
            (let* ((raw-m (dict-ref res 'model))
                   (dec   (make-dict)))
              (for-each
                (lambda (pair)
                  (let* ((name (car pair))
                         (vid  (cdr pair))
                         (k    (cond ((symbol? name) name)
                                     ((string? name) name)
                                     (else (format "~a" name)))))
                    (dict-set! dec k (dict-ref raw-m (format "~a" vid) #f))))
                (sat-model 'user-vars))
              (dict-set! res 'model dec)
              res))))))
