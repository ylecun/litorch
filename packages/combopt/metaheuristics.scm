;; ============================================================================
;; packages/combopt/metaheuristics.scm — General Combinatorial Metaheuristics
;; ============================================================================
;;
;; Pluggable black-box discrete optimizers working over ANY user representation
;; (bit vectors, permutations, integer vectors, partitions, or custom objects):
;;   - `simulated-annealing`      : exponential/linear/log cooling + adaptive reheating
;;   - `tabu-search`              : move-keyed tabu memory + aspiration criterion
;;   - `genetic-algorithm`        : `'binary`, `'permutation` (Order Crossover OX + inversion),
;;                                  or `'custom` operators, tournament selection & elitism
;;   - `large-neighborhood-search`: destroy-and-repair ALNS/LNS with SA acceptance
;;   - `multi-start-local-search` : first/best-improvement hill climbing with random restarts

;; ==================== 1. General Simulated Annealing ====================

(define (simulated-annealing init-state energy-fn neighbor-fn . opts)
  "General-purpose Simulated Annealing minimizing `energy-fn(state)` via `neighbor-fn(state)`.
Options:
  `'steps`    : total iterations (default 5000)
  `'t-start`  : initial temperature (default 10.0)
  `'t-end`    : final temperature (default 1e-3)
  `'schedule` : `'exponential` (default), `'linear`, or `'logarithmic`
  `'reheat`   : reheat to `0.5 * t-start` if stagnant for this many steps (default `#f`)
  `'seed`     : PRNG seed
  `'history?` : record best energy trace (default `#f`)
Returns `#dict('state best 'energy best-e 'final-state cur 'final-energy cur-e 'accepted k 'history ...)`."
  (let* ((cfg      (%co-parse-kw opts))
         (steps    (dict-ref cfg 'steps 5000))
         (t-start  (* 1.0 (dict-ref cfg 't-start 10.0)))
         (t-end    (* 1.0 (dict-ref cfg 't-end 1e-3)))
         (sched    (dict-ref cfg 'schedule 'exponential))
         (reheat   (dict-ref cfg 'reheat #f))
         (seed     (dict-ref cfg 'seed #f))
         (hist?    (dict-ref cfg 'history? #f)))
    (when seed (combopt-seed! seed))
    (let ((cur      init-state)
          (cur-e    (* 1.0 (energy-fn init-state)))
          (best     init-state)
          (best-e   0.0)
          (accepted 0)
          (stagnant 0)
          (t-scale  1.0)
          (hist     '()))
      (setq best-e cur-e)
      (for* (it 0 steps)
        (let* ((frac (/ (* 1.0 it) (max 1 (- steps 1))))
               (base-t (cond
                         ((eq? sched 'linear)
                          (+ t-end (* (- t-start t-end) (- 1.0 frac))))
                         ((eq? sched 'logarithmic)
                          (/ t-start (log (+ 2.718281828 it))))
                         (else
                          (* t-start (expt (/ (max 1e-12 t-end) (max 1e-12 t-start)) frac)))))
               (temp   (max 1e-12 (* t-scale base-t)))
               (cand   (neighbor-fn cur))
               (cand-e (* 1.0 (energy-fn cand)))
               (dE     (- cand-e cur-e)))
          (if (or (<= dE 0.0) (< (%co-rand) (exp (max -50.0 (/ (- dE) temp)))))
              (begin
                (setq cur cand cur-e cand-e accepted (+ accepted 1))
                (if (< cur-e best-e)
                    (setq best cur best-e cur-e stagnant 0)
                    (setq stagnant (+ stagnant 1))))
              (setq stagnant (+ stagnant 1)))
          (when (and reheat (>= stagnant reheat))
            (setq t-scale (min 4.0 (* t-scale 1.5)) stagnant 0))
          (when (and hist? (= (modulo it (max 1 (quotient steps 100))) 0))
            (setq hist (cons best-e hist)))))
      (make-dict
        'state best
        'energy best-e
        'final-state cur
        'final-energy cur-e
        'accepted accepted
        'history (reverse hist)))))

;; ==================== 2. General Tabu Search ====================

(define (tabu-search init-state energy-fn neighbors-fn . opts)
  "General Tabu Search minimizing `energy-fn(state)`.
`neighbors-fn(state)` must return a list of `(move-key . next-state)` pairs (where `move-key`
is a symbol, string, or value convertible via `format` for the tabu table).
Options:
  `'max-iters` : iterations (default 500)
  `'tenure`    : tabu tenure in iterations (default 15)
  `'seed`      : PRNG seed
Returns `#dict('state best 'energy best-e 'iters k)`."
  (let* ((cfg       (%co-parse-kw opts))
         (max-iters (dict-ref cfg 'max-iters 500))
         (tenure    (dict-ref cfg 'tenure 15))
         (seed      (dict-ref cfg 'seed #f)))
    (when seed (combopt-seed! seed))
    (let ((cur    init-state)
          (cur-e  (* 1.0 (energy-fn init-state)))
          (best   init-state)
          (best-e 0.0)
          (tabu   (make-dict))
          (done   #f)
          (used   0))
      (setq best-e cur-e)
      (for* (it 1 (+ max-iters 1))
        (unless done
          (setq used it)
          (let ((cands  (neighbors-fn cur))
                (bk     #f)
                (bst    #f)
                (be     1e300))
            (for-each
              (lambda (pair)
                (let* ((mkey  (format "~a" (car pair)))
                       (ns    (cdr pair))
                       (ne    (* 1.0 (energy-fn ns)))
                       (exp-t (dict-ref tabu mkey 0))
                       (is-t  (> exp-t it))
                       (aspir (< ne (- best-e 1e-9))))
                  (when (and (or (not is-t) aspir) (< ne be))
                    (setq be ne bk mkey bst ns))))
              cands)
            (if (not bst)
                (setq done #t)
                (begin
                  (setq cur bst cur-e be)
                  (dict-set! tabu bk (+ it tenure))
                  (when (< cur-e best-e)
                    (setq best cur best-e cur-e)))))))
      (make-dict 'state best 'energy best-e 'iters used))))

;; ==================== 3. General Genetic Algorithm (Binary, Permutation, Custom) ====================

(define (%ga-ox-crossover p1 p2)
  "Order Crossover (OX) for permutation vectors of equal length."
  (let* ((n  (vector-length p1))
         (a  (%co-randint n))
         (b  (%co-randint n))
         (lo (min a b))
         (hi (max a b))
         (ch (make-vector n -1))
         (used (make-vector n #f)))
    (for* (i lo (+ hi 1))
      (let ((v (vector-ref p1 i)))
        (vector-set! ch i v)
        (when (and (integer? v) (>= v 0) (< v n)) (vector-set! used v #t))))
    (let ((pos (modulo (+ hi 1) n)))
      (for* (k 0 n)
        (let* ((idx (modulo (+ hi 1 k) n))
               (v   (vector-ref p2 idx)))
          (unless (and (integer? v) (>= v 0) (< v n) (vector-ref used v))
            (vector-set! ch pos v)
            (setq pos (modulo (+ pos 1) n))))))
    ch))

(define (%ga-perm-mutate v mut-rate)
  (let ((c (%co-vec-copy v))
        (n (vector-length v)))
    (when (and (> n 1) (< (%co-rand) mut-rate))
      (let* ((i (%co-randint n))
             (j (%co-randint n))
             (lo (min i j))
             (hi (max i j)))
        (if (< (%co-rand) 0.5)
            ;; 2-opt inversion mutation
            (let lp ((a lo) (b hi))
              (when (< a b)
                (let ((t (vector-ref c a)))
                  (vector-set! c a (vector-ref c b))
                  (vector-set! c b t))
                (lp (+ a 1) (- b 1))))
            ;; Swap mutation
            (let ((t (vector-ref c lo)))
              (vector-set! c lo (vector-ref c hi))
              (vector-set! c hi t)))))
    c))

(define (%ga-bin-crossover p1 p2)
  (let* ((n  (vector-length p1))
         (ch (make-vector n 0)))
    (for* (i 0 n)
      (vector-set! ch i (if (< (%co-rand) 0.5) (vector-ref p1 i) (vector-ref p2 i))))
    ch))

(define (%ga-bin-mutate v mut-rate)
  (let* ((n (vector-length v))
         (c (%co-vec-copy v))
         (p (/ mut-rate (max 1 n))))
    (for* (i 0 n)
      (when (< (%co-rand) p)
        (vector-set! c i (- 1 (vector-ref c i)))))
    c))

(define (genetic-algorithm energy-fn . opts)
  "General Genetic Algorithm minimizing `energy-fn(ind)`.
Built-in representations via `'mode`:
  - `'binary`      : bit vectors of length `'dim` (uniform crossover + bit-flip mutation)
  - `'permutation` : permutations of `0..dim-1` (Order Crossover OX + swap/inversion mutation)
  - `'custom`      : supply `'init-fn`, `'crossover-fn`, and `'mutate-fn`
Options:
  `'mode`          : `'binary` (default), `'permutation`, or `'custom`
  `'dim`           : genome length (required for `'binary`/`'permutation`)
  `'pop-size`      : population size (default 60)
  `'generations`   : number of generations (default 150)
  `'elitism`       : top elites preserved each generation (default 2)
  `'tournament-k`  : tournament selection size (default 3)
  `'crossover-rate`: probability of crossover (default 0.85)
  `'mutation-rate` : mutation rate (default 0.25 for perm, 1.0 expected bits for binary)
  `'seed`          : PRNG seed
Returns `#dict('state best 'energy best-e 'history ...)`."
  (let* ((cfg    (%co-parse-kw opts))
         (mode   (dict-ref cfg 'mode 'binary))
         (dim    (dict-ref cfg 'dim 0))
         (pop-n  (dict-ref cfg 'pop-size 60))
         (gens   (dict-ref cfg 'generations 150))
         (elite  (min pop-n (dict-ref cfg 'elitism 2)))
         (tk     (dict-ref cfg 'tournament-k 3))
         (cx-r   (* 1.0 (dict-ref cfg 'crossover-rate 0.85)))
         (mut-r  (* 1.0 (dict-ref cfg 'mutation-rate (if (eq? mode 'binary) 1.0 0.25))))
         (seed   (dict-ref cfg 'seed #f))
         (init-fn (dict-ref cfg 'init-fn
                    (cond
                      ((eq? mode 'permutation)
                       (lambda ()
                         (let ((v (make-vector dim 0)))
                           (for* (i 0 dim) (vector-set! v i i))
                           (let lp ((i (- dim 1)))
                             (when (> i 0)
                               (let* ((j (%co-randint (+ i 1)))
                                      (t (vector-ref v i)))
                                 (vector-set! v i (vector-ref v j))
                                 (vector-set! v j t))
                               (lp (- i 1))))
                           v)))
                      (else
                       (lambda ()
                         (let ((v (make-vector dim 0)))
                           (for* (i 0 dim) (vector-set! v i (if (< (%co-rand) 0.5) 1 0)))
                           v))))))
         (cx-fn  (dict-ref cfg 'crossover-fn
                   (if (eq? mode 'permutation) %ga-ox-crossover %ga-bin-crossover)))
         (mut-fn (dict-ref cfg 'mutate-fn
                   (if (eq? mode 'permutation)
                       (lambda (v) (%ga-perm-mutate v mut-r))
                       (lambda (v) (%ga-bin-mutate v mut-r))))))
    (when seed (combopt-seed! seed))
    (let ((pop  (make-vector pop-n #f))
          (fits (make-vector pop-n 0.0))
          (best-s #f)
          (best-e 1e300)
          (hist '()))
      ;; Initial population
      (for* (i 0 pop-n)
        (let* ((ind (init-fn))
               (e   (* 1.0 (energy-fn ind))))
          (vector-set! pop i ind)
          (vector-set! fits i e)
          (when (< e best-e) (setq best-e e best-s ind))))

      (define (select-parent)
        (let ((bi (%co-randint pop-n)))
          (for* (_ 1 tk)
            (let ((ci (%co-randint pop-n)))
              (when (< (vector-ref fits ci) (vector-ref fits bi))
                (setq bi ci))))
          (vector-ref pop bi)))

      (for* (g 0 gens)
        ;; Sort indices by fitness for elitism
        (let* ((idxs  (%co-sort-by (iota pop-n) (lambda (i) (vector-ref fits i))))
               (npop  (make-vector pop-n #f))
               (nfits (make-vector pop-n 0.0)))
          ;; Preserve elites
          (let lp ((xs idxs) (k 0))
            (when (and (< k elite) (pair? xs))
              (let ((ei (car xs)))
                (vector-set! npop k (vector-ref pop ei))
                (vector-set! nfits k (vector-ref fits ei)))
              (lp (cdr xs) (+ k 1))))
          ;; Fill remainder via tournament + crossover + mutation
          (for* (k elite pop-n)
            (let* ((p1    (select-parent))
                   (child (if (< (%co-rand) cx-r) (cx-fn p1 (select-parent)) p1))
                   (mch   (mut-fn child))
                   (e     (* 1.0 (energy-fn mch))))
              (vector-set! npop k mch)
              (vector-set! nfits k e)
              (when (< e best-e) (setq best-e e best-s mch))))
          (setq pop npop fits nfits hist (cons best-e hist))))
      (make-dict 'state best-s 'energy best-e 'history (reverse hist)))))

;; ==================== 4. Large Neighborhood Search (LNS) ====================

(define (large-neighborhood-search init-state energy-fn destroy-fn repair-fn . opts)
  "Large Neighborhood Search (LNS) minimizing `energy-fn(state)` by iteratively calling
`partial = destroy-fn(state)` and `cand = repair-fn(partial)` with Simulated Annealing acceptance.
Options: `'iters` (300), `'t-start` (5.0), `'t-end` (0.01), `'seed`."
  (let* ((cfg     (%co-parse-kw opts))
         (iters   (dict-ref cfg 'iters 300))
         (t-start (* 1.0 (dict-ref cfg 't-start 5.0)))
         (t-end   (* 1.0 (dict-ref cfg 't-end 0.01)))
         (seed    (dict-ref cfg 'seed #f)))
    (when seed (combopt-seed! seed))
    (let ((cur    init-state)
          (cur-e  (* 1.0 (energy-fn init-state)))
          (best   init-state)
          (best-e 0.0))
      (setq best-e cur-e)
      (for* (it 0 iters)
        (let* ((frac   (/ (* 1.0 it) (max 1 (- iters 1))))
               (temp   (* t-start (expt (/ (max 1e-12 t-end) (max 1e-12 t-start)) frac)))
               (cand   (repair-fn (destroy-fn cur)))
               (cand-e (* 1.0 (energy-fn cand)))
               (dE     (- cand-e cur-e)))
          (when (or (<= dE 0.0) (< (%co-rand) (exp (max -50.0 (/ (- dE) (max 1e-12 temp))))))
            (setq cur cand cur-e cand-e)
            (when (< cur-e best-e) (setq best cur best-e cur-e)))))
      (make-dict 'state best 'energy best-e))))

;; ==================== 5. Multi-Start Local Search ====================

(define (multi-start-local-search init-fn energy-fn neighbors-fn . opts)
  "Multi-start hill-climbing / local search minimizing `energy-fn(state)`.
`neighbors-fn(state)` returns a list of neighbor states.
Options: `'restarts` (20), `'max-steps` (200), `'strategy` (`'best` [default] or `'first`), `'seed`."
  (let* ((cfg       (%co-parse-kw opts))
         (restarts  (dict-ref cfg 'restarts 20))
         (max-steps (dict-ref cfg 'max-steps 200))
         (strategy  (dict-ref cfg 'strategy 'best))
         (seed      (dict-ref cfg 'seed #f)))
    (when seed (combopt-seed! seed))
    (let ((gbest   #f)
          (gbest-e 1e300))
      (for* (_ 0 restarts)
        (let ((cur   (init-fn))
              (cur-e 0.0)
              (imp   #t)
              (step  0))
          (setq cur-e (* 1.0 (energy-fn cur)))
          (while (and imp (< step max-steps))
            (setq imp #f step (+ step 1))
            (let ((nbs (neighbors-fn cur))
                  (bs  cur)
                  (be  cur-e))
              (let lp ((xs nbs))
                (when (pair? xs)
                  (let* ((ns (car xs))
                         (ne (* 1.0 (energy-fn ns))))
                    (when (< ne (- be 1e-12))
                      (setq be ne bs ns imp #t))
                    (unless (and imp (eq? strategy 'first))
                      (lp (cdr xs))))))
              (when imp (setq cur bs cur-e be))))
          (when (< cur-e gbest-e) (setq gbest cur gbest-e cur-e))))
      (make-dict 'state gbest 'energy gbest-e))))
