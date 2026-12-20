;; ============================================================================
;; packages/sat/encodings.scm — Classic SAT Benchmarks & Problem Encodings
;; ============================================================================

;; ==================== Pigeonhole Principle (Classic UNSAT Benchmark) ====================

(define (pigeonhole-cnf pigeons holes)
  "Generate CNF clauses for the Pigeonhole Principle: placing `pigeons` into `holes`.
UNSAT whenever `pigeons > holes`. Returns `#dict('num-vars N 'clauses cls)`."
  (define (v p h) (+ (* p holes) h 1))
  (let ((cls '()))
    ;; Every pigeon must be in at least one hole
    (for* (p 0 pigeons)
      (let ((cl '()))
        (for* (h 0 holes) (setq cl (cons (v p h) cl)))
        (setq cls (cons (reverse cl) cls))))
    ;; No two pigeons share a hole
    (for* (h 0 holes)
      (for* (p1 0 pigeons)
        (for* (p2 (+ p1 1) pigeons)
          (setq cls (cons (list (- (v p1 h)) (- (v p2 h))) cls)))))
    (make-dict 'num-vars (* pigeons holes) 'clauses (reverse cls))))

;; ==================== Random k-SAT Generator ====================

(define (random-ksat-cnf num-vars num-clauses . opts)
  "Generate a uniform random `k`-SAT CNF instance (default `k = 3`, optional `'seed`).
Phase transition for 3-SAT occurs near `num-clauses / num-vars ~= 4.26`.
Returns `#dict('num-vars N 'num-clauses M 'k k 'clauses cls)`."
  (let* ((cfg  (%sat-parse-kw opts))
         (k    (dict-ref cfg 'k 3))
         (seed (dict-ref cfg 'seed #f)))
    (when seed (sat-seed! seed))
    (let ((cls '()))
      (for* (_ 0 num-clauses)
        ;; Sample k distinct variables
        (let ((picked '())
              (used   (make-dict)))
          (let lp ((cnt 0))
            (when (< cnt (min k num-vars))
              (let* ((v (+ 1 (%sat-randint num-vars)))
                     (key (format "~a" v)))
                (if (dict-has? used key)
                    (lp cnt)
                    (begin
                      (dict-set! used key #t)
                      (let ((lit (if (< (%sat-rand) 0.5) v (- v))))
                        (setq picked (cons lit picked)))
                      (lp (+ cnt 1)))))))
          (setq cls (cons picked cls))))
      (make-dict 'num-vars num-vars 'num-clauses num-clauses 'k k 'clauses (reverse cls)))))

;; ==================== N-Queens via CDCL + Sinz Cardinality ====================

(define (solve-n-queens n)
  "Solve the `n`-Queens problem via CDCL SAT.
Returns a list of `n` 0-indexed column positions (one per row), or `#f` if unsolvable (n=2,3)."
  (let ((m (SatModel (* n n))))
    (m 'reserve-vars! (* n n))
    (define (q r c) (+ (* r n) c 1))
    ;; Exactly one queen per row & per column
    (for* (r 0 n)
      (let ((row-lits '()) (col-lits '()))
        (for* (c 0 n)
          (setq row-lits (cons (q r c) row-lits)
                col-lits (cons (q c r) col-lits)))
        (m 'exactly-one! row-lits)
        (m 'exactly-one! col-lits)))
    ;; At most one queen per main diagonal (r - c = d)
    (for* (d (- 1 n) n)
      (let ((diag '()))
        (for* (r 0 n)
          (let ((c (- r d)))
            (when (and (>= c 0) (< c n))
              (setq diag (cons (q r c) diag)))))
        (when (> (length diag) 1) (m 'at-most-one! diag))))
    ;; At most one queen per anti-diagonal (r + c = s)
    (for* (s 0 (- (* 2 n) 1))
      (let ((diag '()))
        (for* (r 0 n)
          (let ((c (- s r)))
            (when (and (>= c 0) (< c n))
              (setq diag (cons (q r c) diag)))))
        (when (> (length diag) 1) (m 'at-most-one! diag))))
    (let ((mv ((m 'solver) 'solve 'return-vector? #t)))
      (if (not (vector? mv))
          #f
          (let ((cols '()))
            (for* (r 0 n)
              (let lp ((c 0))
                (if (vector-ref mv (q r c))
                    (setq cols (cons c cols))
                    (lp (+ c 1)))))
            (reverse cols))))))

;; ==================== Sudoku Solver (4x4, 9x9, 16x16) ====================

(define (solve-sudoku grid)
  "Solve a Sudoku puzzle (`grid` is a list-of-lists or vector-of-vectors of size `N x N`,
where `N = B^2` e.g. 9x9, and `0` represents an empty cell).
Returns the solved `N x N` list-of-lists, or `#f` if unsolvable."
  (let* ((rows (if (vector? grid)
                   (map (lambda (r) (if (vector? r) r (list->vector r))) (vector->list grid))
                   (map (lambda (r) (if (vector? r) r (list->vector r))) grid)))
         (gvec (list->vector rows))
         (N    (vector-length gvec))
         (B    (inexact->exact (round (sqrt N))))
         (m    (SatModel (* N N N))))
    (when (not (= (* B B) N))
      (error "solve-sudoku: grid dimension must be a perfect square (e.g. 4 or 9)"))
    (m 'reserve-vars! (* N N N))
    ;; Variable ID: cell(r, c) has digit d in 1..N -> 1 + (r*N + c)*N + (d - 1)
    (define (v r c d) (+ 1 (* (+ (* r N) c) N) (- d 1)))
    ;; 1. Every cell has exactly one digit
    (for* (r 0 N)
      (for* (c 0 N)
        (let ((lits '()))
          (for* (d 1 (+ N 1)) (setq lits (cons (v r c d) lits)))
          (m 'exactly-one! lits))))
    ;; 2. Every digit appears exactly once in every row and every column
    (for* (d 1 (+ N 1))
      (for* (i 0 N)
        (let ((rlits '()) (clits '()))
          (for* (j 0 N)
            (setq rlits (cons (v i j d) rlits)
                  clits (cons (v j i d) clits)))
          (m 'exactly-one! rlits)
          (m 'exactly-one! clits))))
    ;; 3. Every digit appears exactly once in every B x B box
    (for* (br 0 B)
      (for* (bc 0 B)
        (for* (d 1 (+ N 1))
          (let ((blits '()))
            (for* (dr 0 B)
              (for* (dc 0 B)
                (setq blits (cons (v (+ (* br B) dr) (+ (* bc B) dc) d) blits))))
            (m 'exactly-one! blits)))))
    ;; 4. Unit clues
    (for* (r 0 N)
      (let ((row (vector-ref gvec r)))
        (for* (c 0 N)
          (let ((val (vector-ref row c)))
            (when (> val 0)
              ((m 'solver) 'add-clause! (list (v r c val))))))))
    (let ((mv ((m 'solver) 'solve 'return-vector? #t)))
      (if (not (vector? mv))
          #f
          (let ((out '()))
            (for* (r 0 N)
              (let ((row-out '()))
                (for* (c 0 N)
                  (let lp ((d 1))
                    (if (vector-ref mv (v r c d))
                        (setq row-out (cons d row-out))
                        (lp (+ d 1)))))
                (setq out (cons (reverse row-out) out))))
            (reverse out))))))

;; ==================== Graph k-Coloring via SAT ====================

(define (solve-graph-coloring num-nodes edges k)
  "Check if the graph on `0..num-nodes-1` with undirected `edges` (`((u v) ...)`) is `k`-colorable.
Returns a list of `num-nodes` color indices `0..k-1`, or `#f` if not `k`-colorable."
  (if (<= k 0)
      (if (= num-nodes 0) '() #f)
      (let ((m (SatModel (* num-nodes k))))
        (m 'reserve-vars! (* num-nodes k))
        (define (vc u c) (+ (* u k) c 1))
        ;; Every node gets at least one color (and at most one)
        (for* (u 0 num-nodes)
          (let ((lits '()))
            (for* (c 0 k) (setq lits (cons (vc u c) lits)))
            (m 'exactly-one! lits)))
        ;; Adjacent nodes cannot share a color
        (for-each
          (lambda (e)
            (let ((u (car e)) (v (cadr e)))
              (when (= u v) ((m 'solver) 'add-clause! '()))
              (for* (c 0 k)
                ((m 'solver) 'add-clause! (list (- (vc u c)) (- (vc v c)))))))
          edges)
        (let ((mv ((m 'solver) 'solve 'return-vector? #t)))
          (if (not (vector? mv))
              #f
              (let ((colors '()))
                (for* (u 0 num-nodes)
                  (let lp ((c 0))
                    (if (vector-ref mv (vc u c))
                        (setq colors (cons c colors))
                        (lp (+ c 1)))))
                (reverse colors)))))))

;; ==================== Latin Square Solver ====================

(define (solve-latin-square n . opts)
  "Solve an `n x n` Latin Square with optional `'fixed '((r c val) ...)` (0-indexed r,c; 1..n val).
Returns an `n x n` list-of-lists of integers `1..n`, or `#f`."
  (let* ((cfg   (%sat-parse-kw opts))
         (fixed (dict-ref cfg 'fixed '()))
         (m     (SatModel (* n n n))))
    (m 'reserve-vars! (* n n n))
    (define (v r c d) (+ 1 (* (+ (* r n) c) n) (- d 1)))
    (for* (r 0 n)
      (for* (c 0 n)
        (let ((lits '()))
          (for* (d 1 (+ n 1)) (setq lits (cons (v r c d) lits)))
          (m 'exactly-one! lits))))
    (for* (d 1 (+ n 1))
      (for* (i 0 n)
        (let ((rl '()) (cl '()))
          (for* (j 0 n)
            (setq rl (cons (v i j d) rl)
                  cl (cons (v j i d) cl)))
          (m 'exactly-one! rl)
          (m 'exactly-one! cl))))
    (for-each (lambda (fx)
                ((m 'solver) 'add-clause! (list (v (car fx) (cadr fx) (caddr fx)))))
              fixed)
    (let ((mv ((m 'solver) 'solve 'return-vector? #t)))
      (if (not (vector? mv))
          #f
          (let ((out '()))
            (for* (r 0 n)
              (let ((row '()))
                (for* (c 0 n)
                  (let lp ((d 1))
                    (if (vector-ref mv (v r c d))
                        (setq row (cons d row))
                        (lp (+ d 1)))))
                (setq out (cons (reverse row) out))))
            (reverse out))))))
