;; ============================================================================
;; examples/algorithms/sat_demo.scm — CDCL SAT, MaxSAT & Encodings Showcase
;; ============================================================================
;;
;; Run: ./litorch examples/algorithms/sat_demo.scm

(import "sat" as 'sat)

(display "=================================================================\n")
(display "  LiTorch `packages/sat` — CDCL SAT, MaxSAT & Encodings Showcase\n")
(display "=================================================================\n\n")

;; 1. Propositional Theorem Proving & Tseitin Compilation
(display "[1] Propositional Theorem Proving (Tseitin + CDCL):\n")
(display (format "  Peirce's Law  ((p=>q)=>p)=>p valid?  ~a\n"
                 (sat.tautology? '(=> (=> (=> p q) p) p))))
(display (format "  Contrapositive (p=>q)<=>(~q=>~p)?    ~a\n"
                 (sat.tautology? '(<=> (=> p q) (=> (not q) (not p))))))
(display (format "  Modus Tollens {p=>q, ~q} |= ~p?      ~a\n\n"
                 (sat.entails? '((=> p q) (not q)) '(not p))))

;; 2. Pigeonhole Principle UNSAT Stress Test (CDCL Learning vs Resolution)
(display "[2] Pigeonhole Principle UNSAT Benchmark PHP(6, 5):\n")
(let* ((php (sat.pigeonhole-cnf 6 5))
       (s   (sat.CDCLSolver)))
  (s 'add-clauses! (dict-ref php 'clauses))
  (let ((res (s 'solve))
        (st  (s 'stats)))
    (display (format "  Result: ~a (expected UNSAT/#f)\n" (if res "SAT" "UNSAT")))
    (display (format "  Stats : ~a conflicts, ~a decisions, ~a propagations, ~a learned clauses, ~a restarts\n\n"
                     (dict-ref st 'conflicts)
                     (dict-ref st 'decisions)
                     (dict-ref st 'propagations)
                     (dict-ref st 'learned-clauses)
                     (dict-ref st 'restarts)))))

;; 3. Arto Inkala's "World's Hardest Sudoku" (2012)
(display "[3] Solving Arto Inkala's World's Hardest Sudoku via CDCL + Sinz Cardinality:\n")
(let* ((hard-sudoku
         '((8 0 0 0 0 0 0 0 0)
           (0 0 3 6 0 0 0 0 0)
           (0 7 0 0 9 0 2 0 0)
           (0 5 0 0 0 7 0 0 0)
           (0 0 0 0 4 5 7 0 0)
           (0 0 0 1 0 0 0 3 0)
           (0 0 1 0 0 0 0 6 8)
           (0 0 8 5 0 0 0 1 0)
           (0 9 0 0 0 0 4 0 0)))
       (sol (sat.solve-sudoku hard-sudoku)))
  (for-each (lambda (row) (display (format "  ~a\n" row))) sol)
  (display "\n"))

;; 4. 16-Queens via Sinz Sequential Counter Cardinality
(display "[4] 16-Queens Solution (column per row):\n")
(display (format "  ~a\n\n" (sat.solve-n-queens 16)))

;; 5. Core-Guided Weighted Partial MaxSAT (Feature Configuration Optimization)
(display "[5] Core-Guided Weighted Partial MaxSAT (Software Package Dependency Optimizer):\n")
(let ((mx (sat.MaxSATModel)))
  ;; Hard requirements: need either GPU or CPU backend; GPU requires CUDA; CUDA conflicts with LegacyOS
  (mx 'add-hard! '(or gpu cpu))
  (mx 'add-hard! '(=> gpu cuda))
  (mx 'add-hard! '(=> cuda (not legacy-os)))
  ;; Weighted user preferences (soft constraints)
  (mx 'add-soft! 'gpu       10)  ; strongly prefer GPU
  (mx 'add-soft! 'legacy-os  6)  ; moderately prefer LegacyOS
  (mx 'add-soft! '(not cpu)  3)  ; slight preference to avoid CPU fallback
  (let ((sol (mx 'solve)))
    (display (format "  Optimal violated weight = ~a / ~a (cores extracted: ~a)\n"
                     (dict-ref sol 'cost) (dict-ref sol 'total-weight) (dict-ref sol 'cores)))
    (display (format "  Assignment: ~a\n\n" (dict-ref sol 'model)))))

;; 6. Comparing CDCL, WalkSAT, ProbSAT & PyTorch Parallel MaxSAT on Random 3-SAT
(display "[6] Random 3-SAT (40 vars, 130 clauses): CDCL vs WalkSAT vs ProbSAT vs PyTorch Batch:\n")
(let* ((inst (sat.random-ksat-cnf 40 130 'k 3 'seed 2026))
       (cls  (dict-ref inst 'clauses))
       (m-cdcl (sat.sat-solve cls 'num-vars 40))
       (m-ws   (sat.walksat cls 'num-vars 40 'seed 7))
       (m-ps   (sat.probsat cls 'num-vars 40 'seed 7))
       (m-pt   (sat.tensor-maxsat-search cls 'num-vars 40 'batch 64 'steps 200)))
  (display (format "  CDCL            : verified=~a\n" (and (dict? m-cdcl) (sat.sat-verify cls m-cdcl))))
  (display (format "  WalkSAT         : verified=~a\n" (and (dict? m-ws)   (sat.sat-verify cls m-ws))))
  (display (format "  ProbSAT         : verified=~a\n" (and (dict? m-ps)   (sat.sat-verify cls m-ps))))
  (display (format "  PyTorch Parallel: satisfied ~a / ~a clauses\n"
                   (dict-ref m-pt 'satisfied-weight) (dict-ref m-pt 'total-weight))))
