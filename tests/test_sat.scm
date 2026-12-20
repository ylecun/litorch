;; ============================================================================
;; tests/test_sat.scm — Automated Test Suite for `packages/sat`
;; ============================================================================

(import "sat" as 'sat)

(define *tests-passed* 0)
(define *tests-failed* 0)

(define (assert-true msg cond)
  (if cond
      (setq *tests-passed* (+ *tests-passed* 1))
      (begin
        (setq *tests-failed* (+ *tests-failed* 1))
        (display (format "  FAIL: ~a\n" msg)))))

(define (assert-eq msg expected actual)
  (assert-true (format "~a (expected ~a, got ~a)" msg expected actual)
               (equal? expected actual)))

(display "=== Testing packages/sat (CDCL SAT, MaxSAT & Encodings) ===\n")

;; ---- 1. Core CDCL SAT, Tautologies, Empty Clauses & Pigeonhole UNSAT ----
(display "[1/8] Core CDCL SAT solver, unit propagation, restarts & Pigeonhole UNSAT...\n")
(let* ((cls '((1 2) (-1 3) (-2 3) (-3 4)))
       (m   (sat.sat-solve cls)))
  (assert-true "Simple Horn CNF is SAT" (dict? m))
  (assert-true "Model satisfies all clauses" (sat.sat-verify cls m))
  (assert-eq   "Forced var 3 = #t" #t (dict-ref m "3"))
  (assert-eq   "Forced var 4 = #t" #t (dict-ref m "4")))

(assert-eq "Contradictory CNF is UNSAT" #f (sat.sat-solve '((1 2) (-1 3) (-2 3) (-3))))
(assert-eq "Empty clause is UNSAT" #f (sat.sat-solve '(())))
(assert-true "Tautology-only CNF is SAT" (dict? (sat.sat-solve '((1 -1) (2 -2)))))

;; Pigeonhole principle PHP(5,4) and PHP(6,5) must be UNSAT; PHP(4,4) must be SAT!
(let* ((php44 (sat.pigeonhole-cnf 4 4))
       (m44   (sat.sat-solve (dict-ref php44 'clauses) 'num-vars (dict-ref php44 'num-vars)))
       (php54 (sat.pigeonhole-cnf 5 4))
       (php65 (sat.pigeonhole-cnf 6 5))
       (s65   (sat.CDCLSolver)))
  (assert-true "PHP(4,4) is SAT" (dict? m44))
  (assert-true "PHP(4,4) verified" (sat.sat-verify (dict-ref php44 'clauses) m44))
  (assert-eq   "PHP(5,4) is UNSAT" #f (sat.sat-solve (dict-ref php54 'clauses)))
  (s65 'add-clauses! (dict-ref php65 'clauses))
  (assert-eq   "PHP(6,5) is UNSAT" #f (s65 'solve))
  (assert-true "CDCL learned clauses > 0 on PHP(6,5)" (> (dict-ref (s65 'stats) 'learned-clauses) 0)))

;; Random 3-SAT satisfiable & unsatisfiable checks
(let* ((inst (sat.random-ksat-cnf 35 120 'k 3 'seed 42))
       (cls  (dict-ref inst 'clauses))
       (m    (sat.sat-solve cls 'num-vars 35)))
  (assert-true "Random 3-SAT (35 vars, 120 cls) SAT" (dict? m))
  (assert-true "Random 3-SAT model verified" (sat.sat-verify cls m)))

;; ---- 2. Incremental Solving: Assumptions, UNSAT Cores, push!/pop! & AllSAT ----
(display "[2/8] Incremental solving: assumptions, UNSAT cores, push!/pop! & AllSAT...\n")
(let ((s (sat.CDCLSolver)))
  ;; Base: (1 => 2), (2 => 3), (4 v 5)
  (s 'add-clause! '(-1 2))
  (s 'add-clause! '(-2 3))
  (s 'add-clause! '(4 5))
  (assert-true "Base SAT" (dict? (s 'solve)))
  ;; Assume 1 and -3 -> UNSAT with core subset of {1, -3}!
  (assert-eq "Assume (1 -3) -> UNSAT" #f (s 'solve 'assumptions '(1 -3 4)))
  (let ((core (s 'unsat-core)))
    (assert-true "UNSAT core non-empty" (pair? core))
    (assert-true "UNSAT core excludes irrelevant assumption 4" (not (memq 4 core)))
    (assert-true "UNSAT core contains 1 or -3" (or (memq 1 core) (memq -3 core))))
  ;; Base still SAT without conflicting assumptions
  (assert-true "Base still SAT after failed assumptions" (dict? (s 'solve 'assumptions '(1 3))))
  ;; Scoped push! / pop!
  (s 'push!)
  (s 'add-clause! '(1))
  (s 'add-clause! '(-3))
  (assert-eq "Inside push! contradicting clauses -> UNSAT" #f (s 'solve))
  (s 'pop!)
  (assert-true "After pop! base is SAT again" (dict? (s 'solve)))
  ;; AllSAT model counting: (x1 xor x2) & (x3 v x4) -> 2 * 3 = 6 models over vars 1..4
  (let ((s2 (sat.CDCLSolver)))
    (s2 'add-clause! '(1 2))
    (s2 'add-clause! '(-1 -2))
    (s2 'add-clause! '(3 4))
    (assert-eq "AllSAT count = 6" 6 (s2 'count-models 'vars '(1 2 3 4)))
    (assert-eq "AllSAT limit=3 returns 3" 3 (length (s2 'all-models 'vars '(1 2 3 4) 'limit 3)))))

;; ---- 3. Symbolic Tseitin Compiler, Tautology & Logical Entailment ----
(display "[3/8] Symbolic SatModel, Tseitin CNF, tautology? & entails?...\n")
(assert-true "Peirce's law is a tautology" (sat.tautology? '(=> (=> (=> p q) p) p)))
(assert-true "De Morgan is a tautology"    (sat.tautology? '(<=> (not (and a b)) (or (not a) (not b)))))
(assert-true "XOR associativity tautology" (sat.tautology? '(<=> (xor a (xor b c)) (xor (xor a b) c))))
(assert-true "ITE identity tautology"      (sat.tautology? '(<=> (ite c a b) (and (=> c a) (=> (not c) b)))))
(assert-true "Non-tautology rejected"      (not (sat.tautology? '(=> (or p q) (and p q)))))
(assert-true "Modus ponens entailment"     (sat.entails? '(p (=> p q) (=> q r)) 'r))
(assert-true "Invalid entailment rejected" (not (sat.entails? '((=> p q) q) 'p)))

(let ((m (sat.SatModel)))
  (m 'add-formula! '(and (=> a b) (xor b c) (ite a (not c) (not b)) a))
  (let ((sol (m 'solve)))
    (assert-true "Complex formula SAT" (dict? sol))
    (assert-eq   "a = #t" #t (dict-ref sol 'a))
    (assert-eq   "b = #t" #t (dict-ref sol 'b))
    (assert-eq   "c = #f" #f (dict-ref sol 'c))))

;; ---- 4. Cardinality Constraints (Sinz Sequential Counter) & Pseudo-Boolean BDD ----
(display "[4/8] Cardinality constraints (Sinz counter) & BDD Pseudo-Boolean constraints...\n")
;; Count C(6, 2) = 15 solutions to exactly-k = 2 over 6 variables!
(let ((m (sat.SatModel)))
  (m 'exactly-k! '(v1 v2 v3 v4 v5 v6) 2)
  (assert-eq "exactly-k(6, 2) has C(6,2)=15 solutions" 15 (length (m 'all-solutions 'limit 100))))

;; Count C(8, 1) = 8 solutions to Sinz sequential counter exactly-one over 8 variables!
(let ((m (sat.SatModel)))
  (m 'exactly-one! '(a1 a2 a3 a4 a5 a6 a7 a8))
  (assert-eq "exactly-one(8) [Sinz] has 8 solutions" 8 (length (m 'all-solutions 'limit 100))))

;; Pseudo-Boolean linear 0-1 constraint: 3a + 5b + 2c + 4d == 9
;; Valid subsets summing to 9: {a(3), c(2), d(4)} and {b(5), d(4)} -> exactly 2 solutions!
(let ((m (sat.SatModel)))
  (m 'pb-eq! '(3 5 2 4) '(a b c d) 9)
  (let ((sols (m 'all-solutions 'limit 50)))
    (assert-eq "PB 3a+5b+2c+4d == 9 has exactly 2 solutions" 2 (length sols))))

;; Negative weight PB: 4x - 2y + 3z <= 2 with x=#t, z=#t => 7 - 2y <= 2 impossible!
(let ((m (sat.SatModel)))
  (m 'pb-le! '(4 -2 3) '(x y z) 2)
  (m 'add-formula! '(and x z))
  (assert-eq "Negative-weight PB conflict UNSAT" #f (m 'solve)))

;; ---- 5. DIMACS CNF & WCNF I/O ----
(display "[5/8] DIMACS CNF & WCNF parser/writer round-trip...\n")
(let* ((orig '((1 -2 3) (-1 2) (-3 -2) (1 3)))
       (txt  (sat.write-dimacs-cnf 3 orig))
       (p    (sat.parse-dimacs-cnf txt))
       (m    (sat.sat-solve (dict-ref p 'clauses) 'num-vars (dict-ref p 'num-vars))))
  (assert-eq   "DIMACS round-trip num-vars = 3" 3 (dict-ref p 'num-vars))
  (assert-eq   "DIMACS round-trip num-clauses = 4" 4 (dict-ref p 'num-clauses))
  (assert-true "DIMACS parsed CNF solves & verifies" (and (dict? m) (sat.sat-verify orig m))))

(let* ((wcnf "c weighted maxsat\np wcnf 2 4 100\n100 1 2 0\n5 -1 0\n2 -2 0\n1 -1 -2 0\n")
       (wp   (sat.parse-dimacs-wcnf wcnf))
       (res  (sat.maxsat-solve (dict-ref wp 'hard) (dict-ref wp 'soft) 'num-vars (dict-ref wp 'num-vars))))
  (assert-eq "WCNF hard count = 1" 1 (length (dict-ref wp 'hard)))
  (assert-eq "WCNF soft count = 3" 3 (length (dict-ref wp 'soft)))
  (assert-eq "WCNF optimal cost = 2" 2 (dict-ref res 'cost)))

;; ---- 6. Stochastic Local Search (WalkSAT, ProbSAT & PyTorch Batched MaxSAT) ----
(display "[6/8] WalkSAT, ProbSAT & PyTorch tensor-accelerated parallel MaxSAT...\n")
(let* ((inst (sat.random-ksat-cnf 30 95 'k 3 'seed 101))
       (cls  (dict-ref inst 'clauses))
       (mw   (sat.walksat cls 'num-vars 30 'max-flips 20000 'max-tries 10 'seed 7))
       (mp   (sat.probsat cls 'num-vars 30 'max-flips 20000 'max-tries 10 'seed 7))
       (mt   (sat.tensor-maxsat-search cls 'num-vars 30 'batch 64 'steps 150)))
  (assert-true "WalkSAT solves random 3-SAT" (and (dict? mw) (sat.sat-verify cls mw)))
  (assert-true "ProbSAT solves random 3-SAT" (and (dict? mp) (sat.sat-verify cls mp)))
  (assert-true "PyTorch parallel MaxSAT satisfies >= 95% clauses"
               (>= (dict-ref mt 'satisfied-weight) (* 0.95 (dict-ref mt 'total-weight)))))

;; ---- 7. Core-Guided Weighted Partial MaxSAT (WPM1 / Fu-Malik) ----
(display "[7/8] Core-Guided Weighted Partial MaxSAT (WPM1) & MaxSATModel...\n")
;; Unweighted MaxSAT: (1), (-1), (2), (-2), (1 2) -> min violated = 2
(let ((r1 (sat.maxsat-solve '() '((1 . (1)) (1 . (-1)) (1 . (2)) (1 . (-2)) (1 . (1 2))))))
  (assert-eq "Unweighted MaxSAT optimal cost = 2" 2 (dict-ref r1 'cost)))

;; Weighted splitting test: (x1) w=5, (-x1) w=2, (-x1) w=2 -> optimal violates both -x1 (cost 4 < 5)!
(let ((r2 (sat.maxsat-solve '() '((5 . (1)) (2 . (-1)) (2 . (-1))))))
  (assert-eq "Weighted split MaxSAT optimal cost = 4" 4 (dict-ref r2 'cost))
  (assert-eq "Weighted split picks x1 = #t" #t (dict-ref (dict-ref r2 'model) "1")))

;; Symbolic MaxSATModel with hard & weighted soft formulas
(let ((mx (sat.MaxSATModel)))
  (mx 'add-hard! '(or a b c))
  (mx 'add-hard! '(=> a (not b)))
  (mx 'add-soft! '(not a) 10)
  (mx 'add-soft! '(not b) 4)
  (mx 'add-soft! '(not c) 2)
  (let ((sol (mx 'solve)))
    (assert-eq "Symbolic MaxSAT optimal cost = 2" 2 (dict-ref sol 'cost))
    (assert-eq "Symbolic MaxSAT sets c = #t" #t (dict-ref (dict-ref sol 'model) 'c))
    (assert-eq "Symbolic MaxSAT sets a = #f" #f (dict-ref (dict-ref sol 'model) 'a))
    (assert-eq "Symbolic MaxSAT sets b = #f" #f (dict-ref (dict-ref sol 'model) 'b))))

;; ---- 8. Classic SAT Encodings: N-Queens, World-Hardest Sudoku, Graph Coloring & Latin Square ----
(display "[8/8] Classic encodings: N-Queens, Arto Inkala Sudoku, Graph Coloring & Latin Square...\n")
(let ((q12 (sat.solve-n-queens 12)))
  (assert-eq "12-Queens returns 12 queens" 12 (length q12))
  ;; Verify no two queens attack each other
  (let ((qv (list->vector q12)) (valid #t))
    (for* (i 0 12)
      (for* (j (+ i 1) 12)
        (let ((ci (vector-ref qv i)) (cj (vector-ref qv j)))
          (when (or (= ci cj) (= (abs (- ci cj)) (- j i)))
            (setq valid #f)))))
    (assert-true "12-Queens solution has zero conflicts" valid)))
(assert-eq "3-Queens is UNSAT" #f (sat.solve-n-queens 3))

;; Arto Inkala's World-Hardest Sudoku!
(let* ((puzzle
         '((8 0 0 0 0 0 0 0 0)
           (0 0 3 6 0 0 0 0 0)
           (0 7 0 0 9 0 2 0 0)
           (0 5 0 0 0 7 0 0 0)
           (0 0 0 0 4 5 7 0 0)
           (0 0 0 1 0 0 0 3 0)
           (0 0 1 0 0 0 0 6 8)
           (0 0 8 5 0 0 0 1 0)
           (0 9 0 0 0 0 4 0 0)))
       (sol (sat.solve-sudoku puzzle)))
  (assert-true "World-Hardest Sudoku solved" (list? sol))
  (assert-eq   "Sudoku Row 0 matches unique solution" '(8 1 2 7 5 3 6 4 9) (car sol))
  (assert-eq   "Sudoku Row 8 matches unique solution" '(7 9 6 3 1 8 4 5 2) (list-ref sol 8)))

;; K4 requires 4 colors (3-coloring UNSAT, 4-coloring SAT)
(let ((k4 '((0 1) (0 2) (0 3) (1 2) (1 3) (2 3))))
  (assert-eq   "K4 is NOT 3-colorable" #f (sat.solve-graph-coloring 4 k4 3))
  (assert-true "K4 IS 4-colorable" (list? (sat.solve-graph-coloring 4 k4 4))))

;; 5x5 Latin Square with fixed diagonal
(let ((ls (sat.solve-latin-square 5 'fixed '((0 0 1) (1 1 2) (2 2 3)))))
  (assert-eq "Latin Square 5x5 has 5 rows" 5 (length ls))
  (assert-eq "Fixed cell (0,0)=1" 1 (car (car ls)))
  (assert-eq "Fixed cell (1,1)=2" 2 (list-ref (list-ref ls 1) 1)))

(display (format "\n=== SAT Tests Complete: ~a passed, ~a failed ===\n" *tests-passed* *tests-failed*))
(when (> *tests-failed* 0) (exit 1))
