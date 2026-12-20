;; ============================================================================
;; packages/sat/init.scm — Industrial-Style CDCL SAT, MaxSAT & Encoding Suite
;; ============================================================================
;;
;; Quick start:
;;   (import "sat" as 'sat)
;;
;;   ;; 1. Direct CDCL CNF solving:
;;   (sat.sat-solve '((1 2) (-1 3) (-2 3) (-3)))   ; => #f (UNSAT)
;;   (sat.sat-solve '((1 2) (-1 3) (-2 3)))        ; => #dict("1"->... "3"->#t)
;;
;;   ;; 2. Symbolic Boolean formulas, cardinality & pseudo-Boolean constraints:
;;   (define m (sat.SatModel))
;;   (m 'add-formula! '(=> (and a b) c))
;;   (m 'at-most-k! '(a b c d) 2)
;;   (m 'pb-le! '(3 2 4 1) '(a b c d) 5)
;;   (m 'solve)
;;
;;   ;; 3. Exact Core-Guided Weighted Partial MaxSAT:
;;   (define mx (sat.MaxSATModel))
;;   (mx 'add-hard! '(or a b))
;;   (mx 'add-soft! '(not a) 3)
;;   (mx 'add-soft! '(not b) 1)
;;   (mx 'solve)  ; => optimal cost = 1 (a=#f, b=#t)
;;
;;   ;; 4. Stochastic Local Search (WalkSAT, ProbSAT, PyTorch Batched MaxSAT)
;;   ;;    & Classic Encodings (N-Queens, Sudoku, Graph Coloring, Latin Squares):
;;   (sat.solve-n-queens 12)
;;   (sat.solve-sudoku puzzle)

(define __doc__ "Industrial-style CDCL SAT, MaxSAT & Constraint Encoding Suite: 2-watched literals, 1-UIP conflict learning with local minimization, VSIDS binary max-heap, phase saving, Luby restarts, incremental push!/pop!, assumptions & UNSAT core extraction, Tseitin S-expression compiler, Sinz Sequential Counter cardinality & BDD Pseudo-Boolean encodings, DIMACS CNF/WCNF I/O, WalkSAT/ProbSAT/PyTorch parallel MaxSAT, Core-Guided WPM1 Weighted Partial MaxSAT, and N-Queens/Sudoku/Graph-Coloring/Latin-Square encodings.")

(load "cdcl.scm")
(load "formula.scm")
(load "maxsat_sls.scm")
(load "encodings.scm")
