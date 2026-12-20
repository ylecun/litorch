# CDCL SAT, MaxSAT & Constraint Encoding Suite (`packages/sat`)

`packages/sat` provides an **industrial-style Conflict-Driven Clause Learning (CDCL) SAT solver**, **Core-Guided Weighted Partial MaxSAT**, **Stochastic Local Search (WalkSAT, ProbSAT, and PyTorch Tensor Parallel MaxSAT)**, **Tseitin S-expression compilation**, **cardinality & Pseudo-Boolean encodings**, **DIMACS CNF/WCNF I/O**, and classic combinatorial puzzle encodings — with zero external dependencies.

```scheme
(import "sat" as 'sat)
```

Run the interactive showcase demo (CDCL vs Pigeonhole UNSAT, World's Hardest Sudoku, N-Queens, Weighted Partial MaxSAT, and 3-SAT phase-transition benchmark):
```bash
./litorch examples/algorithms/sat_demo.scm
```

---

## Core CDCL Solver (`CDCLSolver` & `sat-solve`)

The core engine (`packages/sat/cdcl.scm`) implements modern CDCL architecture:
- **2-Watched Literals** with zero-allocation in-place watch list compaction
- **1-UIP Conflict-Driven Clause Learning** + local self-subsuming clause minimization
- **VSIDS** variable activity heuristic backed by an `O(log n)` binary max-heap
- **Phase Saving** (reuses last polarity across backtracks & restarts)
- **Luby Restarts** preserving learned clauses, activities, and saved phases
- **Incremental Solving**: temporary `'assumptions`, exact **UNSAT core extraction** (`unsat-core`), and scoped **`push!` / `pop!`**
- **AllSAT Model Enumeration & Counting**: `all-models` and `count-models`

```scheme
(import "sat" as 'sat)

;; 1. One-line CNF solving (signed integer literals: +v true, -v false)
(sat.sat-solve '((1 2) (-1 3) (-2 3)))         ; => #dict("1"->#f "2"->#t "3"->#t)
(sat.sat-solve '((1 2) (-1 3) (-2 3) (-3)))    ; => #f (UNSAT)

;; 2. Incremental CDCL with assumptions, UNSAT core & push!/pop!
(define s (sat.CDCLSolver))
(s 'add-clauses! '((-1 2) (-2 3) (4 5)))
(s 'solve 'assumptions '(1 -3 4))              ; => #f (UNSAT)
(s 'unsat-core)                                ; => (1 -3)  (excludes irrelevant 4!)

(s 'push!)
(s 'add-clauses! '((1) (-3)))
(s 'solve)                                     ; => #f
(s 'pop!)
(s 'solve)                                     ; => SAT again!
(s 'stats)                                     ; => #dict(conflicts, decisions, propagations, learned-clauses, ...)
```

---

## Symbolic Modeling, Tseitin CNF, Cardinality & Pseudo-Boolean (`SatModel`)

`SatModel` wraps `CDCLSolver` with arbitrary Lisp variable names (symbols, strings, or compound S-expressions like `'(cell 0 3 5)`), linear-size **Tseitin CNF compilation**, **Sinz Sequential Counter** cardinality constraints (`O(n*k)` clauses), and **memoized BDD-to-CNF** Pseudo-Boolean linear 0-1 constraints:

```scheme
(define m (sat.SatModel))
(m 'add-formula! '(and (=> a b) (xor b c) (ite a (not c) (not b))))
(m 'exactly-k! '(a b c d e) 2)
(m 'pb-le! '(3 5 2 4 -1) '(a b c d e) 7)       ; supports negative weights!
(m 'solve)                                     ; => #dict(a->... b->... ...)
(m 'all-solutions 'limit 50)                   ; enumerate distinct solutions

;; One-line propositional logic theorem proving:
(sat.tautology? '(=> (=> (=> p q) p) p))       ; => #t (Peirce's Law)
(sat.entails? '(p (=> p q) (=> q r)) 'r)       ; => #t
```

### Supported Formula Operators & Constraints

| API | Description |
| :--- | :--- |
| `(m 'add-formula! expr)` | Arbitrary nested `not`, `and`, `or`, `=>`/`implies`, `<=>`/`iff`/`=`, `xor`, `ite`, `nand`, `nor` via linear Tseitin transformation |
| `(m 'at-least-one! lits)` / `(m 'at-most-one! lits)` / `(m 'exactly-one! lits)` | Pairwise (`n <= 6`) or `O(n)` Sinz Sequential Counter (`n > 6`) |
| `(m 'at-most-k! lits k)` / `(m 'at-least-k! lits k)` / `(m 'exactly-k! lits k)` | Exact Sinz (2005) Sequential Counter (`O(n*k)` clauses, GAC under unit propagation) |
| `(m 'pb-le! ws lits rhs)` / `(m 'pb-ge! ...)` / `(m 'pb-eq! ...)` | Exact Pseudo-Boolean linear 0-1 constraints compiled via memoized BDD-to-CNF (auto-normalizes negative weights) |

---

## Core-Guided Weighted Partial MaxSAT & Stochastic Local Search

- **`maxsat-solve hard-clauses soft-clauses`** & **`MaxSATModel`**: Exact **Core-Guided Weighted Fu–Malik (WPM1)** algorithm using our CDCL solver's assumptions, UNSAT core extraction, weight splitting, and `exactly-one!` relaxation cardinality constraints.
- **`walksat`** & **`probsat`**: Fast `O(clause-len)` incremental occurrence-list Stochastic Local Search (`P(v) ~ (eps + break(v))^{-cb}`).
- **`tensor-maxsat-search`**: PyTorch tensor-accelerated parallel batched MaxSAT simulated annealing evaluating `B` candidate truth assignments simultaneously via LibTorch matrix ops.

```scheme
(define mx (sat.MaxSATModel))
(mx 'add-hard! '(or a b c))
(mx 'add-hard! '(=> a (not b)))
(mx 'add-soft! '(not a) 10)
(mx 'add-soft! '(not b) 4)
(mx 'add-soft! '(not c) 2)
(mx 'solve)  ; => #dict('status 'optimal 'cost 2 'model #dict(a->#f b->#f c->#t))
```

---

## DIMACS CNF / WCNF I/O & Classic Problem Encodings

- **DIMACS**: `(sat.parse-dimacs-cnf str)`, `(sat.load-dimacs-cnf path)`, `(sat.write-dimacs-cnf num-vars clauses)`, `(sat.parse-dimacs-wcnf str)`
- **Encodings**:
  - `(sat.solve-n-queens n)` — solves N-Queens using Sinz cardinality constraints
  - `(sat.solve-sudoku grid)` — solves 4×4, 9×9 (including Arto Inkala's World's Hardest Sudoku), or 16×16 Sudoku
  - `(sat.solve-graph-coloring num-nodes edges k)` — k-coloring decision & witness
  - `(sat.solve-latin-square n ['fixed ...])` — Latin squares with pre-filled clues
  - `(sat.pigeonhole-cnf pigeons holes)` & `(sat.random-ksat-cnf n m ['k 3] ['seed s])`
