# Combinatorial Optimization Suite (`packages/combopt`)

`packages/combopt` provides a comprehensive **Combinatorial Optimization** library for LiTorch combining **exact Branch-and-Cut MILP**, **PyTorch tensor-accelerated QUBO/Ising & Goemans–Williamson SDP relaxations**, **classic exact & approximation discrete algorithms**, **SAT/MaxSAT reductions** (via `packages/sat`), and **pluggable black-box metaheuristics**.

```scheme
(import "combopt" as 'co)
```

Run the multi-problem showcase demo (MILP, QUBO Parallel SA vs Parallel Tempering vs Goemans–Williamson SDP Max-Cut, TSP Held-Karp vs ILS vs ACO, Knuth's Algorithm X, Petersen Graph invariants, and Job-Shop Scheduling):
```bash
./litorch examples/algorithms/combopt_demo.scm
```

---

## 1. Linear & Mixed-Integer Linear Programming (`lp-solve`, `milp-solve`, `MILPModel`)

- **`lp-solve`**: Two-Phase Revised/Tableau Simplex with Bland anti-cycling, supporting `'<=`, `'>=`, `'=`, arbitrary finite/infinite `[lb, ub]` bounds (including free variables), and `'min`/`'max` objectives.
- **`milp-solve`**: Best-Bound Branch-and-Bound for `'cont`, `'int`, and `'bin` variables with optional root **Gomory fractional cutting planes** (`'cuts? #t`).
- **`MILPModel`**: High-level OOP modeling DSL with named variables and linear constraints:

```scheme
(define m (co.MILPModel 'sense 'max))
(m 'add-integer! 'x 'lb 0 'obj 5)
(m 'add-integer! 'y 'lb 0 'obj 4)
(m 'add-constraint! '((x . 6) (y . 4)) '<= 24)
(m 'add-constraint! '((x . 1) (y . 2)) '<= 6)
(define sol (m 'solve))
;; => #dict('status 'optimal 'objective 20.0 'values #dict(x->4 y->0) 'nodes 5)
```

---

## 2. QUBO, Ising Models & PyTorch Tensor Solvers (`QUBO`, `maxcut-sdp`)

Build QUBOs (`E(x) = x^T Q x + offset`, `x in {0, 1}^n`) with symbolic variables and automatic penalty gadgets (`add-equality-penalty!`, `add-one-hot-penalty!`), convert exactly between QUBO and Ising (`qubo->ising`, `ising->qubo`), and solve with 5 backends:

| Solver | Algorithm & Acceleration |
| :--- | :--- |
| **`qubo-exact`** | Exact Gray-code `O(n 2^n)` enumeration (`n <= 20`) |
| **`qubo-simulated-annealing`** | **PyTorch batched Parallel Simulated Annealing** (`num-reads` simultaneous replicas with `O(n*B)` incremental local fields) |
| **`qubo-parallel-tempering`** | **PyTorch Parallel Tempering** (Replica Exchange Monte Carlo across a geometric inverse-temperature ladder) |
| **`qubo-tabu-search`** | Fast incremental `O(n)` 1-flip Tabu Search with aspiration criterion |
| **`qubo-soft-relax`** | **PyTorch Autograd** continuous sigmoid relaxation with Adam + binary entropy annealing |
| **`maxcut-sdp`** | **Goemans–Williamson 0.878-approx SDP** via Burer–Monteiro Riemannian manifold optimization in PyTorch + vectorized `K`-hyperplane rounding + 1-flip polish |

```scheme
(define q (co.QUBO))
(q 'add-linear! 'a 3.0) (q 'add-linear! 'b 1.0) (q 'add-linear! 'c 5.0)
(q 'add-one-hot-penalty! '(a b c) 20.0)
(q 'solve 'method 'sa 'num-reads 64 'num-sweeps 150)

;; Goemans-Williamson SDP Max-Cut via PyTorch Riemannian optimization:
(co.max-cut 10 petersen-edges 'method 'gw-sdp)
```

---

## 3. Classic Exact & Approximation Solvers

| Problem | API | Methods & Guarantees |
| :--- | :--- | :--- |
| **Linear Assignment** | `(co.hungarian-solve cost-mat ['sense 'min\|'max])` | Exact `O(n^3)` Kuhn–Munkres (square/rectangular lists or 2D PyTorch Tensor) |
| **Knapsack** | `(co.knapsack-01 vals wts cap)`<br>`(co.knapsack-unbounded vals wts cap)`<br>`(co.knapsack-bounded vals wts bnds cap)` | Exact DP (`O(n*W)`) + Exact Dantzig-bound Branch-and-Bound for real/large weights; binary splitting for bounded |
| **Bin Packing** | `(co.bin-packing wts cap ['method 'ffd\|'bfd\|'exact])` | First-Fit Decreasing, Best-Fit Decreasing, and Exact Branch-and-Bound with symmetry breaking |
| **TSP** | `(co.tsp-solve D ['method ...])`<br>`(co.tsp-distance-matrix coords)` | `'held-karp` (exact `O(n^2 2^n)`), `'branch-and-bound` (exact), `'two-opt`, `'or-opt`, `'ils` (Double-Bridge 4-opt + 2-opt/Or-opt), `'sa`, `'aco` (Ant Colony Opt), `'auto` |
| **CVRP** | `(co.cvrp-solve D demands cap)` | Clarke–Wright Savings + intra-route 2-opt polish |
| **Exact Cover** | `(co.exact-cover-solve universe subsets ['limit 1])` | Knuth's **Algorithm X** with MRV column selection |
| **Weighted Set Cover** | `(co.set-cover-solve universe subsets ['method ...])` | `'greedy` (`H_n`-approx), `'exact` (MRV B&B), `'milp` |
| **Graph CombOpt** | `(co.max-cut n edges)`<br>`(co.min-vertex-cover n edges)`<br>`(co.max-independent-set n edges)`<br>`(co.max-clique n edges)`<br>`(co.min-graph-coloring n edges)` | GW-SDP / QUBO-SA / Exact Max-Cut; Core-Guided MaxSAT / B&B / QUBO Vertex Cover & MIS; Tomita coloring-bound Max-Clique; DSATUR + iterative CDCL SAT exact chromatic number |
| **Scheduling** | `(co.makespan-schedule durs m ['method 'lpt\|'sa\|'milp])`<br>`(co.job-shop-solve jobs ['method 'sa\|'sat])` | Parallel-machine makespan (LPT, SA, exact MILP) & Job-Shop Scheduling (disjunctive SA and **exact CDCL SAT binary-search makespan**) |

---

## 4. General Pluggable Metaheuristics

Work over **any** custom discrete representation (bitstrings, permutations, partitions, trees, or user objects):
- **`(co.simulated-annealing init-state energy-fn neighbor-fn ['steps 5000] ['schedule 'exponential\|'linear\|'logarithmic] ['reheat ...])`**
- **`(co.tabu-search init-state energy-fn neighbors-fn ['max-iters 500] ['tenure 15])`**
- **`(co.genetic-algorithm energy-fn ['mode 'binary\|'permutation\|'custom] ['dim D] ['pop-size 60] ['generations 150])`**
- **`(co.large-neighborhood-search init-state energy-fn destroy-fn repair-fn ['iters 300])`**
- **`(co.multi-start-local-search init-fn energy-fn neighbors-fn ['restarts 20] ['strategy 'best\|'first])`**
