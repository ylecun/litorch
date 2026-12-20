;; ============================================================================
;; packages/combopt/init.scm — Combinatorial Optimization Suite (`combopt`)
;; ============================================================================
;;
;; Quick start:
;;   (import "combopt" as 'co)
;;
;;   ;; 1. Mixed-Integer Linear Programming (Branch-and-Cut MILP):
;;   (define m (co.MILPModel 'sense 'max))
;;   (m 'add-integer! 'x 'obj 5)
;;   (m 'add-integer! 'y 'obj 4)
;;   (m 'add-constraint! '((x . 6) (y . 4)) '<= 24)
;;   (m 'add-constraint! '((x . 1) (y . 2)) '<= 6)
;;   (m 'solve)
;;
;;   ;; 2. QUBO / Ising with PyTorch Batched Parallel SA, Parallel Tempering & SDP Max-Cut:
;;   (define q (co.QUBO))
;;   (q 'add-linear! 'a -2) (q 'add-linear! 'b -3) (q 'add-quadratic! 'a 'b 4)
;;   (q 'solve 'method 'sa)
;;   (co.max-cut 12 edges 'method 'gw-sdp)
;;
;;   ;; 3. Classic Exact & Approximation Solvers:
;;   (co.hungarian-solve cost-matrix)
;;   (co.knapsack-01 values weights capacity)
;;   (co.tsp-solve dist-matrix 'method 'ils)
;;   (co.exact-cover-solve universe subsets)
;;   (co.min-graph-coloring n edges)
;;   (co.job-shop-solve jobs 'method 'sat)
;;
;;   ;; 4. General Black-Box Metaheuristics (SA, Tabu, GA, LNS, Multi-Start LS):
;;   (co.simulated-annealing init-state energy-fn neighbor-fn)
;;   (co.genetic-algorithm energy-fn 'mode 'permutation 'dim 16)

(define __doc__ "Comprehensive Combinatorial Optimization Suite: Two-Phase Simplex LP & Branch-and-Cut MILP (`MILPModel`), QUBO/Ising PyTorch Parallel Simulated Annealing, Parallel Tempering, Tabu Search, Differentiable Relaxation & Goemans-Williamson SDP Max-Cut, O(n^3) Hungarian assignment, 0/1/bounded/unbounded Knapsack, Bin Packing (FFD/BFD/Exact), TSP (Held-Karp, B&B, 2-Opt/Or-Opt/ILS, SA, ACO), CVRP, Knuth's Algorithm X Exact Cover, Weighted Set Cover, Max-Clique, Min-Vertex-Cover, Max-Independent-Set, SAT-backed Min-Graph-Coloring, Parallel Machine & Job-Shop Scheduling (SA & exact SAT), and pluggable SA/Tabu/GA/LNS metaheuristics.")

(import "sat" as 'sat)

(load "milp.scm")
(load "qubo.scm")
(load "metaheuristics.scm")
(load "classic.scm")
