;; ============================================================================
;; tests/test_combopt.scm — Automated Test Suite for `packages/combopt`
;; ============================================================================

(import "combopt" as 'co)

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

(unprotect! 'assert-near)
(define (assert-near msg expected actual tol)
  (assert-true (format "~a (expected ~a +- ~a, got ~a)" msg expected tol actual)
               (<= (abs (- expected actual)) tol)))

(display "=== Testing packages/combopt (Combinatorial Optimization Suite) ===\n")

;; ---- 1. Two-Phase Simplex LP & Branch-and-Cut MILP / MILPModel ----
(display "[1/8] Two-Phase Simplex LP & Branch-and-Cut MILP (MILPModel)...\n")
;; LP: max 5x + 4y s.t. 6x + 4y <= 24, x + 2y <= 6, x,y >= 0 -> LP opt = 21.0 at (3, 1.5)
(let ((lp (co.lp-solve '(5 4) '(((6 4) <= 24) ((1 2) <= 6)) 'sense 'max)))
  (assert-eq   "LP status = optimal" 'optimal (dict-ref lp 'status))
  (assert-near "LP objective = 21.0" 21.0 (dict-ref lp 'objective) 1e-6)
  (assert-near "LP x = 3.0" 3.0 (vector-ref (dict-ref lp 'x) 0) 1e-6)
  (assert-near "LP y = 1.5" 1.5 (vector-ref (dict-ref lp 'x) 1) 1e-6))

;; LP with >= and = constraints: min 2x + 3y s.t. x + y >= 4, x + 2y = 6, x,y >= 0 -> (2, 2), obj=10
(let ((lp2 (co.lp-solve '(2 3) '(((1 1) >= 4) ((1 2) = 6)) 'sense 'min)))
  (assert-eq   "LP >= & = status = optimal" 'optimal (dict-ref lp2 'status))
  (assert-near "LP >= & = obj = 10.0" 10.0 (dict-ref lp2 'objective) 1e-6))

;; Infeasible LP
(let ((lpi (co.lp-solve '(1 1) '(((1 1) <= 2) ((1 1) >= 5)) 'sense 'min)))
  (assert-eq "Infeasible LP detected" 'infeasible (dict-ref lpi 'status)))

;; MILP via MILPModel: max 5x + 4y s.t. 6x + 4y <= 24, x + 2y <= 6, x,y int -> (4, 0), obj=20
(let ((m (co.MILPModel 'sense 'max)))
  (m 'add-integer! 'x 'lb 0 'obj 5)
  (m 'add-integer! 'y 'lb 0 'obj 4)
  (m 'add-constraint! '((x . 6) (y . 4)) '<= 24)
  (m 'add-constraint! '((x . 1) (y . 2)) '<= 6)
  (let ((sol (m 'solve)))
    (assert-eq   "MILP status = optimal" 'optimal (dict-ref sol 'status))
    (assert-near "MILP optimal obj = 20.0" 20.0 (dict-ref sol 'objective) 1e-6)
    (assert-eq   "MILP x = 4" 4 (dict-ref (dict-ref sol 'values) 'x))
    (assert-eq   "MILP y = 0" 0 (dict-ref (dict-ref sol 'values) 'y))))

;; Mixed-Integer LP (x integer, y continuous): max x + 2y s.t. 2x + 3y <= 10, x <= 4, y <= 2
;; Try x=2 => y=2 => obj=6; x=3 => y=4/3 => obj=5.667; x=4 => y=2/3 => obj=5.333 -> opt=6 at (2, 2)
(let ((m (co.MILPModel 'sense 'max)))
  (m 'add-integer! 'x 'lb 0 'ub 4 'obj 1)
  (m 'add-continuous! 'y 'lb 0 'ub 2 'obj 2)
  (m 'add-constraint! '((x . 2) (y . 3)) '<= 10)
  (let ((sol (m 'solve)))
    (assert-eq   "Mixed ILP optimal" 'optimal (dict-ref sol 'status))
    (assert-near "Mixed ILP obj = 6.0" 6.0 (dict-ref sol 'objective) 1e-5)))

;; ---- 2. QUBO / Ising Conversions & PyTorch Tensor Solvers ----
(display "[2/8] QUBO <-> Ising algebra, PyTorch Parallel SA, PT, Tabu, Autograd & GW-SDP...\n")
(let* ((q (co.QUBO)))
  (q 'add-linear! 'x0 -3.0)
  (q 'add-linear! 'x1 -2.0)
  (q 'add-linear! 'x2 -4.0)
  (q 'add-quadratic! 'x0 'x1 5.0)
  (q 'add-quadratic! 'x1 'x2 6.0)
  (q 'add-quadratic! 'x0 'x2 2.0)
  ;; Verify exact algebraic QUBO <-> Ising round-trip across all 8 bitstrings!
  (let* ((Qmat  (q 'matrix))
         (ising (co.qubo->ising Qmat 1.5))
         (back  (co.ising->qubo (dict-ref ising 'h) (dict-ref ising 'J) (dict-ref ising 'offset)))
         (Q2    (dict-ref back 'Q))
         (off2  (dict-ref back 'offset))
         (match-all #t))
    (for* (mask 0 8)
      (let* ((xv (vector (& mask 1) (& (>> mask 1) 1) (& (>> mask 2) 1)))
             (e1 (co.qubo-energy Qmat xv 1.5))
             (e2 (co.qubo-energy Q2 xv off2)))
        (when (> (abs (- e1 e2)) 1e-9) (setq match-all #f))))
    (assert-true "QUBO <-> Ising exact energy equivalence on all 2^3 states" match-all))

  ;; Compare Exact, PyTorch Parallel SA, Parallel Tempering, Tabu & Soft-Relax!
  (let ((ex (q 'solve 'method 'exact))
        (sa (q 'solve 'method 'sa 'num-reads 64 'num-sweeps 100 'seed 7))
        (pt (q 'solve 'method 'pt 'num-replicas 12 'num-sweeps 80 'seed 7))
        (tb (q 'solve 'method 'tabu 'max-iters 200 'seed 7))
        (rx (q 'solve 'method 'relax 'steps 150 'restarts 8)))
    (assert-near "QUBO Exact energy = -5.0" -5.0 (dict-ref ex 'energy) 1e-9)
    (assert-near "QUBO PyTorch SA matches exact" (dict-ref ex 'energy) (dict-ref sa 'energy) 1e-6)
    (assert-near "QUBO Parallel Tempering matches exact" (dict-ref ex 'energy) (dict-ref pt 'energy) 1e-6)
    (assert-near "QUBO Tabu Search matches exact" (dict-ref ex 'energy) (dict-ref tb 'energy) 1e-6)
    (assert-near "QUBO Autograd Soft-Relax matches exact" (dict-ref ex 'energy) (dict-ref rx 'energy) 1e-6)))

;; QUBO One-Hot Penalty Gadget test
(let ((q (co.QUBO)))
  (q 'add-linear! 'a 3.0)
  (q 'add-linear! 'b 1.0)
  (q 'add-linear! 'c 5.0)
  (q 'add-one-hot-penalty! '(a b c) 20.0)
  (let* ((sol (q 'solve 'method 'exact))
         (vs  (dict-ref sol 'values)))
    (assert-near "One-hot QUBO min energy = 1.0" 1.0 (dict-ref sol 'energy) 1e-9)
    (assert-eq   "One-hot picks b = 1" 1 (dict-ref vs 'b))))

;; ---- 3. Hungarian O(n^3) Assignment ----
(display "[3/8] Hungarian O(n^3) linear assignment (square, rectangular, min & max)...\n")
(let ((h1 (co.hungarian-solve '((4 1 3) (2 0 5) (3 2 2)))))
  (assert-near "Hungarian 3x3 min = 5.0" 5.0 (dict-ref h1 'total-cost) 1e-9))
(let ((h2 (co.hungarian-solve (tensor '((10 5 13 15) (3 9 18 13) (10 7 2 2))) 'sense 'max)))
  ;; Max: row0->col3(15), row1->col2(18), row2->col0(10) = 43.0
  (assert-near "Hungarian 3x4 Tensor max = 43.0" 43.0 (dict-ref h2 'total-cost) 1e-9)
  (assert-eq   "Hungarian 3x4 assigns 3 rows" 3 (length (dict-ref h2 'assignment))))

;; ---- 4. Knapsack (0/1 DP, 0/1 B&B, Unbounded, Bounded) & Bin Packing ----
(display "[4/8] Knapsack (0/1 DP & B&B, Unbounded, Bounded) & Bin Packing (FFD/BFD/Exact)...\n")
(let ((k-dp (co.knapsack-01 '(60 100 120) '(10 20 30) 50 'method 'dp))
      (k-bb (co.knapsack-01 '(60 100 120) '(10.0 20.0 30.0) 50.0 'method 'bb)))
  (assert-near "0/1 Knapsack DP = 220" 220.0 (dict-ref k-dp 'value) 1e-9)
  (assert-near "0/1 Knapsack B&B = 220" 220.0 (dict-ref k-bb 'value) 1e-9)
  (assert-eq   "0/1 Knapsack items = (1 2)" '(1 2) (dict-ref k-dp 'items)))

(let ((ku (co.knapsack-unbounded '(10 30 20) '(5 10 15) 100)))
  (assert-near "Unbounded Knapsack = 300" 300.0 (dict-ref ku 'value) 1e-9))

(let ((kb (co.knapsack-bounded '(10 30 20) '(5 10 15) '(5 2 3) 40)))
  ;; Take 2 of item1 (wt 20, val 60) + 4 of item0 (wt 20, val 40) = 100
  (assert-near "Bounded Knapsack = 100" 100.0 (dict-ref kb 'value) 1e-9))

;; Classic Bin Packing instance where FFD=4 bins, Exact=3 bins!
;; Items: 51, 27, 26, 26, 25, 25, 20 -> sum = 200 -> 2 bins of 100? Wait:
;; {51, 27, 20}=98? No, 51+27+20=98, 26+26+25+25=102 -> 3 bins.
;; Classic FFD suboptimality (cap=10): {6, 6, 5, 5, 5, 4, 4, 4, 4, 4, 3} -> sum=50 -> exact 5 bins vs FFD!
;; Simpler exact=3 vs FFD=4 (cap=100): (50 40 40 30 30 30 30 25 25) sum=300 -> 3 bins exact:
;;   [50,25,25]=100, [40,30,30]=100, [40,30,30]=100!
(let ((bp-ffd (co.bin-packing '(50 40 40 30 30 30 30 25 25) 100 'method 'ffd))
      (bp-ex  (co.bin-packing '(50 40 40 30 30 30 30 25 25) 100 'method 'exact)))
  (assert-true "Bin Packing FFD <= 4" (<= (dict-ref bp-ffd 'num-bins) 4))
  (assert-eq   "Bin Packing Exact = 3 bins" 3 (dict-ref bp-ex 'num-bins)))

;; ---- 5. TSP (Held-Karp, B&B, 2-Opt, Or-Opt, ILS, SA, ACO) & CVRP ----
(display "[5/8] TSP (Held-Karp, B&B, 2-Opt, ILS, SA, ACO) & CVRP...\n")
;; Regular octagon of radius 1 -> optimal perimeter = 8 * 2*sin(pi/8) = 6.1229349...
(let* ((coords (let lp ((k 0) (acc '()))
                 (if (>= k 8) (reverse acc)
                     (let ((ang (* k (/ (* 2.0 3.141592653589793) 8.0))))
                       (lp (+ k 1) (cons (list (cos ang) (sin ang)) acc))))))
       (D      (co.tsp-distance-matrix coords))
       (opt-p  (* 16.0 (sin (/ 3.141592653589793 8.0))))
       (hk     (co.tsp-solve D 'method 'held-karp))
       (bb     (co.tsp-solve D 'method 'branch-and-bound))
       (t2     (co.tsp-solve D 'method 'two-opt))
       (ils    (co.tsp-solve D 'method 'ils 'seed 7))
       (sa     (co.tsp-solve D 'method 'sa 'iters 2500 'seed 7))
       (aco    (co.tsp-solve D 'method 'aco 'iters 30 'ants 12 'seed 7)))
  (assert-near "TSP Held-Karp exact octagon" opt-p (dict-ref hk 'length) 1e-6)
  (assert-near "TSP B&B exact octagon"       opt-p (dict-ref bb 'length) 1e-6)
  (assert-near "TSP 2-Opt optimal octagon"   opt-p (dict-ref t2 'length) 1e-6)
  (assert-near "TSP ILS optimal octagon"     opt-p (dict-ref ils 'length) 1e-6)
  (assert-near "TSP SA near-optimal octagon" opt-p (dict-ref sa 'length) 0.1)
  (assert-near "TSP ACO optimal octagon"     opt-p (dict-ref aco 'length) 1e-5))

;; CVRP: depot at (0,0), 6 customers with demand 4 each, capacity 10 (at most 2 per route -> 3 routes)
(let* ((pts  '((0 0) (1 0) (2 0) (-1 0) (-2 0) (0 1) (0 2)))
       (D    (co.tsp-distance-matrix pts))
       (cvrp (co.cvrp-solve D '(0 4 4 4 4 4 4) 10)))
  (assert-eq   "CVRP uses 3 vehicles" 3 (dict-ref cvrp 'num-vehicles))
  (assert-near "CVRP optimal total dist = 12.0" 12.0 (dict-ref cvrp 'total-distance) 1e-6))

;; ---- 6. Knuth's Algorithm X Exact Cover & Weighted Set Cover ----
(display "[6/8] Knuth Algorithm X (Exact Cover) & Weighted Set Cover (Greedy/Exact/MILP)...\n")
;; Donald Knuth's original DLX paper matrix! Unique solution: (B D F)
(let ((ec (co.exact-cover-solve
            '(1 2 3 4 5 6 7)
            '((A 1 4 7) (B 1 4) (C 4 5 7) (D 3 5 6) (E 2 3 6 7) (F 2 7))
            'limit 10)))
  (assert-eq "Knuth DLX unique solution count = 1" 1 (length ec))
  (assert-eq "Knuth DLX solution = (B D F)" '(B D F) (car ec)))

;; Weighted Set Cover: S1 covers {1,2,3} cost 4, S2 covers {1,2} cost 2, S3 covers {2,3} cost 2, S4 covers {3,4} cost 3, S5 covers {4} cost 2
;; Optimal: S2(2) + S4(3) = 5 covering {1,2,3,4}!
(let* ((u  '(1 2 3 4))
       (ss '((S1 4 (1 2 3)) (S2 2 (1 2)) (S3 2 (2 3)) (S4 3 (3 4)) (S5 2 (4))))
       (sc-ex (co.set-cover-solve u ss 'method 'exact))
       (sc-ml (co.set-cover-solve u ss 'method 'milp))
       (sc-gr (co.set-cover-solve u ss 'method 'greedy)))
  (assert-near "Set Cover Exact cost = 5.0" 5.0 (dict-ref sc-ex 'cost) 1e-6)
  (assert-near "Set Cover MILP cost = 5.0"  5.0 (dict-ref sc-ml 'cost) 1e-6)
  (assert-true "Set Cover Greedy <= 6.0"    (<= (dict-ref sc-gr 'cost) 6.0)))

;; ---- 7. Graph Combinatorial Optimizers (Max-Cut, MVC, MIS, Max-Clique, Coloring) ----
(display "[7/8] Graph CombOpt: Max-Cut (SDP/QUBO/Exact), MVC, MIS, Max-Clique & Coloring...\n")
;; Petersen graph: 10 nodes, 15 edges.
;; Known invariants: Max-Cut = 12, MIS = 4, MVC = 6, Max-Clique = 2, Chromatic number = 3!
(let* ((petersen '((0 1) (1 2) (2 3) (3 4) (4 0)
                   (5 7) (7 9) (9 6) (6 8) (8 5)
                   (0 5) (1 6) (2 7) (3 8) (4 9)))
       (mc-ex  (co.max-cut 10 petersen 'method 'exact))
       (mc-sdp (co.max-cut 10 petersen 'method 'gw-sdp))
       (mc-sa  (co.max-cut 10 petersen 'method 'qubo-sa 'seed 7))
       (mvc-ms (co.min-vertex-cover 10 petersen 'method 'maxsat))
       (mvc-ex (co.min-vertex-cover 10 petersen 'method 'exact))
       (mis-ms (co.max-independent-set 10 petersen 'method 'maxsat))
       (clq    (co.max-clique 10 petersen))
       (col    (co.min-graph-coloring 10 petersen)))
  (assert-near "Petersen Exact Max-Cut = 12" 12.0 (dict-ref mc-ex 'cut-value) 1e-6)
  (assert-true "Petersen GW-SDP Max-Cut >= 11 (0.878*12=10.5)" (>= (dict-ref mc-sdp 'cut-value) 11.0))
  (assert-near "Petersen QUBO-SA Max-Cut = 12" 12.0 (dict-ref mc-sa 'cut-value) 1e-6)
  (assert-eq   "Petersen MaxSAT Min-Vertex-Cover = 6" 6 (dict-ref mvc-ms 'size))
  (assert-eq   "Petersen Exact Min-Vertex-Cover = 6"  6 (dict-ref mvc-ex 'size))
  (assert-eq   "Petersen Max-Independent-Set = 4"     4 (dict-ref mis-ms 'size))
  (assert-eq   "Petersen Max-Clique = 2"              2 (dict-ref clq 'size))
  (assert-eq   "Petersen Chromatic Number = 3"        3 (dict-ref col 'chromatic-number)))

;; Clique test with planted K5 inside 9-node graph
(let* ((g-k5 '((0 1) (0 2) (0 3) (0 4) (1 2) (1 3) (1 4) (2 3) (2 4) (3 4)
               (4 5) (5 6) (6 7) (7 8) (5 7) (6 8)))
       (clq  (co.max-clique 9 g-k5)))
  (assert-eq "Planted K5 Max-Clique size = 5" 5 (dict-ref clq 'size)))

;; ---- 8. Scheduling (Makespan & Job-Shop) + General Metaheuristics (SA, Tabu, GA, LNS) ----
(display "[8/8] Scheduling (Makespan, Job-Shop SA/SAT) & general Metaheuristics (SA/Tabu/GA/LNS)...\n")
;; Parallel machines: jobs (4 5 6 7 8) on 2 machines -> sum=30, optimal makespan=15 ({7,8} & {4,5,6})!
(let ((ms-milp (co.makespan-schedule '(4 5 6 7 8) 2 'method 'milp))
      (ms-sa   (co.makespan-schedule '(4 5 6 7 8) 2 'method 'sa 'steps 1000))
      (ms-lpt  (co.makespan-schedule '(4 5 6 7 8) 2 'method 'lpt)))
  (assert-near "Makespan MILP exact = 15" 15.0 (dict-ref ms-milp 'makespan) 1e-5)
  (assert-near "Makespan SA = 15"         15.0 (dict-ref ms-sa 'makespan) 1e-5)
  (assert-true "Makespan LPT <= 17 (4/3 bound)" (<= (dict-ref ms-lpt 'makespan) 17.0)))

;; Classic OR-Tools 3x3 Job-Shop Scheduling benchmark -> optimal makespan = 11!
(let* ((jssp-jobs '(((0 . 3) (1 . 2) (2 . 2))
                    ((0 . 2) (2 . 1) (1 . 4))
                    ((1 . 4) (2 . 3))))
       (js-sat (co.job-shop-solve jssp-jobs 'method 'sat))
       (js-sa  (co.job-shop-solve jssp-jobs 'method 'sa 'steps 1500)))
  (assert-eq "Job-Shop SAT exact makespan = 11" 11 (dict-ref js-sat 'makespan))
  (assert-eq "Job-Shop SA finds optimal 11"     11 (dict-ref js-sa 'makespan)))

;; General GA (binary OneMax minimization: sum(1 - x_i) -> 0) & permutation sorting minimization
(let* ((ga-bin (co.genetic-algorithm
                 (lambda (v)
                   (let ((s 0))
                     (for* (i 0 (vector-length v)) (setq s (+ s (- 1 (vector-ref v i)))))
                     s))
                 'mode 'binary 'dim 16 'pop-size 40 'generations 80 'seed 42))
       (ga-perm (co.genetic-algorithm
                  (lambda (v)
                    (let ((inv 0) (n (vector-length v)))
                      (for* (i 0 n)
                        (for* (j (+ i 1) n)
                          (when (> (vector-ref v i) (vector-ref v j)) (setq inv (+ inv 1)))))
                      inv))
                  'mode 'permutation 'dim 8 'pop-size 40 'generations 80 'seed 42))
       (tb-gen (co.tabu-search
                 (vector 0 0 0 0 0 0)
                 (lambda (v)
                   (let ((s 0))
                     (for* (i 0 6) (setq s (+ s (- 1 (vector-ref v i)))))
                     s))
                 (lambda (v)
                   (let ((nbs '()))
                     (for* (i 0 6)
                       (let ((nv (vector-ref v i))
                             (c  (make-vector 6 0)))
                         (for* (k 0 6) (vector-set! c k (vector-ref v k)))
                         (vector-set! c i (- 1 nv))
                         (setq nbs (cons (cons i c) nbs))))
                     nbs))
                 'max-iters 30 'tenure 4))
       (lns-gen (co.large-neighborhood-search
                  (vector 0 0 0 0 0 0 0 0)
                  (lambda (v)
                    (let ((s 0))
                      (for* (i 0 8) (setq s (+ s (- 1 (vector-ref v i)))))
                      s))
                  (lambda (v)
                    (let ((c (make-vector 8 0)))
                      (for* (i 0 8) (vector-set! c i (vector-ref v i)))
                      (vector-set! c (co.%co-randint 8) -1)
                      c))
                  (lambda (v)
                    (let ((c (make-vector 8 0)))
                      (for* (i 0 8)
                        (vector-set! c i (if (= (vector-ref v i) -1) 1 (vector-ref v i))))
                      c))
                  'iters 60 'seed 42)))
  (assert-near "GA Binary OneMax reaches 0" 0.0 (dict-ref ga-bin 'energy) 1e-9)
  (assert-near "GA Permutation reaches 0 inversions" 0.0 (dict-ref ga-perm 'energy) 1e-9)
  (assert-near "General Tabu Search reaches 0" 0.0 (dict-ref tb-gen 'energy) 1e-9)
  (assert-near "General LNS reaches 0" 0.0 (dict-ref lns-gen 'energy) 1e-9))

(display (format "\n=== CombOpt Tests Complete: ~a passed, ~a failed ===\n" *tests-passed* *tests-failed*))
(when (> *tests-failed* 0) (exit 1))
