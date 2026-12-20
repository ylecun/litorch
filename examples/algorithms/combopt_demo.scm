;; ============================================================================
;; examples/algorithms/combopt_demo.scm — Combinatorial Optimization Showcase
;; ============================================================================
;;
;; Run: ./litorch examples/algorithms/combopt_demo.scm

(import "combopt" as 'co)

(display "=================================================================\n")
(display "  LiTorch `packages/combopt` — Combinatorial Optimization Demo\n")
(display "=================================================================\n\n")

;; 1. Branch-and-Cut MILP (Production Planning)
(display "[1] Branch-and-Cut MILP (`MILPModel` Production Planning):\n")
(let ((m (co.MILPModel 'sense 'max)))
  (m 'add-integer! 'tables 'lb 0 'obj 45)
  (m 'add-integer! 'chairs 'lb 0 'obj 20)
  (m 'add-constraint! '((tables . 8) (chairs . 3)) '<= 48)  ; wood hours
  (m 'add-constraint! '((tables . 2) (chairs . 2)) '<= 17)  ; assembly hours
  (let ((sol (m 'solve)))
    (display (format "  Status=~a  Profit=$~a  Plan=~a  B&B Nodes=~a\n\n"
                     (dict-ref sol 'status) (dict-ref sol 'objective)
                     (dict-ref sol 'values) (dict-ref sol 'nodes)))))

;; 2. QUBO & Goemans-Williamson SDP Max-Cut on Petersen Graph (10 nodes, 15 edges)
(display "[2] Petersen Graph Combinatorial Invariants (SDP, QUBO, MaxSAT, Tomita & SAT):\n")
(let* ((petersen '((0 1) (1 2) (2 3) (3 4) (4 0)
                   (5 7) (7 9) (9 6) (6 8) (8 5)
                   (0 5) (1 6) (2 7) (3 8) (4 9)))
       (mc-ex  (co.max-cut 10 petersen 'method 'exact))
       (mc-sdp (co.max-cut 10 petersen 'method 'gw-sdp))
       (mc-sa  (co.max-cut 10 petersen 'method 'qubo-sa 'num-reads 64 'seed 42))
       (mvc    (co.min-vertex-cover 10 petersen 'method 'maxsat))
       (mis    (co.max-independent-set 10 petersen 'method 'maxsat))
       (clq    (co.max-clique 10 petersen))
       (col    (co.min-graph-coloring 10 petersen)))
  (display (format "  Max-Cut Exact=~a  GW-SDP=~a (SDP bound=~a)  PyTorch QUBO-SA=~a\n"
                   (dict-ref mc-ex 'cut-value)
                   (dict-ref mc-sdp 'cut-value)
                   (dict-ref mc-sdp 'sdp-bound)
                   (dict-ref mc-sa 'cut-value)))
  (display (format "  Min Vertex Cover=~a ~a  Max Independent Set=~a ~a\n"
                   (dict-ref mvc 'size) (dict-ref mvc 'cover)
                   (dict-ref mis 'size) (dict-ref mis 'independent-set)))
  (display (format "  Max Clique=~a ~a  Chromatic Number=~a\n\n"
                   (dict-ref clq 'size) (dict-ref clq 'clique)
                   (dict-ref col 'chromatic-number))))

;; 3. Traveling Salesman Problem Benchmark (12 Cities: Held-Karp vs B&B vs ILS vs ACO)
(display "[3] 12-City Euclidean TSP Benchmark (Exact Held-Karp vs B&B vs ILS vs ACO):\n")
(let* ((pts '((0.1 0.2) (0.8 0.1) (0.9 0.5) (0.7 0.9) (0.3 0.85) (0.05 0.6)
              (0.4 0.4) (0.6 0.3) (0.55 0.65) (0.25 0.5) (0.85 0.75) (0.15 0.1)))
       (D   (co.tsp-distance-matrix pts))
       (hk  (co.tsp-solve D 'method 'held-karp))
       (bb  (co.tsp-solve D 'method 'branch-and-bound))
       (ils (co.tsp-solve D 'method 'ils 'seed 7))
       (aco (co.tsp-solve D 'method 'aco 'iters 40 'ants 15 'seed 7)))
  (display (format "  Held-Karp (Exact) : length = ~a  tour = ~a\n" (dict-ref hk 'length) (dict-ref hk 'tour)))
  (display (format "  Branch-and-Bound  : length = ~a\n" (dict-ref bb 'length)))
  (display (format "  ILS (DoubleBridge): length = ~a\n" (dict-ref ils 'length)))
  (display (format "  Ant Colony (ACO)  : length = ~a\n\n" (dict-ref aco 'length))))

;; 4. Knuth's Algorithm X Exact Cover & Hungarian Assignment
(display "[4] Knuth's Algorithm X (Exact Cover) & Hungarian O(n^3) Assignment:\n")
(let ((ec (co.exact-cover-solve
            '(1 2 3 4 5 6 7)
            '((A 1 4 7) (B 1 4) (C 4 5 7) (D 3 5 6) (E 2 3 6 7) (F 2 7))
            'limit 5))
      (hg (co.hungarian-solve '((9 2 7 8) (6 4 3 7) (5 8 1 8) (7 6 9 4)))))
  (display (format "  Knuth DLX Exact Covers : ~a\n" ec))
  (display (format "  Hungarian 4x4 min cost : ~a  assignment = ~a\n\n"
                   (dict-ref hg 'total-cost) (dict-ref hg 'assignment))))

;; 5. Exact SAT-Backed Job-Shop Scheduling (3 Jobs, 3 Machines)
(display "[5] Exact SAT-Backed Job-Shop Scheduling (3 Jobs x 3 Machines):\n")
(let* ((jobs '(((0 . 3) (1 . 2) (2 . 2))
               ((0 . 2) (2 . 1) (1 . 4))
               ((1 . 4) (2 . 3))))
       (sol  (co.job-shop-solve jobs 'method 'sat)))
  (display (format "  Optimal Makespan = ~a\n" (dict-ref sol 'makespan)))
  (for-each (lambda (js) (display (format "  Job schedule (job op mach start end): ~a\n" js)))
            (dict-ref sol 'schedule)))
