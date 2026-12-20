;; packages/combopt/package.scm — Combinatorial Optimization Suite

((name . "combopt")
 (version . "1.0.0")
 (description . "Comprehensive Combinatorial Optimization suite combining exact solvers, PyTorch tensor-accelerated relaxations & parallel annealing, SAT/MaxSAT reductions, and black-box metaheuristics: Two-Phase Simplex LP & Branch-and-Cut MILP (`MILPModel`), QUBO/Ising PyTorch Parallel SA, Parallel Tempering, Tabu Search & Goemans-Williamson SDP Max-Cut, Hungarian O(n^3) assignment, 0/1/bounded/unbounded Knapsack, Bin Packing, TSP (Held-Karp, B&B, 2-Opt/Or-Opt/ILS, SA, ACO), CVRP, Knuth Algorithm X Exact Cover, Weighted Set Cover, Max-Clique, Min-Vertex-Cover, Max-Independent-Set, SAT-backed Min-Graph-Coloring, Job-Shop/Makespan Scheduling, and general SA/Tabu/GA/LNS metaheuristics")
 (entry . "init.scm")
 (dependencies . ("sat"))
 (author . "LiTorch"))
