;; ============================================================================
;; tests/test_graph.scm — Automated Test Suite for `packages/graph`
;; ============================================================================

(import "graph" as 'gr)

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

(display "=== Testing packages/graph (Graph Theory & Algorithms) ===\n")

;; ---- 1. Graph / DiGraph, Attributes, Tensor Bridges & Generators ----
(display "[1/8] Graph/DiGraph data structures, PyTorch tensor bridges & generators...\n")
(let ((g (gr.Graph)))
  (g 'add-edge! 'A 'B 2.5)
  (g 'add-edge! 'B 'C 'weight 1.5)
  (g 'set-node-attr! 'A 'role "hub")
  (assert-eq   "num-nodes = 3"           3 (g 'num-nodes))
  (assert-eq   "num-edges = 2"           2 (g 'num-edges))
  (assert-true "has-edge? B A (undir)"   (g 'has-edge? 'B 'A))
  (assert-near "edge-weight A B = 2.5"   2.5 (g 'edge-weight 'A 'B) 1e-9)
  (assert-eq   "node-attr A role = hub"  "hub" (g 'node-attr 'A 'role))
  (let* ((A   (g 'adjacency-matrix))
         (L   (g 'laplacian-matrix))
         (Ag  (g 'gcn-adjacency))
         (g2  (gr.graph-from-adjacency A 'node-names '(A B C))))
    (assert-eq   "adjacency shape (3 3)"   '(3 3) (A 'shape))
    (assert-near "Laplacian row sum = 0"   0.0 (((tensor-abs (tensor-sum L 1)) 'max) 'item) 1e-9)
    (assert-eq   "GCN adj shape (3 3)"     '(3 3) (Ag 'shape))
    (assert-eq   "round-trip num-edges=2"  2 (g2 'num-edges)))
  (g 'remove-edge! 'A 'B)
  (assert-eq   "after remove-edge = 1"   1 (g 'num-edges))
  (g 'remove-node! 'C)
  (assert-eq   "after remove-node = 2"   2 (g 'num-nodes)))

(let ((kc (gr.karate-club-graph))
      (pt (gr.petersen-graph))
      (ba (gr.barabasi-albert-graph 20 2 'seed 7))
      (ws (gr.watts-strogatz-graph 16 4 0.25 'seed 7)))
  (assert-eq "Karate club 34 nodes"  34 (kc 'num-nodes))
  (assert-eq "Karate club 78 edges"  78 (kc 'num-edges))
  (assert-eq "Petersen 10 nodes"     10 (pt 'num-nodes))
  (assert-eq "Petersen 15 edges"     15 (pt 'num-edges))
  (assert-eq "BA 20 nodes"           20 (ba 'num-nodes))
  (assert-eq "WS 16 nodes, 32 edges" 32 (ws 'num-edges)))

;; ---- 2. BFS, DFS, Connected Components, Bridges, Articulation, Bipartite & Cycles ----
(display "[2/8] BFS, DFS, Tarjan SCC/bridges/articulation points, bipartite & cycles...\n")
(let ((g (gr.Graph)))
  ;; Two triangles {0,1,2} and {3,4,5} connected by single bridge (2,3) + isolated {6,7}
  (g 'add-edges! '((0 1) (1 2) (2 0) (2 3) (3 4) (4 5) (5 3) (6 7)))
  (assert-eq   "2 connected components"      2 (length (gr.connected-components g)))
  (assert-eq   "BFS from 0 visits 6 nodes"   6 (length (dict-ref (gr.bfs g 0) 'order)))
  (assert-eq   "DFS from 0 visits 6 nodes"   6 (length (dict-ref (gr.dfs g 0) 'order)))
  (assert-eq   "2 bridges ((2 3) and (6 7))" 2 (length (gr.bridges g)))
  (assert-eq   "2 articulation points (2,3)" 2 (length (gr.articulation-points g)))
  (assert-true "has triangle -> not bipartite" (not (gr.is-bipartite? g)))
  (assert-true "has-cycle? = #t"             (gr.has-cycle? g)))

(assert-true "C_6 is bipartite"     (gr.is-bipartite? (gr.cycle-graph 6)))
(assert-true "C_5 not bipartite"    (not (gr.is-bipartite? (gr.cycle-graph 5))))
(assert-true "P_5 has no cycle"     (not (gr.has-cycle? (gr.path-graph 5))))

;; Tarjan SCC on directed graph with 3 SCCs: {0,1,2}, {3,4}, {5}
(let ((dg (gr.DiGraph)))
  (dg 'add-edges! '((0 1) (1 2) (2 0) (2 3) (3 4) (4 3) (4 5)))
  (assert-eq   "Tarjan finds 3 SCCs"     3 (length (gr.strongly-connected-components dg)))
  (assert-true "DiGraph has cycle"       (gr.has-cycle? dg))
  (assert-eq   "topological-sort on cyclic -> #f" #f (gr.topological-sort dg)))

;; ---- 3. DAG Topological Sort & Weighted Critical Path ----
(display "[3/8] Kahn topological sort & weighted DAG critical path...\n")
(let ((dag (gr.DiGraph)))
  (dag 'add-edges! '((A B 3) (A C 2) (B D 4) (C D 6) (D E 5) (B E 1)))
  (let* ((topo (gr.topological-sort dag))
         (crit (gr.dag-longest-path dag)))
    (assert-eq   "topo has 5 nodes"     5 (length topo))
    (assert-eq   "topo starts with A"   'A (car topo))
    (assert-eq   "topo ends with E"     'E (list-ref topo 4))
    (assert-near "critical path len=13" 13.0 (car crit) 1e-9)
    (assert-eq   "critical path A->C->D->E" '(A C D E) (cdr crit))))

;; ---- 4. Shortest Paths: Dijkstra, A*, Bellman-Ford (negative weights) & Floyd-Warshall ----
(display "[4/8] Dijkstra, A*, Bellman-Ford (negative weights/cycles) & Floyd-Warshall...\n")
(let ((g (gr.Graph)))
  (g 'add-edges! '((S A 4) (S B 2) (B A 1) (A C 5) (B C 8) (B D 10) (C D 2) (D T 3) (C T 6)))
  (let* ((sp (gr.shortest-path g 'S 'T))
         (fw (gr.floyd-warshall g))
         (D  (dict-ref fw 'dist-matrix))
         (idx (g 'node->index-dict)))
    (assert-near "Dijkstra S->T = 13.0"     13.0 (car sp) 1e-9)
    (assert-eq   "Dijkstra path S B A C D T" '(S B A C D T) (cdr sp))
    (assert-near "Floyd-Warshall S->T = 13" 13.0 ((D [(dict-ref idx (gr.%gr-key 'S)) (dict-ref idx (gr.%gr-key 'T))]) 'item) 1e-9)))

;; A* on 6x6 2D grid with Manhattan heuristic!
(let* ((grid (gr.grid-2d-graph 6 6))
       (h    (lambda (u v)
               (+ (abs (- (quotient u 6) (quotient v 6)))
                  (abs (- (modulo u 6)   (modulo v 6))))))
       (res  (gr.astar-search grid 0 35 h)))
  (assert-near "A* 6x6 grid (0->35) = 10" 10.0 (car res) 1e-9)
  (assert-eq   "A* path has 11 nodes"     11   (length (cdr res))))

;; Bellman-Ford with negative edge weights AND negative cycle detection
(let ((dg1 (gr.DiGraph))
      (dg2 (gr.DiGraph)))
  (dg1 'add-edges! '((A B 4) (A C 5) (C B -3) (B D 2)))
  (let ((bf1 (gr.bellman-ford dg1 'A)))
    (assert-true "BF no negative cycle" (not (dict-ref bf1 'negative-cycle?)))
    (assert-near "BF A->D = 4.0 (via C->B=-3)" 4.0 (dict-ref (dict-ref bf1 'dist) (gr.%gr-key 'D)) 1e-9))
  (dg2 'add-edges! '((A B 1) (B C -3) (C A 1)))
  (assert-true "BF detects negative cycle" (dict-ref (gr.bellman-ford dg2 'A) 'negative-cycle?)))

;; ---- 5. Minimum Spanning Trees (Kruskal & Prim agree!) ----
(display "[5/8] Kruskal & Prim Minimum Spanning Trees...\n")
(let ((g (gr.Graph)))
  (g 'add-edges! '((0 1 4) (0 7 8) (1 2 8) (1 7 11) (2 3 7) (2 8 2) (2 5 4)
                   (3 4 9) (3 5 14) (4 5 10) (5 6 2) (6 7 1) (6 8 6) (7 8 7)))
  ;; Classic CLRS 9-node MST example -> exact MST weight = 37!
  (let ((km (gr.kruskal-mst g))
        (pm (gr.prim-mst g)))
    (assert-eq   "Kruskal MST has 8 edges" 8    (length (dict-ref km 'edges)))
    (assert-near "Kruskal CLRS MST = 37"   37.0 (dict-ref km 'weight) 1e-9)
    (assert-near "Prim CLRS MST = 37"      37.0 (dict-ref pm 'weight) 1e-9)))

;; ---- 6. Max-Flow, Min-Cut & Maximum Bipartite Matching ----
(display "[6/8] Edmonds-Karp Max-Flow, Min-Cut & Maximum Bipartite Matching...\n")
(let ((fg (gr.DiGraph)))
  ;; Classic CLRS max-flow network -> exact max-flow = min-cut = 23!
  (fg 'add-edges! '((s v1 16) (s v2 13) (v1 v2 10) (v2 v1 4) (v1 v3 12)
                    (v3 v2 9) (v2 v4 14) (v4 v3 7) (v3 t 20) (v4 t 4)))
  (let ((mf (gr.max-flow fg 's 't))
        (mc (gr.min-cut  fg 's 't)))
    (assert-near "Edmonds-Karp CLRS max-flow = 23" 23.0 (dict-ref mf 'flow-value) 1e-9)
    (assert-near "Min-cut value = 23"              23.0 (dict-ref mc 'cut-value)  1e-9)
    (assert-true "s in S-side of cut"              (not (not (memq 's (dict-ref mc 'S)))))
    (assert-true "t in T-side of cut"              (not (not (memq 't (dict-ref mc 'T)))))))

(let ((bg (gr.Graph)))
  (bg 'add-edges! '((L1 R1) (L1 R2) (L2 R1) (L3 R2) (L3 R3) (L4 R3)))
  (let ((m (gr.max-bipartite-matching bg '(L1 L2 L3 L4) '(R1 R2 R3))))
    (assert-eq "Max bipartite matching size = 3" 3 (length m))))

;; ---- 7. Coloring (DSATUR), Maximal Cliques (Bron-Kerbosch) & Eulerian Paths ----
(display "[7/8] DSATUR coloring, Bron-Kerbosch maximal cliques & Hierholzer Eulerian paths...\n")
(let* ((pt  (gr.petersen-graph))
       (col (gr.greedy-coloring pt 'strategy 'dsatur))
       (cdict (dict-ref col 'colors))
       (valid? #t))
  ;; Petersen graph chromatic number = 3!
  (for-each (lambda (e)
              (when (= (dict-ref cdict (gr.%gr-key (car e)))
                       (dict-ref cdict (gr.%gr-key (cadr e))))
                (setq valid? #f)))
            (pt 'edges))
  (assert-true "Petersen coloring is valid" valid?)
  (assert-true (format "DSATUR colors Petersen in <= 4 colors (got ~a)" (dict-ref col 'num-colors))
               (<= (dict-ref col 'num-colors) 4)))

(let ((cg (gr.Graph)))
  (cg 'add-edges! '((0 1) (1 2) (2 0) (2 3) (3 4) (4 5) (5 3) (4 2)))
  ;; Maximal cliques: {0,1,2}, {2,3,4}, {3,4,5}
  (assert-eq "Bron-Kerbosch finds 3 maximal cliques" 3 (length (gr.bron-kerbosch-cliques cg))))

(let* ((c5 (gr.cycle-graph 5))
       (ep (gr.eulerian-path c5)))
  (assert-true "C_5 is Eulerian"            (gr.is-eulerian? c5))
  (assert-eq   "Hierholzer path len = 6"    6 (length ep))
  (assert-eq   "Circuit starts=ends"        (car ep) (list-ref ep 5)))

;; ---- 8. Centrality (PageRank, HITS, Brandes Betweenness), Spectral Clustering & Communities ----
(display "[8/8] PageRank, HITS, Brandes betweenness, Fiedler & Spectral Clustering on Karate Club...\n")
(let* ((kc   (gr.karate-club-graph))
       (pr   (gr.pagerank kc))
       (pr-s (fold-left (lambda (a p) (+ a (cdr p))) 0.0 pr))
       (bc   (gr.betweenness-centrality kc))
       (ac   (gr.algebraic-connectivity kc))
       (sc   (gr.spectral-clustering kc 2))
       (lp   (gr.label-propagation kc 'seed 42))
       (tc   (gr.triangle-count kc))
       (hits-r (gr.hits (gr.star-graph 5))))
  (assert-near "PageRank sums to 1.0"              1.0 pr-s 1e-6)
  (assert-true "Karate Club Fiedler lambda_2 > 0"  (> (dict-ref ac 'fiedler-value) 0.1))
  (assert-true (format "Karate Club spectral modularity > 0.32 (got ~a)" (dict-ref sc 'modularity))
               (> (dict-ref sc 'modularity) 0.32))
  (assert-true (format "Karate Club label-prop modularity > 0.25 (got ~a)" (dict-ref lp 'modularity))
               (> (dict-ref lp 'modularity) 0.25))
  (assert-eq   "Karate Club exact triangle count = 45" 45 tc)
  ;; On star graph S_5, center node 0 has highest betweenness (= 1.0) and highest authority/hub!
  (let ((bc-star (gr.betweenness-centrality (gr.star-graph 5))))
    (assert-near "Star center betweenness = 1.0" 1.0 (cdr (assoc 0 bc-star)) 1e-6))
  (assert-true "HITS returns hubs & authorities"
               (and (= (length (dict-ref hits-r 'hubs)) 6)
                    (= (length (dict-ref hits-r 'authorities)) 6))))

(display (format "\n=== Graph Tests Complete: ~a passed, ~a failed ===\n" *tests-passed* *tests-failed*))
(when (> *tests-failed* 0)
  (error "test_graph: failures detected"))
