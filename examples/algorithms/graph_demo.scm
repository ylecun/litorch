;; ============================================================================
;; examples/algorithms/graph_demo.scm — Graph Theory & Algorithms Showcase
;; ============================================================================
;;
;; Visualizes 4 classic graph-theory & spectral algorithms using `packages/graph`
;; and `packages/plot`:
;;   1. Zachary's Karate Club (34 nodes, 78 edges) — Spectral Clustering (2 communities, modularity Q)
;;   2. Zachary's Karate Club — PageRank Centrality heatmap (highlighting Mr. Hi & John A. hubs!)
;;   3. CLRS Weighted Graph — Kruskal Minimum Spanning Tree (weight=37) highlighted in gold
;;   4. Petersen Graph (10 nodes, 15 edges) — DSATUR 3-Coloring on circular/spectral layout
;;
;; Usage:
;;   ./litorch examples/algorithms/graph_demo.scm              ; Print + Interactive Qt 6 plots
;;   ./litorch examples/algorithms/graph_demo.scm --smoke-test ; Print + Save /tmp/graph_demo.png

(import "graph" as 'gr)
(import "plot"  as 'plt)

(define *smoke-test?* (and (member "--smoke-test" *args*) #t))

(display "====================================================================\n")
(display "  LiTorch Graph Theory & Algorithms Showcase (`packages/graph`)\n")
(display "====================================================================\n\n")

;; 1. Karate Club Analysis
(define kc   (gr.karate-club-graph))
(define sc   (gr.spectral-clustering kc 2))
(define pr   (gr.pagerank kc))
(define bc   (gr.betweenness-centrality kc))
(define ac   (gr.algebraic-connectivity kc))
(define kc-pos (gr.spring-layout kc 'iterations 90 'seed 42))

(display (format "[1] Zachary's Karate Club: |V|=~a, |E|=~a, Triangles=~a, Avg Clustering=~a\n"
                 (kc 'num-nodes) (kc 'num-edges) (gr.triangle-count kc)
                 (/ (round (* (gr.average-clustering kc) 1000.0)) 1000.0)))
(display (format "    Fiedler algebraic connectivity lambda_2 = ~a\n"
                 (/ (round (* (dict-ref ac 'fiedler-value) 10000.0)) 10000.0)))
(display (format "    Spectral 2-Community Modularity Q       = ~a\n"
                 (/ (round (* (dict-ref sc 'modularity) 10000.0)) 10000.0)))
(let ((top-pr (gr.%gr-sort-by pr (lambda (p) (- (cdr p))))))
  (display (format "    Top-3 PageRank hubs: ~a\n\n"
                   (map (lambda (p) (cons (car p) (/ (round (* (cdr p) 1000.0)) 1000.0)))
                        (list (list-ref top-pr 0) (list-ref top-pr 1) (list-ref top-pr 2))))))

;; 2. CLRS Weighted Graph — Kruskal MST + Dijkstra Shortest Path
(define clrs (gr.Graph))
(clrs 'add-edges! '((0 1 4) (0 7 8) (1 2 8) (1 7 11) (2 3 7) (2 8 2) (2 5 4)
                    (3 4 9) (3 5 14) (4 5 10) (5 6 2) (6 7 1) (6 8 6) (7 8 7)))
(define mst  (gr.kruskal-mst clrs))
(define sp   (gr.shortest-path clrs 0 4))
(display (format "[2] CLRS Weighted Graph: Kruskal MST weight = ~a (edges=~a), Shortest 0->4 = ~a (cost=~a)\n\n"
                 (dict-ref mst 'weight) (length (dict-ref mst 'edges)) (cdr sp) (car sp)))

;; 3. Petersen Graph — DSATUR Coloring & Diameter
(define pet  (gr.petersen-graph))
(define col  (gr.greedy-coloring pet 'strategy 'dsatur))
(display (format "[3] Petersen Graph: |V|=10, |E|=15, Diameter=~a, DSATUR chromatic colors = ~a\n\n"
                 (gr.diameter pet) (dict-ref col 'num-colors)))

;; 4. Plot 2x2 Visual Graph Gallery using `packages/plot`!
(plt.use-style 'dark)
(define fa   (plt.subplots 2 2 'figsize '(12.6 8.6) 'dpi 100))
(define fig  (car fa))
(define axes (cadr fa))
(define r0   (car axes))
(define r1   (cadr axes))

;; Panel (0,0): Karate Club Spectral Communities
(let ((ax (list-ref r0 0)))
  (gr.draw-graph ax kc 'pos kc-pos 'node-colors (dict-ref sc 'labels) 'node-size 150)
  (ax 'set-title! (format "1. Karate Club — Spectral Communities (Q=~a)"
                          (/ (round (* (dict-ref sc 'modularity) 1000.0)) 1000.0))))

;; Panel (0,1): Karate Club PageRank Centrality
(let ((ax (list-ref r0 1)))
  (gr.draw-graph ax kc 'pos kc-pos 'node-colors pr 'cmap 'inferno 'node-size 165)
  (ax 'colorbar 'label "PageRank")
  (ax 'set-title! "2. Karate Club — PageRank Centrality"))

;; Panel (1,0): CLRS Weighted Graph + Kruskal MST Highlighted
(let* ((ax  (list-ref r1 0))
       (pos (gr.spring-layout clrs 'iterations 90 'seed 7)))
  (gr.draw-graph ax clrs 'pos pos 'highlight-edges (dict-ref mst 'edges) 'node-size 220)
  (ax 'set-title! (format "3. CLRS Weighted Graph — Kruskal MST (w=~a)" (dict-ref mst 'weight))))

;; Panel (1,1): Petersen Graph DSATUR Coloring (concentric inner/outer pentagon layout!)
(let* ((ax  (list-ref r1 1))
       (pos (make-dict)))
  (for* (i 0 5)
    (let ((th (+ 1.5707963 (* 6.2831853 (/ (* 1.0 i) 5.0)))))
      (dict-set! pos (gr.%gr-key i)       (list (cos th) (sin th)))
      (dict-set! pos (gr.%gr-key (+ i 5)) (list (* 0.48 (cos th)) (* 0.48 (sin th))))))
  (gr.draw-graph ax pet 'pos pos 'node-colors (dict-ref col 'node-colors) 'node-size 260)
  (ax 'set-title! (format "4. Petersen Graph — DSATUR ~a-Coloring" (dict-ref col 'num-colors))))

(fig 'suptitle! "LiTorch Graph Theory & Spectral Algorithms (`packages/graph`)")

(if *smoke-test?*
    (begin
      (fig 'savefig "/tmp/graph_demo.png")
      (display "[graph_demo] Saved /tmp/graph_demo.png\n"))
    (fig 'show 'controls? #t 'block? #t))
