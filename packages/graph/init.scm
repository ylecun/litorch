;; ============================================================================
;; packages/graph/init.scm — Graph Theory & Algorithms Package (`packages/graph`)
;; ============================================================================
;;
;; NetworkX-style graph package for LiTorch combining classic discrete graph
;; algorithms with PyTorch spectral & GNN tensor bridges!
;;
;; Quick start:
;;   (import "graph" as 'gr)
;;   (define g (gr.karate-club-graph))
;;   (define pr (gr.pagerank g))
;;   (define sc (gr.spectral-clustering g 2))
;;   (define mst (gr.kruskal-mst g))
;;   (define sp (gr.shortest-path g 0 33))
;;   (define L  (g 'laplacian-matrix 'normalized? #t))
;;   (define A-gcn (g 'gcn-adjacency))

(define __doc__ "NetworkX-style graph library & standard graph algorithms: Graph, DiGraph, BFS/DFS, Tarjan SCC/bridges/articulation points, topological sort, Dijkstra/A*/Bellman-Ford/Floyd-Warshall, Kruskal/Prim MST, Edmonds-Karp max-flow/min-cut, bipartite matching, DSATUR coloring, Bron-Kerbosch cliques, Hierholzer Eulerian paths, PageRank, HITS, Brandes betweenness, Fiedler/spectral clustering, label propagation, modularity, spring/spectral layouts & packages/plot drawing.")

(load "core.scm")
(load "algorithms.scm")
(load "spectral.scm")
