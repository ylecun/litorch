# Graph Theory & Algorithms Package (`packages/graph`)

`packages/graph` provides a **NetworkX-inspired graph library** for LiTorch combining classic discrete graph algorithms with **PyTorch Tensor spectral & GNN bridges** and **`packages/plot` visualization**.

```scheme
(import "graph" as 'gr)
```

Run the 4-panel visual graph showcase (Karate Club spectral communities, PageRank/betweenness centrality, weighted Kruskal MST + Dijkstra shortest path, and Petersen graph DSATUR coloring):
```bash
./litorch examples/algorithms/graph_demo.scm
```

---

## Adding & Removing Nodes and Edges

Both **`(gr.Graph)`** (undirected) and **`(gr.DiGraph)`** (directed) accept symbols (`'A`), strings (`"NYC"`), or integers (`0..33`) as node IDs. Every mutating method (`add-node!`, `add-nodes!`, `set-node-attr!`, `add-edge!`, `add-edges!`, `remove-edge!`, `remove-node!`) returns `self`.

### Method Reference

| Operation | Signature | Behavior |
| :--- | :--- | :--- |
| **Create graph** | `(gr.Graph)` / `(gr.DiGraph)` | Creates an empty undirected (`Graph`) or directed (`DiGraph`) graph. `(gr.Graph 'directed? #t)` is equivalent to `(gr.DiGraph)`. |
| **Add one node** | `(g.add-node! u ['k1 v1 ...])` | Inserts node `u` (preserving insertion order) with optional `'key val` attributes. If `u` already exists, merges/updates the given attributes without duplicating the node. |
| **Add many nodes** | `(g.add-nodes! '(u1 u2 ...))` | Bulk-inserts every node in the list. |
| **Set / get node attr** | `(g.set-node-attr! u key val)`<br>`(g.node-attr u key [default=#f])` | Sets an attribute on `u` (auto-adding `u` if absent) or reads it back. |
| **Add one edge** | `(g.add-edge! u v)`<br>`(g.add-edge! u v weight ['k v ...])`<br>`(g.add-edge! u v 'weight w 'k v ...)` | Adds edge `(u, v)` with default weight `1.0` (or positional/keyword numeric weight + arbitrary attributes). **Auto-adds `u` and `v`** if not already in the graph. Re-adding `(u, v)` replaces its weight/attributes. On undirected `Graph`, both `(u, v)` and `(v, u)` are added; on `DiGraph`, only `u → v`. |
| **Add many edges** | `(g.add-edges! '((u v) (u v w) ...))` | Bulk-adds edges; each element is applied to `add-edge!`, so `(u v)`, `(u v w)`, and `(u v 'weight w 'label "x")` are all supported. |
| **Query edges** | `(g.has-edge? u v)`<br>`(g.edge-weight u v [default=#f])`<br>`(g.edge-attr u v key [default=#f])` | Check edge existence, read numeric weight, or read any custom edge attribute. |
| **Remove an edge** | `(g.remove-edge! u v)` | Removes edge `(u, v)` (both directions on undirected `Graph`; only `u → v` on `DiGraph`) while keeping nodes `u` and `v` in the graph. Safe no-op if the edge or endpoints do not exist. |
| **Remove a node** | `(g.remove-node! u)` | Removes node `u`, its attributes, **and all incident edges** (both incoming and outgoing) from all neighbors' adjacency tables. Safe no-op if `u` is not in the graph. |

### Walkthrough Example (Undirected `Graph` & Directed `DiGraph`)

```scheme
(import "graph" as 'gr)

;; --- 1. Undirected Graph ---
(define g (gr.Graph))

;; Add nodes (individually with attributes, or in bulk)
(g.add-node! 'A 'role "hub" 'pos '(0.0 0.0))
(g.add-nodes! '(B C D))
(g.set-node-attr! 'B 'role "relay")
(g.node-attr 'A 'role)                    ; => "hub"

;; Add edges (unweighted defaults to 1.0, positional weight, or keyword attrs)
(g.add-edge! 'A 'B)                       ; weight = 1.0
(g.add-edge! 'B 'C 2.5 'kind "fiber")     ; weight = 2.5, attr 'kind = "fiber"
(g.add-edge! 'C 'E 'weight 4.0)           ; auto-creates node 'E!
(g.add-edges! '((A D 1.5) (D C 3.0)))     ; bulk add

(g.nodes)                                 ; => (A B C D E)
(g.has-edge? 'C 'B)                       ; => #t  (undirected)
(g.edge-weight 'B 'C)                     ; => 2.5
(g.edge-attr 'B 'C 'kind)                 ; => "fiber"
(g.num-nodes)                             ; => 5
(g.num-edges)                             ; => 5

;; Remove a single edge (nodes B and C remain in the graph)
(g.remove-edge! 'B 'C)
(g.has-edge? 'B 'C)                       ; => #f
(g.has-edge? 'C 'B)                       ; => #f
(g.has-node? 'B)                          ; => #t

;; Remove a node (also removes all incident edges A-D and D-C)
(g.remove-node! 'D)
(g.has-node? 'D)                          ; => #f
(g.has-edge? 'A 'D)                       ; => #f
(g.nodes)                                 ; => (A B C E)
(g.edges)                                 ; => ((A B 1.0) (C E 4.0))

;; Removing missing nodes/edges is a safe no-op:
(g.remove-edge! 'A 'Z)
(g.remove-node! 'Z)

;; --- 2. Directed Graph (DiGraph) ---
(define dg (gr.DiGraph))
(dg.add-edges! '(("S" "A" 3.0) ("A" "B" 2.0) ("B" "A" 1.0)))

(dg.has-edge? "A" "B")                    ; => #t
(dg.out-neighbors "A")                    ; => ("B")
(dg.in-neighbors "A")                     ; => ("B" "S")  (unordered)

;; Removing ("A" "B") leaves the reverse edge ("B" "A") intact:
(dg.remove-edge! "A" "B")
(dg.has-edge? "A" "B")                    ; => #f
(dg.has-edge? "B" "A")                    ; => #t

;; Removing "A" cleans up both incoming ("S"->"A", "B"->"A") and outgoing edges:
(dg.remove-node! "A")
(dg.num-edges)                            ; => 0
```

---

## Core Data Structures & PyTorch Bridges

- **`(gr.Graph)`** (undirected) and **`(gr.DiGraph)`** (directed):
  - Queries & transforms: `has-node?`, `has-edge?`, `edge-weight`, `edge-attr`, `node-attr`, `nodes`, `edges`, `neighbors`, `in-neighbors`, `out-neighbors`, `neighbors-with-weights`, `degree`, `in-degree`, `out-degree`, `num-nodes`, `num-edges`, `copy`, `reverse-graph`, `subgraph`.
  - **PyTorch / GNN Tensor Bridges**:
    - `(g 'adjacency-matrix)` → `[N, N]` float64 PyTorch Tensor.
    - `(g 'laplacian-matrix ['normalized? #f])` → $L = D - A$ or $L_{\text{sym}} = I - D^{-1/2} A D^{-1/2}$.
    - `(g 'gcn-adjacency)` → Kipf & Welling $\tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$ ready for GNN layers.
    - `(g 'edge-index)` → PyTorch Geometric `(list src-idx dst-idx weights)`.
    - `(gr.graph-from-adjacency A ['directed? #f] ['node-names #f])`.
- **Generators**: `complete-graph`, `path-graph`, `cycle-graph`, `star-graph`, `grid-2d-graph`, `petersen-graph`, `karate-club-graph` (34 nodes, 78 edges), `erdos-renyi-graph`, `barabasi-albert-graph`, `watts-strogatz-graph`.

---

## Included Algorithms

| Category | Functions |
| :--- | :--- |
| **Traversals & Connectivity** | `bfs`, `dfs`, `connected-components`, `weakly-connected-components`, `strongly-connected-components` (Tarjan $O(V+E)$), `bridges`, `articulation-points`, `bipartite-coloring`, `is-bipartite?`, `has-cycle?` |
| **DAGs** | `topological-sort` (Kahn's algorithm), `dag-longest-path` (weighted critical path) |
| **Shortest Paths** | `dijkstra` (binary min-heap), `shortest-path`, `astar-search`, `bellman-ford` (negative weights + negative cycle detection), `floyd-warshall` (vectorized PyTorch all-pairs), `diameter`, `average-shortest-path-length` |
| **Minimum Spanning Trees** | `kruskal-mst` (Union-Find w/ path compression + rank), `prim-mst` (binary min-heap) |
| **Flows & Matching** | `max-flow` (Edmonds–Karp $O(VE^2)$), `min-cut` (s-t partition + cut edges), `max-bipartite-matching` (Kuhn augmenting paths) |
| **Coloring, Cliques & Eulerian** | `greedy-coloring` (`'dsatur` & `'largest-first`), `bron-kerbosch-cliques` (pivoting maximal cliques), `is-eulerian?`, `eulerian-path` (Hierholzer) |
| **Centrality & Clustering** | `degree-centrality`, `pagerank` (vectorized PyTorch power iteration), `hits` (Kleinberg Hubs & Authorities), `betweenness-centrality` (Brandes $O(VE)$), `closeness-centrality`, `eigenvector-centrality`, `clustering-coefficient`, `average-clustering`, `triangle-count` ($\text{tr}(A^3)/6$) |
| **Spectral & Communities** | `algebraic-connectivity` (Fiedler $\lambda_2$ & vector via `linalg-eigh`), `spectral-clustering` (Ng–Jordan–Weiss), `label-propagation`, `modularity` (Newman–Girvan $Q$) |
| **Layouts & Plotting** | `spring-layout` (Fruchterman–Reingold), `spectral-layout`, `circular-layout`, `draw-graph` (draws onto any `packages/plot` `Axes`!) |

---

## Quick Example

```scheme
(import "graph" as 'gr)

(define g (gr.karate-club-graph))
(define sc  (gr.spectral-clustering g 2))
(define pr  (gr.pagerank g))
(define mst (gr.kruskal-mst g))
(define sp  (gr.shortest-path g 0 33))

(display (format "Modularity Q = ~a, MST weight = ~a, path 0->33 = ~a\n"
                 (dict-ref sc 'modularity) (dict-ref mst 'weight) (cdr sp)))
```

---

## Automated Tests

```bash
./litorch tests/test_graph.scm
```
