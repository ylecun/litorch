;; ============================================================================
;; packages/graph/core.scm — Graph / DiGraph Data Structures & Generators
;; ============================================================================
;;
;; NetworkX-inspired weighted/attributed `Graph` (undirected) and `DiGraph`
;; (directed) classes supporting symbol, string, or integer nodes, PyTorch
;; Tensor bridges (adjacency, Laplacian, normalized GCN adjacency, PyG
;; `edge-index`), and classic graph generators (Karate Club, Petersen,
;; Erdős–Rényi, Barabási–Albert, Watts–Strogatz, grids, cycles, stars).

;; ==================== Seeded PRNG & Helpers ====================

(define *gr-rng-state* 246813579)

(define (graph-seed! s)
  "Seed the graph package PRNG for reproducible random graphs and layouts."
  (setq *gr-rng-state* (max 1 (modulo (inexact->exact (abs (round s))) 2147483647)))
  *gr-rng-state*)

(define (%gr-rand)
  (setq *gr-rng-state* (modulo (* *gr-rng-state* 48271) 2147483647))
  (/ (* 1.0 *gr-rng-state*) 2147483647.0))

(define (%gr-randint n)
  (if (<= n 1) 0 (min (- n 1) (inexact->exact (floor (* (%gr-rand) n))))))

(define (%gr-parse-kw opts)
  (let ((d (make-dict)))
    (let lp ((xs opts))
      (when (and (pair? xs) (pair? (cdr xs)))
        (dict-set! d (car xs) (cadr xs))
        (lp (cddr xs))))
    d))

;; Canonical string key for any node (symbol, string, or integer) so LiTorch dicts
;; work uniformly with zero type errors!
(define (%gr-key u)
  (cond ((string? u) (string-append "s:" u))
        ((symbol? u) (string-append "y:" (symbol->string u)))
        ((integer? u) (string-append "i:" (format "~a" u)))
        (else (string-append "o:" (format "~a" u)))))

(define (%gr-sort-by lst key-fn)
  (let ms ((xs lst))
    (let ((len (length xs)))
      (if (<= len 1) xs
          (let* ((mid (quotient len 2))
                 (l (let lp ((i 0) (s xs) (a '())) (if (>= i mid) (reverse a) (lp (+ i 1) (cdr s) (cons (car s) a)))))
                 (r (let lp ((i 0) (s xs)) (if (>= i mid) s (lp (+ i 1) (cdr s))))))
            (let mg ((a (ms l)) (b (ms r)) (ac '()))
              (cond ((null? a) (append (reverse ac) b))
                    ((null? b) (append (reverse ac) a))
                    ((<= (key-fn (car a)) (key-fn (car b))) (mg (cdr a) b (cons (car a) ac)))
                    (else (mg a (cdr b) (cons (car b) ac))))))))))

;; ==================== Graph & DiGraph Classes ====================

(define-class Graph ()
  "Undirected weighted/attributed graph (NetworkX-style).
Nodes may be symbols, strings, or integers. Edges carry a numeric `'weight` (default 1.0) plus optional attributes!
Usage:
  (define g (Graph))
  (g 'add-edge! 'A 'B 2.5)
  (g 'add-edge! 'B 'C 'weight 1.2)
  (g 'neighbors 'B)         ; => (A C)
  (g 'adjacency-matrix)     ; => [N, N] float64 PyTorch Tensor"
  (fields
    (directed? #f)
    (node-order '())       ; list of canonical keys in insertion order
    (key->node #f)         ; dict: key -> original node object
    (node-attrs #f)        ; dict: key -> attr dict
    (adj #f)               ; dict: u-key -> dict(v-key -> edge-attr-dict)
    (in-adj #f))           ; dict: v-key -> dict(u-key -> edge-attr-dict) (for DiGraph)

  (constructor args
    (let ((cfg (if (pair? args) (%gr-parse-kw args) (make-dict))))
      (setq directed?  (not (not (dict-ref cfg 'directed? #f)))
            node-order '()
            key->node  (make-dict)
            node-attrs (make-dict)
            adj        (make-dict)
            in-adj     (make-dict))))

  (method (directed?) directed?)

  (method (has-node? u)
    (dict-has? key->node (%gr-key u)))

  (method (add-node! u . attrs)
    "Add node `u` (if absent) with optional `'key val` attributes."
    (let ((ku (%gr-key u)))
      (unless (dict-has? key->node ku)
        (setq node-order (append node-order (list ku)))
        (dict-set! key->node ku u)
        (dict-set! node-attrs ku (make-dict))
        (dict-set! adj ku (make-dict))
        (dict-set! in-adj ku (make-dict)))
      (when (pair? attrs)
        (let ((ad (dict-ref node-attrs ku)))
          (let lp ((xs attrs))
            (when (and (pair? xs) (pair? (cdr xs)))
              (dict-set! ad (car xs) (cadr xs))
              (lp (cddr xs)))))))
    self)

  (method (add-nodes! lst)
    (for-each (lambda (u) (self 'add-node! u)) lst)
    self)

  (method (node-attr u key . rest)
    (let ((ku (%gr-key u))
          (def (if (pair? rest) (car rest) #f)))
      (if (dict-has? node-attrs ku)
          (dict-ref (dict-ref node-attrs ku) key def)
          def)))

  (method (set-node-attr! u key val)
    (self 'add-node! u)
    (dict-set! (dict-ref node-attrs (%gr-key u)) key val)
    self)

  (method (add-edge! u v . rest)
    "Add edge `(u, v)` with optional weight (positional number or `'weight w` + extra attrs). Auto-adds nodes."
    (self 'add-node! u)
    (self 'add-node! v)
    (let* ((ku (%gr-key u))
           (kv (%gr-key v))
           (ed (make-dict)))
      (cond
        ((null? rest) (dict-set! ed 'weight 1.0))
        ((number? (car rest))
         (dict-set! ed 'weight (* 1.0 (car rest)))
         (let lp ((xs (cdr rest)))
           (when (and (pair? xs) (pair? (cdr xs)))
             (dict-set! ed (car xs) (cadr xs))
             (lp (cddr xs)))))
        (else
         (dict-set! ed 'weight 1.0)
         (let lp ((xs rest))
           (when (and (pair? xs) (pair? (cdr xs)))
             (dict-set! ed (car xs) (if (eq? (car xs) 'weight) (* 1.0 (cadr xs)) (cadr xs)))
             (lp (cddr xs))))))
      (dict-set! (dict-ref adj ku) kv ed)
      (dict-set! (dict-ref in-adj kv) ku ed)
      (unless directed?
        (dict-set! (dict-ref adj kv) ku ed)
        (dict-set! (dict-ref in-adj ku) kv ed)))
    self)

  (method (add-edges! edge-list)
    "Add a list of edges `'((u v) (u v w) ...)`."
    (for-each (lambda (e) (apply self 'add-edge! e)) edge-list)
    self)

  (method (has-edge? u v)
    (let ((ku (%gr-key u)) (kv (%gr-key v)))
      (and (dict-has? adj ku) (dict-has? (dict-ref adj ku) kv))))

  (method (edge-weight u v . rest)
    (let ((ku (%gr-key u)) (kv (%gr-key v))
          (def (if (pair? rest) (car rest) #f)))
      (if (and (dict-has? adj ku) (dict-has? (dict-ref adj ku) kv))
          (dict-ref (dict-ref (dict-ref adj ku) kv) 'weight 1.0)
          def)))

  (method (edge-attr u v key . rest)
    (let ((ku (%gr-key u)) (kv (%gr-key v))
          (def (if (pair? rest) (car rest) #f)))
      (if (and (dict-has? adj ku) (dict-has? (dict-ref adj ku) kv))
          (dict-ref (dict-ref (dict-ref adj ku) kv) key def)
          def)))

  (method (remove-edge! u v)
    (let ((ku (%gr-key u)) (kv (%gr-key v)))
      (when (dict-has? adj ku)    (dict-delete! (dict-ref adj ku) kv))
      (when (dict-has? in-adj kv) (dict-delete! (dict-ref in-adj kv) ku))
      (unless directed?
        (when (dict-has? adj kv)    (dict-delete! (dict-ref adj kv) ku))
        (when (dict-has? in-adj ku) (dict-delete! (dict-ref in-adj ku) kv))))
    self)

  (method (remove-node! u)
    (let ((ku (%gr-key u)))
      (when (dict-has? key->node ku)
        (for-each (lambda (kv) (dict-delete! (dict-ref in-adj kv) ku))
                  (dict-keys (dict-ref adj ku)))
        (for-each (lambda (kv) (dict-delete! (dict-ref adj kv) ku))
                  (dict-keys (dict-ref in-adj ku)))
        (dict-delete! key->node ku)
        (dict-delete! node-attrs ku)
        (dict-delete! adj ku)
        (dict-delete! in-adj ku)
        (setq node-order (filter (lambda (k) (not (string=? k ku))) node-order))))
    self)

  (method (nodes)
    "Return list of all nodes in insertion order."
    (map (lambda (k) (dict-ref key->node k)) node-order))

  (method (num-nodes) (length node-order))

  (method (neighbors u)
    "Return list of out-neighbors of `u` (all adjacent nodes for undirected `Graph`)."
    (let ((ku (%gr-key u)))
      (if (dict-has? adj ku)
          (map (lambda (kv) (dict-ref key->node kv)) (dict-keys (dict-ref adj ku)))
          '())))

  (method (out-neighbors u) (self 'neighbors u))

  (method (in-neighbors u)
    "Return list of predecessors (in-neighbors) of `u`."
    (let ((ku (%gr-key u)))
      (if (dict-has? in-adj ku)
          (map (lambda (kv) (dict-ref key->node kv)) (dict-keys (dict-ref in-adj ku)))
          '())))

  (method (neighbors-with-weights u)
    "Return list of `(v . weight)` pairs for all outgoing edges from `u`."
    (let ((ku (%gr-key u)))
      (if (dict-has? adj ku)
          (let ((nbrs (dict-ref adj ku)))
            (map (lambda (kv) (cons (dict-ref key->node kv) (dict-ref (dict-ref nbrs kv) 'weight 1.0)))
                 (dict-keys nbrs)))
          '())))

  (method (degree u)
    (let ((ku (%gr-key u)))
      (if (dict-has? adj ku)
          (if directed?
              (+ (length (dict-keys (dict-ref adj ku)))
                 (length (dict-keys (dict-ref in-adj ku))))
              (length (dict-keys (dict-ref adj ku))))
          0)))

  (method (out-degree u)
    (let ((ku (%gr-key u)))
      (if (dict-has? adj ku) (length (dict-keys (dict-ref adj ku))) 0)))

  (method (in-degree u)
    (let ((ku (%gr-key u)))
      (if (dict-has? in-adj ku) (length (dict-keys (dict-ref in-adj ku))) 0)))

  (method (edges)
    "Return list of `(u v weight)` triples (undirected edges listed once)."
    (let ((out '()) (seen (make-dict)))
      (for-each
        (lambda (ku)
          (let ((u (dict-ref key->node ku))
                (nbrs (dict-ref adj ku)))
            (for-each
              (lambda (kv)
                (let* ((v  (dict-ref key->node kv))
                       (w  (dict-ref (dict-ref nbrs kv) 'weight 1.0))
                       (ek (if (or directed? (string<? ku kv) (string=? ku kv))
                               (string-append ku "|" kv)
                               (string-append kv "|" ku))))
                  (when (or directed? (not (dict-has? seen ek)))
                    (dict-set! seen ek #t)
                    (setq out (cons (list u v w) out)))))
              (dict-keys nbrs))))
        node-order)
      (reverse out)))

  (method (num-edges) (length (self 'edges)))

  (method (copy)
    (let ((g2 (if directed? (DiGraph) (Graph))))
      (for-each (lambda (u) (g2 'add-node! u)) (self 'nodes))
      (for-each (lambda (e) (g2 'add-edge! (car e) (cadr e) (caddr e))) (self 'edges))
      g2))

  (method (reverse-graph)
    "Return a new `DiGraph` with all edge directions reversed."
    (let ((g2 (if directed? (DiGraph) (Graph))))
      (for-each (lambda (u) (g2 'add-node! u)) (self 'nodes))
      (for-each (lambda (e) (g2 'add-edge! (cadr e) (car e) (caddr e))) (self 'edges))
      g2))

  (method (subgraph keep-nodes)
    "Return induced subgraph containing only `keep-nodes` and edges between them."
    (let ((keep (make-dict))
          (g2   (if directed? (DiGraph) (Graph))))
      (for-each (lambda (u) (dict-set! keep (%gr-key u) #t) (when (self 'has-node? u) (g2 'add-node! u)))
                keep-nodes)
      (for-each (lambda (e)
                  (when (and (dict-has? keep (%gr-key (car e)))
                             (dict-has? keep (%gr-key (cadr e))))
                    (g2 'add-edge! (car e) (cadr e) (caddr e))))
                (self 'edges))
      g2))

  ;; ---- PyTorch Tensor & Spectral / GNN Bridges ----

  (method (node->index-dict)
    (let ((d (make-dict)) (i 0))
      (for-each (lambda (k) (dict-set! d k i) (setq i (+ i 1))) node-order)
      d))

  (method (adjacency-matrix)
    "Return `[N, N]` float64 weighted adjacency PyTorch Tensor ordered by `(g 'nodes)`."
    (let* ((N   (length node-order))
           (idx (self 'node->index-dict))
           (A   (tensor-zeros (list N N) 'dtype 'float64)))
      (for-each
        (lambda (ku)
          (let ((i (dict-ref idx ku))
                (nbrs (dict-ref adj ku)))
            (for-each
              (lambda (kv)
                (let ((j (dict-ref idx kv))
                      (w (dict-ref (dict-ref nbrs kv) 'weight 1.0)))
                  (tensor-set! A i j w)))
              (dict-keys nbrs))))
        node-order)
      A))

  (method (laplacian-matrix . opts)
    "Return graph Laplacian `[N, N]` float64 Tensor: `L = D - A` (or normalized `I - D^(-1/2) A D^(-1/2)` with `'normalized? #t`)."
    (let* ((cfg   (if (pair? opts) (%gr-parse-kw opts) (make-dict)))
           (norm? (dict-ref cfg 'normalized? #f))
           (A     (self 'adjacency-matrix))
           (N     (car (A 'shape)))
           (deg   (tensor-sum A 1)))
      (if norm?
          (let* ((inv-sq (tensor-where (> deg 1e-12)
                                       (/ 1.0 (tensor-sqrt (+ deg 1e-12)))
                                       (tensor-zeros (list N) 'dtype 'float64)))
                 (An     (* (* (inv-sq 'view (list N 1)) A) (inv-sq 'view (list 1 N)))))
            (- (tensor-eye N 'dtype 'float64) An))
          (let ((D (tensor-zeros (list N N) 'dtype 'float64))
                (dl (deg '->list)))
            (for* (i 0 N) (tensor-set! D i i (list-ref dl i)))
            (- D A)))))

  (method (gcn-adjacency)
    "Return Kipf & Welling normalized adjacency `D_hat^(-1/2) (A + I) D_hat^(-1/2)` ready for GNN/GCN layers!"
    (let* ((A      (self 'adjacency-matrix))
           (N      (car (A 'shape)))
           (A-hat  (+ A (tensor-eye N 'dtype 'float64)))
           (d-hat  (tensor-sum A-hat 1))
           (inv-sq (/ 1.0 (tensor-sqrt (+ d-hat 1e-12)))))
      (* (* (inv-sq 'view (list N 1)) A-hat) (inv-sq 'view (list 1 N)))))

  (method (edge-index)
    "Return PyTorch Geometric style `(list src-idx-tensor dst-idx-tensor weight-tensor)` (both directions for undirected)."
    (let* ((idx (self 'node->index-dict))
           (srcs '()) (dsts '()) (ws '()))
      (for-each
        (lambda (ku)
          (let ((i (dict-ref idx ku))
                (nbrs (dict-ref adj ku)))
            (for-each
              (lambda (kv)
                (setq srcs (cons i srcs)
                      dsts (cons (dict-ref idx kv) dsts)
                      ws   (cons (dict-ref (dict-ref nbrs kv) 'weight 1.0) ws)))
              (dict-keys nbrs))))
        node-order)
      (list (tensor (reverse srcs) 'dtype 'int64)
            (tensor (reverse dsts) 'dtype 'int64)
            (tensor (reverse ws)   'dtype 'float64)))))

(define-class DiGraph (Graph)
  "Directed weighted/attributed graph (subclass of `Graph` with `directed? = #t`)."
  (constructor ()
    (super 'init 'directed? #t)))

(define (graph-from-adjacency A . opts)
  "Build a `Graph` or `DiGraph` from an `[N, N]` PyTorch Tensor `A`.
Options: `'directed? #f`, `'node-names #f`, `'threshold 1e-12`."
  (let* ((cfg   (if (pair? opts) (%gr-parse-kw opts) (make-dict)))
         (dir?  (dict-ref cfg 'directed? #f))
         (names (dict-ref cfg 'node-names #f))
         (thr   (* 1.0 (dict-ref cfg 'threshold 1e-12)))
         (At    (tensor-to (A 'detach) 'float64))
         (N     (car (At 'shape)))
         (rows  (At '->list))
         (ns    (or names (let lp ((i 0) (a '())) (if (>= i N) (reverse a) (lp (+ i 1) (cons i a))))))
         (g     (if dir? (DiGraph) (Graph))))
    (g 'add-nodes! ns)
    (for* (i 0 N)
      (let ((row (list-ref rows i)))
        (for* (j (if dir? 0 i) N)
          (let ((w (list-ref row j)))
            (when (> (abs w) thr)
              (g 'add-edge! (list-ref ns i) (list-ref ns j) w))))))
    g))

;; ==================== Classic Graph Generators ====================

(define (complete-graph n)
  "Generate complete graph `K_n` on nodes `0 .. n-1`."
  (let ((g (Graph)))
    (for* (i 0 n) (g 'add-node! i))
    (for* (i 0 n)
      (for* (j (+ i 1) n) (g 'add-edge! i j)))
    g))

(define (path-graph n)
  "Generate path graph `P_n` on nodes `0 .. n-1`."
  (let ((g (Graph)))
    (for* (i 0 n) (g 'add-node! i))
    (for* (i 0 (- n 1)) (g 'add-edge! i (+ i 1)))
    g))

(define (cycle-graph n)
  "Generate cycle graph `C_n` on nodes `0 .. n-1`."
  (let ((g (path-graph n)))
    (when (>= n 3) (g 'add-edge! (- n 1) 0))
    g))

(define (star-graph n)
  "Generate star graph `S_n` with center `0` and leaves `1 .. n`."
  (let ((g (Graph)))
    (g 'add-node! 0)
    (for* (i 1 (+ n 1)) (g 'add-edge! 0 i))
    g))

(define (grid-2d-graph rows cols)
  "Generate 2D `rows x cols` grid graph with integer node IDs `r * cols + c`."
  (let ((g (Graph)))
    (for* (r 0 rows)
      (for* (c 0 cols)
        (let ((id (+ (* r cols) c)))
          (g 'add-node! id)
          (when (< (+ c 1) cols) (g 'add-edge! id (+ id 1)))
          (when (< (+ r 1) rows) (g 'add-edge! id (+ id cols))))))
    g))

(define (petersen-graph)
  "Generate the iconic 10-node, 15-edge 3-regular Petersen graph."
  (let ((g (Graph)))
    (for* (i 0 5)
      (g 'add-edge! i (modulo (+ i 1) 5))
      (g 'add-edge! i (+ i 5))
      (g 'add-edge! (+ i 5) (+ 5 (modulo (+ i 2) 5))))
    g))

(define (karate-club-graph)
  "Generate Zachary's iconic 34-node, 78-edge Karate Club social network (standard community-detection benchmark!)."
  (let ((g (Graph)))
    (g 'add-edges!
       '((0 1) (0 2) (0 3) (0 4) (0 5) (0 6) (0 7) (0 8) (0 10) (0 11) (0 12) (0 13) (0 17) (0 19) (0 21) (0 31)
         (1 2) (1 3) (1 7) (1 13) (1 17) (1 19) (1 21) (1 30)
         (2 3) (2 7) (2 8) (2 9) (2 13) (2 27) (2 28) (2 32)
         (3 7) (3 12) (3 13)
         (4 6) (4 10)
         (5 6) (5 10) (5 16)
         (6 16)
         (8 30) (8 32) (8 33)
         (9 33)
         (13 33)
         (14 32) (14 33)
         (15 32) (15 33)
         (18 32) (18 33)
         (19 33)
         (20 32) (20 33)
         (22 32) (22 33)
         (23 25) (23 27) (23 29) (23 32) (23 33)
         (24 25) (24 27) (24 31)
         (25 31)
         (26 29) (26 33)
         (27 33)
         (28 31) (28 33)
         (29 32) (29 33)
         (30 32) (30 33)
         (31 32) (31 33)
         (32 33)))
    g))

(define (erdos-renyi-graph n p . opts)
  "Generate Erdős–Rényi random graph `G(n, p)` (options: `'directed? #f`, `'seed #f`)."
  (let* ((cfg  (if (pair? opts) (%gr-parse-kw opts) (make-dict)))
         (dir? (dict-ref cfg 'directed? #f))
         (sd   (dict-ref cfg 'seed #f))
         (g    (if dir? (DiGraph) (Graph))))
    (when sd (graph-seed! sd))
    (for* (i 0 n) (g 'add-node! i))
    (for* (i 0 n)
      (for* (j (if dir? 0 (+ i 1)) n)
        (when (and (not (= i j)) (< (%gr-rand) p))
          (g 'add-edge! i j))))
    g))

(define (barabasi-albert-graph n m . opts)
  "Generate Barabási–Albert scale-free preferential-attachment graph (`n` nodes, `m` edges per new node)."
  (let* ((cfg (if (pair? opts) (%gr-parse-kw opts) (make-dict)))
         (sd  (dict-ref cfg 'seed #f))
         (m0  (max 1 (min m (- n 1))))
         (g   (complete-graph (+ m0 1)))
         (stubs '()))
    (when sd (graph-seed! sd))
    (for* (i 0 (+ m0 1))
      (for* (_ 0 m0) (setq stubs (cons i stubs))))
    (for* (u (+ m0 1) n)
      (g 'add-node! u)
      (let ((targets '()) (guard 0))
        (while (and (< (length targets) m0) (< guard (* 20 m0)))
          (let ((cand (list-ref stubs (%gr-randint (length stubs)))))
            (unless (member cand targets)
              (setq targets (cons cand targets))))
          (setq guard (+ guard 1)))
        (for-each (lambda (v)
                    (g 'add-edge! u v)
                    (setq stubs (cons u (cons v stubs))))
                  targets)))
    g))

(define (watts-strogatz-graph n k p . opts)
  "Generate Watts–Strogatz small-world graph (`n` nodes, `k` nearest ring neighbors, rewiring prob `p`)."
  (let* ((cfg (if (pair? opts) (%gr-parse-kw opts) (make-dict)))
         (sd  (dict-ref cfg 'seed #f))
         (hk  (max 1 (quotient k 2)))
         (g   (Graph)))
    (when sd (graph-seed! sd))
    (for* (i 0 n) (g 'add-node! i))
    (for* (i 0 n)
      (for* (d 1 (+ hk 1))
        (g 'add-edge! i (modulo (+ i d) n))))
    ;; Rewire edges with probability p
    (for* (i 0 n)
      (for* (d 1 (+ hk 1))
        (let ((j (modulo (+ i d) n)))
          (when (and (g 'has-edge? i j) (< (%gr-rand) p))
            (let ((w (%gr-randint n)))
              (when (and (not (= w i)) (not (g 'has-edge? i w)))
                (g 'remove-edge! i j)
                (g 'add-edge! i w)))))))
    g))
