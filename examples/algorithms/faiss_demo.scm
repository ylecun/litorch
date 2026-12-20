;; examples/algorithms/faiss_demo.scm — Meta FAISS Vector Search & Clustering Benchmark in LiTorch
;;
;; Demonstrates:
;;   1. Vector similarity search benchmark on 20,000 64-D embeddings comparing:
;;        - Exact `FaissFlatL2` (ground truth)
;;        - `FaissIVFFlat` (inverted file, nprobe=8 & nprobe=16)
;;        - `FaissIVFPQ` (compressed Product Quantization)
;;        - `FaissHNSW` (graph-based ANN, efSearch=64)
;;        - Factory `"OPQ16_64,IVF128,PQ16"` (Optimized Product Quantization!)
;;   2. Fast SIMD/OpenMP `FaissKMeans` clustering on 10,000 vectors.
;;   3. Neural Embedding Retrieval: encode items with a PyTorch `nnlib` MLP,
;;      index with `FaissIDMap` + `FaissHNSW` (Cosine), query & delete by custom ID!
;;
;; Usage:
;;   ./litorch examples/algorithms/faiss_demo.scm

(import "faiss")
(import "nnlib")

(torch-manual-seed! 42)

(define (pad-r s w)
  (let loop ((cur s))
    (if (>= (string-length cur) w) cur (loop (string-append cur " ")))))

(define (fmt1 x) (/ (round (* x 10.0)) 10.0))
(define (fmt2 x) (/ (round (* x 100.0)) 100.0))

(println (format "=== LiTorch x Meta FAISS ~a (OpenMP threads: ~a) ==="
                 (faiss-version) (faiss-num-threads)))

;; ==================== 1. ANN Index Benchmark (20,000 x 64-D) ====================

(define D  64)
(define NB 20000)
(define NQ 200)
(define K  10)

;; Generate clustered realistic embeddings (40 Gaussian clusters in R^64)
(println (format "\nGenerating ~a clustered ~a-D float32 database vectors & ~a queries..." NB D NQ))
(define centers ((tensor-randn (list 40 D)) 'mul 2.5))
(define db-cids (tensor-randint 0 40 (list NB) 'dtype 'int64))
(define q-cids  (tensor-randint 0 40 (list NQ) 'dtype 'int64))
(define xb ((centers 'index-select 0 db-cids) 'add ((tensor-randn (list NB D)) 'mul 0.8)))
(define xq ((centers 'index-select 0 q-cids)  'add ((tensor-randn (list NQ D)) 'mul 0.8)))

;; Ground-truth exact L2 search
(define flat (FaissFlatL2 D))
(define t-flat-b0 (time-ms))
(flat 'add! xb)
(define t-flat-b (- (time-ms) t-flat-b0))
(define t-flat-s0 (time-ms))
(define gt-res (flat 'search xq K))
(define t-flat-s (- (time-ms) t-flat-s0))
(define gt-I (cadr gt-res))

(println "\n=== 1. Vector Search Benchmark (20,000 x 64-D, 200 queries, Top-10) ===")
(println "Index                        | Build (ms) | Search (ms) | QPS      | Recall@10")
(println "-----------------------------+------------+-------------+----------+----------")
(println (format "~a | ~a | ~a | ~a | 100.0%"
                 (pad-r "FlatL2 (Exact)" 28)
                 (pad-r (format "~a" (fmt1 t-flat-b)) 10)
                 (pad-r (format "~a" (fmt1 t-flat-s)) 11)
                 (pad-r (format "~a" (inexact->exact (round (/ (* NQ 1000.0) (max 0.05 t-flat-s))))) 8)))

(define (bench-index label idx needs-train?)
  (let ((t0 (time-ms)))
    (when needs-train? (idx 'train! xb))
    (idx 'add! xb)
    (let* ((tb (- (time-ms) t0))
           (ts0 (time-ms))
           (res (idx 'search xq K))
           (ts (- (time-ms) ts0))
           (rec (* 100.0 (faiss-recall@k (cadr res) gt-I)))
           (qps (inexact->exact (round (/ (* NQ 1000.0) (max 0.05 ts))))))
      (println (format "~a | ~a | ~a | ~a | ~a%"
                       (pad-r label 28)
                       (pad-r (format "~a" (fmt1 tb)) 10)
                       (pad-r (format "~a" (fmt1 ts)) 11)
                       (pad-r (format "~a" qps) 8)
                       (fmt1 rec))))))

(bench-index "IVF128,Flat (nprobe=8)"    (FaissIVFFlat D 128 'nprobe 8) #t)
(bench-index "IVF128,Flat (nprobe=24)"   (FaissIVFFlat D 128 'nprobe 24) #t)
(bench-index "IVF128,SQ8 (nprobe=16)"    ((FaissIndex D "IVF128,SQ8") 'set-nprobe! 16) #t)
(bench-index "IVF128,PQ16x8 (nprobe=16)" (FaissIVFPQ D 128 16 'nbits 8 'nprobe 16) #t)
(bench-index "HNSW32 (efSearch=64)"      (FaissHNSW D 'M 32 'ef-search 64) #f)

;; ==================== 2. Fast FAISS K-Means Clustering ====================

(println "\n=== 2. Fast SIMD/OpenMP K-Means (10,000 x 64-D -> 40 clusters) ===")
(let* ((t0 (time-ms))
       (km (FaissKMeans 40 'niter 20))
       (_  (km 'fit! (xb 'narrow 0 0 10000)))
       (dt (- (time-ms) t0)))
  (println (format "Trained 40 centroids in ~a ms | objective=~a | centroids shape=~a"
                   (fmt1 dt) (fmt1 (field km 'objective)) ((field km 'centroids) 'shape))))

;; ==================== 3. PyTorch Neural Embedding Retrieval + Custom IDs ====================

(println "\n=== 3. PyTorch Neural Encoder + FaissIDMap(FaissFlatCosine) ===")
(let* ((encoder (Sequential (Linear 16 64) (ReLU) (Linear 64 32)))
       (raw-docs (tensor-randn '(1000 16)))
       (doc-ids  (tensor-arange 10000 11000 1 'dtype 'int64))
       (embs     (no-grad (encoder raw-docs)))
       (store    (FaissIDMap (FaissFlatCosine 32))))
  (store 'add-with-ids! embs doc-ids)
  (let* ((q-emb (no-grad (encoder (raw-docs 'select 0 42))))
         (res   (store 'search q-emb 3))
         (D3    (car res))
         (I3    (cadr res)))
    (println (format "Query doc #10042 -> top-3 IDs: ~a | cosine sims: ~a"
                     (I3 '->list) (map fmt2 (D3 '->list))))
    (store 'remove-ids! (tensor '(10042) 'dtype 'int64))
    (let ((res2 (store 'search q-emb 3)))
      (println (format "After deleting #10042 -> top-3 IDs: ~a (ntotal=~a)"
                       ((cadr res2) '->list) (store 'ntotal))))))
