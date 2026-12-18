# Meta FAISS Vector Similarity Search & Clustering (`packages/faiss`)

LiTorch provides a native C++17 binding to **Meta's FAISS 1.14+** (`src/faiss_ext.cpp` → `build/liblitorch_faiss.so`) paired with an OOP & functional Scheme wrapper (`packages/faiss`) featuring **direct PyTorch Tensor I/O** (`float32` vectors, `int64` IDs).

---

## Installation & Building

Run the one-command setup script to install `libfaiss` (CPU + OpenBLAS + OpenMP) into `.opt/faiss` and compile `build/liblitorch_faiss.so`:

```bash
./scripts/setup_faiss.sh
```

Or build against a system-installed FAISS (`FAISS_PREFIX=/usr/local` when `.opt/faiss` is absent):

```bash
make faiss
./litorch tests/test_faiss.scm
./litorch examples/algorithms/faiss_demo.scm
```

---

## Quick Start

```scheme
(import "faiss")

;; 1. Exact L2 / Inner-Product / Cosine search
(define idx (FaissFlatCosine 64))          ; auto L2-normalizes + IndexFlatIP
(idx 'add! db-embeddings)                  ; [N, 64] PyTorch Tensor
(let* ((res (idx 'search queries 10))      ; -> (list distances [Q,10] indices [Q,10])
       (D   (car res))
       (I   (cadr res)))
  (println "Top-10 IDs:" I))

;; 2. Fast Graph ANN (HNSW — no training required!)
(define hnsw (FaissHNSW 64 'M 32 'ef-search 64))
(hnsw 'add! db-embeddings)
(hnsw 'search queries 10)

;; 3. Universal FAISS `index_factory` string (IVF, PQ, SQ8, OPQ, PCA, HNSW, IDMap2)
(define pq (FaissIndex 64 "IVF128,SQ8" 'metric 'l2))
(pq 'train! db-embeddings)
(pq 'add! db-embeddings)
(pq 'set-nprobe! 16)
(pq 'save! "/tmp/my_vectors.faiss")
(define loaded (FaissIndex 'load "/tmp/my_vectors.faiss"))

;; 4. Custom IDs & deletions
(define store (FaissIDMap (FaissFlatCosine 64)))
(store 'add-with-ids! db-embeddings custom-int64-ids)
(store 'remove-ids! (tensor '(10042) 'dtype 'int64))

;; 5. Fast SIMD/OpenMP K-Means clustering
(define km (FaissKMeans 40 'niter 20))
(km 'fit! db-embeddings)
(field km 'centroids)                      ; [40, 64] float32 Tensor
(km 'predict queries)                      ; -> (list distances labels)
```

---

## API Summary

- **Index Classes:**
  - `FaissIndex` (universal factory `(FaissIndex dim desc ['metric 'l2])`, `(FaissIndex 'load path)`)
  - `FaissFlatL2`, `FaissFlatIP`, `FaissFlatCosine`
  - `FaissIVFFlat(dim, nlist, ['metric 'l2] ['nprobe 8])`
  - `FaissIVFPQ(dim, nlist, m, ['nbits 8] ['metric 'l2] ['nprobe 8])`
  - `FaissHNSW(dim, ['M 32] ['metric 'l2] ['ef-search 64] ['ef-construction 40])`
  - `FaissIDMap(inner-index)` (`IndexIDMap2` with custom IDs, `remove-ids!`, `reconstruct`)
- **Index Methods:** `'dim`, `'ntotal`, `'trained?`, `'metric`, `'info`, `'train!`, `'add!`, `'add-with-ids!`, `'remove-ids!`, `'reset!`, `'search`, `'range-search`, `'reconstruct`, `'reconstruct-n`, `'set-param!`, `'set-nprobe!`, `'set-ef-search!`, `'save!`.
- **Clustering & Stateless Primitives:** `FaissKMeans`, `faiss-kmeans`, `faiss-knn`, `faiss-pairwise-distances`, `faiss-normalize-l2!`, `faiss-recall@k`, `faiss-num-threads`, `faiss-set-num-threads!`, `faiss-version`.

---

## Demo & Tests
- Benchmark & neural retrieval demo: [`examples/algorithms/faiss_demo.scm`](../examples/algorithms/faiss_demo.scm)
- Automated test suite: [`tests/test_faiss.scm`](../tests/test_faiss.scm)

<!-- doc-nav -->
---

← Previous: [DWIM & PyTorch Translators](translators.md) · [Documentation Index](README.md) · Next: [LiTorch IDE](ide.md) →
