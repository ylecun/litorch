;; examples/deep-learning/imagenet_retrieval_demo.scm — ImageNet-1k Visual Retrieval & AssociativeMemory Demo
;;
;; Combines three LiTorch subsystems on real ImageNet-1k images (~/Data/imagenet-1k):
;;   1. Streaming ImageNet-1k Parquet loader (`lib/nnlib/data_imagenet.scm`)
;;   2. ResNet-18 visual feature extraction on Intel Arc XPU / CUDA / CPU (`lib/nnlib/models.scm`)
;;   3. Meta FAISS (`FaissFlatCosine` / `FaissHNSW`) + Differentiable Key-Value
;;      `AssociativeMemory` (`top-m` FAISS retrieval + end-to-end metric-learning autograd)
;;   4. Optional contact-sheet PNG visualization (`/tmp/imagenet_retrieval_grid.png`)
;;
;; Usage:
;;   ./litorch examples/deep-learning/imagenet_retrieval_demo.scm
;;   ./litorch examples/deep-learning/imagenet_retrieval_demo.scm --model convnext-tiny --num-classes 50 --max-samples 500
;;   ./litorch examples/deep-learning/imagenet_retrieval_demo.scm --model vit-tiny --num-classes 20 --max-samples 400
;;   ./litorch examples/deep-learning/imagenet_retrieval_demo.scm --scratch --smoke-test

(import "nnlib")
(import "faiss")
(import "image")
(load "lib/nnlib/data_imagenet.scm")

;; ==================== CLI Options ====================

(define (cli-flag? flag) (and (member flag *args*) #t))
(define (cli-opt flag def)
  (let ((t (member flag *args*)))
    (if (and t (not (null? (cdr t)))) (cadr t) def)))
(define (cli-num flag def)
  (let ((v (cli-opt flag #f))) (if v (string->number v) def)))

(define *smoke?*       (cli-flag? "--smoke-test"))
(define *scratch?*     (cli-flag? "--scratch"))
(define *pretrained?*  (not *scratch?*))
(define *force-cpu?*   (cli-flag? "--cpu"))
(define *root*         (cli-opt "--root" "~/Data/imagenet-1k"))
(define *model-name*   (cli-opt "--model" "resnet18"))
(define *num-classes*  (cli-num "--num-classes" (if *smoke?* 10 20)))
(define *max-samples*  (cli-num "--max-samples" (if *smoke?* 200 500)))
(define *image-size*   (cli-num "--image-size" (if *pretrained?* 224 128)))
(define *batch-size*   (cli-num "--batch-size" 32))
(define *top-m*        (cli-num "--top-m" 16))
(define *steps*        (cli-num "--steps" (if *smoke?* 25 60)))
(define *out-grid*     (cli-opt "--save-grid" "/tmp/imagenet_retrieval_grid.png"))

(torch-manual-seed! 42)

(define *device*
  (cond
    (*force-cpu?* 'cpu)
    ((torch-cuda-available?) 'cuda)
    ((torch-xpu-available?) 'xpu)
    (else 'cpu)))

(define (fmt-f x dec)
  (let ((p (expt 10 dec)))
    (format "~a" (/ (round (* x p)) p))))

(define (short-name idx)
  (let* ((full (imagenet-class-name idx *root*))
         (n    (string-length full)))
    (let loop ((i 0))
      (cond
        ((>= i n) (if (> n 26) (substring full 0 26) full))
        ((eq? (string-ref full i) #\,) (substring full 0 (min i 26)))
        (else (loop (+ i 1)))))))

;; ==================== 1. Stream ImageNet Validation Images & Extract Features ====================

(println "=== LiTorch ImageNet-1k Visual Retrieval & AssociativeMemory Demo ===")
(println (format "Backbone: ~a~a | Device: ~a | Classes: ~a | Samples: ~a | Img: ~ax~a | top-m: ~a"
                 *model-name* (if *pretrained?* " (HF pretrained)" " (random init)")
                 *device* *num-classes* *max-samples* *image-size* *image-size* *top-m*))

(define backbone
  (if *pretrained?*
      (hf-load-pretrained (string->symbol *model-name*) 'device *device* 'eval? #t)
      (let ((m (ResNet18 'num-classes *num-classes* 'device *device*)))
        (m 'eval!)
        m)))

;; Extract L2-normalized visual embeddings from the pretrained backbone
;; (for random-init `--scratch`, concatenate spatial color grid stats as well)
(define (extract-visual-features x)
  (let* ((xin      (if *pretrained?* (hf-renormalize-from-imagenet x *model-name*) x))
         (res-feat (backbone 'forward-features xin))
         (rf-n     (/ res-feat (+ (tensor-sqrt ((* res-feat res-feat) 'sum -1 #t)) 1e-6))))
    (if *pretrained?*
        rf-n
        (let* ((grid    (nn-adaptive-avg-pool2d x '(4 4)))
               (grid-sq (nn-adaptive-avg-pool2d (* x x) '(4 4)))
               (grid-sd (tensor-sqrt (+ (nn-relu (- grid-sq (* grid grid))) 1e-6)))
               (sp-feat (tensor-cat (list (grid 'flatten 1) (grid-sd 'flatten 1)) 1))
               (sf-n    (/ sp-feat (+ (tensor-sqrt ((* sp-feat sp-feat) 'sum -1 #t)) 1e-6))))
          (tensor-cat (list rf-n sf-n) 1)))))

(define loader
  (ImageNetLoader 'root *root* 'split 'val
                  'batch-size *batch-size* 'image-size *image-size*
                  'augment #f 'shuffle #t 'normalize #t
                  'num-classes *num-classes* 'max-samples *max-samples*
                  'workers 6 'prefetch 4 'seed 42 'device *device*))

(define feat-chunks '())
(define lbl-chunks  '())
(define thumb-chunks '()) ; keep 64x64 RGB thumbnails on CPU for retrieval contact sheet

(let ((t0 (time-ms)))
  (no-grad
    (loader 'for-each
      (lambda (x y)
        (let* ((f  ((extract-visual-features x) 'to 'cpu))
               (th (imagenet-unnormalize ((nn-adaptive-avg-pool2d x '(64 64)) 'to 'cpu))))
          (setq feat-chunks  (cons f feat-chunks)
                lbl-chunks   (cons (y 'to 'cpu) lbl-chunks)
                thumb-chunks (cons th thumb-chunks))))))
  (let* ((all-f (tensor-cat (reverse feat-chunks) 0))
         (all-y (tensor-cat (reverse lbl-chunks) 0))
         (all-t (tensor-cat (reverse thumb-chunks) 0))
         (N     (car (all-f 'shape)))
         (dt    (- (time-ms) t0)))
    (println (format "Extracted ~a x ~a visual embeddings in ~a ms (~a img/s)"
                     N (cadr (all-f 'shape)) (fmt-f dt 1) (fmt-f (/ (* N 1000.0) (max dt 1.0)) 1)))

    ;; Split 75% Gallery (Memory) / 25% Query (Held-Out Validation)
    (let* ((n-gal (inexact->exact (floor (* 0.75 N))))
           (n-qry (- N n-gal))
           (gal-f (all-f 'narrow 0 0 n-gal))
           (gal-y (all-y 'narrow 0 0 n-gal))
           (gal-t (all-t 'narrow 0 0 n-gal))
           (qry-f (all-f 'narrow 0 n-gal n-qry))
           (qry-y (all-y 'narrow 0 n-gal n-qry))
           (qry-t (all-t 'narrow 0 n-gal n-qry))
           (D     (cadr (gal-f 'shape))))

      ;; ==================== 2. FAISS Direct Visual Search ====================
      (println "")
      (println (format "=== 1. FAISS Visual Search (Gallery=~a, Queries=~a, D=~a) ===" n-gal n-qry D))
      (let* ((idx-flat (FaissFlatCosine D))
             (_        (idx-flat 'add! gal-f))
             (t1       (time-ms))
             (sr-flat  (idx-flat 'search qry-f 5))
             (dt-flat  (- (time-ms) t1))
             (idx-hnsw (FaissHNSW D 'M 32 'metric 'cosine 'ef-search 64))
             (_        (idx-hnsw 'add! gal-f))
             (t2       (time-ms))
             (sr-hnsw  (idx-hnsw 'search qry-f 5))
             (dt-hnsw  (- (time-ms) t2))
             (rec      (faiss-recall@k (cadr sr-flat) (cadr sr-hnsw))))
        (println (format "FaissFlatCosine: ~a ms (~a QPS)" (fmt-f dt-flat 2) (fmt-f (/ (* n-qry 1000.0) (max dt-flat 0.01)) 0)))
        (println (format "FaissHNSW32    : ~a ms (~a QPS) | Recall@5 vs Flat = ~a%"
                         (fmt-f dt-hnsw 2) (fmt-f (/ (* n-qry 1000.0) (max dt-hnsw 0.01)) 0)
                         (fmt-f (* 100.0 rec) 1))))

      ;; ==================== 3. Differentiable AssociativeMemory + Metric Learning ====================
      (println "")
      (println (format "=== 2. Differentiable FAISS Top-~a AssociativeMemory (Metric Learning) ===" *top-m*))
      ;; Build one-hot class value matrix V [n-gal, num-classes]
      (let* ((eye-c (tensor-eye *num-classes* 'dtype 'float32))
             (gal-v (nn-embedding gal-y eye-c))            ; [n-gal, C]
             (emb-d 64)
             (proj  (Sequential
                      (Linear D 128)
                      (GELU)
                      (Linear 128 emb-d)))
             ;; Evaluate zero-shot raw-feature AssociativeMemory before training
             (raw-mem (AssociativeMemory 'from-tensors gal-f gal-v
                        'similarity 'cosine 'normalization 'entmax15 'temperature 0.1
                        'top-m *top-m* 'use-faiss #t 'faiss-factory "HNSW32")))

        (define (eval-assoc-acc mem q-emb q-lbl)
          (let* ((probs (mem q-emb))                       ; [Q, C] weighted sum of one-hot class vectors
                 (top1  (cadr (tensor-topk probs 1 -1 #t)))
                 (top5  (cadr (tensor-topk probs (min 5 *num-classes*) -1 #t)))
                 (t1    ((((tensor-eq top1 (q-lbl 'unsqueeze 1)) 'any -1) 'to 'float32) 'mean))
                 (t5    ((((tensor-eq top5 (q-lbl 'unsqueeze 1)) 'any -1) 'to 'float32) 'mean)))
            (list (* 100.0 (t1 'item)) (* 100.0 (t5 'item)))))

        (let ((raw-acc (eval-assoc-acc raw-mem qry-f qry-y)))
          (println (format "Zero-shot raw features (HNSW32 + entmax15): Top-1 = ~a% | Top-5 = ~a%"
                           (fmt-f (car raw-acc) 1) (fmt-f (cadr raw-acc) 1))))

        ;; Now train the metric-learning projection head + AssociativeMemory keys & temperature
        ;; end-to-end with autograd flowing THROUGH FAISS top-m retrieval!
        (let* ((mem (AssociativeMemory n-gal emb-d *num-classes*
                      'similarity 'cosine
                      'normalization 'softmax
                      'temperature 0.15
                      'learnable-temp #t
                      'trainable-keys #f     ; keys come from live projected gallery
                      'trainable-values #f   ; values are exact gallery one-hot labels
                      'top-m *top-m*
                      'use-faiss #t
                      'faiss-factory "Flat"))
               (opt (optim-adamw (append (proj 'parameters) (mem 'parameters)) 0.004 0.9 0.999 1e-8 1e-3)))

          ;; Sync memory keys from current projection
          (define (sync-mem!)
            (no-grad
              (mem 'set-memory! (proj gal-f) gal-v)
              (mem 'rebuild-index!)))

          (sync-mem!)
          (let ((init-acc (no-grad (eval-assoc-acc mem (proj qry-f) qry-y))))
            (println (format "Before metric training: Top-1 = ~a% | Top-5 = ~a%"
                             (fmt-f (car init-acc) 1) (fmt-f (cadr init-acc) 1))))

          ;; Leave-one-out self-retrieval training on gallery + periodic FAISS re-index!
          ;; Uses live projected gallery keys via external differentiable forward for LOO,
          ;; and FAISS top-m index for query inference & fine-tuning.
          (for (step 1 *steps*)
            (opt 'zero-grad!)
            (let* ((z-gal (proj gal-f))                    ; [n-gal, emb-d]
                   ;; Mask self-similarity by training on random mini-batches against FAISS memory
                   (perm  (tensor-randperm n-gal))
                   (half  (quotient n-gal 2))
                   (i-a   (perm 'narrow 0 0 half))
                   (i-b   (perm 'narrow 0 half (- n-gal half)))
                   (za    (nn-embedding i-a z-gal))
                   (zb    (nn-embedding i-b z-gal))
                   (va    (nn-embedding i-a gal-v))
                   (yb    (gal-y 'index-select 0 i-b))
                   ;; Query partition B against partition A using differentiable AssociativeMemory
                   (probs (mem zb za va))                  ; [|B|, C]
                   ;; Cross-entropy on retrieved class distribution: -log(p_true + eps)
                   (p-hit ((probs 'gather 1 (yb 'unsqueeze 1)) 'squeeze 1))
                   (loss  (- 0.0 ((tensor-log (+ p-hit 1e-6)) 'mean))))
              (loss 'backward!)
              (opt 'step!)
              (when (or (= step *steps*) (= (modulo step 20) 0))
                (sync-mem!)
                (let ((acc (no-grad (eval-assoc-acc mem (proj qry-f) qry-y))))
                  (println (format "  Step ~a/~a | loss=~a | temp=~a | Val Top-1=~a% | Top-5=~a%"
                                   step *steps* (fmt-f (loss 'item) 4)
                                   (fmt-f ((mem 'effective-temperature) 'item) 3)
                                   (fmt-f (car acc) 1) (fmt-f (cadr acc) 1)))))))

          ;; ==================== 4. Inspect Sample Retrievals & Save Contact Sheet ====================
          (println "")
          (println "=== 3. Sample Top-5 ImageNet Retrievals (FAISS AssociativeMemory) ===")
          (no-grad
            (let* ((n-show (min 4 n-qry))
                   (q-sub  (proj (qry-f 'narrow 0 0 n-show)))
                   (ret    (mem 'retrieve q-sub))
                   (idxs   (dict-ref ret 'indices))        ; [n-show, top-m]
                   (wts    (dict-ref ret 'weights))        ; [n-show, top-m]
                   (rows   '()))
              (for (qi 0 (- n-show 1))
                (let* ((qlbl ((qry-y 'select 0 qi) 'item))
                       (qrow (qry-t 'select 0 qi))         ; [3, 64, 64]
                       (cells (list qrow))
                       (hits  '()))
                  (for (k 0 4)
                    (let* ((gid  (((idxs 'select 0 qi) 'select 0 k) 'item))
                           (w    (((wts  'select 0 qi) 'select 0 k) 'item))
                           (glbl ((gal-y 'select 0 gid) 'item)))
                      (setq cells (append cells (list (gal-t 'select 0 gid)))
                            hits  (append hits (list (format "~a (~a)" (short-name glbl) (fmt-f w 2)))))))
                  (println (format "  Query #~a [~a] -> ~a" qi (short-name qlbl) hits))
                  ;; Concatenate [Query | Top-1 | Top-2 | Top-3 | Top-4 | Top-5] horizontally
                  (setq rows (append rows (list (tensor-cat cells 2))))))
              (let ((grid (tensor-cat rows 1)))            ; [3, n-show*64, 6*64]
                (img-save! grid *out-grid*)
                (println (format "Saved visual retrieval contact sheet: ~a (~a)" *out-grid* (grid 'shape)))))))))))

(when *smoke?*
  (println "PASS: imagenet_retrieval_demo smoke-test"))
