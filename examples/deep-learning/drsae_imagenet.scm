;; ============================================================================
;; examples/deep-learning/drsae_imagenet.scm
;; Convolutional Discriminative Recurrent Sparse Auto-Encoder (DrSAE) on ImageNet
;; ============================================================================
;;
;; Implements a Convolutional DrSAE inspired by Rolfe & LeCun (ICLR 2013,
;; arXiv:1301.3775, "Discriminative Recurrent Sparse Auto-Encoders") trained on
;; real ImageNet-1k streaming Parquet shards (`~/Data/imagenet-1k`), with the
;; convolutional sparse feature map regularized by `jepa.SparseStdRegularizer`
;; (Garrido et al., arXiv:2601.05230):
;;
;;   1. Feedforward Convolutional Drive:
;;        B_e = W_e * X                                  [B, C, H/s, W/s]
;;   2. Unrolled Recurrent LISTA / DrSAE Sparse Encoder (K iterations, shared weights):
;;        Z^(0)   = h_theta(B_e)
;;        Z^(t+1) = h_theta(B_e + S * Z^(t))             (t = 0 .. K-1)
;;      where:
;;        - `S` is a convolutional lateral explaining-away operator (`Conv2d C->C, k=3`)
;;        - `h_theta` is non-negative ReLU shrinkage `ReLU(a - theta)` (DrSAE default)
;;          or symmetric soft-thresholding `sign(a) * ReLU(|a| - theta)` (`--shrinkage soft`)
;;          with learnable positive per-channel thresholds `theta = softplus(theta_raw) > 0`
;;   3. Linear Convolutional Dictionary Decoder (`D`, unit-L2 projected filters):
;;        X_hat = D^T * Z^(K) + b_d                      [B, 3, H, W]
;;   4. Discriminative Linear Classification Head (`W_c`):
;;        logits = W_c([mean_hw(Z_disc), max_hw(Z_disc)]) -> num_classes
;;   5. Combined Objective:
;;        L = MSE(X_hat, X) + cls_weight * CE(logits, y) + SparseStdRegularizer(Z^(K))
;;      where `SparseStdRegularizer` (spatial-mode `'flatten-tokens`) enforces L1
;;      sparsity across spatial code vectors while keeping every dictionary channel's
;;      batch standard deviation >= gamma (= 1.0), eliminating dead filters!
;;
;; Usage:
;;   ./litorch examples/deep-learning/drsae_imagenet.scm --smoke-test
;;   ./litorch examples/deep-learning/drsae_imagenet.scm --num-classes 10 --max-train 2048 --max-val 256 --epochs 4
;;   ./litorch examples/deep-learning/drsae_imagenet.scm --code-channels 192 --iters 5 --shrinkage soft --l1-weight 0.25
;;   ./litorch examples/deep-learning/drsae_imagenet.scm --cls-weight 0.0   ; pure unsupervised Conv-DrSAE

(import "nnlib")
(load "lib/nnlib/data_imagenet.scm")
(import "jepa" as 'jepa)
(import "plot" as 'plt)

;; ==================== CLI Argument Parsing ====================

(define (cli-flag? flag)
  (and (member flag *args*) #t))

(define (cli-opt flag default)
  (let ((tail (member flag *args*)))
    (if (and tail (not (null? (cdr tail))))
        (cadr tail)
        default)))

(define (cli-num flag default)
  (let ((v (cli-opt flag #f)))
    (if v (string->number v) default)))

(define *smoke?*       (cli-flag? "--smoke-test"))
(define *force-cpu?*   (cli-flag? "--cpu"))
(define *root*         (cli-opt "--root" "~/Data/imagenet-1k"))
(define *epochs*       (inexact->exact (cli-num "--epochs" (if *smoke?* 3 6))))
(define *batch-size*   (inexact->exact (cli-num "--batch-size" 32)))
(define *image-size*   (inexact->exact (cli-num "--image-size" 128)))
(define *code-ch*      (inexact->exact (cli-num "--code-channels" 128)))
(define *kernel-size*  (inexact->exact (cli-num "--kernel-size" 12)))
(define *stride*       (inexact->exact (cli-num "--stride" 4)))
(define *iters*        (inexact->exact (cli-num "--iters" 4)))
(define *shrinkage*    (string->symbol (cli-opt "--shrinkage" "relu"))) ;; 'relu | 'soft
(define *disc-frac*    (cli-num "--disc-frac" 1.0)) ;; fraction of code channels fed to classifier
(define *num-classes*  (inexact->exact (cli-num "--num-classes" (if *smoke?* 10 100))))
(define *max-train*    (inexact->exact (cli-num "--max-train" (if *smoke?* 1536 4096))))
(define *max-val*      (inexact->exact (cli-num "--max-val" (if *smoke?* 192 512))))
(define *workers*      (inexact->exact (cli-num "--workers" 6)))
(define *lr*           (cli-num "--lr" 0.003))
(define *cls-weight*   (cli-num "--cls-weight" 0.25))
(define *l1-weight*    (cli-num "--l1-weight" 0.20))
(define *std-weight*   (cli-num "--std-weight" 5.0))
(define *gamma*        (cli-num "--gamma" 1.0))
(define *hinge-kind*   (string->symbol (cli-opt "--hinge" "squared-hinge")))
(define *norm-dict?*   (not (cli-flag? "--no-norm-dict")))
(define *seed*         (inexact->exact (cli-num "--seed" 42)))

(torch-manual-seed! *seed*)

(define *device*
  (cond
    (*force-cpu?* 'cpu)
    ((torch-cuda-available?) 'cuda)
    ((torch-xpu-available?) 'xpu)
    (else 'cpu)))

(define (fmt x digits)
  (let* ((s  (expt 10.0 digits))
         (v  (inexact->exact (round (* (abs x) s))))
         (ip (quotient v (inexact->exact s)))
         (fp (remainder v (inexact->exact s)))
         (fs (let loop ((str (number->string fp)))
               (if (< (string-length str) digits)
                   (loop (string-append "0" str))
                   str))))
    (string-append (if (< x 0.0) "-" "") (number->string ip) "." fs)))

(define (tensor->list1d t)
  (let* ((c ((tensor-to (t 'detach) 'cpu) 'reshape '(-1)))
         (n (c 'size 0)))
    (let lp ((i 0) (acc '()))
      (if (>= i n) (reverse acc)
          (lp (+ i 1) (cons ((c 'select 0 i) 'item) acc))))))

;; ==================== Convolutional DrSAE Architecture (arXiv:1301.3775) ====================

(define-class ConvDrSAE (Module)
  "Convolutional Discriminative Recurrent Sparse Auto-Encoder (Rolfe & LeCun, arXiv:1301.3775).
Combines:
  - Feedforward convolutional drive `W_e * X` (`enc-conv`)
  - Shared-weight recurrent lateral explaining-away operator `S * Z^(t)` (`lat-conv`)
    unrolled for `iters` steps with learnable per-channel positive shrinkage thresholds `theta`
  - Linear convolutional dictionary decoder `D^T * Z^(K) + b_d` (`dec-conv`) with
    optional unit-L2 dictionary filter normalization (`project-dictionary!`)
  - Discriminative linear classifier head (`cls-head`) over pooled sparse codes"
  (fields code-channels kernel-size stride pad iters shrinkage disc-channels num-classes
          enc-conv lat-conv dec-conv cls-head theta-raw)

  (constructor (in-ch c-dim k-sz st n-iters n-cls . opts)
    (let ((shr 'relu)
          (dfr 1.0)
          (dev 'cpu))
      (let lp ((xs opts))
        (when (and (pair? xs) (pair? (cdr xs)))
          (cond ((eq? (car xs) 'shrinkage) (set! shr (cadr xs)))
                ((eq? (car xs) 'disc-frac) (set! dfr (cadr xs)))
                ((eq? (car xs) 'device)    (set! dev (cadr xs))))
          (lp (cddr xs))))
      (let* ((p  (// (- k-sz st) 2))
             (dc (max 1 (min c-dim (inexact->exact (round (* c-dim dfr))))))
             ;; Initialize lateral inhibition S with small weights so recurrent unrolling starts stable
             (lc (Conv2d c-dim c-dim 3 1 1 'bias #f 'device dev))
             (dc-conv (ConvTranspose2d c-dim in-ch k-sz st p 0 'bias #t 'device dev))
             ;; Positive shrinkage threshold theta = softplus(theta-raw), initialized around 0.2
             (tr (tensor-requires-grad!
                   ((tensor-full (list 1 c-dim 1 1) -1.5) 'to dev)
                   #t)))
        (no-grad
          (let ((lw (field lc 'weight)))
            (lw 'copy! (lw 'mul 0.1))))
        (setq code-channels c-dim
              kernel-size   k-sz
              stride        st
              pad           p
              iters         n-iters
              shrinkage     shr
              disc-channels dc
              num-classes   n-cls
              device        dev
              enc-conv      (Conv2d in-ch c-dim k-sz st p 'bias #f 'device dev)
              lat-conv      lc
              dec-conv      dc-conv
              cls-head      (Linear (* 2 dc) n-cls 'device dev)
              theta-raw     tr)
        (self 'project-dictionary!))))

  (method (own-parameters) (list theta-raw))
  (method (move-own-parameters! dev)
    (setq theta-raw (tensor-requires-grad! ((theta-raw 'detach) 'to dev) #t))
    self)
  (method (submodules) (list enc-conv lat-conv dec-conv cls-head))

  (method (project-dictionary!)
    "Project each convolutional dictionary filter D_c [3, k, k] onto the unit L2 ball
(as in Rolfe & LeCun 2013 Sec. 2.2) so the decoder cannot trivially scale up to cheat L1."
    (no-grad
      (let* ((w    (field dec-conv 'weight)) ;; [C, 3, k, k]
             (wf   (w 'reshape (list code-channels -1)))
             (nrm  ((((wf 'mul wf) 'sum 1 #t) 'add 1e-8) 'sqrt))
             (den  (nn-relu (nrm 'sub 1.0)))
             (sc   ((den 'add 1.0) 'reshape (list code-channels 1 1 1))))
        (w 'copy! (w 'div sc))))
    self)

  (method (%shrink a theta)
    (if (eq? shrinkage 'soft)
        ;; Two-sided soft-thresholding: sign(a) * max(0, |a| - theta)
        (let* ((pos (nn-relu (a 'sub theta)))
               (neg (nn-relu ((a 'neg) 'sub theta))))
          (pos 'sub neg))
        ;; Non-negative DrSAE shrinkage (Rolfe & LeCun 2013): max(0, a - theta)
        (nn-relu (a 'sub theta))))

  (method (encode-trace x)
    "Run K unrolled DrSAE/LISTA recurrent iterations and return list of codes `(Z^(0) ... Z^(K))`:
  Z^(0)   = h_theta(B_e)
  Z^(t+1) = h_theta(0.5 * Z^(t) + 0.5 * B_e + S * Z^(t))
The damped identity skip `0.5 * Z^(t)` prevents period-2 oscillation and mirrors ISTA's
`S = I - (1/L) D^T D` explaining-away dynamics."
    (let* ((drive (enc-conv x))
           (theta (nn-softplus theta-raw))
           (z0    (self '%shrink drive theta)))
      (let loop ((t 0) (z z0) (trace (list z0)))
        (if (>= t iters)
            (reverse trace)
            (let* ((pre   (((z 'mul 0.5) 'add (drive 'mul 0.5)) 'add (lat-conv z)))
                   (z-nxt (self '%shrink pre theta)))
              (loop (+ t 1) z-nxt (cons z-nxt trace)))))))

  (method (encode x)
    (let ((tr (self 'encode-trace x)))
      (list-ref tr (- (length tr) 1))))

  (method (decode z)
    (dec-conv z))

  (method (classify z)
    ;; Concatenate global average-pool and global max-pool over discriminative sparse channels
    (let* ((zd   (if (< disc-channels code-channels) (z 'slice 1 0 disc-channels) z))
           (zavg ((zd 'mean 3) 'mean 2))                     ;; [B, dc]
           (zmax (car ((car (zd 'max 3)) 'max 2)))           ;; [B, dc]
           (feat (tensor-cat (list zavg zmax) 1)))           ;; [B, 2*dc]
      (cls-head feat)))

  (method (forward x)
    (let* ((z      (self 'encode x))
           (x-hat  (self 'decode z))
           (logits (self 'classify z)))
      (list x-hat logits z))))

;; ==================== Metrics & ImageNet DataLoaders ====================

(define (count-topk-correct logits targets k)
  (let* ((kk   (min k (cadr (logits 'shape))))
         (topi (cadr (tensor-topk logits kk -1 #t)))
         (tgt  (targets 'unsqueeze 1))
         (hit  ((tensor-eq topi tgt) 'any -1)))
    (((hit 'to 'float32) 'sum) 'item)))

(define filter-classes (if (< *num-classes* 1000) *num-classes* 0))

(define train-loader
  (ImageNetLoader 'root *root* 'split 'train
                  'batch-size *batch-size* 'image-size *image-size*
                  'augment #t 'shuffle #t 'normalize #t
                  'num-classes filter-classes 'max-samples *max-train*
                  'workers *workers* 'prefetch 4 'seed *seed* 'device *device*))

(define val-loader
  (ImageNetLoader 'root *root* 'split 'val
                  'batch-size *batch-size* 'image-size *image-size*
                  'augment #f 'shuffle #f 'normalize #t
                  'num-classes filter-classes 'max-samples *max-val*
                  'workers *workers* 'prefetch 4 'seed *seed* 'device *device*))

(define model
  (ConvDrSAE 3 *code-ch* *kernel-size* *stride* *iters* *num-classes*
             'shrinkage *shrinkage* 'disc-frac *disc-frac* 'device *device*))

;; SparseStdRegularizer operates on 5D State [B, T=1, C, H', W'] with 'flatten-tokens,
;; treating every spatial location (b, h, w) as a C-dimensional sparse code vector!
(define code-reg
  (jepa.SparseStdRegularizer
    'l1-weight    *l1-weight*
    'std-weight   *std-weight*
    'gamma        *gamma*
    'hinge        *hinge-kind*
    'spatial-mode 'flatten-tokens))

(define optimizer (optim-adamw (model 'parameters) *lr* 0.9 0.999 1e-8 1e-4))
(define sched     (CosineLRScheduler *lr* (* *lr* 0.05) 0 (max *epochs* 1)))

(println "====================================================================================================")
(println "  Convolutional DrSAE (Rolfe & LeCun, arXiv:1301.3775) + SparseStdRegularizer on ImageNet-1k")
(println (format "  device=~a | img=~ax~a | C=~a | k=~a s=~a | iters=~a (~a) | classes=~a | params=~a"
                 *device* *image-size* *image-size* *code-ch* *kernel-size* *stride*
                 *iters* *shrinkage* *num-classes* (model 'num-parameters)))
(println (format "  cls-w=~a | l1-w=~a | std-w=~a | gamma=~a | hinge=~a | norm-dict?=~a"
                 *cls-weight* *l1-weight* *std-weight* *gamma* *hinge-kind* *norm-dict?*))
(println "====================================================================================================")
(println "Ep | TrLoss | Recon  | ClsCE  | CodeL1 | StdHng | ValRec | ValTop1 | ValTop5 | Spars% | MinStd | Time")
(println "---+--------+--------+--------+--------+--------+--------+---------+---------+--------+--------+-----")

;; ==================== Validation Helper ====================

(define (evaluate-drsae)
  (model 'eval!)
  (no-grad
    (let ((total 0) (rec-s 0.0) (ce-s 0.0) (c1 0.0) (c5 0.0)
          (l1-s 0.0) (sp-s 0.0) (z-sample #f) (x-sample #f) (xh-sample #f)
          (trace-sp #f))
      (val-loader 'for-each
        (lambda (x y)
          (let* ((b      (car (x 'shape)))
                 (trace  (model 'encode-trace x))
                 (z      (list-ref trace (- (length trace) 1)))
                 (x-hat  (model 'decode z))
                 (logits (model 'classify z))
                 (diff   (x-hat 'sub x))
                 (rec    (((diff 'mul diff) 'mean) 'item))
                 (ce     ((nn-cross-entropy logits y) 'item))
                 (l1v    (((z 'abs) 'mean) 'item))
                 (spv    ((((< (z 'abs) 0.05) 'to 'float32) 'mean) 'item)))
            (when (not x-sample)
              (set! x-sample  (x 'to 'cpu))
              (set! xh-sample (x-hat 'to 'cpu))
              (set! z-sample  (z 'to 'cpu))
              (set! trace-sp
                (map (lambda (zk)
                       (* 100.0 ((((< (zk 'abs) 0.05) 'to 'float32) 'mean) 'item)))
                     trace)))
            (setq total (+ total b)
                  rec-s (+ rec-s (* rec b))
                  ce-s  (+ ce-s  (* ce b))
                  l1-s  (+ l1-s  (* l1v b))
                  sp-s  (+ sp-s  (* spv b))
                  c1    (+ c1 (count-topk-correct logits y 1))
                  c5    (+ c5 (count-topk-correct logits y 5))))))
      ;; Compute per-channel batch std across spatial tokens of sample batch [B, C, H', W']
      (let* ((z5     (z-sample 'unsqueeze 1)) ;; [B, 1, C, H', W']
             (B      (z-sample 'size 0))
             (C      (z-sample 'size 1))
             (H      (z-sample 'size 2))
             (W      (z-sample 'size 3))
             (perm   ((((z-sample 'transpose 1 2) 'transpose 2 3) 'contiguous) 'reshape (list (* B H W) C)))
             (mu     (perm 'mean 0 #t))
             (zc     (perm 'sub mu))
             (var    (((zc 'mul zc) 'sum 0) 'div (exact->inexact (max 1 (- (* B H W) 1)))))
             (sd     ((var 'add 1e-4) 'sqrt))
             (min-sd ((sd 'min) 'item))
             (avg-sd ((sd 'mean) 'item))
             (d      (make-dict)))
        (dict-set! d 'val-recon (/ rec-s (max total 1)))
        (dict-set! d 'val-ce    (/ ce-s  (max total 1)))
        (dict-set! d 'val-l1    (/ l1-s  (max total 1)))
        (dict-set! d 'val-sp    (* 100.0 (/ sp-s (max total 1))))
        (dict-set! d 'top1      (* 100.0 (/ c1 (max total 1))))
        (dict-set! d 'top5      (* 100.0 (/ c5 (max total 1))))
        (dict-set! d 'min-std   min-sd)
        (dict-set! d 'mean-std  avg-sd)
        (dict-set! d 'comp-stds (tensor->list1d sd))
        (dict-set! d 'z-flat    perm)
        (dict-set! d 'x-sample  x-sample)
        (dict-set! d 'xh-sample xh-sample)
        (dict-set! d 'trace-sp  trace-sp)
        (dict-set! d 'total     total)
        d))))

;; ==================== Training Loop ====================

(define t-global (time-ms))
(define last-val #f)

(for (ep 1 *epochs*)
  (model 'train!)
  (sched 'step! optimizer (- ep 1))
  (let ((ep-t0 (time-ms))
        (nb 0) (s-tot 0.0) (s-rec 0.0) (s-ce 0.0) (s-l1 0.0) (s-std 0.0))
    (train-loader 'for-each
      (lambda (x y)
        (optim-zero-grad! optimizer)
        (let* ((out    (model x))
               (x-hat  (list-ref out 0))
               (logits (list-ref out 1))
               (z      (list-ref out 2)) ;; [B, C, H', W']
               (diff   (x-hat 'sub x))
               (rec    ((diff 'mul diff) 'mean))
               (ce     (if (> *cls-weight* 0.0)
                           (nn-cross-entropy logits y)
                           (tensor 0.0 'device *device*)))
               ;; Wrap [B, C, H', W'] as 5D State [B, 1, C, H', W'] for SparseStdRegularizer!
               (z-st   (jepa.State 'code z))
               (rd     (code-reg 'loss-dict z-st))
               (rl     (dict-ref rd 'loss))
               (tot    ((rec 'add (ce 'mul *cls-weight*)) 'add rl)))
          (tot 'backward!)
          (clip-grad-norm! (model 'parameters) 5.0)
          (optim-step! optimizer)
          (when *norm-dict?* (model 'project-dictionary!))
          (setq nb    (+ nb 1)
                s-tot (+ s-tot (tot 'item))
                s-rec (+ s-rec (rec 'item))
                s-ce  (+ s-ce  (ce 'item))
                s-l1  (+ s-l1  ((dict-ref rd 'l1-loss) 'item))
                s-std (+ s-std ((dict-ref rd 'std-loss) 'item))))))
    (let* ((val (evaluate-drsae))
           (dt  (/ (- (time-ms) ep-t0) 1000.0)))
      (set! last-val val)
      (println (format "~a/~a | ~a | ~a | ~a | ~a | ~a | ~a |  ~a% |  ~a% | ~a% | ~a | ~as"
                       ep *epochs*
                       (fmt (/ s-tot (max nb 1)) 4)
                       (fmt (/ s-rec (max nb 1)) 4)
                       (fmt (/ s-ce  (max nb 1)) 4)
                       (fmt (/ s-l1  (max nb 1)) 4)
                       (fmt (/ s-std (max nb 1)) 4)
                       (fmt (dict-ref val 'val-recon) 4)
                       (fmt (dict-ref val 'top1) 1)
                       (fmt (dict-ref val 'top5) 1)
                       (fmt (dict-ref val 'val-sp) 1)
                       (fmt (dict-ref val 'min-std) 3)
                       (fmt dt 1))))))

(let ((tr-sp (dict-ref last-val 'trace-sp)))
  (println (format "\nSummary (~as, val=~a imgs): Recon MSE=~a | Top-1=~a% | Top-5=~a% | Sparsity(|z|<0.05)=~a% | Min/Mean Std=~a/~a"
                   (fmt (/ (- (time-ms) t-global) 1000.0) 1)
                   (dict-ref last-val 'total)
                   (fmt (dict-ref last-val 'val-recon) 4)
                   (fmt (dict-ref last-val 'top1) 2)
                   (fmt (dict-ref last-val 'top5) 2)
                   (fmt (dict-ref last-val 'val-sp) 1)
                   (fmt (dict-ref last-val 'min-std) 3)
                   (fmt (dict-ref last-val 'mean-std) 3)))
  (println (format "Recurrent LISTA/DrSAE sparsity across iterations t=0..~a: ~a%"
                   *iters* (map (lambda (v) (fmt v 1)) tr-sp))))

;; ==================== Build RGB Visual Grids ====================

(define (make-rgb-grid imgs nrows ncols pad-px)
  ;; imgs: [N, 3, H, W] CPU tensor in [0, 1] -> [H_tot, W_tot, 3] RGB tensor
  (let ((rows '()))
    (for* (r 0 nrows)
      (let ((cols '()))
        (for* (c 0 ncols)
          (let* ((idx (+ (* r ncols) c))
                 (im  (imgs 'select 0 idx)) ;; [3, H, W]
                 (p   (nn-pad im (list pad-px pad-px pad-px pad-px) 'constant 0.08)))
            (set! cols (append cols (list p)))))
        (set! rows (append rows (list (tensor-cat cols 2))))))
    (let ((grid-chw (tensor-cat rows 1))) ;; [3, H_tot, W_tot]
      (((grid-chw 'transpose 0 1) 'transpose 1 2) 'contiguous))))

;; Panel 1: 6 ImageNet Val Originals (top) vs. ConvDrSAE Reconstructions (bottom)
(define recon-rgb
  (no-grad
    (let* ((n-show (min 6 ((dict-ref last-val 'x-sample) 'size 0)))
           (orig   (imagenet-unnormalize ((dict-ref last-val 'x-sample)  'slice 0 0 n-show)))
           (rec    (imagenet-unnormalize ((dict-ref last-val 'xh-sample) 'slice 0 0 n-show)))
           (both   ((tensor-cat (list orig rec) 0) 'clamp 0.0 1.0)))
      (make-rgb-grid both 2 n-show 2))))

;; Panel 2: 64 Learned Convolutional RGB Dictionary Filters D [C, 3, k, k] (8x8 grid)
(define dict-rgb
  (no-grad
    (let* ((w0    (((field (field model 'dec-conv) 'weight) 'detach) 'to 'cpu)) ;; [C, 3, k, k]
           (n-f   (min 64 *code-ch*))
           (sub   (w0 'slice 0 0 n-f))
           ;; Contrast-normalize each filter independently to [0, 1] for crisp RGB visualization
           (fmin  (car ((sub 'reshape (list n-f -1)) 'min 1 #t)))
           (fmax  (car ((sub 'reshape (list n-f -1)) 'max 1 #t)))
           (span  ((fmax 'sub fmin) 'add 1e-6))
           (norm  ((sub 'sub (fmin 'reshape (list n-f 1 1 1)))
                   'div (span 'reshape (list n-f 1 1 1)))))
      (make-rgb-grid (norm 'clamp 0.0 1.0) 8 8 1))))

;; Panel 3: Subsampled Code Activations for Histogram
(define code-hist-vals
  (no-grad
    (let* ((zf   ((dict-ref last-val 'z-flat) 'reshape '(-1)))
           (sub  ((zf 'slice 0 0 (min 30000 (zf 'size 0))) 'clamp -4.0 6.0)))
      (tensor->list1d sub))))

;; ==================== Render 4-Panel Dark-Theme Scientific Figure ====================
(plt.use-style 'dark)
(define fa   (plt.subplots 2 2 'figsize '(14.0 9.2) 'dpi 100))
(define fig  (car fa))
(define axes (cadr fa))
(define r0   (car axes))
(define r1   (cadr axes))

;; Panel 1: ImageNet RGB Originals vs. Reconstructions
(let ((ax (list-ref r0 0)))
  (ax 'imshow recon-rgb)
  (ax 'set-title! (format "1. ImageNet Val Originals (top) vs. ConvDrSAE Reconstructions — MSE=~a"
                          (fmt (dict-ref last-val 'val-recon) 4)))
  (ax 'set-xlabel! "Held-out ImageNet-1k validation images")
  (ax 'set-ylabel! "Orig / Recon"))

;; Panel 2: Learned Convolutional RGB Dictionary Filters D
(let ((ax (list-ref r0 1)))
  (ax 'imshow dict-rgb)
  (ax 'set-title! (format "2. Learned ~ax~a RGB Convolutional Dictionary Filters (64/~a)"
                          *kernel-size* *kernel-size* *code-ch*))
  (ax 'set-xlabel! "Unit-norm linear decoder atoms D_c")
  (ax 'set-ylabel! "8x8 filter bank"))

;; Panel 3: Sparse Code Activation Histogram
(let ((ax (list-ref r1 0)))
  (ax 'hist code-hist-vals 'bins 55 'color "#4cc9f0" 'alpha 0.85
            'label (format "Sparsity(|z|<0.05)=~a% | L1=~a | iters=~a"
                           (fmt (dict-ref last-val 'val-sp) 1)
                           (fmt (dict-ref last-val 'val-l1) 3)
                           *iters*))
  (ax 'set-title! (format "3. ConvDrSAE Sparse Code Distribution (~a shrinkage)" *shrinkage*))
  (ax 'set-xlabel! "Sparse code activation z_c(h, w)")
  (ax 'set-ylabel! "Count")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-right))

;; Panel 4: Per-Channel Batch Std vs. Threshold gamma
(let* ((ax   (list-ref r1 1))
       (stds (dict-ref last-val 'comp-stds))
       (xs   (let lp ((i 0) (acc '()))
               (if (>= i *code-ch*) (reverse acc) (lp (+ i 1) (cons (* 1.0 i) acc)))))
       (thr  (map (lambda (_) *gamma*) xs)))
  (ax 'bar xs stds 'color "#06d6a0" 'alpha 0.85 'label "Per-filter spatial-batch std")
  (ax 'plot xs thr 'lw 2.2 'color "#ef476f" 'label (format "Threshold gamma = ~a (0 dead filters)" *gamma*))
  (ax 'set-title! (format "4. Per-Channel Std (min=~a, mean=~a) | Val Top-1=~a% Top-5=~a%"
                          (fmt (dict-ref last-val 'min-std) 2)
                          (fmt (dict-ref last-val 'mean-std) 2)
                          (fmt (dict-ref last-val 'top1) 1)
                          (fmt (dict-ref last-val 'top5) 1)))
  (ax 'set-xlabel! "Dictionary channel c")
  (ax 'set-ylabel! "Batch standard deviation")
  (ax 'grid! #t)
  (ax 'legend 'loc 'lower-right))

(fig 'suptitle! (format "Convolutional DrSAE (arXiv:1301.3775) + SparseStdRegularizer on ImageNet-1k (~ax~a, C=~a, K=~a)"
                        *image-size* *image-size* *code-ch* *iters*))

(if *smoke?*
    (begin
      (fig 'savefig "/tmp/drsae_imagenet.png")
      (println "[drsae_imagenet] Saved /tmp/drsae_imagenet.png"))
    (fig 'show 'controls? #t 'block? #t))
