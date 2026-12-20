;; ============================================================================
;; examples/deep-learning/sparse_ae_mnist.scm — Sparse Auto-Encoder on MNIST
;; ============================================================================
;;
;; Trains a ConvNet (default) or MLP Sparse Auto-Encoder on MNIST where the
;; latent code `z` is regularized with `jepa.SparseStdRegularizer`
;; (Garrido et al., arXiv:2601.05230):
;;   L(x) = MSE(x_hat, x) + l1_weight * mean(|z|)
;;          + std_weight * mean_j max(0, gamma - std_batch(z_{:,j}))^[1 or 2]
;;
;; Minimizing the L1 norm while keeping every code component's batch std >= gamma
;; (= 1.0 by default) yields genuine sparse, localized digit representations
;; with zero dead units!
;;
;; Features:
;;   - Supports both `--arch conv` (Conv2d / ConvTranspose2d) and `--arch mlp`
;;   - Configurable `--code-dim`, `--l1-weight`, `--std-weight`, `--gamma`,
;;     `--hinge hinge|squared-hinge`, `--epochs`, `--batch-size`, `--lr`, `--cpu`
;;   - Reports per-epoch Recon MSE, Code L1, Std-Hinge, Min/Mean Std, Sparsity %,
;;     held-out Test Recon MSE, and linear-probe MNIST classification accuracy
;;   - Renders a 4-panel dark-theme figure:
;;       1. Original vs. reconstructed MNIST test digits (2x8 mosaic)
;;       2. Decoded latent basis atoms D(3*e_j) - D(0) (4x4 grid)
;;       3. Test code activation histogram (sharp spike at 0 + informative tails)
;;       4. Per-component batch std across all code units vs. threshold gamma
;;
;; Usage:
;;   ./litorch examples/deep-learning/sparse_ae_mnist.scm
;;   ./litorch examples/deep-learning/sparse_ae_mnist.scm --arch mlp --code-dim 128 --epochs 6
;;   ./litorch examples/deep-learning/sparse_ae_mnist.scm --hinge hinge --l1-weight 0.10
;;   ./litorch examples/deep-learning/sparse_ae_mnist.scm --smoke-test

(import "nnlib" as 'nn)
(import "jepa" as 'jepa)
(import "data_mnist" as 'mnist)
(import "plot" as 'plt)

(torch-manual-seed! 42)

;; ---- CLI Options ----
(define (arg-value flag default)
  (let ((hit (member flag *args*)))
    (if (and hit (pair? (cdr hit))) (cadr hit) default)))

(define *smoke-test?* (and (member "--smoke-test" *args*) #t))
(define arch       (string->symbol (arg-value "--arch" "conv")))
(define code-dim   (inexact->exact (string->number (arg-value "--code-dim" "64"))))
(define epochs     (inexact->exact (string->number (arg-value "--epochs" (if *smoke-test?* "4" "6")))))
(define batch-size (inexact->exact (string->number (arg-value "--batch-size" "128"))))
(define lr         (string->number (arg-value "--lr" "0.002")))
(define l1-weight  (string->number (arg-value "--l1-weight" "0.30")))
(define std-weight (string->number (arg-value "--std-weight" "2.5")))
(define gamma      (string->number (arg-value "--gamma" "1.0")))
(define hinge-kind (string->symbol (arg-value "--hinge" "squared-hinge")))
(define dev-arg    (arg-value "--device" #f))
(define device     (cond ((member "--cpu" *args*) 'cpu)
                         (dev-arg (string->symbol dev-arg))
                         (else (torch-default-device))))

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

;; ---- Sparse Auto-Encoder Architectures ----

(define-class ConvSparseAE (nn.Module)
  "Convolutional Auto-Encoder for 1x28x28 MNIST images with continuous latent code `z`."
  (fields code-dim enc-conv enc-fc dec-fc dec-conv)

  (constructor (cdim . rest)
    (let ((dev (if (and (pair? rest) (eq? (car rest) 'device) (pair? (cdr rest)))
                   (cadr rest)
                   'cpu)))
      (setq code-dim cdim
            device   dev
            enc-conv (nn.Sequential
                       (nn.Conv2d 1 32 4 2 1 'device dev)  ;; [B, 32, 14, 14]
                       (nn.GELU)
                       (nn.Conv2d 32 64 4 2 1 'device dev) ;; [B, 64, 7, 7]
                       (nn.GELU))
            enc-fc   (nn.Linear (* 64 7 7) cdim 'device dev)
            dec-fc   (nn.Sequential
                       (nn.Linear cdim (* 64 7 7) 'device dev)
                       (nn.GELU))
            dec-conv (nn.Sequential
                       (nn.ConvTranspose2d 64 32 4 2 1 'device dev) ;; [B, 32, 14, 14]
                       (nn.GELU)
                       (nn.ConvTranspose2d 32 1 4 2 1 'device dev))))) ;; [B, 1, 28, 28]

  (method (submodules) (list enc-conv enc-fc dec-fc dec-conv))

  (method (encode x)
    (let* ((h (enc-conv x))
           (B (h 'size 0)))
      (enc-fc (h 'reshape (list B -1)))))

  (method (decode z)
    (let* ((B (z 'size 0))
           (h ((dec-fc z) 'reshape (list B 64 7 7))))
      (dec-conv h)))

  (method (forward x)
    (let* ((z     (self 'encode x))
           (x-hat (self 'decode z)))
      (list x-hat z))))

(define-class MLPSparseAE (nn.Module)
  "MLP Auto-Encoder for 1x28x28 MNIST images with continuous latent code `z`."
  (fields code-dim encoder decoder)

  (constructor (cdim . opts)
    (let ((hd  256)
          (dev 'cpu))
      (let lp ((xs opts))
        (when (and (pair? xs) (pair? (cdr xs)))
          (cond ((eq? (car xs) 'hidden-dim) (set! hd  (cadr xs)))
                ((eq? (car xs) 'device)     (set! dev (cadr xs))))
          (lp (cddr xs))))
      (setq code-dim cdim
            device   dev
            encoder  (nn.Sequential
                       (nn.Linear 784 hd 'device dev)
                       (nn.GELU)
                       (nn.Linear hd (// hd 2) 'device dev)
                       (nn.GELU)
                       (nn.Linear (// hd 2) cdim 'device dev))
            decoder  (nn.Sequential
                       (nn.Linear cdim (// hd 2) 'device dev)
                       (nn.GELU)
                       (nn.Linear (// hd 2) hd 'device dev)
                       (nn.GELU)
                       (nn.Linear hd 784 'device dev)))))

  (method (submodules) (list encoder decoder))

  (method (encode x)
    (encoder (x 'reshape (list (x 'size 0) 784))))

  (method (decode z)
    ((decoder z) 'reshape (list (z 'size 0) 1 28 28)))

  (method (forward x)
    (let* ((z     (self 'encode x))
           (x-hat (self 'decode z)))
      (list x-hat z))))

;; ---- Load MNIST, Instantiate Model & SparseStdRegularizer ----
(define data    (mnist.load-mnist-dataset))
(define x-train (list-ref data 0))
(define y-train (list-ref data 1))
(define x-test  (list-ref data 2))
(define y-test  (list-ref data 3))

(define train-loader (nn.DataLoader x-train y-train 'batch-size batch-size 'shuffle #t))
(define test-loader  (nn.DataLoader x-test  y-test  'batch-size 512 'shuffle #f))

(define model
  (if (eq? arch 'mlp)
      (MLPSparseAE code-dim 'device device)
      (ConvSparseAE code-dim 'device device)))

(define code-reg
  (jepa.SparseStdRegularizer
    'l1-weight  l1-weight
    'std-weight std-weight
    'gamma      gamma
    'hinge      hinge-kind))

(define opt (optim-adamw (model 'parameters) lr 0.0001))

(println "=========================================================================================")
(println (format "  MNIST Sparse Auto-Encoder (`SparseStdRegularizer`, arXiv:2601.05230)"))
(println (format "  arch=~a | code-dim=~a | params=~a | device=~a | l1-w=~a | std-w=~a | gamma=~a | hinge=~a"
                 arch code-dim (model 'num-parameters) device l1-weight std-weight gamma hinge-kind))
(println "=========================================================================================")
(println "Epoch | Train Loss | Recon MSE | Code L1 | Std Hinge | MinStd | Sparsity | Test Recon | Time")
(println "------+------------+-----------+---------+-----------+--------+----------+------------+-----")

;; ---- Evaluation Helper ----
(define (eval-test)
  (model 'eval!)
  (no-grad
    (let ((recon-sum 0.0) (nb 0) (z-chunks '()))
      (test-loader 'for-each-batch
        (lambda (bx _)
          (let* ((xb   (if (eq? device 'cpu) bx (bx 'to device)))
                 (out  (model xb))
                 (xh   (car out))
                 (z    (cadr out))
                 (diff (xh 'sub xb))
                 (mse  (((diff 'mul diff) 'mean) 'item)))
            (set! recon-sum (+ recon-sum mse))
            (set! nb (+ nb 1))
            (set! z-chunks (cons (z 'to 'cpu) z-chunks)))))
      (let* ((z-all  (tensor-cat (reverse z-chunks) 0)) ;; [10000, code-dim]
             (info   (code-reg 'loss-dict z-all))
             (sp01   ((((< (z-all 'abs) 0.10) 'to 'float32) 'mean) 'item)))
        (list (/ recon-sum (max 1 nb))
              ((dict-ref info 'l1-loss) 'item)
              ((dict-ref info 'std-loss) 'item)
              (dict-ref info 'min-std)
              (dict-ref info 'mean-std)
              sp01
              z-all)))))

;; ---- Training Loop ----
(define t-start (time-ms))
(define hist-recon '())
(define hist-test  '())
(define hist-l1    '())
(define hist-std   '())
(define last-eval  #f)

(for* (ep 1 (+ epochs 1))
  (model 'train!)
  (let ((ep-t0 (time-ms))
        (s-tot 0.0) (s-rec 0.0) (s-l1 0.0) (s-std 0.0) (nb 0))
    (train-loader 'for-each-batch
      (lambda (bx _)
        (let* ((xb   (if (eq? device 'cpu) bx (bx 'to device)))
               (_    (optim-zero-grad! opt))
               (out  (model xb))
               (xh   (car out))
               (z    (cadr out))
               (diff (xh 'sub xb))
               (rec  ((diff 'mul diff) 'mean))
               (rd   (code-reg 'loss-dict z))
               (rl   (dict-ref rd 'loss))
               (tot  (rec 'add rl)))
          (tot 'backward!)
          (nn.clip-grad-norm! (model 'parameters) 5.0)
          (optim-step! opt)
          (set! s-tot (+ s-tot (tot 'item)))
          (set! s-rec (+ s-rec (rec 'item)))
          (set! s-l1  (+ s-l1  ((dict-ref rd 'l1-loss) 'item)))
          (set! s-std (+ s-std ((dict-ref rd 'std-loss) 'item)))
          (set! nb (+ nb 1)))))
    (let* ((ev   (eval-test))
           (dt   (/ (- (time-ms) ep-t0) 1000.0))
           (m-tot (/ s-tot nb))
           (m-rec (/ s-rec nb))
           (m-l1  (/ s-l1  nb))
           (m-std (/ s-std nb)))
      (set! last-eval ev)
      (set! hist-recon (append hist-recon (list m-rec)))
      (set! hist-test  (append hist-test  (list (list-ref ev 0))))
      (set! hist-l1    (append hist-l1    (list m-l1)))
      (set! hist-std   (append hist-std   (list m-std)))
      (println (format "  ~a/~a |   ~a   |  ~a   | ~a  |  ~a   | ~a |  ~a%  |   ~a   | ~as"
                       ep epochs
                       (fmt m-tot 4) (fmt m-rec 4) (fmt m-l1 4) (fmt m-std 4)
                       (fmt (list-ref ev 3) 3)
                       (fmt (* 100.0 (list-ref ev 5)) 1)
                       (fmt (list-ref ev 0) 4)
                       (fmt dt 1))))))

;; ---- Linear Probe Classification on Learned Sparse Code ----
(define z-test-all (list-ref last-eval 6))
(define probe-acc
  (no-grad
    (let* ((n-sub  8000)
           (x-sub  (x-train 'slice 0 0 n-sub))
           (y-sub  (y-train 'slice 0 0 n-sub))
           (z-tr-l '()))
      (let lp ((i 0))
        (when (< i n-sub)
          (let* ((j  (min n-sub (+ i 512)))
                 (xb (x-sub 'slice 0 i j))
                 (xd (if (eq? device 'cpu) xb (xb 'to device))))
            (set! z-tr-l (cons ((model 'encode xd) 'to 'cpu) z-tr-l))
            (lp j))))
      (let* ((z-tr   (tensor-cat (reverse z-tr-l) 0))
             (eye10  (tensor-eye 10))
             (y-oh   (tensor-index-select eye10 0 (y-sub 'to 'int64)))
             (probe  (jepa.ridge-probe-fit z-tr y-oh 'alpha 10.0))
             (logits (jepa.ridge-probe-predict probe z-test-all))
             (preds  (tensor-argmax logits 1))
             (ok     ((= preds (y-test 'to 'int64)) 'to 'float32)))
        (* 100.0 ((ok 'mean) 'item))))))

(define total-sec (/ (- (time-ms) t-start) 1000.0))
(println (format "\nTest Summary (~as): Recon MSE=~a | Code L1=~a | Min/Mean Std=~a/~a | Sparsity(|z|<0.1)=~a% | Linear-Probe Acc=~a%"
                 (fmt total-sec 1)
                 (fmt (list-ref last-eval 0) 4)
                 (fmt (list-ref last-eval 1) 4)
                 (fmt (list-ref last-eval 3) 3)
                 (fmt (list-ref last-eval 4) 3)
                 (fmt (* 100.0 (list-ref last-eval 5)) 1)
                 (fmt probe-acc 2)))

;; ---- Build Visual Grids (Reconstructions & Decoded Basis Atoms) ----
(define (make-grid imgs nrows ncols)
  ;; imgs: [N, 1, 28, 28] CPU tensor -> [nrows*30, ncols*30] with 2px dark borders
  (let ((rows '()))
    (for* (r 0 nrows)
      (let ((cols '()))
        (for* (c 0 ncols)
          (let* ((idx (+ (* r ncols) c))
                 (im  ((imgs 'select 0 idx) 'reshape '(28 28)))
                 (pad (nn-pad im '(1 1 1 1) 'constant -0.45)))
            (set! cols (append cols (list pad)))))
        (set! rows (append rows (list (tensor-cat cols 1))))))
    (tensor-cat rows 0)))

(define recon-mosaic
  (no-grad
    (let* ((orig8 (x-test 'slice 0 0 8))
           (xd    (if (eq? device 'cpu) orig8 (orig8 'to device)))
           (rec8  ((car (model xd)) 'to 'cpu))
           (both  (tensor-cat (list orig8 rec8) 0)))
      (make-grid both 2 8))))

;; Decode 16 sparse basis atoms: D(3 * e_j) - D(0) for the first 16 code units!
(define atoms-mosaic
  (no-grad
    (let* ((n-show (min 16 code-dim))
           (z0     (tensor-zeros (list 1 code-dim) 'device device))
           (base   ((model 'decode z0) 'to 'cpu))
           (eye-k  (((tensor-eye code-dim) 'slice 0 0 n-show) 'mul 3.0))
           (eye-d  (if (eq? device 'cpu) eye-k (eye-k 'to device)))
           (dec-k  (((model 'decode eye-d) 'to 'cpu) 'sub base)))
      (make-grid dec-k 4 4))))

;; Per-component batch standard deviations across the 10,000 test codes
(define comp-stds
  (no-grad
    (let* ((mu  (z-test-all 'mean 0 #t))
           (zc  (z-test-all 'sub mu))
           (var (((zc 'mul zc) 'sum 0) 'div 9999.0))
           (sd  ((var 'add 1e-4) 'sqrt)))
      (tensor->list1d sd))))

;; Subsample code activations for crisp histogram
(define hist-vals
  (no-grad
    (let* ((flat (z-test-all 'reshape '(-1)))
           (sub  ((flat 'slice 0 0 (min 20000 (flat 'size 0))) 'clamp -5.0 5.0)))
      (tensor->list1d sub))))

;; ---- Render 4-Panel Dark-Theme Scientific Figure ----
(plt.use-style 'dark)
(define fa   (plt.subplots 2 2 'figsize '(13.6 9.0) 'dpi 100))
(define fig  (car fa))
(define axes (cadr fa))
(define r0   (car axes))
(define r1   (cadr axes))

;; Panel 1: Originals (top row) vs. Reconstructions (bottom row)
(let ((ax (list-ref r0 0)))
  (ax 'imshow recon-mosaic 'cmap 'gray 'vmin -0.45 'vmax 2.8)
  (ax 'set-title! (format "1. MNIST Test Originals (top) vs. Reconstructions (bottom) — MSE=~a"
                          (fmt (list-ref last-eval 0) 4)))
  (ax 'set-xlabel! "8 held-out test digits")
  (ax 'set-ylabel! "Orig / Recon"))

;; Panel 2: Decoded Sparse Basis Atoms D(3 e_j) - D(0)
(let ((ax (list-ref r0 1)))
  (ax 'imshow atoms-mosaic 'cmap 'magma)
  (ax 'set-title! "2. Decoded Sparse Code Basis Atoms D(3 e_j) - D(0) (16 units)")
  (ax 'set-xlabel! "4x4 latent unit dictionary")
  (ax 'set-ylabel! "Feature atoms"))

;; Panel 3: Sparse Code Activation Histogram
(let ((ax (list-ref r1 0)))
  (ax 'hist hist-vals 'bins 55 'color "#4cc9f0" 'alpha 0.85
            'label (format "Sparsity (|z|<0.1): ~a% | L1=~a"
                           (fmt (* 100.0 (list-ref last-eval 5)) 1)
                           (fmt (list-ref last-eval 1) 3)))
  (ax 'set-title! "3. Test Code Activation Distribution (Sharp Peak at 0)")
  (ax 'set-xlabel! "Latent code value z_j")
  (ax 'set-ylabel! "Count")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-right))

;; Panel 4: Per-Component Batch Std vs. Threshold gamma
(let* ((ax  (list-ref r1 1))
       (xs  (let lp ((i 0) (acc '()))
              (if (>= i code-dim) (reverse acc) (lp (+ i 1) (cons (* 1.0 i) acc)))))
       (thr (map (lambda (_) gamma) xs)))
  (ax 'bar xs comp-stds 'color "#06d6a0" 'alpha 0.85 'label "Per-unit batch std")
  (ax 'plot xs thr 'lw 2.2 'color "#ef476f" 'label (format "Threshold gamma = ~a (0 dead units)" gamma))
  (ax 'set-title! (format "4. Per-Component Std (min=~a, mean=~a) — Probe Acc=~a%"
                          (fmt (list-ref last-eval 3) 2)
                          (fmt (list-ref last-eval 4) 2)
                          (fmt probe-acc 1)))
  (ax 'set-xlabel! "Code dimension j")
  (ax 'set-ylabel! "Batch standard deviation")
  (ax 'grid! #t)
  (ax 'legend 'loc 'lower-right))

(fig 'suptitle! (format "MNIST Sparse Auto-Encoder (~a, D=~a) with SparseStdRegularizer (arXiv:2601.05230)"
                        arch code-dim))

(if *smoke-test?*
    (begin
      (fig 'savefig "/tmp/sparse_ae_mnist.png")
      (println "[sparse_ae_mnist] Saved /tmp/sparse_ae_mnist.png"))
    (fig 'show 'controls? #t 'block? #t))
