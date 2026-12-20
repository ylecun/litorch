;; ============================================================================
;; packages/diffusion/arch.scm — Time & Conditioned Neural Architectures
;; ============================================================================
;;
;; Reusable backbones for vector, tabular, latent, and 2D image diffusion /
;; score / flow / consistency models:
;;   - `SinusoidalTimeEmbedding`: Transformer/DDPM sinusoidal Fourier embeddings
;;   - `TimeCondResBlock`: Residual MLP block with FiLM (scale + shift) modulation
;;   - `TimeCondMLP`: General time + optional class/vector-conditioned MLP
;;   - `TimeCondConvBlock`: Residual 2D Conv block (GroupNorm + SiLU + time FiLM)
;;   - `TimeCondUNet2d`: Compact 2D UNet for image diffusion & flow matching

;; ---- Sinusoidal Time / Noise Embedding ----

(define-class SinusoidalTimeEmbedding (Module)
  "Sinusoidal Fourier embedding mapping scalar/1D time or log-noise `t` `[B]` -> `[B, dim]`."
  (fields dim max-period scale freqs)

  (constructor (embed-dim . opts)
    (let* ((cfg  (%nn-parse-opts opts '((max-period . 10000.0) (scale . 1.0) (device . cpu))))
           (mp   (dict-ref cfg 'max-period 10000.0))
           (sc   (dict-ref cfg 'scale 1.0))
           (dev  (dict-ref cfg 'device 'cpu))
           (half (quotient embed-dim 2))
           (idx  (tensor-arange 0 half 'dtype 'float32 'device dev))
           (f    (tensor-exp (idx 'mul (/ (- (log mp)) (max 1.0 (- (* 1.0 half) 1.0))))))
           )
      (setq dim embed-dim max-period mp scale sc device dev freqs f)))

  (method (to! dev)
    (setq device dev freqs (freqs 'to dev))
    self)

  (method (forward t)
    (let* ((dev  (if (tensor? t) (t 'device) device))
           (f    (if (eq? (freqs 'device) dev) freqs (freqs 'to dev)))
           (tv   (if (tensor? t)
                     (((t 'to dev) 'to 'float32) 'reshape '(-1 1))
                     (tensor (list (list (* 1.0 t))) 'dtype 'float32 'device dev)))
           (args ((tv 'mul scale) 'matmul (f 'unsqueeze 0)))
           (emb  (tensor-cat (list (tensor-sin args) (tensor-cos args)) 1)))
      (if (= (modulo dim 2) 1)
          (tensor-cat (list emb (tensor-zeros (list (emb 'size 0) 1) 'dtype 'float32 'device dev)) 1)
          emb))))

;; ---- Time-Conditioned Residual MLP (2D / Tabular / Latent Data) ----

(define (%diff-apply-act act x)
  (cond
    ((eq? act 'tanh) (tensor-tanh x))
    ((eq? act 'gelu) (nn-gelu x))
    ((eq? act 'relu) (nn-relu x))
    ((eq? act 'elu)  (nn-elu x))
    ((procedure? act) (act x))
    (else            (nn-silu x))))

(define (%diff-make-act-mod act)
  (cond
    ((eq? act 'tanh) (Tanh))
    ((eq? act 'gelu) (GELU))
    ((eq? act 'relu) (ReLU))
    ((eq? act 'elu)  (ELU))
    (else            (SiLU))))

(define-class TimeCondResBlock (Module)
  "Residual MLP block with FiLM time/conditioning modulation:
  h' = h + Linear2(act(LayerNorm(Linear1(h)) * (1 + scale(c)) + shift(c)))."
  (fields act fc1 norm fc2 cond-proj)

  (constructor (hidden-dim cond-dim . opts)
    (let* ((cfg (%nn-parse-opts opts '((act . silu) (device . cpu))))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq device    dev
            act       (dict-ref cfg 'act 'silu)
            fc1       (Linear hidden-dim hidden-dim 'device dev)
            norm      (LayerNorm hidden-dim 'device dev)
            fc2       (Linear hidden-dim hidden-dim 'device dev)
            cond-proj (Linear cond-dim (* 2 hidden-dim) 'device dev))))

  (method (submodules) (list fc1 norm fc2 cond-proj))

  (method (forward x c-emb)
    (let* ((h   (norm (fc1 x)))
           (ss  (cond-proj c-emb))
           (hd  (h 'size 1))
           (sc  (ss 'narrow 1 0 hd))
           (sh  (ss 'narrow 1 hd hd))
           (mod ((h 'mul (sc 'add 1.0)) 'add sh)))
      (x 'add (fc2 (%diff-apply-act act mod))))))

(define-class TimeCondMLP (Module)
  "Time- and optionally class/vector-conditioned residual MLP for vector/2D/latent diffusion & flow matching.
Supports:
  - Continuous time/noise `t` (`[B]` or scalar) embedded via `SinusoidalTimeEmbedding` + 2-layer MLP
  - Optional discrete class conditioning (`'num-classes K`) with built-in null token `K` for CFG!
  - Optional continuous conditioning vector (`'cond-dim D`)
Usage:
  (define net (TimeCondMLP 2 'hidden 128 'depth 3 'num-classes 4))
  (net x t)              ; unconditional (uses null class token if num-classes set)
  (net x t class-ids)    ; class-conditioned `[B]` int64"
  (fields data-dim hidden-dim depth time-dim act num-classes cond-dim
          time-emb time-mlp cond-emb in-proj blocks out-norm out-proj)

  (constructor (d-dim . opts)
    (let* ((cfg  (%nn-parse-opts opts
                   '((hidden . 128) (depth . 3) (time-dim . 64) (act . silu)
                     (num-classes . #f) (cond-dim . #f)
                     (time-scale . 100.0) (device . cpu))))
           (hd   (dict-ref cfg 'hidden 128))
           (dp   (dict-ref cfg 'depth 3))
           (td   (dict-ref cfg 'time-dim 64))
           (ac   (dict-ref cfg 'act 'silu))
           (nc   (dict-ref cfg 'num-classes #f))
           (cd   (dict-ref cfg 'cond-dim #f))
           (tsc  (dict-ref cfg 'time-scale 100.0))
           (dev  (dict-ref cfg 'device 'cpu))
           (blks (let loop ((k 0) (acc '()))
                   (if (>= k dp)
                       (ModuleList (reverse acc))
                       (loop (+ k 1) (cons (TimeCondResBlock hd td 'act ac 'device dev) acc))))))
      (setq data-dim    d-dim
            hidden-dim  hd
            depth       dp
            time-dim    td
            act         ac
            num-classes nc
            cond-dim    cd
            device      dev
            time-emb    (SinusoidalTimeEmbedding td 'scale tsc 'device dev)
            time-mlp    (Sequential (Linear td td 'device dev) (%diff-make-act-mod ac) (Linear td td 'device dev))
            cond-emb    (cond
                          (nc (Embedding (+ nc 1) td 'device dev)) ; index `nc` = null token for CFG
                          (cd (Sequential (Linear cd td 'device dev) (%diff-make-act-mod ac) (Linear td td 'device dev)))
                          (else #f))
            in-proj     (Linear d-dim hd 'device dev)
            blocks      blks
            out-norm    (LayerNorm hd 'device dev)
            out-proj    (Linear hd d-dim 'device dev))))

  (method (submodules)
    (if cond-emb
        (list time-emb time-mlp cond-emb in-proj blocks out-norm out-proj)
        (list time-emb time-mlp in-proj blocks out-norm out-proj)))

  (method (null-cond-id) num-classes)

  (method (forward x . rest)
    "Evaluate `(net x [t] [cond])`. Handles flat `[B, D]` or arbitrary `[B, ...]` shapes."
    (let* ((orig-shape (x 'shape))
           (b          (x 'size 0))
           (dev        (x 'device))
           (xf         (if (= (x 'ndim) 2) x (x 'reshape (list b data-dim))))
           (t-arg      (if (and (pair? rest) (car rest)) (car rest) 0.0))
           (c-arg      (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f))
           (tv         (%diff-batch-time t-arg b dev))
           (ce         (time-mlp (time-emb tv)))
           (ce2        (cond
                         ((and num-classes cond-emb)
                          (let ((cids (cond
                                        ((not c-arg)
                                         (tensor-full (list b) num-classes 'dtype 'int64 'device dev))
                                        ((integer? c-arg)
                                         (tensor-full (list b) c-arg 'dtype 'int64 'device dev))
                                        (else
                                         (((c-arg 'to dev) 'to 'int64) 'reshape (list b))))))
                            (ce 'add (cond-emb cids))))
                         ((and cond-dim cond-emb)
                          (if c-arg
                              (ce 'add (cond-emb ((c-arg 'to dev) 'to 'float32)))
                              ce))
                         (else ce)))
           (h0         (in-proj xf))
           (h          (fold-left (lambda (acc blk) (blk acc ce2)) h0 (blocks 'submodules)))
           (out        (out-proj (%diff-apply-act act (out-norm h)))))
      (if (= (x 'ndim) 2) out (out 'reshape orig-shape)))))

;; ---- Time-Conditioned 2D Residual Conv Block & Compact UNet2d ----

(define-class TimeCondConvBlock (Module)
  "2D Residual Conv block with GroupNorm + SiLU + FiLM time conditioning."
  (fields conv1 gn1 conv2 gn2 time-proj skip-proj)

  (constructor (in-ch out-ch time-dim . opts)
    (let* ((cfg (%nn-parse-opts opts '((groups . 8) (device . cpu))))
           (dev (dict-ref cfg 'device 'cpu))
           (g1  (min (dict-ref cfg 'groups 8) out-ch))
           (g1f (if (= (modulo out-ch g1) 0) g1 1)))
      (setq device    dev
            conv1     (Conv2d in-ch out-ch 3 1 1 'device dev)
            gn1       (GroupNorm g1f out-ch 'device dev)
            conv2     (Conv2d out-ch out-ch 3 1 1 'device dev)
            gn2       (GroupNorm g1f out-ch 'device dev)
            time-proj (Linear time-dim (* 2 out-ch) 'device dev)
            skip-proj (if (= in-ch out-ch)
                          (Identity)
                          (Conv2d in-ch out-ch 1 1 0 'device dev)))))

  (method (submodules) (list conv1 gn1 conv2 gn2 time-proj skip-proj))

  (method (forward x t-emb)
    (let* ((h1  (nn-silu (gn1 (conv1 x))))
           (ss  (time-proj t-emb))
           (c   (h1 'size 1))
           (b   (h1 'size 0))
           (sc  ((ss 'narrow 1 0 c) 'reshape (list b c 1 1)))
           (sh  ((ss 'narrow 1 c c) 'reshape (list b c 1 1)))
           (h2  ((h1 'mul (sc 'add 1.0)) 'add sh))
           (h3  (nn-silu (gn2 (conv2 h2)))))
      (h3 'add (skip-proj x)))))

(define-class TimeCondUNet2d (Module)
  "Compact 2-level 2D UNet for image diffusion & flow matching (`[B, C, H, W]` with H, W divisible by 4, e.g. 28x28 or 32x32).
Supports sinusoidal time embedding and optional discrete class conditioning with CFG null token."
  (fields in-ch base-ch time-dim num-classes
          time-emb time-mlp cond-emb
          enc1 down1 enc2 down2 mid
          up2 dec2 up1 dec1 out-conv)

  (constructor (channels . opts)
    (let* ((cfg  (%nn-parse-opts opts '((base-ch . 32) (time-dim . 64) (num-classes . #f)
                                        (time-scale . 100.0) (device . cpu))))
           (bc   (dict-ref cfg 'base-ch 32))
           (td   (dict-ref cfg 'time-dim 64))
           (nc   (dict-ref cfg 'num-classes #f))
           (tsc  (dict-ref cfg 'time-scale 100.0))
           (dev  (dict-ref cfg 'device 'cpu))
           (c2   (* 2 bc)))
      (setq in-ch       channels
            base-ch     bc
            time-dim    td
            num-classes nc
            device      dev
            time-emb    (SinusoidalTimeEmbedding td 'scale tsc 'device dev)
            time-mlp    (Sequential (Linear td td 'device dev) (SiLU) (Linear td td 'device dev))
            cond-emb    (if nc (Embedding (+ nc 1) td 'device dev) #f)
            enc1        (TimeCondConvBlock channels bc td 'device dev)
            down1       (Conv2d bc bc 3 2 1 'device dev)
            enc2        (TimeCondConvBlock bc c2 td 'device dev)
            down2       (Conv2d c2 c2 3 2 1 'device dev)
            mid         (TimeCondConvBlock c2 c2 td 'device dev)
            up2         (ConvTranspose2d c2 c2 4 2 1 'device dev)
            dec2        (TimeCondConvBlock (* 2 c2) bc td 'device dev)
            up1         (ConvTranspose2d bc bc 4 2 1 'device dev)
            dec1        (TimeCondConvBlock (* 2 bc) bc td 'device dev)
            out-conv    (Conv2d bc channels 1 1 0 'device dev))))

  (method (submodules)
    (let ((base (list time-emb time-mlp enc1 down1 enc2 down2 mid up2 dec2 up1 dec1 out-conv)))
      (if cond-emb (cons cond-emb base) base)))

  (method (null-cond-id) num-classes)

  (method (forward x . rest)
    (let* ((b     (x 'size 0))
           (dev   (x 'device))
           (t-arg (if (and (pair? rest) (car rest)) (car rest) 0.0))
           (c-arg (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f))
           (tv    (%diff-batch-time t-arg b dev))
           (te0   (time-mlp (time-emb tv)))
           (te    (if (and num-classes cond-emb)
                      (let ((cids (cond
                                    ((not c-arg) (tensor-full (list b) num-classes 'dtype 'int64 'device dev))
                                    ((integer? c-arg) (tensor-full (list b) c-arg 'dtype 'int64 'device dev))
                                    (else (((c-arg 'to dev) 'to 'int64) 'reshape (list b))))))
                        (te0 'add (cond-emb cids)))
                      te0))
           (h1    (enc1 x te))
           (d1    (down1 h1))
           (h2    (enc2 d1 te))
           (d2    (down2 h2))
           (m     (mid d2 te))
           (u2    (up2 m))
           ;; Guard against odd spatial dims if any
           (u2c   (if (and (= (u2 'size 2) (h2 'size 2)) (= (u2 'size 3) (h2 'size 3)))
                      u2
                      (nn-interpolate u2 (list (h2 'size 2) (h2 'size 3)) 'bilinear #f)))
           (c2    (dec2 (tensor-cat (list u2c h2) 1) te))
           (u1    (up1 c2))
           (u1c   (if (and (= (u1 'size 2) (h1 'size 2)) (= (u1 'size 3) (h1 'size 3)))
                      u1
                      (nn-interpolate u1 (list (h1 'size 2) (h1 'size 3)) 'bilinear #f)))
           (c1    (dec1 (tensor-cat (list u1c h1) 1) te)))
      (out-conv c1))))
