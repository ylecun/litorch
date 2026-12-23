;; lib/image.scm — Comprehensive Tensor-Based Image Processing Library for LiTorch
;;
;; Load via: (import "image")
;;
;; Representation convention (PyTorch / torchvision / kornia style):
;;   - Grayscale image: [H, W]         (float32 in [0.0, 1.0])
;;   - Multi-channel:   [C, H, W]      (C = 1, 3, or 4; float32 in [0.0, 1.0])
;;   - Image batch:     [N, C, H, W]   (processed in parallel on CPU or XPU/GPU!)
;;
;; Every function preserves input rank (2D / 3D / 4D), dtype, and device (CPU / XPU),
;; and uses vectorized PyTorch tensor operations (differentiable wherever mathematically defined).

;; ==================== 1. Layout, Type & Shape Utilities ====================

(define (%img-as-nchw img)
  "Normalize [H,W], [C,H,W], or [N,C,H,W] tensor to 4D [N,C,H,W] float32; returns (list nchw orig-rank)."
  (let* ((f (if (eq? (img 'dtype) 'uint8) (/ (img 'to 'float32) 255.0) img))
         (d (f 'ndim)))
    (cond
      ((= d 2) (list ((f 'unsqueeze 0) 'unsqueeze 0) 2))
      ((= d 3) (list (f 'unsqueeze 0) 3))
      ((= d 4) (list f 4))
      (else (error (format "image: expected 2D [H,W], 3D [C,H,W], or 4D [N,C,H,W] tensor, got ~aD" d))))))

(define (%img-restore x orig-rank)
  (cond
    ((= orig-rank 2) ((x 'squeeze 0) 'squeeze 0))
    ((= orig-rank 3) (x 'squeeze 0))
    (else x)))

(define (%img-dev img) (img 'device))

(define (img-to-float img)
  "Convert image tensor to float32 in [0.0, 1.0] (divides by 255 if uint8)."
  (if (eq? (img 'dtype) 'uint8)
      (/ (img 'to 'float32) 255.0)
      (img 'to 'float32)))

(define (img-to-uint8 img)
  "Convert float image tensor in [0.0, 1.0] to uint8 in [0, 255]."
  (if (eq? (img 'dtype) 'uint8)
      img
      ((tensor-clamp (* (img 'to 'float32) 255.0) 0.0 255.0) 'to 'uint8)))

(define (img-hwc->chw img)
  "Convert [H,W,C] -> [C,H,W] or [N,H,W,C] -> [N,C,H,W]."
  (let ((d (img 'ndim)))
    (cond
      ((= d 3) ((img 'permute '(2 0 1)) 'contiguous))
      ((= d 4) ((img 'permute '(0 3 1 2)) 'contiguous))
      ((= d 2) img)
      (else (error "img-hwc->chw: expected 2D, 3D, or 4D tensor")))))

(define (img-chw->hwc img)
  "Convert [C,H,W] -> [H,W,C] or [N,C,H,W] -> [N,H,W,C]."
  (let ((d (img 'ndim)))
    (cond
      ((= d 3) ((img 'permute '(1 2 0)) 'contiguous))
      ((= d 4) ((img 'permute '(0 2 3 1)) 'contiguous))
      ((= d 2) img)
      (else (error "img-chw->hwc: expected 2D, 3D, or 4D tensor")))))

(define (img-clamp img . rest)
  "Clamp image pixel values to [lo, hi] (default [0.0, 1.0])."
  (let ((lo (if (>= (length rest) 1) (car rest) 0.0))
        (hi (if (>= (length rest) 2) (cadr rest) 1.0)))
    (tensor-clamp img lo hi)))

(define (img-info img)
  "Return a #dict summarizing image tensor shape, layout, dtype, device, min, max, and mean."
  (let* ((f (img-to-float img))
         (d (make-dict)))
    (dict-set! d 'shape  (img 'shape))
    (dict-set! d 'dtype  (img 'dtype))
    (dict-set! d 'device (img 'device))
    (dict-set! d 'min    ((f 'min) 'item))
    (dict-set! d 'max    ((f 'max) 'item))
    (dict-set! d 'mean   ((f 'mean) 'item))
    d))

;; ==================== 2. Image I/O & Visualization ====================

(define (%img-ensure-qt!)
  (unless (try (begin qt-image-load #t) (catch e #f))
    (try (import "gui")
         (catch err
           (error (format "lib/image.scm: image file I/O & display require the 'gui' package (run `./lipip install gui --sys-deps`): ~a" err))))))

(define (img-load path . rest)
  "Load PNG/JPG/BMP/GIF/WebP image from `path` as a [C, H, W] float32 tensor in [0.0, 1.0].
Optional flags:
  'alpha  — keep 4 channels [4, H, W] RGBA (default drops alpha to [3, H, W] RGB)
  'gray   — return [H, W] grayscale
  'uint8  — keep uint8 [0..255] instead of float32 [0..1]
  'hwc    — return [H, W, C] layout instead of [C, H, W]"
  (%img-ensure-qt!)
  (let* ((qi    (qt-image-load path))
         (rgba  (qt-image->tensor qi))   ; [H, W, 4] uint8
         (keep-a (and (member 'alpha rest) #t))
         (want-g (and (member 'gray rest) #t))
         (want-u (and (member 'uint8 rest) #t))
         (want-hwc (and (member 'hwc rest) #t))
         (t     (if keep-a rgba (rgba [:, :, :3])))
         (t     (if want-u t (/ (t 'to 'float32) 255.0)))
         (t     (if want-hwc t (img-hwc->chw t))))
    (if want-g
        (img-rgb->gray (if want-hwc (img-hwc->chw t) t))
        t)))

(define (img-save! img path)
  "Save image tensor ([H,W], [C,H,W], or [H,W,C]) to PNG/JPG/BMP/WebP at `path`."
  (%img-ensure-qt!)
  (let* ((t (img-to-uint8 img))
         (qi (qt-image-from-tensor t #f)))
    (qt-image-save! qi path)))

(define (img-show img . rest)
  "Display an image tensor in a live Qt 6 Window: (img-show img [title] [scale]).
In the interactive REPL the window stays live without blocking the prompt."
  (%img-ensure-qt!)
  (let* ((title (if (>= (length rest) 1) (car rest) "LiTorch Image Viewer"))
         (sc    (if (>= (length rest) 2) (cadr rest) 1.0))
         (f     (img-to-float img))
         (d     (f 'ndim))
         (t     (if (= d 4) (img-make-grid f) f))
         (sh    (t 'shape))
         (h     (if (= (t 'ndim) 2) (car sh) (cadr sh)))
         (w     (if (= (t 'ndim) 2) (cadr sh) (caddr sh)))
         (win-w (max 160 (inexact->exact (round (* w sc)))))
         (win-h (max 120 (inexact->exact (round (* h sc)))))
         (win   (Window title win-w win-h))
         (c     (Canvas w h)))
    (c 'set-tensor! (img-to-uint8 t) #f)
    (win 'set-layout! (VBox c))
    (win 'show)
    win))

;; ==================== 3. Color Space Conversions ====================

(define (img-rgb->gray img)
  "Convert RGB/RGBA tensor ([3,H,W] or [N,3,H,W]) to ITU-R BT.601 grayscale ([H,W] or [N,1,H,W])."
  (let* ((norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm))
         (c    (cadr (x 'shape))))
    (cond
      ((= c 1) (%img-restore x rk))
      ((>= c 3)
       (let* ((r (x [:, 0:1, :, :]))
              (g (x [:, 1:2, :, :]))
              (b (x [:, 2:3, :, :]))
              (y (+ (* 0.299 r) (* 0.587 g) (* 0.114 b))))
         (if (= rk 3) ((y 'squeeze 0) 'squeeze 0) (%img-restore y rk))))
      (else (error "img-rgb->gray: expected 1, 3, or 4 channels")))))

(define (img-gray->rgb img)
  "Convert grayscale image ([H,W], [1,H,W], or [N,1,H,W]) to 3-channel RGB."
  (let* ((norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm))
         (c    (cadr (x 'shape))))
    (if (= c 3)
        (%img-restore x rk)
        (let ((rgb (tensor-cat (list x x x) 1)))
          (if (= rk 2) (rgb 'squeeze 0) (%img-restore rgb rk))))))

(define (img-rgba->rgb img . rest)
  "Composite [4,H,W] or [N,4,H,W] RGBA image over background RGB color (default '(0.0 0.0 0.0))."
  (let* ((bg   (if (null? rest) '(0.0 0.0 0.0) (car rest)))
         (norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm))
         (c    (cadr (x 'shape))))
    (if (< c 4)
        (%img-restore x rk)
        (let* ((rgb (x [:, 0:3, :, :]))
               (a   (x [:, 3:4, :, :]))
               (bgt ((tensor bg 'dtype 'float32 'device (%img-dev x)) 'reshape '(1 3 1 1)))
               (out (+ (* rgb a) (* bgt (- 1.0 a)))))
          (%img-restore out rk)))))

(define (img-rgb->hsv img)
  "Convert RGB tensor in [0, 1] to HSV tensor (H, S, V all in [0, 1])."
  (let* ((norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm))
         (r    (x [:, 0:1, :, :]))
         (g    (x [:, 1:2, :, :]))
         (b    (x [:, 2:3, :, :]))
         (maxc (max r g b))
         (minc (min r g b))
         (del  (- maxc minc))
         (eps  1e-7)
         (s    (tensor-where (> maxc eps) (/ del (+ maxc eps)) (tensor-zeros-like maxc)))
         (hr   (% (/ (- g b) (+ del eps)) 6.0))
         (hg   (+ (/ (- b r) (+ del eps)) 2.0))
         (hb   (+ (/ (- r g) (+ del eps)) 4.0))
         (h0   (tensor-where (= maxc r) hr
                             (tensor-where (= maxc g) hg hb)))
         (h    (tensor-where (> del eps) (% (/ h0 6.0) 1.0) (tensor-zeros-like maxc)))
         (hsv  (tensor-cat (list h s maxc) 1)))
    (%img-restore hsv rk)))

(define (img-hsv->rgb img)
  "Convert HSV tensor (H, S, V in [0, 1]) back to RGB tensor in [0, 1]."
  (let* ((norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm))
         (h    (* (% (x [:, 0:1, :, :]) 1.0) 6.0))
         (s    (img-clamp (x [:, 1:2, :, :])))
         (v    (img-clamp (x [:, 2:3, :, :])))
         (hi   ((floor h) 'to 'int64))
         (f    (- h (floor h)))
         (p    (* v (- 1.0 s)))
         (q    (* v (- 1.0 (* s f))))
         (t    (* v (- 1.0 (* s (- 1.0 f)))))
         (hmod (% hi 6))
         (r    (tensor-where (= hmod 0) v
                 (tensor-where (= hmod 1) q
                   (tensor-where (= hmod 2) p
                     (tensor-where (= hmod 3) p
                       (tensor-where (= hmod 4) t v))))))
         (g    (tensor-where (= hmod 0) t
                 (tensor-where (= hmod 1) v
                   (tensor-where (= hmod 2) v
                     (tensor-where (= hmod 3) q
                       (tensor-where (= hmod 4) p p))))))
         (b    (tensor-where (= hmod 0) p
                 (tensor-where (= hmod 1) p
                   (tensor-where (= hmod 2) t
                     (tensor-where (= hmod 3) v
                       (tensor-where (= hmod 4) v q))))))
         (rgb  (tensor-cat (list r g b) 1)))
    (%img-restore (img-clamp rgb) rk)))

(define (img-rgb->yuv img)
  "Convert RGB tensor in [0, 1] to BT.601 YUV tensor (Y in [0,1], U in [-0.436,0.436], V in [-0.615,0.615])."
  (let* ((norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm))
         (r    (x [:, 0:1, :, :]))
         (g    (x [:, 1:2, :, :]))
         (b    (x [:, 2:3, :, :]))
         (y    (+ (* 0.299 r) (* 0.587 g) (* 0.114 b)))
         (u    (* 0.492 (- b y)))
         (v    (* 0.877 (- r y))))
    (%img-restore (tensor-cat (list y u v) 1) rk)))

(define (img-yuv->rgb img)
  "Convert BT.601 YUV tensor back to RGB tensor clamped to [0, 1]."
  (let* ((norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm))
         (y    (x [:, 0:1, :, :]))
         (u    (x [:, 1:2, :, :]))
         (v    (x [:, 2:3, :, :]))
         (r    (+ y (* 1.13983 v)))
         (g    (- (- y (* 0.39465 u)) (* 0.58060 v)))
         (b    (+ y (* 2.03211 u))))
    (%img-restore (img-clamp (tensor-cat (list r g b) 1)) rk)))

(define (img-rgb->lab img)
  "Convert sRGB tensor in [0, 1] to CIE L*a*b* (D65 illuminant: L in [0,100], a,b approx [-128,127])."
  (let* ((norm (%img-as-nchw img))
         (x    (img-clamp (car norm)))
         (rk   (cadr norm))
         ;; sRGB -> linear RGB
         (lin  (tensor-where (<= x 0.04045)
                             (/ x 12.92)
                             (** (/ (+ x 0.055) 1.055) 2.4)))
         (r    (lin [:, 0:1, :, :]))
         (g    (lin [:, 1:2, :, :]))
         (b    (lin [:, 2:3, :, :]))
         ;; Linear RGB -> XYZ (D65 normalized by white point [0.95047, 1.0, 1.08883])
         (X    (/ (+ (* 0.4124564 r) (* 0.3575761 g) (* 0.1804375 b)) 0.95047))
         (Y    (+ (* 0.2126729 r) (* 0.7151522 g) (* 0.0721750 b)))
         (Z    (/ (+ (* 0.0193339 r) (* 0.1191920 g) (* 0.9503041 b)) 1.08883))
         (f    (lambda (t)
                 (tensor-where (> t 0.008856)
                               (** (max t 1e-8) (/ 1.0 3.0))
                               (+ (* 7.787 t) (/ 16.0 116.0)))))
         (fx   (f X))
         (fy   (f Y))
         (fz   (f Z))
         (L    (- (* 116.0 fy) 16.0))
         (a    (* 500.0 (- fx fy)))
         (b*   (* 200.0 (- fy fz))))
    (%img-restore (tensor-cat (list L a b*) 1) rk)))

;; ==================== 4. Pointwise Tone, Contrast & Histograms ====================

(define (img-brightness img delta)
  "Adjust image brightness by adding `delta` (e.g. +0.15 or -0.2), clamped to [0, 1]."
  (img-clamp (+ (img-to-float img) delta)))

(define (img-contrast img factor)
  "Scale contrast around per-image mean (`factor` = 1.0 unchanged, >1 higher, <1 lower)."
  (let* ((norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm))
         (mu   (tensor-mean (tensor-mean x 2 #t) 3 #t)))
    (%img-restore (img-clamp (+ mu (* factor (- x mu)))) rk)))

(define (img-gamma img gamma-val)
  "Apply gamma correction x^gamma (gamma < 1 brightens midtones, gamma > 1 darkens)."
  (** (img-clamp (img-to-float img) 1e-7 1.0) gamma-val))

(define (img-invert img)
  "Invert image intensities: 1.0 - x."
  (- 1.0 (img-clamp (img-to-float img))))

(define (img-saturation img factor)
  "Scale color saturation of an RGB image (`factor` = 0.0 grayscale, 1.0 original, >1 vivid)."
  (let* ((norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm))
         (r    (x [:, 0:1, :, :]))
         (g    (x [:, 1:2, :, :]))
         (b    (x [:, 2:3, :, :]))
         (gray (+ (* 0.299 r) (* 0.587 g) (* 0.114 b)))
         (out  (+ gray (* factor (- x gray)))))
    (%img-restore (img-clamp out) rk)))

(define (img-hue img delta)
  "Shift RGB image hue by `delta` in [-0.5, 0.5] (full hue wheel = 1.0)."
  (let* ((hsv (%img-as-nchw (img-rgb->hsv img)))
         (x   (car hsv))
         (rk  (cadr hsv))
         (h   (% (+ (x [:, 0:1, :, :]) delta) 1.0))
         (sv  (x [:, 1:3, :, :])))
    (img-hsv->rgb (%img-restore (tensor-cat (list h sv) 1) rk))))

(define (img-normalize img mean std)
  "Normalize image per-channel: (x - mean) / std, where `mean` and `std` are lists (e.g. ImageNet stats)."
  (let* ((norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm))
         (c    (length mean))
         (dev  (%img-dev x))
         (mt   ((tensor mean 'dtype 'float32 'device dev) 'reshape (list 1 c 1 1)))
         (st   ((tensor std  'dtype 'float32 'device dev) 'reshape (list 1 c 1 1))))
    (%img-restore (/ (- x mt) st) rk)))

(define (img-auto-contrast img . rest)
  "Stretch image contrast to [0, 1] using min/max (or optional percentile cutoff `p`, e.g. 0.01)."
  (let* ((p    (if (null? rest) 0.0 (car rest)))
         (f    (img-to-float img))
         (flat (f 'flatten)))
    (if (<= p 0.0)
        (let* ((lo ((flat 'min) 'item))
               (hi ((flat 'max) 'item))
               (sp (- hi lo)))
          (if (< sp 1e-7) f (img-clamp (/ (- f lo) sp))))
        (let* ((sorted (car (tensor-sort flat)))
               (n      (flat 'numel))
               (i0     (inexact->exact (floor (* p (- n 1)))))
               (i1     (inexact->exact (ceiling (* (- 1.0 p) (- n 1)))))
               (lo     ((sorted [i0]) 'item))
               (hi     ((sorted [i1]) 'item))
               (sp     (- hi lo)))
          (if (< sp 1e-7) f (img-clamp (/ (- f lo) sp)))))))

(define (img-threshold img thresh)
  "Binary threshold: returns float32 mask (1.0 where x >= thresh, else 0.0)."
  ((>= (img-to-float img) thresh) 'to 'float32))

(define (img-histogram img . rest)
  "Compute vectorized intensity histogram using `tensor-histc`: (img-histogram img [bins=256] [lo=0.0] [hi=1.0])."
  (let ((bins (if (>= (length rest) 1) (car rest) 256))
        (lo   (if (>= (length rest) 2) (cadr rest) 0.0))
        (hi   (if (>= (length rest) 3) (caddr rest) 1.0)))
    (tensor-histc ((img-to-float img) 'to 'cpu) bins lo hi)))

(define (img-otsu-threshold img . rest)
  "Compute optimal global Otsu threshold in [0, 1] using vectorized histogram variance maximization."
  (let* ((bins  (if (null? rest) 256 (car rest)))
         (gray  (if (>= (img 'ndim) 3) (img-rgb->gray img) (img-to-float img)))
         (hist  (tensor-histc (gray 'to 'cpu) bins 0.0 1.0))
         (prob  (/ hist (+ (tensor-sum hist) 1e-8)))
         (centers (/ (+ (tensor-arange bins 'dtype 'float32) 0.5) bins))
         (w0    (tensor-cumsum prob 0))
         (w1    (- 1.0 w0))
         (mu    (tensor-cumsum (* prob centers) 0))
         (mu-t  ((mu [-1]) 'item))
         (num   (** (- (* mu-t w0) mu) 2))
         (den   (+ (* w0 w1) 1e-12))
         (var-b (tensor-where (& (> w0 1e-6) (> w1 1e-6)) (/ num den) (tensor-zeros-like num)))
         (vmax  ((var-b 'max) 'item)))
    ;; Average all bin centers tied at the maximum between-class variance (handles bimodal plateaus cleanly)
    (if (<= vmax 1e-12)
        0.5
        ((tensor-mean (centers [(>= var-b (* vmax (- 1.0 1e-6)))])) 'item))))

(define (img-equalize img . rest)
  "Histogram equalization on grayscale or RGB (via Y channel of YUV) using vectorized tensor CDF lookup."
  (let* ((bins (if (null? rest) 256 (car rest)))
         (eq-1ch
          (lambda (ch)
            (let* ((dev  (%img-dev ch))
                   (hist (tensor-histc (ch 'to 'cpu) bins 0.0 1.0))
                   (cdf  (tensor-cumsum hist 0))
                   (pos  (cdf [(> cdf 0.0)]))
                   (cmin (if (> (pos 'numel) 0) ((pos [0]) 'item) 0.0))
                   (cmax ((cdf [-1]) 'item))
                   (lut  (if (> cmax cmin)
                             (/ (- cdf cmin) (- cmax cmin))
                             (tensor-linspace 0.0 1.0 bins)))
                   (lut  ((img-clamp lut) 'to dev))
                   (idx  ((tensor-clamp (floor (* (img-clamp ch) (- bins 1))) 0 (- bins 1)) 'to 'int64)))
              ((lut [(idx 'flatten)]) 'reshape (ch 'shape))))))
    (let* ((norm (%img-as-nchw img))
           (x    (car norm))
           (rk   (cadr norm))
           (c    (cadr (x 'shape))))
      (if (= c 1)
          (%img-restore (eq-1ch x) rk)
          (let* ((yuv (img-rgb->yuv x))
                 (y   (eq-1ch (yuv [:, 0:1, :, :])))
                 (uv  (yuv [:, 1:3, :, :])))
            (%img-restore (img-yuv->rgb (tensor-cat (list y uv) 1)) rk))))))

(define (img-posterize img levels)
  "Quantize pixel intensities to `levels` discrete steps (e.g. 4 or 8)."
  (let ((n (max 2 levels)))
    (/ (round (* (img-clamp (img-to-float img)) (- n 1.0))) (- n 1.0))))

(define (img-solarize img . rest)
  "Invert pixels above `thresh` (default 0.5)."
  (let ((th (if (null? rest) 0.5 (car rest)))
        (f  (img-to-float img)))
    (tensor-where (>= f th) (- 1.0 f) f)))

(define (img-blend a b alpha)
  "Linear alpha blend: (1 - alpha) * a + alpha * b."
  (img-clamp (+ (* (- 1.0 alpha) (img-to-float a)) (* alpha (img-to-float b)))))

;; ==================== 5. Geometric Transforms & Differentiable Warping ====================

(define (img-resize img new-h new-w . rest)
  "Resize image tensor to (new-h, new-w). Optional [mode='bilinear ('nearest/'bicubic/'area)] [align-corners?=#f]."
  (let* ((mode (if (>= (length rest) 1) (car rest) 'bilinear))
         (ac   (if (>= (length rest) 2) (cadr rest) #f))
         (norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm))
         (out  (if (or (eq? mode 'nearest) (eq? mode 'area))
                   (nn-interpolate x (list new-h new-w) mode)
                   (nn-interpolate x (list new-h new-w) mode ac))))
    (%img-restore (img-clamp out) rk)))

(define (img-crop img top left h w)
  "Crop sub-image starting at (top, left) of size (h, w)."
  (let* ((norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm)))
    (%img-restore (x [:, :, top:(+ top h), left:(+ left w)]) rk)))

(define (img-center-crop img h w)
  "Center-crop image to size (h, w)."
  (let* ((norm (%img-as-nchw img))
         (x    (car norm))
         (sh   (x 'shape))
         (ih   (caddr sh))
         (iw   (cadddr sh))
         (top  (max 0 (// (- ih h) 2)))
         (left (max 0 (// (- iw w) 2))))
    (img-crop img top left (min h ih) (min w iw))))

(define (img-pad img pad-list . rest)
  "Pad spatial dims with `pad-list` = (left right top bottom) or single int `p`.
Optional [mode='reflect ('constant/'replicate/'circular)] [value=0.0]."
  (let* ((pl   (if (integer? pad-list) (list pad-list pad-list pad-list pad-list) pad-list))
         (mode (if (>= (length rest) 1) (car rest) 'reflect))
         (val  (if (>= (length rest) 2) (cadr rest) 0.0))
         (norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm)))
    (%img-restore (nn-pad x pl mode val) rk)))

(define (img-hflip img)
  "Flip image horizontally (left <-> right)."
  (let* ((norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm)))
    (%img-restore (tensor-flip x '(3)) rk)))

(define (img-vflip img)
  "Flip image vertically (top <-> bottom)."
  (let* ((norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm)))
    (%img-restore (tensor-flip x '(2)) rk)))

(define (img-rot90 img . rest)
  "Exact lossless rotation by k*90 degrees counter-clockwise (default k=1)."
  (let* ((k    (% (if (null? rest) 1 (car rest)) 4))
         (norm (%img-as-nchw img))
         (x    (car norm))
         (rk   (cadr norm))
         (out  (cond
                 ((= k 0) x)
                 ((= k 1) (tensor-flip (tensor-transpose x 2 3) '(2)))
                 ((= k 2) (tensor-flip x '(2 3)))
                 (else    (tensor-flip (tensor-transpose x 2 3) '(3))))))
    (%img-restore (out 'contiguous) rk)))

(define (img-affine img theta . rest)
  "Differentiable 2D affine warp via `nn-affine-grid` + `nn-grid-sample`.
`theta` is a [2, 3] or [N, 2, 3] normalized affine matrix (mapping output -> input coords in [-1, 1]).
Optional [mode='bilinear] [padding-mode='zeros ('border/'reflection)]."
  (let* ((mode  (if (>= (length rest) 1) (car rest) 'bilinear))
         (pmode (if (>= (length rest) 2) (cadr rest) 'zeros))
         (norm  (%img-as-nchw img))
         (x     (car norm))
         (rk    (cadr norm))
         (sh    (x 'shape))
         (n     (car sh))
         (dev   (%img-dev x))
         (th    (if (tensor? theta) theta (tensor theta 'dtype 'float32)))
         (th    ((th 'to 'float32) 'to dev))
         (th    (if (= (th 'ndim) 2) ((th 'unsqueeze 0) 'expand (list n 2 3)) th))
         (grid  (nn-affine-grid th sh #f))
         (out   (nn-grid-sample x grid mode pmode #f)))
    (%img-restore out rk)))

(define (img-rotate img angle-deg . rest)
  "Differentiable image rotation by `angle-deg` degrees counter-clockwise (aspect-ratio corrected).
Optional [mode='bilinear] [padding-mode='zeros ('border/'reflection)]."
  (let* ((norm  (%img-as-nchw img))
         (x     (car norm))
         (sh    (x 'shape))
         (h     (caddr sh))
         (w     (cadddr sh))
         (asp   (/ (exact->inexact w) (exact->inexact h)))
         (rad   (* angle-deg (/ 3.141592653589793 180.0)))
         (c     (cos rad))
         (s     (sin rad))
         ;; Aspect-corrected rotation matrix in normalized [-1, 1] coords
         (theta (list (list c (/ (- s) asp) 0.0)
                      (list (* s asp) c     0.0))))
    (apply img-affine img theta rest)))

(define (img-translate img dx-px dy-px . rest)
  "Differentiable sub-pixel image translation by (dx-px, dy-px) pixels.
Optional [mode='bilinear] [padding-mode='zeros ('border/'reflection)]."
  (let* ((norm  (%img-as-nchw img))
         (x     (car norm))
         (sh    (x 'shape))
         (h     (caddr sh))
         (w     (cadddr sh))
         (tx    (/ (* -2.0 dx-px) (exact->inexact w)))
         (ty    (/ (* -2.0 dy-px) (exact->inexact h)))
         (theta (list (list 1.0 0.0 tx)
                      (list 0.0 1.0 ty))))
    (apply img-affine img theta rest)))

(define (img-scale img sx . rest)
  "Differentiable zoom/scale around image center (sx, optional sy=sx; >1 zooms in).
Optional [sy=sx] [mode='bilinear] [padding-mode='zeros]."
  (let* ((sy    (if (and (>= (length rest) 1) (number? (car rest))) (car rest) sx))
         (opts  (if (and (>= (length rest) 1) (number? (car rest))) (cdr rest) rest))
         (theta (list (list (/ 1.0 sx) 0.0 0.0)
                      (list 0.0 (/ 1.0 sy) 0.0))))
    (apply img-affine img theta opts)))

(define (img-shear img shear-x . rest)
  "Differentiable 2D shear transform (shear-x, optional shear-y=0.0)."
  (let* ((shear-y (if (and (>= (length rest) 1) (number? (car rest))) (car rest) 0.0))
         (opts    (if (and (>= (length rest) 1) (number? (car rest))) (cdr rest) rest))
         (theta   (list (list 1.0 (- shear-x) 0.0)
                        (list (- shear-y) 1.0 0.0))))
    (apply img-affine img theta opts)))

(define (img-warp-perspective img H-inv . rest)
  "Differentiable 2D perspective/homography warp using a 3x3 matrix `H-inv` (mapping output -> input normalized [-1,1] coords).
Optional [out-h] [out-w] [mode='bilinear] [padding-mode='zeros]."
  (let* ((norm  (%img-as-nchw img))
         (x     (car norm))
         (rk    (cadr norm))
         (sh    (x 'shape))
         (n     (car sh))
         (ih    (caddr sh))
         (iw    (cadddr sh))
         (oh    (if (and (>= (length rest) 1) (integer? (car rest))) (car rest) ih))
         (ow    (if (and (>= (length rest) 2) (integer? (cadr rest))) (cadr rest) iw))
         (opts  (if (and (>= (length rest) 2) (integer? (car rest))) (cddr rest) rest))
         (mode  (if (>= (length opts) 1) (car opts) 'bilinear))
         (pmode (if (>= (length opts) 2) (cadr opts) 'zeros))
         (dev   (%img-dev x))
         (Hm    (((if (tensor? H-inv) H-inv (tensor H-inv 'dtype 'float32)) 'to 'float32) 'to dev))
         (ys    (tensor-linspace -1.0 1.0 oh 'dtype 'float32 'device dev))
         (xs    (tensor-linspace -1.0 1.0 ow 'dtype 'float32 'device dev))
         (gx    ((xs 'reshape (list 1 ow)) 'expand (list oh ow)))
         (gy    ((ys 'reshape (list oh 1)) 'expand (list oh ow)))
         (ones  (tensor-ones (list oh ow) 'dtype 'float32 'device dev))
         (coords (tensor-stack (list gx gy ones) 2))   ; [oh, ow, 3]
         (warped (@ coords (Hm 't)))                   ; [oh, ow, 3]
         (wdenom (+ (warped [:, :, 2:3]) 1e-8))
         (grid1  (/ (warped [:, :, 0:2]) wdenom))      ; [oh, ow, 2]
         (grid   ((grid1 'unsqueeze 0) 'expand (list n oh ow 2)))
         (out    (nn-grid-sample x grid mode pmode #t)))
    (%img-restore out rk)))

;; ==================== 6. 2D Filtering, Convolution & Denoising ====================

(define (img-convolve img kernel . rest)
  "Apply 2D depthwise convolution of `kernel` ([kH, kW] tensor or nested list) to every channel.
Optional [padding-mode='reflect ('replicate/'constant/'circular)]."
  (let* ((pmode (if (null? rest) 'reflect (car rest)))
         (norm  (%img-as-nchw img))
         (x     (car norm))
         (rk    (cadr norm))
         (c     (cadr (x 'shape)))
         (dev   (%img-dev x))
         (k2    (((if (tensor? kernel) kernel (tensor kernel 'dtype 'float32)) 'to 'float32) 'to dev))
         (ksh   (k2 'shape))
         (kh    (car ksh))
         (kw    (cadr ksh))
         (pl    (// (- kw 1) 2))
         (pr    (- (- kw 1) pl))
         (pt    (// (- kh 1) 2))
         (pb    (- (- kh 1) pt))
         (xp    (nn-pad x (list pl pr pt pb) pmode))
         (w     (((k2 'reshape (list 1 1 kh kw)) 'repeat (list c 1 1 1)) 'contiguous))
         (out   (nn-conv2d xp w #f 1 0 1 c)))
    (%img-restore out rk)))

(define (img-convolve-separable img k1d-x . rest)
  "Fast O(k) separable 2D convolution using 1D horizontal kernel `k1d-x` and optional vertical kernel `k1d-y` (default = k1d-x) and [padding-mode='reflect]."
  (let* ((k1d-y (if (and (>= (length rest) 1) (not (symbol? (car rest)))) (car rest) k1d-x))
         (pmode (cond
                  ((and (>= (length rest) 2) (symbol? (cadr rest))) (cadr rest))
                  ((and (>= (length rest) 1) (symbol? (car rest)))  (car rest))
                  (else 'reflect)))
         (kx    (if (tensor? k1d-x) k1d-x (tensor k1d-x 'dtype 'float32)))
         (ky    (if (tensor? k1d-y) k1d-y (tensor k1d-y 'dtype 'float32)))
         (kx2d  (kx 'reshape (list 1 (kx 'numel))))
         (ky2d  (ky 'reshape (list (ky 'numel) 1))))
    (img-convolve (img-convolve img kx2d pmode) ky2d pmode)))

(define (img-gaussian-kernel ksize sigma)
  "Create a normalized 1D float32 Gaussian kernel tensor of length `ksize` (odd) and std `sigma`."
  (let* ((half (/ (- ksize 1.0) 2.0))
         (xs   (- (tensor-arange ksize 'dtype 'float32) half))
         (g    (exp (/ (- (** xs 2)) (* 2.0 sigma sigma)))))
    (/ g (tensor-sum g))))

(define (img-box-blur img ksize . rest)
  "Fast separable box blur of kernel size `ksize`."
  (let* ((pmode (if (null? rest) 'reflect (car rest)))
         (k1d   (/ (tensor-ones (list ksize) 'dtype 'float32) (exact->inexact ksize))))
    (img-convolve-separable img k1d k1d pmode)))

(define (img-gaussian-blur img sigma . rest)
  "Fast separable Gaussian blur with standard deviation `sigma` and optional [ksize] [padding-mode='reflect]."
  (let* ((ksize (if (and (>= (length rest) 1) (integer? (car rest)))
                    (car rest)
                    (+ (* 2 (max 1 (inexact->exact (ceiling (* 3.0 sigma))))) 1)))
         (pmode (cond
                  ((and (>= (length rest) 2) (symbol? (cadr rest))) (cadr rest))
                  ((and (>= (length rest) 1) (symbol? (car rest)))  (car rest))
                  (else 'reflect)))
         (k1d   (img-gaussian-kernel ksize sigma)))
    (img-convolve-separable img k1d k1d pmode)))

(define (img-sharpen img . rest)
  "Laplacian-based sharpening with optional [amount=1.0]."
  (let* ((amt (if (null? rest) 1.0 (car rest)))
         (k   (list (list 0.0 (- amt) 0.0)
                    (list (- amt) (+ 1.0 (* 4.0 amt)) (- amt))
                    (list 0.0 (- amt) 0.0))))
    (img-clamp (img-convolve img k 'reflect))))

(define (img-unsharp-mask img . rest)
  "Unsharp masking: x + amount * (x - gaussian_blur(x, sigma)). Defaults: sigma=1.5, amount=1.0."
  (let* ((sigma  (if (>= (length rest) 1) (car rest) 1.5))
         (amount (if (>= (length rest) 2) (cadr rest) 1.0))
         (f      (img-to-float img))
         (blur   (img-gaussian-blur f sigma)))
    (img-clamp (+ f (* amount (- f blur))))))

(define (img-median-blur img . rest)
  "Vectorized 2D median filter via `nn-unfold` + `tensor-sort` (default ksize=3; removes salt-and-pepper noise)."
  (let* ((k     (if (null? rest) 3 (car rest)))
         (pad   (// (- k 1) 2))
         (norm  (%img-as-nchw img))
         (x     (car norm))
         (rk    (cadr norm))
         (sh    (x 'shape))
         (n     (car sh)) (c (cadr sh)) (h (caddr sh)) (w (cadddr sh))
         (xp    (nn-pad x (list pad pad pad pad) 'reflect))
         ;; unfold -> [N, C*k*k, H*W] -> [N, C, k*k, H*W]
         (unf   ((nn-unfold xp k 1 0 1) 'reshape (list n c (* k k) (* h w))))
         (srt   (car (tensor-sort unf 2)))
         (mid   (// (* k k) 2))
         (med   ((srt [:, :, mid, :]) 'reshape (list n c h w))))
    (%img-restore med rk)))

(define (img-bilateral-filter img . rest)
  "Vectorized edge-preserving bilateral filter via `nn-unfold`: (img-bilateral-filter img [ksize=5] [sigma-space=2.0] [sigma-color=0.1])."
  (let* ((k     (if (>= (length rest) 1) (car rest) 5))
         (sig-s (if (>= (length rest) 2) (cadr rest) 2.0))
         (sig-c (if (>= (length rest) 3) (caddr rest) 0.1))
         (pad   (// (- k 1) 2))
         (norm  (%img-as-nchw img))
         (x     (car norm))
         (rk    (cadr norm))
         (sh    (x 'shape))
         (n     (car sh)) (c (cadr sh)) (h (caddr sh)) (w (cadddr sh))
         (dev   (%img-dev x))
         ;; Spatial Gaussian weights [1, 1, k*k, 1]
         (g1d   (img-gaussian-kernel k sig-s))
         (g2d   ((tensor-outer g1d g1d) 'to dev))
         (ws    (g2d 'reshape (list 1 1 (* k k) 1)))
         ;; Unfold neighborhood patches -> [N, C, k*k, H*W]
         (xp    (nn-pad x (list pad pad pad pad) 'reflect))
         (patch ((nn-unfold xp k 1 0 1) 'reshape (list n c (* k k) (* h w))))
         (ctr   (x 'reshape (list n c 1 (* h w))))
         ;; Range Gaussian across all channels: exp(-||I_p - I_q||^2 / (2 sigma_c^2))
         (diff2 (tensor-sum (** (- patch ctr) 2) 1 #t))      ; [N, 1, k*k, H*W]
         (wr    (exp (/ (- diff2) (* 2.0 sig-c sig-c))))
         (wt    (* ws wr))                                   ; [N, 1, k*k, H*W]
         (num   (tensor-sum (* patch wt) 2))                 ; [N, C, H*W]
         (den   (+ (tensor-sum wt 2) 1e-8))                  ; [N, 1, H*W]
         (out   ((/ num den) 'reshape (list n c h w))))
    (%img-restore out rk)))

;; ==================== 7. Gradients, Edges, Corners & Pyramids ====================

(define (img-sobel img)
  "Compute 3x3 Sobel gradients. Returns (list gx gy magnitude angle-rad)."
  (let* ((kx  '((-1.0 0.0 1.0) (-2.0 0.0 2.0) (-1.0 0.0 1.0)))
         (ky  '((-1.0 -2.0 -1.0) (0.0 0.0 0.0) (1.0 2.0 1.0)))
         (gx  (img-convolve img kx 'reflect))
         (gy  (img-convolve img ky 'reflect))
         (mag (sqrt (+ (** gx 2) (** gy 2) 1e-12)))
         (ang (atan gy gx)))
    (list gx gy mag ang)))

(define (img-scharr img)
  "Compute 3x3 Scharr gradients (higher rotational accuracy). Returns (list gx gy magnitude angle-rad)."
  (let* ((kx  '((-3.0 0.0 3.0) (-10.0 0.0 10.0) (-3.0 0.0 3.0)))
         (ky  '((-3.0 -10.0 -3.0) (0.0 0.0 0.0) (3.0 10.0 3.0)))
         (gx  (/ (img-convolve img kx 'reflect) 16.0))
         (gy  (/ (img-convolve img ky 'reflect) 16.0))
         (mag (sqrt (+ (** gx 2) (** gy 2) 1e-12)))
         (ang (atan gy gx)))
    (list gx gy mag ang)))

(define (img-laplacian img . rest)
  "Apply 3x3 discrete Laplacian (4-neighbor default; pass #t for 8-neighbor diagonal kernel)."
  (let ((diag? (and (not (null? rest)) (car rest))))
    (img-convolve img
                  (if diag?
                      '((1.0 1.0 1.0) (1.0 -8.0 1.0) (1.0 1.0 1.0))
                      '((0.0 1.0 0.0) (1.0 -4.0 1.0) (0.0 1.0 0.0)))
                  'reflect)))

(define (img-dog img sigma1 sigma2)
  "Difference of Gaussians: gaussian_blur(img, sigma1) - gaussian_blur(img, sigma2)."
  (- (img-gaussian-blur img sigma1) (img-gaussian-blur img sigma2)))

(define (img-canny img . rest)
  "Vectorized Canny edge detector: (img-canny img [low=0.1] [high=0.3] [sigma=1.0] [hyst-iters=16]).
Returns a float32 binary edge map (1.0 = edge, 0.0 = background)."
  (let* ((low   (if (>= (length rest) 1) (car rest) 0.1))
         (high  (if (>= (length rest) 2) (cadr rest) 0.3))
         (sigma (if (>= (length rest) 3) (caddr rest) 1.0))
         (iters (if (>= (length rest) 4) (cadddr rest) 16))
         (gray  (if (>= (img 'ndim) 3) (img-rgb->gray img) (img-to-float img)))
         (norm  (%img-as-nchw gray))
         (x     (car norm))
         (rk    (cadr norm))
         (sh    (x 'shape))
         (n     (car sh)) (h (caddr sh)) (w (cadddr sh))
         (blur  (if (> sigma 0.0) (img-gaussian-blur x sigma) x))
         (sob   (img-sobel blur))
         (mag   (caddr sob))
         (ang   (cadddr sob))
         ;; Normalize magnitude relative to max if thresholds look fractional, or use absolute [0..1] scale
         ;; Quantize gradient angle into [0, 180) degrees
         (deg   (% (* ang (/ 180.0 3.141592653589793)) 180.0))
         ;; Extract 3x3 neighborhood of mag via nn-unfold -> [N, 9, H, W]
         ;; Indices: 0=TL 1=T 2=TR 3=L 4=C 5=R 6=BL 7=B 8=BR
         (mp    (nn-pad mag '(1 1 1 1) 'constant 0.0))
         (nb    ((nn-unfold mp 3 1 0 1) 'reshape (list n 9 h w)))
         (c0    (nb [:, 4:5, :, :]))
         ;; 4 quantized directions:
         ;;   0 deg:  compare L(3) & R(5)
         ;;  45 deg:  compare TR(2) & BL(6)
         ;;  90 deg:  compare T(1) & B(7)
         ;; 135 deg:  compare TL(0) & BR(8)
         (m0    (| (< deg 22.5) (>= deg 157.5)))
         (m45   (& (>= deg 22.5) (< deg 67.5)))
         (m90   (& (>= deg 67.5) (< deg 112.5)))
         (p1    (tensor-where m0 (nb [:, 3:4, :, :])
                  (tensor-where m45 (nb [:, 2:3, :, :])
                    (tensor-where m90 (nb [:, 1:2, :, :]) (nb [:, 0:1, :, :])))))
         (p2    (tensor-where m0 (nb [:, 5:6, :, :])
                  (tensor-where m45 (nb [:, 6:7, :, :])
                    (tensor-where m90 (nb [:, 7:8, :, :]) (nb [:, 8:9, :, :])))))
         (nms   (tensor-where (& (>= c0 p1) (>= c0 p2)) c0 (tensor-zeros-like c0)))
         ;; Double threshold + iterative 3x3 morphological hysteresis
         (strong ((>= nms high) 'to 'float32))
         (weak   ((>= nms low)  'to 'float32)))
    (let loop ((i 0) (edges strong))
      (if (>= i iters)
          (%img-restore edges rk)
          (let ((grown (* (nn-max-pool2d edges 3 1 1) weak)))
            (loop (+ i 1) grown))))))

(define (img-harris-corners img . rest)
  "Vectorized Harris corner detector: (img-harris-corners img [k=0.04] [sigma=1.5] [thresh-ratio=0.01]).
Returns (list response corner-mask)."
  (let* ((k     (if (>= (length rest) 1) (car rest) 0.04))
         (sigma (if (>= (length rest) 2) (cadr rest) 1.5))
         (tr    (if (>= (length rest) 3) (caddr rest) 0.01))
         (gray  (if (>= (img 'ndim) 3) (img-rgb->gray img) (img-to-float img)))
         (norm  (%img-as-nchw gray))
         (x     (car norm))
         (rk    (cadr norm))
         (sob   (img-sobel x))
         (ix    (car sob))
         (iy    (cadr sob))
         (ixx   (img-gaussian-blur (* ix ix) sigma))
         (iyy   (img-gaussian-blur (* iy iy) sigma))
         (ixy   (img-gaussian-blur (* ix iy) sigma))
         (det   (- (* ixx iyy) (* ixy ixy)))
         (trace (+ ixx iyy))
         (R     (- det (* k trace trace)))
         ;; 3x3 local maximum suppression via max-pool2d
         (loc-max (nn-max-pool2d R 3 1 1))
         (rmax    ((R 'max) 'item))
         (mask    ((& (= R loc-max) (> R (* tr (max rmax 1e-8)))) 'to 'float32)))
    (list (%img-restore R rk) (%img-restore mask rk))))

(define (img-gaussian-pyramid img levels . rest)
  "Build a Gaussian pyramid of `levels` scales (each level blurred and downsampled 2x)."
  (let ((sigma (if (null? rest) 1.0 (car rest))))
    (let loop ((k 1) (cur (img-to-float img)) (acc (list (img-to-float img))))
      (if (>= k levels)
          (reverse acc)
          (let* ((norm (%img-as-nchw cur))
                 (x    (car norm))
                 (sh   (x 'shape))
                 (nh   (max 1 (// (caddr sh) 2)))
                 (nw   (max 1 (// (cadddr sh) 2)))
                 (nxt  (img-resize (img-gaussian-blur cur sigma) nh nw 'bilinear)))
            (loop (+ k 1) nxt (cons nxt acc)))))))

(define (img-laplacian-pyramid img levels . rest)
  "Build a Laplacian pyramid of `levels` detail bands (last element is the coarsest residual)."
  (let ((gp (apply img-gaussian-pyramid img levels rest)))
    (let loop ((xs gp) (acc '()))
      (if (null? (cdr xs))
          (reverse (cons (car xs) acc))
          (let* ((cur  (car xs))
                 (nxt  (cadr xs))
                 (norm (%img-as-nchw cur))
                 (sh   ((car norm) 'shape))
                 (up   (img-resize nxt (caddr sh) (cadddr sh) 'bilinear)))
            (loop (cdr xs) (cons (- cur up) acc)))))))

;; ==================== 8. Morphological Operations (100% Tensor) ====================

(define (img-dilate img . rest)
  "Grayscale / binary morphological dilation via `nn-max-pool2d`: (img-dilate img [ksize=3] [iters=1])."
  (let* ((k     (if (>= (length rest) 1) (car rest) 3))
         (iters (if (>= (length rest) 2) (cadr rest) 1))
         (pad   (// (- k 1) 2))
         (norm  (%img-as-nchw img))
         (rk    (cadr norm)))
    (let loop ((i 0) (cur (car norm)))
      (if (>= i iters)
          (%img-restore cur rk)
          (let ((p (nn-pad cur (list pad pad pad pad) 'replicate)))
            (loop (+ i 1) (nn-max-pool2d p k 1 0)))))))

(define (img-erode img . rest)
  "Grayscale / binary morphological erosion (-dilate(-x)): (img-erode img [ksize=3] [iters=1])."
  (- (apply img-dilate (- (img-to-float img)) rest)))

(define (img-open img . rest)
  "Morphological opening (erode then dilate — removes small bright specks)."
  (apply img-dilate (apply img-erode img rest) rest))

(define (img-close img . rest)
  "Morphological closing (dilate then erode — fills small dark holes)."
  (apply img-erode (apply img-dilate img rest) rest))

(define (img-morph-gradient img . rest)
  "Morphological gradient: dilate(x) - erode(x)."
  (- (apply img-dilate img rest) (apply img-erode img rest)))

(define (img-tophat img . rest)
  "White top-hat transform: x - open(x) (highlights bright structures smaller than kernel)."
  (- (img-to-float img) (apply img-open img rest)))

(define (img-blackhat img . rest)
  "Black top-hat transform: close(x) - x (highlights dark structures smaller than kernel)."
  (- (apply img-close img rest) (img-to-float img)))

;; ==================== 9. Frequency Domain (2D FFT) ====================

(define (img-fft2 img)
  "Compute centered 2D FFT of image tensor (DC component shifted to center)."
  (fft-fftshift (fft-fft2 (img-to-float img)) '(-2 -1)))

(define (img-ifft2 spec)
  "Invert a centered 2D FFT spectrum back to a real-valued spatial image tensor."
  (tensor-real (fft-ifft2 (fft-ifftshift spec '(-2 -1)))))

(define (img-fft-magnitude img)
  "Return log(1 + |FFT2(img)|) centered magnitude spectrum (normalized to [0, 1] for viewing)."
  (let* ((mag (log (+ 1.0 (abs (img-fft2 img)))))
         (mx  ((mag 'max) 'item)))
    (if (> mx 1e-8) (/ mag mx) mag)))

(define (%img-freq-radius h w dev)
  (let* ((cy (/ (- h 1.0) 2.0))
         (cx (/ (- w 1.0) 2.0))
         (ys (/ (- (tensor-arange h 'dtype 'float32 'device dev) cy) (max 1.0 (/ h 2.0))))
         (xs (/ (- (tensor-arange w 'dtype 'float32 'device dev) cx) (max 1.0 (/ w 2.0))))
         (yy ((ys 'reshape (list h 1)) 'expand (list h w)))
         (xx ((xs 'reshape (list 1 w)) 'expand (list h w))))
    (sqrt (+ (** xx 2) (** yy 2)))))

(define (img-fft-lowpass img cutoff . rest)
  "Frequency-domain low-pass filter (`cutoff` in (0, 1]; optional [smooth?=#t] for Gaussian vs ideal cutoff)."
  (let* ((smooth? (if (null? rest) #t (car rest)))
         (norm    (%img-as-nchw img))
         (x       (car norm))
         (rk      (cadr norm))
         (sh      (x 'shape))
         (r       (%img-freq-radius (caddr sh) (cadddr sh) (%img-dev x)))
         (mask    (if smooth?
                      (exp (/ (- (** r 2)) (* 2.0 cutoff cutoff)))
                      ((<= r cutoff) 'to 'float32)))
         (spec    (* (img-fft2 x) mask)))
    (%img-restore (img-ifft2 spec) rk)))

(define (img-fft-highpass img cutoff . rest)
  "Frequency-domain high-pass filter (`cutoff` in (0, 1]; optional [smooth?=#t])."
  (let* ((smooth? (if (null? rest) #t (car rest)))
         (norm    (%img-as-nchw img))
         (x       (car norm))
         (rk      (cadr norm))
         (sh      (x 'shape))
         (r       (%img-freq-radius (caddr sh) (cadddr sh) (%img-dev x)))
         (mask    (if smooth?
                      (- 1.0 (exp (/ (- (** r 2)) (* 2.0 cutoff cutoff))))
                      ((> r cutoff) 'to 'float32)))
         (spec    (* (img-fft2 x) mask)))
    (%img-restore (img-ifft2 spec) rk)))

(define (img-fft-bandpass img low-cut high-cut . rest)
  "Frequency-domain band-pass filter passing frequencies in [low-cut, high-cut]."
  (let ((smooth? (if (null? rest) #t (car rest))))
    (- (img-fft-lowpass img high-cut smooth?)
       (img-fft-lowpass img low-cut smooth?))))

;; ==================== 10. Quality Metrics, Noise & Synthetic Generators ====================

(define (img-mse a b)
  "Mean Squared Error between two image tensors (returns float scalar)."
  ((tensor-mean (** (- (img-to-float a) (img-to-float b)) 2)) 'item))

(define (img-psnr a b . rest)
  "Peak Signal-to-Noise Ratio (dB) between two images (default data-range = 1.0)."
  (let* ((dr  (if (null? rest) 1.0 (car rest)))
         (mse (img-mse a b)))
    (if (<= mse 1e-12)
        100.0
        (* 10.0 (/ (log (/ (* dr dr) mse)) (log 10.0))))))

(define (img-ssim a b . rest)
  "Structural Similarity Index (SSIM) between two images (returns scalar in [-1, 1]; 1.0 = identical).
Optional [sigma=1.5] [data-range=1.0]."
  (let* ((sigma (if (>= (length rest) 1) (car rest) 1.5))
         (dr    (if (>= (length rest) 2) (cadr rest) 1.0))
         (c1    (** (* 0.01 dr) 2))
         (c2    (** (* 0.03 dr) 2))
         (xa    (car (%img-as-nchw a)))
         (xb    (car (%img-as-nchw b)))
         (mu-a  (img-gaussian-blur xa sigma))
         (mu-b  (img-gaussian-blur xb sigma))
         (mu-a2 (* mu-a mu-a))
         (mu-b2 (* mu-b mu-b))
         (mu-ab (* mu-a mu-b))
         (s-a2  (- (img-gaussian-blur (* xa xa) sigma) mu-a2))
         (s-b2  (- (img-gaussian-blur (* xb xb) sigma) mu-b2))
         (s-ab  (- (img-gaussian-blur (* xa xb) sigma) mu-ab))
         (num   (* (+ (* 2.0 mu-ab) c1) (+ (* 2.0 s-ab) c2)))
         (den   (* (+ mu-a2 mu-b2 c1) (+ s-a2 s-b2 c2))))
    ((tensor-mean (/ num den)) 'item)))

(define (img-add-gaussian-noise img . rest)
  "Add i.i.d. Gaussian noise N(0, sigma^2) (default sigma=0.05) and clamp to [0, 1]."
  (let* ((sigma (if (null? rest) 0.05 (car rest)))
         (f     (img-to-float img))
         (noise (* sigma (tensor-randn (f 'shape) 'dtype 'float32 'device (%img-dev f)))))
    (img-clamp (+ f noise))))

(define (img-add-salt-pepper-noise img . rest)
  "Add salt-and-pepper impulse noise with probability `prob` (default 0.05)."
  (let* ((prob (if (null? rest) 0.05 (car rest)))
         (f    (img-to-float img))
         (u    (tensor-rand (f 'shape) 'dtype 'float32 'device (%img-dev f)))
         (out  (tensor-where (< u (/ prob 2.0)) (tensor-zeros-like f) f)))
    (tensor-where (> u (- 1.0 (/ prob 2.0))) (tensor-ones-like f) out)))

(define (img-checkerboard h w . rest)
  "Generate a [H, W] float32 checkerboard test image with optional [tile-size=8]."
  (let* ((tile (if (null? rest) 8 (car rest)))
         (ys   (// (tensor-arange h 'dtype 'int64) tile))
         (xs   (// (tensor-arange w 'dtype 'int64) tile))
         (grid (% (+ (ys 'reshape (list h 1)) (xs 'reshape (list 1 w))) 2)))
    (grid 'to 'float32)))

(define (img-gradient-2d h w)
  "Generate a smooth [3, H, W] RGB test gradient image."
  (let* ((xs ((tensor-linspace 0.0 1.0 w 'dtype 'float32) 'reshape (list 1 w)))
         (ys ((tensor-linspace 0.0 1.0 h 'dtype 'float32) 'reshape (list h 1)))
         (r  (xs 'expand (list h w)))
         (g  (ys 'expand (list h w)))
         (b  (* 0.5 (+ (- 1.0 r) g))))
    (tensor-stack (list r g b) 0)))

(define (img-make-grid batch . rest)
  "Tile a 4D [N, C, H, W] image batch into a single [C, gridH, gridW] contact sheet.
Optional [nrow=ceil(sqrt(N))] [padding=2] [pad-value=0.0]."
  (let* ((norm (%img-as-nchw batch))
         (x    (car norm))
         (sh   (x 'shape))
         (n    (car sh)) (c (cadr sh)) (h (caddr sh)) (w (cadddr sh))
         (nrow (if (>= (length rest) 1) (car rest) (max 1 (inexact->exact (ceiling (sqrt n))))))
         (pad  (if (>= (length rest) 2) (cadr rest) 2))
         (pval (if (>= (length rest) 3) (caddr rest) 0.0))
         (ncol (inexact->exact (ceiling (/ (exact->inexact n) nrow))))
         (gh   (+ (* ncol (+ h pad)) pad))
         (gw   (+ (* nrow (+ w pad)) pad))
         (grid (tensor-full (list c gh gw) pval 'dtype 'float32 'device (%img-dev x))))
    (for* (idx 0 n)
      (let* ((row (// idx nrow))
             (col (% idx nrow))
             (y0  (+ pad (* row (+ h pad))))
             (x0  (+ pad (* col (+ w pad)))))
        (grid [:, y0:(+ y0 h), x0:(+ x0 w)] (x [idx, :, :, :]))))
    grid))
