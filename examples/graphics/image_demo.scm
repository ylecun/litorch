;; examples/graphics/image_demo.scm — Comprehensive Tensor Image Processing Showcase (`lib/image.scm`)
;;
;; Demonstrates:
;;   - Synthetic / loaded RGB image tensors ([3, H, W] float32)
;;   - Color spaces (HSV hue shift, Grayscale, Lab), auto-contrast, histogram equalization, Otsu
;;   - Differentiable geometric warps (bicubic rotation, perspective homography)
;;   - Noise & denoising (salt-and-pepper + vectorized Median filter, edge-preserving Bilateral filter)
;;   - Edge & feature detection (Sobel, Canny, Harris corners overlaid on image)
;;   - Morphology (morphological gradient) & Frequency domain (2D FFT log-magnitude spectrum)
;;   - Contact-sheet tiling (`img-make-grid`), PSNR/SSIM metrics, PNG export, and interactive Qt 6 viewer
;;
;; Usage:
;;   ./litorch examples/graphics/image_demo.scm                  ; interactive Qt 6 showcase (synthetic scene)
;;   ./litorch examples/graphics/image_demo.scm photo.png        ; run pipeline on your own PNG/JPG image
;;   ./litorch examples/graphics/image_demo.scm --smoke-test     ; headless verification + save contact sheet

(import "image")
(import "gui")

(define (fmt2 x) (/ (round (* x 100.0)) 100.0))

;; Build a rich synthetic [3, H, W] test scene with smooth gradients, crisp shapes,
;; checkerboard texture, and bright highlight rings (no external image file required).
(define (make-test-scene h w)
  (let* ((base (img-gradient-2d h w))
         (ys   ((tensor-linspace 0.0 1.0 h 'dtype 'float32) 'reshape (list h 1)))
         (xs   ((tensor-linspace 0.0 1.0 w 'dtype 'float32) 'reshape (list 1 w)))
         (yy   (ys 'expand (list h w)))
         (xx   (xs 'expand (list h w)))
         ;; Dark slate background modulated by smooth color gradient
         (img  (* 0.65 base))
         ;; Bright yellow disk in upper-left
         (r1   (sqrt (+ (** (- xx 0.28) 2) (** (- yy 0.32) 2))))
         (m1   ((< r1 0.16) 'to 'float32))
         (c1   ((tensor '(1.0 0.82 0.25) 'dtype 'float32) 'reshape '(3 1 1)))
         (img  (+ (* img (- 1.0 m1)) (* c1 m1)))
         ;; Crisp cyan square + inner dark hole in upper-right (great for Harris corners!)
         (sq   ((& (>= xx 0.56) (<= xx 0.86) (>= yy 0.14) (<= yy 0.48)) 'to 'float32))
         (hole ((& (>= xx 0.64) (<= xx 0.78) (>= yy 0.22) (<= yy 0.40)) 'to 'float32))
         (ring (max (- sq hole) 0.0))
         (c2   ((tensor '(0.25 0.90 1.0) 'dtype 'float32) 'reshape '(3 1 1)))
         (img  (+ (* img (- 1.0 ring)) (* c2 ring)))
         ;; Checkerboard patch in lower-left (great for FFT & Harris corners!)
         (chk  (img-checkerboard h w 10))
         (chm  ((& (>= xx 0.08) (<= xx 0.46) (>= yy 0.58) (<= yy 0.90)) 'to 'float32))
         (chk3 (img-gray->rgb (* 0.9 chk)))
         (img  (+ (* img (- 1.0 chm)) (* chk3 chm)))
         ;; High-frequency concentric rings in lower-right (great for FFT & sharpening!)
         (r2   (sqrt (+ (** (- xx 0.74) 2) (** (- yy 0.74) 2))))
         (rm   ((< r2 0.18) 'to 'float32))
         (wave (* 0.5 (+ 1.0 (cos (* 90.0 r2)))))
         (c3   (tensor-stack (list wave (* 0.4 wave) (- 1.0 (* 0.6 wave))) 0))
         (img  (+ (* img (- 1.0 rm)) (* c3 rm))))
    (img-clamp img)))

;; Colorize a [H, W] scalar map in [0, 1] into a false-color RGB [3, H, W] heatmap
(define (heatmap-rgb m)
  (let* ((x (img-clamp m))
         (r (img-clamp (- (* 1.6 x) 0.2)))
         (g (img-clamp (- 1.4 (* 2.2 (abs (- x 0.55))))))
         (b (img-clamp (- 1.0 (* 1.5 x)))))
    (tensor-stack (list r g b) 0)))

;; Find optional input image path from CLI args (first arg not starting with "-")
(define input-path
  (let loop ((xs *args*))
    (cond
      ((null? xs) #f)
      ((and (> (string-length (car xs)) 0)
            (not (string=? (substring (car xs) 0 1) "-")))
       (car xs))
      (else (loop (cdr xs))))))

(define t0 (time-ms))
(define orig
  (if input-path
      (begin
        (println "Loading image:" input-path)
        (img-resize (img-load input-path) 180 240 'bilinear))
      (make-test-scene 180 240)))

;; ---- Run Tensor Image Processing Pipelines ----
(define hue-shifted (img-saturation (img-hue orig 0.35) 1.3))
(define rotated     (img-rotate orig 22.0 'bicubic 'reflection))
(define noisy       (img-add-salt-pepper-noise orig 0.08))
(define denoised    (img-median-blur noisy 3))
(define bilateral   (img-unsharp-mask (img-bilateral-filter orig 5 2.0 0.12) 1.2 0.8))
(define canny-edges (img-canny orig 0.12 0.32 1.0))
(define harris-res  (img-harris-corners orig 0.04 1.4 0.02))
(define harris-pts  (img-dilate (cadr harris-res) 3 1))
;; Overlay Harris corners in bright magenta/red on darkened grayscale
(define corner-vis
  (let* ((g3  (* 0.55 (img-gray->rgb (img-rgb->gray orig))))
         (col ((tensor '(1.0 0.2 0.45) 'dtype 'float32) 'reshape '(3 1 1))))
    (+ (* g3 (- 1.0 harris-pts)) (* col harris-pts))))
(define morph-grad  (img-auto-contrast (img-morph-gradient (img-rgb->gray orig) 3 1)))
(define fft-spec    (heatmap-rgb (img-fft-magnitude (img-rgb->gray orig))))

;; Build 2x4 Contact Sheet (8 panels)
(define panels
  (list (list "8-Panel Contact Sheet"
              (img-make-grid (tensor-stack (list orig
                                                 hue-shifted
                                                 rotated
                                                 denoised
                                                 bilateral
                                                 (img-gray->rgb canny-edges)
                                                 corner-vis
                                                 fft-spec)
                                           0)
                             4 4 0.12))
        (list "1. Original RGB"                 orig)
        (list "2. HSV Hue Shift + Saturation"   hue-shifted)
        (list "3. Bicubic Rotate 22 deg"        rotated)
        (list "4. Salt-and-Pepper Noisy"        noisy)
        (list "5. Vectorized Median Denoised"   denoised)
        (list "6. Bilateral + Unsharp Mask"     bilateral)
        (list "7. Canny Edge Detection"         (img-gray->rgb canny-edges))
        (list "8. Harris Corners Overlay"       corner-vis)
        (list "9. Morphological Gradient"       (img-gray->rgb morph-grad))
        (list "10. 2D FFT Log-Magnitude"        fft-spec)))

(define elapsed (- (time-ms) t0))
(println (format "Image processing pipeline completed in ~a ms" elapsed))
(println (format "  Otsu threshold (gray): ~a" (fmt2 (img-otsu-threshold orig))))
(println (format "  Salt & Pepper noisy  -> PSNR = ~a dB | SSIM = ~a"
                 (fmt2 (img-psnr orig noisy)) (fmt2 (img-ssim orig noisy))))
(println (format "  Median filter (3x3)  -> PSNR = ~a dB | SSIM = ~a"
                 (fmt2 (img-psnr orig denoised)) (fmt2 (img-ssim orig denoised))))
(println (format "  Bilateral + Unsharp  -> PSNR = ~a dB | SSIM = ~a"
                 (fmt2 (img-psnr orig bilateral)) (fmt2 (img-ssim orig bilateral))))

(define contact-sheet (cadr (car panels)))
(img-save! contact-sheet "/tmp/litorch_image_demo.png")
(println "Saved 8-panel contact sheet to /tmp/litorch_image_demo.png")

;; ---- Interactive Qt 6 Viewer ----
(define app (Application))

(define-class ImageDemoWindow (Window)
  (fields canvas view-combo rot-slider rot-lbl blur-slider blur-lbl info-lbl
          (cur-idx 0) (cur-angle 0) (cur-sigma 0))
  (constructor ()
    (super 'init "LiTorch — Tensor Image Processing Studio (lib/image.scm)" 960 540)
    (setq canvas      (Canvas 920 380)
          view-combo  (apply ComboBox (map car panels))
          rot-lbl     (Label "Live Rotate: 0 deg")
          rot-slider  (Slider -180 180 0)
          blur-lbl    (Label "Live Gaussian Blur: 0.0")
          blur-slider (Slider 0 40 0)
          info-lbl    (Label (format "Median Denoise: PSNR ~a -> ~a dB | SSIM ~a -> ~a | Otsu ~a"
                                     (fmt2 (img-psnr orig noisy))
                                     (fmt2 (img-psnr orig denoised))
                                     (fmt2 (img-ssim orig noisy))
                                     (fmt2 (img-ssim orig denoised))
                                     (fmt2 (img-otsu-threshold orig)))))

    (canvas 'set-min-size! 720 320)

    (view-combo 'on-change
      (lambda (idx txt)
        (setq cur-idx idx)
        (self 'refresh!)))

    (rot-slider 'on-change
      (lambda (v)
        (setq cur-angle v)
        (rot-lbl 'set-text! (format "Live Rotate: ~a deg" v))
        (self 'refresh!)))

    (blur-slider 'on-change
      (lambda (v)
        (setq cur-sigma (/ v 10.0))
        (blur-lbl 'set-text! (format "Live Gaussian Blur: ~a" (fmt2 cur-sigma)))
        (self 'refresh!)))

    (let* ((ctrl (HBox (Label "View:") view-combo rot-lbl rot-slider blur-lbl blur-slider))
           (root (VBox info-lbl ctrl canvas)))
      (ctrl 'set-spacing! 8)
      (root 'set-spacing! 8)
      (root 'set-margins! 10)
      (self 'set-layout! root))
    (self 'refresh!))

  (method (refresh!)
    (let* ((base (cadr (list-ref panels cur-idx)))
           (img  (if (= cur-angle 0) base (img-rotate base cur-angle 'bilinear 'reflection)))
           (img  (if (> cur-sigma 0.05) (img-gaussian-blur img cur-sigma) img)))
      (canvas 'set-tensor! (img-to-uint8 img) #f))))

(define win (ImageDemoWindow))
(win 'show)

(cond
  ((member "--smoke-test" *args*)
   ((field win 'view-combo) 'set-current-index! 8)
   ((field win 'rot-slider) 'set-value! 15)
   ((field win 'blur-slider) 'set-value! 10)
   ((field win 'view-combo) 'set-current-index! 0)
   ((field win 'rot-slider) 'set-value! 0)
   ((field win 'blur-slider) 'set-value! 0)
   (app 'process-events)
   (win 'close)
   (println "PASS: image_demo.scm smoke test"))
  (*interactive*
   (println "REPL live: try (win 'refresh!) or inspect `orig`, `canny-edges`, `fft-spec`"))
  (else
   (app 'run)))
