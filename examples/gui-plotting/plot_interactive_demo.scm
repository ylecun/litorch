;; ============================================================================
;; examples/gui-plotting/plot_interactive_demo.scm — Interactive Qt 6 Plot Studio
;; ============================================================================
;;
;; Demonstrates the optional Qt 6 interactivity in `packages/plot`:
;;   - Built-in View & Style Inspector (`'controls? #t` or click "Controls"):
;;       * Switch Theme (`default`, `seaborn`, `ggplot`, `dark`, `classic`)
;;       * Switch Colormap (`viridis`, `plasma`, `inferno`, `coolwarm`, ...)
;;       * Pick Primary Series Color (quick swatches or Qt native Color Dialog)
;;       * Toggle Log X / Log Y, Grid, Legend
;;       * Zoom slider + Zoom/Pan/Reset navigation buttons
;;       * 3D Camera Elevation & Azimuth sliders
;;       * Direct Canvas Mouse Controls: drag 2D plot to pan, drag 3D plot to rotate!
;;   - Custom User Parameter Widgets (`add-slider!`, `add-checkbox!`, `add-dropdown!`,
;;     `add-button!`) AND the one-line `(plt.interact ...)` helper!
;;
;; Usage:
;;   ./litorch examples/gui-plotting/plot_interactive_demo.scm              ; Interactive Qt 6 window
;;   ./litorch examples/gui-plotting/plot_interactive_demo.scm --smoke-test ; Headless UI screenshot test

(import "plot" as 'plt)

(define *smoke-test?* (and (member "--smoke-test" *args*) #t))

;; ==================== Demo 1: Dual 2D + 3D Interactive Explorer ====================
(plt.use-style 'dark)
(define fa   (plt.subplots 1 2 'figsize '(10.8 5.2) 'dpi 100))
(define fig  (car fa))
(define axes (cadr fa))
(define ax2d (car axes))
(define ax3d (cadr axes))

(define *freq*  2.4)
(define *damp*  0.22)
(define *phase* 0.0)
(define *env?*  #t)
(define *wave*  "Damped Sin")

(define (update-plots!)
  ;; 2D parametric waveform
  (ax2d 'clear!)
  (let* ((x   (tensor-linspace 0.0 10.0 180))
         (env (exp (* (- *damp*) x)))
         (y   (cond
                ((string=? *wave* "Chirp")
                 (* env (sin (+ (* *freq* x (+ 0.5 (* 0.12 x))) *phase*))))
                ((string=? *wave* "Beat Wave")
                 (* env (sin (+ (* *freq* x) *phase*)) (cos (* 0.45 x))))
                (else
                 (* env (sin (+ (* *freq* x) *phase*)))))))
    (when *env?*
      (ax2d 'fill-between x (- env) env 'color "#38bdf8" 'alpha 0.16 'label "+/- Envelope")
      (ax2d 'plot x env "r--" 'lw 1.4 'label "Envelope"))
    (ax2d 'plot x y "c-" 'lw 2.4 'label *wave*)
    (ax2d 'axhline 0.0 'color "#64748b" 'ls ":" 'lw 1.0)
    (ax2d 'set-title! (format "2D: ~a (f=~a, d=~a)" *wave* (/ (round (* *freq* 100)) 100.0) (/ (round (* *damp* 100)) 100.0)))
    (ax2d 'set-xlabel! "Time (s)")
    (ax2d 'set-ylabel! "Amplitude")
    (ax2d 'legend 'loc 'upper-right))

  ;; 3D parametric ripple surface (preserve user's current 3D view angle & colormap!)
  (let* ((st   (ax3d 'get-state))
         (el   (dict-ref st 'elev 30.0))
         (az   (dict-ref st 'azim -48.0))
         (cm   (if (dict-ref st 'has-mappable? #f) (dict-ref st 'cmap 'inferno) 'inferno))
         (g    (tensor-linspace -4.0 4.0 24))
         (Xg   ((g 'view '(1 24)) 'expand '(24 24)))
         (Yg   ((g 'view '(24 1)) 'expand '(24 24)))
         (R    (sqrt (+ (* Xg Xg) (* Yg Yg) 1e-6)))
         (Z    (* (exp (* (- *damp*) R)) (cos (+ (* 0.7 *freq* R) *phase*)))))
    (ax3d 'clear!)
    (ax3d 'plot-surface Xg Yg Z 'cmap cm 'elev el 'azim az)
    (ax3d 'colorbar 'label "z")
    (ax3d 'set-title! "3D Ripple Surface (drag to rotate)")))

(fig 'suptitle! "LiTorch Interactive Plot Studio — Sliders, Buttons, Colors & 3D Camera")
(update-plots!)

;; Attach custom interactive widgets directly to the figure's side panel!
(fig 'add-slider! "Frequency" 0.5 6.0 *freq* (lambda (v) (setq *freq* v) (update-plots!)))
(fig 'add-slider! "Damping"   0.0 0.8 *damp* (lambda (v) (setq *damp* v) (update-plots!)))
(fig 'add-dropdown! "Wave:" '("Damped Sin" "Chirp" "Beat Wave") 0
  (lambda (_i txt) (setq *wave* txt) (update-plots!)))
(fig 'add-checkbox! "Show Envelope" *env?* (lambda (b) (setq *env?* b) (update-plots!)))
(fig 'add-button! "Shift Phase (+pi/3)"
  (lambda () (setq *phase* (+ *phase* 1.0472)) (update-plots!)))

(if *smoke-test?*
    (begin
      ;; Render full Qt window with Controls panel expanded and grab screenshot!
      (let ((win (fig 'show 'controls? #t 'block? #f)))
        ((Application) 'process-events)
        (win 'save-screenshot! "/tmp/plot_interactive_ui.png")
        ;; Also test high-level `(plt.interact ...)` one-liner!
        (let ((fig2 (plt.interact
                      (lambda (ax vals)
                        (let* ((k  (dict-ref vals 'k))
                               (s  (dict-ref vals 'sigma))
                               (cm (string->symbol (dict-ref vals 'cmap)))
                               (g  (tensor-linspace -3.0 3.0 24))
                               (Xg ((g 'view '(1 24)) 'expand '(24 24)))
                               (Yg ((g 'view '(24 1)) 'expand '(24 24)))
                               (Z  (* (exp (/ (- (+ (* Xg Xg) (* Yg Yg))) (* 2.0 s s)))
                                      (cos (* k Xg)) (cos (* k Yg)))))
                          (ax 'contourf g g Z 'levels 10 'cmap cm)
                          (ax 'colorbar 'label "f(x,y)")
                          (ax 'set-title! (format "Gabor Field (k=~a, sigma=~a)" (/ (round (* k 100)) 100.0) (/ (round (* s 100)) 100.0)))))
                      (list (list 'k     'slider 0.5 4.0 1.8 "Wave Number k")
                            (list 'sigma 'slider 0.5 2.5 1.4 "Gaussian Sigma")
                            (list 'cmap  'choice '("coolwarm" "viridis" "plasma" "inferno") "Colormap"))
                      'title "plt.interact — 2D Gabor Explorer"
                      'style 'seaborn
                      'figsize '(7.2 4.8)
                      'block? #f)))
          ((Application) 'process-events)
          ((fig2 'window) 'save-screenshot! "/tmp/plot_interact_explorer.png")
          (fig2 'close!))
        (fig 'close!))
      (display "[plot_interactive_demo] Saved /tmp/plot_interactive_ui.png and /tmp/plot_interact_explorer.png\n"))
    (begin
      (display "[plot_interactive_demo] Opening interactive Qt 6 Plot Studio...\n")
      (fig 'show 'controls? #t 'block? #t)))
