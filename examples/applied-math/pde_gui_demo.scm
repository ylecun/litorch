;; ============================================================================
;; examples/applied-math/pde_gui_demo.scm — Interactive Qt 6 PDE Simulation Studio
;; ============================================================================
;;
;; Live animated graphical showcase of `packages/pde` powered by Qt 6 (`packages/gui`)
;; and PyTorch tensors! Includes 7 distinct PDE paradigms:
;;   1. 2D Wave Tank (9-pt isotropic Laplacian — click/drag to drop ripples!)
;;   2. Gray-Scott Reaction-Diffusion (Turing morphogenesis — click to paint seeds!)
;;   3. 2D Incompressible Navier-Stokes (Pseudo-spectral vorticity Kelvin-Helmholtz!)
;;   4. Cahn-Hilliard Phase Separation (FFT Eyre spinodal decomposition, mass-conserving!)
;;   5. 1D Compressible Euler — Sod Shock Tube (MUSCL-TVD + HLL Riemann solver!)
;;   6. 1D Quantum Tunneling — Split-Step Fourier Schrodinger (unitary TDSE!)
;;   7. 2D Delaunay Triangular P1 FEM — Circular Drumhead Vibration Eigenmodes!
;;
;; Usage:
;;   ./litorch examples/applied-math/pde_gui_demo.scm                ; interactive Qt 6 studio
;;   ./litorch examples/applied-math/pde_gui_demo.scm --repl         ; non-blocking live REPL mode
;;   QT_QPA_PLATFORM=offscreen ./litorch examples/applied-math/pde_gui_demo.scm --smoke-test

(import "pde")
(import "gui")

(define *smoke?* (and (member "--smoke-test" *args*) #t))
(define *repl?*  (and (member "--repl" *args*) #t))

(define (fmt3 x) (/ (round (* (* 1.0 x) 1000.0)) 1000.0))
(define (fmt4 x) (/ (round (* (* 1.0 x) 10000.0)) 10000.0))

;; ==================== Vectorized PyTorch Tensor Colormaps ====================

(define (apply-colormap field01 cmap)
  "Map normalized `[H, W]` float tensor in `[0, 1]` to `[H, W, 3]` RGB float32 tensor."
  (let* ((t (tensor-clamp (tensor-to field01 'float32) 0.0 1.0)))
    (cond
      ((eq? cmap 'icefire)
       ;; Diverging blue -> deep navy -> white/amber -> fiery red (great for waves & vorticity!)
       (let* ((r (tensor-clamp (- (* 2.2 t) 0.7) 0.0 1.0))
              (g (tensor-clamp (- 1.0 (* 2.2 (tensor-abs (- t 0.5)))) 0.0 1.0))
              (b (tensor-clamp (- 1.5 (* 2.2 t)) 0.0 1.0))
              ;; Boost bright core near 0.5 -> dark navy at 0.5 for vorticity/wave pop
              (d (* 2.0 (tensor-abs (- t 0.5))))
              (r2 (tensor-where (>= t 0.5) (tensor-clamp (* 1.6 d) 0.0 1.0) (* 0.12 d)))
              (g2 (tensor-where (>= t 0.5) (tensor-clamp (* 1.1 (* d d)) 0.0 1.0) (tensor-clamp (* 0.95 d) 0.0 1.0)))
              (b2 (tensor-where (>= t 0.5) (* 0.18 d) (tensor-clamp (* 1.5 d) 0.0 1.0))))
         (tensor-stack (list (+ 0.06 (* 0.94 r2))
                             (+ 0.08 (* 0.92 g2))
                             (+ 0.14 (* 0.86 b2))) 2)))
      ((eq? cmap 'viridis)
       (let* ((r (tensor-clamp (+ 0.26 (* -0.35 t) (* 1.08 (* t t))) 0.0 1.0))
              (g (tensor-clamp (+ 0.02 (* 0.92 t) (* -0.04 (* t t))) 0.0 1.0))
              (b (tensor-clamp (+ 0.33 (* 0.85 t) (* -1.05 (* t t))) 0.0 1.0)))
         (tensor-stack (list r g b) 2)))
      ((eq? cmap 'ocean)
       (let* ((r (tensor-clamp (* 1.3 (* t (* t t))) 0.0 1.0))
              (g (tensor-clamp (* 1.15 (* t t)) 0.0 1.0))
              (b (tensor-clamp (+ 0.12 (* 0.88 (sqrt (+ t 1e-6)))) 0.0 1.0)))
         (tensor-stack (list r g b) 2)))
      (else
       ;; 'plasma: deep indigo -> magenta -> bright gold/yellow
       (let* ((r (tensor-clamp (+ 0.05 (* 1.65 t) (* -0.70 (* t t))) 0.0 1.0))
              (g (tensor-clamp (+ (* -0.15 t) (* 1.12 (* t t))) 0.0 1.0))
              (b (tensor-clamp (+ 0.53 (* 0.65 t) (* -1.08 (* t t))) 0.0 1.0)))
         (tensor-stack (list r g b) 2))))))

(define (color-hex-from-val v)
  "Map scalar `v in [0, 1]` to hex `#rrggbb` (icefire diverging palette for FEM triangles)."
  (let* ((t (min 1.0 (max 0.0 (* 1.0 v))))
         (d (* 2.0 (abs (- t 0.5))))
         (r (if (>= t 0.5) (min 1.0 (+ 0.10 (* 0.90 (* 1.4 d)))) (+ 0.08 (* 0.15 d))))
         (g (if (>= t 0.5) (min 1.0 (+ 0.10 (* 0.85 (* d d))))   (min 1.0 (+ 0.10 (* 0.80 d)))))
         (b (if (>= t 0.5) (+ 0.14 (* 0.12 d))                   (min 1.0 (+ 0.16 (* 0.84 (* 1.4 d))))))
         (to-hex (lambda (x)
                   (let* ((n (min 255 (max 0 (inexact->exact (round (* 255.0 x))))))
                          (hi (quotient n 16)) (lo (modulo n 16))
                          (dig "0123456789abcdef"))
                     (string-append (substring dig hi (+ hi 1)) (substring dig lo (+ lo 1)))))))
    (string-append "#" (to-hex r) (to-hex g) (to-hex b))))

;; ==================== Main PDE Simulation Studio Window ====================

(define *pde-names*
  (list
    "1. 2D Wave Tank (Interactive Ripples)"
    "2. Gray-Scott Reaction-Diffusion (Turing Patterns)"
    "3. 2D Navier-Stokes Turbulence (Vorticity FFT)"
    "4. Cahn-Hilliard Phase Separation (FFT Eyre)"
    "5. 1D Compressible Euler — Sod Shock Tube (HLL)"
    "6. 1D Quantum Tunneling — Split-Step Schrodinger"
    "7. 2D Delaunay FEM — Circular Drumhead Eigenmodes"))

(define *cmap-names* (list "Ice/Fire" "Plasma" "Viridis" "Ocean"))
(define *cmap-syms*  (vector 'icefire 'plasma 'viridis 'ocean))

(define-class PDEStudioWindow (Window)
  (fields
    ;; UI widgets
    canvas plot-canvas pde-combo cmap-combo play-btn step-btn reset-btn
    param-label param-slider speed-label speed-slider status-label desc-label
    timer
    ;; Simulation state
    (mode-idx 0) (cmap-idx 0) (running? #t) (speed 2) (param-val 50)
    (sim-t 0.0) (sim-step 0) (dragging? #f)
    ;; Per-PDE state tensors
    w-u w-u-prev w-N w-dx
    gs-u gs-v gs-N
    ns-oh ns-KX ns-KY ns-K2 ns-K2-safe ns-K2-mask ns-dealias ns-N
    ch-phi ch-k2 ch-k4 ch-N ch-mass0
    sod-q0 sod-q1 sod-q2 sod-N sod-dx
    qm-psi (qm-x #f) qm-V qm-K-op qm-L qm-N qm-dx
    (fem-mesh #f) (fem-eigs #f) (fem-mode-k 0))

  (constructor ()
    (super 'init "LiTorch — Interactive PDE Simulation Studio (packages/pde)" 940 760)
    (self 'set-style!
      "QMainWindow, QWidget { background-color: #111520; color: #e2e8f0; font-family: 'Inter', 'DejaVu Sans', sans-serif; }
       QLabel { color: #cbd5e1; }
       QPushButton { background-color: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 5px; padding: 6px 12px; font-weight: bold; }
       QPushButton:hover { background-color: #334155; border-color: #38bdf8; }
       QComboBox { background-color: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 5px; padding: 5px 8px; }
       QSlider::groove:horizontal { height: 6px; background: #1e293b; border-radius: 3px; }
       QSlider::handle:horizontal { width: 14px; background: #38bdf8; margin: -4px 0; border-radius: 7px; }")

    ;; Primary 2D/1D simulation canvas + bottom telemetry PlotCanvas
    (setq canvas      (Canvas 540 540)
          plot-canvas (PlotCanvas 540 160)
          pde-combo   (apply ComboBox *pde-names*)
          cmap-combo  (apply ComboBox *cmap-names*)
          play-btn    (Button "Pause")
          step-btn    (Button "Step")
          reset-btn   (Button "Reset")
          param-label (Label "Parameter:")
          param-slider (Slider 1 100 50)
          speed-label (Label "Steps / frame: 2")
          speed-slider (Slider 1 10 2)
          desc-label  (Label "")
          status-label (Label "Ready")
          timer       (Timer)
          fem-mode-k  0)

    (canvas 'set-min-size! 520 520)
    (canvas 'set-keep-aspect! #t)
    (plot-canvas 'set-min-size! 520 155)
    (desc-label 'set-style! "color: #94a3b8; font-size: 12px; padding: 6px; background: #0f172a; border: 1px solid #1e293b; border-radius: 6px;")
    (status-label 'set-style! "color: #38bdf8; font-family: monospace; font-size: 12px; padding: 4px 8px; background: #0b1120; border-radius: 4px;")

    ;; Wire signals
    (pde-combo 'on-change
      (lambda (idx _txt)
        (self 'select-mode! idx)))

    (cmap-combo 'on-change
      (lambda (idx _txt)
        (setq cmap-idx idx)
        (self 'render!)))

    (play-btn 'on-click
      (lambda ()
        (setq running? (not running?))
        (play-btn 'set-text! (if running? "Pause" "Play"))))

    (step-btn 'on-click
      (lambda ()
        (self 'step-sim!)
        (self 'render!)))

    (reset-btn 'on-click
      (lambda ()
        (self 'init-current-mode!)
        (self 'render!)))

    (param-slider 'on-change
      (lambda (v)
        (setq param-val v)
        (self 'on-param-changed!)))

    (speed-slider 'on-change
      (lambda (v)
        (setq speed v)
        (speed-label 'set-text! (format "Steps / frame: ~a" v))))

    ;; Interactive mouse click/drag on Canvas!
    (canvas 'on-mouse-press
      (lambda (x y _btn)
        (setq dragging? #t)
        (self 'interact-at! x y)))
    (canvas 'on-mouse-move
      (lambda (x y _btns)
        (when dragging? (self 'interact-at! x y))))
    (canvas 'on-mouse-release
      (lambda (_x _y _btn)
        (setq dragging? #f)))

    ;; Layout: Left = Canvas + PlotCanvas, Right = Control Sidebar
    (let* ((title-lbl (Label "PDE Simulation Studio"))
           (pde-lbl   (Label "PDE Benchmark:"))
           (cmap-lbl  (Label "Colormap:"))
           (btn-row   (HBox play-btn step-btn reset-btn))
           (hint-lbl  (Label "Tip: Click or drag on 2D fields\nto drop ripples, paint morphogens,\nor inject fluid vortices!"))
           (sidebar   (VBox title-lbl pde-lbl pde-combo cmap-lbl cmap-combo
                            btn-row param-label param-slider speed-label speed-slider
                            desc-label hint-lbl))
           (left-col  (VBox canvas plot-canvas status-label))
           (main-row  (HBox left-col sidebar)))
      (title-lbl 'set-style! "color: #f8fafc; font-size: 18px; font-weight: bold; padding-bottom: 6px;")
      (hint-lbl  'set-style! "color: #64748b; font-size: 11px; padding-top: 8px;")
      (sidebar 'set-spacing! 10)
      (sidebar 'add-stretch 1)
      (left-col 'set-spacing! 8)
      (main-row 'set-spacing! 14)
      (main-row 'set-margins! 12)
      (self 'set-layout! main-row))

    ;; Initialize Mode 0 (2D Wave Tank) & start animation timer (~30 FPS)
    (self 'select-mode! 0)
    (timer 'on-timeout
      (lambda ()
        (when running?
          (for* (_s 0 speed) (self 'step-sim!))
          (self 'render!))))
    (unless *smoke?*
      (timer 'start! 33)))

  ;; ==================== Mode Selection & Parameter Handling ====================

  (method (select-mode! idx)
    (setq mode-idx idx)
    (cond
      ((= idx 0) (setq cmap-idx 0 param-val 45))
      ((= idx 1) (setq cmap-idx 1 param-val 40))
      ((= idx 2) (setq cmap-idx 0 param-val 25))
      ((= idx 3) (setq cmap-idx 2 param-val 50))
      ((= idx 4) (setq cmap-idx 1 param-val 50))
      ((= idx 5) (setq cmap-idx 3 param-val 55))
      ((= idx 6) (setq cmap-idx 0 param-val 15)))
    (self 'init-current-mode!)
    (param-slider 'set-value! param-val)
    (cmap-combo 'set-current-index! cmap-idx)
    (self 'on-param-changed!)
    (self 'render!))

  (method (on-param-changed!)
    (cond
      ((= mode-idx 0)
       (param-label 'set-text! (format "Wave Damping: ~a" (fmt4 (* 0.0004 param-val)))))
      ((= mode-idx 1)
       (let ((F (+ 0.018 (* 0.00045 param-val))) (k (+ 0.050 (* 0.00018 param-val))))
         (param-label 'set-text! (format "Gray-Scott F=~a, k=~a" (fmt4 F) (fmt4 k)))))
      ((= mode-idx 2)
       (let ((nu (* 0.00015 param-val)))
         (param-label 'set-text! (format "Viscosity nu = ~a" (fmt4 nu)))))
      ((= mode-idx 3)
       (let ((eps (+ 0.35 (* 0.012 param-val))))
         (param-label 'set-text! (format "Interface width eps = ~a" (fmt3 eps)))))
      ((= mode-idx 4)
       (let ((gam (+ 1.1 (* 0.006 param-val))))
         (param-label 'set-text! (format "Adiabatic gamma = ~a" (fmt3 gam)))))
      ((= mode-idx 5)
       (let ((V0 (* 0.6 param-val)))
         (param-label 'set-text! (format "Barrier Height V0 = ~a" (fmt3 V0)))
         ;; Live-update quantum barrier!
         (when qm-x
           (setq qm-V (tensor-where (tensor-logical-and (> qm-x 1.0) (< qm-x 2.0))
                                    (tensor-full-like qm-x V0)
                                    (tensor-zeros-like qm-x))))))
      ((= mode-idx 6)
       (let ((m (min 8 (max 0 (quotient (* (- param-val 1) 9) 100)))))
         (setq fem-mode-k m)
         (let ((lam (if fem-eigs (((dict-ref fem-eigs 'evals) [m]) 'item) 0.0)))
           (param-label 'set-text! (format "FEM Drum Mode #~a (lam=~a)" (+ m 1) (fmt3 lam))))))))

  ;; ==================== Mode Initializers ====================

  (method (init-current-mode!)
    (setq sim-t 0.0 sim-step 0)
    (cond
      ;; 0: 2D Wave Tank (9-pt isotropic Mehrstellen)
      ((= mode-idx 0)
       (let* ((N 96)
              (g (grid-2d -1.0 1.0 N -1.0 1.0 N))
              (X (dict-ref g 'X)) (Y (dict-ref g 'Y))
              (r1 (+ (* (- X -0.35) (- X -0.35)) (* (- Y 0.20) (- Y 0.20))))
              (r2 (+ (* (- X 0.35)  (- X 0.35))  (* (- Y -0.25) (- Y -0.25))))
              (u0 (+ (exp (* -65.0 r1)) (* -0.85 (exp (* -65.0 r2))))))
         (setq w-N N w-dx (dict-ref g 'dx) w-u u0 w-u-prev (u0 'clone))
         (desc-label 'set-text!
           "2D Wave Equation: u_tt = c^2 nabla^2 u\n9-point isotropic Mehrstellen stencil.\nTwo interfering Gaussian droplets.\nClick/drag canvas to drop new ripples!")))

      ;; 1: Gray-Scott Reaction-Diffusion
      ((= mode-idx 1)
       (let* ((N 96)
              (u (tensor-ones (list N N) 'dtype 'float64))
              (v (tensor-zeros (list N N) 'dtype 'float64))
              (c (quotient N 2)))
         ;; Seed central cluster + 3 satellites for rich Turing coral/mitosis growth
         (for* (i (- c 7) (+ c 7))
           (for* (j (- c 7) (+ c 7))
             (tensor-set! u i j 0.50)
             (tensor-set! v i j 0.25)))
         (for* (_s 0 6)
           (let ((ri (+ 16 ((tensor-randint 0 (- N 32) '(1)) 'item)))
                 (rj (+ 16 ((tensor-randint 0 (- N 32) '(1)) 'item))))
             (for* (i (- ri 3) (+ ri 3))
               (for* (j (- rj 3) (+ rj 3))
                 (tensor-set! u i j 0.50)
                 (tensor-set! v i j 0.25)))))
         (setq gs-N N gs-u (+ u (* 0.02 (tensor-rand (list N N) 'dtype 'float64)))
               gs-v (+ v (* 0.02 (tensor-rand (list N N) 'dtype 'float64))))
         (desc-label 'set-text!
           "Gray-Scott Morphogenesis:\nu_t = Du nabla^2 u - u v^2 + F(1-u)\nv_t = Dv nabla^2 v + u v^2 - (F+k)v\nClick/drag to paint morphogen V seeds!")))

      ;; 2: 2D Incompressible Navier-Stokes (Pseudo-Spectral Vorticity)
      ((= mode-idx 2)
       (let* ((N 64) (L (* 2.0 PI))
              (x ((tensor-linspace 0 L (+ N 1) 'dtype 'float64) [0:N]))
              (mg (meshgrid-2d x x))
              (X (car mg)) (Y (cdr mg))
              ;; Double shear layer + multi-vortex perturbation -> Kelvin-Helmholtz roll-up!
              (om0 (+ (* 6.0 (exp (* -18.0 (* (- Y (* 0.35 L)) (- Y (* 0.35 L))))))
                      (* -6.0 (exp (* -18.0 (* (- Y (* 0.65 L)) (- Y (* 0.65 L))))))
                      (* 1.2 (sin (* 2.0 X)) (cos Y))
                      (* 0.6 (cos (* 3.0 X)) (sin (* 2.0 Y)))))
              (kx (tensor (let lp ((i 0) (a '()))
                            (if (>= i N) (reverse a)
                                (let ((f (if (< i (quotient N 2)) i (if (= i (quotient N 2)) 0 (- i N)))))
                                  (lp (+ i 1) (cons (/ (* 2.0 PI f) L) a)))))
                          'dtype 'float64))
              (KX ((kx 'unsqueeze 1) 'expand (list N N)))
              (KY ((kx 'unsqueeze 0) 'expand (list N N)))
              (K2 (+ (* KX KX) (* KY KY)))
              (K2-mask (tensor-where (> K2 0.0) (tensor-ones (list N N) 'dtype 'float64) (tensor-zeros (list N N) 'dtype 'float64)))
              (K2-safe (tensor-where (> K2 0.0) K2 (tensor-ones (list N N) 'dtype 'float64)))
              (kmax (* (/ 2.0 3.0) (* PI (/ N L))))
              (dealias (tensor-where (tensor-logical-and (< (tensor-abs KX) kmax) (< (tensor-abs KY) kmax))
                                     (tensor-ones (list N N) 'dtype 'float64)
                                     (tensor-zeros (list N N) 'dtype 'float64))))
         (setq ns-N N ns-oh (fft-fft2 om0) ns-KX KX ns-KY KY ns-K2 K2
               ns-K2-safe K2-safe ns-K2-mask K2-mask ns-dealias dealias)
         (desc-label 'set-text!
           "2D Incompressible Navier-Stokes:\nomega_t + (u.grad)omega = nu nabla^2 omega\nPseudo-spectral FFT + 2/3 dealiasing + RK4.\nKelvin-Helmholtz double shear instability.\nClick canvas to inject a vortex!")))

      ;; 3: Cahn-Hilliard Phase Separation (FFT Eyre splitting)
      ((= mode-idx 3)
       (let* ((N 80)
              (phi (* 0.15 (tensor-randn (list N N) 'dtype 'float64)))
              (kx (tensor (let lp ((i 0) (a '()))
                            (if (>= i N) (reverse a)
                                (let ((f (if (<= i (quotient N 2)) i (- i N))))
                                  (lp (+ i 1) (cons (/ (* 2.0 PI f) (* 1.0 N)) a)))))
                          'dtype 'float64))
              (k2 (+ (* (kx 'unsqueeze 1) (kx 'unsqueeze 1)) (* (kx 'unsqueeze 0) (kx 'unsqueeze 0)))))
         (setq ch-N N ch-phi phi ch-k2 k2 ch-k4 (* k2 k2) ch-mass0 ((tensor-mean phi) 'item))
         (desc-label 'set-text!
           "Cahn-Hilliard Phase Separation (4th-order):\nphi_t = nabla^2(phi^3 - phi - eps^2 nabla^2 phi)\nSemi-implicit FFT Eyre convex splitting.\nStrictly mass-conserving spinodal coarsening!")))

      ;; 4: 1D Compressible Euler — Sod Shock Tube
      ((= mode-idx 4)
       (let* ((N 120) (dx (/ 1.0 N))
              (gam (+ 1.1 (* 0.006 param-val)))
              (x   (tensor-linspace (* 0.5 dx) (- 1.0 (* 0.5 dx)) N 'dtype 'float64))
              (rho (tensor-where (< x 0.5) (tensor-ones (list N) 'dtype 'float64) (tensor-full (list N) 0.125 'dtype 'float64)))
              (u   (tensor-zeros (list N) 'dtype 'float64))
              (p   (tensor-where (< x 0.5) (tensor-ones (list N) 'dtype 'float64) (tensor-full (list N) 0.100 'dtype 'float64))))
         (setq sod-N N sod-dx dx
               sod-q0 rho
               sod-q1 (* rho u)
               sod-q2 (+ (/ p (- gam 1.0)) (* 0.5 (* rho (* u u)))))
         (desc-label 'set-text!
           "1D Compressible Euler (Sod Shock Tube):\nMUSCL-TVD + HLL Riemann Solver + SSP-RK2.\nCyan=Density rho, Gold=Pressure p,\nCoral=Velocity u. Loops cleanly at t=0.25!")))

      ;; 5: 1D Quantum Tunneling — Split-Step Schrodinger
      ((= mode-idx 5)
       (let* ((N 256) (L 24.0) (dx (/ L N))
              (x  (tensor-linspace (- (* 0.5 L)) (- (* 0.5 L) dx) N 'dtype 'float64))
              (V0 (* 0.6 param-val))
              (V  (tensor-where (tensor-logical-and (> x 1.0) (< x 2.0))
                                (tensor-full-like x V0) (tensor-zeros-like x)))
              ;; Right-moving Gaussian wavepacket centered at x=-4.5 with momentum k0=5.5
              (env (* (expt (* 2.0 PI 0.8) -0.25) (exp (* -0.6 (* (+ x 4.5) (+ x 4.5))))))
              (k0  5.5)
              (psi (tensor-complex (* env (cos (* k0 x))) (* env (sin (* k0 x)))))
              (nrm (sqrt (* dx ((tensor-sum (* (tensor-abs psi) (tensor-abs psi))) 'item))))
              (psi-n (/ psi nrm))
              (ks (tensor (let lp ((j 0) (a '()))
                            (if (>= j N) (reverse a)
                                (let ((f (if (<= j (quotient N 2)) j (- j N))))
                                  (lp (+ j 1) (cons (/ (* 2.0 PI f) L) a)))))
                          'dtype 'float64))
              (dt 0.015)
              (kin-ph (* (* -0.5 dt) (* ks ks)))
              (K-op (tensor-complex (cos kin-ph) (sin kin-ph))))
         (setq qm-N N qm-L L qm-dx dx qm-x x qm-V V qm-psi psi-n qm-K-op K-op)
         (desc-label 'set-text!
           "1D Quantum Tunneling (Split-Step Fourier):\ni d(psi)/dt = -0.5 psi_xx + V(x) psi\nStrang splitting — unitary to ~1e-14!\nAdjust Barrier Height V0 slider live!")))

      ;; 6: 2D Delaunay Triangular P1 FEM — Circular Drumhead Eigenmodes
      ((= mode-idx 6)
       (unless fem-eigs
         (setq fem-mesh (fem-2d-mesh-disk 1.0 7)
               fem-eigs (fem-2d-eigenmodes fem-mesh 9)))
       (desc-label 'set-text!
         "2D Unstructured Delaunay P1 FEM:\nDirichlet Laplacian -nabla^2 u = lambda u\non a circular membrane (Chladni drumhead).\nDrag slider to switch eigenmodes #1..#9!"))))

  ;; ==================== Interactive Mouse Perturbation ====================

  (method (interact-at! mx my)
    (let* ((cw (max 1 (canvas 'width)))
           (ch (max 1 (canvas 'height)))
           ;; Map widget coords to [0, 1]^2 (note: keep-aspect square canvas)
           (side (min cw ch))
           (ox (* 0.5 (- cw side)))
           (oy (* 0.5 (- ch side)))
           (nx (/ (- (* 1.0 mx) ox) side))
           (ny (/ (- (* 1.0 my) oy) side)))
      (when (and (>= nx 0.02) (<= nx 0.98) (>= ny 0.02) (<= ny 0.98))
        (cond
          ((= mode-idx 0)
           ;; Drop a Gaussian ripple into 2D Wave Tank!
           (let* ((g (grid-2d 0.0 1.0 w-N 0.0 1.0 w-N))
                  (X (dict-ref g 'X)) (Y (dict-ref g 'Y))
                  (r2 (+ (* (- X ny) (- X ny)) (* (- Y nx) (- Y nx))))
                  (bump (* 0.8 (exp (* -250.0 r2)))))
             (setq w-u (+ w-u bump) w-u-prev (+ w-u-prev bump))))
          ((= mode-idx 1)
           ;; Paint Gray-Scott V morphogen seed!
           (let ((ci (min (- gs-N 3) (max 2 (inexact->exact (round (* ny (- gs-N 1)))))))
                 (cj (min (- gs-N 3) (max 2 (inexact->exact (round (* nx (- gs-N 1))))))))
             (for* (i (- ci 2) (+ ci 3))
               (for* (j (- cj 2) (+ cj 3))
                 (tensor-set! gs-u i j 0.50)
                 (tensor-set! gs-v i j 0.25)))))
          ((= mode-idx 2)
           ;; Inject localized vortex into 2D Navier-Stokes!
           (let* ((g (grid-2d 0.0 1.0 ns-N 0.0 1.0 ns-N))
                  (X (dict-ref g 'X)) (Y (dict-ref g 'Y))
                  (r2 (+ (* (- X ny) (- X ny)) (* (- Y nx) (- Y nx))))
                  (vort (* 10.0 (exp (* -180.0 r2)))))
             (setq ns-oh (+ ns-oh (fft-fft2 vort)))))))))

  ;; ==================== Per-Frame Simulation Step ====================

  (method (step-sim!)
    (no-grad
      (setq sim-step (+ sim-step 1))
      (cond
        ;; 0: 2D Wave Tank (9-pt isotropic Mehrstellen + slight damping)
        ((= mode-idx 0)
         (let* ((dt   (* 0.45 w-dx))
                (damp (* 0.0004 param-val))
                (lap  (laplacian-2d w-u w-dx w-dx 'bc 'dirichlet 'stencil 9))
                (un   (- (+ (* (- 2.0 damp) w-u) (* (* dt dt) lap)) (* (- 1.0 damp) w-u-prev))))
           (setq w-u-prev w-u w-u un sim-t (+ sim-t dt))))

        ;; 1: Gray-Scott Reaction-Diffusion (4 substeps per step for snappy growth!)
        ((= mode-idx 1)
         (let* ((F (+ 0.018 (* 0.00045 param-val)))
                (k (+ 0.050 (* 0.00018 param-val)))
                (res (gray-scott-2d gs-u gs-v 0.16 0.08 F k 1.0 4 1.0)))
           (setq gs-u (car res) gs-v (cdr res) sim-t (+ sim-t 4.0))))

        ;; 2: 2D Pseudo-Spectral Navier-Stokes (RK4 vorticity step)
        ((= mode-idx 2)
         (let* ((nu (* 0.00015 param-val)) (dt 0.015))
           (define (im-mul F coeff)
             (tensor-complex (- (* (tensor-imag F) coeff)) (* (tensor-real F) coeff)))
           (define (rhs-hat oh)
             (let* ((psi-hat (* (/ oh ns-K2-safe) ns-K2-mask))
                    (ux  (tensor-real (fft-ifft2 (im-mul psi-hat ns-KY))))
                    (uy  (tensor-real (fft-ifft2 (im-mul psi-hat (- ns-KX)))))
                    (ox  (tensor-real (fft-ifft2 (im-mul oh ns-KX))))
                    (oy  (tensor-real (fft-ifft2 (im-mul oh ns-KY))))
                    (adv (* ns-dealias (fft-fft2 (+ (* ux ox) (* uy oy))))))
               (- (- adv) (* nu (* ns-K2 oh)))))
           (let* ((k1 (rhs-hat ns-oh))
                  (k2 (rhs-hat (+ ns-oh (* (* 0.5 dt) k1))))
                  (k3 (rhs-hat (+ ns-oh (* (* 0.5 dt) k2))))
                  (k4 (rhs-hat (+ ns-oh (* dt k3)))))
             (setq ns-oh (+ ns-oh (* (/ dt 6.0) (+ k1 (* 2.0 k2) (* 2.0 k3) k4)))
                   sim-t (+ sim-t dt)))))

        ;; 3: Cahn-Hilliard FFT Eyre step
        ((= mode-idx 3)
         (let* ((eps (+ 0.35 (* 0.012 param-val)))
                (dt  0.6) (S 2.0)
                (den (+ 1.0 (* dt (+ (* S ch-k2) (* (* eps eps) ch-k4)))))
                (nl  (- (* ch-phi (* ch-phi ch-phi)) (* (+ 1.0 S) ch-phi)))
                (nxt (tensor-real (fft-ifft2 (/ (- (fft-fft2 ch-phi) (* dt (* ch-k2 (fft-fft2 nl)))) den)))))
           (setq ch-phi nxt sim-t (+ sim-t dt))))

        ;; 4: 1D Compressible Euler Sod Shock Tube (step by dt=0.002, auto-loop at t=0.25)
        ((= mode-idx 4)
         (if (>= sim-t 0.24)
             (self 'init-current-mode!)
             (let* ((gam (+ 1.1 (* 0.006 param-val)))
                    (r   (tensor-maximum sod-q0 (tensor-full-like sod-q0 1e-10)))
                    (u   (/ sod-q1 r))
                    (p   (tensor-maximum (* (- gam 1.0) (- sod-q2 (* 0.5 (* r (* u u)))))
                                         (tensor-full-like sod-q0 1e-10)))
                    (res (fvm-euler-1d r u p sod-dx 0.003 'gamma gam 'cfl 0.4 'limiter 'minmod))
                    (rn  (dict-ref res 'rho)) (un (dict-ref res 'u)) (pn (dict-ref res 'p)))
               (setq sod-q0 rn sod-q1 (* rn un) sod-q2 (dict-ref res 'E)
                     sim-t (+ sim-t (dict-ref res 't))))))

        ;; 5: 1D Quantum Tunneling (Strang Split-Step Fourier)
        ((= mode-idx 5)
         (if (>= sim-t 2.2)
             (self 'init-current-mode!)
             (let* ((dt 0.015)
                    (ph (* (* -0.5 dt) qm-V))
                    (P-half (tensor-complex (cos ph) (sin ph)))
                    (p1 (* qm-psi P-half))
                    (p2 (fft-ifft (* qm-K-op (fft-fft p1))))
                    (p3 (* p2 P-half)))
               (setq qm-psi p3 sim-t (+ sim-t dt)))))

        ;; 6: 2D FEM Circular Drumhead Harmonic Oscillation
        ((= mode-idx 6)
         (setq sim-t (+ sim-t 0.04))))))

  ;; ==================== Rendering (2D Heatmaps, 1D Curves, & FEM Triangles!) ====================

  (method (render!)
    (no-grad
      (let ((cmap (vector-ref *cmap-syms* cmap-idx)))
        (cond
          ;; ---- 2D Tensor Heatmap Modes (0..3) ----
          ((<= mode-idx 3)
           (let* ((field (cond ((= mode-idx 0) w-u)
                               ((= mode-idx 1) gs-v)
                               ((= mode-idx 2) (tensor-real (fft-ifft2 ns-oh)))
                               (else           ch-phi)))
                  (f01   (cond
                           ((= mode-idx 0) (tensor-clamp (+ 0.5 (* 1.1 field)) 0.0 1.0))
                           ((= mode-idx 1) (tensor-clamp (* 2.8 field) 0.0 1.0))
                           ((= mode-idx 2) (tensor-clamp (+ 0.5 (* 0.08 field)) 0.0 1.0))
                           (else           (tensor-clamp (+ 0.5 (* 0.48 field)) 0.0 1.0))))
                  (rgb   (apply-colormap f01 cmap))
                  (N     (car (field 'shape)))
                  (mid   (quotient N 2))
                  (slice ((field [mid :]) '->list)))
             (canvas 'clear "#0b1120")
             (canvas 'draw-tensor rgb 0 0 540 540 #f 0.0 1.0 #t)
             (let ((pcolor (cond ((= mode-idx 0) "#38bdf8")
                                 ((= mode-idx 1) "#f472b6")
                                 ((= mode-idx 2) "#fb923c")
                                 (else           "#4ade80")))
                   (ptitle (cond ((= mode-idx 0) (format "2D Wave Center Slice (t=~a, max|u|=~a)" (fmt3 sim-t) (fmt3 (pde-linf-norm field))))
                                 ((= mode-idx 1) (format "Morphogen V Center Slice (t=~a, mean V=~a)" (fmt3 sim-t) (fmt4 ((tensor-mean field) 'item))))
                                 ((= mode-idx 2) (format "Vorticity Center Slice (t=~a, max|omega|=~a)" (fmt3 sim-t) (fmt3 (pde-linf-norm field))))
                                 (else           (format "Order Param phi Slice (t=~a, mass drift=~a)"
                                                         (fmt3 sim-t) (fmt4 (abs (- ((tensor-mean field) 'item) ch-mass0))))))))
               (plot-canvas 'plot! slice pcolor ptitle)
               (status-label 'set-text! (format "step=~a | t=~a | grid=~ax~a | min=~a max=~a"
                                                sim-step (fmt3 sim-t) N N
                                                (fmt3 ((field 'min) 'item)) (fmt3 ((field 'max) 'item)))))))

          ;; ---- Mode 4: 1D Sod Shock Tube Multi-Field Canvas ----
          ((= mode-idx 4)
           (let* ((gam (+ 1.1 (* 0.006 param-val)))
                  (r   (tensor-maximum sod-q0 (tensor-full-like sod-q0 1e-10)))
                  (u   (/ sod-q1 r))
                  (p   (tensor-maximum (* (- gam 1.0) (- sod-q2 (* 0.5 (* r (* u u)))))
                                       (tensor-full-like sod-q0 1e-10)))
                  (rl  (r '->list)) (pl (p '->list)) (ul (u '->list))
                  (W   540) (H 540)
                  (pad 46))
             (canvas 'clear "#0b1120")
             ;; Subtle background grid
             (for* (k 0 6)
               (let ((gy (+ pad (* (/ (* 1.0 k) 5.0) (- H (* 2 pad))))))
                 (canvas 'draw-line pad gy (- W pad) gy "#1e293b" 1)))
             (canvas 'draw-line pad pad pad (- H pad) "#475569" 1.5)
             (canvas 'draw-line pad (- H pad) (- W pad) (- H pad) "#475569" 1.5)
             (define (to-pts ys ymax)
               (let ((n (length ys)))
                 (let lp ((i 0) (s ys) (acc '()))
                   (if (null? s)
                       (reverse acc)
                       (let ((px (+ pad (* (/ (* 1.0 i) (- n 1)) (- W (* 2 pad)))))
                             (py (- (- H pad) (* (/ (min ymax (max 0.0 (car s))) ymax) (- H (* 2 pad))))))
                         (lp (+ i 1) (cdr s) (cons (list px py) acc)))))))
             (canvas 'draw-polyline (to-pts rl 1.15) "#38bdf8" 3.0)
             (canvas 'draw-polyline (to-pts pl 1.15) "#facc15" 2.8)
             (canvas 'draw-polyline (to-pts ul 1.15) "#fb7185" 2.8)
             (canvas 'draw-text 60 28 (format "1D Compressible Euler — Sod Shock Tube (t = ~a)" (fmt3 sim-t)) "#f8fafc" 13)
             (canvas 'draw-text 60 54 "Density rho(x)"  "#38bdf8" 11)
             (canvas 'draw-text 200 54 "Pressure p(x)"  "#facc15" 11)
             (canvas 'draw-text 340 54 "Velocity u(x)"  "#fb7185" 11)
             (plot-canvas 'plot! rl "#38bdf8" (format "Density Profile rho(x) | Shock + Contact + Rarefaction (t=~a)" (fmt3 sim-t)))
             (status-label 'set-text! (format "step=~a | t=~a | p*(0.6)=~a | u*(0.6)=~a | mass=~a"
                                              sim-step (fmt3 sim-t)
                                              (fmt3 ((p [(quotient (* 6 sod-N) 10)]) 'item))
                                              (fmt3 ((u [(quotient (* 6 sod-N) 10)]) 'item))
                                              (fmt4 (* sod-dx ((tensor-sum r) 'item)))))))

          ;; ---- Mode 5: 1D Quantum Tunneling (TDSE) ----
          ((= mode-idx 5)
           (let* ((prob  (* (tensor-abs qm-psi) (tensor-abs qm-psi)))
                  (re    (tensor-real qm-psi))
                  (norm  (* qm-dx ((tensor-sum prob) 'item)))
                  (trans (* qm-dx ((tensor-sum (tensor-where (> qm-x 2.0) prob (tensor-zeros-like prob))) 'item)))
                  (pl    (prob '->list)) (rel (re '->list)) (vl (qm-V '->list))
                  (W 540) (H 540) (pad 42) (base-y (- H 90)))
             (canvas 'clear "#090d1a")
             ;; Draw potential barrier rectangle (x in [1.0, 2.0] out of [-12, 12])
             (let* ((bx0 (+ pad (* (/ (+ 1.0 (* 0.5 qm-L)) qm-L) (- W (* 2 pad)))))
                    (bx1 (+ pad (* (/ (+ 2.0 (* 0.5 qm-L)) qm-L) (- W (* 2 pad)))))
                    (V0  (* 0.6 param-val))
                    (bh  (min 340.0 (* 5.5 V0))))
               (canvas 'draw-rect bx0 (- base-y bh) (- bx1 bx0) bh "#334155" "#94a3b8" 1.5)
               (canvas 'draw-text (- bx0 18) (- base-y bh 10) (format "V0=~a" (fmt3 V0)) "#94a3b8" 10))
             ;; Baseline
             (canvas 'draw-line pad base-y (- W pad) base-y "#334155" 1.5)
             (define (curve-pts ys scale y0)
               (let ((n (length ys)))
                 (let lp ((i 0) (s ys) (acc '()))
                   (if (null? s)
                       (reverse acc)
                       (let ((px (+ pad (* (/ (* 1.0 i) (- n 1)) (- W (* 2 pad)))))
                             (py (- y0 (* scale (car s)))))
                         (lp (+ i 1) (cdr s) (cons (list px py) acc)))))))
             (canvas 'draw-polyline (curve-pts rel 100.0 (- base-y 90)) "#38bdf8" 1.6)
             (canvas 'draw-polyline (curve-pts pl  320.0 base-y)         "#facc15" 3.0)
             (canvas 'draw-text 50 28 (format "Quantum Tunneling (Split-Step TDSE, t = ~a)" (fmt3 sim-t)) "#f8fafc" 13)
             (canvas 'draw-text 50 52 "Probability |psi(x,t)|^2" "#facc15" 11)
             (canvas 'draw-text 230 52 "Wavefunction Re(psi)"    "#38bdf8" 11)
             (canvas 'draw-text 400 52 (format "Transmitted: ~a%" (fmt3 (* 100.0 trans))) "#4ade80" 11)
             (plot-canvas 'plot! pl "#facc15" (format "Probability Density |psi|^2 | Unitary Norm = ~a" (fmt4 norm)))
             (status-label 'set-text! (format "step=~a | t=~a | ||psi||^2=~a | T=~a% | R=~a%"
                                              sim-step (fmt3 sim-t) (fmt4 norm)
                                              (fmt3 (* 100.0 trans)) (fmt3 (* 100.0 (- norm trans)))))))

          ;; ---- Mode 6: 2D Delaunay Triangular P1 FEM Drumhead Eigenmodes ----
          ((= mode-idx 6)
           (let* ((nodes (list->vector (dict-ref fem-mesh 'nodes)))
                  (tris  (dict-ref fem-mesh 'triangles))
                  (evs   (dict-ref fem-eigs 'evals))
                  (mode  (list-ref (dict-ref fem-eigs 'modes) fem-mode-k))
                  (lam   ((evs [fem-mode-k]) 'item))
                  (omega (sqrt (max 1e-6 lam)))
                  (amp   (cos (* omega sim-t)))
                  (mmax  (max 1e-9 (pde-linf-norm mode)))
                  (W 540) (H 540) (cx 270.0) (cy 275.0) (rad 215.0))
             (canvas 'clear "#0b1120")
             (for-each
               (lambda (tri)
                 (let* ((i0 (car tri)) (i1 (cadr tri)) (i2 (caddr tri))
                        (p0 (vector-ref nodes i0)) (p1 (vector-ref nodes i1)) (p2 (vector-ref nodes i2))
                        (vavg (/ (+ ((mode [i0]) 'item) ((mode [i1]) 'item) ((mode [i2]) 'item)) 3.0))
                        (val01 (+ 0.5 (* 0.48 (* amp (/ vavg mmax)))))
                        (col  (color-hex-from-val val01))
                        (pts  (list (list (+ cx (* rad (car p0))) (- cy (* rad (cadr p0))))
                                    (list (+ cx (* rad (car p1))) (- cy (* rad (cadr p1))))
                                    (list (+ cx (* rad (car p2))) (- cy (* rad (cadr p2)))))))
                   (canvas 'draw-polygon pts col "#1e293b" 0.8)))
               tris)
             (canvas 'draw-text 24 28
               (format "2D Delaunay P1 FEM — Mode #~a (lam=~a, w=~a)"
                       (+ fem-mode-k 1) (fmt3 lam) (fmt3 omega))
               "#f8fafc" 11)
             ;; Plot harmonic oscillation waveform over one period
             (let ((osc (let lp ((i 0) (a '()))
                          (if (>= i 80) (reverse a)
                              (lp (+ i 1) (cons (* amp (cos (* 2.0 PI (/ (* 1.0 i) 80.0)))) a))))))
               (plot-canvas 'plot! osc "#38bdf8"
                            (format "Membrane Standing Wave cos(sqrt(lam)*t) = ~a" (fmt3 amp))))
             (status-label 'set-text! (format "FEM Mesh: ~a nodes, ~a tris | Mode #~a | lambda=~a | amp=~a"
                                              (vector-length nodes) (length tris) (+ fem-mode-k 1) (fmt3 lam) (fmt3 amp))))))))))

;; ==================== Launch Studio or Headless Smoke Test ====================

(define app (Application))
(define studio (PDEStudioWindow))

(if *smoke?*
    (begin
      (println "=== Running PDE Studio GUI --smoke-test across all 7 PDE modes ===")
      (studio 'show)
      (for* (m 0 7)
        ((field studio 'pde-combo) 'set-current-index! m)
        (studio 'select-mode! m)
        (for* (_k 0 25) (studio 'step-sim!))
        (studio 'render!)
        (app 'process-events)
        (let ((out-p (format "/tmp/pde_gui_mode_~a.png" m)))
          (studio 'save-screenshot! out-p)
          (println (format "  [PASS] Mode ~a (~a) rendered -> ~a" m (list-ref *pde-names* m) out-p))))
      (println "=== PDE Studio GUI smoke test PASSED (all 7 modes)! ===")
      (studio 'close))
    (begin
      (studio 'show)
      (unless *repl?*
        (app 'run))))
