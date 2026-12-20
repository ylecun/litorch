;; examples/deep-learning/ebm_demo.scm — Energy-Based Model (EBM) Demonstrations + Live Energy Plot
;;
;; Demonstrates three canonical EBM patterns from LeCun et al. (2006):
;;   1. Continuous multi-modal EBM learning the unit circle x^2 + y^2 = 1
;;      with a LIVE Qt 6 energy landscape visualizer during training:
;;        - 2D energy heatmap F(x, y) over [-2, 2] x [-2, 2] with data & GD trajectories
;;        - Interactive click-to-infer: click anywhere (x0, y0) to run y* = argmin_y F(x0, y)
;;        - Live 1D double-well slice y -> F(x0, y)
;;        - Live on-circle vs off-circle energy curves across training epochs
;;   2. Discrete Joint-Embedding EBM (`JointEmbeddingEBM`) trained with Gibbs NLL.
;;   3. Latent-Variable EBM (`LatentEBM`) minimizing over latent variable z:
;;      F(x, y) = min_z E(x, y, z).
;;
;; Usage:
;;   ./litorch examples/deep-learning/ebm_demo.scm              ; live Qt 6 energy plot during training
;;   ./litorch examples/deep-learning/ebm_demo.scm --epochs 200 ; train for 200 epochs
;;   ./litorch examples/deep-learning/ebm_demo.scm --no-gui     ; headless terminal-only mode
;;   ./litorch                                    ; then: (load "examples/deep-learning/ebm_demo.scm")

(import "nnlib")

(define (%ebm-parse-epochs args default-epochs)
  (let loop ((xs args))
    (cond
      ((null? xs) default-epochs)
      ((and (equal? (car xs) "--epochs") (not (null? (cdr xs))))
       (let ((v (string->number (cadr xs))))
         (if (and v (>= v 1))
             (inexact->exact (round v))
             (error "--epochs requires a positive integer, got:" (cadr xs)))))
      ((and (> (string-length (car xs)) 9)
            (equal? (substring (car xs) 0 9) "--epochs="))
       (let ((v (string->number (substring (car xs) 9 (string-length (car xs))))))
         (if (and v (>= v 1))
             (inexact->exact (round v))
             (error "--epochs= requires a positive integer, got:" (car xs)))))
      (else (loop (cdr xs))))))

(define *ebm-no-gui*     (or (member "--no-gui" *args*) #f))
(define *ebm-smoke-test* (or (member "--smoke-test" *args*) #f))
(define *ebm-epochs*     (%ebm-parse-epochs *args* 35))
(define *ebm-has-gui*    (and (not *ebm-no-gui*) (regular-file? "build/liblitorch_qt.so")))

(when *ebm-has-gui*
  (import "gui"))

(torch-manual-seed! 42)

(define (fmt3 x)
  (/ (round (* x 1000.0)) 1000.0))

;; ============================================================================
;; 1. Multi-Modal Continuous EBM on the Unit Circle: x^2 + y^2 = 1
;; ============================================================================

(println "=== 1. Multi-Modal Continuous EBM (Unit Circle x^2 + y^2 = 1) ===")

;; EBM is purely a trainable scalar cost F(x, y) -> [B]
(define *circle-ebm*
  (MLPEBM (Sequential (Linear 2 48) (SiLU) (Linear 48 48) (SiLU) (Linear 48 1))))

;; Inference containers & training loss compose cleanly around *circle-ebm*:
(define *circle-solver*
  (GDInfer *circle-ebm* 'steps 50 'step-size 0.1 'y-shape '(1) 'y-min -2.5 'y-max 2.5))
(define *circle-sampler*
  (LangevinInfer *circle-ebm* 'steps 20 'step-size 0.15 'noise-std 0.02 'y-shape '(1) 'y-min -2.5 'y-max 2.5))
(define *circle-loss*
  (ContrastiveDivergenceLoss *circle-ebm* *circle-sampler* 'from-pos? #t 'init-noise 0.6 'reg 0.05))

;; Generate unit-circle training data and fixed on/off probe sets
(define *circle-n* 400)
(define *circle-theta* ((tensor-rand (list *circle-n* 1)) 'mul (* 2.0 3.141592653589793)))
(define *circle-X* (*circle-theta* 'cos))
(define *circle-Y* (*circle-theta* 'sin))
(define *circle-loader* (DataLoader *circle-X* *circle-Y* 'batch-size 64 'shuffle #t))
(define *circle-trainer*
  (Trainer *circle-loss*
    'loss-fn 'model-loss
    'optimizer "Adam"
    'lr 0.008
    'device 'cpu
    'log-every #f))

;; Probe points to track on-circle vs off-circle energy separation during training
(define *probe-x*
  (tensor '((0.0) (0.6) (-0.6) (0.0) (1.0) (-1.0) (0.707) (-0.707))))
(define *probe-y-on*
  (tensor '((1.0) (0.8) (-0.8) (-1.0) (0.0) (0.0) (0.707) (-0.707))))
(define *probe-y-off*
  (tensor '((0.0) (0.0) ( 0.0) ( 1.8) (1.5) (-1.5) (0.0) ( 1.7))))

(define (eval-circle-probe ebm)
  (no-grad
    (let ((e-on  (((ebm 'energy *probe-x* *probe-y-on*) 'mean) 'item))
          (e-off (((ebm 'energy *probe-x* *probe-y-off*) 'mean) 'item)))
      (list e-on e-off))))

(define (print-circle-summary solver)
  (let* ((x-q    (tensor '((0.0) (0.0) (0.6) (0.6))))
         (y-init (tensor '((0.4) (-0.4) (0.4) (-0.4))))
         (info   (solver 'infer-info x-q 'y-init y-init 'steps 50 'step-size 0.1))
         (y-star (dict-ref info 'y))
         (e-star (dict-ref info 'energy)))
    (println "Inferred modes via y* = argmin_y F(x, y):")
    (for-each
      (lambda (i)
        (let ((xv ((x-q 'select 0 i) 'item))
              (yi ((y-init 'select 0 i) 'item))
              (ys ((y-star 'select 0 i) 'item))
              (es ((e-star 'select 0 i) 'item)))
          (println (format "  x=~a  y_init=~a  =>  y*=~a  (true +/-~a)  F(x,y*)=~a"
                           (fmt3 xv) (fmt3 yi)
                           (fmt3 ys)
                           (fmt3 (sqrt (- 1.0 (* xv xv))))
                           (fmt3 es)))))
      '(0 1 2 3))))

;; ============================================================================
;; Live Qt 6 Energy Landscape Plotter (when GUI is enabled)
;; ============================================================================

(define (%ebm-energy-colormap norm-e)
  "Map normalized energy [H, W] in [0, 1] (0=valley/low, 1=hill/high) to RGB [H, W, 3]."
  ;; Smooth dark-indigo -> teal -> gold -> bright-orange palette
  (let* ((t   (norm-e 'clamp 0.0 1.0))
         (t2  (t 'mul t))
         (t3  (t2 'mul t))
         ;; Red rises smoothly on upper half
         (r   (((((t 'mul 1.6) 'sub 0.45) 'clamp 0.0 1.0) 'mul 0.95) 'add 0.05))
         ;; Green peaks in the middle-upper band (teal -> gold)
         (g   (((((t 'mul 3.14159265) 'sin) 'mul 0.65) 'add (t2 'mul 0.30)) 'add 0.04))
         ;; Blue is strong at low energies (deep valley) and fades at high energies
         (b   ((((t 'mul -0.85) 'add 0.72) 'clamp 0.08 1.0) 'add (t3 'mul 0.25))))
    (tensor-stack (list (r 'clamp 0.0 1.0)
                        (g 'clamp 0.0 1.0)
                        (b 'clamp 0.0 1.0))
                  2)))

(define (%ebm-upsample2x rgb-hw3)
  "Nearest-neighbor 2x upsample [H, W, 3] -> [2H, 2W, 3] for crisp vector overlays."
  (let* ((h (rgb-hw3 'size 0))
         (w (rgb-hw3 'size 1))
         (a (((rgb-hw3 'unsqueeze 1) 'expand (list h 2 w 3)) 'reshape (list (* 2 h) w 3)))
         (b (((a 'unsqueeze 2) 'expand (list (* 2 h) w 2 3)) 'reshape (list (* 2 h) (* 2 w) 3))))
    b))

(define (run-other-demos!)
  ;; ==========================================================================
  ;; 2. Joint-Embedding EBM (`JointEmbeddingEBM`) with Discrete Gibbs NLL
  ;; ==========================================================================
  (println "\n=== 2. Joint-Embedding EBM (Discrete Inference + Gibbs NLL) ===")
  (let* ((n-per 60)
         (c0 (((tensor-randn (list n-per 2)) 'mul 0.3) 'add (tensor '(-2.0 -1.5))))
         (c1 (((tensor-randn (list n-per 2)) 'mul 0.3) 'add (tensor '( 2.0 -1.5))))
         (c2 (((tensor-randn (list n-per 2)) 'mul 0.3) 'add (tensor '( 0.0  2.0))))
         (X  (tensor-cat (list c0 c1 c2) 0))
         (Y  (tensor-cat (list (tensor-zeros (list n-per) 'dtype 'int64)
                               (tensor-ones  (list n-per) 'dtype 'int64)
                               (tensor-full  (list n-per) 2 'dtype 'int64))
                         0))
         (enc-x (Sequential (Linear 2 16) (ReLU) (Linear 16 8)))
         (enc-y (Embedding 3 8))
         (ebm   (JointEmbeddingEBM enc-x enc-y (MSECost)))
         (disc  (DiscreteInfer ebm '(0 1 2) 'beta 1.0))
         (nll   (GibbsNLLLoss disc))
         (tr    (Trainer nll
                  'loss-fn 'model-loss
                  'optimizer "Adam"
                  'lr 0.03
                  'device 'cpu
                  'log-every #f)))
    (tr 'fit! (DataLoader X Y 'batch-size 32 'shuffle #t) 25)
    (let* ((preds (disc 'infer X))
           (acc   (* 100.0 ((((preds 'eq Y) 'to 'float32) 'mean) 'item)))
           (q     (tensor '((-2.0 -1.5) (2.0 -1.5) (0.0 2.0))))
           (probs (disc 'gibbs-probs q)))
      (println (format "Train accuracy via argmin_y F(x, y): ~a%" (/ (round (* acc 10.0)) 10.0)))
      (println "Gibbs P(y | x) at cluster centers:" (tensor->list probs))))

  ;; ==========================================================================
  ;; 3. Latent-Variable EBM (`MinEBM`): F(x, y) = min_z E(x, y, z)
  ;; ==========================================================================
  (println "\n=== 3. Latent-Variable EBM: F(x, y) = min_z E(x, y, z) ===")
  (let* ((inner (FunctionalEBM
                  (lambda (x y z)
                    ;; Latent sign z in {-1, +1}: y = z * sqrt(1 - x^2)
                    (let* ((rad ((tensor-maximum (((x 'mul x) 'neg) 'add 1.0)
                                                 (tensor 0.0))
                                 'sqrt))
                           (pred (rad 'mul z))
                           (diff (y 'sub pred)))
                      (((diff 'mul diff) 'sum -1) 'mul 0.5)))))
         (z-inf (DiscreteInfer inner (list (tensor '(-1.0)) (tensor '(1.0)))))
         (lebm  (MinEBM inner z-inf))
         (x (tensor '((0.0) (0.6) (0.6))))
         (y (tensor '((-1.0) (0.8) (0.0))))
         (z* (lebm 'infer-latent x y))
         (fe (lebm 'energy x y)))
    (println "x  =" (tensor->list x))
    (println "y  =" (tensor->list y))
    (println "z* =" (tensor->list z*))
    (println "F(x, y) = min_z E(x, y, z) =" (tensor->list fe))))

(if (not *ebm-has-gui*)
    (begin
      (*circle-trainer* 'fit! *circle-loader* *ebm-epochs*)
      (print-circle-summary *circle-solver*)
      (run-other-demos!))
    (begin
      (define-class EBMEnergyWindow (Window)
        "Live Qt 6 Energy Landscape visualizer for EBM training and interactive inference."
        (fields ebm trainer loader
                (grid-n 200) (canvas-sz 400) (dom-lo -2.0) (dom-hi 2.0)
                grid-x grid-y slice-ys data-pts
                (cur-epoch 0) (target-epochs *ebm-epochs*) (running? #t) (done-printed? #f)
                (slice-x 0.0) (click-pt #f)
                (on-hist '()) (off-hist '())
                map-canvas slice-canvas curve-canvas
                status-lbl epochs-lbl epochs-spin slice-lbl slice-slider pause-btn step-btn reset-btn timer)

        (constructor (ebm-mod tr ldr . rest)
          (super 'init "LiTorch EBM — Live Energy Landscape F(x, y)" 860 530)
          (setq ebm ebm-mod trainer tr loader ldr)
          (when (not (null? rest))
            (setq target-epochs (car rest)))

          ;; Precompute 2D evaluation grid [N*N, 1] (top row = +dom-hi, bottom = -dom-hi)
          (let* ((xs  (tensor-linspace dom-lo dom-hi grid-n))
                 (ys  (tensor-linspace dom-hi dom-lo grid-n))
                 (gx  (((xs 'unsqueeze 0) 'expand (list grid-n grid-n)) 'reshape (list (* grid-n grid-n) 1)))
                 (gy  (((ys 'unsqueeze 1) 'expand (list grid-n grid-n)) 'reshape (list (* grid-n grid-n) 1)))
                 ;; Sample subset of circle points for overlay
                 (n-ov (min 140 *circle-n*))
                 (ox   (tensor->list ((*circle-X* 'narrow 0 0 n-ov) 'squeeze 1)))
                 (oy   (tensor->list ((*circle-Y* 'narrow 0 0 n-ov) 'squeeze 1))))
            (setq grid-x   gx
                  grid-y   gy
                  slice-ys (tensor-linspace dom-lo dom-hi 120)
                  data-pts (map list ox oy)))

          ;; Widgets
          (setq map-canvas   (Canvas canvas-sz canvas-sz)
                slice-canvas (PlotCanvas 390 195)
                curve-canvas (Canvas 390 195)
                status-lbl   (Label "Epoch 0 | Initializing energy landscape...")
                epochs-lbl   (Label "Epochs:")
                epochs-spin  (SpinBox 1 10000 target-epochs)
                slice-lbl    (Label "Slice x0 = 0.0")
                slice-slider (Slider -100 100 0)
                pause-btn    (Button "Pause")
                step-btn     (Button "+1 Epoch")
                reset-btn    (Button "Reset")
                timer        (Timer))

          (epochs-spin  'set-decimals! 0)
          (epochs-spin  'set-step! 10)
          (map-canvas   'set-min-size! canvas-sz canvas-sz)
          (slice-canvas 'set-min-size! 390 195)
          (curve-canvas 'set-min-size! 390 195)

          ;; Click anywhere on the 2D heatmap to run y* = argmin_y F(x_click, y)
          (map-canvas 'on-mouse-press
            (lambda (px py btn)
              (let ((wx (self 'px->x px))
                    (wy (self 'py->y py)))
                (setq click-pt (list wx wy)
                      slice-x  wx)
                (slice-slider 'set-value! (inexact->exact (round (* (max -1.0 (min 1.0 wx)) 100.0))))
                (slice-lbl 'set-text! (format "Slice x0 = ~a" (fmt3 wx)))
                (self 'render!))))

          (epochs-spin 'on-change
            (lambda (v)
              (setq target-epochs (inexact->exact (round v)))
              (when (and (not running?) (< cur-epoch target-epochs))
                (pause-btn 'set-text! "Resume"))
              (self 'render!)))

          (slice-slider 'on-change
            (lambda (v)
              (setq slice-x (/ v 100.0))
              (slice-lbl 'set-text! (format "Slice x0 = ~a" (fmt3 slice-x)))
              (self 'render!)))

          (pause-btn 'on-click
            (lambda ()
              (setq running? (not running?))
              (pause-btn 'set-text! (if running? "Pause" "Resume"))
              (if running?
                  (begin
                    (when (>= cur-epoch target-epochs)
                      (setq target-epochs (+ cur-epoch 20))
                      (epochs-spin 'set-value! target-epochs))
                    (timer 'start! 40))
                  (timer 'stop!))))

          (step-btn 'on-click
            (lambda ()
              (self 'train-one-epoch!)
              (when (> cur-epoch target-epochs)
                (setq target-epochs cur-epoch)
                (epochs-spin 'set-value! target-epochs))
              (self 'render!)))

          (reset-btn 'on-click
            (lambda ()
              (ebm 'reset-parameters!)
              (trainer 'rebuild-optimizer!)
              (setq cur-epoch 0
                    target-epochs (inexact->exact (round (epochs-spin 'value)))
                    on-hist '()
                    off-hist '()
                    click-pt #f
                    running? #t)
              (pause-btn 'set-text! "Pause")
              (self 'record-probe!)
              (self 'render!)
              (timer 'start! 40)))

          ;; Layout
          (let* ((right-col (VBox slice-canvas curve-canvas))
                 (top-row   (HBox map-canvas right-col))
                 (ctrl-row  (HBox pause-btn step-btn reset-btn epochs-lbl epochs-spin slice-lbl slice-slider))
                 (root      (VBox top-row ctrl-row status-lbl)))
            (right-col 'set-spacing! 8)
            (top-row   'set-spacing! 10)
            (ctrl-row  'set-spacing! 8)
            (root      'set-spacing! 8)
            (root      'set-margins! 10)
            (self 'set-layout! root))

          ;; Training timer: 1 epoch per tick so you watch the energy valley form live!
          (timer 'on-timeout
            (lambda ()
              (when running?
                (self 'train-one-epoch!)
                (self 'render!)
                (when (>= cur-epoch target-epochs)
                  (setq running? #f)
                  (pause-btn 'set-text! "Train +20")
                  (timer 'stop!)
                  (when (not done-printed?)
                    (setq done-printed? #t)
                    (print-circle-summary *circle-solver*)
                    (run-other-demos!))))))

          (self 'record-probe!)
          (self 'render!))

        (method (x->px x) (* (/ (- x dom-lo) (- dom-hi dom-lo)) canvas-sz))
        (method (y->py y) (* (/ (- dom-hi y) (- dom-hi dom-lo)) canvas-sz))
        (method (px->x px) (+ dom-lo (* (/ px canvas-sz) (- dom-hi dom-lo))))
        (method (py->y py) (- dom-hi (* (/ py canvas-sz) (- dom-hi dom-lo))))

        (method (record-probe!)
          (let* ((pr (eval-circle-probe ebm))
                 (eo (car pr))
                 (ef (cadr pr)))
            (setq on-hist  (append on-hist  (list eo))
                  off-hist (append off-hist (list ef)))))

        (method (train-one-epoch!)
          (loader 'for-each-batch
            (lambda (bx by)
              (trainer 'train-step! bx by)))
          (setq cur-epoch (+ cur-epoch 1))
          (self 'record-probe!))

        (method (set-epochs! n)
          "Set target epoch count and update the Epochs spinbox."
          (setq target-epochs (inexact->exact (round n)))
          (epochs-spin 'set-value! target-epochs)
          (self 'render!)
          self)

        (method (start!)
          (setq running? #t)
          (timer 'start! 40))

        (method (render-energy-curves!)
          (let* ((w 390) (h 195)
                 (pad-l 45) (pad-r 15) (pad-t 28) (pad-b 24)
                 (pw (- w pad-l pad-r))
                 (ph (- h pad-t pad-b))
                 (n  (length on-hist)))
            (curve-canvas 'clear "#181824")
            (curve-canvas 'draw-rect pad-l pad-t pw ph #f "#303048" 1.0)
            (curve-canvas 'draw-text pad-l 18 "Training Energy: On-Circle (cyan) vs Off-Circle (orange)" "#e0e0f0" 9)
            (when (>= n 2)
              (let* ((all  (append on-hist off-hist))
                     (ymin (apply min all))
                     (ymax (apply max all))
                     (span (if (< (abs (- ymax ymin)) 1e-6) 1.0 (- ymax ymin)))
                     (to-pts (lambda (ys)
                               (let loop ((i 0) (rest ys) (acc '()))
                                 (if (null? rest)
                                     (reverse acc)
                                     (let ((px (+ pad-l (* (/ i (- n 1.0)) pw)))
                                           (py (+ pad-t (- ph (* (/ (- (car rest) ymin) span) ph)))))
                                       (loop (+ i 1) (cdr rest) (cons (list px py) acc))))))))
                (curve-canvas 'draw-polyline (to-pts off-hist) "#ff8855" 2.2)
                (curve-canvas 'draw-polyline (to-pts on-hist)  "#55e8ff" 2.2)
                (curve-canvas 'draw-text 4 (+ pad-t 10) (format "~a" (fmt3 ymax)) "#9090b0" 8)
                (curve-canvas 'draw-text 4 (+ pad-t ph) (format "~a" (fmt3 ymin)) "#9090b0" 8)
                (curve-canvas 'draw-text (+ pad-l 6) (- h 6)
                              (format "epoch ~a | F_on=~a  F_off=~a"
                                      cur-epoch
                                      (fmt3 (list-ref on-hist (- n 1)))
                                      (fmt3 (list-ref off-hist (- n 1))))
                              "#c0c8e0" 8)))))

        (method (render!)
          ;; 1. Vectorized 2D energy landscape evaluation on [grid-n, grid-n]
          (let* ((bounds
                  (no-grad
                    (let* ((e-flat (ebm 'energy grid-x grid-y))
                           (e-grid (e-flat 'reshape (list grid-n grid-n)))
                           (mn     ((e-grid 'min) 'item))
                           (mx     ((e-grid 'max) 'item))
                           (span   (max 1e-5 (- mx mn)))
                           (norm-e ((e-grid 'sub mn) 'div span))
                           (rgb    (%ebm-upsample2x (%ebm-energy-colormap norm-e))))
                      (map-canvas 'set-tensor! rgb #f)
                      (list mn mx))))
                 (e-min (car bounds))
                 (e-max (cadr bounds)))

            ;; 2. Coordinate axes & unit-circle training data overlay
            (let ((cx (self 'x->px 0.0))
                  (cy (self 'y->py 0.0))
                  (sx (self 'x->px slice-x)))
              (map-canvas 'draw-line 0 cy canvas-sz cy "#ffffff55" 1.0)
              (map-canvas 'draw-line cx 0 cx canvas-sz "#ffffff55" 1.0)
              ;; Vertical line marking active 1D slice x0
              (map-canvas 'draw-line sx 0 sx canvas-sz "#ffe066aa" 1.3)
              ;; Training data points on x^2 + y^2 = 1
              (for-each
                (lambda (pt)
                  (map-canvas 'draw-circle (self 'x->px (car pt)) (self 'y->py (cadr pt))
                              2.0 "#ffffffaa" #f 0.0))
                data-pts)

              ;; 3. Live GD inference arrows from 4 probes (+ optional user click point)
              (let* ((probes (if click-pt
                                 (list (list 0.0 0.35) (list 0.0 -0.35)
                                       (list 0.6 0.35) (list 0.6 -0.35)
                                       click-pt)
                                 (list (list 0.0 0.35) (list 0.0 -0.35)
                                       (list 0.6 0.35) (list 0.6 -0.35))))
                     (px-t (tensor (map (lambda (p) (list (car p))) probes)))
                     (py-t (tensor (map (lambda (p) (list (cadr p))) probes)))
                     (y*   (*circle-solver* 'infer px-t 'y-init py-t 'steps 35 'step-size 0.1)))
                (let loop ((i 0) (ps probes))
                  (when (not (null? ps))
                    (let* ((p     (car ps))
                           (x0    (car p))
                           (y0    (cadr p))
                           (y1    ((y* 'select 0 i) 'item))
                           (ppx   (self 'x->px x0))
                           (ppy0  (self 'y->py y0))
                           (ppy1  (self 'y->py y1))
                           (is-cl (and click-pt (= i (- (length probes) 1))))
                           (col   (if is-cl "#ff44ee" "#44ff88")))
                      (map-canvas 'draw-line ppx ppy0 ppx ppy1 col 2.0)
                      (map-canvas 'draw-circle ppx ppy0 3.5 #f col 1.5)
                      (map-canvas 'draw-circle ppx ppy1 4.5 col "#000000" 1.0))
                    (loop (+ i 1) (cdr ps)))))

              ;; Axis labels & title overlay
              (map-canvas 'draw-rect 0 0 canvas-sz 24 "#00000088" #f 0.0)
              (map-canvas 'draw-text 8 16
                          (format "F(x, y)  Epoch ~a  [low=~a, high=~a]"
                                  cur-epoch (fmt3 e-min) (fmt3 e-max))
                          "#ffffff" 9)
              (map-canvas 'draw-text (- canvas-sz 26) (- cy 4) "+2" "#dddddd" 8)
              (map-canvas 'draw-text 4 (- cy 4) "-2" "#dddddd" 8)
              (map-canvas 'draw-text (+ cx 4) 36 "+2" "#dddddd" 8)
              (map-canvas 'draw-text (+ cx 4) (- canvas-sz 6) "-2" "#dddddd" 8))

            ;; 4. 1D double-well slice plot: y -> F(slice-x, y)
            (no-grad
              (let* ((ns   (slice-ys 'size 0))
                     (sx-t (tensor-full (list ns 1) slice-x))
                     (sy-t (slice-ys 'unsqueeze 1))
                     (se   (tensor->list ((ebm 'energy sx-t sy-t) 'flatten))))
                (slice-canvas 'plot! se "#66e0ff"
                              (format "1D Slice F(x0=~a, y) for y in [-2, 2]" (fmt3 slice-x)))))

            ;; 5. On-circle vs Off-circle energy curves
            (self 'render-energy-curves!)

            ;; 6. Status bar
            (let* ((n  (length on-hist))
                   (eo (list-ref on-hist  (- n 1)))
                   (ef (list-ref off-hist (- n 1))))
              (status-lbl 'set-text!
                          (format "Epoch ~a/~a | F_on=~a  F_off=~a  gap=~a | Click heatmap to infer y* = argmin_y F(x, y)"
                                  cur-epoch target-epochs (fmt3 eo) (fmt3 ef) (fmt3 (- ef eo))))))))

      (define app (Application))
      (define win (EBMEnergyWindow *circle-ebm* *circle-trainer* *circle-loader* *ebm-epochs*))
      (win 'show)

      (cond
        (*ebm-smoke-test*
         (for* (ep 0 *ebm-epochs*)
           (win 'train-one-epoch!)
           (win 'render!)
           (app 'process-events))
         (let* ((pr (eval-circle-probe *circle-ebm*))
                (eo (car pr))
                (ef (cadr pr)))
           (assert (< eo ef) (format "EBM energy on circle (~a) < off circle (~a)" eo ef)))
         (print-circle-summary *circle-solver*)
         (run-other-demos!)
         (win 'close)
         (println "PASS: ebm_demo.scm GUI smoke test"))

        (*interactive*
         ;; Loaded in interactive REPL: start non-blocking live animation and return prompt!
         (win 'start!))

        (else
         ;; Launched as standalone script (`./litorch examples/deep-learning/ebm_demo.scm`): animate live & keep window open!
         (win 'start!)
         (app 'run)))))
