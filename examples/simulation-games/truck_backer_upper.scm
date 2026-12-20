;; examples/simulation-games/truck_backer_upper.scm — Widrow & Nguyen "Truck Backer-Upper" (1989/1990)
;;
;; Interactive LiTorch implementation of Bernard Widrow & Derrick Nguyen's classic
;; self-learning neural control benchmark (IJCNN 1989 / IEEE Control Systems 1990):
;;
;;   Stage 1 — Neural Truck Emulator E(theta_t, theta_c, u) -> (dx, dy, dtheta_t, dtheta_c)
;;     Learns the nonlinear articulated tractor-trailer backing kinematics from
;;     random backup steps via supervised MSE training.
;;
;;   Stage 2 — Neural Controller C(x, y, theta_t, theta_c) -> steering angle u
;;     Freezes the Neural Emulator and trains the Controller via Backpropagation
;;     Through Time (BPTT) across unrolled chains:
;;       s_0 -> C -> u_0 -> E -> s_1 -> C -> u_1 -> E -> ... -> s_T -> Dock Loss
;;     using Widrow & Nguyen's 3-lesson curriculum (Easy -> Medium -> Hard poses).
;;
;; Features:
;;   - Interactive Qt 6 loading yard: click & drag anywhere to drop the truck at
;;     any position and heading and watch the neural controller back it into the dock!
;;   - Live side-by-side comparison of True Physics (cyan) vs Neural Emulator rollout (magenta)
;;   - Toggleable authentic 2-Stage Neural Emulator BPTT vs Direct Differentiable Physics BPTT
;;   - Live training animation & dual learning-curve PlotCanvas
;;
;; Usage:
;;   ./litorch examples/simulation-games/truck_backer_upper.scm                ; interactive GUI (auto-trains live)
;;   ./litorch examples/simulation-games/truck_backer_upper.scm --smoke-test   ; headless train + evaluate + PNG capture

(import "gui")
(import "nnlib")

(define PI 3.141592653589793)
(define RAD->DEG (/ 180.0 PI))
(define DEG->RAD (/ PI 180.0))

(define *smoke?* (and (member "--smoke-test" *args*) #t))
(define *repl?*  (and (member "--repl" *args*) #t))

(define (wrap-rad a) (atan (sin a) (cos a)))
(define (clamp-val v lo hi) (max lo (min hi v)))
(define (rand-u lo hi) (+ lo (* (- hi lo) ((tensor-rand '(1)) 'item))))
(define (fmt2 x) (/ (round (* 100.0 x)) 100.0))
(define (fmt1 x) (/ (round (* 10.0 x)) 10.0))

;; ==================== Tractor-Trailer Kinematics ====================
;;
;; World coordinates (meters):
;;   Dock wall at x = 0, target dock bay at (x = 0, y = 0) with theta_t = 0, theta_c = 0.
;;   Truck backs LEFT (toward -x) when heading theta ~ 0 (cab facing +x).
;;   State: (xt, yt, th_t, th_c) where (xt, yt) is trailer rear axle center.
;;   Cab kingpin (hitch) is at (xt + L_TRL*cos(th_t), yt + L_TRL*sin(th_t)).

(define L-CAB 1.05)   ; cab wheelbase (m)
(define L-TRL 2.25)   ; trailer length kingpin -> rear axle (m)
(define DS    0.40)   ; backup step distance per discrete tick (m)
(define U-MAX 0.68)   ; max steering angle (~39 deg)

;; Exact differentiable tractor-trailer backup step delta: [B, 4]
(define (true-kinematics-delta th-t th-c u)
  (let* ((psi  (- th-c th-t))
         (cpsi (tensor-cos psi))
         (dxt  (* (- DS) cpsi (tensor-cos th-t)))
         (dyt  (* (- DS) cpsi (tensor-sin th-t)))
         (dtht (* (/ (- DS) L-TRL) (tensor-sin psi)))
         (dthc (* (/ (- DS) L-CAB) (tensor-tan u))))
    (tensor-cat (list dxt dyt dtht dthc) 1)))

;; Scalar (pure Scheme float) exact kinematics step for smooth real-time animation
(define (scalar-physics-step xt yt th-t th-c u ds-step)
  (let* ((psi  (- th-c th-t))
         (cpsi (cos psi))
         (nxt  (- xt (* ds-step cpsi (cos th-t))))
         (nyt  (- yt (* ds-step cpsi (sin th-t))))
         (ntht (wrap-rad (- th-t (* (/ ds-step L-TRL) (sin psi)))))
         (nthc (wrap-rad (- th-c (* (/ ds-step L-CAB) (tan u))))))
    (list nxt nyt ntht nthc)))

;; Angle-periodic input encodings for Neural Emulator & Controller
(define (emulator-features th-t th-c u)
  (let ((psi (- th-c th-t)))
    (tensor-cat (list (tensor-sin th-t) (tensor-cos th-t)
                      (tensor-sin th-c) (tensor-cos th-c)
                      (tensor-sin psi)  (tensor-cos psi)
                      u) 1)))

(define (controller-features xt yt th-t th-c)
  (let ((psi (- th-c th-t)))
    (tensor-cat (list (/ xt 14.0) (/ yt 10.0)
                      (tensor-sin th-t) (tensor-cos th-t)
                      (tensor-sin th-c) (tensor-cos th-c)
                      (tensor-sin psi)  (tensor-cos psi)) 1)))

;; ==================== Widrow-Nguyen 2-Network Trainer ====================

(define-class WidrowNguyenSystem ()
  (fields emu ctrl opt-emu opt-ctrl
          (use-emulator #t)
          (emu-epochs 0) (ctrl-epochs 0)
          (emu-mse 0.0) (ctrl-loss 0.0)
          (emu-hist '()) (ctrl-hist '())
          ;; Curriculum schedule: 200 emulator steps -> 50 easy + 60 med + 90 hard BPTT steps
          (max-emu-ep 200) (max-ctrl-ep 200))

  (constructor ()
    (self 'reset-networks!))

  (method (reset-networks!)
    (setq emu  (Sequential (Linear 7 48) (Tanh) (Linear 48 48) (Tanh) (Linear 48 4))
          ctrl (Sequential (Linear 8 48) (Tanh) (Linear 48 48) (Tanh) (Linear 48 1))
          opt-emu  (optim-adam (emu 'parameters) 0.008)
          opt-ctrl (optim-adam (ctrl 'parameters) 0.005)
          emu-epochs 0 ctrl-epochs 0
          emu-mse 0.0 ctrl-loss 0.0
          emu-hist '() ctrl-hist '())
    self)

  ;; Stage 1: one batch step of Neural Emulator supervised training
  (method (train-emulator-step!)
    (let* ((B 256)
           (th-t (- (* (tensor-rand (list B 1)) 6.283185) 3.141592))
           (psi  (- (* (tensor-rand (list B 1)) 3.2) 1.6))
           (th-c (+ th-t psi))
           (u    (- (* (tensor-rand (list B 1)) (* 2.0 U-MAX)) U-MAX))
           (pred (emu (emulator-features th-t th-c u)))
           (tgt  (true-kinematics-delta th-t th-c u))
           (loss (nn-mse-loss pred tgt)))
      (optim-zero-grad! opt-emu)
      (loss 'backward!)
      (optim-step! opt-emu)
      (setq emu-epochs (+ emu-epochs 1)
            emu-mse (loss 'item)
            emu-hist (cons emu-mse emu-hist))
      emu-mse))

  ;; Stage 2: one BPTT curriculum step for Controller (through frozen Emulator OR exact physics)
  (method (train-controller-step!)
    ;; 4-stage Widrow-Nguyen curriculum (short stabilizing lessons first -> full yard!)
    (let* ((ep ctrl-epochs)
           (cfg (cond ((< ep 35)  (list 10 1.2  3.8 1.6 0.45 0.008))   ; Lesson 1: Stabilize & dock close
                      ((< ep 80)  (list 24 2.5  7.5 3.8 0.90 0.006))   ; Lesson 2: Mid-yard curves
                      ((< ep 140) (list 40 4.5 11.5 5.8 1.55 0.004))   ; Lesson 3: Sharp angles
                      (else       (list 60 5.5 13.5 6.8 2.05 0.002)))) ; Lesson 4: Past-perpendicular full yard
           (steps   (list-ref cfg 0))
           (x-lo    (list-ref cfg 1))
           (x-hi    (list-ref cfg 2))
           (y-rng   (list-ref cfg 3))
           (ang-rng (list-ref cfg 4))
           (lr      (list-ref cfg 5))
           (B 56))
      (optim-set-lr! opt-ctrl lr)
      (let* ((xt   (+ x-lo (* (tensor-rand (list B 1)) (- x-hi x-lo))))
             (yt   (- (* (tensor-rand (list B 1)) (* 2.0 y-rng)) y-rng))
             (th-t (- (* (tensor-rand (list B 1)) (* 2.0 ang-rng)) ang-rng))
             (psi0 (- (* (tensor-rand (list B 1)) 1.0) 0.5))
             (th-c (+ th-t psi0))
             (jk-pen (tensor-zeros '(1)))
             (u-pen  (tensor-zeros '(1))))
        (for* (k 0 steps)
          (let* ((u     (* U-MAX (tensor-tanh (ctrl (controller-features xt yt th-t th-c)))))
                 ;; Smooth differentiable docking brake at x = 0
                 (gate  (tensor-sigmoid (* 6.0 (- xt 0.10))))
                 (raw-d (if use-emulator
                            (emu (emulator-features th-t th-c u))
                            (true-kinematics-delta th-t th-c u)))
                 (delta (* gate raw-d)))
            (setq xt   (+ xt   (delta [:, 0:1]))
                  yt   (+ yt   (delta [:, 1:2]))
                  th-t (+ th-t (delta [:, 2:3]))
                  th-c (+ th-c (delta [:, 3:4])))
            ;; Smooth angle-wrapped anti-jackknife barrier (keep |psi| < ~56 deg)
            (let* ((psi  (- th-c th-t))
                   (over (nn-relu (- 0.55 (tensor-cos psi)))))
              (setq jk-pen (+ jk-pen (tensor-mean (* over over)))
                    u-pen  (+ u-pen  (tensor-mean (* u u)))))))
        (let* ((psi-f (- th-c th-t))
               (l-x   (tensor-mean (* xt xt)))
               (l-y   (tensor-mean (* yt yt)))
               (l-tht (tensor-mean (- 1.0 (tensor-cos th-t))))
               (l-psi (tensor-mean (- 1.0 (tensor-cos psi-f))))
               (loss  (+ (* 1.5 l-x) (* 3.0 l-y) (* 12.0 l-tht) (* 6.0 l-psi)
                         (* 30.0 (/ jk-pen steps)) (* 0.02 (/ u-pen steps)))))
          (optim-zero-grad! opt-ctrl)
          (loss 'backward!)
          (clip-grad-norm! (ctrl 'parameters) 2.0)
          (optim-step! opt-ctrl)
          (setq ctrl-epochs (+ ctrl-epochs 1)
                ctrl-loss (loss 'item)
                ctrl-hist (cons ctrl-loss ctrl-hist))
          ctrl-loss))))

  ;; Query neural controller steering angle u (radians) for a scalar state
  (method (steer xt yt th-t th-c)
    (let* ((f (controller-features (tensor (list (list xt)))
                                   (tensor (list (list yt)))
                                   (tensor (list (list th-t)))
                                   (tensor (list (list th-c)))))
           (u (* U-MAX (tensor-tanh (ctrl f)))))
      (u 'item)))

  ;; Predict one step using the learned Neural Emulator (for ghost-path visualization!)
  (method (emulator-step xt yt th-t th-c u)
    (let* ((f (emulator-features (tensor (list (list th-t)))
                                 (tensor (list (list th-c)))
                                 (tensor (list (list u)))))
           (d (emu f)))
      (list (+ xt ((d [0, 0]) 'item))
            (+ yt ((d [0, 1]) 'item))
            (wrap-rad (+ th-t ((d [0, 2]) 'item)))
            (wrap-rad (+ th-c ((d [0, 3]) 'item))))))

  ;; Precompute full Neural Emulator ghost rollout from an initial pose
  (method (rollout-emulator x0 y0 tht0 thc0 max-steps)
    (let loop ((k 0) (x x0) (y y0) (tt tht0) (tc thc0) (acc (list (list x0 y0))))
      (if (or (>= k max-steps) (<= x 0.08) (> (abs (wrap-rad (- tc tt))) 1.55))
          (reverse acc)
          (let* ((u (self 'steer x y tt tc))
                 (ns (self 'emulator-step x y tt tc u)))
            (loop (+ k 1) (car ns) (cadr ns) (caddr ns) (cadddr ns)
                  (cons (list (car ns) (cadr ns)) acc)))))))

;; ==================== Interactive Qt 6 Truck Backer-Upper GUI ====================

(define-class TruckBackerApp (Window)
  (fields (cw 720) (ch 540)
          ;; World coordinate viewport: x in [-1.8, 17.2] m, y in [-9.2, 9.2] m
          (wx-min -1.8) (wx-max 17.2) (wy-min -9.2) (wy-max 9.2)
          canvas plot timer sys
          ;; Truck state & simulation
          (start-pose '(10.5 4.8 0.95 0.95))
          (xt 10.5) (yt 4.8) (th-t 0.95) (th-c 0.95) (steer-u 0.0)
          (trail-rear '()) (trail-hitch '()) (emu-ghost '())
          (sim-steps 0) (docked #f) (jackknifed #f) (paused #f)
          ;; Training state machine: 'idle, 'train-emu, 'train-ctrl
          (train-phase 'train-emu)
          ;; Mouse click-and-drag pose placement
          (dragging #f) (drag-x0 0.0) (drag-y0 0.0) (drag-x1 0.0) (drag-y1 0.0)
          ;; Widgets
          lbl-phase lbl-telem lbl-loss btn-train btn-pause)

  (constructor ()
    (super 'init "Widrow-Nguyen Truck Backer-Upper — LiTorch BPTT" 1080 610)
    (self 'set-style! "QWidget { background: #090e1a; color: #e2e8f0; font-family: sans-serif; font-size: 12px; }
                       QPushButton { background: #1e293b; border: 1px solid #334155; border-radius: 5px; padding: 6px 10px; color: #f8fafc; }
                       QPushButton:hover { background: #334155; }
                       QComboBox { background: #1e293b; border: 1px solid #334155; border-radius: 5px; padding: 4px 8px; }")

    (setq sys    (WidrowNguyenSystem)
          canvas (Canvas cw ch)
          plot   (PlotCanvas 310 185))
    (canvas 'set-min-size! cw ch)
    (canvas 'set-keep-aspect! #t)
    (plot   'set-min-size! 300 175)

    (let* ((lbl-title  (Label "Widrow-Nguyen (1989)\nTruck Backer-Upper"))
           (lbl-hint   (Label "Click & drag on yard to place truck\nat any position and heading!"))
           (cb-mode    (ComboBox "2-Stage: Neural Emulator BPTT"
                                 "Direct Differentiable Physics BPTT"))
           (cb-preset  (ComboBox "Sharp Angle (11m, -5m, 60 deg)"
                                 "Easy Offset (8m, 3m, 15 deg)"
                                 "Near Jackknife (9.5m, 4m, psi=45)"
                                 "Past Perpendicular (115 deg!)"))
           (btn-rand   (Button "Random Pose"))
           (btn-replay (Button "Replay Backup"))
           (side       (VBox))
           (row1       (HBox))
           (row2       (HBox))
           (root       (HBox)))

      (setq lbl-phase (Label "Training Stage 1: Neural Emulator...")
            lbl-telem (Label "x=0.0  y=0.0  th=0 deg")
            lbl-loss  (Label "Emu MSE: --  |  Ctrl Loss: --")
            btn-train (Button "Retrain (BPTT)")
            btn-pause (Button "Pause"))

      (lbl-title 'set-style! "font-size: 16px; font-weight: bold; color: #38bdf8;")
      (lbl-hint  'set-style! "font-size: 11px; color: #94a3b8;")
      (lbl-phase 'set-style! "font-size: 12px; font-weight: bold; color: #facc15;")
      (lbl-telem 'set-style! "font-family: monospace; font-size: 11px; color: #cbd5e1;")
      (lbl-loss  'set-style! "font-family: monospace; font-size: 11px; color: #4ade80;")

      (cb-mode 'on-change
        (lambda (idx txt)
          (set-field! sys 'use-emulator (= idx 0))
          (self 'start-training!)))

      (cb-preset 'on-change
        (lambda (idx txt)
          (cond ((= idx 0) (self 'set-start-pose! 11.0 -5.0 (* 60.0 DEG->RAD) (* 60.0 DEG->RAD)))
                ((= idx 1) (self 'set-start-pose! 8.0   3.0 (* 15.0 DEG->RAD) (* 15.0 DEG->RAD)))
                ((= idx 2) (self 'set-start-pose! 9.5   4.0 (* -35.0 DEG->RAD) (* 12.0 DEG->RAD)))
                ((= idx 3) (self 'set-start-pose! 11.5  4.8 (* 115.0 DEG->RAD) (* 115.0 DEG->RAD))))))

      (btn-train  'on-click (lambda () (self 'start-training!)))
      (btn-rand   'on-click (lambda () (self 'random-pose!)))
      (btn-replay 'on-click (lambda () (self 'reset-truck!)))
      (btn-pause  'on-click (lambda ()
                              (setq paused (not paused))
                              (btn-pause 'set-text! (if paused "Resume" "Pause"))))

      ;; Mouse click & drag on yard canvas to place truck at custom pose!
      (canvas 'on-mouse-press
        (lambda (mx my btn)
          (let ((wpt (self 'screen->world mx my)))
            (setq dragging #t
                  drag-x0 (clamp-val (car wpt) 2.2 15.5)
                  drag-y0 (clamp-val (cadr wpt) -7.8 7.8)
                  drag-x1 (+ drag-x0 2.0)
                  drag-y1 drag-y0))))
      (canvas 'on-mouse-move
        (lambda (mx my btns)
          (when dragging
            (let ((wpt (self 'screen->world mx my)))
              (setq drag-x1 (car wpt) drag-y1 (cadr wpt))
              (self 'render!)))))
      (canvas 'on-mouse-release
        (lambda (mx my btn)
          (when dragging
            (setq dragging #f)
            (let* ((dx (- drag-x1 drag-x0))
                   (dy (- drag-y1 drag-y0))
                   (ang (if (> (+ (* dx dx) (* dy dy)) 0.09)
                            (atan dy dx)
                            0.0)))
              (self 'set-start-pose! drag-x0 drag-y0 ang ang)))))

      (row1 'set-spacing! 6)
      (row1 'add btn-train) (row1 'add btn-rand)
      (row2 'set-spacing! 6)
      (row2 'add btn-replay) (row2 'add btn-pause)

      (side 'set-spacing! 8)
      (side 'set-margins! 8 8 8 8)
      (side 'add lbl-title)
      (side 'add lbl-hint)
      (side 'add (Label "Training Method:"))
      (side 'add cb-mode)
      (side 'add (Label "Initial Pose Presets:"))
      (side 'add cb-preset)
      (side 'add row1)
      (side 'add row2)
      (side 'add lbl-phase)
      (side 'add lbl-loss)
      (side 'add lbl-telem)
      (side 'add (Label "Learning Curve (BPTT Loss):"))
      (side 'add plot)
      (side 'add-stretch 1)

      (root 'set-margins! 10 10 10 10)
      (root 'set-spacing! 10)
      (root 'add canvas 1)
      (root 'add side 0)
      (self 'set-layout! root))

    (setq timer (Timer))
    (timer 'on-timeout (lambda () (self 'tick!)))
    (self 'set-start-pose! 11.0 -5.0 (* 60.0 DEG->RAD) (* 60.0 DEG->RAD))
    (self 'render!))

  ;; World <-> Screen coordinate transforms (preserving uniform scale!)
  (method (world->screen wx wy)
    (let* ((sx (/ cw (- wx-max wx-min)))
           (sy (/ ch (- wy-max wy-min)))
           (s  (min sx sy))
           (ox (* 0.5 (- cw (* s (- wx-max wx-min)))))
           (oy (* 0.5 (- ch (* s (- wy-max wy-min))))))
      (list (+ ox (* (- wx wx-min) s))
            (- ch (+ oy (* (- wy wy-min) s))))))

  (method (world-scale)
    (min (/ cw (- wx-max wx-min)) (/ ch (- wy-max wy-min))))

  (method (screen->world px py)
    (let* ((s  (self 'world-scale))
           (ox (* 0.5 (- cw (* s (- wx-max wx-min)))))
           (oy (* 0.5 (- ch (* s (- wy-max wy-min))))))
      (list (+ wx-min (/ (- px ox) s))
            (+ wy-min (/ (- (- ch py) oy) s)))))

  (method (start-training!)
    (sys 'reset-networks!)
    (setq train-phase (if (field sys 'use-emulator) 'train-emu 'train-ctrl)
          paused #f)
    (btn-pause 'set-text! "Pause")
    (self 'reset-truck!))

  (method (set-start-pose! x0 y0 tht0 thc0)
    (setq start-pose (list x0 y0 tht0 thc0))
    (self 'reset-truck!))

  (method (random-pose!)
    (let* ((x0 (rand-u 6.5 14.0))
           (y0 (rand-u -6.8 6.8))
           (tht0 (rand-u -2.2 2.2))
           (thc0 (wrap-rad (+ tht0 (rand-u -0.45 0.45)))))
      (self 'set-start-pose! x0 y0 tht0 thc0)))

  (method (reset-truck!)
    (setq xt (list-ref start-pose 0)
          yt (list-ref start-pose 1)
          th-t (list-ref start-pose 2)
          th-c (list-ref start-pose 3)
          steer-u 0.0
          sim-steps 0
          docked #f
          jackknifed #f
          trail-rear (list (list xt yt))
          trail-hitch (list (list (+ xt (* L-TRL (cos th-t)))
                                  (+ yt (* L-TRL (sin th-t))))))
    ;; Recompute Neural Emulator ghost prediction when trained
    (if (and (field sys 'use-emulator) (>= (field sys 'emu-epochs) 50))
        (setq emu-ghost (sys 'rollout-emulator xt yt th-t th-c 90))
        (setq emu-ghost '()))
    (self 'render!))

  (method (step-truck-once!)
    (when (and (not docked) (not jackknifed) (< sim-steps 130))
      (setq steer-u (sys 'steer xt yt th-t th-c))
      ;; Sub-step physics (2 x DS/2) for crisp smooth animation
      (let* ((s1 (scalar-physics-step xt yt th-t th-c steer-u (* 0.5 DS)))
             (s2 (scalar-physics-step (car s1) (cadr s1) (caddr s1) (cadddr s1) steer-u (* 0.5 DS))))
        (setq xt (car s2) yt (cadr s2) th-t (caddr s2) th-c (cadddr s2)
              sim-steps (+ sim-steps 1)
              trail-rear  (cons (list xt yt) trail-rear)
              trail-hitch (cons (list (+ xt (* L-TRL (cos th-t)))
                                      (+ yt (* L-TRL (sin th-t)))) trail-hitch))
        (when (<= xt 0.08)
          (setq xt (max 0.0 xt) docked #t))
        (when (> (abs (wrap-rad (- th-c th-t))) 1.52)
          (setq jackknifed #t)))))

  ;; Main 30 FPS GUI tick: advances live training OR animates truck backing into dock
  (method (tick!)
    (cond
      ((eq? train-phase 'train-emu)
       (for* (i 0 12)
         (when (< (field sys 'emu-epochs) (field sys 'max-emu-ep))
           (sys 'train-emulator-step!)))
       (lbl-phase 'set-text! (format "Stage 1: Emulator (~a/~a)"
                                     (field sys 'emu-epochs) (field sys 'max-emu-ep)))
       (lbl-loss 'set-text! (format "Emu MSE: ~a" (fmt2 (* 1000.0 (field sys 'emu-mse)))))
       (self 'update-plot!)
       (when (>= (field sys 'emu-epochs) (field sys 'max-emu-ep))
         (setq train-phase 'train-ctrl))
       (self 'render!))

      ((eq? train-phase 'train-ctrl)
       (for* (i 0 3)
         (when (< (field sys 'ctrl-epochs) (field sys 'max-ctrl-ep))
           (sys 'train-controller-step!)))
       (let ((ep (field sys 'ctrl-epochs)))
         (lbl-phase 'set-text! (format "Stage 2: BPTT Ctrl (~a/~a)" ep (field sys 'max-ctrl-ep)))
         (lbl-loss 'set-text! (format "Emu MSE: ~ae-3 | BPTT: ~a"
                                      (fmt2 (* 1000.0 (field sys 'emu-mse)))
                                      (fmt2 (field sys 'ctrl-loss))))
         (self 'update-plot!)
         ;; Periodically preview current controller progress live on the yard!
         (when (or (= (% ep 15) 0) (>= ep (field sys 'max-ctrl-ep)))
           (self 'reset-truck!)
           (for* (k 0 45) (self 'step-truck-once!)))
         (when (>= ep (field sys 'max-ctrl-ep))
           (setq train-phase 'idle)
           (lbl-phase 'set-text! "Trained! Drag on yard to test.")
           (self 'reset-truck!)))
       (self 'render!))

      (else
       (when (and (not paused) (not dragging))
         (self 'step-truck-once!)
         (self 'render!)))))

  (method (update-plot!)
    (let ((hist (if (eq? train-phase 'train-emu)
                    (reverse (field sys 'emu-hist))
                    (reverse (field sys 'ctrl-hist)))))
      (when (>= (length hist) 2)
        (plot 'plot! hist
              (if (eq? train-phase 'train-emu) "#facc15" "#38bdf8")
              (if (eq? train-phase 'train-emu) "Stage 1: Emulator MSE" "Stage 2: Controller BPTT Loss")))))

  ;; Draw rotated rectangle centered at (cx, cy) in world coords
  (method (draw-world-box cx cy len wid angle fill stroke lw)
    (let* ((hl (* 0.5 len)) (hw (* 0.5 wid))
           (ca (cos angle)) (sa (sin angle))
           (corners (list (list (- hl) (- hw))
                          (list    hl  (- hw))
                          (list    hl     hw)
                          (list (- hl)    hw)))
           (pts (map (lambda (c)
                       (let ((rx (- (* (car c) ca) (* (cadr c) sa)))
                             (ry (+ (* (car c) sa) (* (cadr c) ca))))
                         (self 'world->screen (+ cx rx) (+ cy ry))))
                     corners)))
      (canvas 'draw-polygon pts fill stroke lw)))

  (method (render!)
    (canvas 'clear "#0b1120")
    (let ((s (self 'world-scale)))
      ;; 1. Loading yard gridlines
      (for* (gx 0 18 2)
        (let ((p1 (self 'world->screen gx wy-min))
              (p2 (self 'world->screen gx wy-max)))
          (canvas 'draw-line (car p1) (cadr p1) (car p2) (cadr p2) "#162036" 1.0)))
      (for* (gy -8 9 2)
        (let ((p1 (self 'world->screen 0.0 gy))
              (p2 (self 'world->screen wx-max gy)))
          (canvas 'draw-line (car p1) (cadr p1) (car p2) (cadr p2)
                  (if (= gy 0) "#224a38" "#162036") (if (= gy 0) 1.5 1.0))))

      ;; 2. Dock wall (x <= 0) + yellow/black safety stripes + target bay at (0, 0)
      (let* ((wall-tl (self 'world->screen wx-min wy-max))
             (wall-br (self 'world->screen 0.0 wy-min))
             (bay-tl  (self 'world->screen -0.35 1.35))
             (bay-br  (self 'world->screen 0.05 -1.35))
             (dock0   (self 'world->screen 0.0 0.0)))
        (canvas 'draw-rect (car wall-tl) (cadr wall-tl)
                           (- (car wall-br) (car wall-tl))
                           (- (cadr wall-br) (cadr wall-tl))
                           "#1e293b" "#475569" 1.5)
        ;; Target loading bay highlight
        (canvas 'draw-rect (car bay-tl) (cadr bay-tl)
                           (- (car bay-br) (car bay-tl))
                           (- (cadr bay-br) (cadr bay-tl))
                           "#14532d" "#4ade80" 2.2)
        ;; Dock rubber bumpers
        (let ((b1 (self 'world->screen 0.0 0.72))
              (b2 (self 'world->screen 0.0 -0.72)))
          (canvas 'draw-rect (- (car b1) 4) (- (cadr b1) 5) 9 10 "#facc15" "#0f172a" 1.0)
          (canvas 'draw-rect (- (car b2) 4) (- (cadr b2) 5) 9 10 "#facc15" "#0f172a" 1.0))
        (canvas 'draw-circle (car dock0) (cadr dock0) 5.0 "#4ade80" "#ffffff" 1.2)
        (canvas 'draw-text (+ (car wall-tl) 8) (- (cadr dock0) 4) "DOCK" "#4ade80" 10)
        (canvas 'draw-text (+ (car wall-tl) 8) (+ (cadr dock0) 10) "(0, 0)" "#86efac" 9))

      ;; 3. Neural Emulator Ghost Rollout (magenta dashed dots)
      (when (pair? emu-ghost)
        (let loop ((pts emu-ghost) (i 0))
          (when (pair? pts)
            (when (= (% i 2) 0)
              (let ((sp (self 'world->screen (caar pts) (cadar pts))))
                (canvas 'draw-circle (car sp) (cadr sp) 2.6 "#e879f9" #f)))
            (loop (cdr pts) (+ i 1)))))

      ;; 4. True Physics Trajectory Trails (hitch amber, trailer rear cyan)
      (when (>= (length trail-hitch) 2)
        (canvas 'draw-polyline
                (map (lambda (p) (self 'world->screen (car p) (cadr p))) trail-hitch)
                "#88f59e0b" 1.6))
      (when (>= (length trail-rear) 2)
        (canvas 'draw-polyline
                (map (lambda (p) (self 'world->screen (car p) (cadr p))) trail-rear)
                "#38bdf8" 2.4))

      ;; 5. Articulated Semi-Trailer & Cab with Steerable Front Wheels!
      (let* ((hx (+ xt (* L-TRL (cos th-t))))
             (hy (+ yt (* L-TRL (sin th-t))))
             ;; Trailer body center
             (tcx (+ xt (* 0.5 L-TRL (cos th-t))))
             (tcy (+ yt (* 0.5 L-TRL (sin th-t))))
             ;; Cab body center (extending slightly forward from hitch along th-c)
             (ccx (+ hx (* 0.42 L-CAB (cos th-c))))
             (ccy (+ hy (* 0.42 L-CAB (sin th-c))))
             ;; Front axle center of cab
             (fx (+ hx (* L-CAB (cos th-c))))
             (fy (+ hy (* L-CAB (sin th-c))))
             (nx (- (sin th-c))) (ny (cos th-c))
             (ntx (- (sin th-t))) (nty (cos th-t)))

        ;; Trailer rear wheels
        (self 'draw-world-box (+ xt (* 0.48 ntx)) (+ yt (* 0.48 nty)) 0.52 0.20 th-t "#0f172a" "#64748b" 1.0)
        (self 'draw-world-box (- xt (* 0.48 ntx)) (- yt (* 0.48 nty)) 0.52 0.20 th-t "#0f172a" "#64748b" 1.0)
        ;; Semi-trailer box
        (self 'draw-world-box tcx tcy (+ L-TRL 0.45) 1.02 th-t "#cbd5e1" "#38bdf8" 2.0)
        ;; Trailer stripe & rear bumper marker
        (let ((r1 (self 'world->screen xt yt))
              (h1 (self 'world->screen hx hy)))
          (canvas 'draw-line (car r1) (cadr r1) (car h1) (cadr h1) "#64748b" 1.2)
          (canvas 'draw-circle (car r1) (cadr r1) 4.0 "#ef4444" "#ffffff" 1.0))

        ;; Cab steerable front wheels (turned by steer-u!)
        (let ((w-ang (+ th-c steer-u)))
          (self 'draw-world-box (+ fx (* 0.44 nx)) (+ fy (* 0.44 ny)) 0.46 0.18 w-ang "#facc15" "#0f172a" 1.0)
          (self 'draw-world-box (- fx (* 0.44 nx)) (- fy (* 0.44 ny)) 0.46 0.18 w-ang "#facc15" "#0f172a" 1.0))
        ;; Cab rear drive wheels
        (self 'draw-world-box (+ hx (* 0.44 nx)) (+ hy (* 0.44 ny)) 0.44 0.18 th-c "#0f172a" "#94a3b8" 1.0)
        (self 'draw-world-box (- hx (* 0.44 nx)) (- hy (* 0.44 ny)) 0.44 0.18 th-c "#0f172a" "#94a3b8" 1.0)
        ;; Cab body + windshield
        (self 'draw-world-box ccx ccy (+ L-CAB 0.35) 0.90 th-c "#ef4444" "#fecaca" 1.8)
        (self 'draw-world-box (+ hx (* 0.65 L-CAB (cos th-c)))
                              (+ hy (* 0.65 L-CAB (sin th-c)))
                              0.28 0.72 th-c "#38bdf8" "#0f172a" 1.0)
        ;; Fifth-wheel hitch pin
        (let ((hp (self 'world->screen hx hy)))
          (canvas 'draw-circle (car hp) (cadr hp) 4.0 "#facc15" "#0f172a" 1.2)))

      ;; 6. Click-and-drag placement arrow preview
      (when dragging
        (let ((p0 (self 'world->screen drag-x0 drag-y0))
              (p1 (self 'world->screen drag-x1 drag-y1)))
          (canvas 'draw-line (car p0) (cadr p0) (car p1) (cadr p1) "#facc15" 2.5)
          (canvas 'draw-circle (car p0) (cadr p0) 6.0 "#facc15" "#ffffff" 1.5)
          (canvas 'draw-text (+ (car p0) 10) (- (cadr p0) 8) "Release to back up!" "#fef08a" 10)))

      ;; 7. Legend & Status Overlay on Yard
      (canvas 'draw-rect (- cw 238) 10 228 66 "#cc090e1a" "#334155" 1.0)
      (canvas 'draw-line (- cw 226) 26 (- cw 202) 26 "#38bdf8" 2.5)
      (canvas 'draw-text (- cw 194) 30 "True Physics Trailer Path" "#e2e8f0" 10)
      (canvas 'draw-circle (- cw 214) 46 3.0 "#e879f9" #f)
      (canvas 'draw-text (- cw 194) 50 "Neural Emulator Prediction" "#f0abfc" 10)
      (canvas 'draw-line (- cw 226) 64 (- cw 202) 64 "#f59e0b" 2.0)
      (canvas 'draw-text (- cw 194) 68 "Cab Kingpin (Hitch) Path" "#fde68a" 10)

      ;; Status banner when docked or jackknifed
      (cond
        (docked
         (let* ((yerr (abs yt))
                (aerr (abs (* (wrap-rad th-t) RAD->DEG)))
                (good? (and (< yerr 0.65) (< aerr 15.0))))
           (canvas 'draw-rect 175 14 310 44 (if good? "#dd06281e" "#dd2b1e08")
                              (if good? "#4ade80" "#facc15") 1.8)
           (canvas 'draw-text 195 34
                              (if good? "DOCKED SUCCESSFULLY!" "REACHED DOCK WALL")
                              (if good? "#4ade80" "#facc15") 13)
           (canvas 'draw-text 195 50
                              (format "y-err: ~a m  |  angle: ~a deg  (~a steps)"
                                      (fmt2 yerr) (fmt1 aerr) sim-steps)
                              "#e2e8f0" 10)))
        (jackknifed
         (canvas 'draw-rect 215 14 240 40 "#dd2b0c12" "#f87171" 1.8)
         (canvas 'draw-text 255 39 "JACKKNIFED! Retraining..." "#f87171" 13)))

      ;; Telemetry sidebar text
      (lbl-telem 'set-text!
        (format "x=~a m  y=~a m\ntrailer=~a deg  hitch=~a deg\nsteer=~a deg  steps=~a"
                (fmt2 xt) (fmt2 yt)
                (fmt1 (* (wrap-rad th-t) RAD->DEG))
                (fmt1 (* (wrap-rad (- th-c th-t)) RAD->DEG))
                (fmt1 (* steer-u RAD->DEG))
                sim-steps))
      (canvas 'update!))))

;; ==================== Entrypoint ====================

(define app (Application))
(define demo (TruckBackerApp))
(demo 'show)

(cond
  (*smoke?*
   ;; Run full authentic 2-stage Widrow-Nguyen training headlessly and verify docking!
   (let ((sys (field demo 'sys)))
     (for* (i 0 200) (sys 'train-emulator-step!))
     (for* (i 0 200) (sys 'train-controller-step!))
     (set-field! demo 'train-phase 'idle)
     (demo 'set-start-pose! 11.0 -5.0 (* 60.0 DEG->RAD) (* 60.0 DEG->RAD))
     (while (and (not (field demo 'docked))
                 (not (field demo 'jackknifed))
                 (< (field demo 'sim-steps) 120))
       (demo 'step-truck-once!))
     (demo 'update-plot!)
     (demo 'render!)
     (app 'process-events)
     ((field demo 'canvas) 'save! "/tmp/truck_backer_upper_frame.png")
     (let ((yerr (abs (field demo 'yt)))
           (aerr (abs (* (wrap-rad (field demo 'th-t)) RAD->DEG))))
       (println (format "PASS: truck_backer_upper smoke-test | emu-mse=~a | docked=~a | y-err=~a m | angle=~a deg | steps=~a"
                        (fmt2 (* 1000.0 (field sys 'emu-mse)))
                        (field demo 'docked) (fmt2 yerr) (fmt1 aerr) (field demo 'sim-steps)))
       (when (or (not (field demo 'docked)) (> yerr 1.5))
         (error "truck_backer_upper smoke-test failed to dock accurately!"))))
   (demo 'close)
   (app 'process-events))
  ((not *repl?*)
   ((field demo 'timer) 'start! 33)
   (app 'run))
  (else
   ((field demo 'timer) 'start! 33)))
