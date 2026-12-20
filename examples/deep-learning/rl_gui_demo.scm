;; ============================================================================
;; examples/deep-learning/rl_gui_demo.scm — Interactive Qt 6 Reinforcement Learning Studio
;; ============================================================================
;;
;; Live animated Qt 6 visualization & interactive training studio for `packages/rl`!
;; Watch RL agents learn and control environments in real time:
;;   1. CartPole-v1   — PPO (Clipped Surrogate + GAE) with animated cart/pole/force HUD
;;   2. CartPole-v1   — Double Dueling DQN with live Q(s, Left) vs Q(s, Right) bars
;;   3. Pendulum-v1   — SAC (Soft Actor-Critic, Auto-Alpha) with animated bob & torque arc
;;   4. CliffWalking  — Tabular Q-Learning / Dyna-Q with live V(s) heatmap & policy arrows
;;
;; Usage:
;;   ./litorch examples/deep-learning/rl_gui_demo.scm              ; Live Qt 6 RL Studio
;;   QT_QPA_PLATFORM=offscreen ./litorch examples/deep-learning/rl_gui_demo.scm --smoke-test

(import "rl"   as 'rl)
(import "gui")
(import "plot" as 'plt)

(define *smoke?* (and (member "--smoke-test" *args*) #t))

(define (%rlg-fmt v)
  (let ((x (* 1.0 v)))
    (if (< (abs x) 1e-12) "0"
        (format "~a" (/ (round (* x 100.0)) 100.0)))))

(define (%rlg-moving-avg xs w)
  (let* ((v (list->vector xs)) (n (vector-length v)) (out '()))
    (for* (i 0 n)
      (let ((lo (max 0 (+ (- i w) 1))) (acc 0.0) (cnt 0))
        (for* (j lo (+ i 1)) (setq acc (+ acc (vector-ref v j)) cnt (+ cnt 1)))
        (setq out (cons (/ acc (* 1.0 cnt)) out))))
    (reverse out)))

(define-class RLStudio ()
  (fields
    (app #f) (win #f)
    (sim-cv #f) (plot-cv #f) (plot-backend #f)
    (sim-w 660) (sim-h 350) (plot-w 660) (plot-h 240)
    (timer #f)
    ;; Controls
    (cmb-mode #f) (btn-run #f) (chk-greedy #f)
    (lbl-hdr #f) (lbl-badge #f) (lbl-stats #f)
    (lbl-burst #f) (sld-burst #f)
    ;; Mode & simulation state
    (mode-idx 0)          ; 0=CartPole PPO, 1=CartPole DQN, 2=Pendulum SAC, 3=CliffWalking Dyna-Q
    (running? #f)
    (greedy-view? #t)
    (syncing? #f)
    (train-burst 4)       ; training episodes run between visual playback episodes
    (episodes-done 0)
    (returns-hist '())    ; chronological list of training episode returns
    (env #f)
    (vis-env #f)          ; separate environment instance for smooth visual playback
    (agent #f)
    (vis-obs #f)
    (vis-step 0)
    (vis-ret 0.0)
    (vis-last-act 0)
    (vis-done? #f)
    (vis-trail '()))      ; recent (x y) trail points for pendulum / grid

  (constructor ()
    (setq app (Application)
          win (Window "LiTorch Interactive RL Studio (`packages/rl`)" 990 660)
          sim-cv (Canvas sim-w sim-h)
          plot-cv (Canvas plot-w plot-h)
          plot-backend (plt.QtPlotBackend plot-w plot-h plot-cv)
          timer (Timer))

    (win 'set-style!
      "QWidget { background: #0b1120; color: #f1f5f9; font-family: 'DejaVu Sans', sans-serif; font-size: 11px; }
       QPushButton { background: #1e293b; color: #f1f5f9; border: 1px solid #334155; border-radius: 4px; padding: 5px 10px; }
       QPushButton:hover { background: #334155; border-color: #38bdf8; }
       QPushButton:pressed { background: #0284c7; }
       QComboBox { background: #111827; color: #f1f5f9; border: 1px solid #334155; border-radius: 4px; padding: 4px 6px; }
       QCheckBox { spacing: 6px; color: #e2e8f0; }
       QCheckBox::indicator { width: 13px; height: 13px; border: 1px solid #64748b; border-radius: 3px; background: #1e293b; }
       QCheckBox::indicator:checked { background: #38bdf8; border-color: #38bdf8; }
       QSlider::groove:horizontal { height: 5px; background: #334155; border-radius: 2px; }
       QSlider::handle:horizontal { width: 13px; margin: -4px 0; background: #38bdf8; border-radius: 6px; }")

    (sim-cv  'set-min-size! 540 280) (sim-cv  'set-keep-aspect! #t)
    (plot-cv 'set-min-size! 540 200) (plot-cv 'set-keep-aspect! #t)

    (setq lbl-hdr   (Label "LiTorch RL Studio")
          lbl-badge (Label "READY"))
    (lbl-hdr   'set-style! "font-weight: bold; font-size: 13px; color: #f8fafc; padding: 3px 6px;")
    (lbl-badge 'set-style! "font-weight: bold; font-size: 11px; color: #0f172a; background: #38bdf8; border-radius: 4px; padding: 3px 8px;")

    ;; Build right-hand control panel
    (let* ((panel   (Widget))
           (play    (VBox))
           (sec     (lambda (t)
                      (let ((l (Label t)))
                        (l 'set-style! "font-weight: bold; font-size: 11px; color: #94a3b8; margin-top: 8px; margin-bottom: 2px;")
                        l)))
           (b-burst (Button "Train +20 Episodes"))
           (b-step  (Button "Step Visual +1"))
           (b-reset (Button "Reset Agent"))
           (b-save  (Button "Save Screenshot..."))
           (r-act1  (HBox))
           (r-act2  (HBox)))
      (setq cmb-mode   (ComboBox "1. CartPole-v1 — PPO (Clip + GAE)"
                                 "2. CartPole-v1 — Double Dueling DQN"
                                 "3. Pendulum-v1 — SAC (Auto-Alpha)"
                                 "4. CliffWalking — Dyna-Q (Heatmap + Policy)")
            btn-run    (Button "Start Live Train + Watch")
            chk-greedy (CheckBox "Greedy Playback Policy")
            lbl-burst  (Label (format "Train Eps / Playback: ~a" train-burst))
            sld-burst  (Slider 1 20 train-burst)
            lbl-stats  (Label "Ready."))

      (panel 'set-min-size! 292 520)
      (panel 'set-style! "QWidget { background: #0f172a; border-left: 1px solid #1e293b; }")
      (play 'set-spacing! 6)
      (play 'set-margins! 12 10 12 10)
      (chk-greedy 'set-checked! #t)
      (lbl-stats 'set-style! "background: #020617; color: #cbd5e1; border: 1px solid #1e293b; border-radius: 4px; padding: 8px; font-family: 'DejaVu Sans Mono', monospace; font-size: 10px;")

      ;; Wire callbacks (all check `syncing?`)
      (cmb-mode 'on-change
        (lambda (idx _txt)
          (unless syncing?
            (self 'select-mode! idx))))

      (btn-run 'on-click
        (lambda ()
          (if running?
              (self 'pause!)
              (self 'start!))))

      (b-burst 'on-click
        (lambda ()
          (self 'train-episodes! 20)
          (self 'reset-visual!)
          (self 'render-all!)))

      (b-step 'on-click
        (lambda ()
          (self 'step-visual!)
          (self 'render-all!)))

      (b-reset 'on-click
        (lambda ()
          (self 'select-mode! mode-idx)))

      (chk-greedy 'on-toggle
        (lambda (b) (setq greedy-view? (not (not b)))))

      (sld-burst 'on-change
        (lambda (v)
          (setq train-burst v)
          (lbl-burst 'set-text! (format "Train Eps / Playback: ~a" v))))

      (b-save 'on-click
        (lambda ()
          (let ((p (win 'save-file-dialog "Save RL Studio Screenshot" "rl_studio.png" "PNG Images (*.png)")))
            (when (and (string? p) (> (string-length p) 0))
              (win 'save-screenshot! p)))))

      ;; Assemble panel
      (play 'add (sec "ENVIRONMENT & ALGORITHM"))
      (play 'add cmb-mode)
      (play 'add (sec "TRAINING & PLAYBACK"))
      (play 'add btn-run)
      (r-act1 'set-spacing! 5)
      (r-act1 'add b-burst 1) (r-act1 'add b-step)
      (play 'add r-act1)
      (r-act2 'set-spacing! 5)
      (r-act2 'add b-reset 1) (r-act2 'add b-save 1)
      (play 'add r-act2)
      (play 'add chk-greedy)
      (play 'add lbl-burst)
      (play 'add sld-burst)
      (play 'add (sec "LIVE AGENT TELEMETRY"))
      (play 'add lbl-stats)
      (play 'add-stretch 1)
      (panel 'set-layout! play)

      ;; Main window layout
      (let* ((top  (HBox lbl-hdr))
             (left (VBox top sim-cv plot-cv))
             (root (HBox left panel)))
        (top 'add-stretch 1)
        (top 'add lbl-badge)
        (top 'set-margins! 4 2 6 2)
        (left 'set-spacing! 6)
        (left 'set-margins! 6)
        (root 'set-spacing! 0)
        (root 'set-margins! 0)
        (win 'set-layout! root)))

    ;; Timer loop: animates live policy step-by-step; on episode end runs a short training burst!
    (timer 'on-timeout
      (lambda ()
        (when running?
          (if vis-done?
              (begin
                (self 'train-episodes! train-burst)
                (self 'reset-visual!)
                (self 'render-all!))
              (begin
                (self 'step-visual!)
                (self 'render-sim!)
                (self 'update-telemetry!))))))

    ;; Initialize mode 0 safely
    (self 'select-mode! 0)
    (win 'show)
    self)

  ;; ==================== Mode Initialization ====================

  (method (select-mode! idx)
    (self 'pause!)
    (setq syncing? #t mode-idx idx episodes-done 0 returns-hist '())
    (cmb-mode 'set-current-index! idx)
    (rl.rl-seed! 42)
    (cond
      ((= idx 0)
       (setq env     (rl.CartPoleEnv 'max-steps 200)
             vis-env (rl.CartPoleEnv 'max-steps 200)
             agent   (rl.PPOAgent 4 2 'discrete? #t 'hidden 48 'lr 0.006 'epochs 4 'batch-size 64)
             train-burst 8))
      ((= idx 1)
       (setq env     (rl.CartPoleEnv 'max-steps 200)
             vis-env (rl.CartPoleEnv 'max-steps 200)
             agent   (rl.DQNAgent 4 2 'double? #t 'dueling? #t 'hidden 48 'lr 0.003 'batch-size 32 'eps-decay 0.96)
             train-burst 6))
      ((= idx 2)
       (setq env     (rl.PendulumEnv 'max-steps 120)
             vis-env (rl.PendulumEnv 'max-steps 120)
             agent   (rl.SACAgent 3 1 'action-low -2.0 'action-high 2.0 'hidden 48 'lr 0.003 'batch-size 48 'auto-alpha? #t)
             train-burst 2))
      (else
       (setq env     (rl.GridWorldEnv 'rows 4 'cols 6 'start '(3 0) 'goal '(3 5)
                                      'cliff '((3 1) (3 2) (3 3) (3 4)) 'max-steps 60)
             vis-env (rl.GridWorldEnv 'rows 4 'cols 6 'start '(3 0) 'goal '(3 5)
                                      'cliff '((3 1) (3 2) (3 3) (3 4)) 'max-steps 60)
             agent   (rl.DynaQAgent 24 4 'lr 0.25 'planning-steps 8 'eps-decay 0.95)
             train-burst 6)))
    (sld-burst 'set-value! train-burst)
    (lbl-burst 'set-text! (format "Train Eps / Playback: ~a" train-burst))
    (setq syncing? #f)
    (self 'reset-visual!)
    (self 'render-all!)
    self)

  (method (reset-visual!)
    (setq vis-obs (vis-env 'reset)
          vis-step 0 vis-ret 0.0 vis-last-act 0 vis-done? #f vis-trail '()))

  (method (start!)
    (setq running? #t)
    (btn-run 'set-text! "Pause")
    (lbl-badge 'set-text! "LIVE")
    (lbl-badge 'set-style! "font-weight: bold; font-size: 11px; color: #0f172a; background: #22c55e; border-radius: 4px; padding: 3px 8px;")
    (timer 'start! (if (= mode-idx 3) 140 32)))

  (method (pause!)
    (setq running? #f)
    (timer 'stop!)
    (btn-run 'set-text! "Start Live Train + Watch")
    (lbl-badge 'set-text! "PAUSED")
    (lbl-badge 'set-style! "font-weight: bold; font-size: 11px; color: #0f172a; background: #f59e0b; border-radius: 4px; padding: 3px 8px;"))

  ;; ==================== Training & Visual Playback ====================

  (method (train-episodes! n)
    (let ((new-rets
           (cond
             ((= mode-idx 0) (agent 'train! env n 'rollout-steps 256))
             ((= mode-idx 1) (agent 'train! env n 'warmup 64))
             ((= mode-idx 2) (agent 'train! env n 'warmup 120))
             (else           (agent 'train! env n)))))
      (setq episodes-done (+ episodes-done n)
            returns-hist  (append returns-hist new-rets))))

  (method (step-visual!)
    (when vis-done? (self 'reset-visual!))
    (let* ((a   (agent 'select-action vis-obs greedy-view?))
           (res (vis-env 'step a)))
      (setq vis-obs      (car res)
            vis-ret      (+ vis-ret (cadr res))
            vis-done?    (caddr res)
            vis-step     (+ vis-step 1)
            vis-last-act (if (tensor? a) ((a 'detach) 'item) a))
      (when (= mode-idx 3)
        (setq vis-trail (cons vis-obs vis-trail)))))

  ;; ==================== Crisp Animated Environment Renderers ====================

  (method (%render-cartpole!)
    (let* ((st   (vis-obs '->list))
           (x    (list-ref st 0))
           (xd   (list-ref st 1))
           (th   (list-ref st 2))
           (thd  (list-ref st 3))
           (cx0  (* 0.5 sim-w))
           (track-y 252.0)
           (ppm  112.0)                  ; pixels per meter
           (cart-x (+ cx0 (* x ppm)))
           (cart-w 74.0) (cart-h 38.0)
           (pole-len 138.0)
           (px0  cart-x) (py0 (- track-y (* 0.5 cart-h)))
           (px1  (+ px0 (* pole-len (sin th))))
           (py1  (- py0 (* pole-len (cos th))))
           (alg  (if (= mode-idx 0) "PPO (Clip + GAE)" "Double Dueling DQN")))
      (sim-cv 'clear "#0f172a")
      ;; Subtle background grid & safe-zone bounds (x = +-2.4m)
      (let ((lx (- cx0 (* 2.4 ppm))) (rx (+ cx0 (* 2.4 ppm))))
        (sim-cv 'draw-rect lx 44 (- rx lx) (- track-y 44) "#111c33" "#1e293b" 1.0)
        (sim-cv 'draw-line lx 44 lx (+ track-y 24) "#ef4444" 1.5)
        (sim-cv 'draw-line rx 44 rx (+ track-y 24) "#ef4444" 1.5)
        (sim-cv 'draw-line cx0 44 cx0 track-y "#1e293b" 1.0))
      ;; Track rail & tie marks
      (sim-cv 'draw-line 30 (+ track-y 16) (- sim-w 30) (+ track-y 16) "#64748b" 4.0)
      (for* (k -4 5)
        (let ((tx (+ cx0 (* k 0.5 ppm))))
          (sim-cv 'draw-line tx (+ track-y 16) tx (+ track-y 23) "#475569" 1.5)))
      ;; Cart body + wheels
      (sim-cv 'draw-rect (- cart-x (* 0.5 cart-w)) (- track-y cart-h) cart-w cart-h "#2563eb" "#93c5fd" 2.0)
      (sim-cv 'draw-circle (- cart-x 22) (+ track-y 8) 9.0 "#334155" "#cbd5e1" 2.0)
      (sim-cv 'draw-circle (+ cart-x 22) (+ track-y 8) 9.0 "#334155" "#cbd5e1" 2.0)
      ;; Force thrust arrow
      (if (= vis-last-act 1)
          (let ((ax (+ cart-x (* 0.5 cart-w) 6)))
            (sim-cv 'draw-line ax (- track-y 19) (+ ax 34) (- track-y 19) "#22c55e" 3.5)
            (sim-cv 'draw-polygon (list (list (+ ax 42) (- track-y 19)) (list (+ ax 30) (- track-y 26)) (list (+ ax 30) (- track-y 12))) "#22c55e" #f 0.0))
          (let ((ax (- cart-x (* 0.5 cart-w) 6)))
            (sim-cv 'draw-line ax (- track-y 19) (- ax 34) (- track-y 19) "#f97316" 3.5)
            (sim-cv 'draw-polygon (list (list (- ax 42) (- track-y 19)) (list (- ax 30) (- track-y 26)) (list (- ax 30) (- track-y 12))) "#f97316" #f 0.0)))
      ;; Pole + pivot joint + tip mass
      (sim-cv 'draw-line px0 py0 px1 py1 "#f59e0b" 8.0)
      (sim-cv 'draw-circle px0 py0 7.0 "#e2e8f0" "#0f172a" 2.0)
      (sim-cv 'draw-circle px1 py1 9.0 "#fbbf24" "#fef3c7" 1.5)
      ;; HUD overlay
      (sim-cv 'draw-text 18 24 (format "CartPole-v1 — ~a  |  Ep ~a  |  Step: ~a / 200  |  Return: ~a"
                                       alg episodes-done vis-step (%rlg-fmt vis-ret)) "#f8fafc" 11)
      (sim-cv 'draw-text 18 326 (format "x = ~a m   theta = ~a deg   action = ~a"
                                        (%rlg-fmt x) (%rlg-fmt (* th 57.2958))
                                        (if (= vis-last-act 1) "RIGHT (+10N)" "LEFT (-10N)")) "#94a3b8" 10)
      ;; For DQN mode, draw live Q(s, Left) vs Q(s, Right) bars!
      (when (= mode-idx 1)
        (with-no-grad
          (lambda ()
            (let* ((qv (((field agent 'q-net) 'forward (tensor (list st) 'dtype 'float32)) 'reshape '(2)))
                   (ql ((qv [0]) 'item)) (qr ((qv [1]) 'item))
                   (sc (max 1.0 (abs ql) (abs qr)))
                   (bx 472.0) (by 54.0))
              (sim-cv 'draw-rect (- bx 8) (- by 14) 172 64 "#c0020617" "#334155" 1.0)
              (sim-cv 'draw-text bx by (format "Q(L)=~a" (%rlg-fmt ql)) "#f97316" 9)
              (sim-cv 'draw-rect (+ bx 68) (- by 9) (max 2.0 (* 84.0 (/ (max 0.0 ql) sc))) 10 "#f97316" #f 0.0)
              (sim-cv 'draw-text bx (+ by 22) (format "Q(R)=~a" (%rlg-fmt qr)) "#22c55e" 9)
              (sim-cv 'draw-rect (+ bx 68) (+ by 13) (max 2.0 (* 84.0 (/ (max 0.0 qr) sc))) 10 "#22c55e" #f 0.0)
              (sim-cv 'draw-text bx (+ by 42) (format "eps = ~a" (%rlg-fmt (field agent 'eps))) "#94a3b8" 9)))))))

  (method (%render-pendulum!)
    (let* ((st  (vis-obs '->list))
           (cth (list-ref st 0)) (sth (list-ref st 1)) (thd (list-ref st 2))
           (cx  (* 0.5 sim-w)) (cy 190.0)
           (L   118.0)
           ;; Upright is theta=0 -> (0, -L) on screen!
           (bx  (+ cx (* L sth)))
           (by  (- cy (* L cth)))
           (u   (if (number? vis-last-act) vis-last-act 0.0))
           (uc  (if (>= u 0.0) "#22c55e" "#f97316")))
      (sim-cv 'clear "#0f172a")
      ;; Circular orbit guide + upright target marker
      (sim-cv 'draw-circle cx cy L #f "#1e293b" 2.0)
      (sim-cv 'draw-line cx (- cy L 18) cx (- cy L 4) "#22c55e" 2.5)
      (sim-cv 'draw-text (- cx 28) (- cy L 24) "UPRIGHT" "#22c55e" 9)
      ;; Torque arc indicator around pivot
      (let* ((nseg 14)
             (ang-span (* 1.6 (/ u 2.0)))
             (pts (let lp ((i 0) (acc '()))
                    (if (> i nseg) (reverse acc)
                        (let ((a (* ang-span (/ (* 1.0 i) nseg))))
                          (lp (+ i 1) (cons (list (+ cx (* 42.0 (sin a))) (- cy (* 42.0 (cos a)))) acc)))))))
        (when (> (abs u) 0.05)
          (sim-cv 'draw-polyline pts uc 4.0)))
      ;; Pendulum rod, pivot hub & bob
      (sim-cv 'draw-line cx cy bx by "#38bdf8" 8.0)
      (sim-cv 'draw-circle cx cy 10.0 "#e2e8f0" "#0f172a" 2.0)
      (sim-cv 'draw-circle bx by 16.0 "#0ea5e9" "#e0f2fe" 2.5)
      ;; Torque meter bar
      (let ((mx 48.0) (my 312.0) (mw 180.0))
        (sim-cv 'draw-text mx (- my 8) (format "Applied Torque u = ~a Nm" (%rlg-fmt u)) uc 9.5)
        (sim-cv 'draw-rect mx my mw 12 "#1e293b" "#475569" 1.0)
        (let* ((mid (+ mx (* 0.5 mw)))
               (bar-w (* (* 0.5 mw) (/ u 2.0))))
          (sim-cv 'draw-rect (if (>= bar-w 0) mid (+ mid bar-w)) my (abs bar-w) 12 uc #f 0.0)))
      ;; HUD
      (sim-cv 'draw-text 18 24
        (format "Pendulum-v1 — SAC (Auto-Alpha = ~a)  |  Ep ~a  |  Step ~a/120  |  Return: ~a"
                (%rlg-fmt (agent 'alpha)) episodes-done vis-step (%rlg-fmt vis-ret)) "#f8fafc" 11)
      (sim-cv 'draw-text 360 322
        (format "omega = ~a rad/s   cos(th) = ~a" (%rlg-fmt thd) (%rlg-fmt cth)) "#94a3b8" 10)))

  (method (%render-cliffwalking!)
    (let* ((rows 4) (cols 6)
           (Q    (agent 'q-table))
           (cliff '((3 1) (3 2) (3 3) (3 4)))
           (pad-x 90.0) (pad-y 46.0)
           (cw   (/ (- sim-w (* 2.0 pad-x)) cols))
           (ch   (/ (- sim-h pad-y 44.0) rows))
           ;; Find V(s) range for colormap
           (vs   (let lp ((s 0) (acc '()))
                   (if (>= s 24) (reverse acc)
                       (let ((mx -1e300))
                         (for* (a 0 4) (let ((v ((Q [s a]) 'item))) (when (> v mx) (setq mx v))))
                         (lp (+ s 1) (cons mx acc))))))
           (vmin (fold-left min -10.0 vs))
           (vmax (max (+ vmin 1e-6) (fold-left max 1.0 vs)))
           (ar   (quotient vis-obs cols))
           (ac   (modulo vis-obs cols)))
      (sim-cv 'clear "#0f172a")
      (sim-cv 'draw-text 18 24
        (format "CliffWalking — Dyna-Q (8 plan steps)  |  Ep ~a  |  Step ~a  |  Return: ~a"
                episodes-done vis-step (%rlg-fmt vis-ret)) "#f8fafc" 11)
      (for* (r 0 rows)
        (for* (c 0 cols)
          (let* ((sid (+ (* r cols) c))
                 (x0  (+ pad-x (* c cw)))
                 (y0  (+ pad-y (* r ch)))
                 (cx  (+ x0 (* 0.5 cw)))
                 (cy  (+ y0 (* 0.5 ch)))
                 (pos (list r c))
                 (v   (list-ref vs sid))
                 (u01 (max 0.0 (min 1.0 (/ (- v vmin) (- vmax vmin)))))
                 (bg  (cond ((equal? pos '(3 5)) "#166534")
                            ((member pos cliff)  "#7f1d1d")
                            (else                (plt.cmap-hex (* 0.85 u01) 'viridis)))))
            (sim-cv 'draw-rect x0 y0 (- cw 3) (- ch 3) bg "#334155" 1.5)
            (cond
              ((equal? pos '(3 5))
               (sim-cv 'draw-text (- cx 18) (+ cy 4) "GOAL" "#bbf7d0" 11))
              ((member pos cliff)
               (sim-cv 'draw-text (- cx 18) (+ cy 4) "CLIFF" "#fecaca" 10))
              (else
               ;; Draw greedy policy arrow + V(s) value!
               (let* ((ba (let lp ((a 0) (bi 0) (bv -1e300))
                            (if (>= a 4) bi
                                (let ((qv ((Q [sid a]) 'item)))
                                  (if (> qv bv) (lp (+ a 1) a qv) (lp (+ a 1) bi bv))))))
                      (adx (cond ((= ba 1) 14.0) ((= ba 3) -14.0) (else 0.0)))
                      (ady (cond ((= ba 2) 14.0) ((= ba 0) -14.0) (else 0.0))))
                 (sim-cv 'draw-line (- cx (* 0.4 adx)) (- cy (* 0.4 ady)) (+ cx adx) (+ cy ady) "#f8fafc" 2.5)
                 (sim-cv 'draw-circle (+ cx adx) (+ cy ady) 3.5 "#facc15" #f 0.0)
                 (sim-cv 'draw-text (+ x0 5) (+ y0 13) (format "~a" (%rlg-fmt v)) "#e2e8f0" 8)))))))
      ;; Draw glowing agent circle
      (let ((ax (+ pad-x (* (+ ac 0.5) cw)))
            (ay (+ pad-y (* (+ ar 0.5) ch))))
        (sim-cv 'draw-circle ax ay 15.0 "#38bdf8" "#ffffff" 2.5))
      (sim-cv 'draw-text 90 (- sim-h 14)
        "Cells shaded by learned V(s) = max_a Q(s,a); white/gold arrows show greedy policy" "#94a3b8" 9.5)))

  (method (render-sim!)
    (cond
      ((or (= mode-idx 0) (= mode-idx 1)) (self '%render-cartpole!))
      ((= mode-idx 2)                     (self '%render-pendulum!))
      (else                               (self '%render-cliffwalking!)))
    (sim-cv 'update!))

  (method (render-plot!)
    (let* ((fig (plt.Figure 'figsize (list (/ (* 1.0 plot-w) 100.0) (/ (* 1.0 plot-h) 100.0))
                            'dpi 100 'style 'dark))
           (ax  (fig 'add-subplot 1 1 1)))
      (if (null? returns-hist)
          (begin
            (ax 'set-title! "Live Learning Curve (click Start or Train +20 Episodes)")
            (ax 'set-xlabel! "Episode")
            (ax 'set-ylabel! "Return"))
          (let ((xs (let lp ((i 1) (a '())) (if (> i (length returns-hist)) (reverse a) (lp (+ i 1) (cons (* 1.0 i) a)))))
                (ma (%rlg-moving-avg returns-hist (min 10 (max 1 (quotient (length returns-hist) 3))))))
            (ax 'plot xs returns-hist 'color "#38bdf8" 'alpha 0.45 'lw 1.3 'label "Episode Return")
            (ax 'plot xs ma           'color "#f59e0b" 'lw 2.4 'label "Moving Avg")
            (ax 'set-title! (format "Live Learning Curve (~a Episodes Trained)" episodes-done))
            (ax 'set-xlabel! "Episode")
            (ax 'set-ylabel! "Return")
            (ax 'grid! #t)
            (ax 'legend 'loc 'upper-left)))
      (fig 'render-to! plot-backend)
      (plot-cv 'update!)))

  (method (update-telemetry!)
    (let* ((n  (length returns-hist))
           (last-r (if (> n 0) (list-ref returns-hist (- n 1)) 0.0))
           (best-r (if (> n 0) (fold-left max -1e300 returns-hist) 0.0))
           (tail10 (if (> n 0)
                       (let ((lo (max 0 (- n 10))) (s 0.0) (c 0))
                         (for* (i lo n) (setq s (+ s (list-ref returns-hist i)) c (+ c 1)))
                         (/ s (* 1.0 c)))
                       0.0)))
      (lbl-hdr 'set-text! (cmb-mode 'current-text))
      (lbl-stats 'set-text!
        (string-join
          (list
            (format "Episodes Trained : ~a" episodes-done)
            (format "Last Ep Return   : ~a" (%rlg-fmt last-r))
            (format "Recent Avg (10)  : ~a" (%rlg-fmt tail10))
            (format "Best Ep Return   : ~a" (%rlg-fmt best-r))
            (format "Visual Step      : ~a" vis-step)
            (format "Visual Return    : ~a" (%rlg-fmt vis-ret)))
          "\n"))))

  (method (render-all!)
    (self 'render-sim!)
    (self 'render-plot!)
    (self 'update-telemetry!))

  (method (run!) (app 'run))
  (method (save-screenshot! path) (win 'save-screenshot! path))
  (method (close!) (timer 'stop!) (win 'close)))

;; ==================== Launch Studio or Headless Smoke Test ====================

(define studio (RLStudio))

(if *smoke?*
    (begin
      (display "=== Running RL Studio GUI --smoke-test across all 4 modes ===\n")
      ;; Mode 0: CartPole PPO
      (studio 'select-mode! 0)
      (studio 'train-episodes! 70)
      (studio 'reset-visual!)
      (for* (_ 0 18) (studio 'step-visual!))
      (studio 'render-all!)
      ((Application) 'process-events)
      (studio 'save-screenshot! "/tmp/rl_gui_cartpole_ppo.png")
      (display "  [1/4] Saved /tmp/rl_gui_cartpole_ppo.png\n")

      ;; Mode 1: CartPole Double Dueling DQN
      (studio 'select-mode! 1)
      (studio 'train-episodes! 50)
      (studio 'reset-visual!)
      (for* (_ 0 12) (studio 'step-visual!))
      (studio 'render-all!)
      ((Application) 'process-events)
      (studio 'save-screenshot! "/tmp/rl_gui_cartpole_dqn.png")
      (display "  [2/4] Saved /tmp/rl_gui_cartpole_dqn.png\n")

      ;; Mode 2: Pendulum SAC
      (studio 'select-mode! 2)
      (studio 'train-episodes! 18)
      (studio 'reset-visual!)
      (for* (_ 0 22) (studio 'step-visual!))
      (studio 'render-all!)
      ((Application) 'process-events)
      (studio 'save-screenshot! "/tmp/rl_gui_pendulum_sac.png")
      (display "  [3/4] Saved /tmp/rl_gui_pendulum_sac.png\n")

      ;; Mode 3: CliffWalking Dyna-Q
      (studio 'select-mode! 3)
      (studio 'train-episodes! 60)
      (studio 'reset-visual!)
      (for* (_ 0 3) (studio 'step-visual!))
      (studio 'render-all!)
      ((Application) 'process-events)
      (studio 'save-screenshot! "/tmp/rl_gui_cliffwalking.png")
      (display "  [4/4] Saved /tmp/rl_gui_cliffwalking.png\n")

      (studio 'close!)
      (display "=== RL Studio GUI smoke test PASSED (all 4 modes)! ===\n"))
    (begin
      (display "=== LiTorch Interactive RL Studio launched! ===\n")
      (studio 'start!)
      (studio 'run!)))
