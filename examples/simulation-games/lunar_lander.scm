;; examples/simulation-games/lunar_lander.scm — Sprite-Based Lunar Lander Arcade Game in LiTorch
;;
;; Uses sprites from `examples/assets/`:
;;   - `lander.png` + `lander-plumme.png` (Apollo Lunar Module & main descent engine plume)
;;   - `moon.png` (lunar horizon terrain)
;;   - `landingpad.png` (red-orange landing pad with animated beacon lights)
;;   - `iss-small.png` (drifting orbital station overhead)
;;
;; Controls:
;;   Up / W / Space  : Fire main descent thruster
;;   Left / A        : Rotate counter-clockwise
;;   Right / D       : Rotate clockwise
;;   R               : Reset / New landing zone
;;   P               : Pause / Resume
;;   G               : Toggle PD Autopilot
;;
;; Usage:
;;   ./litorch examples/simulation-games/lunar_lander.scm                ; play standalone
;;   ./litorch examples/simulation-games/lunar_lander.scm --smoke-test   ; headless verification + PNG capture

(import "gui")

(define PI 3.141592653589793)
(define RAD->DEG (/ 180.0 PI))

(define (clamp-val v lo hi) (max lo (min hi v)))
(define (rand-uniform lo hi) (+ lo (* (- hi lo) ((tensor-rand '(1)) 'item))))

(define (asset-path name)
  (let ((p1 (string-append "examples/assets/" name))
        (p2 (string-append "../assets/" name))
        (p3 (string-append "assets/" name)))
    (cond ((file-exists? p1) p1)
          ((file-exists? p2) p2)
          ((file-exists? p3) p3)
          (else (error "lunar_lander: missing sprite asset" name)))))

(define *smoke?* (and (member "--smoke-test" *args*) #t))
(define *repl?*  (and (member "--repl" *args*) #t))

;; ==================== Particles (Exhaust, Lunar Dust, Explosion) ====================

(define-class Particle ()
  (fields x y vx vy life max-life color size)
  (constructor (px py pvx pvy plife pcol psize)
    (setq x px y py vx pvx vy pvy life plife max-life plife color pcol size psize))
  (method (step! dt)
    (setq x (+ x (* vx dt))
          y (+ y (* vy dt))
          vy (+ vy (* 24.0 dt))
          life (- life dt)))
  (method (alive?) (> life 0.0))
  (method (draw canvas)
    (let ((r (max 1.0 (* size (/ life max-life)))))
      (canvas 'draw-circle x y r color #f))))

;; ==================== Lunar Landscape & Sprite Landing Pad ====================

(define-class LunarTerrain ()
  (fields width height moon-img pad-img iss-img
          pad-x pad-w pad-y stars iss-x iss-y)
  (constructor (w h)
    (setq width w height h
          moon-img ((Sprite (asset-path "moon.png")) 'scale w 235 #t)
          pad-img  ((Sprite (asset-path "landingpad.png")) 'scale 124 14 #t)
          iss-img  ((Sprite (asset-path "iss-small.png")) 'scale 76 45 #t)
          pad-w 124.0
          iss-x 230.0 iss-y 112.0)
    (self 'generate!))

  (method (generate!)
    (let loop ((i 0) (acc '()))
      (if (>= i 95)
          (setq stars acc)
          (loop (+ i 1)
                (cons (list (rand-uniform 4 (- width 4))
                            (rand-uniform 4 (* height 0.68))
                            (rand-uniform 0.7 1.9))
                      acc))))
    ;; Place landing pad cleanly along the lunar crater floor
    (setq pad-x (rand-uniform 140.0 (- width (+ pad-w 140.0)))
          pad-y (- height 88.0)))

  (method (pad-center-x) (+ pad-x (* 0.5 pad-w)))
  (method (on-pad? x) (and (>= x (+ pad-x 18.0)) (<= x (- (+ pad-x pad-w) 18.0))))

  (method (ground-y-at x)
    ;; Flat on landing pad; gentle lunar crater contour elsewhere matching moon.png
    (if (and (>= x (- pad-x 6.0)) (<= x (+ pad-x pad-w 6.0)))
        pad-y
        (+ (- height 94.0)
           (* 22.0 (sin (* (/ x width) 6.283185)))
           (* -16.0 (cos (* (/ x width) 12.56637))))))

  (method (step! dt)
    (setq iss-x (+ iss-x (* 18.0 dt)))
    (when (> iss-x (+ width 60.0)) (setq iss-x -90.0)))

  (method (draw canvas tick)
    ;; Deep space stars
    (for-each (lambda (s)
                (canvas 'draw-circle (car s) (cadr s) (caddr s) "#d8e4ff" #f))
              stars)
    ;; Drifting ISS silhouette overhead
    (canvas 'draw-image iss-img iss-x iss-y 76 45 -8.0 0.85 #t)
    ;; Photorealistic lunar surface backdrop
    (canvas 'draw-image moon-img 0 (- height 235) width 235 0.0 1.0 #t)
    ;; Landing pad sprite + glowing approach beacons
    (canvas 'draw-image pad-img pad-x (- pad-y 4) pad-w 14 0.0 1.0 #t)
    (let ((blink (= (% (inexact->exact (floor (/ tick 12))) 2) 0)))
      (canvas 'draw-circle (+ pad-x 4) (- pad-y 6) 4.0 (if blink "#4ade80" "#14532d") #f)
      (canvas 'draw-circle (- (+ pad-x pad-w) 4) (- pad-y 6) 4.0 (if blink "#4ade80" "#14532d") #f)
      (canvas 'draw-text (+ pad-x 32) (+ pad-y 22) "LANDING ZONE" "#fbbf24" 9))))

;; ==================== Apollo Lunar Module (`Lander`) ====================

(define-class Lander ()
  (fields x y vx vy theta omega fuel thrust-on
          (gravity 36.0) (main-thrust 105.0) (rot-accel 4.4)
          (spr-w 72.0) (spr-h 72.0) (foot-offset 24.0)
          body-img plume-img)
  (constructor ()
    (setq body-img  ((Sprite (asset-path "lander.png")) 'scale 72 72 #t)
          plume-img ((Sprite (asset-path "lander-plumme.png")) 'scale 72 72 #t))
    (self 'reset! 440.0 88.0))

  (method (reset! x0 y0)
    (setq x x0 y y0
          vx (rand-uniform -38.0 38.0)
          vy 6.0
          theta (rand-uniform -0.18 0.18)
          omega 0.0
          fuel 100.0
          thrust-on #f))

  (method (step! dt thrust? left? right?)
    (let ((rot-dir (+ (if left? -1.0 0.0) (if right? 1.0 0.0))))
      (setq omega (clamp-val (+ (* omega 0.92) (* rot-dir rot-accel dt)) -2.4 2.4)
            theta (clamp-val (+ theta (* omega dt)) -1.35 1.35)))
    (if (and thrust? (> fuel 0.0))
        (let ((ax (* main-thrust (sin theta)))
              (ay (- (* main-thrust (cos theta)))))
          (setq vx (+ vx (* ax dt))
                vy (+ vy (* (+ gravity ay) dt))
                fuel (max 0.0 (- fuel (* 13.0 dt)))
                thrust-on #t))
        (setq vy (+ vy (* gravity dt))
              thrust-on #f))
    (setq x (+ x (* vx dt))
          y (+ y (* vy dt))))

  (method (nozzle-pos)
    (list (- x (* 18.0 (sin theta)))
          (+ y (* 18.0 (cos theta)))))

  (method (draw canvas tick)
    (let* ((deg (* theta RAD->DEG))
           (dx  (- x (* 0.5 spr-w)))
           (dy  (- y (* 0.5 spr-h))))
      ;; Draw flickering pixel-aligned rocket plume underneath lander
      (when thrust-on
        (let ((flicker (+ 0.78 (* 0.22 (sin (* tick 1.9))))))
          (canvas 'draw-image plume-img dx dy spr-w spr-h deg flicker #t)))
      (canvas 'draw-image body-img dx dy spr-w spr-h deg 1.0 #t))))

;; ==================== Main Lunar Lander Game Window ====================

(define-class LunarLanderGame (Window)
  (fields (world-w 900) (world-h 560)
          canvas terrain lander timer
          (particles '())
          (key-up #f) (key-left #f) (key-right #f)
          (state 'playing) (paused #f) (autopilot #f)
          (score 0) (landings 0) (tick 0)
          lbl-status btn-auto)

  (constructor ()
    (super 'init "LiTorch Lunar Lander — Sprite Edition" 928 638)
    (self 'set-style! "QWidget { background: #070a12; color: #e2e8f0; font-family: sans-serif; }
                       QPushButton { background: #1e293b; border: 1px solid #334155; border-radius: 5px; padding: 5px 12px; }
                       QPushButton:hover { background: #334155; }")
    (setq canvas  (Canvas world-w world-h)
          terrain (LunarTerrain world-w world-h)
          lander  (Lander)
          lbl-status (Label "Up/W/Space: Thrust | A/D/Arrows: Rotate | G: Auto | R: Reset | P: Pause")
          btn-auto   (Button "Autopilot: OFF"))
    (canvas 'set-min-size! world-w world-h)
    (canvas 'set-keep-aspect! #t)

    (let ((btn-reset (Button "New Landing Zone (R)"))
          (btn-pause (Button "Pause (P)"))
          (bar (HBox)))
      (btn-reset 'on-click (lambda () (self 'reset! #t) (canvas 'set-focus!)))
      (btn-pause 'on-click (lambda () (setq paused (not paused)) (canvas 'set-focus!)))
      (btn-auto  'on-click (lambda () (self 'set-autopilot! (not autopilot)) (canvas 'set-focus!)))
      (bar 'set-spacing! 8)
      (bar 'add btn-reset) (bar 'add btn-pause) (bar 'add btn-auto)
      (bar 'add-stretch 1) (bar 'add lbl-status)
      (let ((root (VBox)))
        (root 'set-margins! 10 8 10 8)
        (root 'set-spacing! 6)
        (root 'add canvas 1)
        (root 'add bar 0)
        (self 'set-layout! root)))

    (canvas 'on-mouse-press (lambda (x y b) (canvas 'set-focus!)))
    (canvas 'on-key-press
      (lambda (k)
        (cond ((or (eq? k 'up) (eq? k 'w) (eq? k 'space)) (setq key-up #t))
              ((or (eq? k 'left) (eq? k 'a)) (setq key-left #t))
              ((or (eq? k 'right) (eq? k 'd)) (setq key-right #t))
              ((eq? k 'r) (self 'reset! #t))
              ((eq? k 'p) (setq paused (not paused)))
              ((eq? k 'g) (self 'set-autopilot! (not autopilot))))))
    (canvas 'on-key-release
      (lambda (k)
        (cond ((or (eq? k 'up) (eq? k 'w) (eq? k 'space)) (setq key-up #f))
              ((or (eq? k 'left) (eq? k 'a)) (setq key-left #f))
              ((or (eq? k 'right) (eq? k 'd)) (setq key-right #f)))))

    (setq timer (Timer))
    (timer 'on-timeout (lambda () (self 'step-frame!)))
    (self 'reset! #f))

  (method (set-autopilot! on?)
    (setq autopilot on?)
    (btn-auto 'set-text! (if on? "Autopilot: ON" "Autopilot: OFF"))
    self)

  (method (set-gravity! g)
    (set-field! lander 'gravity g)
    self)

  (method (reset! new-terrain?)
    (when new-terrain? (terrain 'generate!))
    (lander 'reset! (rand-uniform 140.0 (- world-w 140.0)) 86.0)
    (setq particles '() state 'playing paused #f)
    (self 'render!))

  (method (compute-autopilot)
    (let* ((dx (- (terrain 'pad-center-x) (field lander 'x)))
           (alt (max 1.0 (- (field terrain 'pad-y) (+ (field lander 'y) (field lander 'foot-offset)))))
           (vx  (field lander 'vx))
           (vy  (field lander 'vy))
           (th  (field lander 'theta))
           (om  (field lander 'omega))
           (target-vx (clamp-val (* 0.55 dx) -55.0 55.0))
           (target-th (if (< alt 45.0)
                          (clamp-val (* 0.008 (- target-vx vx)) -0.14 0.14)
                          (clamp-val (* 0.012 (- target-vx vx)) -0.42 0.42)))
           (ang-err (- target-th th))
           (left?  (< (+ ang-err (* -0.22 om)) -0.025))
           (right? (> (+ ang-err (* -0.22 om))  0.025))
           (target-vy (cond ((< alt 35.0) 14.0)
                            ((< alt 110.0) 28.0)
                            (else 48.0)))
           (thrust? (or (> vy target-vy)
                        (and (> (abs (- target-vx vx)) 18.0) (> alt 55.0)))))
      (list thrust? left? right?)))

  (method (spawn-exhaust!)
    (let* ((np (lander 'nozzle-pos))
           (th (field lander 'theta))
           (base-vx (- (field lander 'vx) (* 95.0 (sin th))))
           (base-vy (+ (field lander 'vy) (* 95.0 (cos th)))))
      (for* (i 0 2)
        (setq particles
              (cons (Particle (+ (car np) (rand-uniform -5.0 5.0))
                              (+ (cadr np) (rand-uniform -3.0 3.0))
                              (+ base-vx (rand-uniform -22.0 22.0))
                              (+ base-vy (rand-uniform -12.0 22.0))
                              (rand-uniform 0.18 0.36)
                              (if (= i 0) "#fde047" "#fb923c")
                              (rand-uniform 2.2 4.5))
                    particles)))))

  (method (spawn-explosion! cx cy)
    (for* (i 0 42)
      (let ((ang (rand-uniform 0.0 (* 2.0 PI)))
            (spd (rand-uniform 35.0 210.0)))
        (setq particles
              (cons (Particle cx cy (* spd (cos ang)) (* spd (sin ang))
                              (rand-uniform 0.45 1.1)
                              (cond ((< i 14) "#ffffff")
                                    ((< i 28) "#facc15")
                                    (else "#ef4444"))
                              (rand-uniform 2.5 6.0))
                    particles)))))

  (method (step-frame!)
    (when (not paused)
      (setq tick (+ tick 1))
      (let ((dt 0.033))
        (terrain 'step! dt)
        (when (eq? state 'playing)
          (let* ((ctrl (if autopilot (self 'compute-autopilot) (list key-up key-left key-right)))
                 (th?  (car ctrl)) (lt? (cadr ctrl)) (rt? (caddr ctrl)))
            (lander 'step! dt th? lt? rt?)
            (when (field lander 'thrust-on) (self 'spawn-exhaust!))
            ;; Wrap horizontally gently or bounce off edges
            (when (< (field lander 'x) 36.0)
              (set-field! lander 'x 36.0) (set-field! lander 'vx (* -0.4 (field lander 'vx))))
            (when (> (field lander 'x) (- world-w 36.0))
              (set-field! lander 'x (- world-w 36.0)) (set-field! lander 'vx (* -0.4 (field lander 'vx))))
            (when (< (field lander 'y) 36.0)
              (set-field! lander 'y 36.0) (set-field! lander 'vy (max 0.0 (field lander 'vy))))
            ;; Ground / Landing Pad collision check
            (let* ((lx (field lander 'x))
                   (ly (field lander 'y))
                   (gy (terrain 'ground-y-at lx))
                   (foot-y (+ ly (field lander 'foot-offset))))
              (when (>= foot-y gy)
                (set-field! lander 'y (- gy (field lander 'foot-offset)))
                (set-field! lander 'thrust-on #f)
                (let ((on-pad (terrain 'on-pad? lx))
                      (safe-vy (<= (abs (field lander 'vy)) 42.0))
                      (safe-vx (<= (abs (field lander 'vx)) 30.0))
                      (safe-ang (<= (abs (field lander 'theta)) 0.28)))
                  (if (and on-pad safe-vy safe-vx safe-ang)
                      (begin
                        (setq state 'landed
                              landings (+ landings 1)
                              score (+ score 250 (inexact->exact (round (* 4.0 (field lander 'fuel)))))))
                      (begin
                        (setq state 'crashed)
                        (self 'spawn-explosion! lx ly))))))))
        ;; Update particles
        (for-each (lambda (p) (p 'step! dt)) particles)
        (setq particles (filter (lambda (p) (p 'alive?)) particles))
        (self 'render!))))

  (method (render!)
    (canvas 'clear "#05070f")
    (terrain 'draw canvas tick)
    (for-each (lambda (p) (p 'draw canvas)) particles)
    (when (not (eq? state 'crashed))
      (lander 'draw canvas tick))

    ;; Telemetry HUD
    (let* ((alt (max 0 (inexact->exact (round (- (terrain 'ground-y-at (field lander 'x))
                                                 (+ (field lander 'y) (field lander 'foot-offset)))))))
           (vy  (inexact->exact (round (field lander 'vy))))
           (vx  (inexact->exact (round (field lander 'vx))))
           (deg (inexact->exact (round (* (field lander 'theta) RAD->DEG))))
           (fl  (inexact->exact (round (field lander 'fuel)))))
      (canvas 'draw-rect 10 10 155 86 "#cc0a0f1e" "#334155" 1.0)
      (canvas 'draw-text 18 28 (format "ALT : ~a m" alt) "#e2e8f0" 11)
      (canvas 'draw-text 18 46 (format "VY  : ~a m/s" vy) (if (<= (abs vy) 42) "#4ade80" "#f87171") 11)
      (canvas 'draw-text 18 64 (format "VX  : ~a m/s" vx) (if (<= (abs vx) 30) "#4ade80" "#f87171") 11)
      (canvas 'draw-text 18 82 (format "TILT: ~a deg" deg) (if (<= (abs deg) 16) "#4ade80" "#f87171") 11)

      (canvas 'draw-rect (- world-w 188) 10 178 92 "#cc0a0f1e" "#334155" 1.0)
      (canvas 'draw-text (- world-w 178) 28 (format "FUEL: ~a%" fl) "#e2e8f0" 11)
      (canvas 'draw-rect (- world-w 178) 36 156 12 "#1e293b" "#64748b" 1.0)
      (canvas 'draw-rect (- world-w 177) 37 (* 1.54 (field lander 'fuel)) 10
                         (if (> fl 25) "#38bdf8" "#ef4444") #f)
      (canvas 'draw-text (- world-w 178) 66 (format "SCORE: ~a  (x~a)" score landings) "#facc15" 11)
      (when autopilot
        (canvas 'draw-text (- world-w 178) 86 "AUTOPILOT ACTIVE" "#4ade80" 9)))

    (cond
      ((eq? state 'landed)
       (canvas 'draw-rect 270 175 360 90 "#dd06281e" "#4ade80" 2.0)
       (canvas 'draw-text 318 214 "THE EAGLE HAS LANDED!" "#4ade80" 15)
       (canvas 'draw-text 330 242 "Press R for next landing zone" "#bbf7d0" 11))
      ((eq? state 'crashed)
       (canvas 'draw-rect 285 175 330 90 "#dd2b0c12" "#f87171" 2.0)
       (canvas 'draw-text 352 214 "CRASH LANDING!" "#f87171" 15)
       (canvas 'draw-text 355 242 "Press R to try again" "#fecaca" 11))
      (paused
       (canvas 'draw-text 405 230 "PAUSED" "#facc15" 18)))
    (canvas 'update!)))

;; ==================== Entrypoint ====================

(define app (Application))
(define game (LunarLanderGame))
(game 'show)
((field game 'canvas) 'set-focus!)

(cond
  (*smoke?*
   (game 'set-autopilot! #t)
   (for* (i 0 30) (game 'step-frame!))
   (app 'process-events)
   ((field game 'canvas) 'save! "/tmp/lunar_lander_frame.png")
   (println (format "PASS: lunar_lander smoke-test | state=~a | fuel=~a"
                    (field game 'state) (round (field (field game 'lander) 'fuel))))
   (game 'close)
   (app 'process-events))
  ((not *repl?*)
   ((field game 'timer) 'start! 33)
   (app 'run))
  (else
   ((field game 'timer) 'start! 33)))
