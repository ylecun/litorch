;; Lunar Lander — Classic Arcade Game in LiTorch
;;
;; Controls (click the canvas or just start playing):
;;   Up / W / Space  : Fire main thruster
;;   Left / A        : Rotate counter-clockwise
;;   Right / D       : Rotate clockwise
;;   R               : Reset / New lunar terrain
;;   P               : Pause / Resume
;;   G               : Toggle PD Autopilot
;;
;; Run standalone:
;;   ./litorch examples/lunar_lander.scm --run
;;
;; Or load live in the interactive REPL (playable while the prompt stays active!):
;;   ./litorch
;;   litorch> (load "examples/lunar_lander.scm")
;;   litorch> (game 'set-autopilot! #t)
;;   litorch> (game 'set-gravity! 20.0)

(load "lib/gui.scm")

(define PI 3.141592653589793)
(define RAD->DEG (/ 180.0 PI))

(define (clamp-val v lo hi)
  (max lo (min hi v)))

(define (rand-uniform lo hi)
  (+ lo (* (- hi lo) ((tensor-rand '(1)) 'item))))

;; ==================== Exhaust / Explosion Particle ====================

(define-class Particle ()
  (fields x y vx vy life max-life color size)
  (constructor (px py pvx pvy plife pcol psize)
    (setq x px y py vx pvx vy pvy life plife max-life plife color pcol size psize))
  (method (step! dt)
    (setq x (+ x (* vx dt))
          y (+ y (* vy dt))
          vy (+ vy (* 20.0 dt))
          life (- life dt)))
  (method (alive?) (> life 0.0))
  (method (draw canvas)
    (let ((r (max 1.0 (* size (/ life max-life)))))
      (canvas 'draw-circle x y r color #f))))

;; ==================== Lunar Terrain & Landing Pad ====================

(define-class Terrain ()
  (fields width height points pad-x1 pad-x2 pad-y stars)
  (constructor (w h)
    (setq width w height h)
    (self 'generate!))

  (method (generate!)
    ;; Generate starfield
    (let loop ((i 0) (acc '()))
      (if (>= i 75)
          (setq stars acc)
          (loop (+ i 1)
                (cons (list (rand-uniform 4 (- width 4))
                            (rand-uniform 4 (* height 0.65))
                            (rand-uniform 0.8 2.0))
                      acc))))

    ;; Generate jagged lunar ridge with one flat landing pad
    (let* ((segs 18)
           (step (/ width segs))
           (pad-seg (floor (rand-uniform 4 (- segs 6))))
           (py (rand-uniform (* height 0.72) (* height 0.86))))
      (setq pad-x1 (* pad-seg step)
            pad-x2 (* (+ pad-seg 2) step)
            pad-y  py)
      (let loop ((i 0) (acc '()))
        (if (> i segs)
            (setq points (reverse acc))
            (let* ((px (* i step))
                   (y (cond ((or (= i pad-seg) (= i (+ pad-seg 1)) (= i (+ pad-seg 2)))
                             py)
                            ((or (= i (- pad-seg 1)) (= i (+ pad-seg 3)))
                             (rand-uniform (- py 55.0) (- py 15.0)))
                            (else
                             (rand-uniform (* height 0.52) (* height 0.88))))))
              (loop (+ i 1) (cons (list px y) acc)))))))

  (method (pad-center-x) (* 0.5 (+ pad-x1 pad-x2)))

  (method (on-pad? x)
    (and (>= x (+ pad-x1 8.0)) (<= x (- pad-x2 8.0))))

  (method (ground-y-at x)
    (let ((cx (clamp-val x 0.0 width)))
      (let loop ((pts points))
        (cond ((or (null? pts) (null? (cdr pts))) height)
              (else
               (let* ((p1 (car pts))
                      (p2 (cadr pts))
                      (x1 (car p1)) (y1 (cadr p1))
                      (x2 (car p2)) (y2 (cadr p2)))
                 (if (and (>= cx x1) (<= cx x2))
                     (if (= x2 x1)
                         y1
                         (+ y1 (* (- y2 y1) (/ (- cx x1) (- x2 x1)))))
                     (loop (cdr pts)))))))))

  (method (draw canvas tick)
    ;; Draw stars
    (for-each
      (lambda (s)
        (canvas 'draw-circle (car s) (cadr s) (caddr s) "#d8e0ff" #f))
      stars)

    ;; Draw filled lunar surface polygon
    (let ((poly (append points (list (list width height) (list 0 height)))))
      (canvas 'draw-polygon poly "#282c3a" "#9aa4c2" 2.0))

    ;; Draw landing pad deck & blinking beacon lights
    (let ((blink (= (modulo (floor (/ tick 15)) 2) 0)))
      (canvas 'draw-rect pad-x1 (- pad-y 3) (- pad-x2 pad-x1) 6 "#38e898" "#b8ffe0" 1.5)
      (canvas 'draw-circle (+ pad-x1 4) (- pad-y 4) 3.5 (if blink "#ff5566" "#662233") #f)
      (canvas 'draw-circle (- pad-x2 4) (- pad-y 4) 3.5 (if blink "#ff5566" "#662233") #f)
      (canvas 'draw-text (+ pad-x1 14) (+ pad-y 16) "LZ-1" "#38e898" 9))))

;; ==================== Spacecraft Lander ====================

(define-class Lander ()
  (fields x y vx vy theta fuel
          (thrusting #f) (rot-left #f) (rot-right #f)
          (radius 13.0) (thrust-power 108.0) (rot-speed 2.4) (burn-rate 14.0))
  (constructor (start-x start-y)
    (self 'reset! start-x start-y))

  (method (reset! start-x start-y)
    (setq x start-x
          y start-y
          vx (rand-uniform -22.0 22.0)
          vy 5.0
          theta 0.0
          fuel 100.0
          thrusting #f
          rot-left #f
          rot-right #f))

  (method (set-controls! th rl rr)
    (setq thrusting th rot-left rl rot-right rr))

  (method (step! dt gravity world-w)
    ;; Rotate
    (when rot-left  (setq theta (- theta (* rot-speed dt))))
    (when rot-right (setq theta (+ theta (* rot-speed dt))))
    (setq theta (clamp-val theta (- (* 0.55 PI)) (* 0.55 PI)))

    ;; Apply gravity + thrust
    (let ((ax 0.0)
          (ay gravity))
      (when (and thrusting (> fuel 0.0))
        (setq ax (* thrust-power (sin theta))
              ay (- ay (* thrust-power (cos theta)))
              fuel (max 0.0 (- fuel (* burn-rate dt)))))
      (setq vx (+ vx (* ax dt))
            vy (+ vy (* ay dt))
            x  (+ x (* vx dt))
            y  (+ y (* vy dt))))

    ;; Gentle horizontal wrap-around
    (cond ((< x 0.0)     (setq x (+ x world-w)))
          ((> x world-w) (setq x (- x world-w)))))

  (method (local->world lx ly)
    (let ((c (cos theta))
          (s (sin theta)))
      (list (+ x (- (* lx c) (* ly s)))
            (+ y (+ (* lx s) (* ly c))))))

  (method (nozzle-world)
    (self 'local->world 0.0 11.0))

  (method (draw canvas tick)
    ;; Landing legs
    (let ((l-top (self 'local->world -6.0 5.0))
          (l-bot (self 'local->world -13.0 13.0))
          (l-pad (self 'local->world -16.0 13.0))
          (r-top (self 'local->world 6.0 5.0))
          (r-bot (self 'local->world 13.0 13.0))
          (r-pad (self 'local->world 16.0 13.0)))
      (canvas 'draw-line (car l-top) (cadr l-top) (car l-bot) (cadr l-bot) "#c8d0e8" 2.0)
      (canvas 'draw-line (car l-bot) (cadr l-bot) (car l-pad) (cadr l-pad) "#c8d0e8" 2.0)
      (canvas 'draw-line (car r-top) (cadr r-top) (car r-bot) (cadr r-bot) "#c8d0e8" 2.0)
      (canvas 'draw-line (car r-bot) (cadr r-bot) (car r-pad) (cadr r-pad) "#c8d0e8" 2.0))

    ;; Thruster flame when firing
    (when (and thrusting (> fuel 0.0))
      (let* ((flicker (+ 18.0 (* 8.0 (sin (* tick 1.7)))))
             (flame-pts (list (self 'local->world -5.0 9.0)
                              (self 'local->world 0.0 (+ 9.0 flicker))
                              (self 'local->world 5.0 9.0)))
             (inner-pts (list (self 'local->world -2.5 9.0)
                              (self 'local->world 0.0 (+ 9.0 (* 0.55 flicker)))
                              (self 'local->world 2.5 9.0))))
        (canvas 'draw-polygon flame-pts "#ff6622" "#ffaa33" 1.0)
        (canvas 'draw-polygon inner-pts "#ffee88" #f 0.0)))

    ;; Descent stage & command module polygon
    (let ((hull (list (self 'local->world -5.0 -11.0)
                      (self 'local->world  5.0 -11.0)
                      (self 'local->world  9.0  -3.0)
                      (self 'local->world  8.0   7.0)
                      (self 'local->world -8.0   7.0)
                      (self 'local->world -9.0  -3.0)))
          (window (self 'local->world 0.0 -4.0)))
      (canvas 'draw-polygon hull "#dce4f7" "#586890" 1.8)
      (canvas 'draw-circle (car window) (cadr window) 3.2 "#38c8ff" "#1a3050" 1.0))))

;; ==================== Main Lunar Lander Game Window ====================

(define-class LunarLanderGame (Window)
  (fields (world-w 720) (world-h 500)
          (gravity 38.0)
          (state 'playing)      ;; 'playing | 'landed | 'crashed
          (paused #f)
          (autopilot #f)
          (score 0)
          (tick 0)
          (particles '())
          (key-thrust #f) (key-left #f) (key-right #f)
          canvas status-lbl auto-cb timer
          terrain lander)

  (constructor ()
    (super 'init "LiTorch — Lunar Lander" 740 570)
    (setq terrain    (Terrain world-w world-h)
          lander     (Lander (* world-w 0.5) 60.0)
          canvas     (Canvas world-w world-h)
          status-lbl (Label "Arrows / WASD / Space: Fly | R: Reset | P: Pause | G: Autopilot")
          auto-cb    (CheckBox "Autopilot (G)")
          timer      (Timer))

    (canvas 'set-min-size! world-w world-h)

    ;; Keyboard controls
    (canvas 'on-key-press
      (lambda (k)
        (cond ((or (eq? k 'up) (eq? k 'w) (eq? k 'space)) (setq key-thrust #t))
              ((or (eq? k 'left) (eq? k 'a))               (setq key-left #t))
              ((or (eq? k 'right) (eq? k 'd))              (setq key-right #t))
              ((eq? k 'r) (self 'reset!))
              ((eq? k 'p) (setq paused (not paused)))
              ((eq? k 'g) (self 'set-autopilot! (not autopilot))))))

    (canvas 'on-key-release
      (lambda (k)
        (cond ((or (eq? k 'up) (eq? k 'w) (eq? k 'space)) (setq key-thrust #f))
              ((or (eq? k 'left) (eq? k 'a))               (setq key-left #f))
              ((or (eq? k 'right) (eq? k 'd))              (setq key-right #f)))))

    ;; Toolbar buttons
    (let ((reset-btn (Button "New Terrain (R)"))
          (pause-btn (Button "Pause (P)")))
      (reset-btn 'on-click (lambda () (self 'reset!) (canvas 'set-focus!)))
      (pause-btn 'on-click (lambda () (setq paused (not paused)) (canvas 'set-focus!)))
      (auto-cb 'on-toggle (lambda (b) (setq autopilot b) (canvas 'set-focus!)))

      (let* ((bar  (HBox status-lbl auto-cb pause-btn reset-btn))
             (root (VBox canvas bar)))
        (root 'set-spacing! 6)
        (root 'set-margins! 8)
        (self 'set-layout! root)))

    ;; 60 FPS game loop
    (timer 'on-timeout (lambda () (self 'step! 0.016)))
    (self 'render!)
    (timer 'start! 16))

  (method (set-gravity! g) (setq gravity g))

  (method (set-autopilot! b)
    (setq autopilot b)
    (auto-cb 'set-checked! b))

  (method (reset!)
    (terrain 'generate!)
    (lander 'reset! (rand-uniform 140.0 (- world-w 140.0)) 55.0)
    (setq state 'playing
          paused #f
          particles '())
    (self 'render!))

  ;; Simple PD flight computer for optional Autopilot mode
  (method (compute-autopilot alt)
    (let* ((lx (lander 'x))
           (vx (lander 'vx))
           (vy (lander 'vy))
           (th (lander 'theta))
           (dx (- (terrain 'pad-center-x) lx))
           ;; Desired horizontal velocity toward pad center
           (des-vx (clamp-val (* dx 0.45) -45.0 45.0))
           (vx-err (- des-vx vx))
           ;; Desired tilt angle (flatten out right before touchdown!)
           (max-tilt (if (< alt 35.0) 0.08 0.42))
           (des-th (clamp-val (* vx-err 0.018) (- max-tilt) max-tilt))
           (th-err (- des-th th))
           ;; Safe descent rate profile
           (target-vy (if (< alt 25.0) 14.0 (min 34.0 (+ 12.0 (* 0.18 alt)))))
           (need-thrust (or (> vy target-vy)
                            (and (> alt 40.0) (> (abs vx-err) 12.0) (> vy 0.0)))))
      (lander 'set-controls! need-thrust (< th-err -0.03) (> th-err 0.03))))

  (method (spawn-exhaust!)
    (let* ((noz (lander 'nozzle-world))
           (th  (lander 'theta))
           (ang (+ th (rand-uniform -0.25 0.25)))
           (spd (rand-uniform 60.0 130.0))
           (pvx (- (lander 'vx) (* spd (sin ang))))
           (pvy (+ (lander 'vy) (* spd (cos ang)))))
      (setq particles
            (cons (Particle (car noz) (cadr noz) pvx pvy
                            (rand-uniform 0.15 0.35) "#ffaa44" 3.0)
                  particles))))

  (method (spawn-explosion!)
    (let loop ((i 0))
      (when (< i 36)
        (let* ((ang (rand-uniform 0.0 (* 2.0 PI)))
               (spd (rand-uniform 30.0 180.0))
               (col (if (= (modulo i 2) 0) "#ff5522" "#ffdd44")))
          (setq particles
                (cons (Particle (lander 'x) (lander 'y)
                                (* spd (cos ang)) (* spd (sin ang))
                                (rand-uniform 0.4 1.1) col (rand-uniform 2.5 5.0))
                      particles)))
        (loop (+ i 1)))))

  (method (step! dt)
    (unless paused
      (setq tick (+ tick 1))

      ;; Update particles
      (for-each (lambda (p) (p 'step! dt)) particles)
      (setq particles (filter (lambda (p) (p 'alive?)) particles))

      ;; Update lander physics when playing
      (when (eq? state 'playing)
        (let ((alt (- (terrain 'ground-y-at (lander 'x)) (+ (lander 'y) (lander 'radius)))))
          (if autopilot
              (self 'compute-autopilot alt)
              (lander 'set-controls! key-thrust key-left key-right)))

        (lander 'step! dt gravity world-w)

        (when (and (lander 'thrusting) (> (lander 'fuel) 0.0))
          (self 'spawn-exhaust!))

        ;; Terrain collision check
        (let* ((lx (lander 'x))
               (foot-y (+ (lander 'y) (lander 'radius)))
               (gy (terrain 'ground-y-at lx)))
          (when (>= foot-y gy)
            (set-field! lander 'y (- gy (lander 'radius)))
            (let ((safe-pad   (terrain 'on-pad? lx))
                  (safe-vy    (<= (lander 'vy) 40.0))
                  (safe-vx    (<= (abs (lander 'vx)) 28.0))
                  (safe-angle (<= (abs (lander 'theta)) 0.26)))
              (if (and safe-pad safe-vy safe-vx safe-angle)
                  (begin
                    (setq state 'landed
                          score (+ score (round (+ 100.0 (* 5.0 (lander 'fuel))))))
                    (lander 'set-controls! #f #f #f))
                  (begin
                    (setq state 'crashed)
                    (lander 'set-controls! #f #f #f)
                    (self 'spawn-explosion!)))))))

      (self 'render!)))

  (method (render!)
    (canvas 'clear "#0b0e18")
    (terrain 'draw canvas tick)

    ;; Draw particles
    (for-each (lambda (p) (p 'draw canvas)) particles)

    ;; Draw lander (unless destroyed)
    (unless (eq? state 'crashed)
      (lander 'draw canvas tick))

    ;; HUD Telemetry
    (let* ((alt (max 0 (round (- (terrain 'ground-y-at (lander 'x)) (+ (lander 'y) (lander 'radius))))))
           (vy  (round (lander 'vy)))
           (vx  (round (lander 'vx)))
           (deg (round (* (lander 'theta) RAD->DEG)))
           (fl  (round (lander 'fuel)))
           (vy-col  (if (<= vy 40) "#55ee99" "#ff5566"))
           (vx-col  (if (<= (abs vx) 28) "#55ee99" "#ff5566"))
           (ang-col (if (<= (abs (lander 'theta)) 0.26) "#55ee99" "#ff5566")))
      (canvas 'draw-text 14 22 (format "ALT: ~a m" alt) "#dce4ff" 11)
      (canvas 'draw-text 14 40 (format "VY : ~a m/s" vy) vy-col 11)
      (canvas 'draw-text 14 58 (format "VX : ~a m/s" vx) vx-col 11)
      (canvas 'draw-text 14 76 (format "ANG: ~a deg" deg) ang-col 11)

      ;; Fuel gauge
      (canvas 'draw-text (- world-w 165) 22 (format "FUEL: ~a%" fl) "#dce4ff" 11)
      (canvas 'draw-rect (- world-w 165) 30 145 12 "#1b2030" "#607090" 1.0)
      (canvas 'draw-rect (- world-w 164) 31 (* 1.43 (lander 'fuel)) 10
                         (if (> fl 25) "#38d8ff" "#ff5544") #f)
      (canvas 'draw-text (- world-w 165) 60 (format "SCORE: ~a" score) "#ffdd66" 11)
      (when autopilot
        (canvas 'draw-text (- world-w 165) 78 "AUTOPILOT ON" "#66ffaa" 10)))

    ;; Status banner
    (cond
      ((eq? state 'landed)
       (canvas 'draw-rect 195 165 330 85 "#102820" "#38e898" 2.0)
       (canvas 'draw-text 250 202 "THE EAGLE HAS LANDED!" "#55ffaa" 14)
       (canvas 'draw-text 245 228 "Press R for next landing zone" "#b8ffe0" 10))
      ((eq? state 'crashed)
       (canvas 'draw-rect 205 165 310 85 "#2c1218" "#ff5566" 2.0)
       (canvas 'draw-text 270 202 "CRASH LANDING!" "#ff6677" 14)
       (canvas 'draw-text 252 228 "Press R to try again" "#ffccd0" 10))
      (paused
       (canvas 'draw-text 318 220 "PAUSED" "#ffdd66" 16)))))

(define app (Application))
(define game (LunarLanderGame))
(game 'show)
((game 'canvas) 'set-focus!)

(when (member "--run" *args*)
  (app 'run))
