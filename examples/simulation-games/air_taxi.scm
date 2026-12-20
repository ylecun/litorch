;; examples/simulation-games/air_taxi.scm — Futuristic Flying Cab ("Air Taxi") Game in LiTorch
;;
;; Uses sprites from `examples/assets/`:
;;   - `spacetaxi.png`    (yellow checkered hover-cab, mirrored automatically for left/right flight)
;;   - `spacetaxi-pb.png` (twin bottom hover thrusters — Up / W / Space)
;;   - `spacetaxi-pl.png` (rear main drive thruster — Left/Right / A/D)
;;   - `spacetaxi-pt.png` (top retro-brake thruster — Down / S)
;;   - `landingpad.png`   (elevated rooftop sky-pads)
;;   - `iss-small.png`    (high-altitude orbital station drifting overhead)
;;
;; Objective:
;;   Pick up waving passengers ("HEY TAXI!") from numbered rooftop pads and
;;   deliver them smoothly to their requested destination pad before the tip
;;   meter runs down. Avoid slamming into skyscraper walls or passing sky-drones!
;;
;; Controls:
;;   Up / W / Space : Fire bottom hover thrusters (ascend)
;;   Down / S       : Fire top braking thruster (descend faster)
;;   Left / A       : Face left & fire rear drive thruster
;;   Right / D      : Face right & fire rear drive thruster
;;   G              : Toggle Autopilot demo
;;   R              : Reset shift
;;   P              : Pause / Resume
;;
;; Usage:
;;   ./litorch examples/simulation-games/air_taxi.scm                ; play standalone
;;   ./litorch examples/simulation-games/air_taxi.scm --smoke-test   ; headless verification + PNG capture

(import "gui")

(define PI 3.141592653589793)

(define (clamp-val v lo hi) (max lo (min hi v)))
(define (rand-uniform lo hi) (+ lo (* (- hi lo) ((tensor-rand '(1)) 'item))))
(define (rand-int lo hi) (inexact->exact (floor (rand-uniform lo (+ hi 0.999)))))

(define (asset-path name)
  (let ((p1 (string-append "examples/assets/" name))
        (p2 (string-append "../assets/" name))
        (p3 (string-append "assets/" name)))
    (cond ((file-exists? p1) p1)
          ((file-exists? p2) p2)
          ((file-exists? p3) p3)
          (else (error "air_taxi: missing sprite asset" name)))))

(define *smoke?* (and (member "--smoke-test" *args*) #t))
(define *repl?*  (and (member "--repl" *args*) #t))

;; ==================== Particles & Floating Text ====================

(define-class TaxiParticle ()
  (fields x y vx vy life max-life color size)
  (constructor (px py pvx pvy plife pcol psize)
    (setq x px y py vx pvx vy pvy life plife max-life plife color pcol size psize))
  (method (step! dt)
    (setq x (+ x (* vx dt))
          y (+ y (* vy dt))
          vy (+ vy (* 18.0 dt))
          life (- life dt)))
  (method (alive?) (> life 0.0))
  (method (draw canvas)
    (let ((r (max 1.0 (* size (/ life max-life)))))
      (canvas 'draw-circle x y r color #f))))

;; ==================== Rooftop Sky-Pad ====================

(define-class SkyPad ()
  (fields id x y w h tower-color accent-color windows)
  (constructor (pid px py pw world-h tcol acol)
    (setq id pid x px y py w pw h (- world-h py)
          tower-color tcol accent-color acol)
    ;; Precompute lit skyscraper windows inside this tower
    (let ((tx (+ px 14.0))
          (tw (- pw 28.0))
          (acc '()))
      (let row-loop ((wy (+ py 38.0)))
        (if (>= wy (- world-h 14.0))
            (setq windows acc)
            (begin
              (let col-loop ((wx (+ tx 10.0)))
                (when (< wx (- (+ tx tw) 14.0))
                  (when (> (rand-uniform 0.0 1.0) 0.28)
                    (setq acc (cons (list wx wy
                                          (if (> (rand-uniform 0.0 1.0) 0.45)
                                              "#fde68a" "#38bdf8"))
                                    acc)))
                  (col-loop (+ wx 18.0))))
              (row-loop (+ wy 22.0)))))))

  (method (center-x) (+ x (* 0.5 w)))
  (method (tower-left) (+ x 12.0))
  (method (tower-right) (- (+ x w) 12.0))

  (method (draw canvas pad-img tick highlight-mode)
    ;; Skyscraper tower body beneath the pad
    (let ((tx (self 'tower-left))
          (tw (- w 24.0)))
      (canvas 'draw-rect tx (+ y 10) tw (- h 10) tower-color "#334155" 1.5)
      ;; Glowing vertical neon trim strips
      (canvas 'draw-line (+ tx 3) (+ y 14) (+ tx 3) (+ y h) accent-color 1.5)
      (canvas 'draw-line (- (+ tx tw) 3) (+ y 14) (- (+ tx tw) 3) (+ y h) accent-color 1.5)
      ;; Lit office windows
      (for-each (lambda (win)
                  (canvas 'draw-rect (car win) (cadr win) 9 11 (caddr win) #f))
                windows))
    ;; Landing pad sprite
    (canvas 'draw-image pad-img x (- y 2) w 14 0.0 1.0 #t)
    ;; Corner guide beacons
    (let* ((blink (= (% (inexact->exact (floor (/ tick 10))) 2) 0))
           (bcol (cond ((eq? highlight-mode 'pickup) (if blink "#facc15" "#854d0e"))
                       ((eq? highlight-mode 'dropoff) (if blink "#4ade80" "#14532d"))
                       (else "#475569"))))
      (canvas 'draw-circle (+ x 4) (- y 4) 3.5 bcol #f)
      (canvas 'draw-circle (- (+ x w) 4) (- y 4) 3.5 bcol #f))
    ;; Pad number sign
    (let ((cx (self 'center-x)))
      (canvas 'draw-rect (- cx 28) (+ y 14) 56 17 "#dd0b1224" accent-color 1.0)
      (canvas 'draw-text (- cx 21) (+ y 26) (format "PAD ~a" id) "#f8fafc" 10))
    ;; Animated target chevron when this pad is the active dropoff
    (when (eq? highlight-mode 'dropoff)
      (let ((bob (* 6.0 (sin (* tick 0.22))))
            (cx (self 'center-x)))
        (canvas 'draw-line (- cx 12) (+ (- y 44) bob) cx (+ (- y 30) bob) "#4ade80" 3.0)
        (canvas 'draw-line (+ cx 12) (+ (- y 44) bob) cx (+ (- y 30) bob) "#4ade80" 3.0)
        (canvas 'draw-text (- cx 28) (+ (- y 52) bob) "DROP OFF" "#4ade80" 10)))))

;; ==================== Sky-Drone Traffic Obstacle ====================

(define-class SkyDrone ()
  (fields x y vx w h)
  (constructor (px py pvx)
    (setq x px y py vx pvx w 46.0 h 16.0))
  (method (step! dt world-w)
    (setq x (+ x (* vx dt)))
    (when (> x (+ world-w 50.0)) (setq x -50.0))
    (when (< x -50.0) (setq x (+ world-w 50.0))))
  (method (draw canvas tick)
    (let ((blink (= (% (inexact->exact (floor (/ tick 8))) 2) 0)))
      ;; Sleek hover-car silhouette
      (canvas 'draw-rect (- x 23) (- y 7) 46 13 "#334155" "#94a3b8" 1.2)
      (canvas 'draw-rect (- x 14) (- y 11) 24 6 "#0ea5e9" "#7dd3fc" 1.0)
      ;; Headlight & taillight
      (if (> vx 0)
          (begin
            (canvas 'draw-circle (+ x 23) y 3.0 "#fef08a" #f)
            (canvas 'draw-circle (- x 23) y 2.8 (if blink "#ef4444" "#7f1d1d") #f))
          (begin
            (canvas 'draw-circle (- x 23) y 3.0 "#fef08a" #f)
            (canvas 'draw-circle (+ x 23) y 2.8 (if blink "#ef4444" "#7f1d1d") #f))))))

;; ==================== Air Taxi Cab (Sprite-Driven) ====================

(define-class SpaceTaxiCab ()
  (fields x y vx vy facing pitch fuel hull landed-pad
          thr-up thr-down thr-fwd
          (spr-w 84.0) (spr-h 40.0) (half-w 36.0) (half-h 18.0)
          (gravity 92.0) (up-thrust 220.0) (down-thrust 120.0) (side-thrust 175.0)
          body-R body-L pb-R pb-L pl-R pl-L pt-R pt-L)

  (constructor ()
    (let ((bw (inexact->exact spr-w))
          (bh (inexact->exact spr-h)))
      (setq body-R ((Sprite (asset-path "spacetaxi.png")) 'scale bw bh #t)
            pb-R   ((Sprite (asset-path "spacetaxi-pb.png")) 'scale bw bh #t)
            pl-R   ((Sprite (asset-path "spacetaxi-pl.png")) 'scale bw bh #t)
            pt-R   ((Sprite (asset-path "spacetaxi-pt.png")) 'scale bw bh #t)
            body-L (body-R 'flip #t #f)
            pb-L   (pb-R 'flip #t #f)
            pl-L   (pl-R 'flip #t #f)
            pt-L   (pt-R 'flip #t #f)))
    (self 'reset! 130.0 445.0))

  (method (reset! x0 y0)
    (setq x x0 y y0 vx 0.0 vy 0.0 facing 1 pitch 0.0
          fuel 100.0 hull 100.0 landed-pad #f
          thr-up #f thr-down #f thr-fwd #f))

  (method (step! dt up? down? left? right?)
    (let ((has-fuel (> fuel 0.0))
          (ax 0.0)
          (ay gravity)
          (burn 0.0))
      (setq thr-up #f thr-down #f thr-fwd #f)
      (when (and left? (not right?))
        (setq facing -1)
        (when has-fuel
          (setq ax (- ax side-thrust) thr-fwd #t burn (+ burn 5.5))))
      (when (and right? (not left?))
        (setq facing 1)
        (when has-fuel
          (setq ax (+ ax side-thrust) thr-fwd #t burn (+ burn 5.5))))
      (when (and up? has-fuel)
        (setq ay (- ay up-thrust) thr-up #t burn (+ burn 7.5) landed-pad #f))
      (when (and down? has-fuel (not landed-pad))
        (setq ay (+ ay down-thrust) thr-down #t burn (+ burn 4.0)))
      ;; If parked on a pad and not thrusting up, stay settled cleanly
      (if (and landed-pad (not up?))
          (setq vx (* vx 0.78) vy 0.0 pitch (* pitch 0.7))
          (begin
            (setq vx (* (+ vx (* ax dt)) 0.985)
                  vy (* (+ vy (* ay dt)) 0.992)
                  vx (clamp-val vx -220.0 220.0)
                  vy (clamp-val vy -200.0 210.0)
                  x (+ x (* vx dt))
                  y (+ y (* vy dt)))
            ;; Dynamic pitch banking proportional to horizontal velocity
            (let ((target-pitch (clamp-val (* vx 0.055) -11.0 11.0)))
              (setq pitch (+ (* pitch 0.82) (* target-pitch 0.18))))))
      (setq fuel (max 0.0 (- fuel (* burn dt))))))

  (method (draw canvas tick)
    (let* ((dx (- x (* 0.5 spr-w)))
           (dy (- y (* 0.5 spr-h)))
           (right? (>= facing 0))
           (flicker (+ 0.78 (* 0.22 (sin (* tick 2.1)))))
           (body (if right? body-R body-L))
           (pb   (if right? pb-R pb-L))
           (pl   (if right? pl-R pl-L))
           (pt   (if right? pt-R pt-L)))
      ;; Pixel-aligned directional thruster plumes drawn right under/over the cab
      (when thr-up
        (canvas 'draw-image pb dx dy spr-w spr-h pitch flicker #t))
      (when thr-fwd
        (canvas 'draw-image pl dx dy spr-w spr-h pitch flicker #t))
      (when thr-down
        (canvas 'draw-image pt dx dy spr-w spr-h pitch flicker #t))
      (canvas 'draw-image body dx dy spr-w spr-h pitch 1.0 #t))))

;; ==================== Main Air Taxi Game Window ====================

(define-class AirTaxiGame (Window)
  (fields (world-w 940) (world-h 580)
          canvas timer cab pads drones stars skyline
          pad-img iss-img (iss-x 380.0)
          (particles '())
          (key-up #f) (key-down #f) (key-left #f) (key-right #f)
          (state 'playing) (paused #f) (autopilot #f)
          ;; Passenger mission state: 'waiting, 'aboard, 'cooldown
          (pax-state 'waiting) (pickup-pad #f) (dest-pad #f)
          (fare-timer 0.0) (cooldown 0.0) (hit-cd 0.0) (banner-text "") (banner-timer 0.0)
          (cash 0) (fares 0) (streak 0) (tick 0)
          lbl-status btn-auto)

  (constructor ()
    (super 'init "LiTorch Air Taxi — Neon Skyline Edition" 968 656)
    (self 'set-style! "QWidget { background: #070b18; color: #e2e8f0; font-family: sans-serif; }
                       QPushButton { background: #1e293b; border: 1px solid #334155; border-radius: 5px; padding: 5px 12px; }
                       QPushButton:hover { background: #334155; }")
    (setq canvas  (Canvas world-w world-h)
          pad-img ((Sprite (asset-path "landingpad.png")) 'scale 150 14 #t)
          iss-img ((Sprite (asset-path "iss-small.png")) 'scale 78 46 #t)
          cab     (SpaceTaxiCab)
          lbl-status (Label "Arrows/WASD: Thrusters | G: Auto | R: Reset | P: Pause")
          btn-auto   (Button "Autopilot: OFF"))
    (canvas 'set-min-size! world-w world-h)
    (canvas 'set-keep-aspect! #t)

    ;; Build 4 rooftop sky-pads with generous flight lanes
    (setq pads
          (list (SkyPad 1  45.0 460.0 155.0 world-h "#151d36" "#38bdf8")
                (SkyPad 2 265.0 290.0 145.0 world-h "#1a1b3a" "#a855f7")
                (SkyPad 3 500.0 410.0 155.0 world-h "#142238" "#f59e0b")
                (SkyPad 4 745.0 225.0 150.0 world-h "#1c1936" "#10b981")))

    ;; Background stars & distant cyberpunk skyline silhouettes
    (let loop ((i 0) (acc '()))
      (if (>= i 75)
          (setq stars acc)
          (loop (+ i 1)
                (cons (list (rand-uniform 6 (- world-w 6))
                            (rand-uniform 6 240.0)
                            (rand-uniform 0.7 1.7))
                      acc))))
    (let loop ((bx 0.0) (acc '()))
      (if (>= bx world-w)
          (setq skyline acc)
          (let ((bw (rand-uniform 36.0 74.0))
                (bh (rand-uniform 90.0 245.0)))
            (loop (+ bx bw 4.0) (cons (list bx (- world-h bh) bw bh) acc)))))

    (let ((btn-reset (Button "New Shift (R)"))
          (btn-pause (Button "Pause (P)"))
          (bar (HBox)))
      (btn-reset 'on-click (lambda () (self 'reset!) (canvas 'set-focus!)))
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
              ((or (eq? k 'down) (eq? k 's)) (setq key-down #t))
              ((or (eq? k 'left) (eq? k 'a)) (setq key-left #t))
              ((or (eq? k 'right) (eq? k 'd)) (setq key-right #t))
              ((eq? k 'r) (self 'reset!))
              ((eq? k 'p) (setq paused (not paused)))
              ((eq? k 'g) (self 'set-autopilot! (not autopilot))))))
    (canvas 'on-key-release
      (lambda (k)
        (cond ((or (eq? k 'up) (eq? k 'w) (eq? k 'space)) (setq key-up #f))
              ((or (eq? k 'down) (eq? k 's)) (setq key-down #f))
              ((or (eq? k 'left) (eq? k 'a)) (setq key-left #f))
              ((or (eq? k 'right) (eq? k 'd)) (setq key-right #f)))))

    (setq timer (Timer))
    (timer 'on-timeout (lambda () (self 'step-frame!)))
    (self 'reset!))

  (method (set-autopilot! on?)
    (setq autopilot on?)
    (btn-auto 'set-text! (if on? "Autopilot: ON" "Autopilot: OFF"))
    self)

  (method (pick-random-pad exclude-pad)
    (let* ((choices (filter (lambda (p) (not (eq? p exclude-pad))) pads))
           (idx (rand-int 0 (- (length choices) 1))))
      (list-ref choices idx)))

  (method (spawn-passenger! avoid-pad)
    (setq pickup-pad (self 'pick-random-pad avoid-pad)
          dest-pad   (self 'pick-random-pad pickup-pad)
          pax-state  'waiting
          fare-timer 22.0))

  (method (reset!)
    (let ((p1 (car pads)))
      (cab 'reset! (p1 'center-x) (- (field p1 'y) (field cab 'half-h)))
      (set-field! cab 'landed-pad p1)
      (setq drones (list (SkyDrone 310.0 148.0 82.0)
                         (SkyDrone 720.0 192.0 -68.0))
            particles '()
            state 'playing
            paused #f
            cash 0 fares 0 streak 0
            banner-text "HEY TAXI! Pick up the waiting fare!"
            banner-timer 3.0)
      (self 'spawn-passenger! p1)
      (self 'render!)))

  (method (compute-autopilot)
    (let* ((target-pad (if (eq? pax-state 'aboard) dest-pad pickup-pad))
           (tx (if target-pad (target-pad 'center-x) 470.0))
           (ty (if target-pad (- (field target-pad 'y) (field cab 'half-h)) 180.0))
           (cx (field cab 'x))
           (cy (field cab 'y))
           (vx (field cab 'vx))
           (vy (field cab 'vy))
           (dx (- tx cx))
           ;; Climb above all rooftops (y <= 155) before cruising laterally
           (need-climb? (and (> (abs dx) 68.0) (> cy 185.0)))
           (desired-y (if (> (abs dx) 68.0) 135.0 ty))
           (dy (- desired-y cy))
           (des-vx (if need-climb? 0.0 (clamp-val (* 1.25 dx) -115.0 115.0)))
           (des-vy (clamp-val (* 1.8 dy) -125.0 42.0))
           (up?    (< (- des-vy vy) -4.0))
           (down?  (> (- des-vy vy) 38.0))
           (left?  (< (- des-vx vx) -14.0))
           (right? (> (- des-vx vx) 14.0)))
      (list up? down? left? right?)))

  (method (spawn-sparks! cx cy count col1 col2)
    (for* (i 0 count)
      (let ((ang (rand-uniform 0.0 (* 2.0 PI)))
            (spd (rand-uniform 35.0 170.0)))
        (setq particles
              (cons (TaxiParticle cx cy (* spd (cos ang)) (* spd (sin ang))
                                  (rand-uniform 0.25 0.75)
                                  (if (= (% i 2) 0) col1 col2)
                                  (rand-uniform 2.0 4.5))
                    particles)))))

  (method (damage-cab! amount cx cy)
    (when (<= hit-cd 0.0)
      (setq hit-cd 0.55)
      (set-field! cab 'hull (max 0.0 (- (field cab 'hull) amount)))
      (self 'spawn-sparks! cx cy 18 "#facc15" "#ef4444")
      (when (<= (field cab 'hull) 0.0)
        (setq state 'crashed
              banner-text "CAB TOTALED! Press R for a new shift"
              banner-timer 99.0)
        (self 'spawn-sparks! cx cy 40 "#ffffff" "#ef4444"))))

  (method (step-frame!)
    (when (not paused)
      (setq tick (+ tick 1))
      (let ((dt 0.033))
        ;; Background ISS + sky drones
        (setq iss-x (+ iss-x (* 14.0 dt)))
        (when (> iss-x (+ world-w 60.0)) (setq iss-x -90.0))
        (for-each (lambda (d) (d 'step! dt world-w)) drones)

        (when (> hit-cd 0.0)
          (setq hit-cd (max 0.0 (- hit-cd dt))))
        (when (> banner-timer 0.0)
          (setq banner-timer (max 0.0 (- banner-timer dt))))

        (when (eq? state 'playing)
          (when (eq? pax-state 'aboard)
            (setq fare-timer (max 0.0 (- fare-timer dt))))
          (when (eq? pax-state 'cooldown)
            (setq cooldown (- cooldown dt))
            (when (<= cooldown 0.0)
              (self 'spawn-passenger! (field cab 'landed-pad))))

          ;; Step cab physics
          (let* ((ctrl (if autopilot (self 'compute-autopilot)
                           (list key-up key-down key-left key-right)))
                 (u? (car ctrl)) (d? (cadr ctrl)) (l? (caddr ctrl)) (r? (cadddr ctrl)))
            (cab 'step! dt u? d? l? r?)
            ;; Subtle thruster sparks
            (when (field cab 'thr-up)
              (setq particles
                    (cons (TaxiParticle (+ (field cab 'x) (rand-uniform -18.0 18.0))
                                        (+ (field cab 'y) 20.0)
                                        (+ (field cab 'vx) (rand-uniform -15.0 15.0))
                                        (+ (field cab 'vy) (rand-uniform 65.0 105.0))
                                        0.20 "#7dd3fc" 2.5)
                          particles)))
            ;; World screen bounds
            (let ((hw (field cab 'half-w)) (hh (field cab 'half-h)))
              (when (< (field cab 'x) hw)
                (set-field! cab 'x hw) (set-field! cab 'vx (abs (* 0.45 (field cab 'vx)))))
              (when (> (field cab 'x) (- world-w hw))
                (set-field! cab 'x (- world-w hw)) (set-field! cab 'vx (- (abs (* 0.45 (field cab 'vx))))))
              (when (< (field cab 'y) (+ hh 8.0))
                (set-field! cab 'y (+ hh 8.0)) (set-field! cab 'vy (max 0.0 (field cab 'vy))))
              (when (> (field cab 'y) (- world-h hh))
                (set-field! cab 'y (- world-h hh))
                (set-field! cab 'vy -95.0)
                (self 'damage-cab! 25.0 (field cab 'x) (- world-h 10.0))))

            ;; Check rooftop pad landings & skyscraper wall collisions
            (let ((cx (field cab 'x))
                  (cy (field cab 'y))
                  (hw (field cab 'half-w))
                  (hh (field cab 'half-h)))
              (for-each
                (lambda (p)
                  (let ((px (field p 'x)) (py (field p 'y)) (pw (field p 'w))
                        (tl (p 'tower-left)) (tr (p 'tower-right)))
                    ;; Landing on top surface of pad (only when descending onto pad)
                    (if (and (>= cx (+ px 14.0)) (<= cx (- (+ px pw) 14.0))
                             (>= (+ cy hh) (- py 2.0)) (<= (+ cy hh) (+ py 18.0))
                             (>= (field cab 'vy) 0.0))
                        (let ((hard? (or (> (field cab 'vy) 78.0) (> (abs (field cab 'vx)) 75.0))))
                          (set-field! cab 'y (- py hh))
                          (if hard?
                              (begin
                                (set-field! cab 'vy (* -0.4 (field cab 'vy)))
                                (self 'damage-cab! 25.0 cx py)
                                (setq banner-text "HARD LANDING! Slow down!" banner-timer 1.8))
                              (begin
                                (set-field! cab 'vy 0.0)
                                (set-field! cab 'landed-pad p)
                                ;; Check passenger pickup or dropoff
                                (cond
                                  ((and (eq? pax-state 'waiting) (eq? p pickup-pad))
                                   (setq pax-state 'aboard
                                         fare-timer 24.0
                                         banner-text (format "Passenger aboard! Fly to PAD ~a!" (field dest-pad 'id))
                                         banner-timer 2.8)
                                   (set-field! cab 'fuel (min 100.0 (+ (field cab 'fuel) 25.0))))
                                  ((and (eq? pax-state 'aboard) (eq? p dest-pad))
                                   (let* ((tip (inexact->exact (round (* 4.0 fare-timer))))
                                          (earned (+ 100 tip (* streak 20))))
                                     (setq cash (+ cash earned)
                                           fares (+ fares 1)
                                           streak (+ streak 1)
                                           pax-state 'cooldown
                                           cooldown 1.2
                                           banner-text (format "FARE COMPLETE! +$~a (Tip $~a)" earned tip)
                                           banner-timer 2.6)
                                     (set-field! cab 'fuel (min 100.0 (+ (field cab 'fuel) 40.0)))
                                     (set-field! cab 'hull (min 100.0 (+ (field cab 'hull) 15.0)))
                                     (self 'spawn-sparks! cx (- py 12.0) 14 "#4ade80" "#facc15")))))))
                        ;; Side collision with skyscraper tower beneath the pad
                        (when (and (> (+ cy hh) (+ py 14.0))
                                   (> (+ cx hw) tl) (< (- cx hw) tr))
                          (if (< cx (p 'center-x))
                              (begin (set-field! cab 'x (- tl hw))
                                     (set-field! cab 'vx (- (max 55.0 (abs (* 0.6 (field cab 'vx)))))))
                              (begin (set-field! cab 'x (+ tr hw))
                                     (set-field! cab 'vx (max 55.0 (abs (* 0.6 (field cab 'vx)))))))
                          (self 'damage-cab! 20.0 cx cy)))))
                pads)

              ;; Check collisions with moving sky-drones
              (for-each
                (lambda (d)
                  (when (and (< (abs (- cx (field d 'x))) (+ hw 18.0))
                             (< (abs (- cy (field d 'y))) (+ hh 7.0)))
                    (set-field! cab 'vy (if (< cy (field d 'y)) -90.0 90.0))
                    (self 'damage-cab! 22.0 cx cy)
                    (setq banner-text "WATCH THE SKY TRAFFIC!" banner-timer 1.6)))
                drones))))

        ;; Update particles
        (for-each (lambda (p) (p 'step! dt)) particles)
        (setq particles (filter (lambda (p) (p 'alive?)) particles))
        (self 'render!))))

  (method (draw-passenger canvas pad)
    (let* ((px (+ (field pad 'x) 26.0))
           (py (- (field pad 'y) 2.0))
           (wave (* 6.0 (sin (* tick 0.35)))))
      ;; Legs, torso, head, waving arm
      (canvas 'draw-line px (- py 11) (- px 5) py "#e2e8f0" 2.2)
      (canvas 'draw-line px (- py 11) (+ px 5) py "#e2e8f0" 2.2)
      (canvas 'draw-line px (- py 22) px (- py 11) "#facc15" 3.0)
      (canvas 'draw-circle px (- py 26) 4.2 "#fde68a" #f)
      (canvas 'draw-line px (- py 19) (+ px 10) (- (- py 24) wave) "#facc15" 2.2)
      ;; Speech bubble
      (canvas 'draw-rect (- px 10) (- py 54) 84 20 "#dd0f172a" "#facc15" 1.2)
      (canvas 'draw-text (- px 4) (- py 40) "HEY TAXI!" "#facc15" 9)))

  (method (render!)
    ;; Deep neon-night sky gradient bands
    (canvas 'clear "#070b1a")
    (canvas 'draw-rect 0 260 world-w 160 "#0b132b" #f)
    (canvas 'draw-rect 0 420 world-w 160 "#121b38" #f)

    ;; Stars & distant orbital ISS
    (for-each (lambda (s)
                (canvas 'draw-circle (car s) (cadr s) (caddr s) "#cbd5e1" #f))
              stars)
    (canvas 'draw-image iss-img iss-x 72 78 46 -6.0 0.78 #t)

    ;; Distant city skyline silhouettes
    (for-each (lambda (b)
                (canvas 'draw-rect (car b) (cadr b) (caddr b) (cadddr b) "#0e162e" "#1e293b" 1.0))
              skyline)

    ;; Draw sky-drones
    (for-each (lambda (d) (d 'draw canvas tick)) drones)

    ;; Draw all 4 rooftop sky-pads
    (for-each
      (lambda (p)
        (let ((mode (cond ((and (eq? pax-state 'waiting) (eq? p pickup-pad)) 'pickup)
                          ((and (eq? pax-state 'aboard) (eq? p dest-pad)) 'dropoff)
                          (else 'none))))
          (p 'draw canvas pad-img tick mode)))
      pads)

    ;; Draw waiting passenger on pickup pad
    (when (and (eq? pax-state 'waiting) pickup-pad)
      (self 'draw-passenger canvas pickup-pad))

    ;; Draw particles & Space Taxi cab
    (for-each (lambda (p) (p 'draw canvas)) particles)
    (when (not (eq? state 'crashed))
      (cab 'draw canvas tick))

    ;; Top-Left HUD: Mission & Earnings
    (canvas 'draw-rect 10 10 226 86 "#cc090f20" "#334155" 1.2)
    (canvas 'draw-text 20 29 (format "CASH: $~a   FARES: ~a" cash fares) "#4ade80" 12)
    (cond
      ((eq? pax-state 'waiting)
       (canvas 'draw-text 20 50 (format "PICKUP : PAD ~a" (field pickup-pad 'id)) "#facc15" 11)
       (canvas 'draw-text 20 70 (format "DEST   : PAD ~a" (field dest-pad 'id)) "#94a3b8" 11))
      ((eq? pax-state 'aboard)
       (canvas 'draw-text 20 50 (format "PASSENGER -> PAD ~a" (field dest-pad 'id)) "#38bdf8" 11)
       (canvas 'draw-text 20 70 (format "SPEED TIP: $~a" (inexact->exact (round (* 4.0 fare-timer)))) "#facc15" 11))
      (else
       (canvas 'draw-text 20 50 "DISPATCHING NEXT FARE..." "#94a3b8" 11)))
    (when autopilot
      (canvas 'draw-text 20 88 "AUTOPILOT ACTIVE" "#4ade80" 9))

    ;; Top-Right HUD: Fuel, Hull, Speed
    (let ((fl (inexact->exact (round (field cab 'fuel))))
          (hl (inexact->exact (round (field cab 'hull))))
          (spd (inexact->exact (round (sqrt (+ (* (field cab 'vx) (field cab 'vx))
                                               (* (field cab 'vy) (field cab 'vy))))))))
      (canvas 'draw-rect (- world-w 202) 10 192 86 "#cc090f20" "#334155" 1.2)
      (canvas 'draw-text (- world-w 192) 28 (format "FUEL: ~a%" fl) "#e2e8f0" 10)
      (canvas 'draw-rect (- world-w 118) 18 96 10 "#1e293b" "#64748b" 1.0)
      (canvas 'draw-rect (- world-w 117) 19 (* 0.94 (field cab 'fuel)) 8
                         (if (> fl 25) "#38bdf8" "#ef4444") #f)
      (canvas 'draw-text (- world-w 192) 50 (format "HULL: ~a%" hl) "#e2e8f0" 10)
      (canvas 'draw-rect (- world-w 118) 40 96 10 "#1e293b" "#64748b" 1.0)
      (canvas 'draw-rect (- world-w 117) 41 (* 0.94 (field cab 'hull)) 8
                         (if (> hl 35) "#4ade80" "#f87171") #f)
      (canvas 'draw-text (- world-w 192) 74 (format "SPEED: ~a kt" spd)
                         (if (<= spd 78) "#cbd5e1" "#fb923c") 11))

    ;; Floating mission banner
    (when (> banner-timer 0.0)
      (canvas 'draw-rect 270 12 400 32 "#dd0f172a" "#facc15" 1.2)
      (canvas 'draw-text 288 33 banner-text "#fef08a" 11))

    ;; Crash / Pause overlays
    (cond
      ((eq? state 'crashed)
       (canvas 'draw-rect 290 215 360 92 "#dd2b0c12" "#f87171" 2.0)
       (canvas 'draw-text 375 254 "CAB DESTROYED!" "#f87171" 16)
       (canvas 'draw-text 356 284 (format "Final Earnings: $~a — Press R" cash) "#fecaca" 11))
      (paused
       (canvas 'draw-text 420 265 "PAUSED" "#facc15" 18)))
    (canvas 'update!)))

;; ==================== Entrypoint ====================

(define app (Application))
(define game (AirTaxiGame))
(game 'show)
((field game 'canvas) 'set-focus!)

(cond
  (*smoke?*
   (game 'set-autopilot! #t)
   (for* (i 0 68) (game 'step-frame!))
   (app 'process-events)
   ((field game 'canvas) 'save! "/tmp/air_taxi_frame.png")
   (println (format "PASS: air_taxi smoke-test | state=~a | cash=$~a | fuel=~a"
                    (field game 'state) (field game 'cash)
                    (round (field (field game 'cab) 'fuel))))
   (game 'close)
   (app 'process-events))
  ((not *repl?*)
   ((field game 'timer) 'start! 33)
   (app 'run))
  (else
   ((field game 'timer) 'start! 33)))
