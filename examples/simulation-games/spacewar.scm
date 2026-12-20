;; examples/simulation-games/spacewar.scm — Orbital Spacewar! Around Jupiter in LiTorch
;;
;; Uses sprites from `examples/assets/`:
;;   - `jupiter.png`             (central gas giant gravity well, pre-scaled once on load)
;;   - `spaceshuttle1-small.png` (Player 1 Space Shuttle — coasting)
;;   - `spaceshuttle2-small.png` (Player 1 Space Shuttle — twin plasma engines firing)
;;   - `spaceship.png`           (Player 2 / Orbital AI Red-Star Fighter)
;;   - `iss-small.png`           (International Space Station in live Keplerian orbit — moving cover!)
;;
;; Physics:
;;   - True 2D Newtonian inverse-square gravity around Jupiter for BOTH ships AND torpedoes!
;;   - Predictive orbital trajectory trails (toggle with O) so players can plan slingshots.
;;   - Emergency Hyperspace warp (S / Down) jumps to a random safe orbit.
;;
;; Controls:
;;   1-Player Mode (default, vs Orbital AI):
;;     W / Up        : Main thruster
;;     A / D or L/R  : Rotate ship
;;     Space / Enter : Fire gravity-curved plasma torpedo
;;     S / Down      : Emergency Hyperspace warp
;;   2-Player Mode (press M or click Mode button):
;;     P1 (Shuttle)  : W = Thrust, A/D = Rotate, Space = Fire, S = Hyperspace
;;     P2 (Fighter)  : Up = Thrust, Left/Right = Rotate, Enter = Fire, Down = Hyperspace
;;   Global:
;;     O = Toggle Orbit Predictor | M = Toggle 1P AI / 2P Local | R = New Round | P = Pause
;;
;; Usage:
;;   ./litorch examples/simulation-games/spacewar.scm                ; play standalone
;;   ./litorch examples/simulation-games/spacewar.scm --smoke-test   ; headless verification + PNG capture

(import "gui")

(define PI 3.141592653589793)
(define TWO-PI (* 2.0 PI))
(define RAD->DEG (/ 180.0 PI))

(define (clamp-val v lo hi) (max lo (min hi v)))
(define (rand-uniform lo hi) (+ lo (* (- hi lo) ((tensor-rand '(1)) 'item))))
(define (take-n lst n)
  (if (or (<= n 0) (null? lst)) '() (cons (car lst) (take-n (cdr lst) (- n 1)))))

(define (wrap-angle a)
  (let loop ((x a))
    (cond ((> x PI) (loop (- x TWO-PI)))
          ((< x (- PI)) (loop (+ x TWO-PI)))
          (else x))))

(define (asset-path name)
  (let ((p1 (string-append "examples/assets/" name))
        (p2 (string-append "../assets/" name))
        (p3 (string-append "assets/" name)))
    (cond ((file-exists? p1) p1)
          ((file-exists? p2) p2)
          ((file-exists? p3) p3)
          (else (error "spacewar: missing sprite asset" name)))))

(define *smoke?* (and (member "--smoke-test" *args*) #t))
(define *repl?*  (and (member "--repl" *args*) #t))

;; ==================== Newtonian Gravity Helper ====================

;; Returns (ax ay dist) toward planet at (gx, gy) with gravitational parameter mu
(define (gravity-accel x y gx gy mu)
  (let* ((dx (- gx x))
         (dy (- gy y))
         (r2 (+ (* dx dx) (* dy dy)))
         (r  (sqrt r2))
         (soft (+ r2 900.0))
         (inv-r3 (/ mu (* soft (sqrt soft)))))
    (list (* dx inv-r3) (* dy inv-r3) r)))

;; ==================== Explosion / Exhaust Particles ====================

(define-class SpaceParticle ()
  (fields x y vx vy life max-life color size)
  (constructor (px py pvx pvy plife pcol psize)
    (setq x px y py vx pvx vy pvy life plife max-life plife color pcol size psize))
  (method (step! dt)
    (setq x (+ x (* vx dt))
          y (+ y (* vy dt))
          vx (* vx 0.985)
          vy (* vy 0.985)
          life (- life dt)))
  (method (alive?) (> life 0.0))
  (method (draw canvas)
    (let ((r (max 1.0 (* size (/ life max-life)))))
      (canvas 'draw-circle x y r color #f))))

;; ==================== Gravity-Curved Plasma Torpedo ====================

(define-class Torpedo ()
  (fields owner x y vx vy life color trail)
  (constructor (p-owner px py pvx pvy pcol)
    (setq owner p-owner x px y py vx pvx vy pvy life 4.2 color pcol trail '()))

  (method (step! dt gx gy mu world-w world-h)
    (let* ((ga (gravity-accel x y gx gy mu))
           (ax (car ga)) (ay (cadr ga)))
      (setq trail (cons (list x y) (take-n trail 8))
            vx (+ vx (* ax dt))
            vy (+ vy (* ay dt))
            x  (+ x (* vx dt))
            y  (+ y (* vy dt))
            life (- life dt))
      ;; Wrap torpedoes across deep-space viewport boundaries
      (when (< x 0.0) (setq x (+ x world-w) trail '()))
      (when (> x world-w) (setq x (- x world-w) trail '()))
      (when (< y 0.0) (setq y (+ y world-h) trail '()))
      (when (> y world-h) (setq y (- y world-h) trail '()))))

  (method (alive?) (> life 0.0))

  (method (draw canvas)
    ;; Draw glowing plasma tail
    (let loop ((pts trail) (r 2.6))
      (when (and (pair? pts) (> r 0.7))
        (canvas 'draw-circle (caar pts) (cadar pts) r color #f)
        (loop (cdr pts) (* r 0.82))))
    ;; Bright core
    (canvas 'draw-circle x y 3.4 "#ffffff" color 1.5)))

;; ==================== Spacecraft Class ====================

(define-class SpaceShip ()
  (fields id name color x y vx vy theta omega
          fuel hull alive thrust-on
          fire-cd hyper-cd invuln-cd
          spr-w spr-h hit-r smooth?
          img-idle img-thrust)

  (constructor (sid sname scol sw sh hr sm? idle-img thr-img)
    (setq id sid name sname color scol
          spr-w sw spr-h sh hit-r hr smooth? sm?
          img-idle idle-img img-thrust thr-img
          x 0.0 y 0.0 vx 0.0 vy 0.0 theta 0.0 omega 0.0
          fuel 100.0 hull 100.0 alive #t thrust-on #f
          fire-cd 0.0 hyper-cd 0.0 invuln-cd 0.0))

  (method (spawn-orbit! cx cy radius angle-rad mu ccw?)
    ;; Place ship on a true circular Keplerian orbit around Jupiter
    (let* ((v-circ (sqrt (/ mu radius)))
           (dir (if ccw? -1.0 1.0))
           ;; Tangent direction (dir * (-sin a), dir * cos a)
           (tx (* dir (- (sin angle-rad))))
           (ty (* dir (cos angle-rad))))
      (setq x (+ cx (* radius (cos angle-rad)))
            y (+ cy (* radius (sin angle-rad)))
            vx (* v-circ tx)
            vy (* v-circ ty)
            ;; Point nose along velocity vector (nose-up sprite: (sin th, -cos th) = (tx, ty))
            theta (atan tx (- ty))
            omega 0.0
            fuel 100.0 hull 100.0 alive #t thrust-on #f
            fire-cd 0.3 hyper-cd 0.0 invuln-cd 0.5)))

  (method (nose-pos)
    (list (+ x (* (+ (* 0.5 spr-h) 4.0) (sin theta)))
          (- y (* (+ (* 0.5 spr-h) 4.0) (cos theta)))))

  (method (tail-pos)
    (list (- x (* (* 0.44 spr-h) (sin theta)))
          (+ y (* (* 0.44 spr-h) (cos theta)))))

  (method (step! dt thrust? left? right? gx gy mu world-w world-h)
    (when alive
      (setq fire-cd   (max 0.0 (- fire-cd dt))
            hyper-cd  (max 0.0 (- hyper-cd dt))
            invuln-cd (max 0.0 (- invuln-cd dt)))
      ;; Smooth rotational response
      (let ((rot (+ (if left? -1.0 0.0) (if right? 1.0 0.0))))
        (setq theta (wrap-angle (+ theta (* rot 3.2 dt)))))
      ;; Gravity + Main engine thrust
      (let* ((ga (gravity-accel x y gx gy mu))
             (ax (car ga)) (ay (cadr ga)))
        (if (and thrust? (> fuel 0.0))
            (begin
              (setq ax (+ ax (* 145.0 (sin theta)))
                    ay (- ay (* 145.0 (cos theta)))
                    fuel (max 0.0 (- fuel (* 8.5 dt)))
                    thrust-on #t))
            (begin
              (setq fuel (min 100.0 (+ fuel (* 3.2 dt)))
                    thrust-on #f)))
        (setq vx (+ vx (* ax dt))
              vy (+ vy (* ay dt)))
        ;; Cap maximum orbital speed so slingshots stay playable
        (let ((spd (sqrt (+ (* vx vx) (* vy vy)))))
          (when (> spd 270.0)
            (let ((s (/ 270.0 spd)))
              (setq vx (* vx s) vy (* vy s)))))
        (setq x (+ x (* vx dt))
              y (+ y (* vy dt)))
        ;; Soft space wrap-around at viewport boundaries
        (when (< x -20.0) (setq x (+ world-w 20.0)))
        (when (> x (+ world-w 20.0)) (setq x -20.0))
        (when (< y -20.0) (setq y (+ world-h 20.0)))
        (when (> y (+ world-h 20.0)) (setq y -20.0)))))

  (method (draw canvas tick)
    (when alive
      (let* ((deg (* theta RAD->DEG))
             (dx  (- x (* 0.5 spr-w)))
             (dy  (- y (* 0.5 spr-h))))
        ;; If Fighter (no separate flame sprite), draw twin plasma jets at tail when thrusting
        (when (and thrust-on (eq? img-idle img-thrust))
          (let* ((tp (self 'tail-pos))
                 (tx (car tp)) (ty (cadr tp))
                 (flen (+ 10.0 (* 5.0 (sin (* tick 2.2)))))
                 (ex (- tx (* flen (sin theta))))
                 (ey (+ ty (* flen (cos theta)))))
            (canvas 'draw-line tx ty ex ey "#fb923c" 6.0)
            (canvas 'draw-line tx ty ex ey "#fef08a" 2.5)))
        ;; Draw active ship sprite
        (let ((spr (if thrust-on img-thrust img-idle))
              (alpha (if (and (> invuln-cd 0.0) (= (% tick 4) 0)) 0.55 1.0)))
          (canvas 'draw-image spr dx dy spr-w spr-h deg alpha smooth?))
        ;; Subtle ring indicator when invulnerable after warp
        (when (> invuln-cd 0.0)
          (canvas 'draw-circle x y (+ hit-r 6.0) #f color 1.5))))))

;; ==================== Main Orbital Spacewar Game Window ====================

(define-class SpacewarGame (Window)
  (fields (world-w 960) (world-h 620)
          (gx 480.0) (gy 310.0) (jupiter-r 58.0) (mu 2600000.0)
          canvas timer jupiter-img iss-img stars
          p1 p2
          (iss-angle 0.6) (iss-r 156.0) (iss-x 0.0) (iss-y 0.0)
          (torpedoes '()) (particles '())
          ;; Input state
          (k-w #f) (k-s #f) (k-a #f) (k-d #f) (k-space #f)
          (k-up #f) (k-down #f) (k-left #f) (k-right #f) (k-enter #f)
          ;; Game settings & scoring
          (ai-p2 #t) (show-orbits #t) (paused #f)
          (round-state 'playing) (round-msg "") (round-timer 0.0)
          (score-p1 0) (score-p2 0) (tick 0)
          btn-mode btn-orbit lbl-status)

  (constructor ()
    (super 'init "LiTorch Spacewar! — Jupiter Orbit Edition" 988 696)
    (self 'set-style! "QWidget { background: #05070e; color: #e2e8f0; font-family: sans-serif; }
                       QPushButton { background: #1e293b; border: 1px solid #334155; border-radius: 5px; padding: 5px 12px; }
                       QPushButton:hover { background: #334155; }")

    (setq canvas      (Canvas world-w world-h)
          ;; Pre-scale 4000x4000 Jupiter ONCE so per-frame painting is instant
          jupiter-img ((Sprite (asset-path "jupiter.png")) 'scale 144 144 #t)
          iss-img     ((Sprite (asset-path "iss-small.png")) 'scale 66 39 #t)
          btn-mode    (Button "Mode: 1P vs AI (M)")
          btn-orbit   (Button "Orbits: ON (O)")
          lbl-status  (Label "1P: WASD/Arrows + Space | Warp: S/Down | M: 2P | O: Orbits"))
    (canvas 'set-min-size! world-w world-h)
    (canvas 'set-keep-aspect! #t)

    ;; Load ship sprites
    (let ((sh1 ((Sprite (asset-path "spaceshuttle1-small.png")) 'scale 30 55 #t))
          (sh2 ((Sprite (asset-path "spaceshuttle2-small.png")) 'scale 30 55 #t))
          (ftr ((Sprite (asset-path "spaceship.png")) 'scale 42 42 #f)))
      (setq p1 (SpaceShip 1 "SHUTTLE" "#38bdf8" 30.0 55.0 18.0 #t sh1 sh2)
            p2 (SpaceShip 2 "FIGHTER" "#fb7185" 42.0 42.0 18.0 #f ftr ftr)))

    ;; Starfield
    (let loop ((i 0) (acc '()))
      (if (>= i 130)
          (setq stars acc)
          (loop (+ i 1)
                (cons (list (rand-uniform 4 (- world-w 4))
                            (rand-uniform 4 (- world-h 4))
                            (rand-uniform 0.6 1.8)
                            (if (= (% i 7) 0) "#bae6fd"
                                (if (= (% i 11) 0) "#fde68a" "#e2e8f0")))
                      acc))))

    (let ((btn-reset (Button "New Round (R)"))
          (btn-pause (Button "Pause (P)"))
          (bar (HBox)))
      (btn-reset 'on-click (lambda () (self 'reset-round!) (canvas 'set-focus!)))
      (btn-pause 'on-click (lambda () (setq paused (not paused)) (canvas 'set-focus!)))
      (btn-mode  'on-click (lambda () (self 'toggle-mode!) (canvas 'set-focus!)))
      (btn-orbit 'on-click (lambda () (self 'toggle-orbits!) (canvas 'set-focus!)))
      (bar 'set-spacing! 8)
      (bar 'add btn-reset) (bar 'add btn-pause) (bar 'add btn-mode) (bar 'add btn-orbit)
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
        (cond ((eq? k 'w) (setq k-w #t))
              ((eq? k 's) (setq k-s #t))
              ((eq? k 'a) (setq k-a #t))
              ((eq? k 'd) (setq k-d #t))
              ((eq? k 'space) (setq k-space #t))
              ((eq? k 'up) (setq k-up #t))
              ((eq? k 'down) (setq k-down #t))
              ((eq? k 'left) (setq k-left #t))
              ((eq? k 'right) (setq k-right #t))
              ((eq? k 'return) (setq k-enter #t))
              ((eq? k 'm) (self 'toggle-mode!))
              ((eq? k 'o) (self 'toggle-orbits!))
              ((eq? k 'r) (self 'reset-round!))
              ((eq? k 'p) (setq paused (not paused))))))
    (canvas 'on-key-release
      (lambda (k)
        (cond ((eq? k 'w) (setq k-w #f))
              ((eq? k 's) (setq k-s #f))
              ((eq? k 'a) (setq k-a #f))
              ((eq? k 'd) (setq k-d #f))
              ((eq? k 'space) (setq k-space #f))
              ((eq? k 'up) (setq k-up #f))
              ((eq? k 'down) (setq k-down #f))
              ((eq? k 'left) (setq k-left #f))
              ((eq? k 'right) (setq k-right #f))
              ((eq? k 'return) (setq k-enter #f)))))

    (setq timer (Timer))
    (timer 'on-timeout (lambda () (self 'step-frame!)))
    (self 'reset-round!))

  (method (toggle-mode!)
    (setq ai-p2 (not ai-p2))
    (btn-mode 'set-text! (if ai-p2 "Mode: 1P vs AI (M)" "Mode: 2P Local (M)"))
    (lbl-status 'set-text!
      (if ai-p2
          "1P: WASD/Arrows + Space | Hyperspace: S/Down | M=2P | O=Orbits | R=Reset"
          "P1: WASD+Space | P2: Arrows+Enter | Hyperspace: S/Down | M=1P AI | R=Reset"))
    self)

  (method (toggle-orbits!)
    (setq show-orbits (not show-orbits))
    (btn-orbit 'set-text! (if show-orbits "Orbits: ON (O)" "Orbits: OFF (O)"))
    self)

  (method (reset-round!)
    (p1 'spawn-orbit! gx gy 252.0 PI mu #t)
    (p2 'spawn-orbit! gx gy 252.0 0.0 mu #t)
    (setq iss-angle 0.85
          iss-x (+ gx (* iss-r (cos iss-angle)))
          iss-y (+ gy (* iss-r (sin iss-angle)))
          torpedoes '()
          particles '()
          round-state 'playing
          round-msg ""
          round-timer 0.0
          paused #f)
    (self 'render!))

  (method (spawn-burst! cx cy count col1 col2 speed-max)
    (for* (i 0 count)
      (let ((ang (rand-uniform 0.0 TWO-PI))
            (spd (rand-uniform 25.0 speed-max)))
        (setq particles
              (cons (SpaceParticle cx cy (* spd (cos ang)) (* spd (sin ang))
                                   (rand-uniform 0.30 0.95)
                                   (if (= (% i 2) 0) col1 col2)
                                   (rand-uniform 2.0 5.2))
                    particles)))))

  (method (fire-torpedo! ship)
    (when (and (field ship 'alive) (<= (field ship 'fire-cd) 0.0))
      (let* ((np (ship 'nose-pos))
             (th (field ship 'theta))
             (tvx (+ (field ship 'vx) (* 215.0 (sin th))))
             (tvy (- (field ship 'vy) (* 215.0 (cos th)))))
        (setq torpedoes (cons (Torpedo (field ship 'id) (car np) (cadr np) tvx tvy (field ship 'color))
                              torpedoes))
        (set-field! ship 'fire-cd 0.34))))

  (method (hyperspace! ship)
    (when (and (field ship 'alive) (<= (field ship 'hyper-cd) 0.0))
      (self 'spawn-burst! (field ship 'x) (field ship 'y) 18 "#a855f7" "#38bdf8" 140.0)
      (let ((r (rand-uniform 195.0 275.0))
            (ang (rand-uniform 0.0 TWO-PI)))
        (let* ((v-circ (sqrt (/ mu r)))
               (tx (sin ang))
               (ty (- (cos ang))))
          (set-field! ship 'x (+ gx (* r (cos ang))))
          (set-field! ship 'y (+ gy (* r (sin ang))))
          (set-field! ship 'vx (* v-circ tx))
          (set-field! ship 'vy (* v-circ ty))
          (set-field! ship 'hyper-cd 3.5)
          (set-field! ship 'invuln-cd 0.7)
          (self 'spawn-burst! (field ship 'x) (field ship 'y) 18 "#e879f9" "#ffffff" 120.0)))))

  ;; Orbital AI pilot for P2 (avoids Jupiter crash, tracks & leads P1, fires plasma torpedoes)
  (method (compute-ai ship target)
    (if (or (not (field ship 'alive)) (not (field target 'alive)))
        (list #f #f #f #f #f)
        (let* ((sx (field ship 'x)) (sy (field ship 'y))
               (svx (field ship 'vx)) (svy (field ship 'vy))
               (th (field ship 'theta))
               (dx-g (- sx gx)) (dy-g (- sy gy))
               (r-g (sqrt (+ (* dx-g dx-g) (* dy-g dy-g))))
               ;; Radial velocity toward Jupiter (< 0 means falling inward)
               (v-rad (/ (+ (* dx-g svx) (* dy-g svy)) (max 1.0 r-g)))
               ;; Danger check: too close to Jupiter or plunging inward
               (danger? (or (< r-g 145.0) (and (< r-g 195.0) (< v-rad -35.0))))
               ;; Target lead position
               (lead-x (+ (field target 'x) (* 0.55 (- (field target 'vx) svx))))
               (lead-y (+ (field target 'y) (* 0.55 (- (field target 'vy) svy))))
               ;; Desired heading: escape radially/prograde if in danger, else aim at target
               (des-th (if danger?
                           (atan (+ dx-g (* -0.6 dy-g)) (- (+ dy-g (* 0.6 dx-g))))
                           (atan (- lead-x sx) (- (- lead-y sy)))))
               (err (wrap-angle (- des-th th)))
               (left?  (< err -0.09))
               (right? (> err  0.09))
               (dist-t (sqrt (+ (* (- lead-x sx) (- lead-x sx))
                                (* (- lead-y sy) (- lead-y sy)))))
               (thrust? (or (and danger? (< (abs err) 0.75))
                            (and (> r-g 290.0) (< (abs err) 0.5))
                            (and (> dist-t 240.0) (< (abs err) 0.35))))
               (fire? (and (not danger?) (< (abs err) 0.22) (< dist-t 460.0)))
               (hyper? (< r-g 92.0)))
          (list thrust? left? right? fire? hyper?))))

  (method (damage-ship! ship amount)
    (when (and (field ship 'alive) (<= (field ship 'invuln-cd) 0.0))
      (set-field! ship 'hull (max 0.0 (- (field ship 'hull) amount)))
      (self 'spawn-burst! (field ship 'x) (field ship 'y) 16 "#facc15" (field ship 'color) 150.0)
      (when (<= (field ship 'hull) 0.0)
        (set-field! ship 'alive #f)
        (self 'spawn-burst! (field ship 'x) (field ship 'y) 48 "#ffffff" "#ef4444" 240.0))))

  (method (step-frame!)
    (when (not paused)
      (setq tick (+ tick 1))
      (let ((dt 0.033))
        ;; Advance ISS in a real circular Keplerian orbit around Jupiter
        (let ((omega-iss (/ (sqrt (/ mu iss-r)) iss-r)))
          (setq iss-angle (wrap-angle (- iss-angle (* omega-iss dt)))
                iss-x (+ gx (* iss-r (cos iss-angle)))
                iss-y (+ gy (* iss-r (sin iss-angle)))))

        ;; Controls for P1 and P2
        (let* ((p1-th (if ai-p2 (or k-w k-up) k-w))
               (p1-lt (if ai-p2 (or k-a k-left) k-a))
               (p1-rt (if ai-p2 (or k-d k-right) k-d))
               (p1-fr (if ai-p2 (or k-space k-enter) k-space))
               (p1-hy (if ai-p2 (or k-s k-down) k-s))
               (ai-ctrl (if ai-p2 (self 'compute-ai p2 p1) (list k-up k-left k-right k-enter k-down)))
               (p2-th (list-ref ai-ctrl 0))
               (p2-lt (list-ref ai-ctrl 1))
               (p2-rt (list-ref ai-ctrl 2))
               (p2-fr (list-ref ai-ctrl 3))
               (p2-hy (list-ref ai-ctrl 4)))

          (when (eq? round-state 'playing)
            (when p1-fr (self 'fire-torpedo! p1))
            (when p1-hy (self 'hyperspace! p1))
            (when p2-fr (self 'fire-torpedo! p2))
            (when p2-hy (self 'hyperspace! p2)))

          (p1 'step! dt p1-th p1-lt p1-rt gx gy mu world-w world-h)
          (p2 'step! dt p2-th p2-lt p2-rt gx gy mu world-w world-h)

          ;; Exhaust sparks for thrusting ships
          (for-each
            (lambda (s)
              (when (and (field s 'alive) (field s 'thrust-on))
                (let ((tp (s 'tail-pos)) (th (field s 'theta)))
                  (setq particles
                        (cons (SpaceParticle (car tp) (cadr tp)
                                             (- (field s 'vx) (* 95.0 (sin th)))
                                             (+ (field s 'vy) (* 95.0 (cos th)))
                                             0.22 (if (= (field s 'id) 1) "#7dd3fc" "#fb923c") 2.6)
                              particles)))))
            (list p1 p2)))

        ;; Step torpedoes + collisions with Jupiter, ISS, and ships
        (for-each (lambda (t) (t 'step! dt gx gy mu world-w world-h)) torpedoes)
        (setq torpedoes
              (filter
                (lambda (t)
                  (let* ((tx (field t 'x)) (ty (field t 'y))
                         (dg (sqrt (+ (* (- tx gx) (- tx gx)) (* (- ty gy) (- ty gy)))))
                         (di (sqrt (+ (* (- tx iss-x) (- tx iss-x)) (* (- ty iss-y) (- ty iss-y)))))
                         (hit? #f))
                    (cond
                      ((< dg (+ jupiter-r 2.0))
                       (self 'spawn-burst! tx ty 8 "#fb923c" "#fde047" 80.0)
                       (setq hit? #t))
                      ((< di 26.0)
                       (self 'spawn-burst! tx ty 10 "#e2e8f0" "#38bdf8" 110.0)
                       (setq hit? #t))
                      ((and (field p1 'alive) (not (= (field t 'owner) 1))
                            (< (sqrt (+ (* (- tx (field p1 'x)) (- tx (field p1 'x)))
                                        (* (- ty (field p1 'y)) (- ty (field p1 'y)))))
                               (+ (field p1 'hit-r) 4.0)))
                       (self 'damage-ship! p1 34.0)
                       (setq hit? #t))
                      ((and (field p2 'alive) (not (= (field t 'owner) 2))
                            (< (sqrt (+ (* (- tx (field p2 'x)) (- tx (field p2 'x)))
                                        (* (- ty (field p2 'y)) (- ty (field p2 'y)))))
                               (+ (field p2 'hit-r) 4.0)))
                       (self 'damage-ship! p2 34.0)
                       (setq hit? #t)))
                    (and (not hit?) (t 'alive?))))
                torpedoes))

        ;; Ship collisions with Jupiter, ISS, or each other
        (for-each
          (lambda (s)
            (when (field s 'alive)
              (let ((dg (sqrt (+ (* (- (field s 'x) gx) (- (field s 'x) gx))
                                 (* (- (field s 'y) gy) (- (field s 'y) gy)))))
                    (di (sqrt (+ (* (- (field s 'x) iss-x) (- (field s 'x) iss-x))
                                 (* (- (field s 'y) iss-y) (- (field s 'y) iss-y))))))
                ;; Plunged into Jupiter's atmosphere!
                (when (< dg (+ jupiter-r 14.0))
                  (self 'damage-ship! s 100.0))
                ;; Deflect off the orbiting ISS with sparks
                (when (< di 36.0)
                  (let* ((nx (/ (- (field s 'x) iss-x) (max 1.0 di)))
                         (ny (/ (- (field s 'y) iss-y) (max 1.0 di))))
                    (set-field! s 'x (+ iss-x (* nx 38.0)))
                    (set-field! s 'y (+ iss-y (* ny 38.0)))
                    (set-field! s 'vx (* nx 120.0))
                    (set-field! s 'vy (* ny 120.0))
                    (self 'damage-ship! s 15.0))))))
          (list p1 p2))

        ;; Ship-to-ship collision
        (when (and (field p1 'alive) (field p2 'alive))
          (let ((ds (sqrt (+ (* (- (field p1 'x) (field p2 'x)) (- (field p1 'x) (field p2 'x)))
                             (* (- (field p1 'y) (field p2 'y)) (- (field p1 'y) (field p2 'y)))))))
            (when (< ds 34.0)
              (self 'damage-ship! p1 100.0)
              (self 'damage-ship! p2 100.0))))

        ;; Round victory detection
        (when (and (eq? round-state 'playing)
                   (or (not (field p1 'alive)) (not (field p2 'alive))))
          (setq round-state 'round-over round-timer 2.4)
          (cond
            ((and (not (field p1 'alive)) (not (field p2 'alive)))
             (setq round-msg "MUTUAL DESTRUCTION!"))
            ((field p1 'alive)
             (setq score-p1 (+ score-p1 1)
                   round-msg "SHUTTLE (P1) WINS THE ORBIT!"))
            (else
             (setq score-p2 (+ score-p2 1)
                   round-msg (if ai-p2 "AI FIGHTER WINS THE ORBIT!" "FIGHTER (P2) WINS THE ORBIT!")))))

        (when (eq? round-state 'round-over)
          (setq round-timer (- round-timer dt))
          (when (<= round-timer 0.0)
            (self 'reset-round!)))

        ;; Particles
        (for-each (lambda (p) (p 'step! dt)) particles)
        (setq particles (filter (lambda (p) (p 'alive?)) particles))
        (self 'render!))))

  ;; Draw predicted future Keplerian orbit curve for a ship
  (method (draw-orbit-prediction canvas ship col)
    (when (and show-orbits (field ship 'alive))
      (let loop ((i 0) (px (field ship 'x)) (py (field ship 'y))
                 (pvx (field ship 'vx)) (pvy (field ship 'vy)))
        (when (< i 34)
          (let* ((ga (gravity-accel px py gx gy mu))
                 (dt-p 0.14)
                 (nvx (+ pvx (* (car ga) dt-p)))
                 (nvy (+ pvy (* (cadr ga) dt-p)))
                 (nx (+ px (* nvx dt-p)))
                 (ny (+ py (* nvy dt-p))))
            (when (> (caddr ga) (+ jupiter-r 6.0))
              (when (= (% i 2) 0)
                (canvas 'draw-circle nx ny 1.6 col #f))
              (loop (+ i 1) nx ny nvx nvy)))))))

  (method (render!)
    (canvas 'clear "#04060d")

    ;; Starfield
    (for-each (lambda (s)
                (canvas 'draw-circle (car s) (cadr s) (caddr s) (cadddr s) #f))
              stars)

    ;; Faint ISS orbital reference ring & Jupiter gravity well aura
    (canvas 'draw-circle gx gy iss-r #f "#44334155" 1.0)
    (canvas 'draw-circle gx gy (+ jupiter-r 9) "#20f59e0b" "#55fb923c" 1.2)

    ;; Predictive orbital trails for P1 & P2
    (self 'draw-orbit-prediction canvas p1 "#9938bdf8")
    (self 'draw-orbit-prediction canvas p2 "#99fb7185")

    ;; Central Jupiter sprite (pre-scaled 144x144)
    (canvas 'draw-image jupiter-img (- gx 72.0) (- gy 72.0) 144 144 (* tick 0.12) 1.0 #t)

    ;; Orbiting ISS station (rotates tangent to orbit)
    (let ((iss-deg (* (+ iss-angle (* 0.5 PI)) RAD->DEG)))
      (canvas 'draw-image iss-img (- iss-x 33.0) (- iss-y 19.5) 66 39 iss-deg 0.95 #t))

    ;; Torpedoes, particles, and ships
    (for-each (lambda (t) (t 'draw canvas)) torpedoes)
    (for-each (lambda (p) (p 'draw canvas)) particles)
    (p1 'draw canvas tick)
    (p2 'draw canvas tick)

    ;; Top-Left HUD: Player 1 (Space Shuttle)
    (canvas 'draw-rect 10 10 210 74 "#cc090e1d" "#38bdf8" 1.2)
    (canvas 'draw-text 20 28 (format "P1 SHUTTLE   WINS: ~a" score-p1) "#38bdf8" 11)
    (canvas 'draw-text 20 48 "HULL" "#cbd5e1" 9)
    (canvas 'draw-rect 62 39 144 10 "#1e293b" "#475569" 1.0)
    (canvas 'draw-rect 63 40 (* 1.42 (field p1 'hull)) 8 "#38bdf8" #f)
    (canvas 'draw-text 20 68 "FUEL" "#cbd5e1" 9)
    (canvas 'draw-rect 62 59 144 10 "#1e293b" "#475569" 1.0)
    (canvas 'draw-rect 63 60 (* 1.42 (field p1 'fuel)) 8 "#facc15" #f)

    ;; Top-Right HUD: Player 2 / Orbital AI (Red Fighter)
    (canvas 'draw-rect (- world-w 220) 10 210 74 "#cc090e1d" "#fb7185" 1.2)
    (canvas 'draw-text (- world-w 210) 28
                       (format "~a   WINS: ~a" (if ai-p2 "AI FIGHTER" "P2 FIGHTER") score-p2)
                       "#fb7185" 11)
    (canvas 'draw-text (- world-w 210) 48 "HULL" "#cbd5e1" 9)
    (canvas 'draw-rect (- world-w 168) 39 144 10 "#1e293b" "#475569" 1.0)
    (canvas 'draw-rect (- world-w 167) 40 (* 1.42 (field p2 'hull)) 8 "#fb7185" #f)
    (canvas 'draw-text (- world-w 210) 68 "FUEL" "#cbd5e1" 9)
    (canvas 'draw-rect (- world-w 168) 59 144 10 "#1e293b" "#475569" 1.0)
    (canvas 'draw-rect (- world-w 167) 60 (* 1.42 (field p2 'fuel)) 8 "#facc15" #f)

    ;; Center Top Title Tag
    (canvas 'draw-text (- gx 78) 26 "JUPITER ORBITAL ARENA" "#94a3b8" 10)

    ;; Round Over / Pause Overlays
    (cond
      ((eq? round-state 'round-over)
       (canvas 'draw-rect (- gx 195) (- gy 42) 390 84 "#dd0a0f1f" "#facc15" 2.0)
       (canvas 'draw-text (- gx 155) (- gy 4) round-msg "#facc15" 14)
       (canvas 'draw-text (- gx 112) (+ gy 24) "Next orbital duel starting..." "#cbd5e1" 11))
      (paused
       (canvas 'draw-text (- gx 45) (- gy 105) "PAUSED" "#facc15" 18)))

    (canvas 'update!)))

;; ==================== Entrypoint ====================

(define app (Application))
(define game (SpacewarGame))
(game 'show)
((field game 'canvas) 'set-focus!)

(cond
  (*smoke?*
   ;; Run 42 frames with P1 thrusting and firing so the capture shows live orbital combat!
   (set-field! game 'k-w #t)
   (for* (i 0 42)
     (when (or (= i 10) (= i 25)) (game 'fire-torpedo! (field game 'p1)))
     (game 'step-frame!))
   (app 'process-events)
   ((field game 'canvas) 'save! "/tmp/spacewar_frame.png")
   (println (format "PASS: spacewar smoke-test | p1-hull=~a | p2-hull=~a | torpedoes=~a"
                    (round (field (field game 'p1) 'hull))
                    (round (field (field game 'p2) 'hull))
                    (length (field game 'torpedoes))))
   (game 'close)
   (app 'process-events))
  ((not *repl?*)
   ((field game 'timer) 'start! 33)
   (app 'run))
  (else
   ((field game 'timer) 'start! 33)))
