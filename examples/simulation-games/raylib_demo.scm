;; examples/simulation-games/raylib_demo.scm — Interactive LiTorch × raylib 5.5 3D + PyTorch Showcase
;;
;; Demonstrates:
;;   - Real-time 3D scene rendered at 60 FPS via raylib 5.5 (`lib/raylib.scm`)
;;   - 3D heightmap terrain generated directly from a 2D PyTorch Tensor
;;   - Live PyTorch plasma/wave `[96, 96, 3]` Tensor streamed to a GPU `RlTexture` every frame
;;   - Spinning 3D torus knot textured with the live PyTorch Tensor
;;   - 3D mouse ray picking (`cam 'mouse-ray` + `rl-ray-hit-sphere`) to bounce glowing orbs
;;   - PyTorch-synthesized FM bell chime played through raylib audio (`RlSound` from Tensor!)
;;   - Offscreen Picture-in-Picture `RlRenderTexture` (FBO) read back as a PyTorch Tensor
;;     every frame (live RL / JEPA vision observation pipeline!)
;;   - Custom GLSL 330 fragment shader compiled from Scheme string (press S to toggle!)
;;   - Sprite compositing (`examples/assets/jupiter.png`, `spaceship.png`)
;;
;; Controls:
;;   Left-Mouse Drag / Arrows / WASD : Orbit 3D camera
;;   Mouse Wheel / Q / E             : Zoom in / out
;;   Click on any glowing 3D orb     : Launch orb + play PyTorch chime
;;   S                               : Toggle custom GLSL vignette/glow shader
;;   Space                           : Pause / resume animation
;;   P                               : Save screenshot to /tmp/raylib_demo_shot.png
;;   ESC                             : Quit
;;
;; Usage:
;;   ./litorch examples/simulation-games/raylib_demo.scm                ; interactive 60 FPS window
;;   ./litorch examples/simulation-games/raylib_demo.scm --smoke-test   ; hidden GPU render + PNG capture

(import "raylib")

(define PI 3.141592653589793)
(define *smoke?* (and (member "--smoke-test" *args*) #t))

(define (asset-path name)
  (let ((p1 (string-append "examples/assets/" name))
        (p2 (string-append "../assets/" name))
        (p3 (string-append "assets/" name)))
    (cond ((file-exists? p1) p1)
          ((file-exists? p2) p2)
          ((file-exists? p3) p3)
          (else #f))))

;; ==================== PyTorch Procedural Generators ====================

;; Build a 2D [64, 64] smooth heightfield Tensor for 3D terrain mesh generation
(define (make-terrain-tensor n)
  (let* ((lin (tensor-linspace -3.2 3.2 n))
         (x   (lin 'reshape (list 1 n)))
         (z   (lin 'reshape (list n 1)))
         (r   (tensor-sqrt (+ (* x x) (* z z) 0.05)))
         (peaks (* 0.55 (tensor-exp (* -0.35 (+ (* (- x 1.3) (- x 1.3))
                                                (* (- z 1.1) (- z 1.1)))))))
         (ridge (* 0.45 (tensor-exp (* -0.40 (+ (* (+ x 1.5) (+ x 1.5))
                                                (* (+ z 1.2) (+ z 1.2)))))))
         (waves (* 0.20 (tensor-cos (* r 2.6)))))
    (+ peaks ridge waves 0.35)))

;; Precompute normalized coordinate grids for fast live PyTorch plasma texture [96, 96, 3]
(define PLASMA-SZ 96)
(define *px* ((tensor-linspace -3.14 3.14 PLASMA-SZ) 'reshape (list 1 PLASMA-SZ)))
(define *py* ((tensor-linspace -3.14 3.14 PLASMA-SZ) 'reshape (list PLASMA-SZ 1)))
(define *pr* (tensor-sqrt (+ (* *px* *px*) (* *py* *py*) 0.01)))

(define (compute-plasma-tensor t)
  (let* ((v1 (tensor-sin (+ (* *px* 1.6) (* t 2.1))))
         (v2 (tensor-cos (+ (* *py* 1.8) (* t -1.5))))
         (v3 (tensor-sin (+ (* *pr* 2.4) (* t -2.8))))
         (v  (* 0.3333 (+ v1 v2 v3)))
         (r  (* 0.5 (+ 1.0 (tensor-sin (+ (* v 3.14) 0.0)))))
         (g  (* 0.5 (+ 1.0 (tensor-sin (+ (* v 3.14) 2.09)))))
         (b  (* 0.5 (+ 1.0 (tensor-sin (+ (* v 3.14) 4.18))))))
    (tensor-stack (list r g b) 2)))

;; Synthesize a crisp stereo FM bell chime directly in PyTorch for raylib audio!
(define (make-chime-tensor freq)
  (let* ((sr 44100)
         (n  (inexact->exact (round (* sr 0.38))))
         (ts (tensor-linspace 0.0 0.38 n))
         (env (tensor-exp (* -9.5 ts)))
         (mod (* 1.6 (tensor-exp (* -14.0 ts)) (tensor-sin (* (* 2.0 PI (* freq 2.5)) ts))))
         (sig (* 0.35 env (tensor-sin (+ (* (* 2.0 PI freq) ts) mod)))))
    sig))

;; ==================== Custom GLSL 330 Post-Processing Shader ====================

(define POST-FRAG-SHADER "
#version 330
in vec2 fragTexCoord;
in vec4 fragColor;
uniform sampler2D texture0;
uniform float uTime;
out vec4 finalColor;
void main() {
    vec2 uv = fragTexCoord;
    vec4 base = texture(texture0, uv) * fragColor;
    // Subtle chromatic highlight + cinematic vignette
    float r = texture(texture0, uv + vec2(0.0018, 0.0)).r;
    float b = texture(texture0, uv - vec2(0.0018, 0.0)).b;
    vec3 col = vec3(r, base.g, b);
    float d = distance(uv, vec2(0.5));
    float vig = smoothstep(0.92, 0.28, d);
    float scan = 0.96 + 0.04 * sin(uv.y * 420.0 + uTime * 3.0);
    finalColor = vec4(col * vig * scan, 1.0);
}
")

;; ==================== Main Demo ====================

(rl-set-trace-log-level! 'warning)
(if *smoke?*
    (rl-set-config-flags! 'hidden 'msaa)
    (rl-set-config-flags! 'msaa 'vsync 'resizable))

(define WIN-W 960)
(define WIN-H 600)
(rl-init-window! WIN-W WIN-H "LiTorch x raylib 5.5 — Live PyTorch 3D & Vision Demo")
(rl-set-target-fps! 60)

;; Optional audio (only in interactive mode so headless smoke tests never touch audio hardware)
(define chime-snd #f)
(when (not *smoke?*)
  (when (rl-init-audio!)
    (setq chime-snd (RlSound (make-chime-tensor 660.0) 44100))))

;; Build 3D models & textures
(define terrain-img (RlImage 'checked 256 256 16 16 "#1e3a5f" "#0f1e36"))
(define terrain-tex (terrain-img '->texture))
(terrain-tex 'set-filter! 'bilinear)
(terrain-img 'unload!)

(define terrain-model (RlModel 'heightmap (make-terrain-tensor 64) '(14.0 2.6 14.0)))
(terrain-model 'set-texture! terrain-tex)

(define plasma-tex (RlTexture (compute-plasma-tensor 0.0)))
(plasma-tex 'set-filter! 'bilinear)

(define knot-model (RlModel 'knot 0.45 1.35 18 72))
(knot-model 'set-texture! plasma-tex)

;; Load optional sprite assets for HUD / sky accent
(define jupiter-tex (let ((p (asset-path "jupiter.png"))) (if p (RlTexture p) #f)))
(when jupiter-tex (jupiter-tex 'set-filter! 'bilinear))
(define ship-tex (let ((p (asset-path "spaceship.png"))) (if p (RlTexture p) #f)))
(when ship-tex (ship-tex 'set-filter! 'point))

;; Offscreen FBOs:
;;  - main-fbo: full scene buffer so we can apply optional GLSL post shader & capture smoke-test PNG
;;  - vision-fbo: 160x120 overhead "AI agent eye" read back as a PyTorch Tensor every frame!
(define main-fbo   (RlRenderTexture WIN-W WIN-H))
(define vision-fbo (RlRenderTexture 160 120))

(define post-shader (RlShader 'from-memory #f POST-FRAG-SHADER))
(define loc-time (post-shader 'loc "uTime"))

;; Cameras
(define cam3d (RlCamera3D '(9.5 6.5 9.5) '(0.0 1.4 0.0) '(0.0 1.0 0.0) 45.0))
(define top-cam (RlCamera3D '(0.0 13.5 0.01) '(0.0 1.2 0.0) '(0.0 0.0 -1.0) 50.0))

;; Interactive orbiting glowing orbs (clickable via 3D ray picking!)
;; Each orb: (angle radius base-y boost-vy color)
(define *orbs*
  (list (list 0.0   4.2 2.4 0.0 "#38bdf8")
        (list 1.57  4.2 2.7 0.0 "#facc15")
        (list 3.14  4.2 2.5 0.0 "#fb7185")
        (list 4.71  4.2 2.8 0.0 "#4ade80")))

;; Demo state
(define *yaw* 0.72)
(define *pitch* 0.46)
(define *dist* 13.0)
(define *sim-t* 0.0)
(define *paused* #f)
(define *shader-on* #t)
(define *pings* 0)
(define *obs-rgb* '(0 0 0))

(define (draw-3d-world cam t)
  (rl-with-mode-3d cam
    (rl-draw-grid! 16 1.0)
    ;; PyTorch-generated 3D heightmap terrain centered at origin
    (terrain-model 'draw '(-7.0 0.0 -7.0) 1.0 'white)
    ;; Spinning 3D torus knot textured with live PyTorch plasma tensor
    (knot-model 'draw-ex '(0.0 3.2 0.0) '(0.4 1.0 0.2) (* t 42.0) '(1.2 1.2 1.2) 'white)
    (knot-model 'draw-wires '(0.0 3.2 0.0) '(0.4 1.0 0.2) (* t 42.0) '(1.21 1.21 1.21) "#ffffff44")
    ;; Orbiting clickable orbs
    (for-each
      (lambda (orb)
        (let* ((a (list-ref orb 0))
               (r (list-ref orb 1))
               (y (list-ref orb 2))
               (col (list-ref orb 4))
               (ox (* r (cos a)))
               (oz (* r (sin a))))
          (rl-draw-line-3d! (list ox 0.2 oz) (list ox y oz) "#94a3b855")
          (rl-draw-sphere! (list ox y oz) 0.52 col)
          (rl-draw-sphere-wires! (list ox y oz) 0.56 8 10 'white)))
      *orbs*)))

(define (step-demo! dt)
  ;; Keyboard & mouse orbit controls
  (when (or (rl-key-down? 'left) (rl-key-down? 'a))  (setq *yaw* (+ *yaw* (* 1.6 dt))))
  (when (or (rl-key-down? 'right) (rl-key-down? 'd)) (setq *yaw* (- *yaw* (* 1.6 dt))))
  (when (or (rl-key-down? 'up) (rl-key-down? 'w))    (setq *pitch* (min 1.35 (+ *pitch* (* 1.1 dt)))))
  (when (or (rl-key-down? 'down) (rl-key-down? 's))  (setq *pitch* (max 0.12 (- *pitch* (* 1.1 dt)))))
  (when (rl-key-down? 'q) (setq *dist* (max 5.5 (- *dist* (* 7.0 dt)))))
  (when (rl-key-down? 'e) (setq *dist* (min 24.0 (+ *dist* (* 7.0 dt)))))
  (let ((wheel (rl-mouse-wheel)))
    (when (not (= wheel 0.0))
      (setq *dist* (max 5.5 (min 24.0 (- *dist* (* wheel 1.2)))))))
  (when (rl-mouse-down? 'left)
    (let ((md (rl-mouse-delta)))
      (setq *yaw*   (+ *yaw*   (* (car md) 0.006))
            *pitch* (max 0.12 (min 1.35 (+ *pitch* (* (cadr md) 0.006)))))))

  (when (rl-key-pressed? 'space) (setq *paused* (not *paused*)))
  (when (rl-key-pressed? 'g)     (setq *shader-on* (not *shader-on*)))
  (when (rl-key-pressed? 'p)     (rl-take-screenshot! "/tmp/raylib_demo_shot.png"))

  (cam3d 'orbit! *dist* *yaw* *pitch*)

  (when (not *paused*)
    (setq *sim-t* (+ *sim-t* dt))
    (setq *yaw* (+ *yaw* (* 0.18 dt)))
    ;; Stream fresh PyTorch plasma Tensor straight to GPU Texture2D!
    (plasma-tex 'update-tensor! (compute-plasma-tensor *sim-t*))
    ;; Advance orbiting orbs + bounce physics
    (setq *orbs*
          (map (lambda (orb)
                 (let* ((a   (+ (list-ref orb 0) (* 0.75 dt)))
                        (r   (list-ref orb 1))
                        (y   (list-ref orb 2))
                        (vy  (list-ref orb 3))
                        (col (list-ref orb 4))
                        (base-y (+ 2.3 (* 0.45 (sin (+ (* *sim-t* 2.2) a)))))
                        (ny  (+ y (* vy dt)))
                        (nvy (- vy (* 12.0 dt))))
                   (if (<= ny base-y)
                       (list a r base-y 0.0 col)
                       (list a r ny nvy col))))
               *orbs*)))

  ;; 3D Mouse ray-picking on orbs
  (when (rl-mouse-pressed? 'left)
    (let* ((ray (cam3d 'mouse-ray))
           (orig (car ray)) (dir (cadr ray)))
      (setq *orbs*
            (map (lambda (orb)
                   (let* ((a (list-ref orb 0)) (r (list-ref orb 1)) (y (list-ref orb 2))
                          (pos (list (* r (cos a)) y (* r (sin a))))
                          (hit (rl-ray-hit-sphere orig dir pos 0.65)))
                     (if (car hit)
                         (begin
                           (setq *pings* (+ *pings* 1))
                           (when chime-snd (chime-snd 'play!))
                           (list a r (+ y 0.2) 7.5 (list-ref orb 4)))
                         orb)))
                 *orbs*))))

  ;; 1) Render overhead Vision FBO & read back as a live PyTorch Tensor!
  (rl-with-texture vision-fbo
    (rl-clear-background! "#070c18")
    (draw-3d-world top-cam *sim-t*))
  (let* ((obs ((vision-fbo '->tensor) 'to 'float32))
         (mr  (inexact->exact (round (((obs [:, :, 0]) 'mean) 'item))))
         (mg  (inexact->exact (round (((obs [:, :, 1]) 'mean) 'item))))
         (mb  (inexact->exact (round (((obs [:, :, 2]) 'mean) 'item)))))
    (setq *obs-rgb* (list mr mg mb)))

  ;; 2) Render full 3D scene + HUD into main-fbo
  (rl-with-texture main-fbo
    (rl-clear-background! "#060914")
    ;; Subtle starry sky accent + Jupiter sprite in open upper-left sky
    (when jupiter-tex
      (jupiter-tex 'draw-centered 105 178 96 96 (* *sim-t* 6.0) "#ffffffd8"))
    (draw-3d-world cam3d *sim-t*)

    ;; HUD panels
    (rl-draw-rect-rounded! 12 12 375 94 0.14 8 "#0b1326d0")
    (rl-draw-rect-lines! 12 12 375 94 1.5 "#38bdf8")
    (rl-draw-text! "LiTorch x raylib 5.5" 24 22 20 "#38bdf8")
    (rl-draw-text! "3D Tensor Terrain + Live GPU Plasma + GLSL" 24 48 13 "#cbd5e1")
    (rl-draw-text! (format "FPS: ~a  |  Shader(G): ~a  |  Orbs Pinged: ~a"
                           (rl-fps) (if *shader-on* "ON" "OFF") *pings*)
                   24 72 13 "#facc15")

    ;; Bottom-Left Live PyTorch Plasma Texture preview + spaceship badge
    (rl-draw-rect-rounded! 12 (- WIN-H 132) 124 120 0.10 6 "#0b1326d0")
    (rl-draw-rect-lines! 12 (- WIN-H 132) 124 120 1.2 "#a855f7")
    (rl-draw-text! "Live Tensor" 24 (- WIN-H 125) 12 "#e9d5ff")
    (plasma-tex 'draw-centered 74 (- WIN-H 62) 96 86 0.0 'white)
    (when ship-tex
      (ship-tex 'draw-centered 114 (- WIN-H 112) 26 26 (* *sim-t* 35.0) 'white))

    ;; Top-Right Picture-in-Picture Vision FBO + PyTorch Tensor Telemetry
    (rl-draw-rect-rounded! (- WIN-W 184) 12 172 162 0.10 6 "#0b1326d0")
    (rl-draw-rect-lines! (- WIN-W 184) 12 172 162 1.2 "#4ade80")
    (rl-draw-text! "Vision FBO -> Tensor" (- WIN-W 174) 20 12 "#4ade80")
    (vision-fbo 'draw (- WIN-W 178) 38 160 108)
    (rl-draw-text! (format "RGB mean: ~a,~a,~a"
                           (car *obs-rgb*) (cadr *obs-rgb*) (caddr *obs-rgb*))
                   (- WIN-W 174) 152 12 "#bbf7d0")

    ;; Bottom controls bar
    (rl-draw-rect! 148 (- WIN-H 34) (- WIN-W 160) 24 "#0b1326c8")
    (rl-draw-text! "Drag/WASD: Orbit | Wheel/Q/E: Zoom | Click Orb: Ping+Audio | G: Shader | Space: Pause"
                   158 (- WIN-H 28) 12 "#94a3b8"))

  ;; 3) Present main-fbo to screen (with optional custom GLSL post-processing shader)
  (post-shader 'set-float! loc-time *sim-t*)
  (rl-with-drawing
    (rl-clear-background! 'black)
    (let ((sw (rl-screen-width))
          (sh (rl-screen-height)))
      (if *shader-on*
          (rl-with-shader post-shader
            (main-fbo 'draw 0 0 sw sh))
          (main-fbo 'draw 0 0 sw sh)))))

;; ==================== Run Loop / Smoke Test ====================

(if *smoke?*
    (begin
      (for* (i 0 8) (step-demo! 0.033))
      ;; Save rendered main FBO directly via PyTorch Tensor -> RlImage -> PNG
      (let* ((frame-t (main-fbo '->tensor))
             (out-img (RlImage frame-t)))
        (out-img 'save! "/tmp/raylib_demo_frame.png")
        (out-img 'unload!)
        (println (format "PASS: raylib_demo smoke-test | frame=~a | vision-rgb=~a"
                         (frame-t 'shape) *obs-rgb*))))
    (while (not (rl-window-should-close?))
      (step-demo! (max 0.001 (min 0.05 (rl-frame-time))))))

;; Clean shutdown
(post-shader 'unload!)
(main-fbo 'unload!)
(vision-fbo 'unload!)
(knot-model 'unload!)
(terrain-model 'unload!)
(plasma-tex 'unload!)
(terrain-tex 'unload!)
(when jupiter-tex (jupiter-tex 'unload!))
(when ship-tex (ship-tex 'unload!))
(when chime-snd (chime-snd 'unload!))
(when (rl-audio-ready?) (rl-close-audio!))
(rl-close-window!)
