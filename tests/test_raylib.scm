;; tests/test_raylib.scm — Unit & GPU Integration Tests for LiTorch raylib 5.5 Extension

(import "raylib")

(define (assert-true cond msg)
  (when (not cond) (error (string-append "FAIL: " msg))))

(unprotect! 'assert-equal)
(define (assert-equal a b msg)
  (when (not (equal? a b))
    (error (format "FAIL: ~a | expected=~a got=~a" msg b a))))

(println "=== Running test_raylib.scm ===")
(rl-set-trace-log-level! 'error)

;; ==================== 1. CPU Images & PyTorch Tensor Interop (Headless) ====================

(let* ((img (RlImage 'checked 64 48 8 8 'red 'blue)))
  (assert-equal (img 'size) '(64 48) "RlImage checked size")
  (let ((t (img '->tensor)))
    (assert-equal (t 'shape) '(48 64 4) "RlImage ->tensor shape [H, W, 4]")
    ;; Top-left pixel (0,0) should be red (230, 41, 55, 255)
    (assert-true (> ((t [0, 0, 0]) 'item) 180) "checked top-left R > 180")
    (assert-equal ((t [0, 0, 3]) 'item) 255 "checked alpha == 255"))
  ;; Resize, crop, flip, PNG export/reload
  (img 'resize! 32 24 #f)
  (assert-equal (img 'size) '(32 24) "RlImage resize!")
  (img 'flip-h!)
  (img 'flip-v!)
  (assert-true (img 'save! "/tmp/litorch_rl_test.png") "RlImage save! PNG")
  (let ((reloaded (RlImage "/tmp/litorch_rl_test.png")))
    (assert-equal (reloaded 'size) '(32 24) "Reloaded PNG size")
    (reloaded 'unload!))
  (img 'unload!))

;; Procedural Perlin, cellular, gradient
(let ((p (RlImage 'perlin 32 32 0 0 3.0))
      (c (RlImage 'cellular 32 32 8))
      (g (RlImage 'gradient 32 16 0 'black 'white)))
  (assert-equal (p 'size) '(32 32) "Perlin noise size")
  (assert-equal (c 'size) '(32 32) "Cellular noise size")
  (assert-equal (g 'size) '(32 16) "Gradient image size")
  (p 'unload!) (c 'unload!) (g 'unload!))

;; Tensor -> RlImage -> Tensor exact roundtrip (HWC float [0,1], 2D grayscale, CHW)
(let* ((src (tensor-zeros '(16 20 3)))
       (img (RlImage (tensor-add src 0.5)))
       (back (img '->tensor)))
  (assert-equal (back 'shape) '(16 20 4) "HWC float Tensor -> RlImage -> Tensor shape")
  (let ((r ((back [4, 5, 0]) 'item)))
    (assert-true (and (>= r 126) (<= r 129)) "0.5 float maps to ~128 uint8"))
  (img 'unload!))

(let* ((chw (tensor-ones '(3 12 18)))
       (img (RlImage chw))
       (back (img '->tensor)))
  (assert-equal (back 'shape) '(12 18 4) "CHW Tensor -> RlImage -> Tensor shape")
  (assert-equal ((back [0, 0, 0]) 'item) 255 "CHW 1.0 maps to 255")
  (img 'unload!))

;; ==================== 2. Colors & 2D/3D Collision Geometry ====================

(let ((c1 (rl-color-alpha 'red 0.5))
      (c2 (rl-color-from-hsv 120.0 1.0 1.0)))
  (assert-equal (length c1) 4 "rl-color-alpha returns 4-list")
  (assert-true (and (>= (list-ref c1 3) 126) (<= (list-ref c1 3) 129)) "alpha 0.5 ~= 127")
  (assert-true (> (list-ref c2 1) 240) "HSV green G > 240"))

(assert-true (rl-collide-recs? '(0 0 10 10) '(5 5 10 10)) "overlapping rects collide")
(assert-true (not (rl-collide-recs? '(0 0 10 10) '(20 20 10 10))) "disjoint rects do not collide")
(assert-true (rl-collide-circles? '(0 0) 5.0 '(8 0) 5.0) "overlapping circles collide")
(assert-true (rl-collide-circle-rec? '(12 5) 4.0 '(0 0 10 10)) "circle-rec collision")
(assert-true (rl-collide-point-rec? '(5 5) '(0 0 10 10)) "point-in-rec collision")
(assert-true (rl-collide-point-circle? '(3 4) '(0 0) 6.0) "point-in-circle collision")

;; 3D Ray collision tests
(let ((hit  (rl-ray-hit-sphere '(0 0 -10) '(0 0 1) '(0 0 0) 2.0))
      (miss (rl-ray-hit-sphere '(0 0 -10) '(0 1 0) '(0 0 0) 2.0))
      (bhit (rl-ray-hit-box    '(0 0 -10) '(0 0 1) '(-1 -1 -1) '(1 1 1))))
  (assert-true (car hit) "ray hits sphere")
  (assert-true (< (abs (- (cadr hit) 8.0)) 0.01) "ray sphere hit distance ~= 8.0")
  (assert-true (not (car miss)) "off-axis ray misses sphere")
  (assert-true (car bhit) "ray hits bounding box")
  (assert-true (< (abs (- (cadr bhit) 9.0)) 0.01) "ray box hit distance ~= 9.0"))

;; ==================== 3. GPU OpenGL Pipeline (Hidden Window) ====================

(let ((has-display? (or (and (getenv "DISPLAY") (> (string-length (getenv "DISPLAY")) 0))
                        (and (getenv "WAYLAND_DISPLAY") (> (string-length (getenv "WAYLAND_DISPLAY")) 0)))))
  (if (not has-display?)
      (println "SKIP: GPU window tests (no DISPLAY/WAYLAND_DISPLAY)")
      (begin
        (rl-set-config-flags! 'hidden 'msaa)
        (assert-true (rl-init-window! 320 240 "LiTorch raylib test") "rl-init-window! ready")
        (assert-true (rl-window-ready?) "rl-window-ready?")

        ;; GPU Texture from Tensor + live update-tensor!
        (let* ((t1 (tensor-zeros '(32 48 4)))
               (tex (RlTexture t1)))
          (assert-equal (tex 'size) '(48 32) "RlTexture from Tensor size")
          (tex 'set-filter! 'bilinear)
          (tex 'update-tensor! (tensor-ones '(32 48 4)))

          ;; Procedural 3D Models (torus + heightmap from 2D PyTorch Tensor)
          (let* ((hm-t (tensor-rand '(16 16)))
                 (terrain (RlModel 'heightmap hm-t '(6.0 1.5 6.0)))
                 (torus   (RlModel 'torus 0.4 1.2 12 24))
                 (cam3d   (RlCamera3D '(5.0 4.0 5.0) '(0.0 0.0 0.0) '(0.0 1.0 0.0) 45.0))
                 (cam2d   (RlCamera2D '(80.0 60.0) '(0.0 0.0) 0.0 1.0))
                 (rt      (RlRenderTexture 160 120))
                 ;; Custom GLSL 330 fragment shader from memory
                 (sh (RlShader 'from-memory #f
                       "#version 330
                        in vec2 fragTexCoord;
                        in vec4 fragColor;
                        uniform sampler2D texture0;
                        uniform float boost;
                        out vec4 finalColor;
                        void main() {
                            vec4 c = texture(texture0, fragTexCoord) * fragColor;
                            finalColor = vec4(clamp(c.rgb * boost, 0.0, 1.0), c.a);
                        }")))
            (let ((loc (sh 'loc "boost")))
              (assert-true (>= loc 0) "GLSL uniform location found")
              (sh 'set-float! loc 1.15))

            ;; Render 3D scene + 2D overlay into offscreen FBO
            (rl-with-texture rt
              (rl-clear-background! "#0b1224")
              (rl-with-mode-3d cam3d
                (rl-draw-grid! 10 1.0)
                (terrain 'draw '(-3.0 0.0 -3.0) 1.0 'sky-blue)
                (torus 'draw-ex '(0.0 1.5 0.0) '(0.0 1.0 0.0) 35.0 '(1.0 1.0 1.0) 'gold))
              (rl-with-mode-2d cam2d
                (rl-draw-circle! 0 0 18 'red))
              (rl-with-shader sh
                (tex 'draw-centered 28 24 24 16 15.0 'white)))

            ;; Read rendered FBO back into a PyTorch Tensor!
            (let ((obs (rt '->tensor)))
              (assert-equal (obs 'shape) '(120 160 4) "RenderTexture ->tensor shape [H, W, 4]")
              ;; Center pixel (60, 80) was painted by the red circle in 2D camera center!
              (let ((cr ((obs [60, 80, 0]) 'item))
                    (cg ((obs [60, 80, 1]) 'item)))
                (assert-true (and (> cr 180) (< cg 80)) "FBO center pixel rendered red circle"))
              ;; Total image mean should be non-trivial
              (let ((m (((obs 'to 'float32) 'mean) 'item)))
                (assert-true (> m 5.0) "FBO rendered non-empty scene")))

            ;; Explicit cleanup before closing GL context
            (sh 'unload!)
            (rt 'unload!)
            (torus 'unload!)
            (terrain 'unload!))
          (tex 'unload!))

        (rl-close-window!)
        (assert-true (not (rl-window-ready?)) "window closed cleanly"))))

(println "PASS: test_raylib.scm")
