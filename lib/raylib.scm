;; lib/raylib.scm — Object-Oriented & Functional raylib 5.5 Game Engine Library for LiTorch
;;
;; Provides:
;;   - Full functional `rl-*` bindings to raylib 5.5 (2D/3D rendering, cameras,
;;     sprites/textures, offscreen FBOs, procedural 3D models, GLSL shaders,
;;     keyboard/mouse/gamepad input, 2D/3D collision queries, audio)
;;   - Idiomatic OOP classes: `RlImage`, `RlTexture`, `RlRenderTexture`,
;;     `RlCamera2D`, `RlCamera3D`, `RlModel`, `RlShader`, `RlSound`, `RlMusic`
;;   - Zero-friction PyTorch Tensor bridge:
;;       Tensor <-> RlImage, Tensor -> RlTexture (live GPU streaming),
;;       RlRenderTexture / Screen -> Tensor (RL/JEPA visual observations),
;;       Tensor -> 3D Heightmap Model, Tensor -> RlSound audio playback
;;   - Scoping macros: `rl-with-drawing`, `rl-with-mode-2d`, `rl-with-mode-3d`,
;;     `rl-with-texture`, `rl-with-shader`, `rl-with-blend`
;;
;; Build extension:
;;   ./scripts/setup_raylib.sh    ; installs raylib 5.5 into .opt/raylib & compiles
;;   make raylib                  ; builds build/liblitorch_raylib.so

(try rl-init-window!
     (catch _
       (ffi-load-extension (or (resolve-load-path "build/liblitorch_raylib.so")
                               "build/liblitorch_raylib.so"))))

;; ==================== Scoping Macros ====================

(define-macro (rl-with-drawing . body)
  "Execute body inside a raylib BeginDrawing / EndDrawing frame block."
  `(begin
     (rl-begin-drawing!)
     (try (begin ,@body)
          (catch e (rl-end-drawing!) (error e)))
     (rl-end-drawing!)))

(define-macro (rl-with-mode-2d cam . body)
  "Execute body inside a 2D camera transform (accepts RlCamera2D or raw list)."
  (let ((c (gensym "cam")))
    `(let ((,c ,cam))
       (rl-begin-mode-2d! (if (is-a? ,c RlCamera2D) (,c '->list) ,c))
       (try (begin ,@body)
            (catch e (rl-end-mode-2d!) (error e)))
       (rl-end-mode-2d!))))

(define-macro (rl-with-mode-3d cam . body)
  "Execute body inside a 3D camera transform (accepts RlCamera3D or raw list)."
  (let ((c (gensym "cam")))
    `(let ((,c ,cam))
       (rl-begin-mode-3d! (if (is-a? ,c RlCamera3D) (,c '->list) ,c))
       (try (begin ,@body)
            (catch e (rl-end-mode-3d!) (error e)))
       (rl-end-mode-3d!))))

(define-macro (rl-with-texture rt . body)
  "Render body into an offscreen RlRenderTexture (FBO)."
  (let ((r (gensym "rt")))
    `(let ((,r ,rt))
       (rl-begin-texture-mode! (if (is-a? ,r RlRenderTexture) (field ,r 'handle) ,r))
       (try (begin ,@body)
            (catch e (rl-end-texture-mode!) (error e)))
       (rl-end-texture-mode!))))

(define-macro (rl-with-shader sh . body)
  "Execute body with a custom GLSL RlShader active."
  (let ((s (gensym "sh")))
    `(let ((,s ,sh))
       (rl-begin-shader-mode! (if (is-a? ,s RlShader) (field ,s 'handle) ,s))
       (try (begin ,@body)
            (catch e (rl-end-shader-mode!) (error e)))
       (rl-end-shader-mode!))))

(define-macro (rl-with-blend mode . body)
  "Execute body with a raylib blend mode ('alpha, 'additive, 'multiplied, 'add-colors)."
  `(begin
     (rl-begin-blend-mode! ,mode)
     (try (begin ,@body)
          (catch e (rl-end-blend-mode!) (error e)))
     (rl-end-blend-mode!)))

;; ==================== CPU Image (`RlImage`) ====================

(define-class RlImage ()
  "CPU-side raylib Image supporting procedural generation, transforms, PNG export, and PyTorch Tensor conversion (works headlessly without a window)."
  (fields handle)
  (constructor args
    "Create an RlImage:
  (RlImage \"path.png\")            ; load PNG/JPG/BMP/TGA/GIF
  (RlImage tensor [auto-scale?])    ; convert PyTorch Tensor ([H,W], [H,W,3/4], or [1/3/4,H,W])
  (RlImage w h color)               ; solid color image
  (RlImage 'checked w h cx cy c1 c2); procedural checkerboard
  (RlImage 'perlin w h [ox oy sc])  ; procedural Perlin noise
  (RlImage 'cellular w h tile)      ; procedural Voronoi/cellular noise
  (RlImage 'gradient w h deg c1 c2) ; linear gradient
  (RlImage 'from-handle raw-ptr)    ; wrap existing rlImage pointer"
    (cond
      ((and (= (length args) 2) (eq? (car args) 'from-handle))
       (setq handle (cadr args)))
      ((and (>= (length args) 1) (string? (car args)))
       (setq handle (rl-image-load (car args))))
      ((and (>= (length args) 1) (tensor? (car args)))
       (setq handle (apply rl-tensor->image args)))
      ((and (>= (length args) 1) (eq? (car args) 'checked))
       (setq handle (apply rl-image-gen-checked (cdr args))))
      ((and (>= (length args) 1) (eq? (car args) 'perlin))
       (setq handle (apply rl-image-gen-perlin (cdr args))))
      ((and (>= (length args) 1) (eq? (car args) 'cellular))
       (setq handle (apply rl-image-gen-cellular (cdr args))))
      ((and (>= (length args) 1) (eq? (car args) 'gradient))
       (setq handle (apply rl-image-gen-gradient-linear (cdr args))))
      ((>= (length args) 3)
       (setq handle (rl-image-gen-color (car args) (cadr args) (caddr args))))
      (else
       (error "RlImage: unrecognized constructor arguments" args))))

  (method (size)   "Return (width height)." (rl-image-size handle))
  (method (width)  "Return width in pixels." (car (rl-image-size handle)))
  (method (height) "Return height in pixels." (cadr (rl-image-size handle)))
  (method (copy)   "Return a deep copy of this RlImage." (RlImage 'from-handle (rl-image-copy handle)))
  (method (resize! w h . rest) "Resize image in-place (optional smooth? #t/#f)." (apply rl-image-resize! handle w h rest) self)
  (method (crop! x y w h) "Crop image in-place to rectangle (x y w h)." (rl-image-crop! handle (list x y w h)) self)
  (method (flip-h!) "Flip image horizontally in-place." (rl-image-flip-h! handle) self)
  (method (flip-v!) "Flip image vertically in-place." (rl-image-flip-v! handle) self)
  (method (rotate! deg) "Rotate image in-place by deg degrees." (rl-image-rotate! handle deg) self)
  (method (save! path) "Export image to PNG/BMP/TGA/JPG file." (rl-image-export! handle path))
  (method (->tensor) "Convert to [H, W, 4] uint8 PyTorch Tensor." (rl-image->tensor handle))
  (method (->texture) "Upload CPU image to a GPU RlTexture (requires open window)." (RlTexture 'from-handle (rl-texture-from-image handle)))
  (method (unload!) "Explicitly free CPU image pixels." (rl-image-unload! handle) self))

;; ==================== GPU Texture (`RlTexture`) ====================

(define-class RlTexture ()
  "GPU-resident raylib Texture2D with sprite rendering and live PyTorch Tensor streaming."
  (fields handle)
  (constructor args
    "Create an RlTexture (requires initialized raylib window):
  (RlTexture \"sprite.png\")         ; load image directly to GPU
  (RlTexture rl-image)               ; upload an RlImage
  (RlTexture tensor [auto-scale?])   ; upload a PyTorch Tensor directly to GPU
  (RlTexture 'from-handle raw-ptr)   ; wrap existing rlTexture pointer"
    (cond
      ((and (= (length args) 2) (eq? (car args) 'from-handle))
       (setq handle (cadr args)))
      ((and (>= (length args) 1) (string? (car args)))
       (setq handle (rl-texture-load (car args))))
      ((and (>= (length args) 1) (is-a? (car args) RlImage))
       (setq handle (rl-texture-from-image (field (car args) 'handle))))
      ((and (>= (length args) 1) (tensor? (car args)))
       (setq handle (apply rl-texture-from-tensor args)))
      (else
       (error "RlTexture: expected file path, RlImage, or Tensor"))))

  (method (size)   "Return (width height)." (rl-texture-size handle))
  (method (width)  "Return texture width." (car (rl-texture-size handle)))
  (method (height) "Return texture height." (cadr (rl-texture-size handle)))
  (method (set-filter! mode)
    "Set GPU filter mode: 'point (crisp pixel art), 'bilinear, 'trilinear, or 'anisotropic."
    (rl-texture-set-filter! handle mode) self)
  (method (update-tensor! t . rest)
    "Stream a PyTorch Tensor ([H,W], [H,W,3/4], [C,H,W]) directly into this GPU texture."
    (apply rl-texture-update-tensor! handle t rest) self)
  (method (draw x y . rest)
    "Draw texture at (x, y) with optional [tint]."
    (apply rl-draw-texture! handle x y rest) self)
  (method (draw-ex x y rot scale . rest)
    "Draw texture at (x, y) with rotation (deg), uniform scale, and optional [tint]."
    (apply rl-draw-texture-ex! handle (list x y) rot scale rest) self)
  (method (draw-centered cx cy w h . rest)
    "Draw texture centered at (cx, cy) with size (w, h), optional [rot-deg tint flip-x? flip-y?]."
    (let* ((sz (rl-texture-size handle))
           (tw (car sz)) (th (cadr sz))
           (rot (if (>= (length rest) 1) (list-ref rest 0) 0.0))
           (tint (if (>= (length rest) 2) (list-ref rest 1) 'white))
           (fx? (if (>= (length rest) 3) (list-ref rest 2) #f))
           (fy? (if (>= (length rest) 4) (list-ref rest 3) #f))
           (src (list 0 0 (if fx? (- tw) tw) (if fy? (- th) th)))
           (dst (list cx cy w h))
           (orig (list (* 0.5 w) (* 0.5 h))))
      (rl-draw-texture-pro! handle src dst orig rot tint)
      self))
  (method (draw-pro src dst origin rot . rest)
    "Draw texture region with full src=(x y w h), dst=(x y w h), origin=(ox oy), rot, [tint]."
    (apply rl-draw-texture-pro! handle src dst origin rot rest) self)
  (method (unload!) "Explicitly unload GPU texture." (rl-texture-unload! handle) self))

;; ==================== Offscreen Framebuffer (`RlRenderTexture`) ====================

(define-class RlRenderTexture ()
  "Offscreen GPU RenderTexture2D (FBO) for post-processing and zero-friction RL/JEPA Tensor observations."
  (fields handle)
  (constructor (w h)
    "Allocate a (w x h) offscreen GPU framebuffer."
    (setq handle (rl-render-texture-new w h)))
  (method (size) "Return (width height)." (rl-render-texture-size handle))
  (method (begin!) "Redirect drawing calls into this framebuffer." (rl-begin-texture-mode! handle) self)
  (method (end!) "Restore default framebuffer target." (rl-end-texture-mode!) self)
  (method (draw x y . rest) "Draw this FBO texture upright onto screen at (x, y) [w h tint]."
    (apply rl-draw-render-texture! handle x y rest) self)
  (method (->tensor) "Read rendered GPU framebuffer upright into a [H, W, 4] uint8 PyTorch Tensor."
    (rl-render-texture->tensor handle))
  (method (unload!) "Explicitly unload FBO." (rl-render-texture-unload! handle) self))

;; ==================== 2D & 3D Cameras ====================

(define-class RlCamera2D ()
  "2D camera with pan (target), screen offset, rotation (deg), and zoom."
  (fields (offset '(0.0 0.0)) (target '(0.0 0.0)) (rotation 0.0) (zoom 1.0))
  (constructor args
    "Create an RlCamera2D with optional [offset target rotation zoom]."
    (when (>= (length args) 1) (setq offset (list-ref args 0)))
    (when (>= (length args) 2) (setq target (list-ref args 1)))
    (when (>= (length args) 3) (setq rotation (list-ref args 2)))
    (when (>= (length args) 4) (setq zoom (list-ref args 3))))
  (method (->list) (list offset target rotation zoom))
  (method (set-offset! x y) (setq offset (list x y)) self)
  (method (set-target! x y) (setq target (list x y)) self)
  (method (set-rotation! deg) (setq rotation deg) self)
  (method (set-zoom! z) (setq zoom z) self)
  (method (begin!) (rl-begin-mode-2d! (self '->list)) self)
  (method (end!) (rl-end-mode-2d!) self)
  (method (screen->world pt) (rl-screen->world-2d pt (self '->list)))
  (method (world->screen pt) (rl-world->screen-2d pt (self '->list))))

(define-class RlCamera3D ()
  "3D perspective or orthographic camera with spherical orbit helper and ray picking."
  (fields (pos '(8.0 6.0 8.0)) (target '(0.0 0.0 0.0)) (up '(0.0 1.0 0.0))
          (fovy 45.0) (projection 'perspective))
  (constructor args
    "Create an RlCamera3D with optional [pos target up fovy projection]."
    (when (>= (length args) 1) (setq pos (list-ref args 0)))
    (when (>= (length args) 2) (setq target (list-ref args 1)))
    (when (>= (length args) 3) (setq up (list-ref args 2)))
    (when (>= (length args) 4) (setq fovy (list-ref args 3)))
    (when (>= (length args) 5) (setq projection (list-ref args 4))))
  (method (->list) (list pos target up fovy projection))
  (method (set-pos! x y z) (setq pos (list x y z)) self)
  (method (set-target! x y z) (setq target (list x y z)) self)
  (method (set-up! x y z) (setq up (list x y z)) self)
  (method (set-fovy! f) (setq fovy f) self)
  (method (orbit! radius yaw-rad pitch-rad)
    "Position camera on a sphere of `radius` around `target` at (yaw-rad, pitch-rad)."
    (let* ((cp (cos pitch-rad))
           (tx (car target)) (ty (cadr target)) (tz (caddr target)))
      (setq pos (list (+ tx (* radius cp (cos yaw-rad)))
                      (+ ty (* radius (sin pitch-rad)))
                      (+ tz (* radius cp (sin yaw-rad)))))
      self))
  (method (begin!) (rl-begin-mode-3d! (self '->list)) self)
  (method (end!) (rl-end-mode-3d!) self)
  (method (world->screen pt) (rl-world->screen-3d pt (self '->list)))
  (method (mouse-ray . rest)
    "Cast a 3D picking ray from screen pos (default current mouse pos), returning ((ox oy oz) (dx dy dz))."
    (let ((pt (if (null? rest) (rl-mouse-pos) (car rest))))
      (rl-mouse-ray pt (self '->list)))))

;; ==================== 3D Models & GLSL Shaders ====================

(define-class RlModel ()
  "3D raylib Model loaded from glTF/OBJ or generated procedurally (cube, sphere, torus, knot, Tensor heightmap)."
  (fields handle)
  (constructor args
    "Create an RlModel:
  (RlModel \"mesh.glb\")                  ; load glTF / OBJ / IQM / M3D
  (RlModel 'cube w h l)                   ; procedural box
  (RlModel 'sphere r [rings slices])      ; procedural sphere
  (RlModel 'cylinder r h [slices])        ; procedural cylinder
  (RlModel 'torus r size [rseg sides])    ; procedural torus
  (RlModel 'knot r size [rseg sides])     ; procedural trefoil knot
  (RlModel 'plane w l [rx rz])            ; procedural subdivided plane
  (RlModel 'heightmap tensor-or-img size) ; 3D terrain from 2D Tensor or RlImage!"
    (cond
      ((and (= (length args) 2) (eq? (car args) 'from-handle))
       (setq handle (cadr args)))
      ((and (>= (length args) 1) (string? (car args)))
       (setq handle (rl-model-load (car args))))
      ((eq? (car args) 'cube)
       (setq handle (apply rl-model-gen-cube (cdr args))))
      ((eq? (car args) 'sphere)
       (setq handle (apply rl-model-gen-sphere (cdr args))))
      ((eq? (car args) 'cylinder)
       (setq handle (apply rl-model-gen-cylinder (cdr args))))
      ((eq? (car args) 'torus)
       (setq handle (apply rl-model-gen-torus (cdr args))))
      ((eq? (car args) 'knot)
       (setq handle (apply rl-model-gen-knot (cdr args))))
      ((eq? (car args) 'plane)
       (setq handle (apply rl-model-gen-plane (cdr args))))
      ((eq? (car args) 'heightmap)
       (let ((src (cadr args)) (sz (caddr args)))
         (setq handle (rl-model-gen-heightmap
                        (if (is-a? src RlImage) (field src 'handle) src)
                        sz))))
      (else
       (error "RlModel: unrecognized constructor arguments" args))))

  (method (set-texture! tex . rest)
    "Bind an RlTexture as the diffuse texture on material index (default 0)."
    (let ((th (if (is-a? tex RlTexture) (field tex 'handle) tex)))
      (apply rl-model-set-texture! handle th rest) self))
  (method (draw pos . rest)
    "Draw model at pos=(x y z) with optional [scale tint]."
    (apply rl-draw-model! handle pos rest) self)
  (method (draw-ex pos axis angle scale . rest)
    "Draw model with full transform: pos, rot-axis, angle-deg, scale=(sx sy sz), [tint]."
    (apply rl-draw-model-ex! handle pos axis angle scale rest) self)
  (method (draw-wires pos axis angle scale . rest)
    "Draw wireframe overlay with full transform."
    (apply rl-draw-model-wires-ex! handle pos axis angle scale rest) self)
  (method (unload!) "Explicitly unload 3D model." (rl-model-unload! handle) self))

(define-class RlShader ()
  "Custom GLSL vertex/fragment shader for 2D/3D effects and post-processing."
  (fields handle)
  (constructor args
    "Create an RlShader:
  (RlShader 'from-files vs-path-or-#f fs-path-or-#f)
  (RlShader 'from-memory vs-code-or-#f fs-code-or-#f)"
    (cond
      ((eq? (car args) 'from-files)
       (setq handle (rl-shader-load (cadr args) (caddr args))))
      ((eq? (car args) 'from-memory)
       (setq handle (rl-shader-from-memory (cadr args) (caddr args))))
      (else
       (error "RlShader: expected 'from-files or 'from-memory"))))
  (method (loc name) "Look up GLSL uniform location by name." (rl-shader-loc handle name))
  (method (set-float! loc v) (rl-shader-set-float! handle loc v) self)
  (method (set-vec2! loc v)  (rl-shader-set-vec2! handle loc v) self)
  (method (set-vec3! loc v)  (rl-shader-set-vec3! handle loc v) self)
  (method (set-vec4! loc v)  (rl-shader-set-vec4! handle loc v) self)
  (method (begin!) (rl-begin-shader-mode! handle) self)
  (method (end!) (rl-end-shader-mode!) self)
  (method (unload!) (rl-shader-unload! handle) self))

;; ==================== Audio (`RlSound`, `RlMusic`) ====================

(define-class RlSound ()
  "In-memory raylib Sound effect loaded from WAV/OGG/MP3 or synthesized directly from a PyTorch Tensor."
  (fields handle)
  (constructor args
    "Create an RlSound (requires rl-init-audio!):
  (RlSound \"boom.wav\")
  (RlSound tensor [sample-rate]) ; mono [N] or stereo [N,2] float tensor in [-1, 1]"
    (cond
      ((string? (car args)) (setq handle (rl-sound-load (car args))))
      ((tensor? (car args)) (setq handle (apply rl-sound-from-tensor args)))
      (else (error "RlSound: expected path string or audio Tensor"))))
  (method (play!)  (rl-sound-play! handle) self)
  (method (stop!)  (rl-sound-stop! handle) self)
  (method (playing?) (rl-sound-playing? handle))
  (method (set-volume! v) (rl-sound-set-volume! handle v) self)
  (method (set-pitch! p)  (rl-sound-set-pitch! handle p) self)
  (method (unload!) (rl-sound-unload! handle) self))

(define-class RlMusic ()
  "Streaming raylib Music track (call `'update!` each frame)."
  (fields handle)
  (constructor (path) (setq handle (rl-music-load path)))
  (method (play!) (rl-music-play! handle) self)
  (method (stop!) (rl-music-stop! handle) self)
  (method (update!) (rl-music-update! handle) self)
  (method (set-volume! v) (rl-music-set-volume! handle v) self)
  (method (unload!) (rl-music-unload! handle) self))
