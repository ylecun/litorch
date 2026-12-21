;; ============================================================================
;; lib/video.scm — Cross-Platform Live Camera (V4L2 / AVFoundation) & FFmpeg Video I/O
;; ============================================================================
;;
;; Automatically detects the host OS via `(os-platform)` and loads the appropriate
;; machine-dependent native backend:
;;   - Linux : `build/liblitorch_video.so`       (V4L2 live camera + FFmpeg video I/O)
;;   - macOS : `build/liblitorch_video_macos.so` (AVFoundation live camera + FFmpeg video I/O)
;;
;; Grabs live video frames from cameras (`"/dev/video0"` on Linux; index `0` or camera
;; name/ID on macOS) and reads/writes video files & streams (`.mp4`, `.mkv`, `.avi`,
;; `.webm`, `.mov`, `rtsp://`, `http://`) via FFmpeg directly into PyTorch Tensors
;; (`[H, W, 3]` uint8 or `[3, H, W]` float32 in [0, 1], CPU, CUDA, XPU, or MPS).
;;
;; Build extension:
;;   make video
;;
;; Quick start:
;;   (import "video")
;;   (println (video-backend))                               ; 'v4l2 (Linux) or 'avfoundation (macOS)
;;   (println (camera-list))
;;   (define cam (Camera 0))                                 ; works on both Linux & macOS!
;;   (define frame (cam.grab))                               ; [H, W, 3] uint8 Tensor
;;   (define x     (cam.grab 'layout 'chw 'dtype 'float32))  ; [3, H, W] float32 [0,1]
;;   (cam.close!)
;;
;;   (define vr (VideoReader "clip.mp4" 'width 224 'height 224))
;;   (define clip (vr.read-batch 16 'stride 2))              ; [16, 3, 224, 224] float32
;;   (vr.close!)

(define *video-os* (try (os-platform) (catch _ 'linux)))

(define *video-camera-backend*
  (cond ((eq? *video-os* 'macos)   'avfoundation)
        ((eq? *video-os* 'windows) 'ffmpeg)
        ((eq? *video-os* 'linux)   'v4l2)
        (else 'unknown)))

(define (video-backend)
  "Return the active OS video backend symbol (`'v4l2` on Linux, `'avfoundation` on macOS, `'ffmpeg` on Windows)."
  *video-camera-backend*)

(try video-capabilities
     (catch _
       (let* ((so-rel (cond ((eq? *video-os* 'macos)   "build/liblitorch_video_macos.so")
                            ((eq? *video-os* 'windows) "build/litorch_video_win32.dll")
                            ((eq? *video-os* 'linux)   "build/liblitorch_video.so")
                            (else (error "lib/video.scm: unsupported OS platform:" *video-os*))))
              (cand   (or (resolve-load-path so-rel)
                          (and (file-exists? so-rel) so-rel)
                          (and (file-exists? (string-append "../" so-rel)) (string-append "../" so-rel))
                          (if (eq? *video-os* 'windows) so-rel
                              (error (format "lib/video.scm: ~a not found — run `make video`" so-rel))))))
         (ffi-load-extension cand))))

;; ==================== Internal Option Parser & OS Camera Dispatch ====================

(define (%video-parse-opts args defaults)
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs args))
      (when (not (null? xs))
        (when (null? (cdr xs)) (error "video: option missing value:" (car xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

(define (%video-maybe-device t dev)
  (if (and dev t) (t.to dev) t))

(define (%cam-default-dev)
  (if (eq? *video-camera-backend* 'avfoundation) "0" "/dev/video0"))

(define (%cam-normalize-dev arg)
  (cond
    ((eq? *video-camera-backend* 'avfoundation)
     (if (integer? arg) (format "~a" arg) arg))
    (else
     (if (integer? arg) (format "/dev/video~a" arg) arg))))

;; ==================== Live Camera Device Discovery ====================

(define (camera-list)
  "List available live camera devices (`device`, `card`, `driver`, `formats`) using V4L2 (Linux) or AVFoundation (macOS)."
  (if (eq? *video-camera-backend* 'avfoundation)
      (avf-list-devices)
      (v4l2-list-devices)))

(define (camera-formats . rest)
  "Enumerate supported pixel formats, frame sizes, and frame rates for `device` (default \"/dev/video0\" on Linux, \"0\" on macOS)."
  (let ((dev (if (null? rest) (%cam-default-dev) (%cam-normalize-dev (car rest)))))
    (if (eq? *video-camera-backend* 'avfoundation)
        (avf-list-formats dev)
        (v4l2-list-formats dev))))

;; ==================== Cross-Platform Live Camera Class ====================

(define-class Camera ()
  "Low-latency live camera streaming directly into PyTorch Tensors (V4L2 on Linux, AVFoundation on macOS)."
  (fields handle (backend *video-camera-backend*))

  (constructor args
    "Open a live camera:
  (Camera)
  (Camera 0 ['width 640] ['height 480] ['fps 30] ...)
  (Camera \"/dev/video0\" ...)          ; Linux V4L2
  (Camera \"FaceTime HD Camera\" ...)   ; macOS AVFoundation"
    (let* ((has-dev? (and (not (null? args))
                          (or (string? (car args)) (integer? (car args)))))
           (dev      (if has-dev? (%cam-normalize-dev (car args)) (%cam-default-dev)))
           (opts     (if has-dev? (cdr args) args))
           (cfg      (%video-parse-opts opts '((width . 0) (height . 0) (fps . 30)
                                               (format . "auto") (buffers . 4)))))
      (setq backend *video-camera-backend*
            handle  (if (eq? backend 'avfoundation)
                        (avf-open dev
                                  (dict-ref cfg 'width 0)
                                  (dict-ref cfg 'height 0)
                                  (dict-ref cfg 'fps 30))
                        (v4l2-open dev
                                   (dict-ref cfg 'width 0)
                                   (dict-ref cfg 'height 0)
                                   (dict-ref cfg 'fps 30)
                                   (dict-ref cfg 'format "auto")
                                   (dict-ref cfg 'buffers 4))))))

  (method (grab-with-meta . opts)
    "Grab latest camera frame -> `(list frame-tensor timestamp-sec frame-seq)` or `()` on timeout.
Options: `'layout 'hwc|'chw`, `'dtype 'uint8|'float32`, `'wait-new? #t`, `'timeout-ms 2000`, `'device #f`."
    (let* ((cfg (%video-parse-opts opts '((layout . hwc) (dtype . uint8)
                                          (wait-new? . #t) (timeout-ms . 2000) (device . #f))))
           (res (if (eq? backend 'avfoundation)
                    (avf-read handle
                              (dict-ref cfg 'wait-new? #t)
                              (dict-ref cfg 'timeout-ms 2000)
                              (dict-ref cfg 'layout 'hwc)
                              (dict-ref cfg 'dtype 'uint8))
                    (v4l2-read handle
                               (dict-ref cfg 'wait-new? #t)
                               (dict-ref cfg 'timeout-ms 2000)
                               (dict-ref cfg 'layout 'hwc)
                               (dict-ref cfg 'dtype 'uint8)))))
      (if (null? res)
          '()
          (list (%video-maybe-device (car res) (dict-ref cfg 'device #f))
                (cadr res)
                (caddr res)))))

  (method (grab . opts)
    "Grab latest camera frame directly as a PyTorch Tensor (or `#f` on timeout).
Options: `'layout 'hwc|'chw`, `'dtype 'uint8|'float32`, `'wait-new? #t`, `'timeout-ms 2000`, `'device #f`."
    (let ((res (apply self 'grab-with-meta opts)))
      (if (null? res) #f (car res))))

  (method (read . opts)
    "Alias for `(grab ...)` so `Camera` and `VideoReader` share the exact same `.read` interface."
    (apply self 'grab opts))

  (method (info)         "Return dict of camera properties."
    (if (eq? backend 'avfoundation) (avf-info handle) (v4l2-info handle)))
  (method (width)        "Return capture width in pixels."   (dict-ref (self 'info) 'width))
  (method (height)       "Return capture height in pixels."  (dict-ref (self 'info) 'height))
  (method (fps)          "Return capture frame rate."        (dict-ref (self 'info) 'fps))
  (method (pixel-format) "Return negotiated pixel format."   (dict-ref (self 'info) 'pixel-format))
  (method (open?)        "Return #t if camera is open."      (dict-ref (self 'info) 'open?))

  (method (controls) "List supported hardware controls on this camera."
    (if (eq? backend 'avfoundation) (avf-controls handle) (v4l2-controls handle)))
  (method (get-control ctrl) "Read hardware control value by symbol (e.g. `'exposure`, `'gain`) or numeric ID."
    (if (eq? backend 'avfoundation) (avf-get-control handle ctrl) (v4l2-get-control handle ctrl)))
  (method (set-control! ctrl val) "Set hardware control value by symbol or numeric ID."
    (if (eq? backend 'avfoundation) (avf-set-control! handle ctrl val) (v4l2-set-control! handle ctrl val))
    self)

  (method (close!) "Stop streaming and close the camera device."
    (if (eq? backend 'avfoundation) (avf-close! handle) (v4l2-close! handle))
    self))

;; ==================== FFmpeg Video File / Stream Reader ====================

(define-class VideoReader ()
  "FFmpeg video file & network stream reader decoding directly into PyTorch Tensors."
  (fields handle)

  (constructor (path . opts)
    "Open a video file (`.mp4`, `.mkv`, `.avi`, `.webm`, `.mov`, ...) or stream (`rtsp://`, `http://`):
  (VideoReader \"clip.mp4\" ['width 0] ['height 0] ['threads 0])
If `'width` and `'height` are non-zero, frames are resized on the fly via libswscale."
    (let ((cfg (%video-parse-opts opts '((width . 0) (height . 0) (threads . 0)))))
      (setq handle (ffmpeg-open path
                                (dict-ref cfg 'width 0)
                                (dict-ref cfg 'height 0)
                                (dict-ref cfg 'threads 0)))))

  (method (read-with-meta . opts)
    "Decode next frame -> `(list frame-tensor pts-sec frame-idx)` or `()` at EOF.
Options: `'layout 'hwc|'chw`, `'dtype 'uint8|'float32`, `'device #f`."
    (let* ((cfg (%video-parse-opts opts '((layout . hwc) (dtype . uint8) (device . #f))))
           (res (ffmpeg-read handle (dict-ref cfg 'layout 'hwc) (dict-ref cfg 'dtype 'uint8))))
      (if (null? res)
          '()
          (list (%video-maybe-device (car res) (dict-ref cfg 'device #f))
                (cadr res)
                (caddr res)))))

  (method (read . opts)
    "Decode next frame directly as a PyTorch Tensor (or `#f` at EOF).
Options: `'layout 'hwc|'chw`, `'dtype 'uint8|'float32`, `'device #f`."
    (let ((res (apply self 'read-with-meta opts)))
      (if (null? res) #f (car res))))

  (method (read-batch n . opts)
    "Decode up to `n` frames into a single stacked 4D PyTorch Tensor (`[T, 3, H, W]` or `[T, H, W, 3]`), or `#f` at EOF.
Options: `'stride 1`, `'layout 'chw|'hwc`, `'dtype 'float32|'uint8`, `'device #f`."
    (let* ((cfg (%video-parse-opts opts '((stride . 1) (layout . chw) (dtype . float32) (device . #f))))
           (res (ffmpeg-read-batch handle n
                                   (dict-ref cfg 'stride 1)
                                   (dict-ref cfg 'layout 'chw)
                                   (dict-ref cfg 'dtype 'float32))))
      (if (null? res) #f (%video-maybe-device res (dict-ref cfg 'device #f)))))

  (method (seek! time-sec)
    "Seek stream to `time-sec` seconds (keyframe-accurate backward seek)."
    (ffmpeg-seek! handle time-sec)
    self)

  (method (info)        "Return dict of stream metadata."         (ffmpeg-info handle))
  (method (width)       "Return output frame width."              (dict-ref (ffmpeg-info handle) 'width))
  (method (height)      "Return output frame height."             (dict-ref (ffmpeg-info handle) 'height))
  (method (fps)         "Return stream FPS."                      (dict-ref (ffmpeg-info handle) 'fps))
  (method (duration)    "Return stream duration in seconds."      (dict-ref (ffmpeg-info handle) 'duration))
  (method (frame-count) "Return estimated total frame count."     (dict-ref (ffmpeg-info handle) 'frame-count))
  (method (position)    "Return last decoded timestamp (sec)."    (dict-ref (ffmpeg-info handle) 'position))
  (method (open?)       "Return #t if reader is open."            (dict-ref (ffmpeg-info handle) 'open?))

  (method (close!) "Close FFmpeg reader and free buffers."
    (ffmpeg-close! handle)
    self))

;; ==================== FFmpeg Video File Writer ====================

(define-class VideoWriter ()
  "FFmpeg video encoder writing PyTorch Tensor frames directly to `.mp4`, `.mkv`, `.avi`, etc."
  (fields handle)

  (constructor (path width height . opts)
    "Create a VideoWriter:
  (VideoWriter \"out.mp4\" 640 480 ['fps 30.0] ['codec \"auto\"] ['bitrate 4000000])"
    (let ((cfg (%video-parse-opts opts '((fps . 30.0) (codec . "auto") (bitrate . 4000000)))))
      (setq handle (ffmpeg-writer-open path width height
                                       (dict-ref cfg 'fps 30.0)
                                       (dict-ref cfg 'codec "auto")
                                       (dict-ref cfg 'bitrate 4000000)))))

  (method (write! frame)
    "Encode a single `[H, W, 3]` or `[3, H, W]` (`uint8` 0..255 or `float32` 0..1) frame Tensor."
    (ffmpeg-writer-write! handle frame))

  (method (write-batch! frames-4d)
    "Encode every frame of a 4D `[T, H, W, 3]` or `[T, 3, H, W]` Tensor."
    (let ((n (car frames-4d.shape)))
      (for (i 0 (- n 1))
        (ffmpeg-writer-write! handle (frames-4d.select 0 i)))
      n))

  (method (close!)
    "Flush delayed frames, write container trailer, and close file; returns total frames written."
    (ffmpeg-writer-close! handle)))

;; ==================== Unified Helpers & One-Liners ====================

(define (video-open source . opts)
  "Unified video source opener: opens a V4L2 `Camera` if `source` is an integer or starts with \"/dev/video\",
otherwise opens an FFmpeg `VideoReader`."
  (if (or (integer? source)
          (and (string? source)
               (>= (string-length source) 10)
               (string=? (substring source 0 10) "/dev/video")))
      (apply Camera source opts)
      (apply VideoReader source opts)))

(define (video-read-all path . opts)
  "Read an entire video file (or up to `'max-frames`) into a single 4D PyTorch Tensor `[T, 3, H, W]` (or `'hwc`).
Options: `'max-frames 0`, `'stride 1`, `'width 0`, `'height 0`, `'layout 'chw`, `'dtype 'float32`, `'device #f`."
  (let* ((cfg    (%video-parse-opts opts '((max-frames . 0) (stride . 1) (width . 0) (height . 0)
                                           (layout . chw) (dtype . float32) (device . #f))))
         (vr     (VideoReader path 'width (dict-ref cfg 'width 0) 'height (dict-ref cfg 'height 0)))
         (max-f  (dict-ref cfg 'max-frames 0))
         (stride (dict-ref cfg 'stride 1))
         (layout (dict-ref cfg 'layout 'chw))
         (dtype  (dict-ref cfg 'dtype 'float32))
         (dev    (dict-ref cfg 'device #f))
         (frames '()))
    (let loop ((idx 0) (kept 0))
      (let ((f (vr.read 'layout layout 'dtype dtype)))
        (when (and f (or (= max-f 0) (< kept max-f)))
          (if (= (modulo idx stride) 0)
              (begin
                (setq frames (cons f frames))
                (loop (+ idx 1) (+ kept 1)))
              (loop (+ idx 1) kept)))))
    (vr.close!)
    (if (null? frames)
        #f
        (%video-maybe-device (tensor-stack (reverse frames) 0) dev))))

(define (video-write-tensor path frames-4d . opts)
  "Save a 4D PyTorch video Tensor (`[T, H, W, 3]` or `[T, 3, H, W]`) to a video file (`.mp4`, `.mkv`, ...).
Options: `'fps 30.0`, `'codec \"auto\"`, `'bitrate 4000000`."
  (let* ((sh (frames-4d.shape))
         (chw? (and (= (length sh) 4) (= (cadr sh) 3) (not (= (cadddr sh) 3))))
         (h  (if chw? (caddr sh) (cadr sh)))
         (w  (if chw? (cadddr sh) (caddr sh)))
         (vw (apply VideoWriter path w h opts)))
    (vw.write-batch! frames-4d)
    (vw.close!)))
