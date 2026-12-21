;; examples/deep-learning/camera_convnext_demo.scm — Real-Time Live Camera + ConvNeXt-Tiny Classifier
;;
;; Grabs live frames from any Linux V4L2 camera (`/dev/video0`, `/dev/video1`, ...)
;; or FFmpeg video file/stream, runs a pre-trained Hugging Face `ConvNeXt-Tiny`
;; (81.6% ImageNet-1k Top-1, auto-accelerated on Intel Arc XPU or CPU), and renders
;; live Top-5 ImageNet predictions, confidence bars, crop ROI overlay, and latency/FPS
;; in an interactive Qt 6 GUI.
;;
;; Run:
;;   ./litorch examples/deep-learning/camera_convnext_demo.scm                     ; auto-opens camera
;;   ./litorch examples/deep-learning/camera_convnext_demo.scm /dev/video1 --format MJPG --width 1280 --height 720
;;   ./litorch examples/deep-learning/camera_convnext_demo.scm -d 1                ; shorthand for /dev/video1
;;   ./litorch examples/deep-learning/camera_convnext_demo.scm /path/to/video.mp4  ; classify video file
;;   ./litorch examples/deep-learning/camera_convnext_demo.scm --list              ; list V4L2 cameras
;;   QT_QPA_PLATFORM=offscreen ./litorch examples/deep-learning/camera_convnext_demo.scm --smoke-test

(import "video")
(import "nnlib")
(load "lib/nnlib/data_imagenet.scm")

;; ==================== CLI Argument Parsing ====================

(define *smoke?*     #f)
(define *repl?*      #f)
(define *list-only?* #f)
(define *show-help?* #f)
(define *cli-source* #f)
(define *cli-width*  0)
(define *cli-height* 0)
(define *cli-fps*    30)
(define *cli-format* "auto")
(define *cli-device* 'auto)   ; 'auto | 'xpu | 'cpu

(define (parse-cli-args!)
  (let loop ((xs *args*))
    (when (not (null? xs))
      (let ((a (car xs)))
        (cond
          ((string=? a "--smoke-test") (setq *smoke?* #t) (loop (cdr xs)))
          ((string=? a "--repl")       (setq *repl?* #t)  (loop (cdr xs)))
          ((or (string=? a "--list") (string=? a "-l"))
           (setq *list-only?* #t) (loop (cdr xs)))
          ((or (string=? a "--help") (string=? a "-h"))
           (setq *show-help?* #t) (loop (cdr xs)))
          ((string=? a "--cpu") (setq *cli-device* 'cpu) (loop (cdr xs)))
          ((string=? a "--xpu") (setq *cli-device* 'xpu) (loop (cdr xs)))
          ((or (string=? a "--device") (string=? a "-d"))
           (when (null? (cdr xs)) (error "Missing argument after" a))
           (setq *cli-source* (cadr xs)) (loop (cddr xs)))
          ((string=? a "--width")
           (when (null? (cdr xs)) (error "Missing argument after --width"))
           (setq *cli-width* (string->number (cadr xs))) (loop (cddr xs)))
          ((string=? a "--height")
           (when (null? (cdr xs)) (error "Missing argument after --height"))
           (setq *cli-height* (string->number (cadr xs))) (loop (cddr xs)))
          ((string=? a "--fps")
           (when (null? (cdr xs)) (error "Missing argument after --fps"))
           (setq *cli-fps* (string->number (cadr xs))) (loop (cddr xs)))
          ((string=? a "--format")
           (when (null? (cdr xs)) (error "Missing argument after --format"))
           (setq *cli-format* (cadr xs)) (loop (cddr xs)))
          (else
           (unless *cli-source* (setq *cli-source* a))
           (loop (cdr xs))))))))

(parse-cli-args!)

(when *show-help?*
  (println "Usage: ./litorch examples/deep-learning/camera_convnext_demo.scm [SOURCE] [options]")
  (println "  SOURCE                V4L2 device (/dev/video0, /dev/video1, or index 0, 1) or video file/URL")
  (println "  -d, --device SOURCE   Explicitly specify V4L2 device or video file")
  (println "  --width W             Requested capture width (e.g. 1280 or 640)")
  (println "  --height H            Requested capture height (e.g. 720 or 480)")
  (println "  --fps FPS             Requested camera FPS (default: 30)")
  (println "  --format FOURCC       Requested V4L2 format (auto, MJPG, YUYV, NV12, RGB24)")
  (println "  --xpu / --cpu         Force Intel Arc XPU or CPU inference (default: auto XPU if available)")
  (println "  -l, --list            List detected V4L2 capture devices and exit")
  (println "  --smoke-test          Run headless verification test"))

(when *list-only?*
  (let ((devs (camera-list)))
    (if (null? devs)
        (println "No V4L2 streaming capture devices detected.")
        (for-each
          (lambda (d)
            (println (format "~a  ~a  [driver=~a, formats=~a]"
                             (dict-ref d 'device) (dict-ref d 'card)
                             (dict-ref d 'driver) (dict-ref d 'formats))))
          devs))))

;; ==================== Main Demo ====================

(define (normalize-source s)
  (let ((n (and (string? s) (string->number s))))
    (if (and n (integer? n) (>= n 0)) n s)))

(define (short-label s max-len)
  ;; Take first synonym before comma (e.g. "coffee mug, cup" -> "coffee mug") and truncate cleanly
  (let* ((n (string-length s))
         (comma-pos (let loop ((i 0))
                      (cond ((>= i n) n)
                            ((eq? (string-ref s i) #\,) i)
                            (else (loop (+ i 1))))))
         (head (substring s 0 comma-pos)))
    (if (> (string-length head) max-len)
        (string-append (substring head 0 (- max-len 2)) "..")
        head)))

(define (fmt1 x) (/ (round (* x 10.0)) 10.0))

(define (load-class-names-safe)
  (try (load-imagenet-classes)
       (catch _
         (try
           (let* ((cfg-json (hf-download "timm/convnext_tiny.fb_in22k_ft_in1k" "config.json"))
                  (cmd      (format "~a -c \"import json; d=json.load(open('~a')); ns=d.get('label_names') or [d['id2label'][str(i)] for i in range(len(d['id2label']))]; print('\\n'.join(ns))\""
                                    (%imagenet-python-bin) cfg-json))
                  (res      (shell-exec cmd)))
             (if (= (car res) 0)
                 (list->vector (%imagenet-split-lines (cadr res)))
                 (error "no label_names")))
           (catch _
             (println "[Note] ~/Data/imagenet-1k/classes.py not found; using numeric class IDs.")
             #f)))))

(define (class-label-for names idx)
  (if (and names (>= idx 0) (< idx (vector-length names)))
      (vector-ref names idx)
      (format "class_~a" idx)))

;; Build a synthetic MP4 fallback for headless smoke tests (uses a real ImageNet val image if available!)
(define (make-smoke-video path)
  (let ((vw (VideoWriter path 320 240 'fps 15.0)))
    (try
      ;; Prefer a real ImageNet-1k validation image so ConvNeXt predicts a genuine object!
      (let* ((loader (ImageNetLoader 'split 'val 'batch-size 1 'image-size 240 'normalize #f 'max-samples 4))
             (batch  (loader 'take-batch))
             (img    ((car batch) 'select 0 0))           ; [3, 240, 240] float32 [0,1]
             (pad    (nn-interpolate (img.unsqueeze 0) '(240 320) 'bilinear #f))
             (frame  (pad.squeeze 0)))
        (for (i 0 5) (vw.write! frame)))
      (catch _
        ;; Pure synthetic frame fallback if ImageNet dataset isn't present
        (let* ((xs (tensor-linspace -1.0 1.0 320 'dtype 'float32))
               (ys (tensor-linspace -1.0 1.0 240 'dtype 'float32))
               (xx ((xs.unsqueeze 0) 'expand '(240 320)))
               (yy ((ys.unsqueeze 1) 'expand '(240 320)))
               (r  ((* 0.5 (+ 1.0 (tensor-sin (* 4.0 xx)))) 'clamp 0.0 1.0))
               (g  ((* 0.5 (+ 1.0 (tensor-cos (* 4.0 yy)))) 'clamp 0.0 1.0))
               (b  (tensor-full '(240 320) 0.4 'dtype 'float32))
               (f  (tensor-stack (list r g b) 0)))
          (for (i 0 5) (vw.write! f)))))
    (vw.close!)
    path))

(unless (or *show-help?* *list-only?*)
  (import "gui")

  ;; 1. Choose accelerator & load pre-trained ConvNeXt-Tiny from Hugging Face Hub
  (define *dev*
    (cond ((eq? *cli-device* 'cpu) 'cpu)
          ((eq? *cli-device* 'xpu) 'xpu)
          ((torch-xpu-available?)  'xpu)
          (else                    'cpu)))

  (println (format "[ConvNeXt-Tiny] Loading pre-trained weights onto ~a ..." *dev*))
  (define *t0* (time-ms))
  (define *model* (hf-load-pretrained 'convnext-tiny 'device *dev*))
  (*model* 'eval!)
  (define *class-names* (load-class-names-safe))

  ;; Pre-allocate ImageNet normalization constants on target device
  (define *im-mean* ((tensor '(0.485 0.456 0.406) 'dtype 'float32 'device *dev*) 'reshape '(1 3 1 1)))
  (define *im-std*  ((tensor '(0.229 0.224 0.225) 'dtype 'float32 'device *dev*) 'reshape '(1 3 1 1)))

  ;; Warm up JIT / XPU kernels once so live inference is smooth from frame #1
  (no-grad
    (*model* (tensor-zeros '(1 3 224 224) 'dtype 'float32 'device *dev*)))
  (println (format "[ConvNeXt-Tiny] Ready on ~a in ~a ms!" *dev* (- (time-ms) *t0*)))

  ;; 2. Open V4L2 Camera or FFmpeg Video Source
  (define *source* #f)
  (define *source-label* "")

  (define (format-source-label src raw-name)
    (if (is-a? src Camera)
        (format "~a: ~a (~a ~ax~a ~a)"
                (if (eq? (video-backend) 'avfoundation) "AVFoundation" "V4L2")
                (dict-ref (src.info) 'device) (dict-ref (src.info) 'card)
                (src.width) (src.height) (src.pixel-format))
        (format "FFmpeg: ~a (~ax~a ~a)"
                raw-name (src.width) (src.height) (dict-ref (src.info) 'codec))))

  (cond
    (*cli-source*
     (let ((src (normalize-source *cli-source*)))
       (if (or (integer? src)
               (and (string? src) (>= (string-length src) 10)
                    (string=? (substring src 0 10) "/dev/video")))
           (setq *source* (Camera src 'width *cli-width* 'height *cli-height*
                                  'fps *cli-fps* 'format *cli-format*))
           (setq *source* (VideoReader src 'width *cli-width* 'height *cli-height*)))
       (setq *source-label* (format-source-label *source* *cli-source*))))
    (*smoke?*
     (let ((p (make-smoke-video "/tmp/convnext_smoke_input.mp4")))
       (setq *source* (VideoReader p)
             *source-label* (format-source-label *source* p))))
    (else
     (let ((devs (camera-list)))
       (if (not (null? devs))
           (let ((dev (dict-ref (car devs) 'device)))
             (setq *source* (Camera dev 'width *cli-width* 'height *cli-height*
                                    'fps *cli-fps* 'format *cli-format*)
                   *source-label* (format-source-label *source* dev)))
           (let ((p (make-smoke-video "/tmp/convnext_smoke_input.mp4")))
             (setq *source* (VideoReader p)
                   *source-label* (format-source-label *source* p)))))))

  (println (format "[Source] ~a" *source-label*))

  ;; 3. Build Interactive Qt 6 Live Classification Studio
  (define *center-crop?* #t)
  (define *smooth-ema?*  #t)
  (define *mirror?*      #f)
  (define *paused?*      #f)
  (define *ema-probs*    #f)
  (define *ema-ms*       0.0)
  (define *last-tick*    (time-ms))
  (define *ema-fps*      0.0)
  (define *frame-count*  0)
  (define *last-top5*    '())

  (define src-w (let ((w (*source* 'width)))  (if (> w 0) w 1280)))
  (define src-h (let ((h (*source* 'height))) (if (> h 0) h 720)))
  ;; Keep display canvas crisp and responsive (640..960 px wide, exact aspect ratio)
  (define disp-w (max 640 (min 960 src-w)))
  (define disp-h (max 120 (inexact->exact (round (* disp-w (/ (* 1.0 src-h) (max 1 src-w)))))))
  (define bar-w  360)
  (define bar-h  480)

  (define win (Window (format "LiTorch Live ConvNeXt-Tiny (~a) — ~a" *dev* *source-label*) 1160 660))
  (define root (VBox))
  (define topbar (HBox))
  (define body (HBox))

  (define chk-crop   (CheckBox "Center Crop (1:1)"))
  (chk-crop.set-checked! #t)
  (define chk-ema    (CheckBox "Smooth Predictions"))
  (chk-ema.set-checked! #t)
  (define chk-mirror (CheckBox "Mirror"))
  (define btn-pause  (Button "Pause"))
  (define lbl-status (Label (format "ConvNeXt-Tiny (~a) | ~a" *dev* *source-label*)))

  (define cam-canvas (Canvas disp-w disp-h))
  (cam-canvas.set-keep-aspect! #t)
  (define pred-canvas (Canvas bar-w bar-h))
  (pred-canvas.set-fixed-size! bar-w bar-h)

  (chk-crop.on-toggle   (lambda (on?) (setq *center-crop?* on?)))
  (chk-ema.on-toggle    (lambda (on?) (setq *smooth-ema?* on?) (unless on? (setq *ema-probs* #f))))
  (chk-mirror.on-toggle (lambda (on?) (setq *mirror?* on?)))
  (btn-pause.on-click
    (lambda ()
      (setq *paused?* (not *paused?*))
      (btn-pause.set-text! (if *paused?* "Resume" "Pause"))))

  (topbar.add chk-crop)
  (topbar.add chk-ema)
  (topbar.add chk-mirror)
  (topbar.add btn-pause)
  (topbar.add-stretch 1)

  (body.add cam-canvas 1)
  (body.add pred-canvas 0)

  (root.add topbar 0)
  (root.add body 1)
  (root.add lbl-status 0)
  (win.set-layout! root)

  ;; 4. Inference & Rendering Pipeline
  (define (preprocess-chw chw)
    ;; chw: [3, H, W] float32 in [0, 1] on CPU -> [1, 3, 224, 224] normalized on *dev*
    (let* ((sh (chw.shape))
           (h  (cadr sh))
           (w  (caddr sh))
           (cropped
             (if *center-crop?*
                 (let* ((s  (min h w))
                        (y0 (quotient (- h s) 2))
                        (x0 (quotient (- w s) 2)))
                   ((chw.narrow 1 y0 s) 'narrow 2 x0 s))
                 chw))
           (b4  ((cropped.unsqueeze 0) 'to *dev*))
           (rs  (nn-interpolate b4 '(224 224) 'bilinear #f)))
      (/ (- rs *im-mean*) *im-std*)))

  (define (draw-predictions-panel top5 infer-ms fps)
    (pred-canvas.clear "#141622")
    (pred-canvas.draw-text 16 28 "ConvNeXt-Tiny  Top-5" "#f0f4ff" 14)
    (pred-canvas.draw-text 16 50
      (format "Device: ~a  |  ~a ms  |  ~a FPS" *dev* (fmt1 infer-ms) (fmt1 fps))
      "#8fa2c8" 10)
    (pred-canvas.draw-line 14 62 (- bar-w 14) 62 "#2a3048" 1.0)

    (let ((colors '("#2ee59d" "#38bdf8" "#a78bfa" "#fbbf24" "#f472b6"))
          (y0 92)
          (row-h 74))
      (let loop ((xs top5) (rank 0))
        (when (not (null? xs))
          (let* ((item (car xs))
                 (idx  (car item))
                 (prob (cadr item))
                 (pct  (fmt1 (* 100.0 prob)))
                 (name (short-label (class-label-for *class-names* idx) 26))
                 (col  (list-ref colors (min rank 4)))
                 (ry   (+ y0 (* rank row-h)))
                 (bw   (- bar-w 32))
                 (fw   (max 3 (inexact->exact (round (* bw (min 1.0 (max 0.0 prob))))))))
            (pred-canvas.draw-text 16 ry (format "#~a  ~a" (+ rank 1) name)
                                   (if (= rank 0) "#ffffff" "#cfd8ec")
                                   (if (= rank 0) 13 11))
            (pred-canvas.draw-text (- bar-w 72) ry (format "~a%" pct) col 11)
            ;; Bar track + filled confidence bar
            (pred-canvas.draw-rect 16 (+ ry 10) bw 16 "#23283d" "#303854" 1.0)
            (pred-canvas.draw-rect 16 (+ ry 10) fw 16 col #f 0.0)
            (loop (cdr xs) (+ rank 1)))))))

  (define (draw-camera-hud disp-u8 top5 infer-ms fps)
    (cam-canvas.set-tensor! disp-u8 #f)
    ;; Draw subtle 1:1 crop ROI guide brackets when center-crop is enabled
    (when *center-crop?*
      (let* ((s  (min disp-w disp-h))
             (x0 (quotient (- disp-w s) 2))
             (y0 (quotient (- disp-h s) 2))
             (x1 (+ x0 s))
             (y1 (+ y0 s))
             (tk (max 16 (quotient s 10)))
             (cc "#38e8ff"))
        (cam-canvas.draw-line x0 y0 (+ x0 tk) y0 cc 2.0)
        (cam-canvas.draw-line x0 y0 x0 (+ y0 tk) cc 2.0)
        (cam-canvas.draw-line x1 y0 (- x1 tk) y0 cc 2.0)
        (cam-canvas.draw-line x1 y0 x1 (+ y0 tk) cc 2.0)
        (cam-canvas.draw-line x0 y1 (+ x0 tk) y1 cc 2.0)
        (cam-canvas.draw-line x0 y1 x0 (- y1 tk) cc 2.0)
        (cam-canvas.draw-line x1 y1 (- x1 tk) y1 cc 2.0)
        (cam-canvas.draw-line x1 y1 x1 (- y1 tk) cc 2.0)))
    ;; Top-1 HUD banner across bottom of video canvas
    (when (not (null? top5))
      (let* ((best (car top5))
             (lbl  (short-label (class-label-for *class-names* (car best)) 28))
             (pct  (fmt1 (* 100.0 (cadr best))))
             (bh   40)
             (by   (- disp-h bh)))
        (cam-canvas.draw-rect 0 by disp-w bh "#101420" #f 0.0)
        (cam-canvas.draw-text 14 (+ by 26)
          (format "~a  (~a%)" lbl pct) "#2ee59d" 14)
        (when (>= disp-w 520)
          (cam-canvas.draw-text (- disp-w 185) (+ by 25)
            (format "~a ms | ~a FPS" (fmt1 infer-ms) (fmt1 fps)) "#9fb4d8" 11)))))

  (define (step-frame!)
    (unless *paused?*
      (let ((chw (if (is-a? *source* Camera)
                     (*source* 'grab 'layout 'chw 'dtype 'float32
                               'wait-new? *smoke?*
                               'timeout-ms (if *smoke?* 2000 40))
                     (let ((f (*source* 'read 'layout 'chw 'dtype 'float32)))
                       (if f f
                           (begin
                             (*source* 'seek! 0.0)
                             (*source* 'read 'layout 'chw 'dtype 'float32)))))))
        (when chw
          (let* ((chw2 (if *mirror?* (chw.flip '(2)) chw))
                 (t-start (time-ms))
                 (probs
                   (no-grad
                     (let* ((inp    (preprocess-chw chw2))
                            (logits (*model* inp))
                            (p      ((nn-softmax logits 1) 'to 'cpu)))
                       (p.squeeze 0))))
                 (dt-ms   (max 0.1 (- (time-ms) t-start)))
                 (smooth-p
                   (if *smooth-ema?*
                       (let ((np (if *ema-probs*
                                     (+ (* 0.55 *ema-probs*) (* 0.45 probs))
                                     probs)))
                         (setq *ema-probs* np)
                         np)
                       probs))
                 (tk      (tensor-topk smooth-p 5 0 #t))
                 (tk-vals (car tk))
                 (tk-idx  (cadr tk))
                 (top5    (let loop ((k 0) (acc '()))
                            (if (>= k 5)
                                (reverse acc)
                                (loop (+ k 1)
                                      (cons (list ((tk-idx.select 0 k) 'item)
                                                  ((tk-vals.select 0 k) 'item))
                                            acc)))))
                 (now     (time-ms))
                 (inst-fps (/ 1000.0 (max 1.0 (- now *last-tick*))))
                 ;; Resize display tensor if frame dimensions differ from canvas
                 (disp-chw (if (and (= (cadr (chw2.shape)) disp-h) (= (caddr (chw2.shape)) disp-w))
                               chw2
                               ((nn-interpolate (chw2.unsqueeze 0) (list disp-h disp-w) 'bilinear #f) 'squeeze 0)))
                 (disp-u8  (((((disp-chw.clamp 0.0 1.0) 'mul 255.0) 'to 'uint8) 'permute '(1 2 0)) 'contiguous)))
            (setq *last-tick* now
                  *frame-count* (+ *frame-count* 1)
                  *last-top5* top5
                  *ema-ms*  (if (= *frame-count* 1) dt-ms (+ (* 0.8 *ema-ms*) (* 0.2 dt-ms)))
                  *ema-fps* (if (= *frame-count* 1) inst-fps (+ (* 0.85 *ema-fps*) (* 0.15 inst-fps))))
            (draw-camera-hud disp-u8 top5 *ema-ms* *ema-fps*)
            (draw-predictions-panel top5 *ema-ms* *ema-fps*)
            (lbl-status.set-text!
              (format "ConvNeXt-Tiny (~a) | ~a ms | ~a FPS | Top-1: ~a (~a%) | ~a"
                      *dev* (fmt1 *ema-ms*) (fmt1 *ema-fps*)
                      (short-label (class-label-for *class-names* (caar top5)) 28)
                      (fmt1 (* 100.0 (cadar top5)))
                      *source-label*)))))))

  (if *smoke?*
      (begin
        (step-frame!)
        (step-frame!)
        (step-frame!)
        (cam-canvas.save! "/tmp/convnext_live_cam.png")
        (pred-canvas.save! "/tmp/convnext_live_bars.png")
        (println (format "Smoke-test status: ~a" (lbl-status.text)))
        (println "Top-5 predictions:")
        (for-each
          (lambda (p)
            (println (format "  ~a%  ~a"
                             (fmt1 (* 100.0 (cadr p)))
                             (class-label-for *class-names* (car p)))))
          *last-top5*)
        (*source* 'close!)
        (println "PASS: camera_convnext_demo smoke-test"))
      (begin
        (define timer (Timer))
        (timer.on-timeout step-frame!)
        (win.show)
        (timer.start! 15)
        (unless *repl?*
          ((Application) 'run)
          (*source* 'close!)))))
