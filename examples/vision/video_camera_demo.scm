;; examples/vision/video_camera_demo.scm — Live V4L2 Camera & FFmpeg PyTorch Vision Studio
;;
;; Streams live frames from a Linux V4L2 camera (`/dev/video0`) OR any FFmpeg video file
;; (`.mp4`, `.mkv`, `.avi`, `.webm`, `rtsp://`) directly into PyTorch Tensors and runs
;; real-time GPU/CPU vision filters inside a Qt 6 GUI:
;;   - Raw RGB
;;   - Sobel Edge Magnitude (`nn-conv2d` in PyTorch!)
;;   - Temporal Motion Detector (`|frame_t - frame_{t-1}|`)
;;   - False-Color Thermal Map
;;   - One-click MP4 Recording of the filtered tensor stream via `VideoWriter`!
;;
;; Run:
;;   ./litorch examples/vision/video_camera_demo.scm                     ; auto-opens first V4L2 camera
;;   ./litorch examples/vision/video_camera_demo.scm /dev/video0         ; open specific V4L2 device
;;   ./litorch examples/vision/video_camera_demo.scm /dev/video1 --width 1280 --height 720 --format MJPG
;;   ./litorch examples/vision/video_camera_demo.scm -d 1                ; shorthand for /dev/video1
;;   ./litorch examples/vision/video_camera_demo.scm /path/to/clip.mp4   ; play video file via FFmpeg
;;   ./litorch examples/vision/video_camera_demo.scm --list              ; list V4L2 devices and exit
;;   QT_QPA_PLATFORM=offscreen ./litorch examples/vision/video_camera_demo.scm --smoke-test

(import "video")

(define *smoke?*     #f)
(define *repl?*      #f)
(define *list-only?* #f)
(define *show-help?* #f)
(define *cli-source* #f)
(define *cli-width*  0)
(define *cli-height* 0)
(define *cli-fps*    30)
(define *cli-format* "auto")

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
  (println "Usage: ./litorch examples/vision/video_camera_demo.scm [SOURCE] [options]")
  (println "  SOURCE                V4L2 device (/dev/video0, /dev/video1, or index 0, 1) or video file/URL")
  (println "  -d, --device SOURCE   Explicitly specify V4L2 device or video file")
  (println "  --width W             Requested width (default: device/file native)")
  (println "  --height H            Requested height (default: device/file native)")
  (println "  --fps FPS             Requested camera FPS (default: 30)")
  (println "  --format FOURCC       Requested V4L2 format (auto, NV12, YUYV, MJPG, RGB24, ...)")
  (println "  -l, --list            List detected V4L2 capture devices and exit")
  (println "  --smoke-test          Run headless smoke test"))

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

;; Convert numeric string like "0" or "1" to integer camera index
(define (normalize-source s)
  (let ((n (and (string? s) (string->number s))))
    (if (and n (integer? n) (>= n 0)) n s)))

;; Generate a clean synthetic animated MP4 for `--smoke-test` (or fallback if no camera)
(define (make-demo-clip path w h n-frames)
  (let* ((vw (VideoWriter path w h 'fps 30.0))
         (xs (tensor-linspace -1.0 1.0 w 'dtype 'float32))
         (ys (tensor-linspace -1.0 1.0 h 'dtype 'float32))
         (xx ((xs.unsqueeze 0) 'expand (list h w)))
         (yy ((ys.unsqueeze 1) 'expand (list h w))))
    (for (t 0 (- n-frames 1))
      (let* ((ang (* 2.0 3.14159265 (/ (* 1.0 t) n-frames)))
             (cx  (* 0.55 (cos ang)))
             (cy  (* 0.45 (sin (* 2.0 ang))))
             (d2  (+ (* (- xx cx) (- xx cx)) (* (- yy cy) (- yy cy))))
             (ball (tensor-exp (* -18.0 d2)))
             (bg-r (* 0.25 (+ 1.0 (tensor-sin (+ (* 4.0 xx) ang)))))
             (bg-g (* 0.25 (+ 1.0 (tensor-cos (+ (* 4.0 yy) (* 1.5 ang))))))
             (bg-b (+ 0.20 (* 0.35 (tensor-sin (+ (* 3.0 (+ xx yy)) ang)))))
             (r    ((+ (* 0.5 bg-r) (* 0.95 ball)) 'clamp 0.0 1.0))
             (g    ((+ (* 0.5 bg-g) (* 0.72 ball)) 'clamp 0.0 1.0))
             (b    ((+ (* 0.6 bg-b) (* 0.25 ball)) 'clamp 0.0 1.0)))
        (vw.write! (tensor-stack (list r g b) 0))))
    (vw.close!)
    path))

;; ==================== Real-Time PyTorch Vision Filters ====================
;; Input: frame [3, H, W] float32 in [0, 1] -> Output: [H, W, 3] uint8 RGB

(define *sobel-kx*
  (tensor '(((( -1.0  0.0  1.0)
              ( -2.0  0.0  2.0)
              ( -1.0  0.0  1.0)))) 'dtype 'float32))

(define *sobel-ky*
  (tensor '(((( -1.0 -2.0 -1.0)
              (  0.0  0.0  0.0)
              (  1.0  2.0  1.0)))) 'dtype 'float32))

(define *prev-frame* #f)

(define (rgb->luma chw)
  (+ (* 0.299 (chw.select 0 0))
     (* 0.587 (chw.select 0 1))
     (* 0.114 (chw.select 0 2))))

(define (chw->hwc-u8 chw)
  (((((chw.clamp 0.0 1.0) 'mul 255.0) 'to 'uint8) 'permute '(1 2 0)) 'contiguous))

(define (apply-vision-filter chw mode)
  (let ((out-chw
          (case mode
            ((0) chw)  ; Raw RGB
            ((1)       ; PyTorch Sobel Edge Detector (neon cyan/gold edges)
             (let* ((lum (((rgb->luma chw) 'unsqueeze 0) 'unsqueeze 0)) ; [1,1,H,W]
                    (gx  (nn-conv2d lum *sobel-kx* '() '(1 1) '(1 1)))
                    (gy  (nn-conv2d lum *sobel-ky* '() '(1 1) '(1 1)))
                    (mag ((tensor-sqrt (+ (* gx gx) (* gy gy) 1e-6)) 'squeeze 0)) ; [1,H,W]
                    (m   ((* mag 1.4) 'clamp 0.0 1.0)))
               (tensor-cat (list (* m 0.25) (* m 0.92) (* m 1.0)) 0)))
            ((2)       ; Temporal Motion Detector
             (let* ((diff (if (and *prev-frame* (equal? *prev-frame*.shape chw.shape))
                              ((* (tensor-abs (- chw *prev-frame*)) 4.5) 'clamp 0.0 1.0)
                              (tensor-zeros-like chw))))
               diff))
            (else      ; False-Color Thermal Map
             (let* ((l (rgb->luma chw))
                    (r ((- (* 2.5 l) 0.6) 'clamp 0.0 1.0))
                    (g ((- 1.0 (* 2.2 (tensor-abs (- l 0.55)))) 'clamp 0.0 1.0))
                    (b ((- 1.0 (* 2.0 l)) 'clamp 0.0 1.0)))
               (tensor-stack (list r g b) 0))))))
    (setq *prev-frame* chw)
    (chw->hwc-u8 out-chw)))

;; ==================== Open Video Source (V4L2 Camera or FFmpeg File) ====================

(define *source* #f)
(define *source-label* "")
(define *filter-mode* 0)
(define *recorder* #f)
(define *frames-shown* 0)

(define (format-source-label src raw-name)
  (if (is-a? src Camera)
      (format "~a: ~a (~a ~ax~a ~a)"
              (if (eq? (video-backend) 'avfoundation) "AVFoundation" "V4L2")
              (dict-ref (src.info) 'device) (dict-ref (src.info) 'card)
              (src.width) (src.height) (src.pixel-format))
      (format "FFmpeg: ~a (~ax~a ~a)"
              raw-name (src.width) (src.height) (dict-ref (src.info) 'codec))))

(define (open-source!)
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
     (let ((p (make-demo-clip "/tmp/litorch_video_demo_input.mp4" 320 240 24)))
       (setq *source* (VideoReader p)
             *source-label* (format-source-label *source* p))))
    (else
     (let ((devs (camera-list)))
       (if (not (null? devs))
           (let ((dev (dict-ref (car devs) 'device)))
             (setq *source* (Camera dev 'width *cli-width* 'height *cli-height*
                                    'fps *cli-fps* 'format *cli-format*)
                   *source-label* (format-source-label *source* dev)))
           (let ((p (make-demo-clip "/tmp/litorch_video_demo_input.mp4" 320 240 60)))
             (setq *source* (VideoReader p)
                   *source-label* (format-source-label *source* p))))))))

;; ==================== Interactive Qt 6 Vision Studio ====================

(unless (or *show-help?* *list-only?*)
  (import "gui")
  (open-source!)

  (define disp-w (let ((w (*source* 'width)))  (if (> w 0) w 1280)))
  (define disp-h (let ((h (*source* 'height))) (if (> h 0) h 720)))

  (define win    (Window (format "LiTorch Video & V4L2 Vision Studio — ~a" *source-label*) 820 620))
  (define root   (VBox))
  (define bar    (HBox))
  (define cb-flt (ComboBox "Filter: Raw RGB"
                           "Filter: PyTorch Sobel Edges"
                           "Filter: Motion Detector"
                           "Filter: Thermal Colormap"))
  (define btn-rec (Button "Record MP4"))
  (define lbl-st  (Label *source-label*))
  (define canvas  (Canvas disp-w disp-h))
  (canvas.set-keep-aspect! #t)

  (cb-flt.on-change (lambda (idx text) (setq *filter-mode* idx)))

  (btn-rec.on-click
    (lambda ()
      (if *recorder*
          (let ((n (*recorder* 'close!)))
            (setq *recorder* #f)
            (btn-rec.set-text! "Record MP4")
            (println (format "[Video] Saved /tmp/litorch_recorded.mp4 (~a frames)" n)))
          (begin
            (setq *recorder* (VideoWriter "/tmp/litorch_recorded.mp4"
                                          (*source* 'width) (*source* 'height) 'fps 30.0))
            (btn-rec.set-text! "Stop Recording")))))

  (bar.add cb-flt)
  (bar.add btn-rec)
  (root.add bar)
  (root.add canvas 1)
  (root.add lbl-st)
  (win.set-layout! root)

  (define (step-frame!)
    (let ((chw (if (is-a? *source* Camera)
                   (*source* 'grab 'layout 'chw 'dtype 'float32
                             'wait-new? *smoke?*
                             'timeout-ms (if *smoke?* 2000 50))
                   (let ((f (*source* 'read 'layout 'chw 'dtype 'float32)))
                     (if f f
                         (begin
                           (*source* 'seek! 0.0)
                           (*source* 'read 'layout 'chw 'dtype 'float32)))))))
      (when chw
        (let ((out (apply-vision-filter chw *filter-mode*)))
          (setq *frames-shown* (+ *frames-shown* 1))
          (canvas.set-tensor! out #f)
          (when *recorder*
            (*recorder* 'write! out))
          (lbl-st.set-text!
            (format "~a | frame #~a | tensor ~a" *source-label* *frames-shown* out.shape))))))

  (if *smoke?*
      (begin
        (for (mode 0 3)
          (setq *filter-mode* mode)
          (step-frame!)
          (step-frame!)
          (let ((png (format "/tmp/video_filter_~a.png" mode)))
            (canvas.save! png)
            (println (format "Saved filter #~a preview -> ~a (~a)" mode png (lbl-st.text)))))
        (*source* 'close!)
        (println "PASS: video_camera_demo smoke-test"))
      (begin
        (define timer (Timer))
        (timer.on-timeout step-frame!)
        (win.show)
        (timer.start! 33)
        (unless *repl?*
          ((Application) 'run)
          (when *recorder* (*recorder* 'close!))
          (*source* 'close!)))))
