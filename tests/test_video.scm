;; tests/test_video.scm — Automated test suite for LiTorch V4L2 Camera & FFmpeg Video I/O

(import "video")

(define (assert-true cond msg)
  (unless cond
    (error (string-append "ASSERT FAILED: " msg))))

(unprotect! 'assert-near)
(define (assert-near a b tol msg)
  (unless (<= (abs (- a b)) tol)
    (error (format "ASSERT-NEAR FAILED (~a): got ~a, expected ~a (tol ~a)" msg a b tol))))

(println "=== Running test_video.scm ===")
(define caps (video-capabilities))
(println "Video capabilities:" caps)
(cond ((eq? (os-platform) 'macos)
       (assert-true (dict-ref caps 'avfoundation) "AVFoundation enabled on macOS"))
      ((eq? (os-platform) 'linux)
       (assert-true (dict-ref caps 'v4l2) "V4L2 enabled on Linux")))
(when (dict-ref caps 'ffmpeg)
  (println "FFmpeg version:" (ffmpeg-version)))

;; 1. Test V4L2 Pixel Format Decoders Deterministically (NV12, YU12, YUYV, UYVY, RGB24, BGR24, GREY)
;; Construct a pure white (Y=235, U=128, V=128 -> R=G=B=255) 4x4 NV12 buffer: 16 Y bytes + 8 UV bytes
(let* ((y-bytes  (tensor-full '(16) 235 'dtype 'uint8))
       (uv-bytes (tensor-full '(8)  128 'dtype 'uint8))
       (nv12     (tensor-cat (list y-bytes uv-bytes) 0))
       (rgb-hwc  (v4l2-decode-buffer nv12 4 4 "NV12" 'hwc 'uint8))
       (rgb-chw  (v4l2-decode-buffer nv12 4 4 "NV12" 'chw 'float32)))
  (assert-true (equal? rgb-hwc.shape '(4 4 3)) "NV12 HWC shape is (4 4 3)")
  (assert-true (equal? rgb-chw.shape '(3 4 4)) "NV12 CHW shape is (3 4 4)")
  (assert-true (>= (((rgb-hwc.to 'float32) 'mean) 'item) 250.0) "NV12 white decodes to ~255")
  (assert-near ((rgb-chw.mean) 'item) 1.0 0.02 "NV12 float32 white decodes to ~1.0"))

;; Pure gray (Y=126, U=128, V=128) YUYV and UYVY 4x2 (16 bytes)
(let* ((yuyv (tensor '(126 128 126 128  126 128 126 128  126 128 126 128  126 128 126 128) 'dtype 'uint8))
       (uyvy (tensor '(128 126 128 126  128 126 128 126  128 126 128 126  128 126 128 126) 'dtype 'uint8))
       (r1   (v4l2-decode-buffer yuyv 4 2 "YUYV" 'hwc 'uint8))
       (r2   (v4l2-decode-buffer uyvy 4 2 "UYVY" 'hwc 'uint8)))
  (assert-true (equal? r1.shape '(2 4 3)) "YUYV shape (2 4 3)")
  (assert-true (equal? r2.shape '(2 4 3)) "UYVY shape (2 4 3)")
  (assert-near (((r1.to 'float32) 'mean) 'item) 128.0 4.0 "YUYV neutral gray ~128")
  (assert-near (((r2.to 'float32) 'mean) 'item) 128.0 4.0 "UYVY neutral gray ~128"))

;; BGR24 -> RGB24 channel swap & GREY -> 3-channel RGB
(let* ((bgr (tensor '(10 20 200  10 20 200  10 20 200  10 20 200) 'dtype 'uint8))
       (rgb (v4l2-decode-buffer bgr 2 2 "BGR24" 'hwc 'uint8))
       (gry (tensor '(77 77 77 77) 'dtype 'uint8))
       (gr3 (v4l2-decode-buffer gry 2 2 "GREY" 'hwc 'uint8)))
  (assert-true (= ((((rgb.select 0 0) 'select 0 0) 'select 0 0) 'item) 200) "BGR24 B->R swap")
  (assert-true (= ((((rgb.select 0 0) 'select 0 0) 'select 0 2) 'item) 10)  "BGR24 R->B swap")
  (assert-true (= ((((gr3.select 0 0) 'select 0 0) 'select 0 1) 'item) 77)  "GREY replicated to RGB"))

;; 2. V4L2 Device Discovery (and optional live frame test if camera is active & unlocked)
(define devs (camera-list))
(println (format "Detected ~a V4L2 capture device(s): ~a" (length devs) devs))
(assert-true (list? devs) "camera-list returns a list")
(when (not (null? devs))
  (let* ((dev0 (dict-ref (car devs) 'device))
         (fmts (camera-formats dev0)))
    (assert-true (not (null? fmts)) "camera-formats returns non-empty list")
    (println (format "Formats on ~a: ~a" dev0 fmts))))

;; 3. FFmpeg VideoWriter -> MP4 -> VideoReader End-to-End Round-Trip
(if (not (dict-ref caps 'ffmpeg))
    (println "  [SKIP] FFmpeg SDK not compiled into video extension — skipping MP4 round-trip tests")
    (begin
      (define test-mp4 "/tmp/test_litorch_video.mp4")
      (define W 160)
      (define H 120)
      (define N 30)

      ;; Synthesize 30 frames: 0..9 red, 10..19 green, 20..29 blue (as float32 [3, H, W] in [0, 1])
      (define vw (VideoWriter test-mp4 W H 'fps 30.0))
      (for (i 0 (- N 1))
        (let ((ch (cond ((< i 10) 0) ((< i 20) 1) (else 2))))
          (let ((r (if (= ch 0) (tensor-full (list 1 H W) 0.90 'dtype 'float32) (tensor-full (list 1 H W) 0.05 'dtype 'float32)))
                (g (if (= ch 1) (tensor-full (list 1 H W) 0.90 'dtype 'float32) (tensor-full (list 1 H W) 0.05 'dtype 'float32)))
                (b (if (= ch 2) (tensor-full (list 1 H W) 0.90 'dtype 'float32) (tensor-full (list 1 H W) 0.05 'dtype 'float32))))
            (vw.write! (tensor-cat (list r g b) 0)))))
      (define n-written (vw.close!))
      (assert-true (= n-written N) "VideoWriter encoded all 30 frames")

      ;; Open back via VideoReader & inspect metadata
      (define vr (VideoReader test-mp4))
      (define info (vr.info))
      (println "FFmpeg VideoReader info:" info)
      (assert-true (= (vr.width) W) "reader width == 160")
      (assert-true (= (vr.height) H) "reader height == 120")
      (assert-near (vr.fps) 30.0 0.5 "reader fps == 30")
      (assert-true (vr.open?) "reader is open")

      ;; Verify sequential frame reading & color accuracy (frame 0 = Red, frame 15 = Green, frame 25 = Blue)
      (define f0 (vr.read 'layout 'chw 'dtype 'float32))
      (assert-true (equal? f0.shape (list 3 H W)) "frame 0 CHW float32 shape")
      (assert-true (> (((f0.select 0 0) 'mean) 'item) 0.75) "frame 0 is strongly RED")
      (assert-true (< (((f0.select 0 1) 'mean) 'item) 0.20) "frame 0 has low GREEN")

      ;; Read remaining frames via `read-batch` with stride 2
      (define batch (vr.read-batch 10 'stride 2 'layout 'chw 'dtype 'float32))
      (assert-true (equal? batch.shape (list 10 3 H W)) "read-batch shape is (10 3 120 160)")
      ;; batch[7] corresponds to frame 1 + 7*2 = 15 (GREEN!)
      (let ((f15 (batch.select 0 7)))
        (assert-true (> (((f15.select 0 1) 'mean) 'item) 0.75) "frame 15 is strongly GREEN")
        (assert-true (< (((f15.select 0 0) 'mean) 'item) 0.20) "frame 15 has low RED"))

      ;; Seek back to 0.0s and verify red again
      (vr.seek! 0.0)
      (define f0-again (vr.read 'layout 'hwc 'dtype 'uint8))
      (assert-true (equal? f0-again.shape (list H W 3)) "seek(0) frame HWC uint8 shape")
      (assert-true (> ((((f0-again.select 2 0) 'to 'float32) 'mean) 'item) 190.0) "seek(0) recovers RED frame")
      (vr.close!)
      (assert-true (not (vr.open?)) "reader closed cleanly")

      ;; 4. On-the-fly libswscale resize + `video-read-all` + `video-write-tensor`
      (define clip-small (video-read-all test-mp4 'width 80 'height 60 'stride 3 'layout 'chw 'dtype 'float32))
      (assert-true (equal? clip-small.shape '(10 3 60 80)) "video-read-all resized + strided shape (10 3 60 80)")
      ;; Last frame (frame 27) should be BLUE!
      (let ((f27 (clip-small.select 0 9)))
        (assert-true (> (((f27.select 0 2) 'mean) 'item) 0.75) "resized frame 27 is strongly BLUE"))

      (define test-mp4-2 "/tmp/test_litorch_video_small.mp4")
      (define nw2 (video-write-tensor test-mp4-2 clip-small 'fps 10.0))
      (assert-true (= nw2 10) "video-write-tensor wrote 10 resized frames")

      ;; 5. Unified `video-open` factory dispatches file paths to VideoReader
      (define uvr (video-open test-mp4-2))
      (assert-true (is-a? uvr VideoReader) "video-open returns VideoReader for file path")
      (assert-true (= (uvr.width) 80) "unified VideoReader width == 80")
      (uvr.close!)))

(println "PASS: test_video.scm")
