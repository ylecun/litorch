;; ============================================================================
;; examples/audio/audio_capture_gui_demo.scm
;; Interactive Qt 6 Audio Capture, Live Spectrogram, DSP & Playback Studio
;; ============================================================================
;;
;; Demonstrates real-time microphone capture and non-blocking audio playback
;; in a single interactive Qt 6 GUI built purely in LiTorch (`lib/audio.scm`,
;; `lib/image.scm`, `packages/gui`, `packages/os`):
;;
;;   - Live non-blocking microphone capture (PipeWire/PulseAudio `parec`, ALSA
;;     `arecord`, or macOS SoX `rec`) with device & sample-rate selection
;;   - Real-time VU Peak/RMS dB meter, live scrolling oscilloscope waveform,
;;     live rolling STFT spectrogram (Magma colormap), and live YIN pitch readout
;;   - Non-blocking background playback (`paplay` / `aplay` / `afplay`) with a
;;     smooth animated playhead across both waveform and spectrogram
;;   - Interactive DSP Effects Rack: TD-PSOLA Pitch Shift (-12..+12 st),
;;     Time Stretch (0.5x..2.0x), RBJ Biquad Low-Pass Filter, Schroeder Reverb,
;;     Reverse, and Peak Normalization
;;   - Dependency-free binary WAV Save / Load + built-in Test Clip generator
;;
;; Usage:
;;   ./litorch examples/audio/audio_capture_gui_demo.scm
;;   QT_QPA_PLATFORM=offscreen ./litorch examples/audio/audio_capture_gui_demo.scm --smoke-test

(import "audio")
(import "image")
(import "gui")
(import "os" as 'os)

(define *smoke-test?* (and (member "--smoke-test" *args*) #t))

;; ==================== Numeric & Musical Helpers ====================

(define (fmt1 x) (/ (round (* x 10.0)) 10.0))
(define (fmt2 x) (/ (round (* x 100.0)) 100.0))
(define (clamp v lo hi) (max lo (min hi v)))

(define *note-names* (vector "C" "C#" "D" "D#" "E" "F" "F#" "G" "G#" "A" "A#" "B"))

(define (hz->note-name hz)
  (if (<= hz 20.0)
      "--"
      (let* ((midi (inexact->exact (round (+ 69.0 (* 12.0 (/ (log (/ hz 440.0)) (log 2.0)))))))
             (name (vector-ref *note-names* (modulo midi 12)))
             (oct  (- (quotient midi 12) 1)))
        (format "~a~a (~a Hz)" name oct (fmt1 hz)))))

;; Map normalized [H, W] float tensor in [0, 1] -> [3, H, W] Magma RGB tensor
(define (magma-rgb m)
  (let* ((x (img-clamp m))
         (r (img-clamp (** x 0.72)))
         (g (img-clamp (* 1.30 (max (- x 0.28) 0.0))))
         (b (img-clamp (+ (* 0.85 (sin (* 3.14159265 x))) (* 0.35 (** x 3.0))))))
    (tensor-stack (list r g b) 0)))

;; Compute flipped [3, H, W] uint8 spectrogram tensor from 1D float32 waveform `sig`
(define (compute-spec-image sig out-h out-w)
  (if (or (not sig) (< (sig 'numel) 512))
      #f
      (let* ((n     (sig 'numel))
             (nfft  512)
             (hop   (max 64 (min 256 (inexact->exact (floor (/ n 180))))))
             (mag   (audio-spectrogram sig nfft hop 'mag))     ; [nfft/2+1, T]
             (db    (audio-db mag 1e-6))
             (hi    (max -10.0 ((db 'max) 'item)))
             (norm  (img-clamp (/ (+ (- db hi) 65.0) 65.0)))   ; 65 dB dynamic range below peak
             (flip  (img-vflip norm))                          ; low freq at bottom
             (rgb   (magma-rgb flip)))
        (img-to-uint8 (img-resize rgb out-h out-w 'bilinear)))))

;; Compute `nbins` (min . max) envelope pairs for fast crisp waveform rendering
(define (compute-wave-envelope sig nbins)
  (if (or (not sig) (= (sig 'numel) 0))
      '()
      (let* ((n (sig 'numel))
             (x (sig 'to 'float32)))
        (if (< n nbins)
            (map (lambda (v) (cons v v)) (x '->list))
            (let* ((bsize (inexact->exact (floor (/ n nbins))))
                   (used  (* nbins bsize))
                   (mat   ((x [:used]) 'reshape (list nbins bsize)))
                   (mins  ((car (tensor-min mat 1)) '->list))
                   (maxs  ((car (tensor-max mat 1)) '->list)))
              (map cons mins maxs))))))

;; Synthesize a pleasant 2.0-second demo clip (voiced vowel + A-major arpeggio)
(define (make-test-clip sr)
  (let* ((notes '(220.0 277.18 329.63 440.0))
         (arp   (tensor-cat
                  (map (lambda (f)
                         (let* ((s (+ (* 0.55 (audio-sine f 0.25 sr 0.8))
                                      (* 0.25 (audio-sine (* 2.0 f) 0.25 sr 0.8))
                                      (* 0.12 (audio-sine (* 3.0 f) 0.25 sr 0.8))))
                                (e (audio-adsr (s 'numel) sr 0.012 0.04 0.72 0.06)))
                           (* s e)))
                       notes)
                  0))
         (exc   (audio-pulse-train 145.0 0.90 sr 0.9))
         (f1    (audio-biquad-bandpass 720.0 sr 6.5))
         (f2    (audio-biquad-bandpass 1820.0 sr 9.0))
         (vow0  (+ (* 1.0 (audio-lfilter (car f1) (cadr f1) exc))
                   (* 0.6 (audio-lfilter (car f2) (cadr f2) exc))))
         (vow   (* (audio-normalize vow0 0.75) (audio-adsr (vow0 'numel) sr 0.03 0.05 0.88 0.08)))
         (gap   (tensor-zeros (list (inexact->exact (round (* 0.10 sr))))))
         (clip  (tensor-cat (list arp gap vow) 0)))
    (audio-normalize clip 0.85)))

;; ==================== Subprocess Helpers ====================

(define (spawn-recorder-process sr device pcm-path)
  (let* ((sr-s     (format "~a" sr))
         (use-dev? (and (string? device) (> (string-length device) 0) (not (string=? device "default")))))
    (if (eq? (os-platform) 'macos)
        (os.spawn (list "rec" "-q" "-t" "raw" "-b" "16" "-e" "signed-integer"
                        "-L" "-r" sr-s "-c" "1" pcm-path)
                  'stdin #f 'stdout #f 'stderr #t)
        (try
          (os.spawn (append (list "parec" "--raw" "--format=s16le"
                                  (string-append "--rate=" sr-s)
                                  "--channels=1"
                                  "--latency-msec=25")
                            (if use-dev? (list "-d" device) '())
                            (list pcm-path))
                    'stdin #f 'stdout #f 'stderr #t)
          (catch _
            (os.spawn (append (list "arecord" "-q" "-t" "raw" "-f" "S16_LE"
                                    "-r" sr-s "-c" "1")
                              (if use-dev? (list "-D" device) '())
                              (list pcm-path))
                      'stdin #f 'stdout #f 'stderr #t))))))

(define (spawn-player-process wav-path)
  (if (eq? (os-platform) 'macos)
      (os.spawn (list "afplay" wav-path) 'stdin #f 'stdout #f 'stderr #t)
      (try
        (os.spawn (list "paplay" wav-path) 'stdin #f 'stdout #f 'stderr #t)
        (catch _
          (os.spawn (list "aplay" "-q" wav-path) 'stdin #f 'stdout #f 'stderr #t)))))

;; ==================== Main Qt 6 Audio Studio Window ====================

(define app (Application))

(define-class AudioCaptureStudioWindow (Window)
  (fields
    ;; Audio configuration & state
    (devices '())
    (sr-options '(16000 22050 44100 48000))
    (sr 16000)
    (raw-audio #f)
    (fx-audio #f)
    (showing-fx? #f)

    ;; Live recording state
    (recording? #f)
    (rec-proc #f)
    (rec-file #f)
    (rec-byte-offset 0)
    (rec-chunks '())
    (rec-total-samples 0)
    (live-ring #f)

    ;; Non-blocking playback state
    (playing? #f)
    (play-proc #f)
    (play-file #f)
    (play-start-ms 0.0)
    (play-dur-sec 0.0)
    (playing-fx? #f)

    ;; Meter & visual caches
    (vu-rms 0.0)
    (vu-peak 0.0)
    (vu-peak-hold 0.0)
    (live-f0 0.0)
    (wave-env '())
    (spec-img #f)
    (spec-tick 0)

    ;; UI Widgets
    dev-combo sr-combo
    rec-btn play-orig-btn play-fx-btn stop-play-btn test-btn
    status-lbl vu-canvas wave-canvas spec-canvas
    pitch-sld pitch-lbl speed-sld speed-lbl lp-sld lp-lbl rev-sld rev-lbl
    norm-chk rev-chk apply-fx-btn
    path-edit save-orig-btn save-fx-btn load-btn
    timer)

  (constructor ()
    (super 'init "LiTorch — Live Audio Capture, DSP & Playback Studio" 960 760)
    (setq devices (audio-input-devices)
          sr      16000)

    ;; --- Row 1: Source, Sample Rate & Transport ---
    (setq dev-combo (ComboBox))
    (for-each (lambda (d) (dev-combo 'add-item! (cdr d))) devices)
    (dev-combo 'set-min-size! 240 28)

    (setq sr-combo (ComboBox "16000 Hz" "22050 Hz" "44100 Hz" "48000 Hz"))
    (sr-combo 'set-current-index! 0)
    (sr-combo 'on-change (lambda (idx _txt)
                           (unless recording?
                             (setq sr (list-ref sr-options idx)))))

    (setq rec-btn       (Button "● Record")
          play-orig-btn (Button "▶ Play Orig")
          play-fx-btn   (Button "▶ Play FX")
          stop-play-btn (Button "■ Stop Play")
          test-btn      (Button "Test Clip"))

    (rec-btn       'on-click (lambda () (if recording? (self 'stop-recording!) (self 'start-recording!))))
    (play-orig-btn 'on-click (lambda () (self 'start-playback! #f)))
    (play-fx-btn   'on-click (lambda () (self 'start-playback! #t)))
    (stop-play-btn 'on-click (lambda () (self 'stop-playback!)))
    (test-btn      'on-click (lambda () (self 'load-test-clip!)))

    ;; --- Row 2: Live Status & VU Meter ---
    (setq status-lbl (Label "Ready — click ● Record to capture from microphone, or Test Clip to synthesize."))
    (setq vu-canvas (Canvas 920 28))
    (vu-canvas 'set-min-size! 860 28)

    ;; --- Row 3 & 4: Waveform & Spectrogram Canvases ---
    (setq wave-canvas (Canvas 920 175)
          spec-canvas (Canvas 920 215))
    (wave-canvas 'set-min-size! 860 165)
    (spec-canvas 'set-min-size! 860 200)

    ;; --- Row 5: DSP Effects Rack ---
    (setq pitch-sld (Slider -12 12 0)
          pitch-lbl (Label "Pitch: 0 st")
          speed-sld (Slider 50 200 100)
          speed-lbl (Label "Speed: 1.00x")
          lp-sld    (Slider 300 8000 8000)
          lp-lbl    (Label "LPF: Off")
          rev-sld   (Slider 0 80 0)
          rev-lbl   (Label "Reverb: 0%")
          norm-chk  (CheckBox "Normalize")
          rev-chk   (CheckBox "Reverse")
          apply-fx-btn (Button "Apply FX"))

    (norm-chk 'set-checked! #t)
    (pitch-lbl 'set-min-size! 88 20)
    (speed-lbl 'set-min-size! 96 20)
    (lp-lbl    'set-min-size! 92 20)
    (rev-lbl   'set-min-size! 92 20)

    (pitch-sld 'on-change (lambda (v) (pitch-lbl 'set-text! (format "Pitch: ~a~a st" (if (> v 0) "+" "") v))))
    (speed-sld 'on-change (lambda (v) (speed-lbl 'set-text! (format "Speed: ~ax" (fmt2 (/ v 100.0))))))
    (lp-sld    'on-change (lambda (v) (lp-lbl    'set-text! (if (>= v 7950) "LPF: Off" (format "LPF: ~a Hz" v)))))
    (rev-sld   'on-change (lambda (v) (rev-lbl   'set-text! (format "Reverb: ~a%" v))))
    (apply-fx-btn 'on-click (lambda () (self 'apply-fx! #t)))

    ;; --- Row 6: WAV File I/O ---
    (setq path-edit     (LineEdit "/tmp/litorch_capture.wav")
          save-orig-btn (Button "Save Orig WAV")
          save-fx-btn   (Button "Save FX WAV")
          load-btn      (Button "Load WAV"))
    (save-orig-btn 'on-click (lambda () (self 'save-wav! #f)))
    (save-fx-btn   'on-click (lambda () (self 'save-wav! #t)))
    (load-btn      'on-click (lambda () (self 'load-wav!)))

    ;; --- Layout ---
    (let* ((row1   (HBox (Label "Input:") dev-combo (Label "Rate:") sr-combo
                         rec-btn play-orig-btn play-fx-btn stop-play-btn test-btn))
           (fx-r1  (HBox pitch-lbl pitch-sld speed-lbl speed-sld lp-lbl lp-sld rev-lbl rev-sld))
           (fx-r2  (HBox norm-chk rev-chk apply-fx-btn
                         (Label "   WAV:") path-edit save-orig-btn save-fx-btn load-btn))
           (root   (VBox row1 status-lbl vu-canvas wave-canvas spec-canvas fx-r1 fx-r2)))
      (row1  'set-spacing! 6)
      (fx-r1 'set-spacing! 8)
      (fx-r2 'set-spacing! 8)
      (root  'set-spacing! 7)
      (root  'set-margins! 10)
      (self 'set-layout! root))

    ;; --- 30 FPS Live Timer ---
    (setq timer (Timer))
    (timer 'on-timeout (lambda () (self 'on-tick!)))
    (timer 'start! 33)

    ;; Initial blank render
    (self 'draw-vu!)
    (self 'draw-waveform! #f)
    (self 'draw-spectrogram! #f))

  ;; ---- Selected input device ID ----
  (method (selected-device)
    (let ((idx (dev-combo 'current-index)))
      (if (and (>= idx 0) (< idx (length devices)))
          (car (list-ref devices idx))
          "default")))

  ;; ---- Start / Stop Microphone Capture ----
  (method (start-recording!)
    (self 'stop-playback!)
    (let* ((dev  (self 'selected-device))
           (path (format "~a/litorch_live_cap_~a.pcm"
                         (system-temp-dir)
                         (inexact->exact (floor (* 1000.0 (time-ms)))))))
      (try
        (let ((p (spawn-recorder-process sr dev path)))
          (setq recording?        #t
                rec-proc          p
                rec-file          path
                rec-byte-offset   0
                rec-chunks        '()
                rec-total-samples 0
                live-ring         (tensor-zeros (list (inexact->exact (round (* 2.5 sr)))))
                vu-peak-hold      0.0
                showing-fx?       #f
                spec-tick         0)
          (rec-btn 'set-text! "■ Stop Rec")
          (status-lbl 'set-text! (format "● RECORDING at ~a Hz from ~a ..." sr (dev-combo 'current-text))))
        (catch err
          (status-lbl 'set-text! (format "Capture failed: ~a" err))))))

  (method (stop-recording!)
    (when recording?
      (setq recording? #f)
      (when rec-proc
        (try (rec-proc 'terminate!) (catch _ #f))
        (try (rec-proc 'wait 0.4)   (catch _ #f))
        (when (try (rec-proc 'alive?) (catch _ #f))
          (try (rec-proc 'kill! 'SIGKILL) (catch _ #f))
          (try (rec-proc 'wait 0.2)       (catch _ #f)))
        (setq rec-proc #f))
      ;; Drain final PCM bytes written before termination
      (when (and rec-file (file-exists? rec-file))
        (let ((tail (audio-read-pcm-s16 rec-file rec-byte-offset 1)))
          (when (> (tail 'numel) 0)
            (setq rec-chunks (cons tail rec-chunks)
                  rec-total-samples (+ rec-total-samples (tail 'numel)))))
        (try (remove-path! rec-file) (catch _ #f))
        (setq rec-file #f))
      (rec-btn 'set-text! "● Record")
      (if (pair? rec-chunks)
          (let ((full (tensor-cat (reverse rec-chunks) 0)))
            (setq rec-chunks '())
            (self 'set-captured-audio! full "Captured from microphone"))
          (status-lbl 'set-text! "Recording stopped (0 samples captured — check microphone input)."))))

  ;; ---- Install a New Audio Clip & Refresh Analysis / Views ----
  (method (set-captured-audio! sig source-desc)
    (let* ((mono (audio-to-mono (sig 'to 'float32)))
           (dur  (/ (mono 'numel) (* 1.0 sr)))
           (rms  (audio-rms mono))
           (peak (((abs mono) 'max) 'item))
           (f0   (if (>= (mono 'numel) 2048)
                     (let* ((mid (quotient (mono 'numel) 2))
                            (s0  (max 0 (- mid 1024)))
                            (seg (mono [s0:(+ s0 2048)])))
                       (car (audio-yin-pitch seg sr 70.0 600.0)))
                     0.0)))
      (setq raw-audio   mono
            fx-audio    mono
            showing-fx? #f
            vu-rms      rms
            vu-peak     peak
            vu-peak-hold peak
            live-f0     f0
            wave-env    (compute-wave-envelope mono 440)
            spec-img    (compute-spec-image mono 215 920))
      (status-lbl 'set-text!
                  (format "~a | ~a s (~a samples @ ~a Hz) | RMS=~a dB | Peak=~a dB | Pitch=~a"
                          source-desc (fmt2 dur) (mono 'numel) sr
                          (fmt1 (audio-db rms 1e-6)) (fmt1 (audio-db peak 1e-6))
                          (hz->note-name f0)))
      (self 'draw-vu!)
      (self 'draw-waveform! #f)
      (self 'draw-spectrogram! #f)))

  ;; ---- Apply DSP Effects Rack to `raw-audio` ----
  (method (apply-fx! switch-view?)
    (if (not raw-audio)
        (status-lbl 'set-text! "No audio buffer yet — click ● Record or Test Clip first.")
        (let* ((st      (pitch-sld 'value))
               (spd-pct (speed-sld 'value))
               (lp-hz   (lp-sld 'value))
               (rev-pct (rev-sld 'value))
               (do-norm (norm-chk 'checked?))
               (do-rev  (rev-chk 'checked?))
               (x       (raw-audio 'clone)))
          ;; 1. Reverse
          (when do-rev
            (setq x (x [::-1])))
          ;; 2. Low-pass RBJ biquad filter (if below bypass threshold & below Nyquist)
          (when (and (< lp-hz 7950) (< lp-hz (* 0.45 sr)))
            (setq x (audio-lowpass x sr (* 1.0 lp-hz))))
          ;; 3. Pitch shift (TD-PSOLA for moderate shifts, Phase Vocoder for wide shifts)
          (when (not (= st 0))
            (let ((mode (if (<= (abs st) 7) 'psola 'phase-vocoder)))
              (setq x (audio-pitch-shift x sr (* 1.0 st) mode))))
          ;; 4. Time stretch (speed slider: 200% = 0.5x duration, 50% = 2.0x duration)
          (when (not (= spd-pct 100))
            (let ((time-ratio (/ 100.0 (* 1.0 spd-pct))))
              (setq x (audio-time-stretch x sr time-ratio 'phase-vocoder))))
          ;; 5. Schroeder Reverb
          (when (> rev-pct 0)
            (setq x (audio-reverb x sr 0.78 0.32 (/ rev-pct 100.0))))
          ;; 6. Peak Normalize
          (when do-norm
            (setq x (audio-normalize x 0.90)))
          (setq fx-audio x)
          (when switch-view?
            (setq showing-fx? #t
                  wave-env    (compute-wave-envelope fx-audio 440)
                  spec-img    (compute-spec-image fx-audio 215 920))
            (status-lbl 'set-text!
                        (format "FX applied | ~a s | Pitch=~a st | Speed=~ax | LPF=~a | Reverb=~a%~a"
                                (fmt2 (/ (fx-audio 'numel) (* 1.0 sr)))
                                st (fmt2 (/ spd-pct 100.0))
                                (if (>= lp-hz 7950) "Off" (format "~a Hz" lp-hz))
                                rev-pct (if do-rev " | Reversed" "")))
            (self 'draw-waveform! #f)
            (self 'draw-spectrogram! #f)))))

  ;; ---- Non-Blocking Playback with Animated Playhead ----
  (method (start-playback! use-fx?)
    (when recording? (self 'stop-recording!))
    (self 'stop-playback!)
    (when use-fx? (self 'apply-fx! #t))
    (let ((clip (if use-fx? fx-audio raw-audio)))
      (if (or (not clip) (= (clip 'numel) 0))
          (status-lbl 'set-text! "Nothing to play — record from microphone or click Test Clip.")
          (begin
            (when (and (not use-fx?) showing-fx?)
              (setq showing-fx? #f
                    wave-env    (compute-wave-envelope raw-audio 440)
                    spec-img    (compute-spec-image raw-audio 215 920)))
            (let ((tmp (format "~a/litorch_gui_play_~a.wav"
                               (system-temp-dir)
                               (inexact->exact (floor (* 1000.0 (time-ms)))))))
              (try
                (begin
                  (audio-save! clip sr tmp)
                  (let ((p (spawn-player-process tmp)))
                    (setq playing?      #t
                          play-proc     p
                          play-file     tmp
                          play-start-ms (time-ms)
                          play-dur-sec  (max 0.01 (/ (clip 'numel) (* 1.0 sr)))
                          playing-fx?   use-fx?)
                    (status-lbl 'set-text!
                                (format "▶ Playing ~a (~a s @ ~a Hz)..."
                                        (if use-fx? "FX Audio" "Original Audio")
                                        (fmt2 play-dur-sec) sr))))
                (catch err
                  (when (file-exists? tmp) (remove-path! tmp))
                  (status-lbl 'set-text! (format "Playback failed: ~a" err)))))))))

  (method (stop-playback!)
    (when playing?
      (setq playing? #f)
      (when play-proc
        (when (try (play-proc 'alive?) (catch _ #f))
          (try (play-proc 'terminate!) (catch _ #f))
          (try (play-proc 'wait 0.25)  (catch _ #f)))
        (setq play-proc #f))
      (when (and play-file (file-exists? play-file))
        (try (remove-path! play-file) (catch _ #f))
        (setq play-file #f))
      (self 'draw-waveform! #f)
      (self 'draw-spectrogram! #f)))

  ;; ---- Test Clip & WAV Save/Load ----
  (method (load-test-clip!)
    (when recording? (self 'stop-recording!))
    (self 'stop-playback!)
    (self 'set-captured-audio! (make-test-clip sr) "Synthesized Test Clip (Arpeggio + Vowel)"))

  (method (save-wav! use-fx?)
    (when use-fx? (self 'apply-fx! #t))
    (let ((clip (if use-fx? fx-audio raw-audio))
          (path (path-edit 'text)))
      (if (not clip)
          (status-lbl 'set-text! "Nothing to save yet.")
          (try
            (begin
              (audio-save! clip sr path)
              (status-lbl 'set-text! (format "Saved ~a (~a samples @ ~a Hz) -> ~a"
                                             (if use-fx? "FX" "Original") (clip 'numel) sr path)))
            (catch err
              (status-lbl 'set-text! (format "Save error: ~a" err)))))))

  (method (load-wav!)
    (when recording? (self 'stop-recording!))
    (self 'stop-playback!)
    (let ((path (path-edit 'text)))
      (try
        (let* ((res (audio-load path))
               (sig (car res))
               (lsr (cadr res)))
          (setq sr lsr)
          (self 'set-captured-audio! sig (format "Loaded ~a" path)))
        (catch err
          (status-lbl 'set-text! (format "Load error: ~a" err))))))

  ;; ---- 33ms Live Timer Tick ----
  (method (on-tick!)
    (cond
      ;; Active Microphone Capture: read newly appended PCM bytes & update live displays
      (recording?
       (when (and rec-file (file-exists? rec-file))
         (let* ((chunk (audio-read-pcm-s16 rec-file rec-byte-offset 1))
                (nnew  (chunk 'numel)))
           (when (> nnew 0)
             (setq rec-byte-offset   (+ rec-byte-offset (* nnew 2))
                   rec-chunks        (cons chunk rec-chunks)
                   rec-total-samples (+ rec-total-samples nnew))
             ;; Update rolling 2.5s ring buffer
             (let* ((rlen (live-ring 'numel)))
               (if (>= nnew rlen)
                   (setq live-ring (chunk [(- nnew rlen):]))
                   (setq live-ring (tensor-cat (list (live-ring [nnew:]) chunk) 0))))
             ;; Compute live VU RMS / peak & pitch
             (let* ((rms  (audio-rms chunk))
                    (peak (((abs chunk) 'max) 'item)))
               (setq vu-rms       rms
                     vu-peak      peak
                     vu-peak-hold (max peak (* 0.94 vu-peak-hold))))
             (setq spec-tick (+ spec-tick 1))
             (when (= (modulo spec-tick 3) 0)
               (let* ((rlen (live-ring 'numel))
                      (tail (live-ring [(- rlen 2048):])))
                 (setq live-f0  (if (> vu-rms 0.008) (car (audio-yin-pitch tail sr 70.0 700.0)) 0.0)
                       spec-img (compute-spec-image live-ring 215 920))))
             (setq wave-env (compute-wave-envelope live-ring 440))
             (status-lbl 'set-text!
                         (format "● REC ~a s | RMS=~a dB | Peak=~a dB | Live Pitch: ~a"
                                 (fmt1 (/ rec-total-samples (* 1.0 sr)))
                                 (fmt1 (audio-db vu-rms 1e-6))
                                 (fmt1 (audio-db vu-peak 1e-6))
                                 (hz->note-name live-f0)))
             (self 'draw-vu!)
             (self 'draw-waveform! #f)
             (self 'draw-spectrogram! #f))))
       ;; Check if recorder exited unexpectedly
       (when (and rec-proc (not (try (rec-proc 'alive?) (catch _ #f))))
         (self 'stop-recording!)))

      ;; Active Background Playback: animate playhead cursor
      (playing?
       (let* ((elapsed (/ (- (time-ms) play-start-ms) 1000.0))
              (frac    (clamp (/ elapsed play-dur-sec) 0.0 1.0))
              (alive?  (and play-proc (try (play-proc 'alive?) (catch _ #f)))))
         (if (or (not alive?) (>= elapsed (+ play-dur-sec 0.25)))
             (begin
               (self 'stop-playback!)
               (status-lbl 'set-text! "Playback finished."))
             (begin
               (self 'draw-waveform! frac)
               (self 'draw-spectrogram! frac)))))

      ;; Idle: gentle decay of VU peak-hold bar
      (else
       (when (> vu-peak-hold 0.002)
         (setq vu-peak-hold (* 0.90 vu-peak-hold)
               vu-rms       (* 0.85 vu-rms)
               vu-peak      (* 0.85 vu-peak))
         (self 'draw-vu!)))))

  ;; ---- Custom Canvas Renderers ----
  (method (draw-vu!)
    (let* ((w 920) (h 28)
           (pad-l 58) (pad-r 14) (bar-w (- w pad-l pad-r))
           (db->frac (lambda (amp) (clamp (/ (+ (audio-db amp 1e-6) 54.0) 54.0) 0.0 1.0)))
           (rms-f  (db->frac vu-rms))
           (peak-f (db->frac vu-peak))
           (hold-f (db->frac vu-peak-hold)))
      (vu-canvas 'clear "#10141f")
      (vu-canvas 'draw-text 8 18 "LEVEL" "#8ea0c0" 9)
      (vu-canvas 'draw-rect pad-l 4 bar-w 12 "#1b2233" "#2e3954" 1.0)
      ;; Segmented green / yellow / red VU bar
      (let* ((px-rms  (* rms-f bar-w))
             (px-peak (* peak-f bar-w))
             (g-end   (* 0.72 bar-w))
             (y-end   (* 0.90 bar-w)))
        (when (> px-peak 1.0)
          (vu-canvas 'draw-rect pad-l 5 (min px-peak g-end) 10 "#2ecc71" #f 0.0)
          (when (> px-peak g-end)
            (vu-canvas 'draw-rect (+ pad-l g-end) 5 (min (- px-peak g-end) (- y-end g-end)) 10 "#f5b041" #f 0.0))
          (when (> px-peak y-end)
            (vu-canvas 'draw-rect (+ pad-l y-end) 5 (- px-peak y-end) 10 "#ff4757" #f 0.0)))
        ;; Bright inner RMS highlight
        (when (> px-rms 1.0)
          (vu-canvas 'draw-rect pad-l 8 (min px-rms bar-w) 4 "#d5ffe8" #f 0.0))
        ;; Peak-hold tick
        (when (> hold-f 0.02)
          (let ((hx (+ pad-l (* hold-f bar-w))))
            (vu-canvas 'draw-line hx 3 hx 17 (if (> hold-f 0.90) "#ff4757" "#ffffff") 2.0))))
      ;; dB ticks along bottom
      (for-each (lambda (db)
                  (let ((x (+ pad-l (* (/ (+ db 54.0) 54.0) bar-w))))
                    (vu-canvas 'draw-text (- x 10) 26 (format "~a" db) "#6d7d9c" 7)))
                '(-48 -36 -24 -12 -6 0))))

  (method (draw-waveform! play-frac)
    (let* ((w 920) (h 175)
           (pad-l 48) (pad-r 14) (pad-t 24) (pad-b 20)
           (pw (- w pad-l pad-r))
           (ph (- h pad-t pad-b))
           (cy (+ pad-t (* 0.5 ph)))
           (color (cond (recording? "#ff5c7c")
                        (showing-fx? "#ffd166")
                        (else "#4ee2ec"))))
      (wave-canvas 'clear "#0d111a")
      ;; Grid & center zero-line
      (wave-canvas 'draw-rect pad-l pad-t pw ph "#111726" "#27314a" 1.0)
      (wave-canvas 'draw-line pad-l cy (+ pad-l pw) cy "#2b3650" 1.0)
      (wave-canvas 'draw-line pad-l (+ pad-t (* 0.25 ph)) (+ pad-l pw) (+ pad-t (* 0.25 ph)) "#1a2236" 1.0)
      (wave-canvas 'draw-line pad-l (+ pad-t (* 0.75 ph)) (+ pad-l pw) (+ pad-t (* 0.75 ph)) "#1a2236" 1.0)
      (wave-canvas 'draw-text 8 (+ pad-t 10) "+1.0" "#7686a8" 8)
      (wave-canvas 'draw-text 14 (+ cy 3) " 0.0" "#7686a8" 8)
      (wave-canvas 'draw-text 8 (+ pad-t ph) "-1.0" "#7686a8" 8)

      ;; Title badge
      (let ((title (cond (recording?  "● LIVE MICROPHONE OSCILLOSCOPE (rolling 2.5s window)")
                         (showing-fx? "PROCESSED FX WAVEFORM")
                         (raw-audio   "CAPTURED / LOADED WAVEFORM")
                         (else        "WAVEFORM (click ● Record or Test Clip)"))))
        (wave-canvas 'draw-text pad-l 16 title (if recording? "#ff6b81" "#dce6ff") 10))

      ;; Draw min/max envelope columns
      (when (pair? wave-env)
        (let* ((nb  (length wave-env))
               (dx  (/ (* 1.0 pw) (max 1 nb)))
               (amp (* 0.48 ph)))
          (let loop ((i 0) (xs wave-env))
            (when (pair? xs)
              (let* ((lo (caar xs))
                     (hi (cdar xs))
                     (x  (+ pad-l (* (+ i 0.5) dx)))
                     (y1 (- cy (* hi amp)))
                     (y2 (- cy (* lo amp))))
                (wave-canvas 'draw-line x y1 x (if (< (abs (- y2 y1)) 1.2) (+ y1 1.2) y2) color (max 1.2 dx))
                (loop (+ i 1) (cdr xs)))))))

      ;; Animated playhead cursor
      (when play-frac
        (let ((px (+ pad-l (* play-frac pw))))
          (wave-canvas 'draw-line px pad-t px (+ pad-t ph) "#ffffff" 2.0)
          (wave-canvas 'draw-text (min (+ px 5) (- w 70)) (+ pad-t 14)
                       (format "~a s" (fmt2 (* play-frac play-dur-sec))) "#ffffff" 9)))))

  (method (draw-spectrogram! play-frac)
    (let ((w 920) (h 215))
      (if spec-img
          (spec-canvas 'set-tensor! spec-img #f)
          (spec-canvas 'clear "#0b0e17"))
      ;; Top translucent title bar
      (spec-canvas 'draw-rect 0 0 w 22 '(8 12 22 195) #f 0.0)
      (spec-canvas 'draw-text 10 15
                   (format "STFT Magnitude Spectrogram (0 .. ~a kHz, dB Magma)~a"
                           (fmt1 (/ sr 2000.0))
                           (if recording? " — LIVE" (if showing-fx? " — FX" "")))
                   "#e8f0ff" 10)
      ;; Frequency scale labels on left
      (spec-canvas 'draw-rect 0 22 52 (- h 22) '(8 12 22 145) #f 0.0)
      (spec-canvas 'draw-text 4 34 (format "~a k" (fmt1 (/ sr 2000.0))) "#c8d6f0" 8)
      (spec-canvas 'draw-text 4 120 (format "~a k" (fmt1 (/ sr 4000.0))) "#c8d6f0" 8)
      (spec-canvas 'draw-text 4 (- h 6) "0 Hz" "#c8d6f0" 8)
      ;; Animated playhead cursor synced with waveform
      (when play-frac
        (let ((px (* play-frac w)))
          (spec-canvas 'draw-line px 22 px h "#ffffff" 2.0)))))

  (method (shutdown!)
    (when timer (timer 'stop!))
    (self 'stop-recording!)
    (self 'stop-playback!)))

;; ==================== Launch Studio ====================

(define win (AudioCaptureStudioWindow))
(win 'show)

(cond
  (*smoke-test?*
   ;; Headless verification:
   ;; 1) Test live non-blocking streaming capture (`start-recording!` -> ticks -> `stop-recording!`)
   (try
     (begin
       (win 'start-recording!)
       (let loop ((i 0))
         (when (< i 10)
           (app 'process-events)
           (win 'on-tick!)
           (exec-argv (list "sleep" "0.03"))
           (loop (+ i 1))))
       (win 'stop-recording!)
       (let ((cap (field win 'raw-audio)))
         (when cap
           (println (format "[smoke-test] Live streaming mic capture verified: ~a samples (rms=~a)"
                            (cap 'numel) (fmt2 (audio-rms cap)))))))
     (catch err
       (println (format "[smoke-test] Live mic capture skipped in headless env: ~a" err))))

   ;; 2) Synthesize clip, apply DSP FX, save/reload WAV, test non-blocking playback & screenshot!
   (win 'load-test-clip!)
   ((field win 'pitch-sld) 'set-value! 4)
   ((field win 'rev-sld)   'set-value! 30)
   (win 'apply-fx! #t)
   (win 'save-wav! #t)
   (let ((reloaded (audio-load "/tmp/litorch_capture.wav")))
     (assert (> ((car reloaded) 'numel) 1000) "saved & reloaded FX WAV has samples"))
   (win 'start-playback! #t)
   (app 'process-events)
   (win 'on-tick!)
   (win 'stop-playback!)
   ;; Render clean mid-clip playhead preview for the saved canvases
   (set-field! win 'play-dur-sec (/ ((field win 'fx-audio) 'numel) (* 1.0 (field win 'sr))))
   (win 'draw-waveform! 0.38)
   (win 'draw-spectrogram! 0.38)
   (app 'process-events)
   ((field win 'wave-canvas) 'save! "/tmp/litorch_audio_capture_wave.png")
   ((field win 'spec-canvas) 'save! "/tmp/litorch_audio_capture_spec.png")
   (win 'shutdown!)
   (win 'close)
   (println "PASS: audio_capture_gui_demo.scm smoke test"))
  (*interactive*
   (println "Audio Capture & Playback Studio live! Inspect `(field win 'raw-audio)` or `(field win 'fx-audio)`."))
  (else
   (app 'run)
   (win 'shutdown!)))
