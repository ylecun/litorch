;; examples/music-audio/audio_demo.scm — Comprehensive Audio & Speech DSP Showcase (`lib/audio.scm`)
;;
;; Demonstrates:
;;   1. Musical Arpeggio -> Time-Domain Constant-Q Transform (`audio-cqt-time` via `nn-conv1d`)
;;      rendered as a live colorized CQT scalogram (with detected musical note bins!)
;;   2. Synthetic Voiced Vowel (140 Hz glottal pulse train + 700 Hz & 1800 Hz vocal-tract formants):
;;      - Linear Predictive Coding (`audio-lpc`, `audio-lpc-spectrum`, `audio-lpc-formants`)
;;      - Real Cepstrum & Cepstral Pitch (`audio-real-cepstrum`, `audio-cepstral-pitch`)
;;      - TD-PSOLA Pitch Shifting (+5 semitones, preserving vocal-tract formants!) & Time Stretching
;;      - STFT Phase Vocoder Pitch Shifting (-4 semitones)
;;      - RBJ Biquad Filters & Schroeder Algorithmic Reverb
;;   3. Binary WAV export (`/tmp/litorch_audio_*.wav`) + interactive Qt 6 visualizer & playback UI
;;
;; Usage:
;;   ./litorch examples/music-audio/audio_demo.scm                ; interactive Qt 6 DSP visualizer + Play buttons
;;   ./litorch examples/music-audio/audio_demo.scm --smoke-test   ; headless verification + save CQT PNG & WAVs

(import "audio")
(import "image")
(import "gui")

(define sr 16000)
(define (fmt1 x) (/ (round (* x 10.0)) 10.0))
(define (fmt2 x) (/ (round (* x 100.0)) 100.0))

;; Map a [H, W] float tensor in [0, 1] to a dark-indigo -> magenta -> gold colormap [3, H, W]
(define (magma-rgb m)
  (let* ((x (img-clamp m))
         (r (img-clamp (** x 0.75)))
         (g (img-clamp (* 1.25 (max (- x 0.25) 0.0))))
         (b (img-clamp (+ (* 0.8 (sin (* 3.14159265 x))) (* 0.35 (** x 2))))))
    (tensor-stack (list r g b) 0)))

;; ---- Part A: Musical Arpeggio (A3 - C#4 - E4 - A4) & Time-Domain Constant-Q Transform ----
(println "=== 1. Synthesizing A-Major Arpeggio & Computing Time-Domain CQT ===")
(define note-freqs '(220.0 277.18 329.63 440.0))   ; A3, C#4, E4, A4
(define note-names '("A3"  "C#4"  "E4"   "A4"))

(define arpeggio
  (let ((segs
         (map (lambda (f)
                (let* ((raw (audio-sawtooth f 0.35 sr 0.7))
                       (flt (audio-lowpass raw sr (* 4.5 f)))
                       (env (audio-adsr (flt 'numel) sr 0.02 0.06 0.75 0.06)))
                  (* flt env)))
              note-freqs)))
    (audio-normalize (tensor-cat segs 0) 0.9)))

(define arp-reverb (audio-normalize (audio-reverb arpeggio sr 0.78 0.35 0.38) 0.9))

;; Time-Domain Constant-Q Transform: fmin = 110 Hz (A2), 48 bins (4 octaves @ 12 semitones/oct)
(define cqt-spec (audio-cqt-time arpeggio sr 110.0 48 12 160))
(define cqt-mag  (abs cqt-spec))
(define cqt-db   (audio-db (+ cqt-mag 1e-4)))
(define cqt-norm (img-auto-contrast cqt-db))
;; Flip vertically so higher frequencies appear at the top of the scalogram!
(define cqt-img  (magma-rgb (tensor-flip cqt-norm '(0))))

(let ((nt (cadr (cqt-mag 'shape))))
  (for* (i 0 4)
    (let* ((col-idx (inexact->exact (round (* (+ i 0.5) (/ nt 4.0)))))
           (col     (cqt-mag [:, col-idx]))
           (pk-bin  ((tensor-argmax col) 'item))
           (pk-hz   (* 110.0 (** 2.0 (/ pk-bin 12.0)))))
      (println (format "  Note ~a (~a Hz) -> Time-Domain CQT peak bin = ~a (~a Hz)"
                       (list-ref note-names i) (fmt1 (list-ref note-freqs i))
                       pk-bin (fmt1 pk-hz))))))

;; ---- Part B: Synthetic Voiced Vowel -> LPC, Cepstrum, YIN, TD-PSOLA & Phase Vocoder ----
(println "\n=== 2. Synthetic Vowel Analysis: LPC, Formants, Cepstrum, TD-PSOLA & Phase Vocoder ===")
(define f0-orig 140.0)
(define vowel-orig
  (let* ((exc (audio-pulse-train f0-orig 0.6 sr 0.9))
         (ba1 (audio-biquad-bandpass 700.0  sr 6.0))
         (ba2 (audio-biquad-bandpass 1800.0 sr 8.0))
         (ba3 (audio-biquad-bandpass 2600.0 sr 10.0))
         (raw (+ (audio-lfilter (car ba1) (cadr ba1) exc)
                 (* 0.75 (audio-lfilter (car ba2) (cadr ba2) exc))
                 (* 0.45 (audio-lfilter (car ba3) (cadr ba3) exc))))
         (env (audio-adsr (raw 'numel) sr 0.03 0.05 0.9 0.05)))
    (audio-normalize (* raw env) 0.85)))

;; LPC Analysis & Formants
(define lpc-res   (audio-lpc (vowel-orig [1000:7000]) 18))
(define lpc-a     (car lpc-res))
(define lpc-gain  (cadr lpc-res))
(define lpc-spec  (audio-lpc-spectrum lpc-a lpc-gain sr 512))
(define formants-orig (audio-lpc-formants lpc-a sr 3 2048))

;; Real Cepstrum & Cepstral Pitch
(define ceps      (audio-real-cepstrum (* (vowel-orig [2000:4048]) (audio-window 2048 'hann))))
(define f0-ceps   (audio-cepstral-pitch (vowel-orig [2000:4048]) sr 70.0 400.0))
(define f0-yin    (car (audio-yin-pitch (vowel-orig [2000:4048]) sr 70.0 400.0)))

;; TD-PSOLA Pitch Shift (+5 semitones: 140 Hz -> ~186.9 Hz) preserving vocal-tract formants!
(define vowel-psola-up5 (audio-normalize (audio-pitch-shift vowel-orig sr 5.0 'psola) 0.85))
(define f0-psola        (car (audio-yin-pitch (vowel-psola-up5 [2000:4048]) sr 80.0 500.0)))
(define lpc-psola       (audio-lpc (vowel-psola-up5 [1000:7000]) 18))
(define formants-psola  (audio-lpc-formants (car lpc-psola) sr 3 2048))

;; TD-PSOLA Time Stretch (1.4x slower, preserving 140 Hz pitch)
(define vowel-slow      (audio-normalize (audio-time-stretch vowel-orig sr 1.4 'psola) 0.85))
(define f0-slow         (car (audio-yin-pitch (vowel-slow [3000:6000]) sr 70.0 400.0)))

;; Phase Vocoder Pitch Shift (-4 semitones: 140 Hz -> ~111.1 Hz)
(define vowel-pvoc-dn4  (audio-normalize (audio-pitch-shift vowel-orig sr -4.0 'phase-vocoder) 0.85))
(define f0-pvoc         (car (audio-yin-pitch (vowel-pvoc-dn4 [2000:4048]) sr 60.0 400.0)))

(println (format "  Original vowel   : YIN F0 = ~a Hz | Cepstral F0 = ~a Hz | LPC Formants = ~a Hz"
                 (fmt1 f0-yin) (fmt1 f0-ceps) (map fmt1 formants-orig)))
(println (format "  TD-PSOLA (+5 st) : YIN F0 = ~a Hz (target ~a Hz) | Formants preserved = ~a Hz"
                 (fmt1 f0-psola) (fmt1 (* f0-orig (** 2.0 (/ 5.0 12.0)))) (map fmt1 formants-psola)))
(println (format "  TD-PSOLA (1.4x)  : YIN F0 = ~a Hz | samples ~a -> ~a"
                 (fmt1 f0-slow) (vowel-orig 'numel) (vowel-slow 'numel)))
(println (format "  PhaseVoc (-4 st) : YIN F0 = ~a Hz (target ~a Hz)"
                 (fmt1 f0-pvoc) (fmt1 (* f0-orig (** 2.0 (/ -4.0 12.0))))))

;; Save WAV outputs
(audio-save! arpeggio        sr "/tmp/litorch_audio_arpeggio.wav")
(audio-save! arp-reverb      sr "/tmp/litorch_audio_reverb.wav")
(audio-save! vowel-orig      sr "/tmp/litorch_audio_vowel.wav")
(audio-save! vowel-psola-up5 sr "/tmp/litorch_audio_psola_up5.wav")
(audio-save! vowel-pvoc-dn4  sr "/tmp/litorch_audio_pvoc_dn4.wav")
(println "\nSaved WAV files to /tmp/litorch_audio_*.wav")

;; ---- Part C: Interactive Qt 6 DSP Visualizer & Playback UI ----
(define app (Application))

(define-class AudioDemoWindow (Window)
  (fields cqt-canvas lpc-plot ceps-plot status-lbl)
  (constructor ()
    (super 'init "LiTorch — Audio & Speech DSP Studio (lib/audio.scm)" 900 620)
    (setq cqt-canvas (Canvas 860 220)
          lpc-plot   (PlotCanvas 420 200)
          ceps-plot  (PlotCanvas 420 200)
          status-lbl (Label (format "Orig F0=~a Hz | PSOLA(+5st)=~a Hz | PhaseVoc(-4st)=~a Hz | Formants=~a Hz"
                                    (fmt1 f0-yin) (fmt1 f0-psola) (fmt1 f0-pvoc) (map fmt1 formants-orig))))

    (cqt-canvas 'set-min-size! 820 200)
    (lpc-plot   'set-min-size! 400 180)
    (ceps-plot  'set-min-size! 400 180)

    ;; Render Time-Domain CQT scalogram
    (cqt-canvas 'set-tensor! (img-to-uint8 (img-resize cqt-img 220 860 'bilinear)) #f)
    (cqt-canvas 'draw-rect 0 0 860 24 '(8 12 20 190) #f 0.0)
    (cqt-canvas 'draw-text 10 17
                "Time-Domain Constant-Q Transform (A-Major Arpeggio: A3 -> C#4 -> E4 -> A4, 12 bins/oct, nn-conv1d)"
                "#e8f0ff" 10)

    ;; Plot LPC All-Pole Spectral Envelope (dB, 0..4 kHz)
    (let* ((mag-db (audio-db (cadr lpc-spec)))
           (sub-db ((mag-db [:128]) '->list))
           (f-ints (map (lambda (f) (inexact->exact (round f))) formants-orig)))
      (lpc-plot 'plot! sub-db "#ffd166"
                (format "LPC-18 Envelope (Formants ~a Hz)" f-ints)))

    ;; Plot Real Cepstrum (quefrency bins 15..200 -> pitch peak near sr/140 = 114 samples!)
    (let ((ceps-list ((ceps [15:200]) '->list)))
      (ceps-plot 'plot! ceps-list "#66e0ff"
                 (format "Real Cepstrum (q=15..200, Pitch Peak F0=~a Hz)" (fmt1 f0-ceps))))

    ;; Playback buttons
    (let* ((b-arp   (Button "Play Arpeggio"))
           (b-rev   (Button "Play + Reverb"))
           (b-vow   (Button "Play Vowel (140 Hz)"))
           (b-psola (Button "Play TD-PSOLA (+5 st)"))
           (b-slow  (Button "Play TD-PSOLA (1.4x)"))
           (b-pvoc  (Button "Play PhaseVoc (-4 st)"))
           (btn-row (HBox b-arp b-rev b-vow b-psola b-slow b-pvoc))
           (plots   (HBox lpc-plot ceps-plot))
           (root    (VBox status-lbl cqt-canvas plots btn-row)))
      (b-arp   'on-click (lambda () (audio-play arpeggio sr)))
      (b-rev   'on-click (lambda () (audio-play arp-reverb sr)))
      (b-vow   'on-click (lambda () (audio-play vowel-orig sr)))
      (b-psola 'on-click (lambda () (audio-play vowel-psola-up5 sr)))
      (b-slow  'on-click (lambda () (audio-play vowel-slow sr)))
      (b-pvoc  'on-click (lambda () (audio-play vowel-pvoc-dn4 sr)))

      (btn-row 'set-spacing! 6)
      (plots   'set-spacing! 10)
      (root    'set-spacing! 8)
      (root    'set-margins! 10)
      (self 'set-layout! root))))

(define win (AudioDemoWindow))
(win 'show)

(cond
  ((member "--smoke-test" *args*)
   ((field win 'cqt-canvas) 'save! "/tmp/litorch_audio_cqt.png")
   ((field win 'lpc-plot)   'save! "/tmp/litorch_audio_lpc.png")
   ((field win 'ceps-plot)  'save! "/tmp/litorch_audio_ceps.png")
   (app 'process-events)
   (win 'close)
   (println "PASS: audio_demo.scm smoke test"))
  (*interactive*
   (println "REPL live: try (audio-play vowel-psola-up5 sr) or inspect `cqt-spec`, `lpc-a`, `ceps`"))
  (else
   (app 'run)))
