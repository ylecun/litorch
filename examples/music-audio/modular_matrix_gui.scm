;; examples/music-audio/modular_matrix_gui.scm — "MatrixRack" VCS3 / Arturia MatrixBrute Eurorack GUI
;;
;; Interactive Qt 6 GUI for LiTorch's Differentiable Eurorack Modular Synthesizer (`lib/modular.scm`):
;;   - 12 x 14 Illuminated EMS VCS3 / Arturia MatrixBrute Pin Matrix with continuous bipolar
;;     attenuverter gains (-1.00 .. +1.00):
;;       * Left-click a pad to select & toggle (+1.0 / +0.5 / -0.5 / 0.0)
;;       * Left-drag vertically on any pad to smoothly dial bipolar gain (-1.00 .. +1.00)
;;       * Right-click any pad to instantly clear the pin
;;       * Use the MatrixBrute "Mod Amount" slider & buttons for precision editing
;;   - Real-time PipeWire/ALSA audio output (`AudioOut` async ring buffer) + ALSA/PipeWire MIDI In
;;   - Full Eurorack module controls (VCO1, VCO2, Wavefolder, RingMod, SVF, Moog Ladder,
;;     ADSR, LFO, Clock/S&H/Quantizer/Slew, DelayFX, ReverbFX)
;;   - 6 Instant Matrix Presets, Live CRT Oscilloscope, Playable 2-Octave Keyboard, and
;;     live Differentiable Autograd sound-matching right from the front panel!
;;
;; Usage:
;;   ./litorch examples/music-audio/modular_matrix_gui.scm                      ; live Qt 6 synth + PipeWire/ALSA
;;   ./litorch examples/music-audio/modular_matrix_gui.scm --match target.wav   ; preload external WAV for Autograd Match
;;   ./litorch examples/music-audio/modular_matrix_gui.scm --smoke-test         ; headless verification + matrix PNG

(import "modular")
(import "music")
(import "audio")
(import "gui")

(define *smoke?* (and (member "--smoke-test" *args*) #t))
(define *audio-dev* (if *smoke?* "null" "default"))
(define *match-wav-arg*
  (let loop ((xs *args*))
    (cond ((or (null? xs) (null? (cdr xs))) #f)
          ((string=? (car xs) "--match") (cadr xs))
          (else (loop (cdr xs))))))

;; ==================== 12 x 14 MatrixBrute Routing Definition ====================

;; 12 Rows: (short-label mod-name out-jack)
(define *matrix-rows*
  (vector
    (list "VCO1:saw"  'vco1  'saw)
    (list "VCO1:sq"   'vco1  'square)
    (list "VCO2:sin"  'vco2  'sine)
    (list "Noise:wht" 'noise 'white)
    (list "RingMod"   'ring  'out)
    (list "WaveFold"  'fold  'out)
    (list "SVF:lp"    'svf   'lp)
    (list "Ladder"    'lad   'out)
    (list "LFO:sin"   'lfo   'sine)
    (list "LFO:uni"   'lfo   'uni)
    (list "ADSR:env"  'adsr  'out)
    (list "S&H->Qnt"  'slew  'out)))

;; 14 Cols: (short-label mod-name in-jack)
(define *matrix-cols*
  (vector
    (list "O1:v/o"  'vco1 'v/oct)
    (list "O1:fm"   'vco1 'fm)
    (list "O1:pw"   'vco1 'pw)
    (list "O2:v/o"  'vco2 'v/oct)
    (list "O2:fm"   'vco2 'fm)
    (list "Rng:X"   'ring 'x)
    (list "Rng:Y"   'ring 'y)
    (list "Fld:in"  'fold 'in)
    (list "SVF:in"  'svf  'in)
    (list "SVF:ct"  'svf  'cutoff)
    (list "Lad:in"  'lad  'in)
    (list "Lad:ct"  'lad  'cutoff)
    (list "VCA:in"  'vca  'in)
    (list "VCA:cv"  'vca  'cv)))

(define *n-rows* (vector-length *matrix-rows*))
(define *n-cols* (vector-length *matrix-cols*))

;; ==================== 6 Classic Modular Matrix Presets ====================
;; Each preset: (name auto-clock? knob-alist pin-list)
;;   pin-list entries: (row col gain)

(define *matrix-presets*
  (list
    ;; 0: Classic Moog Lead / Bass
    (list "1. Moog Ladder Lead" #t
          '((vco1-voct -0.5) (vco1-pw 0.45) (vco1-fm 0.25)
            (vco2-voct 0.083) (vco2-fm 0.20)
            (fold 2.0) (ring 1.2)
            (svf-cut 900.0) (svf-q 1.6)
            (lad-cut 420.0) (lad-res 0.48) (lad-drv 2.0)
            (atk 0.006) (dec 0.16) (sus 0.35) (rel 0.18)
            (lfo-rate 4.2) (bpm 128.0) (slew 0.012)
            (dly-ms 230.0) (dly-fb 0.38) (dly-mix 0.25) (rev-mix 0.22) (vol 0.80))
          '((0 10 0.85)   ;; VCO1:saw -> Lad:in
            (1 10 0.35)   ;; VCO1:sq  -> Lad:in
            (7 12 1.00)   ;; Ladder   -> VCA:in
            (10 13 1.00)  ;; ADSR:env -> VCA:cv
            (10 11 0.65)  ;; ADSR:env -> Lad:cut
            (8  2  0.40)  ;; LFO:sin  -> O1:pw
            (11 0  0.80)));; S&H->Qnt -> O1:v/o

    ;; 1: West-Coast Buchla Wavefolder + S&H Generative
    (list "2. Buchla West-Coast" #t
          '((vco1-voct -0.25) (vco1-pw 0.5) (vco1-fm 0.35)
            (vco2-voct 0.333) (vco2-fm 0.25)
            (fold 3.8) (ring 1.3)
            (svf-cut 780.0) (svf-q 2.4)
            (lad-cut 650.0) (lad-res 0.35) (lad-drv 1.5)
            (atk 0.004) (dec 0.14) (sus 0.15) (rel 0.18)
            (lfo-rate 0.65) (bpm 142.0) (slew 0.015)
            (dly-ms 210.0) (dly-fb 0.45) (dly-mix 0.35) (rev-mix 0.32) (vol 0.82))
          '((11 0  1.00)  ;; S&H->Qnt -> O1:v/o
            (11 3  1.00)  ;; S&H->Qnt -> O2:v/o
            (0  7  0.90)  ;; VCO1:saw -> Fold:in
            (5  8  0.85)  ;; WaveFold -> SVF:in
            (6  12 1.00)  ;; SVF:lp   -> VCA:in
            (10 13 1.00)  ;; ADSR:env -> VCA:cv
            (10 9  0.60)  ;; ADSR:env -> SVF:cut
            (9  9  0.35)));; LFO:uni  -> SVF:cut

    ;; 2: EMS VCS3 Ring-Mod Sci-Fi Bells
    (list "3. VCS3 Ring-Mod Sci-Fi" #t
          '((vco1-voct 0.0) (vco1-pw 0.5) (vco1-fm 0.3)
            (vco2-voct 0.583) (vco2-fm 0.3)
            (fold 2.2) (ring 1.6)
            (svf-cut 1200.0) (svf-q 3.5)
            (lad-cut 1400.0) (lad-res 0.55) (lad-drv 1.4)
            (atk 0.003) (dec 0.26) (sus 0.10) (rel 0.35)
            (lfo-rate 3.1) (bpm 112.0) (slew 0.025)
            (dly-ms 290.0) (dly-fb 0.52) (dly-mix 0.42) (rev-mix 0.48) (vol 0.82))
          '((11 0  0.90)  ;; S&H->Qnt -> O1:v/o
            (0  5  0.80)  ;; VCO1:saw -> Ring:X
            (2  6  0.95)  ;; VCO2:sin -> Ring:Y
            (8  3  0.35)  ;; LFO:sin  -> O2:v/o (sweep ring carrier!)
            (4  8  0.95)  ;; RingMod  -> SVF:in
            (6  12 1.00)  ;; SVF:lp   -> VCA:in
            (10 13 1.00)  ;; ADSR:env -> VCA:cv
            (9  9  0.45)));; LFO:uni  -> SVF:cut

    ;; 3: Cross-FM Metallic Feedback
    (list "4. Cross-FM Feedback" #t
          '((vco1-voct -0.4) (vco1-pw 0.5) (vco1-fm 0.55)
            (vco2-voct 0.417) (vco2-fm 0.45)
            (fold 2.6) (ring 1.2)
            (svf-cut 1100.0) (svf-q 2.0)
            (lad-cut 620.0) (lad-res 0.58) (lad-drv 1.9)
            (atk 0.004) (dec 0.18) (sus 0.25) (rel 0.22)
            (lfo-rate 1.8) (bpm 124.0) (slew 0.008)
            (dly-ms 185.0) (dly-fb 0.40) (dly-mix 0.30) (rev-mix 0.30) (vol 0.78))
          '((11 0  0.85)  ;; S&H->Qnt -> O1:v/o
            (2  1  0.65)  ;; VCO2:sin -> O1:fm
            (0  4 -0.45)  ;; VCO1:saw -> O2:fm (inverted Cross-FM feedback!)
            (0  10 0.80)  ;; VCO1:saw -> Lad:in
            (7  12 1.00)  ;; Ladder   -> VCA:in
            (10 13 1.00)  ;; ADSR:env -> VCA:cv
            (10 11 0.55)));; ADSR:env -> Lad:cut

    ;; 4: Acid Resonant Ladder Sequencer
    (list "5. Acid Ladder 303" #t
          '((vco1-voct -1.0) (vco1-pw 0.35) (vco1-fm 0.15)
            (vco2-voct -1.0) (vco2-fm 0.15)
            (fold 1.8) (ring 1.0)
            (svf-cut 800.0) (svf-q 2.0)
            (lad-cut 220.0) (lad-res 0.84) (lad-drv 3.4)
            (atk 0.002) (dec 0.12) (sus 0.08) (rel 0.10)
            (lfo-rate 0.5) (bpm 138.0) (slew 0.022)
            (dly-ms 163.0) (dly-fb 0.38) (dly-mix 0.26) (rev-mix 0.18) (vol 0.82))
          '((11 0  1.00)  ;; S&H->Qnt -> O1:v/o
            (0  10 0.95)  ;; VCO1:saw -> Lad:in
            (1  10 0.25)  ;; VCO1:sq  -> Lad:in
            (7  12 1.00)  ;; Ladder   -> VCA:in
            (10 13 1.00)  ;; ADSR:env -> VCA:cv
            (10 11 0.85)  ;; ADSR:env -> Lad:cut
            (9  11 0.25)));; LFO:uni  -> Lad:cut

    ;; 5: Deep Ambient Space Drone (Continuous)
    (list "6. Space Drone Matrix" #f
          '((vco1-voct -1.0) (vco1-pw 0.42) (vco1-fm 0.20)
            (vco2-voct -0.417) (vco2-fm 0.15)
            (fold 2.5) (ring 1.1)
            (svf-cut 540.0) (svf-q 3.2)
            (lad-cut 380.0) (lad-res 0.62) (lad-drv 1.6)
            (atk 0.35) (dec 0.50) (sus 0.85) (rel 0.80)
            (lfo-rate 0.25) (bpm 90.0) (slew 0.08)
            (dly-ms 340.0) (dly-fb 0.62) (dly-mix 0.48) (rev-mix 0.58) (vol 0.78))
          '((0  10 0.65)  ;; VCO1:saw -> Lad:in
            (2  8  0.55)  ;; VCO2:sin -> SVF:in
            (3  8  0.20)  ;; Noise    -> SVF:in
            (6  12 0.55)  ;; SVF:lp   -> VCA:in
            (7  12 0.65)  ;; Ladder   -> VCA:in
            (9  9  0.45)  ;; LFO:uni  -> SVF:cut
            (8  11 -0.35) ;; LFO:sin  -> Lad:cut (inverted opposite sweep!)
            (8  2  0.55)  ;; LFO:sin  -> O1:pw
            (9  13 0.85)))));; LFO:uni -> VCA:cv (self-breathing drone!)

;; ==================== Color & Drawing Helpers ====================

(define (pin-rgb-hex gain)
  ;; MatrixBrute LED palette: positive = amber/orange/gold, negative = electric cyan/blue, 0 = dark socket
  (let* ((a (min 1.0 (abs gain)))
         (hex-byte (lambda (v)
                     (let* ((n (max 0 (min 255 (inexact->exact (round v)))))
                            (hi (// n 16))
                            (lo (% n 16))
                            (digits "0123456789abcdef"))
                       (string-append (substring digits hi (+ hi 1))
                                      (substring digits lo (+ lo 1)))))))
    (cond
      ((< a 0.02) "#181c24")
      ((> gain 0.0)
       ;; Warm red -> amber -> bright gold as gain goes 0 -> +1
       (let ((r (+ 110 (* 145 a)))
             (g (+ 35  (* 165 (* a a))))
             (b (+ 15  (* 40 a))))
         (string-append "#" (hex-byte r) (hex-byte g) (hex-byte b))))
      (else
       ;; Deep blue -> electric cyan as gain goes 0 -> -1
       (let ((r (+ 18  (* 42 a)))
             (g (+ 65  (* 165 a)))
             (b (+ 130 (* 125 a))))
         (string-append "#" (hex-byte r) (hex-byte g) (hex-byte b)))))))

(define (fmt2 x)
  (let* ((r (/ (round (* x 100.0)) 100.0))
         (sign (if (> r 0.0) "+" "")))
    (string-append sign (number->string r))))

;; ==================== Main Qt 6 MatrixRack Window ====================

(define app  (Application))
(define out  (AudioOut *audio-dev* 48000 1 512 #t)) ;; Async ring-buffer thread for glitch-free GUI
(define midi (MidiPort "MatrixRack" "MIDI"))
(define *sr* (exact->inexact (out 'sample-rate)))

;; Build the differentiable Eurorack `Rack`
(define rack (Rack *sr*))
(define mod-clk   (rack 'add! 'clk   (Clock 128.0 4.0 *sr*)))
(define mod-noise (rack 'add! 'noise (NoiseGen 1.0 *sr*)))
(define mod-sh    (rack 'add! 'sh    (SampleAndHold)))
(define mod-atten (rack 'add! 'atten (Attenuverter 1.35 -0.35)))
(define mod-quant (rack 'add! 'quant (Quantizer 'minor-pentatonic 0.0)))
(define mod-slew  (rack 'add! 'slew  (SlewLimiter 0.012 0.012 *sr*)))
(define mod-midi  (rack 'add! 'midi  (MidiToCV)))
(define mod-vco1  (rack 'add! 'vco1  (VCO 0.0 'saw 0.5 0.25 *sr*)))
(define mod-vco2  (rack 'add! 'vco2  (VCO 0.583 'sine 0.5 0.20 *sr*)))
(define mod-ring  (rack 'add! 'ring  (RingMod 1.2 1.0)))
(define mod-fold  (rack 'add! 'fold  (Wavefolder 2.2 0.0 1.0)))
(define mod-lfo   (rack 'add! 'lfo   (LFO 2.0 1.0 'sine *sr*)))
(define mod-svf   (rack 'add! 'svf   (SVF 900.0 1.8 'lp *sr*)))
(define mod-lad   (rack 'add! 'lad   (LadderFilter 500.0 0.45 1.8 *sr*)))
(define mod-adsr  (rack 'add! 'adsr  (ADSR 0.006 0.16 0.35 0.18 *sr*)))
(define mod-vca   (rack 'add! 'vca   (VCA 0.8 0.0 #f)))
(define mod-dly   (rack 'add! 'dly   (DelayFX 220.0 0.38 0.25 600.0 *sr*)))
(define mod-rev   (rack 'add! 'rev   (ReverbFX 0.68 0.25 *sr*)))

;; Fixed internal backbone cables (always active underneath the pin matrix)
(define (install-backbone-cables! auto-clock?)
  ;; Clocked generative S&H -> Atten -> Quantizer -> Slew chain
  (rack 'patch! 'noise 'white 'sh    'in   1.0)
  (rack 'patch! 'clk   'trig  'sh    'trig 1.0)
  (rack 'patch! 'sh    'out   'atten 'in   1.0)
  (rack 'patch! 'atten 'out   'quant 'in   1.0)
  (rack 'patch! 'quant 'out   'slew  'in   1.0)
  ;; MIDI keyboard always transposes VCO1/VCO2 & triggers ADSR (plus Clock gate when auto-clock? is on)
  (rack 'patch! 'midi  'v/oct 'vco1  'v/oct 1.0)
  (rack 'patch! 'midi  'v/oct 'vco2  'v/oct 1.0)
  (rack 'patch! 'midi  'gate  'adsr  'gate  1.0)
  (when auto-clock?
    (rack 'patch! 'clk 'gate 'adsr 'gate 1.0))
  ;; Output bus: VCA -> Delay -> Reverb
  (rack 'patch! 'vca 'out 'dly 'in 1.0)
  (rack 'patch! 'dly 'out 'rev 'in 1.0))

;; Computer keyboard -> semitone map & piano layout
(define *kbd-map*
  '((a . 0) (w . 1) (s . 2) (e . 3) (d . 4) (f . 5) (t . 6)
    (g . 7) (y . 8) (h . 9) (u . 10) (j . 11) (k . 12)
    (o . 13) (l . 14) (p . 15)))
(define *white-offsets* '(0 2 4 5 7 9 11 12 14 16 17 19 21 23 24))
(define *black-specs*
  '((1 . 0.65) (3 . 1.65) (6 . 3.65) (8 . 4.65) (10 . 5.65)
    (13 . 7.65) (15 . 8.65) (18 . 10.65) (20 . 11.65) (22 . 12.65)))

(define-class MatrixRackWindow (Window)
  (fields (pins (make-vector (* *n-rows* *n-cols*) 0.0))
          (sel-r 10) (sel-c 11) ;; Default selected pin: ADSR:env -> Lad:cut
          (drag-pin? #f) (drag-y0 0.0) (drag-g0 0.0)
          (auto-clock? #t)
          (ui-sync? #f)
          (octave-base 48)
          (mouse-note #f)
          (held-notes '())
          (midi-in-ports '())
          (last-buf (tensor-zeros '(512) 'dtype 'float32))
          (scope-tick 0)
          (master-vol 0.80)
          ;; Autograd Match target audio state (at *match-sr* = 16000 Hz, N = 4096 = 0.256 s)
          (match-sr 16000.0)
          (match-len 4096)
          (target-wav #f)
          (target-label "Built-in Reference Synth")
          (target-f0 #f)
          ;; Widgets
          cb-preset cb-midi-in cb-match-mode chk-clock lbl-status lbl-target lbl-pin sl-pin-gain
          mat-cv scope-cv kbd-cv audio-timer
          sl-o1-oct sl-o1-pw sl-o1-fm sl-o2-oct sl-fold sl-ring
          sl-svf-cut sl-svf-q sl-lad-cut sl-lad-res sl-lad-drv
          sl-atk sl-dec sl-sus sl-rel sl-lfo sl-bpm sl-slew
          sl-dly-ms sl-dly-fb sl-dly-mix sl-rev-mix sl-vol)

  (constructor ()
    (super 'init "LiTorch MatrixRack — Differentiable Eurorack + VCS3 / MatrixBrute Pin Matrix" 1220 790)
    (self 'set-style!
          "QWidget { background: #10131a; color: #e2e8f0; font-family: sans-serif; font-size: 12px; }
           QPushButton { background: #1e2430; border: 1px solid #334155; border-radius: 5px; padding: 4px 10px; color: #f8fafc; }
           QPushButton:hover { background: #2d3748; border-color: #f59e0b; }
           QComboBox { background: #181d27; border: 1px solid #334155; border-radius: 4px; padding: 3px 6px; color: #f8fafc; }
           QSlider::groove:horizontal { height: 6px; background: #1e2532; border-radius: 3px; }
           QSlider::handle:horizontal { background: #f59e0b; width: 12px; margin: -4px 0; border-radius: 6px; }")

    (define (wrap-box lay)
      (let ((w (Widget))) (w 'set-layout! lay) w))

    (define (make-knob title minv maxv initv on-fn)
      (let* ((box (VBox))
             (lbl (Label title))
             (sl  (Slider minv maxv initv)))
        (lbl 'set-style! "font-size: 10px; color: #94a3b8;")
        (sl 'on-change (lambda (v) (when (not ui-sync?) (on-fn v))))
        (box 'set-spacing! 1)
        (box 'set-margins! 2 1 2 1)
        (box 'add lbl)
        (box 'add sl)
        (list (wrap-box box) sl)))

    ;; ---- TOP BAR (Presets + MIDI) + SECOND BAR (Autograd Sound-Match Studio) ----
    (let* ((top-bar   (HBox))
           (match-bar (HBox))
           (brand     (Label "MATRIXRACK  [Differentiable Eurorack]"))
           (btn-patch (Button "Patch MIDI In"))
           (btn-ref   (Button "Refresh"))
           (btn-panic (Button "Panic"))
           (btn-wav   (Button "Load Target WAV..."))
           (btn-mic   (Button "Record Mic (0.5s)"))
           (btn-prev  (Button "Preview Target"))
           (btn-opt   (Button "Autograd Match!")))
      (brand     'set-style! "font-size: 15px; font-weight: bold; color: #f59e0b; padding-right: 8px;")
      (btn-opt   'set-style! "background: #1d4ed8; border: 1px solid #60a5fa; font-weight: bold;")
      (btn-mic   'set-style! "background: #581c87; border: 1px solid #a855f7;")
      (btn-panic 'set-style! "background: #7f1d1d; border: 1px solid #ef4444; font-weight: bold;")

      (setq cb-preset     (apply ComboBox (map car *matrix-presets*))
            cb-midi-in    (ComboBox)
            cb-match-mode (ComboBox "Optimize: Modules + Full 12x14 Matrix"
                                    "Optimize: Active Patch Knobs Only")
            chk-clock     (CheckBox "Auto-Clock Gate")
            lbl-target    (Label "Target: Built-in Reference Synth")
            lbl-status    (Label (format "ALSA/PipeWire MIDI ~a:~a | Click/Drag matrix pads to patch & dial bipolar gain (-1..+1)"
                                         (car (midi 'address)) (cadr (midi 'address)))))
      (lbl-target 'set-style! "font-family: monospace; font-size: 11px; color: #38bdf8; padding-left: 6px;")
      (lbl-status 'set-style! "font-size: 11px; color: #94a3b8;")

      (cb-preset 'on-change (lambda (i _) (when (not ui-sync?) (self 'load-preset! i))))
      (chk-clock 'on-toggle (lambda (b)
                              (when (not ui-sync?)
                                (setq auto-clock? b)
                                (self 'rebuild-rack-cables!))))
      (btn-patch 'on-click (lambda () (self 'connect-selected-midi!)))
      (btn-ref   'on-click (lambda () (self 'refresh-midi-ports!)))
      (btn-wav   'on-click (lambda ()
                             (let ((p (self 'open-file-dialog "Load Target WAV Audio" "" "WAV Audio (*.wav);;All Files (*)")))
                               (when (and (string? p) (> (string-length p) 0))
                                 (self 'load-target-wav! p)))))
      (btn-mic   'on-click (lambda () (self 'record-target-mic!)))
      (btn-prev  'on-click (lambda () (self 'preview-target!)))
      (btn-opt   'on-click (lambda () (self 'run-live-autograd-match!)))
      (btn-panic 'on-click (lambda ()
                             (rack 'reset!)
                             (setq held-notes '() mouse-note #f)
                             (self 'draw-keyboard!)))

      (top-bar 'set-spacing! 6)
      (top-bar 'add brand)
      (top-bar 'add (Label "Preset:"))
      (top-bar 'add cb-preset)
      (top-bar 'add chk-clock)
      (top-bar 'add (Label "MIDI In:"))
      (top-bar 'add cb-midi-in)
      (top-bar 'add btn-patch)
      (top-bar 'add btn-ref)
      (top-bar 'add btn-panic)

      (match-bar 'set-spacing! 6)
      (match-bar 'add (Label "Sound Match:"))
      (match-bar 'add btn-wav)
      (match-bar 'add btn-mic)
      (match-bar 'add btn-prev)
      (match-bar 'add cb-match-mode)
      (match-bar 'add btn-opt)
      (match-bar 'add lbl-target 1)

      ;; ---- LEFT COLUMN: 12x14 Illuminated VCS3 / MatrixBrute Pin Matrix + Mod Amount Bar ----
      (let* ((left-col (VBox))
             (mat-hdr  (Label "VCS3 / MATRIXBRUTE PIN MATRIX  (Left-Click: Toggle | Vertical Drag: Dial Gain | Right-Click: Clear)"))
             (pin-bar  (HBox))
             (btn-p10  (Button "+1.0"))
             (btn-p05  (Button "+0.5"))
             (btn-p00  (Button "0.0"))
             (btn-m05  (Button "-0.5"))
             (btn-inv  (Button "Invert"))
             (btn-clr  (Button "Clear Matrix")))
        (mat-hdr 'set-style! "font-weight: bold; color: #fbbf24; font-size: 11px;")
        (setq mat-cv      (Canvas 670 470)
              lbl-pin     (Label "Pin: ADSR:env -> Lad:ct (+0.65)")
              sl-pin-gain (Slider -100 100 65))
        (lbl-pin 'set-style! "font-family: monospace; font-weight: bold; color: #38bdf8; min-width: 225px;")

        ;; Matrix Canvas mouse interaction (click to select/cycle, vertical drag to dial gain, right-click to clear)
        (mat-cv 'on-mouse-press
          (lambda (x y btn)
            (let ((rc (self 'xy->cell x y)))
              (when rc
                (let* ((r (car rc)) (c (cadr rc))
                       (cur (self 'get-pin r c)))
                  (if (= btn 2) ;; Right-click clears pin immediately
                      (begin
                        (setq sel-r r sel-c c drag-pin? #f)
                        (self 'set-pin! r c 0.0))
                      (begin
                        (if (and (= r sel-r) (= c sel-c))
                            ;; Clicking already-selected cell cycles quick values
                            (let ((nxt (cond ((< (abs cur) 0.02) 1.0)
                                             ((> cur 0.75)       0.5)
                                             ((> cur 0.02)      -0.5)
                                             (else               0.0))))
                              (self 'set-pin! r c nxt))
                            (begin
                              (setq sel-r r sel-c c)
                              (when (< (abs cur) 0.02)
                                (self 'set-pin! r c 0.75))))
                        (setq drag-pin? #t drag-y0 y drag-g0 (self 'get-pin sel-r sel-c))
                        (self 'sync-pin-bar!)
                        (self 'draw-matrix!))))))))

        (mat-cv 'on-mouse-move
          (lambda (x y btns)
            (when drag-pin?
              (let* ((dy (- drag-y0 y))
                     (g  (max -1.0 (min 1.0 (+ drag-g0 (/ dy 90.0)))))
                     (gr (/ (round (* g 20.0)) 20.0)))
                (when (> (abs (- y drag-y0)) 4.0)
                  (self 'set-pin! sel-r sel-c gr))))))

        (mat-cv 'on-mouse-release
          (lambda (x y btn)
            (setq drag-pin? #f)))

        ;; Selected Pin "Mod Amount" slider & quick-set buttons
        (sl-pin-gain 'on-change
          (lambda (v)
            (when (not ui-sync?)
              (self 'set-pin! sel-r sel-c (/ v 100.0)))))
        (btn-p10 'on-click (lambda () (self 'set-pin! sel-r sel-c  1.0)))
        (btn-p05 'on-click (lambda () (self 'set-pin! sel-r sel-c  0.5)))
        (btn-p00 'on-click (lambda () (self 'set-pin! sel-r sel-c  0.0)))
        (btn-m05 'on-click (lambda () (self 'set-pin! sel-r sel-c -0.5)))
        (btn-inv 'on-click (lambda () (self 'set-pin! sel-r sel-c (- (self 'get-pin sel-r sel-c)))))
        (btn-clr 'on-click (lambda ()
                             (for* (i 0 (* *n-rows* *n-cols*)) (vector-set! pins i 0.0))
                             (self 'rebuild-rack-cables!)
                             (self 'sync-pin-bar!)
                             (self 'draw-matrix!)))

        (pin-bar 'set-spacing! 5)
        (pin-bar 'add lbl-pin)
        (pin-bar 'add sl-pin-gain 1)
        (pin-bar 'add btn-p10)
        (pin-bar 'add btn-p05)
        (pin-bar 'add btn-p00)
        (pin-bar 'add btn-m05)
        (pin-bar 'add btn-inv)
        (pin-bar 'add btn-clr)

        (left-col 'set-spacing! 5)
        (left-col 'add mat-hdr)
        (left-col 'add mat-cv)
        (left-col 'add pin-bar)

        ;; ---- RIGHT COLUMN: Compact Eurorack Module Controls + Oscilloscope ----
        (let* ((right-col (VBox))
               (hdr-mods  (Label "EURORACK MODULE PARAMETERS (All Differentiable PyTorch Tensors)"))
               (g-mods    (Grid))
               (k-o1o (make-knob "VCO1 Pitch (V/Oct)" -200 200 -50 (lambda (v) (mod-vco1 'set-param! 'voct (/ v 100.0)))))
               (k-o1p (make-knob "VCO1 Pulse Width"    10  90  50 (lambda (v) (mod-vco1 'set-param! 'pw   (/ v 100.0)))))
               (k-o1f (make-knob "VCO1 FM Depth"        0 100  25 (lambda (v) (mod-vco1 'set-param! 'fm-amt (/ v 100.0)))))
               (k-o2o (make-knob "VCO2 Pitch (V/Oct)" -200 200  58 (lambda (v) (mod-vco2 'set-param! 'voct (/ v 100.0)))))
               (k-fld (make-knob "Wavefolder Depth"    50 800 220 (lambda (v) (mod-fold 'set-param! 'fold (/ v 100.0)))))
               (k-rng (make-knob "RingMod Drive"       50 400 120 (lambda (v) (mod-ring 'set-param! 'drive (/ v 100.0)))))
               (k-sc  (make-knob "SVF Cutoff (Log)"     0 100  55 (lambda (v) (mod-svf  'set-param! 'cutoff-voct (+ -3.0 (* 0.09 v))))))
               (k-sq  (make-knob "SVF Resonance Q"     50 1000 180 (lambda (v) (mod-svf 'set-param! 'q (/ v 100.0)))))
               (k-lc  (make-knob "Moog Ladder Cutoff"   0 100  45 (lambda (v) (mod-lad  'set-param! 'cutoff-voct (+ -3.0 (* 0.09 v))))))
               (k-lr  (make-knob "Moog Ladder Res"      0  95  45 (lambda (v) (mod-lad  'set-param! 'res (/ v 100.0)))))
               (k-ld  (make-knob "Moog Ladder Drive"   50 450 180 (lambda (v) (mod-lad  'set-param! 'drive (/ v 100.0)))))
               (k-atk (make-knob "ADSR Attack"          1 100   6 (lambda (v) (mod-adsr 'set-param! 'attack (/ v 1000.0)))))
               (k-dec (make-knob "ADSR Decay"           5 100  16 (lambda (v) (mod-adsr 'set-param! 'decay  (/ v 100.0)))))
               (k-sus (make-knob "ADSR Sustain"         0 100  35 (lambda (v) (mod-adsr 'set-param! 'sustain (/ v 100.0)))))
               (k-rel (make-knob "ADSR Release"         5 120  18 (lambda (v) (mod-adsr 'set-param! 'release (/ v 100.0)))))
               (k-lfo (make-knob "LFO Rate (Hz)"        1 150  20 (lambda (v) (mod-lfo  'set-param! 'rate (/ v 10.0)))))
               (k-bpm (make-knob "Clock BPM"           60 220 128 (lambda (v) (set-field! mod-clk 'bpm (exact->inexact v)))))
               (k-slw (make-knob "Slew / Glide"         1 100  12 (lambda (v)
                                                                    (let ((s (/ v 1000.0)))
                                                                      (mod-slew 'set-param! 'rise s)
                                                                      (mod-slew 'set-param! 'fall s)))))
               (k-dms (make-knob "Delay Time (ms)"     20 550 220 (lambda (v) (mod-dly 'set-param! 'time-ms (exact->inexact v)))))
               (k-dfb (make-knob "Delay Feedback"       0  88  38 (lambda (v) (mod-dly 'set-param! 'feedback (/ v 100.0)))))
               (k-dmx (make-knob "Delay Mix"            0  90  25 (lambda (v) (mod-dly 'set-param! 'mix (/ v 100.0)))))
               (k-rmx (make-knob "Reverb Mix"           0  90  25 (lambda (v) (mod-rev 'set-param! 'mix (/ v 100.0)))))
               (k-vol (make-knob "Master Output"        0 120  80 (lambda (v) (setq master-vol (/ v 100.0))))))
          (hdr-mods 'set-style! "font-weight: bold; color: #38bdf8; font-size: 11px;")
          (setq sl-o1-oct (cadr k-o1o) sl-o1-pw (cadr k-o1p) sl-o1-fm (cadr k-o1f)
                sl-o2-oct (cadr k-o2o) sl-fold  (cadr k-fld) sl-ring  (cadr k-rng)
                sl-svf-cut (cadr k-sc) sl-svf-q (cadr k-sq)
                sl-lad-cut (cadr k-lc) sl-lad-res (cadr k-lr) sl-lad-drv (cadr k-ld)
                sl-atk (cadr k-atk) sl-dec (cadr k-dec) sl-sus (cadr k-sus) sl-rel (cadr k-rel)
                sl-lfo (cadr k-lfo) sl-bpm (cadr k-bpm) sl-slew (cadr k-slw)
                sl-dly-ms (cadr k-dms) sl-dly-fb (cadr k-dfb) sl-dly-mix (cadr k-dmx)
                sl-rev-mix (cadr k-rmx) sl-vol (cadr k-vol))

          (g-mods 'add-at (car k-o1o) 0 0) (g-mods 'add-at (car k-o1p) 0 1) (g-mods 'add-at (car k-o1f) 0 2)
          (g-mods 'add-at (car k-o2o) 1 0) (g-mods 'add-at (car k-fld) 1 1) (g-mods 'add-at (car k-rng) 1 2)
          (g-mods 'add-at (car k-sc)  2 0) (g-mods 'add-at (car k-sq)  2 1) (g-mods 'add-at (car k-lc)  2 2)
          (g-mods 'add-at (car k-lr)  3 0) (g-mods 'add-at (car k-ld)  3 1) (g-mods 'add-at (car k-lfo) 3 2)
          (g-mods 'add-at (car k-atk) 4 0) (g-mods 'add-at (car k-dec) 4 1) (g-mods 'add-at (car k-sus) 4 2)
          (g-mods 'add-at (car k-rel) 5 0) (g-mods 'add-at (car k-bpm) 5 1) (g-mods 'add-at (car k-slw) 5 2)
          (g-mods 'add-at (car k-dms) 6 0) (g-mods 'add-at (car k-dfb) 6 1) (g-mods 'add-at (car k-dmx) 6 2)
          (g-mods 'add-at (car k-rmx) 7 0) (g-mods 'add-at (car k-vol) 7 1 1 2)

          (setq scope-cv (Canvas 500 105))
          (right-col 'set-spacing! 5)
          (right-col 'add hdr-mods)
          (right-col 'add g-mods)
          (right-col 'add scope-cv)

          ;; ---- BOTTOM: Playable 2-Octave Keyboard ----
          (setq kbd-cv (Canvas 1190 95))
          (kbd-cv 'on-mouse-press
            (lambda (x y btn)
              (kbd-cv 'set-focus!)
              (let ((n (self 'xy->note x y)))
                (when n
                  (when mouse-note (self 'ui-note-off! mouse-note))
                  (setq mouse-note n)
                  (self 'ui-note-on! n 105)))))
          (kbd-cv 'on-mouse-move
            (lambda (x y btns)
              (when mouse-note
                (let ((n (self 'xy->note x y)))
                  (when (and n (not (= n mouse-note)))
                    (self 'ui-note-off! mouse-note)
                    (setq mouse-note n)
                    (self 'ui-note-on! n 105))))))
          (kbd-cv 'on-mouse-release
            (lambda (x y btn)
              (when mouse-note
                (self 'ui-note-off! mouse-note)
                (setq mouse-note #f))))
          (kbd-cv 'on-key-press
            (lambda (ksym)
              (cond
                ((eq? ksym 'z) (setq octave-base (max 24 (- octave-base 12))) (self 'draw-keyboard!))
                ((eq? ksym 'x) (setq octave-base (min 72 (+ octave-base 12))) (self 'draw-keyboard!))
                (else
                 (let ((p (assq ksym *kbd-map*)))
                   (when p (self 'ui-note-on! (+ octave-base (cdr p)) 102)))))))
          (kbd-cv 'on-key-release
            (lambda (ksym)
              (let ((p (assq ksym *kbd-map*)))
                (when p (self 'ui-note-off! (+ octave-base (cdr p)))))))

          ;; Assemble full window
          (let ((mid-row (HBox))
                (root    (VBox)))
            (mid-row 'set-spacing! 10)
            (mid-row 'add (wrap-box left-col) 6)
            (mid-row 'add (wrap-box right-col) 5)
            (root 'set-spacing! 5)
            (root 'set-margins! 8 6 8 6)
            (root 'add top-bar)
            (root 'add match-bar)
            (root 'add mid-row 1)
            (root 'add kbd-cv)
            (root 'add lbl-status)
            (self 'set-layout! root)))))

    (self 'refresh-midi-ports!)
    (self 'load-preset! 0)
    (self 'draw-scope!)
    (self 'draw-keyboard!)
    (kbd-cv 'set-focus!)

    ;; 8 ms real-time audio + MIDI timer
    (setq audio-timer (Timer))
    (audio-timer 'on-timeout (lambda () (self 'audio-tick!))))

  ;; ---- Pin Matrix Core State & Rack Sync ----
  (method (get-pin r c) (vector-ref pins (+ (* r *n-cols*) c)))

  (method (set-pin! r c g)
    (let ((gc (if (< (abs g) 0.02) 0.0 (max -1.0 (min 1.0 g)))))
      (vector-set! pins (+ (* r *n-cols*) c) gc)
      (let ((row-info (vector-ref *matrix-rows* r))
            (col-info (vector-ref *matrix-cols* c)))
        (rack 'set-cable-gain! (cadr row-info) (caddr row-info)
                               (cadr col-info) (caddr col-info) gc))
      (self 'sync-pin-bar!)
      (self 'draw-matrix!)))

  (method (rebuild-rack-cables!)
    (rack 'clear-cables!)
    (install-backbone-cables! auto-clock?)
    (for* (r 0 *n-rows*)
      (for* (c 0 *n-cols*)
        (let ((g (self 'get-pin r c)))
          (when (>= (abs g) 0.02)
            (let ((ri (vector-ref *matrix-rows* r))
                  (ci (vector-ref *matrix-cols* c)))
              (rack 'patch! (cadr ri) (caddr ri) (cadr ci) (caddr ci) g)))))))

  (method (sync-pin-bar!)
    (setq ui-sync? #t)
    (let* ((ri (vector-ref *matrix-rows* sel-r))
           (ci (vector-ref *matrix-cols* sel-c))
           (g  (self 'get-pin sel-r sel-c)))
      (lbl-pin 'set-text! (format "Pin: ~a -> ~a (~a)" (car ri) (car ci) (fmt2 g)))
      (sl-pin-gain 'set-value! (inexact->exact (round (* g 100.0)))))
    (setq ui-sync? #f))

  ;; ---- Presets ----
  (method (load-preset! idx)
    (let* ((entry (list-ref *matrix-presets* (% (max 0 idx) (length *matrix-presets*))))
           (aclk  (cadr entry))
           (knobs (caddr entry))
           (plist (cadddr entry)))
      (setq ui-sync? #t
            auto-clock? aclk)
      (cb-preset 'set-current-index! idx)
      (chk-clock 'set-checked! aclk)
      ;; Apply knobs
      (define (kv k def) (let ((p (assq k knobs))) (if p (cadr p) def)))
      (mod-vco1 'set-param! 'voct (kv 'vco1-voct 0.0))
      (mod-vco1 'set-param! 'pw   (kv 'vco1-pw 0.5))
      (mod-vco1 'set-param! 'fm-amt (kv 'vco1-fm 0.25))
      (mod-vco2 'set-param! 'voct (kv 'vco2-voct 0.5))
      (mod-vco2 'set-param! 'fm-amt (kv 'vco2-fm 0.2))
      (mod-fold 'set-param! 'fold (kv 'fold 2.0))
      (mod-ring 'set-param! 'drive (kv 'ring 1.2))
      (mod-svf  'set-param! 'cutoff-voct (hz->voct (kv 'svf-cut 900.0)))
      (mod-svf  'set-param! 'q (kv 'svf-q 1.6))
      (mod-lad  'set-param! 'cutoff-voct (hz->voct (kv 'lad-cut 500.0)))
      (mod-lad  'set-param! 'res (kv 'lad-res 0.45))
      (mod-lad  'set-param! 'drive (kv 'lad-drv 1.8))
      (mod-adsr 'set-param! 'attack (kv 'atk 0.006))
      (mod-adsr 'set-param! 'decay  (kv 'dec 0.16))
      (mod-adsr 'set-param! 'sustain (kv 'sus 0.35))
      (mod-adsr 'set-param! 'release (kv 'rel 0.18))
      (mod-lfo  'set-param! 'rate (kv 'lfo-rate 2.0))
      (set-field! mod-clk 'bpm (exact->inexact (kv 'bpm 128.0)))
      (mod-slew 'set-param! 'rise (kv 'slew 0.012))
      (mod-slew 'set-param! 'fall (kv 'slew 0.012))
      (mod-dly  'set-param! 'time-ms (kv 'dly-ms 220.0))
      (mod-dly  'set-param! 'feedback (kv 'dly-fb 0.38))
      (mod-dly  'set-param! 'mix (kv 'dly-mix 0.25))
      (mod-rev  'set-param! 'mix (kv 'rev-mix 0.25))
      (setq master-vol (kv 'vol 0.80))

      ;; Sync sliders
      (sl-o1-oct  'set-value! (inexact->exact (round (* 100.0 (kv 'vco1-voct 0.0)))))
      (sl-o1-pw   'set-value! (inexact->exact (round (* 100.0 (kv 'vco1-pw 0.5)))))
      (sl-o1-fm   'set-value! (inexact->exact (round (* 100.0 (kv 'vco1-fm 0.25)))))
      (sl-o2-oct  'set-value! (inexact->exact (round (* 100.0 (kv 'vco2-voct 0.5)))))
      (sl-fold    'set-value! (inexact->exact (round (* 100.0 (kv 'fold 2.0)))))
      (sl-ring    'set-value! (inexact->exact (round (* 100.0 (kv 'ring 1.2)))))
      (sl-svf-cut 'set-value! (inexact->exact (round (/ (+ (hz->voct (kv 'svf-cut 900.0)) 3.0) 0.09))))
      (sl-svf-q   'set-value! (inexact->exact (round (* 100.0 (kv 'svf-q 1.6)))))
      (sl-lad-cut 'set-value! (inexact->exact (round (/ (+ (hz->voct (kv 'lad-cut 500.0)) 3.0) 0.09))))
      (sl-lad-res 'set-value! (inexact->exact (round (* 100.0 (kv 'lad-res 0.45)))))
      (sl-lad-drv 'set-value! (inexact->exact (round (* 100.0 (kv 'lad-drv 1.8)))))
      (sl-atk     'set-value! (inexact->exact (round (* 1000.0 (kv 'atk 0.006)))))
      (sl-dec     'set-value! (inexact->exact (round (* 100.0 (kv 'dec 0.16)))))
      (sl-sus     'set-value! (inexact->exact (round (* 100.0 (kv 'sus 0.35)))))
      (sl-rel     'set-value! (inexact->exact (round (* 100.0 (kv 'rel 0.18)))))
      (sl-lfo     'set-value! (inexact->exact (round (* 10.0  (kv 'lfo-rate 2.0)))))
      (sl-bpm     'set-value! (inexact->exact (round (kv 'bpm 128.0))))
      (sl-slew    'set-value! (inexact->exact (round (* 1000.0 (kv 'slew 0.012)))))
      (sl-dly-ms  'set-value! (inexact->exact (round (kv 'dly-ms 220.0))))
      (sl-dly-fb  'set-value! (inexact->exact (round (* 100.0 (kv 'dly-fb 0.38)))))
      (sl-dly-mix 'set-value! (inexact->exact (round (* 100.0 (kv 'dly-mix 0.25)))))
      (sl-rev-mix 'set-value! (inexact->exact (round (* 100.0 (kv 'rev-mix 0.25)))))
      (sl-vol     'set-value! (inexact->exact (round (* 100.0 master-vol))))

      ;; Load matrix pins
      (for* (i 0 (* *n-rows* *n-cols*)) (vector-set! pins i 0.0))
      (for-each (lambda (p)
                  (vector-set! pins (+ (* (car p) *n-cols*) (cadr p)) (caddr p)))
                plist)
      (when (pair? plist)
        (setq sel-r (car (car plist)) sel-c (cadr (car plist))))
      (self 'rebuild-rack-cables!)
      (rack 'reset!)
      (setq ui-sync? #f)
      (self 'sync-pin-bar!)
      (self 'draw-matrix!)
      (lbl-status 'set-text! (format "Loaded Preset: ~a (~a active pins)" (car entry) (length plist)))))

  ;; ---- Autograd Sound-Match Target Loaders (WAV / Live Mic / Preview) ----
  (method (load-target-wav! path)
    (try
      (let* ((loaded (audio-load path))
             (raw    (car loaded))
             (orig-sr (cadr loaded))
             (prep   (modular-prepare-target raw orig-sr match-sr match-len))
             (f0     (modular-estimate-f0 prep match-sr)))
        (setq target-wav prep
              target-f0 f0
              target-label (format "WAV: ~a (~a Hz)" path (if f0 (round f0) "unpitched")))
        (lbl-target 'set-text! (string-append "Target: " target-label))
        (lbl-status 'set-text! (format "Loaded target WAV ~s (orig ~a Hz -> ~a samples @ ~a Hz, f0=~a)"
                                       path orig-sr match-len match-sr (if f0 (round f0) "N/A")))
        #t)
      (catch err
        (lbl-status 'set-text! (format "Failed to load WAV: ~a" err))
        #f)))

  (method (record-target-mic!)
    (lbl-status 'set-text! "Recording 0.5 s from PipeWire/ALSA AudioIn microphone...")
    (app 'process-events)
    (try
      (let* ((cap-sr 16000)
             (ain    (AudioIn "default" cap-sr 1 256))
             (raw    (ain 'read 8192)))
        (ain 'close!)
        (let* ((prep (modular-prepare-target raw (ain 'sample-rate) match-sr match-len))
               (f0   (modular-estimate-f0 prep match-sr)))
          (setq target-wav prep
                target-f0 f0
                target-label (format "Mic Recording (~a Hz)" (if f0 (round f0) "unpitched")))
          (lbl-target 'set-text! (string-append "Target: " target-label))
          (lbl-status 'set-text! (format "Captured 0.5 s mic target (peak=~a, f0=~a Hz). Click 'Autograd Match!' to match."
                                         (/ (round (* (((raw 'abs) 'max) 'item) 1000.0)) 1000.0)
                                         (if f0 (round f0) "N/A")))))
      (catch err
        (lbl-status 'set-text! (format "Mic capture failed: ~a" err)))))

  (method (preview-target!)
    (when (not target-wav) (self '%ensure-default-target!))
    (let* ((play-sig (audio-resample target-wav match-sr *sr*))
           (n (car (play-sig 'shape))))
      (no-grad
        (let loop ((i 0))
          (when (< i n)
            (let ((end (min n (+ i 512))))
              (out 'push! (* master-vol (play-sig 'slice 0 i end))))
            (loop (+ i 512)))))
      (lbl-status 'set-text! (string-append "Previewing " target-label))))

  (method (%ensure-default-target!)
    ;; Rich multi-module reference timbre (VCO1:saw -> Wavefolder + LadderFilter + ADSR -> VCA)
    (let* ((r (Rack match-sr))
           (gate (tensor-cat (list (tensor-ones (list (inexact->exact (round (* 0.72 match-len)))))
                                   (tensor-zeros (list (- match-len (inexact->exact (round (* 0.72 match-len))))))) 0))
           (ext  (list (cons 'adsr (list (cons 'gate gate))))))
      (r 'add! 'vco1 (VCO 0.0 'saw 0.42 0.0 match-sr))
      (r 'add! 'fold (Wavefolder 2.6 0.08 1.0))
      (r 'add! 'lad  (LadderFilter 580.0 0.58 2.0 match-sr))
      (r 'add! 'adsr (ADSR 0.008 0.08 0.55 0.09 match-sr))
      (r 'add! 'vca  (VCA 1.0 0.0 #f))
      (r 'patch! 'vco1 'saw 'fold 'in     0.85)
      (r 'patch! 'fold 'out 'lad  'in     0.80)
      (r 'patch! 'vco1 'saw 'lad  'in     0.35)
      (r 'patch! 'adsr 'out 'lad  'cutoff 0.55)
      (r 'patch! 'lad  'out 'vca  'in     1.0)
      (r 'patch! 'adsr 'out 'vca  'cv     1.0)
      (let ((y (no-grad (audio-normalize (r 'render-out match-len 'vca 'out ext) 0.80))))
        (setq target-wav y
              target-f0 (voct->hz 0.0)
              target-label "Built-in Reference (Fold + Ladder)")
        (lbl-target 'set-text! (string-append "Target: " target-label)))))

  ;; ---- Live Differentiable Full-Matrix + All-Modules Autograd Sound Matching ----
  (method (run-live-autograd-match!)
    (when (not target-wav) (self '%ensure-default-target!))
    (let* ((full-matrix? (= (cb-match-mode 'current-index) 0))
           (dsr match-sr)
           (N   match-len)
           ;; Gate covering the active note duration (~75% of target window)
           (g-on (inexact->exact (round (* 0.75 N))))
           (gate (tensor-cat (list (tensor-ones (list g-on)) (tensor-zeros (list (- N g-on)))) 0))
           (ext  (list (cons 'adsr (list (cons 'gate gate)))))
           ;; Signal-flow topological rank for acyclic forward matrix cells
           (mod-rank (lambda (m)
                       (case m
                         ((noise lfo adsr slew) 0)
                         ((vco1) 1)
                         ((vco2) 2)
                         ((ring fold) 3)
                         ((svf) 4)
                         ((lad) 5)
                         ((vca) 6)
                         (else 7))))
           ;; Build differentiable mirror of the live Eurorack modules
           (opt-rack (Rack dsr))
           (m-noise (opt-rack 'add! 'noise (NoiseGen 1.0 dsr)))
           (m-lfo   (opt-rack 'add! 'lfo   (LFO (((mod-lfo 'param 'rate) 'detach) 'item) 1.0 'sine dsr)))
           (m-adsr  (opt-rack 'add! 'adsr  (ADSR (((mod-adsr 'param 'attack) 'detach) 'item)
                                                 (((mod-adsr 'param 'decay) 'detach) 'item)
                                                 (((mod-adsr 'param 'sustain) 'detach) 'item)
                                                 (((mod-adsr 'param 'release) 'detach) 'item) dsr)))
           (init-v1 (if target-f0 (hz->voct target-f0) (((mod-vco1 'param 'voct) 'detach) 'item)))
           (m-vco1  (opt-rack 'add! 'vco1  (VCO init-v1 'saw
                                                (((mod-vco1 'param 'pw) 'detach) 'item)
                                                (((mod-vco1 'param 'fm-amt) 'detach) 'item) dsr)))
           (m-vco2  (opt-rack 'add! 'vco2  (VCO (+ init-v1 0.583) 'sine 0.5
                                                (((mod-vco2 'param 'fm-amt) 'detach) 'item) dsr)))
           (m-ring  (opt-rack 'add! 'ring  (RingMod (((mod-ring 'param 'drive) 'detach) 'item) 1.0)))
           (m-fold  (opt-rack 'add! 'fold  (Wavefolder (((mod-fold 'param 'fold) 'detach) 'item) 0.0 1.0)))
           (m-svf   (opt-rack 'add! 'svf   (SVF (mod-svf 'cutoff-hz) (((mod-svf 'param 'q) 'detach) 'item) 'lp dsr)))
           (m-lad   (opt-rack 'add! 'lad   (LadderFilter (mod-lad 'cutoff-hz)
                                                         (((mod-lad 'param 'res) 'detach) 'item)
                                                         (((mod-lad 'param 'drive) 'detach) 'item) dsr)))
           (m-vca   (opt-rack 'add! 'vca   (VCA 1.0 0.0 #f)))
           (m-dly   (opt-rack 'add! 'dly   (DelayFX (((mod-dly 'param 'time-ms) 'detach) 'item)
                                                    (((mod-dly 'param 'feedback) 'detach) 'item)
                                                    (((mod-dly 'param 'mix) 'detach) 'item) 400.0 dsr)))
           (m-rev   (opt-rack 'add! 'rev   (ReverbFX (((mod-rev 'param 'decay) 'detach) 'item)
                                                     (((mod-rev 'param 'mix) 'detach) 'item) dsr)))
           ;; Track learnable matrix pin tensors: list of (r c gain-tensor)
           (pin-params '()))

      ;; Output bus
      (opt-rack 'patch! 'vca 'out 'dly 'in 1.0)
      (opt-rack 'patch! 'dly 'out 'rev 'in 1.0)

      ;; Populate matrix pins into opt-rack
      (for* (r 0 (- *n-rows* 1)) ;; Rows 0..10 (exclude clock/S&H row 11 during single-note timbre match)
        (for* (c 0 *n-cols*)
          (let* ((ri (vector-ref *matrix-rows* r))
                 (ci (vector-ref *matrix-cols* c))
                 (sm (cadr ri)) (sj (caddr ri))
                 (dm (cadr ci)) (dj (caddr ci))
                 (g0 (self 'get-pin r c))
                 ;; Allow all forward timbre/filter/FM/PWM/Ring/Fold/VCA matrix cells to be discovered!
                 ;; Keep VCO pitch columns (0, 3) fixed to existing pins so harmonic comb stays locked.
                 (fwd? (and (< (mod-rank sm) (mod-rank dm))
                            (not (and (or (= c 0) (= c 3)) (< (abs g0) 0.02)))
                            (not (and (= r 3) (or (= c 1) (= c 4) (= c 13)))))))
            (cond
              ((and full-matrix? fwd?)
               ;; All forward matrix cells are learnable! Seed tiny baseline on VCA:cv if none active
               (let* ((seed (if (and (= r 10) (= c 13) (< (abs g0) 0.1)) 0.85 g0))
                      (pt   (eurorack-param seed #t)))
                 (opt-rack 'patch! sm sj dm dj pt)
                 (setq pin-params (cons (list r c pt) pin-params))))
              ((>= (abs g0) 0.02)
               (opt-rack 'patch! sm sj dm dj g0))))))

      ;; Ensure at least one audio path is seeded if the user cleared the whole matrix
      (when (and full-matrix?
                 (< (abs (self 'get-pin 7 12)) 0.05)
                 (< (abs (self 'get-pin 6 12)) 0.05))
        (for-each (lambda (pp)
                    (when (or (and (= (car pp) 0) (= (cadr pp) 10))
                              (and (= (car pp) 7) (= (cadr pp) 12)))
                      (no-grad ((caddr pp) 'copy! (tensor '(0.75) 'dtype 'float32)))))
                  pin-params))

      ;; Collect module + matrix parameters for Adam
      (let* ((mod-params
               (list (m-vco1 'param 'voct) (m-vco1 'param 'pw) (m-vco1 'param 'fm-amt)
                     (m-vco2 'param 'voct)
                     (m-fold 'param 'fold) (m-ring 'param 'drive)
                     (m-svf  'param 'cutoff-voct) (m-svf 'param 'q)
                     (m-lad  'param 'cutoff-voct) (m-lad 'param 'res) (m-lad 'param 'drive)
                     (m-adsr 'param 'attack) (m-adsr 'param 'decay) (m-adsr 'param 'sustain) (m-adsr 'param 'release)
                     (m-vca  'param 'gain)
                     (m-lfo  'param 'rate)
                     (m-dly  'param 'mix) (m-rev 'param 'mix)))
             (all-params (append mod-params (map caddr pin-params)))
             (opt (optim-adam all-params 0.045))
             (nsteps (if *smoke?* 40 50))
             (prox-l1 (if full-matrix? 0.008 0.0))
             (l0 0.0) (l1 0.0))

        (lbl-status 'set-text!
          (format "Autograd Matching ~a (~a params: ~a module + ~a matrix pins)..."
                  target-label (length all-params) (length mod-params) (length pin-params)))
        (app 'process-events)

        (for* (step 0 nsteps)
          (opt-rack 'reset!)
          (optim-zero-grad! opt)
          (let* ((pred (opt-rack 'render-out N 'rev 'out ext))
                 (loss (synth-match-loss pred target-wav '(128 256 512) 1.5)))
            (when (= step 0) (setq l0 (loss 'item)))
            (setq l1 (loss 'item))
            (loss 'backward!)
            (optim-step! opt)
            ;; Proximal L1 soft-thresholding + clamp on matrix pins for crisp sparse patch discovery!
            (when full-matrix?
              (no-grad
                (for-each (lambda (pp)
                            (let* ((pt (caddr pp))
                                   (v  (pt 'item))
                                   (av (abs v))
                                   (shrunk (if (<= av prox-l1)
                                               0.0
                                               (max -1.0 (min 1.0 (* (if (> v 0.0) 1.0 -1.0) (- av prox-l1)))))))
                              (pt 'copy! (tensor (list shrunk) 'dtype 'float32))))
                          pin-params))
              (when (and (> step 0) (= (% step 8) 0))
                (for-each (lambda (pp)
                            (let* ((g (((caddr pp) 'detach) 'item))
                                   (gc (if (< (abs g) 0.04) 0.0 g)))
                              (vector-set! pins (+ (* (car pp) *n-cols*) (cadr pp)) gc)))
                          pin-params)
                (self 'draw-matrix!)
                (lbl-status 'set-text!
                  (format "Autograd Step ~a/~a | Audio Loss: ~a -> ~a"
                          step nsteps
                          (/ (round (* l0 1000.0)) 1000.0)
                          (/ (round (* l1 1000.0)) 1000.0)))
                (app 'process-events)))))

        ;; Apply all learned module parameters & pruned sparse matrix pins to the live rack & UI!
        (define (pget m nm lo hi)
          (max lo (min hi (((m 'param nm) 'detach) 'item))))
        (let ((v1o  (pget m-vco1 'voct -2.0 2.0))
              (v1pw (pget m-vco1 'pw 0.1 0.9))
              (v1fm (pget m-vco1 'fm-amt 0.0 1.0))
              (v2o  (pget m-vco2 'voct -2.0 2.0))
              (fld  (pget m-fold 'fold 0.5 8.0))
              (rng  (pget m-ring 'drive 0.5 4.0))
              (svc  (pget m-svf  'cutoff-voct -3.0 6.0))
              (svq  (pget m-svf  'q 0.5 10.0))
              (ldc  (pget m-lad  'cutoff-voct -3.0 6.0))
              (ldr  (pget m-lad  'res 0.0 0.95))
              (ldd  (pget m-lad  'drive 0.5 4.5))
              (atk  (pget m-adsr 'attack 0.001 0.1))
              (dec  (pget m-adsr 'decay 0.05 1.0))
              (sus  (pget m-adsr 'sustain 0.0 1.0))
              (rel  (pget m-adsr 'release 0.05 1.2))
              (lfr  (pget m-lfo  'rate 0.1 15.0))
              (dmx  (pget m-dly  'mix 0.0 0.9))
              (rmx  (pget m-rev  'mix 0.0 0.9))
              (active-pins 0))
          (mod-vco1 'set-param! 'voct v1o)  (mod-vco1 'set-param! 'pw v1pw) (mod-vco1 'set-param! 'fm-amt v1fm)
          (mod-vco2 'set-param! 'voct v2o)
          (mod-fold 'set-param! 'fold fld)  (mod-ring 'set-param! 'drive rng)
          (mod-svf  'set-param! 'cutoff-voct svc) (mod-svf 'set-param! 'q svq)
          (mod-lad  'set-param! 'cutoff-voct ldc) (mod-lad 'set-param! 'res ldr) (mod-lad 'set-param! 'drive ldd)
          (mod-adsr 'set-param! 'attack atk) (mod-adsr 'set-param! 'decay dec)
          (mod-adsr 'set-param! 'sustain sus) (mod-adsr 'set-param! 'release rel)
          (mod-lfo  'set-param! 'rate lfr)
          (mod-dly  'set-param! 'mix dmx) (mod-rev 'set-param! 'mix rmx)

          (when full-matrix?
            (for-each (lambda (pp)
                        (let* ((g  (((caddr pp) 'detach) 'item))
                               (gc (if (< (abs g) 0.06) 0.0 (max -1.0 (min 1.0 g)))))
                          (vector-set! pins (+ (* (car pp) *n-cols*) (cadr pp)) gc)
                          (when (>= (abs gc) 0.06) (setq active-pins (+ active-pins 1)))))
                      pin-params)
            (self 'rebuild-rack-cables!))

          ;; Sync all GUI sliders & LED matrix
          (setq ui-sync? #t)
          (sl-o1-oct  'set-value! (inexact->exact (round (* 100.0 v1o))))
          (sl-o1-pw   'set-value! (inexact->exact (round (* 100.0 v1pw))))
          (sl-o1-fm   'set-value! (inexact->exact (round (* 100.0 v1fm))))
          (sl-o2-oct  'set-value! (inexact->exact (round (* 100.0 v2o))))
          (sl-fold    'set-value! (inexact->exact (round (* 100.0 fld))))
          (sl-ring    'set-value! (inexact->exact (round (* 100.0 rng))))
          (sl-svf-cut 'set-value! (inexact->exact (round (/ (+ svc 3.0) 0.09))))
          (sl-svf-q   'set-value! (inexact->exact (round (* 100.0 svq))))
          (sl-lad-cut 'set-value! (inexact->exact (round (/ (+ ldc 3.0) 0.09))))
          (sl-lad-res 'set-value! (inexact->exact (round (* 100.0 ldr))))
          (sl-lad-drv 'set-value! (inexact->exact (round (* 100.0 ldd))))
          (sl-atk     'set-value! (inexact->exact (round (* 1000.0 atk))))
          (sl-dec     'set-value! (inexact->exact (round (* 100.0 dec))))
          (sl-sus     'set-value! (inexact->exact (round (* 100.0 sus))))
          (sl-rel     'set-value! (inexact->exact (round (* 100.0 rel))))
          (sl-lfo     'set-value! (inexact->exact (round (* 10.0 lfr))))
          (sl-dly-mix 'set-value! (inexact->exact (round (* 100.0 dmx))))
          (sl-rev-mix 'set-value! (inexact->exact (round (* 100.0 rmx))))
          (setq ui-sync? #f)
          (self 'sync-pin-bar!)
          (self 'draw-matrix!)
          (lbl-status 'set-text!
            (format "Matched ~a | Loss ~a -> ~a | Ladder=~a Hz (res ~a) | Fold=~a | Active Matrix Pins=~a"
                    target-label
                    (/ (round (* l0 1000.0)) 1000.0)
                    (/ (round (* l1 1000.0)) 1000.0)
                    (round (voct->hz ldc))
                    (/ (round (* ldr 100.0)) 100.0)
                    (/ (round (* fld 100.0)) 100.0)
                    active-pins))
          (list l0 l1 active-pins)))))

  ;; ---- MatrixBrute Illuminated Pin Grid Rendering ----
  (method (xy->cell x y)
    (let* ((x0 82.0) (y0 42.0) (cw 41.0) (ch 34.0)
           (c (inexact->exact (floor (/ (- x x0) cw))))
           (r (inexact->exact (floor (/ (- y y0) ch)))))
      (if (and (>= r 0) (< r *n-rows*) (>= c 0) (< c *n-cols*))
          (list r c)
          #f)))

  (method (draw-matrix!)
    (let* ((w 670.0) (h 470.0)
           (x0 82.0) (y0 42.0) (cw 41.0) (ch 34.0))
      (mat-cv 'clear "#0c0f15")
      ;; Column destination headers
      (for* (c 0 *n-cols*)
        (let* ((lbl (car (vector-ref *matrix-cols* c)))
               (cx  (+ x0 (* c cw) 3.0))
               (is-sel (= c sel-c)))
          (mat-cv 'draw-rect (+ x0 (* c cw) 1.0) 4.0 (- cw 2.0) 32.0
                  (if is-sel "#1e293b" "#121722")
                  (if is-sel "#f59e0b" "#1f2937") 1.0)
          (mat-cv 'draw-text cx 24.0 lbl (if is-sel "#fbbf24" "#94a3b8") 8)))
      ;; Row source labels + illuminated LED pads
      (for* (r 0 *n-rows*)
        (let* ((lbl (car (vector-ref *matrix-rows* r)))
               (ry  (+ y0 (* r ch)))
               (is-rsel (= r sel-r)))
          (mat-cv 'draw-rect 4.0 (+ ry 1.0) (- x0 8.0) (- ch 2.0)
                  (if is-rsel "#1e293b" "#121722")
                  (if is-rsel "#f59e0b" "#1f2937") 1.0)
          (mat-cv 'draw-text 8.0 (+ ry 21.0) lbl (if is-rsel "#fbbf24" "#cbd5e1") 9)
          ;; Divider hint between Audio rows (0..7) and CV rows (8..11)
          (when (= r 8)
            (mat-cv 'draw-line 4.0 ry (- w 6.0) ry "#334155" 1.5))
          (for* (c 0 *n-cols*)
            (let* ((g (self 'get-pin r c))
                   (px (+ x0 (* c cw) 3.0))
                   (py (+ ry 3.0))
                   (pw (- cw 6.0))
                   (ph (- ch 6.0))
                   (sel? (and (= r sel-r) (= c sel-c)))
                   (fill (pin-rgb-hex g))
                   (edge (cond (sel? "#ffffff")
                               ((> g 0.02) "#fbbf24")
                               ((< g -0.02) "#38bdf8")
                               (else "#252c3b"))))
              (mat-cv 'draw-rect px py pw ph fill edge (if sel? 2.2 1.0))
              ;; Draw inner bipolar gain bar + numeric text on active pins
              (when (>= (abs g) 0.02)
                (let ((bw (* (- pw 4.0) (min 1.0 (abs g)))))
                  (mat-cv 'draw-rect (+ px 2.0) (+ py (- ph 5.0)) bw 3.0
                          (if (> g 0.0) "#fef08a" "#bae6fd") #f 0.0))
                (mat-cv 'draw-text (+ px 3.0) (+ py 15.0) (fmt2 g)
                        (if (> (abs g) 0.65) "#0b0f17" "#f8fafc") 8))))))
      ;; Subtle outer bezel
      (mat-cv 'draw-rect 1 1 (- w 2) (- h 2) #f "#2b3446" 1.0)
      (mat-cv 'update!)))

  ;; ---- MIDI Port Patching ----
  (method (refresh-midi-ports!)
    (let ((all (music-midi-ports)) (my-c (car (midi 'address))))
      (define (has? lst c p)
        (let loop ((xs lst))
          (cond ((null? xs) #f)
                ((and (= (caar xs) c) (= (cadar xs) p)) #t)
                (else (loop (cdr xs))))))
      (for-each (lambda (p)
                  (when (and (not (= (car p) my-c)) (list-ref p 4)
                             (not (has? midi-in-ports (car p) (cadr p))))
                    (setq midi-in-ports (append midi-in-ports (list p)))
                    (cb-midi-in 'add-item! (format "~a:~a ~a" (car p) (cadr p) (caddr p)))))
                all)
      (when (null? midi-in-ports) (cb-midi-in 'add-item! "(No external MIDI In)"))))

  (method (connect-selected-midi!)
    (let ((idx (cb-midi-in 'current-index)))
      (when (and (>= idx 0) (< idx (length midi-in-ports)))
        (let ((p (list-ref midi-in-ports idx)))
          (midi 'connect-from! (car p) (cadr p))
          (lbl-status 'set-text! (format "Patched MIDI IN <- ~a:~a (~a)" (car p) (cadr p) (caddr p)))))))

  ;; ---- Keyboard & Oscilloscope ----
  (method (ui-note-on! n vel)
    (mod-midi 'handle-midi! (list 'note-on 0 n vel))
    (when (not (member n held-notes)) (setq held-notes (cons n held-notes)))
    (self 'draw-keyboard!))

  (method (ui-note-off! n)
    (mod-midi 'handle-midi! (list 'note-off 0 n 0))
    (setq held-notes (let loop ((xs held-notes) (acc '()))
                       (cond ((null? xs) (reverse acc))
                             ((= (car xs) n) (loop (cdr xs) acc))
                             (else (loop (cdr xs) (cons (car xs) acc))))))
    (self 'draw-keyboard!))

  (method (xy->note x y)
    (let* ((w 1190.0) (h 95.0) (nw (length *white-offsets*))
           (kw (/ w nw)) (bw (* kw 0.62)) (bh (* h 0.60)))
      (or (and (<= y bh)
               (let loop ((bs *black-specs*))
                 (if (null? bs) #f
                     (let ((bx (* (cdar bs) kw)))
                       (if (and (>= x bx) (<= x (+ bx bw)))
                           (+ octave-base (caar bs))
                           (loop (cdr bs)))))))
          (let ((wi (inexact->exact (floor (/ x kw)))))
            (if (and (>= wi 0) (< wi nw)) (+ octave-base (list-ref *white-offsets* wi)) #f)))))

  (method (draw-keyboard!)
    (let* ((w 1190.0) (h 95.0) (nw (length *white-offsets*))
           (kw (/ w nw)) (bw (* kw 0.62)) (bh (* h 0.60)))
      (kbd-cv 'clear "#11151d")
      (let loop ((i 0) (ws *white-offsets*))
        (when (not (null? ws))
          (let* ((note (+ octave-base (car ws)))
                 (on?  (and (member note held-notes) #t))
                 (x    (* i kw)))
            (kbd-cv 'draw-rect (+ x 1) 2 (- kw 2) (- h 4)
                    (if on? "#f59e0b" "#f1f5f9") "#334155" 1.0)
            (when (= (% note 12) 0)
              (kbd-cv 'draw-text (+ x 6) (- h 10) (symbol->string (midi->note note)) "#64748b" 9)))
          (loop (+ i 1) (cdr ws))))
      (for-each (lambda (spec)
                  (let* ((note (+ octave-base (car spec)))
                         (on?  (and (member note held-notes) #t))
                         (bx   (* (cdr spec) kw)))
                    (kbd-cv 'draw-rect bx 2 bw bh (if on? "#fbbf24" "#0f172a") "#000000" 1.0)))
                *black-specs*)
      (kbd-cv 'update!)))

  (method (draw-scope!)
    (let* ((w 500.0) (h 105.0) (mid (* 0.5 h)) (pts '())
           (n (car (last-buf 'shape)))
           (step (max 1 (// n 160))))
      (scope-cv 'clear "#07130d")
      (scope-cv 'draw-line 0 mid w mid "#143825" 1.0)
      (scope-cv 'draw-line (* 0.25 w) 0 (* 0.25 w) h "#0f2a1c" 1.0)
      (scope-cv 'draw-line (* 0.50 w) 0 (* 0.50 w) h "#143825" 1.0)
      (scope-cv 'draw-line (* 0.75 w) 0 (* 0.75 w) h "#0f2a1c" 1.0)
      (let loop ((i 0))
        (when (< i n)
          (let* ((s ((last-buf 'select 0 i) 'item))
                 (x (* w (/ (exact->inexact i) (- n 1))))
                 (y (max 4.0 (min (- h 4.0) (- mid (* s (* h 0.44)))))))
            (setq pts (cons (list x y) pts)))
          (loop (+ i step))))
      (scope-cv 'draw-polyline (reverse pts) "#34d399" 2.0)
      (scope-cv 'draw-rect 1 1 (- w 2) (- h 2) #f "#1f4d35" 1.0)
      (scope-cv 'update!)))

  ;; ---- Real-Time Audio & MIDI Loop ----
  (method (audio-tick!)
    (for-each (lambda (ev) (mod-midi 'handle-midi! ev)) (midi 'poll))
    (no-grad
      (let loop ((iters 0))
        (when (and (< iters 3) (< (out 'queued-frames) 1536))
          (let ((y (tensor-clamp (* master-vol (rack 'render-out 512 'rev 'out)) -0.98 0.98)))
            (setq last-buf y)
            (out 'push! y))
          (loop (+ iters 1)))))
    (setq scope-tick (+ scope-tick 1))
    (when (>= scope-tick 4)
      (setq scope-tick 0)
      (self 'draw-scope!))))

;; ==================== Entrypoint ====================

(define win (MatrixRackWindow))
(when *match-wav-arg*
  (win 'load-target-wav! *match-wav-arg*))
(win 'show)

(if *smoke?*
    (begin
      ;; 1. Synthesize a temporary external WAV target (330 Hz warm wavefolded resonant note)
      (let* ((tsr 16000)
             (t   (tensor-linspace 0.0 0.35 5600))
             (env (* (- 1.0 (exp (* t -80.0))) (exp (* t -3.5))))
             (wav (* 0.8 env (tanh (* 2.5 (sin (* 6.283185 330.0 t)))))))
        (audio-save! wav tsr "/tmp/matrixrack_target.wav"))

      ;; 2. Load the external WAV target & run Full 12x14 Matrix + All-Modules Autograd Match!
      (win 'load-preset! 0)
      (assert-equal (win 'load-target-wav! "/tmp/matrixrack_target.wav") #t "load external target WAV")
      (let* ((res (win 'run-live-autograd-match!))
             (l0  (car res))
             (l1  (cadr res))
             (np  (caddr res)))
        (println (format "  Full-Matrix WAV Match: loss ~a -> ~a | learned sparse pins=~a"
                         (/ (round (* l0 1000.0)) 1000.0)
                         (/ (round (* l1 1000.0)) 1000.0)
                         np))
        (assert-equal (< l1 (* 0.75 l0)) #t "full-matrix + modules match reduces WAV loss")
        (assert-equal (> np 0) #t "learned sparse matrix has active illuminated pins"))

      ;; 3. Play a note on the learned patch & capture rendered Matrix + Oscilloscope PNGs
      (win 'ui-note-on! (note->midi 'E4) 105)
      (for* (k 0 6) (win 'audio-tick!))
      (win 'draw-scope!)
      (win 'draw-matrix!)
      (app 'process-events)
      (((field win 'mat-cv) '->image) 'save! "/tmp/modular_matrix_pad_learned.png")
      (((field win 'scope-cv) '->image) 'save! "/tmp/modular_matrix_scope.png")
      (println (format "PASS: modular_matrix_gui full-matrix WAV match smoke-test | peak=~a"
                       ((((field win 'last-buf) 'abs) 'max) 'item)))
      (win 'close)
      (app 'process-events)
      (out 'close!)
      (midi 'close!))
    (begin
      ((field win 'audio-timer) 'start! 8)
      (println (format "LiTorch MatrixRack live! MIDI port ~a:~a | Audio ~a (~a Hz)"
                       (car (midi 'address)) (cadr (midi 'address))
                       *audio-dev* (out 'sample-rate)))
      (app 'run)
      ((field win 'audio-timer) 'stop!)
      (out 'close!)
      (midi 'close!)))
