;; ============================================================================
;; lib/eurorack_gui.scm — Interactive Eurorack Modular Rack & Pin Matrix GUI
;; ============================================================================
;;
;; Full interactive Qt 6 Eurorack synthesizer environment for `lib/modular.scm`:
;;   1. Interactive Eurorack Skiff: add, remove, and reorder ANY of the 26 module
;;      classes defined in `lib/modular.scm` live at runtime!
;;   2. Tailored Eurorack Faceplate Control Panel for EVERY module class
;;      (rotary drag knobs, waveform/scale/mode selectors, LED toggles, live ADSR
;;      curve plot, interactive 8-step sequencer pitch/gate grid, live CV/MIDI
;;      meters, and 3.5mm patch jack bay).
;;   3. Dynamic VCS3 / Arturia MatrixBrute-style CV & Audio Connection Matrix:
;;      automatically updates whenever modules are added/removed, color-codes
;;      Audio (amber) vs. CV (cyan) jacks, supports click-toggle & vertical drag
;;      for continuous bipolar attenuverter gains (-1.00 .. +1.00).
;;   4. Real-time PipeWire/ALSA audio streaming, MIDI input, live CRT oscilloscope,
;;      playable on-screen keyboard, and 4 instant starter Eurorack systems.
;;
;; Quick start:
;;   (import "eurorack_gui")
;;   (define studio (EurorackStudio))
;;   (studio.show!)
;;   ((Application) 'run)

(import "modular")
(import "audio")
(import "gui")

(define *euro-has-music*
  (try (begin (import "music") #t) (catch _ #f)))

;; ==================== Math & Formatting Helpers ====================

(define *euro-pi* 3.141592653589793)

(define (%euro-clamp x lo hi)
  (max lo (min hi x)))

(define (%euro-param-val mod pname)
  (((mod 'param pname) 'detach) 'item))

(define (%euro-fmt-val val unit)
  (cond
    ((string=? unit "Hz")
     (if (>= val 1000.0)
         (format "~akHz" (/ (round (* (/ val 1000.0) 100.0)) 100.0))
         (format "~aHz" (inexact->exact (round val)))))
    ((string=? unit "ms")
     (if (< val 10.0)
         (format "~ams" (/ (round (* val 10.0)) 10.0))
         (format "~ams" (inexact->exact (round val)))))
    ((string=? unit "s")
     (if (< val 0.1)
         (format "~ams" (inexact->exact (round (* val 1000.0))))
         (format "~as" (/ (round (* val 100.0)) 100.0))))
    ((string=? unit "BPM")
     (format "~a" (inexact->exact (round val))))
    ((string=? unit "st")
     (let* ((st (inexact->exact (round val)))
            (names '#("C" "C#" "D" "D#" "E" "F" "F#" "G" "G#" "A" "A#" "B")))
       (vector-ref names (modulo (+ st 120) 12))))
    ((string=? unit "V")
     (let ((r (/ (round (* val 100.0)) 100.0)))
       (if (>= r 0.0) (format "+~aV" r) (format "~aV" r))))
    (else
     (format "~a" (/ (round (* val 100.0)) 100.0)))))

(define (%euro-val->norm v lo hi curve)
  (let ((vc (%euro-clamp v lo hi)))
    (if (eq? curve 'log)
        (let ((l0 (log (max 1e-5 lo)))
              (l1 (log (max 1e-5 hi))))
          (%euro-clamp (/ (- (log (max 1e-5 vc)) l0) (max 1e-6 (- l1 l0))) 0.0 1.0))
        (%euro-clamp (/ (- vc lo) (max 1e-6 (- hi lo))) 0.0 1.0))))

(define (%euro-norm->val u lo hi curve)
  (let ((uc (%euro-clamp u 0.0 1.0)))
    (if (eq? curve 'log)
        (let ((l0 (log (max 1e-5 lo)))
              (l1 (log (max 1e-5 hi))))
          (exp (+ l0 (* uc (- l1 l0)))))
        (+ lo (* uc (- hi lo))))))

;; Classify a jack as 'audio or 'cv for color-coding in both Rack & Matrix
(define (%euro-jack-kind mod dir jack)
  (cond
    ((or (is-a? mod LFO) (is-a? mod ADSR) (is-a? mod SlewLimiter)
         (is-a? mod Quantizer) (is-a? mod SampleAndHold) (is-a? mod Clock)
         (is-a? mod StepSequencer) (is-a? mod MidiToCV))
     'cv)
    ((eq? dir 'in)
     (if (memq jack '(in x y a b in1 in2 in3 in4)) 'audio 'cv))
    (else
     (if (memq jack '(trig gate ramp div2 div4 cv v/oct vel mod bend inv uni)) 'cv 'audio))))

;; Compact primary jacks per module (so large racks stay compact in "Primary Jacks" matrix mode)
(define (%euro-primary-out-jacks mod)
  (cond
    ((is-a? mod VCO)           '(saw square sine sub))
    ((is-a? mod NoiseGen)      '(white pink))
    ((is-a? mod SVF)           '(lp hp bp))
    ((is-a? mod OnePoleFilter) '(lp hp))
    ((is-a? mod LFO)           '(sine uni square))
    ((is-a? mod ADSR)          '(out))
    ((is-a? mod Quantizer)     '(out trig))
    ((is-a? mod Attenuverter)  '(out inv))
    ((is-a? mod Clock)         '(trig gate div2))
    ((is-a? mod StepSequencer) '(cv gate))
    ((is-a? mod MidiToCV)      '(v/oct gate vel mod))
    (else                      (mod 'output-jacks))))

(define (%euro-primary-in-jacks mod)
  (cond
    ((is-a? mod VCO)          '(v/oct fm pw))
    ((is-a? mod ADSR)         '(gate))
    ((is-a? mod LadderFilter) '(in cutoff res))
    ((is-a? mod DelayFX)      '(in time feedback))
    ((is-a? mod ChorusFX)     '(in rate mix))
    ((is-a? mod OverdriveFX)  '(in drive))
    ((is-a? mod ReverbFX)     '(in decay mix))
    (else                     (mod 'input-jacks))))

(define (%euro-short-jack jk)
  (case jk
    ((square)   "sqr")
    ((sine)     "sin")
    ((sustain)  "sus")
    ((release)  "rel")
    ((attack)   "atk")
    ((decay)    "dec")
    ((feedback) "fbk")
    ((cutoff)   "cut")
    ((detune)   "det")
    ((white)    "wht")
    ((pink)     "pnk")
    ((notch)    "ntc")
    (else       (format "~a" jk))))

;; ==================== Category Styling ====================

(define (%euro-cat-color cat)
  (case cat
    ((osc) "#e88a28")  ; Warm Amber (Oscillators)
    ((mod) "#24b888")  ; Emerald (Modulators / Mixers / VCA)
    ((flt) "#2aa8e8")  ; Electric Cyan (Filters)
    ((env) "#9b6ef3")  ; Violet (Envelopes / LFO)
    ((cv)  "#e5c038")  ; Brass Gold (CV / Clocks / Sequencers)
    ((fx)  "#e65c78")  ; Coral Rose (Effects)
    (else  "#7a88a8")))

(define (%euro-cat-label cat)
  (case cat
    ((osc) "OSC")
    ((mod) "MOD")
    ((flt) "FLT")
    ((env) "ENV")
    ((cv)  "CV")
    ((fx)  "FX")
    (else  "MOD")))

;; ==================== 26-Class Eurorack Module Control Panel Registry ====================
;;
;; Every class defined in `lib/modular.scm` has an entry:
;;   #dict(class-name, class-obj, prefix, category, width, factory, controls)
;;
;; Control specs:
;;   ('knob label getter setter min max default curve unit)
;;   ('cycle label options-list getter setter)
;;   ('toggle label getter setter)
;;   ('button label action)
;;   ('adsr-plot)
;;   ('seq-grid)
;;   ('meter label getter)

(define (%euro-param-knob label pname lo hi def curve unit)
  (list 'knob label
        (lambda (m) (%euro-param-val m pname))
        (lambda (m v) (m 'set-param! pname v))
        lo hi def curve unit))

(define (%euro-cutoff-knob label lo-hz hi-hz def-hz)
  (list 'knob label
        (lambda (m) (voct->hz (%euro-param-val m 'cutoff-voct)))
        (lambda (m v) (m 'set-param! 'cutoff-voct (hz->voct v)))
        lo-hz hi-hz def-hz 'log "Hz"))

(define (%euro-make-spec name cls pfx cat width factory controls)
  (let ((d (make-dict)))
    (dict-set! d 'name name)
    (dict-set! d 'class cls)
    (dict-set! d 'prefix pfx)
    (dict-set! d 'category cat)
    (dict-set! d 'width width)
    (dict-set! d 'factory factory)
    (dict-set! d 'controls controls)
    d))

(define *eurorack-catalog*
  (list
    ;; ---- 1. Oscillators & Sound Sources (4) ----
    (%euro-make-spec "VCO" VCO "vco" 'osc 152
      (lambda (sr) (VCO 0.0 'saw 0.5 0.25 sr))
      (list (%euro-param-knob "V/Oct" 'voct -3.0 3.0 0.0 'lin "V")
            (%euro-param-knob "Fine"  'fine -1.0 1.0 0.0 'lin "")
            (%euro-param-knob "PWM"   'pw   0.08 0.92 0.5 'lin "")
            (%euro-param-knob "FM"    'fm-amt 0.0 2.0 0.25 'lin "")
            (list 'cycle "Wave" '(saw square tri sine sub)
                  (lambda (m) (field m 'wave))
                  (lambda (m v) (m 'set-wave! v)))
            (list 'cycle "FM Mode" '(exp lin)
                  (lambda (m) (field m 'fm-mode))
                  (lambda (m v) (m 'set-fm-mode! v)))))

    (%euro-make-spec "SuperSaw" SuperSaw "ssaw" 'osc 136
      (lambda (sr) (SuperSaw 0.0 0.022 sr))
      (list (%euro-param-knob "V/Oct"  'voct   -3.0 3.0 0.0 'lin "V")
            (%euro-param-knob "Detune" 'detune 0.0 0.15 0.022 'lin "")))

    (%euro-make-spec "NoiseGen" NoiseGen "noise" 'osc 124
      (lambda (sr) (NoiseGen 1.0 sr))
      (list (%euro-param-knob "Gain" 'gain 0.0 2.0 1.0 'lin "")
            (list 'meter "Colors" (lambda (m) "WHT / PNK / RED"))))

    (%euro-make-spec "KarplusStrong" KarplusStrong "ks" 'osc 148
      (lambda (sr) (KarplusStrong -1.0 0.97 0.0002 sr))
      (list (%euro-param-knob "Pitch" 'voct     -3.0 2.0 -1.0 'lin "V")
            (%euro-param-knob "Decay" 'feedback 0.50 0.992 0.97 'lin "")
            (%euro-param-knob "Damp"  'damp     0.00003 0.004 0.0002 'log "s")
            (list 'button "Reset String" (lambda (m) (m 'reset!)))))

    ;; ---- 2. Modulators, Mixers & Waveshapers (5) ----
    (%euro-make-spec "RingMod" RingMod "ring" 'mod 132
      (lambda (sr) (RingMod 1.4 1.0))
      (list (%euro-param-knob "Drive" 'drive 0.2 5.0 1.4 'lin "")
            (%euro-param-knob "Mix"   'mix   0.0 1.0 1.0 'lin "")))

    (%euro-make-spec "VCA" VCA "vca" 'mod 136
      (lambda (sr) (VCA 1.0 0.0 #f))
      (list (%euro-param-knob "Gain" 'gain 0.0 2.0 1.0 'lin "")
            (%euro-param-knob "Bias" 'bias 0.0 1.0 0.0 'lin "")
            (list 'toggle "Exp Curve"
                  (lambda (m) (field m 'exp-mode?))
                  (lambda (m b) (m 'set-exp-mode! b)))))

    (%euro-make-spec "Mixer" Mixer "mix" 'mod 182
      (lambda (sr) (Mixer 0.8 0.8 0.8 0.8 1.0 #t))
      (list (%euro-param-knob "Ch 1"   'g1     0.0 1.5 0.8 'lin "")
            (%euro-param-knob "Ch 2"   'g2     0.0 1.5 0.8 'lin "")
            (%euro-param-knob "Ch 3"   'g3     0.0 1.5 0.8 'lin "")
            (%euro-param-knob "Ch 4"   'g4     0.0 1.5 0.8 'lin "")
            (%euro-param-knob "Master" 'master 0.0 1.5 1.0 'lin "")
            (list 'toggle "Soft Sat"
                  (lambda (m) (field m 'saturate?))
                  (lambda (m b) (m 'set-saturate! b)))))

    (%euro-make-spec "Wavefolder" Wavefolder "fold" 'mod 146
      (lambda (sr) (Wavefolder 2.8 0.0 1.0))
      (list (%euro-param-knob "Fold" 'fold 0.5 10.0 2.8 'lin "")
            (%euro-param-knob "Sym"  'sym  -1.5 1.5 0.0 'lin "")
            (%euro-param-knob "Mix"  'mix  0.0 1.0 1.0 'lin "")))

    (%euro-make-spec "Crossfader" Crossfader "xfade" 'mod 124
      (lambda (sr) (Crossfader 0.5))
      (list (%euro-param-knob "A <-> B" 'pos 0.0 1.0 0.5 'lin "")))

    ;; ---- 3. Differentiable Filters (4) ----
    (%euro-make-spec "SVF" SVF "svf" 'flt 148
      (lambda (sr) (SVF 1200.0 1.6 'lp sr))
      (list (%euro-cutoff-knob "Cutoff" 40.0 12000.0 1200.0)
            (%euro-param-knob  "Res Q" 'q 0.5 12.0 1.6 'log "")
            (list 'cycle "Out Mode" '(lp bp hp notch)
                  (lambda (m) (field m 'default-out))
                  (lambda (m v) (m 'set-default-out! v)))))

    (%euro-make-spec "LadderFilter" LadderFilter "lad" 'flt 150
      (lambda (sr) (LadderFilter 800.0 0.42 1.6 sr))
      (list (%euro-cutoff-knob "Cutoff" 40.0 12000.0 800.0)
            (%euro-param-knob  "Res"   'res   0.0 0.94 0.42 'lin "")
            (%euro-param-knob  "Drive" 'drive 0.5 5.0  1.6  'lin "")))

    (%euro-make-spec "OnePoleFilter" OnePoleFilter "op" 'flt 128
      (lambda (sr) (OnePoleFilter 1500.0 sr))
      (list (%euro-cutoff-knob "Cutoff" 40.0 14000.0 1500.0)
            (list 'meter "Slope" (lambda (m) "6 dB/oct LP+HP"))))

    (%euro-make-spec "CombFilter" CombFilter "comb" 'flt 148
      (lambda (sr) (CombFilter 6.0 0.65 0.5 sr))
      (list (%euro-param-knob "Delay" 'delay-ms 0.5 40.0 6.0 'log "ms")
            (%euro-param-knob "Fdbk"  'feedback -0.92 0.92 0.65 'lin "")
            (%euro-param-knob "Mix"   'mix      0.0 1.0 0.5 'lin "")))

    ;; ---- 4. Envelopes & LFOs (3) ----
    (%euro-make-spec "LFO" LFO "lfo" 'env 148
      (lambda (sr) (LFO 2.2 1.0 'sine sr))
      (list (%euro-param-knob "Rate"  'rate  0.05 30.0 2.2 'log "Hz")
            (%euro-param-knob "Depth" 'depth 0.0  2.0  1.0 'lin "")
            (list 'cycle "Wave" '(sine tri saw square uni)
                  (lambda (m) (field m 'wave))
                  (lambda (m v) (m 'set-wave! v)))))

    (%euro-make-spec "ADSR" ADSR "adsr" 'env 164
      (lambda (sr) (ADSR 0.008 0.16 0.45 0.22 sr))
      (list (list 'adsr-plot)
            (%euro-param-knob "Atk" 'attack  0.002 1.5 0.008 'log "s")
            (%euro-param-knob "Dec" 'decay   0.005 2.0 0.16  'log "s")
            (%euro-param-knob "Sus" 'sustain 0.0   1.0 0.45  'lin "")
            (%euro-param-knob "Rel" 'release 0.005 2.5 0.22  'log "s")))

    (%euro-make-spec "SlewLimiter" SlewLimiter "slew" 'env 136
      (lambda (sr) (SlewLimiter 0.02 0.05 sr))
      (list (%euro-param-knob "Rise" 'rise 0.001 0.5 0.02 'log "s")
            (%euro-param-knob "Fall" 'fall 0.001 0.5 0.05 'log "s")))

    ;; ---- 5. Control Voltage (CV) Processors & Sequencers (6) ----
    (%euro-make-spec "Quantizer" Quantizer "qnt" 'cv 148
      (lambda (sr) (Quantizer 'pentatonic 0.0))
      (list (list 'cycle "Scale" '(pentatonic major minor dorian blues phrygian whole-tone chromatic)
                  (lambda (m) (field m 'scale-name))
                  (lambda (m v) (m 'set-scale! v)))
            (%euro-param-knob "Root" 'root 0.0 11.0 0.0 'lin "st")))

    (%euro-make-spec "SampleAndHold" SampleAndHold "sh" 'cv 130
      (lambda (sr) (SampleAndHold))
      (list (list 'meter "Held CV"
                  (lambda (m)
                    (let ((v (((field m 'state) 'select 0 0) 'item)))
                      (%euro-fmt-val v "V"))))
            (list 'button "Reset S&H" (lambda (m) (m 'reset!)))))

    (%euro-make-spec "Attenuverter" Attenuverter "att" 'cv 136
      (lambda (sr) (Attenuverter 1.0 0.0))
      (list (%euro-param-knob "Scale"  'scale  -2.0 2.0 1.0 'lin "")
            (%euro-param-knob "Offset" 'offset -2.0 2.0 0.0 'lin "V")))

    (%euro-make-spec "Clock" Clock "clk" 'cv 144
      (lambda (sr) (Clock 124.0 4.0 sr))
      (list (list 'knob "BPM"
                  (lambda (m) (field m 'bpm))
                  (lambda (m v) (m 'set-bpm! v))
                  30.0 240.0 124.0 'lin "BPM")
            (list 'cycle "Subdiv" '(1 2 3 4 6 8)
                  (lambda (m) (inexact->exact (round (field m 'subdiv))))
                  (lambda (m v) (m 'set-subdiv! v)))
            (list 'meter "Step" (lambda (m) (format "#~a" (modulo (field m 'step-count) 16))))
            (list 'button "Sync Reset" (lambda (m) (m 'reset!)))))

    (%euro-make-spec "StepSequencer" StepSequencer "seq" 'cv 236
      (lambda (sr) (StepSequencer (map midi->voct '(48 51 55 58 60 58 55 51))))
      (list (list 'seq-grid)
            (list 'button "Reset Step" (lambda (m) (m 'reset!)))))

    (%euro-make-spec "MidiToCV" MidiToCV "midi" 'cv 146
      (lambda (sr) (MidiToCV))
      (list (list 'meter "Note"
                  (lambda (m)
                    (let ((n (field m 'cur-note)))
                      (if (< n 0) "---" (format "MIDI ~a" n)))))
            (list 'meter "Gate"
                  (lambda (m) (if (> (field m 'cur-gate) 0.5) "HIGH (1.0)" "LOW (0.0)")))
            (list 'button "Trig C4"
                  (lambda (m)
                    (m 'handle-midi! (list 'note-on 0 60 110))))
            (list 'button "Gate Off"
                  (lambda (m)
                    (m 'reset!)))))

    ;; ---- 6. Differentiable Audio Effects (4) ----
    (%euro-make-spec "DelayFX" DelayFX "dly" 'fx 150
      (lambda (sr) (DelayFX 220.0 0.42 0.30 1000.0 sr))
      (list (%euro-param-knob "Time" 'time-ms  10.0 800.0 220.0 'log "ms")
            (%euro-param-knob "Fdbk" 'feedback 0.0  0.90  0.42  'lin "")
            (%euro-param-knob "Mix"  'mix      0.0  1.0   0.30  'lin "")))

    (%euro-make-spec "ChorusFX" ChorusFX "chr" 'fx 150
      (lambda (sr) (ChorusFX 0.8 3.5 0.45 sr))
      (list (%euro-param-knob "Rate"  'rate  0.08 8.0 0.8 'log "Hz")
            (%euro-param-knob "Depth" 'depth 0.3  7.5 3.5 'lin "ms")
            (%euro-param-knob "Mix"   'mix   0.0  1.0 0.45 'lin "")))

    (%euro-make-spec "OverdriveFX" OverdriveFX "od" 'fx 148
      (lambda (sr) (OverdriveFX 3.2 0.15 1.0))
      (list (%euro-param-knob "Drive" 'drive 0.5 14.0 3.2 'log "")
            (%euro-param-knob "Asym"  'asym  -0.8 0.8 0.15 'lin "")
            (%euro-param-knob "Mix"   'mix   0.0 1.0  1.0  'lin "")))

    (%euro-make-spec "ReverbFX" ReverbFX "rev" 'fx 138
      (lambda (sr) (ReverbFX 0.78 0.30 sr))
      (list (%euro-param-knob "Decay" 'decay 0.10 0.93 0.78 'lin "")
            (%euro-param-knob "Mix"   'mix   0.0  1.0  0.30 'lin "")))))

(define (eurorack-find-spec-by-name name)
  (let loop ((xs *eurorack-catalog*))
    (cond ((null? xs) #f)
          ((string=? (dict-ref (car xs) 'name) name) (car xs))
          (else (loop (cdr xs))))))

(define (eurorack-find-spec-for-module mod)
  (let loop ((xs *eurorack-catalog*))
    (cond ((null? xs) #f)
          ((is-a? mod (dict-ref (car xs) 'class)) (car xs))
          (else (loop (cdr xs))))))

;; ==================== Differentiable Autograd Sound-Match Helpers ====================

(define (%euro-signal-rank mod)
  "Topological signal-flow rank (0..7) across all 26 Eurorack module classes for acyclic matrix discovery."
  (cond
    ((or (is-a? mod Clock) (is-a? mod StepSequencer) (is-a? mod MidiToCV)
         (is-a? mod SampleAndHold) (is-a? mod Quantizer) (is-a? mod SlewLimiter)
         (is-a? mod LFO) (is-a? mod ADSR) (is-a? mod Attenuverter)) 0)
    ((is-a? mod NoiseGen) 1)
    ((or (is-a? mod VCO) (is-a? mod SuperSaw) (is-a? mod KarplusStrong)) 2)
    ((or (is-a? mod RingMod) (is-a? mod Wavefolder) (is-a? mod Crossfader) (is-a? mod Mixer)) 3)
    ((or (is-a? mod SVF) (is-a? mod LadderFilter) (is-a? mod OnePoleFilter) (is-a? mod CombFilter)) 4)
    ((is-a? mod VCA) 5)
    ((or (is-a? mod OverdriveFX) (is-a? mod DelayFX) (is-a? mod ChorusFX)) 6)
    (else 7)))

(define (%euro-param-bounds pname)
  "Return musical `(cons lo hi)` clamping bounds for any trainable Eurorack module parameter."
  (case pname
    ((voct)        (cons -3.0 3.0))
    ((fine)        (cons -0.15 0.15))
    ((pw)          (cons 0.08 0.92))
    ((fm-amt)      (cons 0.0 1.2))
    ((detune)      (cons 0.0 0.08))
    ((mix)         (cons 0.0 1.0))
    ((level)       (cons 0.0 2.0))
    ((damping)     (cons 0.05 0.98))
    ((decay)       (cons 0.02 1.2))
    ((drive)       (cons 0.3 5.0))
    ((fold)        (cons 0.3 8.0))
    ((offset)      (cons -1.0 1.0))
    ((sym)         (cons -0.8 0.8))
    ((cutoff-voct) (cons -3.5 6.2))
    ((q)           (cons 0.4 10.0))
    ((res)         (cons 0.0 0.92))
    ((attack)      (cons 0.001 0.12))
    ((sustain)     (cons 0.0 1.0))
    ((release)     (cons 0.01 0.8))
    ((gain)        (cons 0.05 2.0))
    ((bias)        (cons -0.5 0.5))
    ((rate)        (cons 0.1 20.0))
    ((depth)       (cons 0.0 1.0))
    ((depth-ms)    (cons 0.2 12.0))
    ((rise)        (cons 0.001 0.3))
    ((fall)        (cons 0.001 0.3))
    ((scale)       (cons -2.0 2.0))
    ((time-ms)     (cons 2.0 380.0))
    ((feedback)    (cons -0.88 0.88))
    ((damp)        (cons 0.05 0.95))
    ((g1 g2 g3 g4) (cons -2.0 2.0))
    ((master)      (cons 0.1 2.0))
    (else          (cons -4.0 4.0))))

(define (%euro-clone-module-at-sr mod new-sr)
  "Clone any mounted EurorackModule at `new-sr`, copying all continuous params & discrete modes."
  (let* ((spec  (eurorack-find-spec-for-module mod))
         (clone (if spec ((dict-ref spec 'factory) new-sr) #f)))
    (when clone
      (for-each
        (lambda (kv)
          (let* ((pname (car kv))
                 (src-p (cdr kv))
                 (dst-p (try (clone 'param pname) (catch _ #f))))
            (when (and dst-p (tensor? dst-p))
              (no-grad
                (dst-p 'copy! ((src-p 'detach) 'to (dst-p 'dtype)))))))
        (field mod 'param-alist))
      (cond
        ((is-a? mod VCO)
         (clone 'set-wave! (field mod 'wave))
         (clone 'set-fm-mode! (field mod 'fm-mode)))
        ((is-a? mod LFO)         (clone 'set-wave! (field mod 'wave)))
        ((is-a? mod SVF)         (set-field! clone 'default-out (field mod 'default-out)))
        ((is-a? mod VCA)         (set-field! clone 'exp-mode? (field mod 'exp-mode?)))
        ((is-a? mod Quantizer)
         (clone 'set-scale! (field mod 'scale-name)))
        ((is-a? mod Clock)
         (clone 'set-bpm!    (field mod 'bpm))
         (clone 'set-subdiv! (field mod 'subdiv)))
        (else #f)))
    clone))

(define (%euro-load-sound-file path)
  "Load a WAV sound file directly via `audio-load`, or transcode MP3/FLAC/OGG/AIFF via ffmpeg if available."
  (try
    (audio-load path)
    (catch wav-err
      (let* ((tmp-wav (format "/tmp/litorch_match_in_~a.wav" (inexact->exact (floor (* 1000.0 (time-ms))))))
             (cmd (format "ffmpeg -y -v error -i ~s -ac 1 -ar 16000 -sample_fmt s16 ~s" path tmp-wav))
             (res (shell-exec cmd)))
        (if (and (= (car res) 0) (file-exists? tmp-wav))
            (audio-load tmp-wav)
            (error (format "Could not load sound file ~s: ~a" path wav-err)))))))

;; ==================== Eurorack Studio GUI Class ====================

(define-class EurorackStudio ()
  "Interactive Qt 6 Eurorack Modular Rack, Module Control Panels, and VCS3/MatrixBrute Connection Matrix."
  (fields
    (sr 48000.0)
    (block-size 512)
    (rack #f)
    (audio-out #f)
    (midi-in #f)
    (audio-enabled? #t)
    (audio-device "default")
    (master-vol 0.72)
    (out-mod #f)
    (out-jack 'out)
    (selected-mod #f)
    (rack-scroll-x 0)
    (rack-w 1240)
    (rack-h 330)
    (mat-w  840)
    (mat-h  320)
    (mat-mode 'primary)   ; 'primary | 'all | 'cv | 'audio
    (mat-scroll-r 0)
    (mat-scroll-c 0)
    (mat-rows '#())       ; vector of (label mod-sym jack-sym kind)
    (mat-cols '#())       ; vector of (label mod-sym jack-sym kind)
    (sel-row -1)
    (sel-col -1)
    (mat-dragging? #f)
    (mat-drag-y 0)
    (mat-drag-g0 0.0)
    (knob-hitboxes '())   ; list of (x y w h kind mod-sym spec extra)
    (active-drag #f)      ; #f or (list 'knob mod spec start-y start-norm) or (list 'seq mod step)
    (last-scope-samples '())
    (peak-level 0.0)
    (mod-counter (make-dict))
    ;; Qt Widgets
    win root rack-canvas mat-canvas scope-canvas kbd-canvas
    cb-cat cb-mod cb-preset cb-out cb-mat-mode cb-match-mode
    lbl-status lbl-target lbl-pin sld-pin sld-vol chk-audio
    ;; Differentiable Autograd Sound-Match state (16 kHz x 4096 samples = 0.256 s)
    (match-sr 16000.0)
    (match-len 4096)
    (target-wav #f)
    (target-f0 #f)
    (target-label "Built-in Reference Synth")
    (timer #f)
    (in-tick? #f)
    (tick-count 0)
    (last-anim-sig #f))

  (constructor args
    "Create an interactive EurorackStudio: `(EurorackStudio ['rack existing-rack] ['audio-device \"default\"] ['preset 0])`."
    (let ((init-rack #f) (init-preset 0))
      (let loop ((xs args))
        (when (not (null? xs))
          (cond
            ((eq? (car xs) 'rack)         (setq init-rack (cadr xs)) (loop (cddr xs)))
            ((eq? (car xs) 'audio-device) (setq audio-device (cadr xs)) (loop (cddr xs)))
            ((eq? (car xs) 'preset)       (setq init-preset (cadr xs)) (loop (cddr xs)))
            ((eq? (car xs) 'sr)           (setq sr (exact->inexact (cadr xs))) (loop (cddr xs)))
            (else (loop (cdr xs))))))
      (setq rack (if init-rack init-rack (Rack sr)))
      (self '%build-ui!)
      (if init-rack
          (begin
            (self '%sync-after-rack-change!)
            (self 'redraw-all!))
          (self 'load-preset! init-preset))))

  ;; ---- Unique Module ID Generator ----
  (method (%next-mod-id pfx)
    (let loop ((k (+ 1 (dict-ref mod-counter pfx 0))))
      (let ((sym (string->symbol (format "~a~a" pfx k))))
        (if (assq sym (field rack 'modules))
            (loop (+ k 1))
            (begin
              (dict-set! mod-counter pfx k)
              sym)))))

  ;; ---- Add / Remove / Reorder Modules Interactively ----
  (method (add-module-by-name! class-name)
    "Instantiate and mount a module class from `lib/modular.scm` by name (e.g. \"VCO\", \"LadderFilter\")."
    (let ((spec (eurorack-find-spec-by-name class-name)))
      (unless spec (error "EurorackStudio: unknown module class" class-name))
      (let* ((sym (self '%next-mod-id (dict-ref spec 'prefix)))
             (mod ((dict-ref spec 'factory) sr)))
        (rack 'add! sym mod)
        (setq selected-mod sym)
        ;; Auto-scroll right so the newly added module is visible
        (let ((tot-w (self '%total-rack-width)))
          (when (> tot-w rack-w)
            (setq rack-scroll-x (- tot-w rack-w))))
        (self '%sync-after-rack-change!)
        (self 'redraw-all!)
        (lbl-status.set-text! (format "Mounted ~a as ~a (~a modules in rack)"
                                      class-name sym (length (field rack 'modules))))
        sym)))

  (method (remove-selected!)
    "Remove the currently selected module from the rack and detach its matrix pins."
    (when (and selected-mod (assq selected-mod (field rack 'modules)))
      (let ((dead selected-mod))
        (rack 'remove! dead)
        (let ((ms (field rack 'modules)))
          (setq selected-mod (if (null? ms) #f (caar ms))))
        (when (eq? out-mod dead) (setq out-mod #f))
        (self '%sync-after-rack-change!)
        (self 'redraw-all!)
        (lbl-status.set-text! (format "Removed ~a from rack" dead))))
    self)

  (method (move-selected! delta)
    "Move the selected module left (-1) or right (+1) on the Eurorack rails."
    (when (and selected-mod (assq selected-mod (field rack 'modules)))
      (rack 'move! selected-mod delta)
      (self '%rebuild-matrix-axes!)
      (self 'redraw-all!))
    self)

  ;; ---- 4 Built-in Starter Eurorack Systems ----
  (method (load-preset! idx)
    "Load one of 4 starter Eurorack systems (0: Moog Subtractive, 1: West-Coast Buchla, 2: Karplus Pluck, 3: Empty)."
    (setq rack (Rack sr)
          mod-counter (make-dict)
          rack-scroll-x 0
          mat-scroll-r 0
          mat-scroll-c 0
          sel-row -1
          sel-col -1)
    (case idx
      ((0) ; 1. East-Coast Moog Subtractive Sequence
       (rack 'add! 'clk1  (Clock 122.0 4.0 sr))
       (rack 'add! 'seq1  (StepSequencer (map midi->voct '(48 48 55 51 58 55 51 46))))
       (rack 'add! 'slew1 (SlewLimiter 0.012 0.015 sr))
       (rack 'add! 'vco1  (VCO 0.0 'saw 0.45 0.20 sr))
       (rack 'add! 'lfo1  (LFO 3.2 0.5 'sine sr))
       (rack 'add! 'lad1  (LadderFilter 520.0 0.48 1.9 sr))
       (rack 'add! 'adsr1 (ADSR 0.005 0.16 0.25 0.16 sr))
       (rack 'add! 'vca1  (VCA 1.0 0.0 #f))
       (rack 'add! 'dly1  (DelayFX 245.0 0.38 0.26 1000.0 sr))
       (rack 'patch! 'clk1  'trig 'seq1  'trig   1.0)
       (rack 'patch! 'seq1  'cv   'slew1 'in     1.0)
       (rack 'patch! 'slew1 'out  'vco1  'v/oct  1.0)
       (rack 'patch! 'lfo1  'sine 'vco1  'pw     0.45)
       (rack 'patch! 'vco1  'saw  'lad1  'in     0.85)
       (rack 'patch! 'vco1  'sub  'lad1  'in     0.35)
       (rack 'patch! 'clk1  'gate 'adsr1 'gate   1.0)
       (rack 'patch! 'adsr1 'out  'lad1  'cutoff 0.68)
       (rack 'patch! 'lad1  'out  'vca1  'in     1.0)
       (rack 'patch! 'adsr1 'out  'vca1  'cv     1.0)
       (rack 'patch! 'vca1  'out  'dly1  'in     1.0)
       (setq out-mod 'dly1 out-jack 'out selected-mod 'vco1))

      ((1) ; 2. West-Coast Buchla Wavefolder + S&H Quantizer Generative
       (rack 'add! 'clk1  (Clock 138.0 4.0 sr))
       (rack 'add! 'noise1 (NoiseGen 1.0 sr))
       (rack 'add! 'sh1   (SampleAndHold))
       (rack 'add! 'qnt1  (Quantizer 'pentatonic 0.0))
       (rack 'add! 'vco1  (VCO -0.25 'sine 0.5 0.35 sr))
       (rack 'add! 'fold1 (Wavefolder 3.4 0.1 1.0))
       (rack 'add! 'svf1  (SVF 900.0 2.2 'lp sr))
       (rack 'add! 'adsr1 (ADSR 0.004 0.14 0.15 0.18 sr))
       (rack 'add! 'vca1  (VCA 1.0 0.0 #f))
       (rack 'add! 'rev1  (ReverbFX 0.78 0.32 sr))
       (rack 'patch! 'noise1 'white 'sh1   'in     1.0)
       (rack 'patch! 'clk1   'trig  'sh1   'trig   1.0)
       (rack 'patch! 'sh1    'out   'qnt1  'in     1.0)
       (rack 'patch! 'qnt1   'out   'vco1  'v/oct  1.0)
       (rack 'patch! 'vco1   'sine  'fold1 'in     0.95)
       (rack 'patch! 'adsr1  'out   'fold1 'fold   0.75)
       (rack 'patch! 'fold1  'out   'svf1  'in     0.90)
       (rack 'patch! 'clk1   'gate  'adsr1 'gate   1.0)
       (rack 'patch! 'adsr1  'out   'svf1  'cutoff 0.55)
       (rack 'patch! 'svf1   'lp    'vca1  'in     1.0)
       (rack 'patch! 'adsr1  'out   'vca1  'cv     1.0)
       (rack 'patch! 'vca1   'out   'rev1  'in     1.0)
       (setq out-mod 'rev1 out-jack 'out selected-mod 'fold1))

      ((2) ; 3. Karplus-Strong Plucked Resonator + Chorus + Reverb
       (rack 'add! 'clk1   (Clock 110.0 2.0 sr))
       (rack 'add! 'seq1   (StepSequencer (map midi->voct '(52 55 59 62 64 59 55 50))))
       (rack 'add! 'noise1 (NoiseGen 1.0 sr))
       (rack 'add! 'adsr1  (ADSR 0.001 0.015 0.0 0.015 sr))
       (rack 'add! 'vca1   (VCA 1.0 0.0 #f))
       (rack 'add! 'ks1    (KarplusStrong -0.5 0.978 0.00018 sr))
       (rack 'add! 'chr1   (ChorusFX 0.7 3.0 0.40 sr))
       (rack 'add! 'rev1   (ReverbFX 0.80 0.30 sr))
       (rack 'patch! 'clk1   'trig  'seq1  'trig   1.0)
       (rack 'patch! 'seq1   'cv    'ks1   'v/oct  1.0)
       (rack 'patch! 'clk1   'gate  'adsr1 'gate   1.0)
       (rack 'patch! 'noise1 'white 'vca1  'in     1.8)
       (rack 'patch! 'adsr1  'out   'vca1  'cv     1.0)
       (rack 'patch! 'vca1   'out   'ks1   'in     1.0)
       (rack 'patch! 'ks1    'out   'chr1  'in     1.0)
       (rack 'patch! 'chr1   'out   'rev1  'in     1.0)
       (setq out-mod 'rev1 out-jack 'out selected-mod 'ks1))

      (else ; 4. Empty Rack
       (setq out-mod #f out-jack 'out selected-mod #f)))
    (self '%sync-after-rack-change!)
    (self 'redraw-all!)
    self)

  ;; ---- Sync Matrix Axes & Output Selector ----
  (method (%sync-after-rack-change!)
    (let ((ms (field rack 'modules)))
      (when (and (not (null? ms)) (or (not out-mod) (not (assq out-mod ms))))
        (let ((last-m (car (reverse ms))))
          (setq out-mod (car last-m) out-jack 'out)))
      (when (and (not (null? ms)) (or (not selected-mod) (not (assq selected-mod ms))))
        (setq selected-mod (caar ms))))
    (self '%rebuild-matrix-axes!))

  (method (%rebuild-matrix-axes!)
    (let ((rlist '()) (clist '()))
      (for-each
        (lambda (mp)
          (let* ((mname (car mp))
                 (mod   (cdr mp))
                 (ojs   (if (eq? mat-mode 'primary) (%euro-primary-out-jacks mod) (mod 'output-jacks)))
                 (ijs   (if (eq? mat-mode 'primary) (%euro-primary-in-jacks mod)  (mod 'input-jacks))))
            (for-each
              (lambda (oj)
                (let ((k (%euro-jack-kind mod 'out oj)))
                  (when (or (memq mat-mode '(primary all)) (eq? mat-mode k))
                    (setq rlist (cons (list (format "~a:~a" mname oj) mname oj k) rlist)))))
              ojs)
            (for-each
              (lambda (ij)
                (let ((k (%euro-jack-kind mod 'in ij)))
                  (when (or (memq mat-mode '(primary all)) (eq? mat-mode k))
                    (setq clist (cons (list (format "~a:~a" mname ij) mname ij k) clist)))))
              ijs)))
        (field rack 'modules))
      (setq mat-rows (list->vector (reverse rlist))
            mat-cols (list->vector (reverse clist)))
      (when (>= sel-row (vector-length mat-rows)) (setq sel-row -1))
      (when (>= sel-col (vector-length mat-cols)) (setq sel-col -1))))

  (method (%cable-gain sn sj dn dj)
    (let loop ((cs (field rack 'cables)))
      (cond ((null? cs) 0.0)
            ((and (eq? (list-ref (car cs) 0) sn)
                  (eq? (list-ref (car cs) 1) sj)
                  (eq? (list-ref (car cs) 2) dn)
                  (eq? (list-ref (car cs) 3) dj))
             (let ((g (list-ref (car cs) 4)))
               (if (tensor? g) ((g 'detach) 'item) g)))
            (else (loop (cdr cs))))))

  (method (%jack-connected? mname dir jack)
    (let loop ((cs (field rack 'cables)))
      (cond ((null? cs) #f)
            ((and (eq? dir 'out)
                  (eq? (list-ref (car cs) 0) mname)
                  (eq? (list-ref (car cs) 1) jack)) #t)
            ((and (eq? dir 'in)
                  (eq? (list-ref (car cs) 2) mname)
                  (eq? (list-ref (car cs) 3) jack)) #t)
            (else (loop (cdr cs))))))

  (method (%total-rack-width)
    (let ((x 16))
      (for-each
        (lambda (mp)
          (let* ((sp (eurorack-find-spec-for-module (cdr mp)))
                 (w  (if sp (dict-ref sp 'width 144) 144)))
            (setq x (+ x w 6))))
        (field rack 'modules))
      (+ x 16)))

  ;; ==================== Drawing: Eurorack Skiff & All 26 Module Control Panels ====================

  (method (%draw-knob! c cx cy r label norm val-str accent)
    ;; Outer bezel + tick ring
    (c 'draw-circle cx cy (+ r 2) "#0c0e14" "#384056" 1.0)
    (c 'draw-circle cx cy r "#222634" "#4a546e" 1.5)
    ;; Min/Max ticks (-135 deg .. +135 deg)
    (let* ((a-min (* -2.356 1.0))
           (a-max (*  2.356 1.0))
           (ang   (+ a-min (* norm (- a-max a-min))))
           ;; Convert where 0 = top (-pi/2 in screen coords)
           (sa    (- ang (* 0.5 *euro-pi*)))
           (px    (+ cx (* (- r 3) (cos sa))))
           (py    (+ cy (* (- r 3) (sin sa)))))
      ;; Colored indicator dot ticks around dial
      (for (k 0 8)
        (let* ((ka (+ a-min (* (/ k 8.0) (- a-max a-min))))
               (ks (- ka (* 0.5 *euro-pi*)))
               (tx (+ cx (* (+ r 5) (cos ks))))
               (ty (+ cy (* (+ r 5) (sin ks))))
               (lit? (<= (/ k 8.0) (+ norm 0.04))))
          (c 'draw-circle tx ty 1.3 (if lit? accent "#343b4e") #f 0.0)))
      ;; Pointer line
      (c 'draw-line cx cy px py accent 2.4)
      (c 'draw-circle cx cy 3.0 accent #f 0.0))
    ;; Label & numeric readout
    (c 'draw-text (- cx 24) (- cy r 7) label "#aeb8cc" 8)
    (c 'draw-text (- cx 24) (+ cy r 13) val-str "#eef2ff" 8))

  (method (redraw-rack!)
    (let ((c rack-canvas)
          (ms (field rack 'modules)))
      (setq knob-hitboxes '())
      (c 'clear "#101218")
      ;; Top & bottom brushed aluminum Eurorack rails
      (c 'draw-rect 0 0 rack-w 16 "#3a404c" "#525a6a" 1.0)
      (c 'draw-rect 0 (- rack-h 16) rack-w 16 "#3a404c" "#525a6a" 1.0)
      (c 'draw-line 0 16 rack-w 16 "#6e7788" 1.0)
      (c 'draw-line 0 (- rack-h 16) rack-w (- rack-h 16) "#242830" 1.0)

      (if (null? ms)
          (begin
            (c 'draw-text 40 155 "Empty Eurorack Skiff — pick any module class above and click '+ Add to Rack'!" "#8c9ab8" 14)
            (c 'draw-text 40 185 "All 26 module classes from lib/modular.scm are available (Oscillators, Filters, Envelopes, CV, FX)." "#5f6c88" 11))
          (let ((cur-x (- 14 rack-scroll-x))
                (py 17)
                (ph (- rack-h 34)))
            (for-each
              (lambda (mp)
                (let* ((mname (car mp))
                       (mod   (cdr mp))
                       (sp    (eurorack-find-spec-for-module mod))
                       (cname (if sp (dict-ref sp 'name "Module") "Module"))
                       (cat   (if sp (dict-ref sp 'category 'mod) 'mod))
                       (acc   (%euro-cat-color cat))
                       (mw    (if sp (dict-ref sp 'width 148) 148))
                       (ctrls (if sp (dict-ref sp 'controls '()) '()))
                       (sel?  (eq? mname selected-mod))
                       (out?  (eq? mname out-mod)))
                  ;; Only draw if visible within viewport
                  (when (and (> (+ cur-x mw) 0) (< cur-x rack-w))
                    ;; Module anodized faceplate body
                    (c 'draw-rect cur-x py mw ph
                       (if sel? "#1f2433" "#191d28")
                       (if sel? acc "#384052")
                       (if sel? 2.2 1.0))
                    ;; Category color header strip
                    (c 'draw-rect (+ cur-x 1) (+ py 1) (- mw 2) 24 "#131620" #f 0.0)
                    (c 'draw-rect (+ cur-x 1) (+ py 1) (- mw 2) 4 acc #f 0.0)
                    ;; Realistic silver Eurorack hex screws on rails
                    (c 'draw-circle (+ cur-x 9) 8 4.0 "#8a93a6" "#252a34" 1.0)
                    (c 'draw-circle (+ cur-x mw -9) 8 4.0 "#8a93a6" "#252a34" 1.0)
                    (c 'draw-circle (+ cur-x 9) (- rack-h 8) 4.0 "#8a93a6" "#252a34" 1.0)
                    (c 'draw-circle (+ cur-x mw -9) (- rack-h 8) 4.0 "#8a93a6" "#252a34" 1.0)
                    ;; Title + instance ID + Master OUT badge
                    (c 'draw-text (+ cur-x 6) (+ py 18) (format "~a" cname) "#f0f4ff" 9)
                    (c 'draw-text (+ cur-x mw -44) (+ py 18) (format "[~a]" mname) acc 8)
                    (when out?
                      (c 'draw-rect (+ cur-x mw -32) (+ py 27) 28 12 "#2ee59d" #f 0.0)
                      (c 'draw-text (+ cur-x mw -30) (+ py 36) "OUT" "#0a1612" 7))

                    ;; Record module selection hitbox
                    (setq knob-hitboxes
                          (cons (list cur-x py mw ph 'select-mod mname #f #f) knob-hitboxes))

                    ;; Render tailored controls inside [py+30 .. py+ph-56]
                    (let* ((ctl-y (+ py 34))
                           (knobs (filter (lambda (ct) (eq? (car ct) 'knob)) ctrls))
                           (other (filter (lambda (ct) (not (eq? (car ct) 'knob))) ctrls)))
                      ;; Special top widgets: ADSR live curve or StepSequencer 8-step grid
                      (for-each
                        (lambda (ct)
                          (cond
                            ((eq? (car ct) 'adsr-plot)
                             (let* ((gx (+ cur-x 10)) (gy ctl-y) (gw (- mw 20)) (gh 42)
                                    (a  (%euro-param-val mod 'attack))
                                    (d  (%euro-param-val mod 'decay))
                                    (s  (%euro-clamp (%euro-param-val mod 'sustain) 0.0 1.0))
                                    (rl (%euro-param-val mod 'release))
                                    (tot (+ a d 0.25 rl))
                                    (x0 gx)
                                    (x1 (+ gx (* gw (/ a tot))))
                                    (x2 (+ x1 (* gw (/ d tot))))
                                    (x3 (+ x2 (* gw (/ 0.25 tot))))
                                    (x4 (+ gx gw))
                                    (yb (+ gy gh -4))
                                    (yt (+ gy 4))
                                    (ys (- yb (* (- yb yt) s))))
                               (c 'draw-rect gx gy gw gh "#0d1018" "#2c3448" 1.0)
                               (c 'draw-polyline (list (list x0 yb) (list x1 yt) (list x2 ys)
                                                       (list x3 ys) (list x4 yb))
                                                 acc 2.0)
                               (setq ctl-y (+ ctl-y gh 8))))

                            ((eq? (car ct) 'seq-grid)
                             (let* ((gx (+ cur-x 10)) (gy ctl-y) (gw (- mw 20))
                                    (ns (field mod 'nsteps))
                                    (cs (field mod 'cur-step))
                                    (ps (mod 'param 'steps))
                                    (gl (field mod 'gate-list))
                                    (sw (/ (* 1.0 gw) ns))
                                    (fh 112))
                               (c 'draw-rect gx gy gw fh "#0d1018" "#2c3448" 1.0)
                               (for (i 0 (- ns 1))
                                 (let* ((bx (+ gx (* i sw) 2))
                                        (bw (max 8 (- sw 4)))
                                        (v  (((ps 'select 0 i) 'detach) 'item))
                                        (u  (%euro-clamp (/ (+ v 1.5) 3.0) 0.0 1.0))
                                        (bh (max 4 (* u (- fh 12))))
                                        (by (+ gy fh (- bh) -4))
                                        (on? (> (list-ref gl i) 0.5))
                                        (cur? (= i cs)))
                                   ;; Pitch bar
                                   (c 'draw-rect bx (+ gy 4) bw (- fh 8) "#171c28" #f 0.0)
                                   (c 'draw-rect bx by bw bh
                                      (cond (cur? "#ffffff") (on? acc) (else "#485268")) #f 0.0)
                                   (setq knob-hitboxes
                                         (cons (list bx (+ gy 4) bw (- fh 8) 'seq-pitch mname mod
                                                     (list i (+ gy 4) (- fh 8)))
                                               knob-hitboxes))
                                   ;; Gate LED toggle pad below bar
                                   (let ((led-y (+ gy fh 6)))
                                     (c 'draw-rect bx led-y bw 16
                                        (if on? (if cur? "#2ee59d" acc) "#1d2230")
                                        "#404a62" 1.0)
                                     (c 'draw-text (+ bx 3) (+ led-y 12) (format "~a" (+ i 1))
                                        (if on? "#0b0e14" "#707c98") 8)
                                     (setq knob-hitboxes
                                           (cons (list bx led-y bw 16 'seq-gate mname mod i)
                                                 knob-hitboxes)))))
                               (setq ctl-y (+ ctl-y fh 30))))))
                        other)

                      ;; Rotary knobs in neat 2-column grid (or 1-column if only 1 knob)
                      (let* ((nk   (length knobs))
                             (cols (if (<= nk 1) 1 2))
                             (rad  (if (>= nk 5) 14 16))
                             (row-step (if (>= nk 5) 54 64)))
                        (let loop ((ks knobs) (idx 0))
                          (when (not (null? ks))
                            (let* ((kb  (car ks))
                                   (lbl (list-ref kb 1))
                                   (get (list-ref kb 2))
                                   (lo  (list-ref kb 4))
                                   (hi  (list-ref kb 5))
                                   (crv (list-ref kb 7))
                                   (unt (list-ref kb 8))
                                   (val (get mod))
                                   (u   (%euro-val->norm val lo hi crv))
                                   (col (modulo idx cols))
                                   (row (quotient idx cols))
                                   (cx  (if (= cols 1)
                                            (+ cur-x (* 0.5 mw))
                                            (+ cur-x (* (+ col 0.5) (/ (* 1.0 mw) cols)))))
                                   (cy  (+ ctl-y 22 (* row row-step))))
                              (self '%draw-knob! c cx cy rad lbl u (%euro-fmt-val val unt) acc)
                              (setq knob-hitboxes
                                    (cons (list (- cx rad 6) (- cy rad 6) (* 2 (+ rad 6)) (* 2 (+ rad 6))
                                                'knob mname mod kb)
                                          knob-hitboxes)))
                            (loop (cdr ks) (+ idx 1))))
                        (when (> nk 0)
                          (let ((nrows (quotient (+ nk cols -1) cols)))
                            (setq ctl-y (+ ctl-y (* nrows row-step) 6)))))

                      ;; Remaining pill selectors, toggles, meters, action buttons
                      (for-each
                        (lambda (ct)
                          (let ((kind (car ct)))
                            (when (memq kind '(cycle toggle button meter))
                              (let ((bx (+ cur-x 8)) (bw (- mw 16)) (bh 20))
                                (cond
                                  ((eq? kind 'cycle)
                                   (let ((lbl (list-ref ct 1))
                                         (val ((list-ref ct 3) mod)))
                                     (c 'draw-rect bx ctl-y bw bh "#141926" acc 1.0)
                                     (c 'draw-text (+ bx 5) (+ ctl-y 14)
                                        (format "~a: ~a" lbl val) "#e8eefc" 8)
                                     (setq knob-hitboxes
                                           (cons (list bx ctl-y bw bh 'cycle mname mod ct)
                                                 knob-hitboxes))))
                                  ((eq? kind 'toggle)
                                   (let* ((lbl (list-ref ct 1))
                                          (on? ((list-ref ct 2) mod)))
                                     (c 'draw-rect bx ctl-y bw bh
                                        (if on? "#1e3a2f" "#141926")
                                        (if on? "#2ee59d" "#3b445c") 1.0)
                                     (c 'draw-circle (+ bx 10) (+ ctl-y 10) 4.0
                                        (if on? "#2ee59d" "#3c445a") #f 0.0)
                                     (c 'draw-text (+ bx 20) (+ ctl-y 14) lbl "#e8eefc" 8)
                                     (setq knob-hitboxes
                                           (cons (list bx ctl-y bw bh 'toggle mname mod ct)
                                                 knob-hitboxes))))
                                  ((eq? kind 'button)
                                   (let ((lbl (list-ref ct 1)))
                                     (c 'draw-rect bx ctl-y bw bh "#262d42" "#525e7d" 1.0)
                                     (c 'draw-text (+ bx 8) (+ ctl-y 14) lbl "#f0f4ff" 8)
                                     (setq knob-hitboxes
                                           (cons (list bx ctl-y bw bh 'button mname mod ct)
                                                 knob-hitboxes))))
                                  ((eq? kind 'meter)
                                   (let ((lbl (list-ref ct 1))
                                         (txt ((list-ref ct 2) mod)))
                                     (c 'draw-rect bx ctl-y bw bh "#0e111a" "#283044" 1.0)
                                     (c 'draw-text (+ bx 5) (+ ctl-y 14)
                                        (format "~a: ~a" lbl txt) "#38e8ff" 8))))
                                (setq ctl-y (+ ctl-y bh 5))))))
                        other))

                    ;; Bottom 3.5mm Patch Jack Bay (Inputs top row, Outputs bottom row)
                    (let* ((jb-y (+ py ph -50))
                           (ijs  (mod 'input-jacks))
                           (ojs  (mod 'output-jacks)))
                      (c 'draw-rect (+ cur-x 4) jb-y (- mw 8) 46 "#11141d" "#2b3244" 1.0)
                      ;; Input jacks
                      (let ((ni (max 1 (length ijs))))
                        (let loop ((xs ijs) (i 0))
                          (when (not (null? xs))
                            (let* ((jk  (car xs))
                                   (jx  (+ cur-x 6 (* (+ i 0.5) (/ (- mw 12.0) ni))))
                                   (jy  (+ jb-y 11))
                                   (con? (self '%jack-connected? mname 'in jk))
                                   (ring (if con? "#38e8ff" "#7d879c")))
                              (c 'draw-circle jx jy 5.0 "#080a0e" ring 1.6)
                              (c 'draw-text (- jx 8) (+ jy 12) (%euro-short-jack jk) "#8fa0be" 6))
                            (loop (cdr xs) (+ i 1)))))
                      ;; Output jacks
                      (let ((no (max 1 (length ojs))))
                        (let loop ((xs ojs) (i 0))
                          (when (not (null? xs))
                            (let* ((jk  (car xs))
                                   (jx  (+ cur-x 6 (* (+ i 0.5) (/ (- mw 12.0) no))))
                                   (jy  (+ jb-y 32))
                                   (con? (self '%jack-connected? mname 'out jk))
                                   (ring (if con? "#ffbe3b" "#9a7e4a")))
                              (c 'draw-circle jx jy 5.0 "#080a0e" ring 1.6)
                              (c 'draw-text (- jx 8) (+ jy 12) (%euro-short-jack jk) "#d8ba7c" 6))
                            (loop (cdr xs) (+ i 1)))))))
                  (setq cur-x (+ cur-x mw 6))))
              ms)))))

  ;; ==================== Drawing: Dynamic CV & Audio Connection Matrix ====================

  (method (%mat-geom)
    ;; Returns (list x0 y0 cell-w cell-h vis-rows vis-cols)
    (let* ((x0 94) (y0 56)
           (nr (vector-length mat-rows))
           (nc (vector-length mat-cols))
           (vis-r (min (max 1 (- nr mat-scroll-r)) 16))
           (vis-c (min (max 1 (- nc mat-scroll-c)) 20))
           (cw (max 22 (min 40 (quotient (- mat-w x0 10) (max 1 vis-c)))))
           (ch (max 16 (min 24 (quotient (- mat-h y0 8)  (max 1 vis-r))))))
      (list x0 y0 cw ch vis-r vis-c)))

  (method (redraw-matrix!)
    (let* ((c mat-canvas)
           (nr (vector-length mat-rows))
           (nc (vector-length mat-cols))
           (g  (self '%mat-geom))
           (x0 (list-ref g 0)) (y0 (list-ref g 1))
           (cw (list-ref g 2)) (ch (list-ref g 3))
           (vr (list-ref g 4)) (vc (list-ref g 5)))
      (c 'clear "#11141e")
      (c 'draw-text 8 18 "PIN MATRIX" "#f0f4ff" 9)
      (c 'draw-text 8 33 "Row:OUT -> Col:IN" "#7e8ca8" 7)
      (c 'draw-text 8 46 "Audio" "#f2b84b" 7)
      (c 'draw-text 42 46 "| CV" "#48d8ff" 7)

      (if (or (= nr 0) (= nc 0))
          (c 'draw-text 130 140 "Add modules to the rack above to populate the Audio & CV Connection Matrix." "#7e8ca8" 11)
          (begin
            ;; Column headers (Input jacks)
            (for (dc 0 (- vc 1))
              (let ((ci (+ mat-scroll-c dc)))
                (when (< ci nc)
                  (let* ((col-info (vector-ref mat-cols ci))
                         (lbl      (list-ref col-info 0))
                         (kind     (list-ref col-info 3))
                         (cx       (+ x0 (* dc cw)))
                         (hdr-col  (if (eq? kind 'audio) "#f2b84b" "#48d8ff")))
                    (c 'draw-rect cx 4 (- cw 2) (- y0 8)
                       (if (= ci sel-col) "#252e45" "#171c29") "#2c3448" 1.0)
                    ;; Split "mod:jack" across two crisp lines
                    (let* ((parts (let find ((k 0))
                                    (cond ((>= k (string-length lbl)) (list lbl ""))
                                          ((eq? (string-ref lbl k) #\:)
                                           (list (substring lbl 0 k)
                                                 (substring lbl (+ k 1) (string-length lbl))))
                                          (else (find (+ k 1)))))))
                      (c 'draw-text (+ cx 2) 21 (car parts) hdr-col 7)
                      (c 'draw-text (+ cx 2) 38 (cadr parts) "#d0daf0" 7))))))

            ;; Row headers (Output jacks) + Illuminated Bipolar Pin Cells
            (for (dr 0 (- vr 1))
              (let ((ri (+ mat-scroll-r dr)))
                (when (< ri nr)
                  (let* ((row-info (vector-ref mat-rows ri))
                         (rlbl     (list-ref row-info 0))
                         (sn       (list-ref row-info 1))
                         (sj       (list-ref row-info 2))
                         (rkind    (list-ref row-info 3))
                         (ry       (+ y0 (* dr ch)))
                         (rcol     (if (eq? rkind 'audio) "#f2b84b" "#48d8ff")))
                    (c 'draw-rect 4 ry (- x0 8) (- ch 2)
                       (if (= ri sel-row) "#252e45" "#171c29") "#2c3448" 1.0)
                    (c 'draw-text 8 (+ ry (- ch 6)) rlbl rcol 7)

                    (for (dc 0 (- vc 1))
                      (let ((ci (+ mat-scroll-c dc)))
                        (when (< ci nc)
                          (let* ((col-info (vector-ref mat-cols ci))
                                 (dn       (list-ref col-info 1))
                                 (dj       (list-ref col-info 2))
                                 (gain     (self '%cable-gain sn sj dn dj))
                                 (cx       (+ x0 (* dc cw)))
                                 (sel?     (and (= ri sel-row) (= ci sel-col)))
                                 (self-fb? (eq? sn dn))
                                 (bg       (cond
                                             ((> gain 0.01)  "#173f33")
                                             ((< gain -0.01) "#421b30")
                                             (self-fb?       "#191922")
                                             (else           "#161a24")))
                                 (bd       (cond
                                             (sel?           "#ffffff")
                                             ((> gain 0.01)  "#2ee59d")
                                             ((< gain -0.01) "#f45b84")
                                             (else           "#283044"))))
                            (c 'draw-rect cx ry (- cw 2) (- ch 2) bg bd (if sel? 1.8 1.0))
                            ;; Illuminated VCS3 pin LED + gain value
                            (if (> (abs gain) 0.01)
                                (let* ((pin-c (if (> gain 0.0) "#2ee59d" "#ff5c8a"))
                                       (txt-c (if (> gain 0.0) "#d8fff0" "#ffd8e4"))
                                       (pr    (+ 2.2 (* 3.4 (min 1.0 (abs gain))))))
                                  (c 'draw-circle (+ cx (- cw 9)) (+ ry (* 0.5 (- ch 2))) pr pin-c #f 0.0)
                                  (when (>= cw 28)
                                    (c 'draw-text (+ cx 2) (+ ry (- ch 5))
                                       (format "~a" (/ (round (* gain 10.0)) 10.0)) txt-c 6)))
                                (c 'draw-circle (+ cx (* 0.5 (- cw 2))) (+ ry (* 0.5 (- ch 2))) 1.8 "#2f374c" #f 0.0))))))))))))))

  ;; ==================== Drawing: CRT Oscilloscope & Mini Keyboard ====================

  (method (redraw-scope!)
    (let ((c scope-canvas) (w 370) (h 138))
      (c 'clear "#081210")
      (c 'draw-line 0 (* 0.5 h) w (* 0.5 h) "#143028" 1.0)
      (c 'draw-line (* 0.5 w) 0 (* 0.5 w) h "#143028" 1.0)
      (c 'draw-rect 1 1 (- w 2) (- h 2) #f "#245444" 1.0)
      (c 'draw-text 8 15 (format "SCOPE  OUT: ~a:~a  |  PK ~a"
                                 (or out-mod "-") out-jack
                                 (/ (round (* peak-level 100.0)) 100.0))
         "#3ae8a8" 8)
      (when (>= (length last-scope-samples) 2)
        (let* ((n   (length last-scope-samples))
               (pts (let loop ((i 0) (xs last-scope-samples) (acc '()))
                      (if (null? xs)
                          (reverse acc)
                          (let ((px (* (/ i (- n 1.0)) w))
                                (py (- (* 0.5 h) (* (%euro-clamp (car xs) -1.0 1.0) (* 0.40 h)))))
                            (loop (+ i 1) (cdr xs) (cons (list px py) acc)))))))
          (c 'draw-polyline pts "#32ffaa" 1.8)))))

  (method (redraw-keyboard!)
    (let* ((c kbd-canvas) (w 370) (h 76)
           (whites '(60 62 64 65 67 69 71 72))
           (blacks '((0 61) (1 63) (3 66) (4 68) (5 70)))
           (ww (/ (* 1.0 w) (length whites))))
      (c 'clear "#141720")
      (for (i 0 (- (length whites) 1))
        (let ((wx (* i ww)))
          (c 'draw-rect wx 2 (- ww 2) (- h 4) "#e6ecf5" "#303848" 1.0)))
      (for-each
        (lambda (bp)
          (let ((bx (- (* (+ (car bp) 1) ww) (* 0.32 ww))))
            (c 'draw-rect bx 2 (* 0.64 ww) (* 0.58 h) "#171a24" "#3c445a" 1.0)))
        blacks)
      (c 'draw-text 6 (- h 7) "C4" "#222836" 8)
      (c 'draw-text (- w 24) (- h 7) "C5" "#222836" 8)))

  (method (redraw-all!)
    (self 'redraw-rack!)
    (self 'redraw-matrix!)
    (self 'redraw-scope!)
    (self 'redraw-keyboard!)
    self)

  ;; ==================== Mouse Interaction Handlers ====================

  (method (%hit-rack-at x y)
    (let loop ((hs knob-hitboxes))
      (if (null? hs)
          #f
          (let* ((h (car hs))
                 (hx (list-ref h 0)) (hy (list-ref h 1))
                 (hw (list-ref h 2)) (hh (list-ref h 3)))
            (if (and (>= x hx) (<= x (+ hx hw)) (>= y hy) (<= y (+ hy hh)))
                h
                (loop (cdr hs)))))))

  (method (%on-rack-press x y btn)
    (let ((hit (self '%hit-rack-at x y)))
      (when hit
        (let ((kind  (list-ref hit 4))
              (mname (list-ref hit 5))
              (mod   (list-ref hit 6))
              (extra (list-ref hit 7)))
          (setq selected-mod mname)
          (cond
            ((eq? kind 'knob)
             (let* ((get (list-ref extra 2))
                    (set (list-ref extra 3))
                    (lo  (list-ref extra 4))
                    (hi  (list-ref extra 5))
                    (def (list-ref extra 6))
                    (crv (list-ref extra 7)))
               (if (= btn 2) ; Right-click resets knob to default!
                   (begin (set mod def) (setq active-drag #f))
                   (setq active-drag (list 'knob mod extra y (%euro-val->norm (get mod) lo hi crv))))))
            ((eq? kind 'cycle)
             (let* ((opts (list-ref extra 2))
                    (cur  ((list-ref extra 3) mod))
                    (set  (list-ref extra 4))
                    (nxt  (let find ((xs opts))
                            (cond ((null? xs) (car opts))
                                  ((equal? (car xs) cur)
                                   (if (null? (cdr xs)) (car opts) (cadr xs)))
                                  (else (find (cdr xs)))))))
               (set mod nxt)))
            ((eq? kind 'toggle)
             (let ((cur ((list-ref extra 2) mod)))
               ((list-ref extra 3) mod (not cur))))
            ((eq? kind 'button)
             ((list-ref extra 2) mod))
            ((eq? kind 'seq-gate)
             (let* ((idx extra)
                    (cur (list-ref (field mod 'gate-list) idx)))
               (mod 'set-gate! idx (if (> cur 0.5) 0.0 1.0))))
            ((eq? kind 'seq-pitch)
             (let* ((idx (car extra)) (gy (cadr extra)) (gh (caddr extra))
                    (u   (%euro-clamp (- 1.0 (/ (- y gy) (max 1.0 gh))) 0.0 1.0))
                    (v   (- (* u 3.0) 1.5)))
               (mod 'set-step! idx v)
               (setq active-drag (list 'seq mod idx gy gh)))))
          (self 'redraw-rack!)))))

  (method (%on-rack-move x y btns)
    (when active-drag
      (cond
        ((eq? (car active-drag) 'knob)
         (let* ((mod  (list-ref active-drag 1))
                (kb   (list-ref active-drag 2))
                (y0   (list-ref active-drag 3))
                (u0   (list-ref active-drag 4))
                (set  (list-ref kb 3))
                (lo   (list-ref kb 4))
                (hi   (list-ref kb 5))
                (crv  (list-ref kb 7))
                (u    (%euro-clamp (+ u0 (/ (- y0 y) 130.0)) 0.0 1.0)))
           (set mod (%euro-norm->val u lo hi crv))
           (self 'redraw-rack!)))
        ((eq? (car active-drag) 'seq)
         (let* ((mod (list-ref active-drag 1))
                (idx (list-ref active-drag 2))
                (gy  (list-ref active-drag 3))
                (gh  (list-ref active-drag 4))
                (u   (%euro-clamp (- 1.0 (/ (- y gy) (max 1.0 gh))) 0.0 1.0))
                (v   (- (* u 3.0) 1.5)))
           (mod 'set-step! idx v)
           (self 'redraw-rack!))))))

  (method (%on-rack-release x y btn)
    (setq active-drag #f))

  (method (%update-pin-label!)
    (if (and (>= sel-row 0) (< sel-row (vector-length mat-rows))
             (>= sel-col 0) (< sel-col (vector-length mat-cols)))
        (let* ((ri (vector-ref mat-rows sel-row))
               (ci (vector-ref mat-cols sel-col))
               (g  (self '%cable-gain (list-ref ri 1) (list-ref ri 2)
                         (list-ref ci 1) (list-ref ci 2))))
          (lbl-pin.set-text! (format "Pin: ~a  --[~a]-->  ~a"
                                     (list-ref ri 0) (/ (round (* g 100.0)) 100.0) (list-ref ci 0)))
          (sld-pin.set-value! (inexact->exact (round (* g 100.0)))))
        (lbl-pin.set-text! "Click or drag any matrix cell to patch Audio/CV (Right-click clears)")))

  (method (%on-mat-press x y btn)
    (let* ((g  (self '%mat-geom))
           (x0 (list-ref g 0)) (y0 (list-ref g 1))
           (cw (list-ref g 2)) (ch (list-ref g 3))
           (nr (vector-length mat-rows))
           (nc (vector-length mat-cols)))
      (when (and (>= x x0) (>= y y0) (> nr 0) (> nc 0))
        (let ((ri (+ mat-scroll-r (inexact->exact (floor (/ (- y y0) ch)))))
              (ci (+ mat-scroll-c (inexact->exact (floor (/ (- x x0) cw))))))
          (when (and (>= ri 0) (< ri nr) (>= ci 0) (< ci nc))
            (setq sel-row ri sel-col ci)
            (let* ((rinfo (vector-ref mat-rows ri))
                   (cinfo (vector-ref mat-cols ci))
                   (sn (list-ref rinfo 1)) (sj (list-ref rinfo 2))
                   (dn (list-ref cinfo 1)) (dj (list-ref cinfo 2))
                   (cur (self '%cable-gain sn sj dn dj)))
              (if (= btn 2) ; Right-click clears pin
                  (begin
                    (rack 'set-cable-gain! sn sj dn dj 0.0)
                    (setq mat-dragging? #f))
                  (let ((nxt (cond ((< (abs cur) 0.02) 1.0)
                                   ((> cur 0.75)       0.5)
                                   ((> cur 0.05)      -0.5)
                                   (else               0.0))))
                    (rack 'set-cable-gain! sn sj dn dj nxt)
                    (setq mat-dragging? #t mat-drag-y y mat-drag-g0 nxt)))
              (self '%update-pin-label!)
              (self 'redraw-matrix!)
              (self 'redraw-rack!)))))))

  (method (%on-mat-move x y btns)
    (when (and mat-dragging? (>= sel-row 0) (>= sel-col 0))
      (let* ((dy (- mat-drag-y y)))
        (when (> (abs dy) 4)
          (let* ((rinfo (vector-ref mat-rows sel-row))
                 (cinfo (vector-ref mat-cols sel-col))
                 (ng (%euro-clamp (+ mat-drag-g0 (/ dy 90.0)) -1.0 1.0)))
            (rack 'set-cable-gain! (list-ref rinfo 1) (list-ref rinfo 2)
                  (list-ref cinfo 1) (list-ref cinfo 2) ng)
            (self '%update-pin-label!)
            (self 'redraw-matrix!)
            (self 'redraw-rack!))))))

  (method (%on-mat-release x y btn)
    (setq mat-dragging? #f))

  ;; ---- On-screen keyboard feeds MidiToCV (or first VCO/SuperSaw + ADSR) ----
  (method (%trigger-kbd-note! midi-note on?)
    (let ((fed-midi? #f))
      (for-each
        (lambda (mp)
          (when (is-a? (cdr mp) MidiToCV)
            (setq fed-midi? #t)
            ((cdr mp) 'handle-midi! (if on? (list 'note-on 0 midi-note 110)
                                            (list 'note-off 0 midi-note 0)))))
        (field rack 'modules))
      (unless fed-midi?
        (when on?
          (let ((voct (midi->voct midi-note)))
            (for-each
              (lambda (mp)
                (when (or (is-a? (cdr mp) VCO) (is-a? (cdr mp) SuperSaw) (is-a? (cdr mp) KarplusStrong))
                  ((cdr mp) 'set-param! 'voct voct)))
              (field rack 'modules))
            (self 'redraw-rack!))))))

  (method (%on-kbd-press x y btn)
    (let* ((w 370) (h 76)
           (whites '(60 62 64 65 67 69 71 72))
           (blacks '((0 61) (1 63) (3 66) (4 68) (5 70)))
           (ww (/ (* 1.0 w) (length whites)))
           (hit-b (if (< y (* 0.58 h))
                      (let loop ((bs blacks))
                        (if (null? bs) #f
                            (let ((bx (- (* (+ (caar bs) 1) ww) (* 0.32 ww))))
                              (if (and (>= x bx) (<= x (+ bx (* 0.64 ww))))
                                  (cadar bs)
                                  (loop (cdr bs))))))
                      #f))
           (note (or hit-b
                     (list-ref whites (min (- (length whites) 1)
                                           (max 0 (inexact->exact (floor (/ x ww)))))))))
      (self '%trigger-kbd-note! note #t)))

  (method (%on-kbd-release x y btn)
    (self '%trigger-kbd-note! 60 #f))

  ;; ==================== Real-Time DSP Tick ====================

  (method (render-block!)
    "Render one audio block from the patched rack, push to AudioOut, and update scope."
    (when midi-in
      (for-each
        (lambda (ev)
          (for-each
            (lambda (mp)
              (when (is-a? (cdr mp) MidiToCV)
                ((cdr mp) 'handle-midi! ev)))
            (field rack 'modules)))
        (midi-in 'poll)))
    (if (and out-mod (assq out-mod (field rack 'modules)))
        (no-grad
          (let* ((sig (rack 'render-out block-size out-mod out-jack))
                 (y   (tanh (* master-vol sig)))
                 (pk  (((tensor-abs y) 'max) 'item))
                 (ds  '()))
            (setq peak-level pk)
            (when (and audio-out audio-enabled?)
              (audio-out 'push! y))
            ;; Downsample 128 points for oscilloscope
            (let ((step (max 1 (quotient block-size 128))))
              (for (i 0 (- block-size 1) step)
                (setq ds (cons ((y 'select 0 i) 'item) ds)))
              (setq last-scope-samples (reverse ds)))
            y))
        (begin
          (setq peak-level 0.0 last-scope-samples '())
          (tensor-zeros (list block-size) 'dtype 'float32))))

  ;; ==================== Differentiable Autograd Sound Matching ====================

  (method (load-target-wav! path)
    "Load a target sound file (WAV, or MP3/FLAC/OGG via ffmpeg), prepare a 16 kHz matching window, and estimate F0."
    (try
      (let* ((loaded  (%euro-load-sound-file path))
             (raw     (car loaded))
             (orig-sr (cadr loaded))
             (prep    (modular-prepare-target raw orig-sr match-sr match-len))
             (f0      (modular-estimate-f0 prep match-sr))
             ;; Short display basename
             (bname   (let loop ((i (- (string-length path) 1)))
                        (cond ((< i 0) path)
                              ((eq? (string-ref path i) #\/) (substring path (+ i 1) (string-length path)))
                              (else (loop (- i 1)))))))
        (setq target-wav prep
              target-f0 f0
              target-label (format "~a (~a Hz)" bname (if f0 (inexact->exact (round f0)) "unpitched")))
        (when lbl-target
          (lbl-target.set-text! (string-append "Target: " target-label)))
        (when lbl-status
          (lbl-status.set-text!
            (format "Loaded target ~s (~a Hz -> ~a samples @ ~a Hz, f0=~a Hz). Click 'Autograd Match!' to approximate."
                    bname orig-sr match-len (inexact->exact match-sr)
                    (if f0 (inexact->exact (round f0)) "N/A"))))
        #t)
      (catch err
        (when lbl-status
          (lbl-status.set-text! (format "Failed to load sound file: ~a" err)))
        #f)))

  (method (%ensure-default-target!)
    ;; Built-in reference timbre (resonant filtered saw + wavefold + envelope) when no file is loaded yet
    (let* ((r (Rack match-sr))
           (g-on (inexact->exact (round (* 0.72 match-len))))
           (gate (tensor-cat (list (tensor-ones (list g-on))
                                   (tensor-zeros (list (- match-len g-on)))) 0))
           (ext  (list (cons 'adsr (list (cons 'gate gate))))))
      (r 'add! 'vco1 (VCO 0.0 'saw 0.42 0.0 match-sr))
      (r 'add! 'fold (Wavefolder 2.4 0.05 1.0))
      (r 'add! 'lad  (LadderFilter 620.0 0.52 2.0 match-sr))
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
              target-label "Built-in Reference (262 Hz)")
        (when lbl-target
          (lbl-target.set-text! (string-append "Target: " target-label))))))

  (method (preview-target!)
    "Play the currently loaded target sound through AudioOut and display it on the oscilloscope."
    (when (not target-wav) (self '%ensure-default-target!))
    (no-grad
      (let* ((ds '())
             (tn (car (target-wav 'shape)))
             (step (max 1 (quotient tn 128))))
        (for (i 0 (- tn 1) step)
          (setq ds (cons ((target-wav 'select 0 i) 'item) ds)))
        (setq last-scope-samples (reverse ds)
              peak-level (((tensor-abs target-wav) 'max) 'item))
        (self 'redraw-scope!))
      (when (and audio-out audio-enabled?)
        (let* ((play-sig (audio-resample target-wav match-sr sr))
               (n (car (play-sig 'shape))))
          (let loop ((i 0))
            (when (< i n)
              (let ((end (min n (+ i 512))))
                (audio-out 'push! (* master-vol (play-sig 'slice 0 i end))))
              (loop (+ i 512)))))))
    (when lbl-status
      (lbl-status.set-text! (string-append "Previewing target: " target-label)))
    self)

  (method (autograd-match! . rest)
    "Optimize the mounted Eurorack modules (and optionally the full pin matrix) via Adam gradient descent
to approximate `target-wav` using multi-resolution STFT + temporal envelope loss.
Usage: `(studio 'autograd-match! [nsteps=36] [full-matrix?=(combo-selection)])`
Returns `(list init-loss final-loss n-mod-params n-pin-params)`."
    (when (not target-wav) (self '%ensure-default-target!))
    ;; If the rack is empty, auto-load Preset 0 so there is a voice to optimize
    (when (null? (field rack 'modules))
      (self 'load-preset! 0))
    (unless (and out-mod (assq out-mod (field rack 'modules)))
      (let ((ms (field rack 'modules)))
        (setq out-mod (car (car (reverse ms))) out-jack 'out)))

    (let* ((nsteps       (if (>= (length rest) 1) (list-ref rest 0) 36))
           (full-matrix? (if (>= (length rest) 2)
                             (list-ref rest 1)
                             (and cb-match-mode (= (cb-match-mode.current-index) 0))))
           (dsr          match-sr)
           (N            match-len)
           (g-on         (inexact->exact (round (* 0.75 N))))
           (gate         (tensor-cat (list (tensor-ones (list g-on))
                                           (tensor-zeros (list (- N g-on)))) 0))
           (opt-rack     (Rack dsr))
           (mod-pairs    '())  ; list of (mname live-mod opt-mod)
           (ext-inputs   '())  ; external gate injection for every ADSR
           (mod-params   '())  ; list of (mname pname param-tensor)
           (pin-params   '())  ; list of (sn sj dn dj gain-tensor)
           (warmed-osc?  #f)
           (prev-in-tick in-tick?))

      ;; Pause real-time timer callback while optimizing
      (setq in-tick? #t)

      ;; 1. Clone every mounted module into `opt-rack` at `match-sr`
      (for-each
        (lambda (mp)
          (let* ((mname (car mp))
                 (lmod  (cdr mp))
                 (omod  (%euro-clone-module-at-sr lmod dsr)))
            (when omod
              (opt-rack 'add! mname omod)
              (setq mod-pairs (cons (list mname lmod omod) mod-pairs))
              ;; Warm-start the primary oscillator pitch to detected target F0
              (when (and target-f0 (not warmed-osc?)
                         (or (is-a? omod VCO) (is-a? omod SuperSaw) (is-a? omod KarplusStrong)))
                (setq warmed-osc? #t)
                (omod 'set-param! 'voct (hz->voct target-f0)))
              ;; Inject clean single-note gate into every ADSR so note envelope matches target window
              (when (is-a? omod ADSR)
                (setq ext-inputs (cons (cons mname (list (cons 'gate gate))) ext-inputs)))
              ;; Collect continuous trainable parameters (skip StepSequencer pattern & redundant `fine`
              ;; since `voct` already tunes pitch continuously without double-stepping!)
              (unless (is-a? omod StepSequencer)
                (for-each
                  (lambda (kv)
                    (unless (eq? (car kv) 'fine)
                      (setq mod-params (cons (list mname (car kv) (cdr kv)) mod-params))))
                  (field omod 'param-alist))))))
        (field rack 'modules))
      (setq mod-pairs  (reverse mod-pairs)
            mod-params (reverse mod-params))

      ;; Helper to check if a module is a clock/sequencer (bypassed during single-note timbre match)
      (define (is-seq-src? mname)
        (let ((e (assq mname (field rack 'modules))))
          (and e (or (is-a? (cdr e) Clock) (is-a? (cdr e) StepSequencer)))))

      ;; 2. Wire cables into `opt-rack` as learnable pin tensors!
      (if full-matrix?
          ;; Mode 1: Make every acyclic forward primary Audio/CV pin cell in the rack learnable!
          (let ((nr (vector-length mat-rows))
                (nc (vector-length mat-cols)))
            ;; Preserve non-seq active cables that may not appear in current primary view
            (let ((seen-keys (make-dict)))
              (for* (r 0 nr)
                (for* (c 0 nc)
                  (let* ((ri (vector-ref mat-rows r))
                         (ci (vector-ref mat-cols c))
                         (sn (list-ref ri 1)) (sj (list-ref ri 2))
                         (dn (list-ref ci 1)) (dj (list-ref ci 2))
                         (sm (cdr (assq sn (field rack 'modules))))
                         (dm (cdr (assq dn (field rack 'modules))))
                         (g0 (self '%cable-gain sn sj dn dj))
                         (key (format "~a:~a->~a:~a" sn sj dn dj))
                         ;; Acyclic forward signal-flow cells, excluding clock/seq triggers & raw pitch destabilizers
                         (fwd? (and (not (eq? sn dn))
                                    (not (is-seq-src? sn))
                                    (not (is-seq-src? dn))
                                    (< (%euro-signal-rank sm) (%euro-signal-rank dm))
                                    (not (and (eq? dj 'v/oct) (< (abs g0) 0.02))))))
                    (when (and fwd? (not (dict-has? seen-keys key)))
                      (dict-set! seen-keys key #t)
                      (let ((pt (eurorack-param g0 #t)))
                        (opt-rack 'patch! sn sj dn dj pt)
                        (setq pin-params (cons (list sn sj dn dj pt) pin-params)))))))
              ;; Also keep any existing non-seq active cables not covered above
              (for-each
                (lambda (cb)
                  (let* ((sn (list-ref cb 0)) (sj (list-ref cb 1))
                         (dn (list-ref cb 2)) (dj (list-ref cb 3))
                         (g0 (let ((gv (list-ref cb 4))) (if (tensor? gv) ((gv 'detach) 'item) gv)))
                         (key (format "~a:~a->~a:~a" sn sj dn dj)))
                    (when (and (not (dict-has? seen-keys key)) (not (is-seq-src? sn)) (>= (abs g0) 0.02))
                      (dict-set! seen-keys key #t)
                      (let ((pt (eurorack-param g0 #t)))
                        (opt-rack 'patch! sn sj dn dj pt)
                        (setq pin-params (cons (list sn sj dn dj pt) pin-params))))))
                (field rack 'cables))))
          ;; Mode 0: Optimize all currently active non-sequencer cables alongside all module knobs!
          (for-each
            (lambda (cb)
              (let* ((sn (list-ref cb 0)) (sj (list-ref cb 1))
                     (dn (list-ref cb 2)) (dj (list-ref cb 3))
                     (g0 (let ((gv (list-ref cb 4))) (if (tensor? gv) ((gv 'detach) 'item) gv))))
                (when (and (not (is-seq-src? sn)) (>= (abs g0) 0.02))
                  (let ((pt (eurorack-param g0 #t)))
                    (opt-rack 'patch! sn sj dn dj pt)
                    (setq pin-params (cons (list sn sj dn dj pt) pin-params))))))
            (field rack 'cables)))
      (setq pin-params (reverse pin-params))

      ;; 3. Run Adam gradient descent with multi-resolution STFT + RMS envelope loss!
      ;; Use a gentler LR for pitch (`voct`) & short-timescale `attack` so harmonics stay locked!
      (let* ((slow-params (filter (lambda (mp) (memq (cadr mp) '(voct attack))) mod-params))
             (fast-params (filter (lambda (mp) (not (memq (cadr mp) '(voct attack)))) mod-params))
             (fast-tensors (append (map caddr fast-params)
                                   (map (lambda (pp) (list-ref pp 4)) pin-params)))
             (slow-tensors (map caddr slow-params))
             (opt-fast     (if (pair? fast-tensors) (optim-adam fast-tensors 0.045) #f))
             (opt-slow     (if (pair? slow-tensors) (optim-adam slow-tensors 0.006) #f))
             (prox-l1      (if full-matrix? 0.008 0.0))
             (l0           0.0)
             (l1           0.0))
        (when lbl-status
          (lbl-status.set-text!
            (format "Autograd Matching ~a (~a params: ~a module knobs + ~a matrix pins)..."
                    target-label (+ (length fast-tensors) (length slow-tensors))
                    (length mod-params) (length pin-params))))
        (try ((Application) 'process-events) (catch _ #f))

        (for* (step 0 nsteps)
          (opt-rack 'reset!)
          (when opt-fast (optim-zero-grad! opt-fast))
          (when opt-slow (optim-zero-grad! opt-slow))
          (let* ((pred (opt-rack 'render-out N out-mod out-jack ext-inputs))
                 (loss (synth-match-loss pred target-wav '(128 256 512) 1.5)))
            (when (= step 0) (setq l0 (loss 'item)))
            (setq l1 (loss 'item))
            (loss 'backward!)
            (when opt-fast (optim-step! opt-fast))
            (when opt-slow (optim-step! opt-slow))

            ;; Clamp module parameters to stable musical ranges after each step
            (no-grad
              (for-each
                (lambda (mp)
                  (let* ((pname (cadr mp))
                         (pt    (caddr mp))
                         (b     (%euro-param-bounds pname))
                         (v     (%euro-clamp (pt 'item) (car b) (cdr b))))
                    (pt 'copy! (tensor (list v) 'dtype 'float32))))
                mod-params)
              ;; Clamp & optional proximal L1 sparsity on matrix pin gains
              (for-each
                (lambda (pp)
                  (let* ((pt (list-ref pp 4))
                         (v  (pt 'item))
                         (av (abs v))
                         (nv (if (> prox-l1 0.0)
                                 (if (<= av prox-l1)
                                     0.0
                                     (%euro-clamp (* (if (> v 0.0) 1.0 -1.0) (- av prox-l1)) -1.0 1.0))
                                 (%euro-clamp v -1.0 1.0))))
                    (pt 'copy! (tensor (list nv) 'dtype 'float32))))
                pin-params))

            (when (and (> step 0) (= (modulo step 8) 0))
              (when lbl-status
                (lbl-status.set-text!
                  (format "Autograd Match ~a/~a | Loss: ~a -> ~a"
                          step nsteps
                          (/ (round (* l0 1000.0)) 1000.0)
                          (/ (round (* l1 1000.0)) 1000.0))))
              (try ((Application) 'process-events) (catch _ #f)))))

        ;; 4. Copy all learned module parameters & matrix pin gains back to the live Eurorack!
        (no-grad
          (for-each
            (lambda (mp)
              (let* ((mname (car mp))
                     (pname (cadr mp))
                     (opt-p (caddr mp))
                     (lmod  (cdr (assq mname (field rack 'modules))))
                     (b     (%euro-param-bounds pname))
                     (val   (%euro-clamp (opt-p 'item) (car b) (cdr b))))
                (lmod 'set-param! pname val)))
            mod-params)
          (let ((active-pins 0))
            (for-each
              (lambda (pp)
                (let* ((sn (list-ref pp 0)) (sj (list-ref pp 1))
                       (dn (list-ref pp 2)) (dj (list-ref pp 3))
                       (g  ((list-ref pp 4) 'item))
                       (gc (if (and full-matrix? (< (abs g) 0.05)) 0.0 (%euro-clamp g -1.0 1.0))))
                  (rack 'set-cable-gain! sn sj dn dj gc)
                  (when (>= (abs gc) 0.05) (setq active-pins (+ active-pins 1)))))
              pin-params)
            (rack 'reset!)
            (setq in-tick? prev-in-tick)
            (self '%update-pin-label!)
            (self 'redraw-all!)
            (when lbl-status
              (lbl-status.set-text!
                (format "Matched ~a | Loss ~a -> ~a | Tuned ~a knobs & ~a pins!"
                        target-label
                        (/ (round (* l0 1000.0)) 1000.0)
                        (/ (round (* l1 1000.0)) 1000.0)
                        (length mod-params)
                        active-pins)))
            (list l0 l1 (length mod-params) active-pins))))))

  ;; ==================== Build Qt 6 Window Layout ====================

  (method (%populate-module-combo! cat-idx)
    ;; Recreate items list based on category filter
    ;; Note: ComboBox doesn't have clear!, so we keep a parallel vector of all 26 specs
    self)

  (method (%build-ui!)
    (setq win (Window "LiTorch Eurorack Modular Studio (All 26 Modules + Dynamic CV/Audio Matrix)" 1280 780)
          root (VBox))

    ;; ---- Top Rack Management Bar ----
    (let ((bar1 (HBox)))
      (setq cb-mod (ComboBox))
      (for-each
        (lambda (sp)
          (cb-mod.add-item! (format "[~a] ~a" (%euro-cat-label (dict-ref sp 'category))
                                    (dict-ref sp 'name))))
        *eurorack-catalog*)

      (let ((btn-add   (Button "+ Add to Rack"))
            (btn-rem   (Button "- Remove"))
            (btn-left  (Button "< Move"))
            (btn-right (Button "Move >"))
            (btn-sc-l  (Button "<< Rail"))
            (btn-sc-r  (Button "Rail >>"))
            (btn-out   (Button "Set Master Out")))
        (setq cb-preset (ComboBox "Preset: 1. Moog Subtractive"
                                  "Preset: 2. Buchla West-Coast"
                                  "Preset: 3. Karplus Pluck + FX"
                                  "Preset: 4. Empty Rack"))
        (setq chk-audio (CheckBox "Audio Out"))
        (chk-audio.set-checked! #t)
        (setq sld-vol (Slider 0 100 72))

        (btn-add.on-click
          (lambda ()
            (let ((sp (list-ref *eurorack-catalog* (cb-mod.current-index))))
              (self 'add-module-by-name! (dict-ref sp 'name)))))
        (btn-rem.on-click   (lambda () (self 'remove-selected!)))
        (btn-left.on-click  (lambda () (self 'move-selected! -1)))
        (btn-right.on-click (lambda () (self 'move-selected!  1)))
        (btn-sc-l.on-click
          (lambda ()
            (setq rack-scroll-x (max 0 (- rack-scroll-x 220)))
            (self 'redraw-rack!)))
        (btn-sc-r.on-click
          (lambda ()
            (let ((max-s (max 0 (- (self '%total-rack-width) rack-w))))
              (setq rack-scroll-x (min max-s (+ rack-scroll-x 220)))
              (self 'redraw-rack!))))
        (btn-out.on-click
          (lambda ()
            (when selected-mod
              (setq out-mod selected-mod out-jack 'out)
              (self 'redraw-all!)
              (lbl-status.set-text! (format "Master audio output set to ~a:out" out-mod)))))
        (cb-preset.on-change (lambda (idx txt) (self 'load-preset! idx)))
        (chk-audio.on-toggle (lambda (on?) (setq audio-enabled? on?)))
        (sld-vol.on-change   (lambda (v) (setq master-vol (/ v 100.0))))

        (bar1.add (Label "Module:"))
        (bar1.add cb-mod)
        (bar1.add btn-add)
        (bar1.add btn-rem)
        (bar1.add btn-left)
        (bar1.add btn-right)
        (bar1.add btn-sc-l)
        (bar1.add btn-sc-r)
        (bar1.add btn-out)
        (bar1.add cb-preset)
        (bar1.add chk-audio)
        (bar1.add (Label "Vol:"))
        (bar1.add sld-vol))
      (root.add bar1 0))

    ;; ---- Second Bar: Differentiable Autograd Sound-Match Studio ----
    (let ((bar2 (HBox))
          (btn-wav  (Button "Load Sound File..."))
          (btn-prev (Button "Preview Target"))
          (btn-opt  (Button "Autograd Match!")))
      (setq cb-match-mode (ComboBox "Match: Knobs + Full Matrix Discovery"
                                    "Match: Active Knobs + Pin Gains")
            lbl-target    (Label "Target: Built-in Reference (262 Hz)"))
      (btn-opt.set-style! "background: #1d4ed8; color: #f8fafc; font-weight: bold; padding: 3px 10px;")
      (lbl-target.set-style! "color: #38bdf8; font-family: monospace;")
      (btn-wav.on-click
        (lambda ()
          (let ((p (win 'open-file-dialog "Load Target Sound File" ""
                        "Audio Files (*.wav *.mp3 *.flac *.ogg *.aiff);;WAV Audio (*.wav);;All Files (*)")))
            (when (and (string? p) (> (string-length p) 0))
              (self 'load-target-wav! p)))))
      (btn-prev.on-click (lambda () (self 'preview-target!)))
      (btn-opt.on-click  (lambda () (self 'autograd-match!)))
      (bar2.add (Label "Sound Match (Autograd):"))
      (bar2.add btn-wav)
      (bar2.add btn-prev)
      (bar2.add cb-match-mode)
      (bar2.add btn-opt)
      (bar2.add lbl-target 1)
      (root.add bar2 0))

    ;; ---- Eurorack Skiff Canvas ----
    (setq rack-canvas (Canvas rack-w rack-h))
    (rack-canvas.set-min-size! 960 300)
    (rack-canvas.on-mouse-press   (lambda (x y b) (self '%on-rack-press x y b)))
    (rack-canvas.on-mouse-move    (lambda (x y b) (self '%on-rack-move x y b)))
    (rack-canvas.on-mouse-release (lambda (x y b) (self '%on-rack-release x y b)))
    (root.add rack-canvas 1)

    ;; ---- Lower Split: Connection Matrix (Left) + Scope & Keyboard (Right) ----
    (let ((lower (HBox))
          (mat-col (VBox))
          (rhs-col (VBox)))

      ;; Matrix toolbar
      (let ((mbar (HBox))
            (btn-p1   (Button "+1.0"))
            (btn-m1   (Button "-1.0"))
            (btn-clr  (Button "Clear Pin"))
            (btn-clra (Button "Clear Matrix"))
            (btn-mu   (Button "Up"))
            (btn-md   (Button "Dn"))
            (btn-ml   (Button "Lt"))
            (btn-mr   (Button "Rt")))
        (setq cb-mat-mode (ComboBox "Jacks: Primary" "Jacks: All" "Jacks: CV Only" "Jacks: Audio Only"))
        (setq lbl-pin (Label "Click or drag any matrix cell to patch Audio/CV (Right-click clears)"))
        (setq sld-pin (Slider -100 100 0))

        (cb-mat-mode.on-change
          (lambda (idx txt)
            (setq mat-mode (list-ref '(primary all cv audio) idx)
                  mat-scroll-r 0 mat-scroll-c 0)
            (self '%rebuild-matrix-axes!)
            (self 'redraw-matrix!)))
        (let ((set-sel-gain!
                (lambda (g)
                  (when (and (>= sel-row 0) (< sel-row (vector-length mat-rows))
                             (>= sel-col 0) (< sel-col (vector-length mat-cols)))
                    (let ((ri (vector-ref mat-rows sel-row))
                          (ci (vector-ref mat-cols sel-col)))
                      (rack 'set-cable-gain! (list-ref ri 1) (list-ref ri 2)
                            (list-ref ci 1) (list-ref ci 2) g)
                      (self '%update-pin-label!)
                      (self 'redraw-matrix!)
                      (self 'redraw-rack!))))))
          (sld-pin.on-change (lambda (v) (set-sel-gain! (/ v 100.0))))
          (btn-p1.on-click   (lambda () (set-sel-gain!  1.0)))
          (btn-m1.on-click   (lambda () (set-sel-gain! -1.0)))
          (btn-clr.on-click  (lambda () (set-sel-gain!  0.0))))
        (btn-clra.on-click
          (lambda ()
            (rack 'clear-cables!)
            (self '%update-pin-label!)
            (self 'redraw-all!)))
        (btn-mu.on-click (lambda () (setq mat-scroll-r (max 0 (- mat-scroll-r 4))) (self 'redraw-matrix!)))
        (btn-md.on-click (lambda () (setq mat-scroll-r (min (max 0 (- (vector-length mat-rows) 6)) (+ mat-scroll-r 4))) (self 'redraw-matrix!)))
        (btn-ml.on-click (lambda () (setq mat-scroll-c (max 0 (- mat-scroll-c 4))) (self 'redraw-matrix!)))
        (btn-mr.on-click (lambda () (setq mat-scroll-c (min (max 0 (- (vector-length mat-cols) 6)) (+ mat-scroll-c 4))) (self 'redraw-matrix!)))

        (mbar.add cb-mat-mode)
        (mbar.add sld-pin)
        (mbar.add btn-p1)
        (mbar.add btn-m1)
        (mbar.add btn-clr)
        (mbar.add btn-clra)
        (mbar.add btn-mu)
        (mbar.add btn-md)
        (mbar.add btn-ml)
        (mbar.add btn-mr)
        (mat-col.add mbar 0)
        (mat-col.add lbl-pin 0))

      (setq mat-canvas (Canvas mat-w mat-h))
      (mat-canvas.set-min-size! 640 260)
      (mat-canvas.on-mouse-press   (lambda (x y b) (self '%on-mat-press x y b)))
      (mat-canvas.on-mouse-move    (lambda (x y b) (self '%on-mat-move x y b)))
      (mat-canvas.on-mouse-release (lambda (x y b) (self '%on-mat-release x y b)))
      (mat-col.add mat-canvas 1)

      ;; Right pane: CRT Oscilloscope + Playable Mini Keyboard + Patch Sheet button
      (setq scope-canvas (Canvas 370 138))
      (scope-canvas.set-fixed-size! 370 138)
      (setq kbd-canvas (Canvas 370 76))
      (kbd-canvas.set-fixed-size! 370 76)
      (kbd-canvas.on-mouse-press   (lambda (x y b) (self '%on-kbd-press x y b)))
      (kbd-canvas.on-mouse-release (lambda (x y b) (self '%on-kbd-release x y b)))

      (let ((rbar (HBox))
            (btn-sheet (Button "Print Patch"))
            (btn-reset (Button "Reset All")))
        (btn-sheet.on-click (lambda () (rack 'print-patch)))
        (btn-reset.on-click (lambda () (rack 'reset!) (self 'redraw-all!)))
        (rbar.add btn-sheet)
        (rbar.add btn-reset)
        (rhs-col.add scope-canvas 0)
        (rhs-col.add (Label "Playable Keyboard (C4 - C5 -> MidiToCV / Osc):") 0)
        (rhs-col.add kbd-canvas 0)
        (rhs-col.add rbar 0)
        (rhs-col.add-stretch 1))

      (lower.add mat-col 1)
      (lower.add rhs-col 0)
      (root.add lower 1))

    (setq lbl-status (Label "Ready — Drag any rotary knob, add/remove any of the 26 modules, and click/drag pins in the matrix!"))
    (root.add lbl-status 0)
    (win.set-layout! root))

  ;; ==================== Start / Stop Live Audio & Show ====================

  (method (%rack-anim-signature)
    ;; Compact state snapshot of animated module indicators (sequencer playhead, S&H hold, MIDI note)
    (let loop ((ms (field rack 'modules)) (acc '()))
      (if (null? ms)
          acc
          (let ((m (cdar ms)))
            (cond
              ((is-a? m StepSequencer) (loop (cdr ms) (cons (field m 'cur-step) acc)))
              ((is-a? m MidiToCV)      (loop (cdr ms) (cons (list (field m 'cur-note) (field m 'cur-gate)) acc)))
              (else                    (loop (cdr ms) acc)))))))

  (method (%audio-tick!)
    (unless in-tick?
      (setq in-tick? #t)
      (try
        (begin
          (if (and audio-out audio-enabled?)
              ;; Smoothly top up the async ALSA/PipeWire ring buffer (~32-42 ms target headroom)
              (let loop ((iters 0))
                (when (and (< iters 3) (< (audio-out 'queued-frames) 2048))
                  (self 'render-block!)
                  (loop (+ iters 1))))
              ;; Muted / headless fallback: render 1 block for oscilloscope & meters
              (self 'render-block!))
          (setq tick-count (+ tick-count 1))
          ;; Update CRT oscilloscope at ~30 Hz (every 2nd 15ms tick)
          (when (= (modulo tick-count 2) 0)
            (self 'redraw-scope!))
          ;; Redraw rack panels when a sequencer/MIDI indicator changes (or gently at ~8 Hz),
          ;; skipping during active knob/step drags so dragging feels buttery smooth!
          (let ((sig (self '%rack-anim-signature)))
            (when (and (not active-drag)
                       (or (not (equal? sig last-anim-sig))
                           (= (modulo tick-count 8) 0)))
              (setq last-anim-sig sig)
              (self 'redraw-rack!))))
        (catch e
          (println "[EurorackStudio] Audio tick error:" e)))
      (setq in-tick? #f)))

  (method (start-audio!)
    (when (and *euro-has-music* (not audio-out))
      (try
        (begin
          ;; AudioOut positional args: (AudioOut device sr channels period async?)
          (setq audio-out (AudioOut audio-device (inexact->exact sr) 2 512 #t)))
        (catch e
          (println "[EurorackStudio] Audio fallback (muted):" e)
          (setq audio-out #f))))
    (when (and *euro-has-music* (not midi-in) (not (string=? audio-device "null")))
      (try
        (setq midi-in (MidiIn "LiTorch-Eurorack" "MIDI In"))
        (catch _ (setq midi-in #f))))
    (when lbl-status
      (lbl-status.set-text!
        (format "Live Audio: ~a (~a Hz) | MIDI: ~a | Drag knobs, add/remove modules, click/drag matrix pins!"
                (if audio-out audio-device "muted")
                (if audio-out (audio-out 'sample-rate) (inexact->exact sr))
                (if midi-in (format "~a:~a" (car (midi-in 'address)) (cadr (midi-in 'address))) "off"))))
    self)

  (method (show!)
    "Open the interactive Eurorack Studio window and start the real-time audio/UI timer."
    (self 'start-audio!)
    (self 'redraw-all!)
    (setq timer (Timer))
    (timer.on-timeout (lambda () (self '%audio-tick!)))
    (win.show)
    (timer.start! 15)
    self)

  (method (close!)
    (when timer (timer.stop!))
    (when audio-out (try (audio-out 'close!) (catch _ #f)) (setq audio-out #f))
    (when midi-in   (try (midi-in 'close!)   (catch _ #f)) (setq midi-in #f))
    (win.close)
    self)

  (method (save-screenshots! rack-png matrix-png scope-png)
    "Save snapshots of the Rack, Connection Matrix, and Oscilloscope canvases."
    (self 'redraw-all!)
    (rack-canvas.save! rack-png)
    (mat-canvas.save! matrix-png)
    (scope-canvas.save! scope-png)
    self))

(define (eurorack-gui . args)
  "Quick one-liner to launch `EurorackStudio` (optionally passing `'rack my-rack`)."
  (let ((st (apply EurorackStudio args)))
    (st.show!)
    st))
