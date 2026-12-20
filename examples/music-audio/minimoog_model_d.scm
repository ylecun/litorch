;; ============================================================================
;; examples/music-audio/minimoog_model_d.scm — Classic 1970 Minimoog Model D Emulator
;; ============================================================================
;;
;; Authentic interactive graphic emulator of the legendary 1970 Minimoog Model D
;; monophonic analog synthesizer, powered by LiTorch's differentiable Eurorack
;; modular package (`packages/modular`) and Qt 6 Canvas (`packages/gui`).
;;
;; Front-panel sections positioned to match the original Minimoog Model D:
;;   UPPER HINGED PANEL (left -> right):
;;     1. CONTROLLERS     : Master Tune, Glide, Modulation Mix, Osc Mod & Mod Source rockers
;;     2. OSCILLATOR BANK : Osc 1, 2, 3 with 6-pos Range (LO/32'/16'/8'/4'/2'),
;;                          Osc 2 & 3 Frequency detune (+/-7 st), 6-pos Waveform
;;                          (Tri / Sharktooth / Saw / Square / Wide / Narrow), Osc 3 Control
;;     3. MIXER           : 5-channel CP3 Overdriving Mixer (Osc 1/2/3, Ext In + Overload LED,
;;                          Noise + White/Pink rocker) with 5 blue channel ON/OFF rockers
;;     4. MODIFIERS       : 24 dB/oct Transistor Ladder Filter (Cutoff, Emphasis, Contour Amt,
;;                          Filter Mod & Kbd Ctrl 1/2 rockers) + Filter Contour (ASD)
;;                          + Loudness Contour (ASD)
;;     5. OUTPUT          : Main Volume + Red Main ON/OFF, Red A-440 Reference Tone,
;;                          Headphone Feedback Drive, Live CRT Scope & Power Pilot Lamp
;;   LOWER PERFORMANCE PANEL (left -> right):
;;     - Left-Hand Controller : Glide & Decay blue rockers + Pitch Bend & Mod Wheels
;;     - 44-Key F-to-C Keyboard (F1..C5) playable via mouse, QWERTY, MIDI, or Demo Sequencer
;;
;; Usage:
;;   ./litorch examples/music-audio/minimoog_model_d.scm
;;   ./litorch examples/music-audio/minimoog_model_d.scm --preset 0
;;   ./litorch examples/music-audio/minimoog_model_d.scm --smoke-test --screenshot /tmp/minimoog.png

(import "modular")
(import "audio")
(import "gui")

(define *has-music* (try (begin (import "music") #t) (catch _ #f)))

;; ==================== CLI Flags ====================

(define (arg-flag? flag) (and (member flag *args*) #t))
(define (arg-value flag default)
  (let loop ((xs *args*))
    (cond ((or (null? xs) (null? (cdr xs))) default)
          ((string=? (car xs) flag) (cadr xs))
          (else (loop (cdr xs))))))

(define *smoke?*    (arg-flag? "--smoke-test"))
(define *audio-dev* (arg-value "--device" (if *smoke?* "null" "default")))
(define *init-pre*  (or (string->number (arg-value "--preset" "0")) 0))
(define *midi-arg*  (arg-value "--midi-in" #f))
(define *midi-ch*   (or (string->number (arg-value "--midi-ch" "0")) 0)) ;; 0 = Omni, 1..16 = Ch
(define *shot-path* (arg-value "--screenshot" "/tmp/minimoog_model_d_panel.png"))

;; ==================== Math & Helpers ====================

(define *pi* 3.141592653589793)
(define (clamp x lo hi) (max lo (min hi x)))
(define (dial->exp u lo hi) (* lo (expt (/ hi lo) (clamp u 0.0 1.0))))
(define (fmt1 x) (/ (round (* x 10.0)) 10.0))
(define (fmt2 x) (/ (round (* x 100.0)) 100.0))

;; ==================== Build the Differentiable Minimoog Model D Rack ====================

(define *sr* 48000.0)
(define *audio-out* #f)
(define *midi-in* #f)

(when *has-music*
  (try
    (begin
      (setq *audio-out* (AudioOut *audio-dev* 48000 1 512 #t))
      (setq *sr* (exact->inexact (*audio-out* 'sample-rate)))
      (setq *midi-in* (MidiIn "Minimoog-D" "MIDI In")))
    (catch err
      (println "Note: Audio/MIDI init fallback:" err)
      (setq *audio-out* #f))))

(define rack (Rack *sr*))
(define mod-ks     (rack 'add! 'ks     (KSSequencer 4.2 *sr*))) ;; Live keyboard + optional Demo Bass/Lead loop!
(define mod-wheels (rack 'add! 'wheels (PitchModWheels 2.0 *sr*)))
(define mod-glide  (rack 'add! 'glide  (SlewLimiter 0.001 0.001 *sr*)))
(define mod-osc1   (rack 'add! 'osc1   (MinimoogOsc 2 2 0.0 #f *sr*)))   ;; 16' Saw
(define mod-osc2   (rack 'add! 'osc2   (MinimoogOsc 3 1 0.07 #f *sr*)))  ;; 8' Sharktooth
(define mod-osc3   (rack 'add! 'osc3   (MinimoogOsc 0 0 0.0 #t *sr*)))   ;; LO Tri (LFO)
(define mod-noise  (rack 'add! 'noise  (NoiseGen 1.0 *sr* 0.5)))
(define mod-modmix (rack 'add! 'modmix (Crossfader 0.0)))                 ;; Blends Osc 3 <-> Noise
(define mod-modvca (rack 'add! 'modvca (VCA 1.0 0.0 #f)))                 ;; Mod Mix * Mod Wheel
(define mod-mixer  (rack 'add! 'mixer  (MinimoogMixer 0.85 0.78 0.0 0.0 0.0 1.55)))
(define mod-feg    (rack 'add! 'feg    (MoogContour 0.004 0.24 0.22 #t *sr*)))
(define mod-aeg    (rack 'add! 'aeg    (MoogContour 0.003 0.26 0.78 #t *sr*)))
(define mod-flt    (rack 'add! 'flt    (LadderFilter 580.0 0.42 1.85 *sr*)))
(define mod-vca    (rack 'add! 'vca    (VCA 0.90 0.0 #f)))
(define mod-a440   (rack 'add! 'a440   (ToneReference 440.0 0.35 *sr*)))
(define mod-out    (rack 'add! 'out    (OutputChannel 0.85 0.0 0.0 *sr*)))

;; Rocker switch states (matching all authentic Minimoog Model D switches!)
(define *sw-osc-mod*    #t)  ;; Blue: Controllers -> Osc Modulation
(define *sw-mod-src1*   #f)  ;; Red : #f = Osc 3, #t = Filter Contour
(define *sw-mod-src2*   #f)  ;; Red : #f = Noise, #t = Osc 3 (secondary mod mix B)
(define *sw-osc3-ctrl*  #f)  ;; Blue: Osc 3 Keyboard Control ON/OFF
(define *sw-noise-pink* #f)  ;; White: #f = White, #t = Pink noise
(define *sw-flt-mod*    #f)  ;; Blue: Filter Modulation ON/OFF
(define *sw-kbd-1*      #t)  ;; Blue: Filter Keyboard Control 1 (1/3)
(define *sw-kbd-2*      #t)  ;; Blue: Filter Keyboard Control 2 (2/3)
(define *sw-main-on*    #t)  ;; Red : Main Output ON/OFF
(define *sw-a440*       #f)  ;; Red : A-440 Tuning Oscillator ON/OFF
(define *sw-glide*      #f)  ;; Blue (LHC): Glide ON/OFF
(define *sw-decay*      #t)  ;; Blue (LHC): Decay-Release ON/OFF

(define *glide-time*    0.04)
(define *flt-contour*   1.80)
(define *feedback-amt*  0.00)
(define *main-vol*      0.84)
(define *audio-running?* #t)

;; Rebuild exact Minimoog Model D internal signal routing inside `Rack`!
(define (sync-minimoog-wiring!)
  (rack 'clear-cables!)
  ;; 1. Keyboard Pitch -> Glide Slew -> Oscillators (+ Pitch Wheel)
  (let ((gt (if *sw-glide* *glide-time* 0.0005)))
    (mod-glide 'set-param! 'rise gt)
    (mod-glide 'set-param! 'fall gt))
  (rack 'patch! 'ks     'v/oct      'glide  'in    1.0)
  (rack 'patch! 'glide  'out        'osc1   'v/oct 1.0)
  (rack 'patch! 'glide  'out        'osc2   'v/oct 1.0)
  (rack 'patch! 'glide  'out        'osc3   'v/oct 1.0)
  (rack 'patch! 'wheels 'pitch-voct 'osc1   'v/oct 1.0)
  (rack 'patch! 'wheels 'pitch-voct 'osc2   'v/oct 1.0)
  (rack 'patch! 'wheels 'pitch-voct 'osc3   'v/oct 1.0)
  (mod-osc3 'set-kbd-track! *sw-osc3-ctrl*)

  ;; 2. Keyboard Gate -> Filter Contour & Loudness Contour
  (mod-feg 'set-decay-release! *sw-decay*)
  (mod-aeg 'set-decay-release! *sw-decay*)
  (rack 'patch! 'ks 'gate 'feg 'gate 1.0)
  (rack 'patch! 'ks 'gate 'aeg 'gate 1.0)

  ;; 3. Modulation Bus: Crossfader(Osc3/FEG <-> Noise) * Mod Wheel -> Osc FM & Filter Cutoff
  (if *sw-mod-src1*
      (rack 'patch! 'feg  'out 'modmix 'a 1.0)
      (rack 'patch! 'osc3 'out 'modmix 'a 1.0))
  (rack 'patch! 'noise (if *sw-noise-pink* 'pink 'white) 'modmix 'b 1.0)
  (rack 'patch! 'modmix 'out 'modvca 'in 1.0)
  (rack 'patch! 'wheels 'mod 'modvca 'cv 1.0)
  (when *sw-osc-mod*
    (rack 'patch! 'modvca 'out 'osc1 'fm 0.18)
    (rack 'patch! 'modvca 'out 'osc2 'fm 0.18)
    (when *sw-osc3-ctrl*
      (rack 'patch! 'modvca 'out 'osc3 'fm 0.18)))
  (when *sw-flt-mod*
    (rack 'patch! 'modvca 'out 'flt 'cutoff 1.35))

  ;; 4. CP3 Overdriving Mixer: Osc 1, 2, 3, Noise, and Headphone Feedback -> Ext In!
  (rack 'patch! 'osc1  'out 'mixer 'in1 1.0)
  (rack 'patch! 'osc2  'out 'mixer 'in2 1.0)
  (rack 'patch! 'osc3  'out 'mixer 'in3 1.0)
  (rack 'patch! 'noise (if *sw-noise-pink* 'pink 'white) 'mixer 'noise 1.0)
  ;; Famous Minimoog feedback trick: VCA output fed back into External Input!
  (when (> *feedback-amt* 0.01)
    (rack 'patch! 'vca 'out 'mixer 'ext *feedback-amt*))

  ;; 5. 24 dB/oct Transistor Ladder Filter (with authentic 1/3 + 2/3 Keyboard Tracking!)
  (rack 'patch! 'mixer 'out 'flt 'in 1.0)
  (rack 'patch! 'feg   'out 'flt 'cutoff (* 2.6 *flt-contour*))
  (let ((ktrack (+ (if *sw-kbd-1* 0.3333 0.0) (if *sw-kbd-2* 0.6667 0.0))))
    (when (> ktrack 0.01)
      (rack 'patch! 'glide 'out 'flt 'cutoff ktrack)))

  ;; 6. Loudness Contour -> VCA -> Main Output (+ A-440 Reference Tone)
  (rack 'patch! 'flt  'out 'vca 'in 1.0)
  (rack 'patch! 'aeg  'out 'vca 'cv 1.0)
  (mod-a440 'set-enabled! *sw-a440*)
  (when *sw-main-on*
    (rack 'patch! 'vca 'out 'out 'in 1.0))
  (rack 'patch! 'a440 'out 'out 'in 1.0))

;; ==================== Front Panel Knobs & Selector Registry ====================
;; Knob record: #(id kind label x y r def-u cur-u apply-fn fmt-fn [discrete-labels])
;;   kind = 'cont (continuous Moog fluted knob) | 'rotary6 (6-pos Range/Wave click selector)

(define *range-labels* '#("LO" "32'" "16'" "8'" "4'" "2'"))
(define *wave-labels*  '#("TRI" "SHK" "SAW" "SQR" "WID" "NRW"))
(define *wave3-labels* '#("TRI" "RSW" "SAW" "SQR" "WID" "NRW"))

(define (make-cont-knob id label x y r def-u apply-fn fmt-fn)
  (vector id 'cont label x y r def-u def-u apply-fn fmt-fn #f))

(define (make-rotary6 id label x y r def-idx labels apply-fn)
  (vector id 'rotary6 label x y r def-idx def-idx apply-fn
          (lambda (idx) (vector-ref labels (max 0 (min 5 (inexact->exact (round idx))))))
          labels))

(define (k-id k)     (vector-ref k 0))
(define (k-kind k)   (vector-ref k 1))
(define (k-label k)  (vector-ref k 2))
(define (k-x k)      (vector-ref k 3))
(define (k-y k)      (vector-ref k 4))
(define (k-r k)      (vector-ref k 5))
(define (k-def k)    (vector-ref k 6))
(define (k-val k)    (vector-ref k 7))
(define (k-labels k) (vector-ref k 10))
(define (k-fmt k)    ((vector-ref k 9) (vector-ref k 7)))
(define (k-apply! k v)
  (if (eq? (k-kind k) 'rotary6)
      (let ((idx (max 0 (min 5 (inexact->exact (round v))))))
        (vector-set! k 7 idx)
        ((vector-ref k 8) idx))
      (let ((vc (clamp (exact->inexact v) 0.0 1.0)))
        (vector-set! k 7 vc)
        ((vector-ref k 8) vc))))

(define (fmt-10 u) (format "~a" (fmt1 (* 10.0 u))))
(define (fmt-semi u)
  (let ((st (fmt1 (+ -7.0 (* 14.0 u)))))
    (if (> st 0.0) (format "+~a" st) (format "~a" st))))

(define *knobs*
  (vector
    ;; ---- 1. CONTROLLERS (x = 34..226) ----
    (make-cont-knob 'tune "TUNE" 130 98 20 0.50
      (lambda (u)
        (let ((t (+ -2.5 (* 5.0 u))))
          (mod-osc1 'set-param! 'tune t)
          (mod-osc2 'set-param! 'tune t)
          (mod-osc3 'set-param! 'tune t)))
      (lambda (u) (let ((t (fmt1 (+ -2.5 (* 5.0 u))))) (if (> t 0) (format "+~a" t) (format "~a" t)))))
    (make-cont-knob 'glide "GLIDE" 82 214 20 0.25
      (lambda (u) (setq *glide-time* (dial->exp u 0.002 0.85)) (sync-minimoog-wiring!))
      fmt-10)
    (make-cont-knob 'mod-mix "MOD MIX" 176 214 20 0.00
      (lambda (u) (mod-modmix 'set-param! 'pos u))
      fmt-10)

    ;; ---- 2. OSCILLATOR BANK (x = 236..586) ----
    ;; Osc 1 (top row: y = 112)
    (make-rotary6 'o1-range "RANGE" 300 112 20 2 *range-labels*
      (lambda (i) (mod-osc1 'set-range! i)))
    (make-rotary6 'o1-wave "WAVEFORM" 520 112 20 2 *wave-labels*
      (lambda (i) (mod-osc1 'set-wave! i)))

    ;; Osc 2 (middle row: y = 238)
    (make-rotary6 'o2-range "RANGE" 300 238 20 3 *range-labels*
      (lambda (i) (mod-osc2 'set-range! i)))
    (make-cont-knob 'o2-freq "FREQUENCY" 410 238 20 0.505
      (lambda (u) (mod-osc2 'set-param! 'detune (+ -7.0 (* 14.0 u))))
      fmt-semi)
    (make-rotary6 'o2-wave "WAVEFORM" 520 238 20 1 *wave-labels*
      (lambda (i) (mod-osc2 'set-wave! i)))

    ;; Osc 3 (bottom row: y = 352)
    (make-rotary6 'o3-range "RANGE" 300 352 20 0 *range-labels*
      (lambda (i) (mod-osc3 'set-range! i)))
    (make-cont-knob 'o3-freq "FREQUENCY" 410 352 20 0.50
      (lambda (u) (mod-osc3 'set-param! 'detune (+ -7.0 (* 14.0 u))))
      fmt-semi)
    (make-rotary6 'o3-wave "WAVEFORM" 520 352 20 0 *wave3-labels*
      (lambda (i) (mod-osc3 'set-wave! i)))

    ;; ---- 3. MIXER (x = 596..826) ----
    (make-cont-knob 'mix-1 "OSC 1" 644 112 19 0.85
      (lambda (u) (mod-mixer 'set-param! 'g1 (* 1.2 u))) fmt-10)
    (make-cont-knob 'mix-2 "OSC 2" 644 238 19 0.75
      (lambda (u) (mod-mixer 'set-param! 'g2 (* 1.2 u))) fmt-10)
    (make-cont-knob 'mix-3 "OSC 3" 644 366 19 0.50
      (lambda (u) (mod-mixer 'set-param! 'g3 (* 1.2 u))) fmt-10)
    (make-cont-knob 'mix-ext "EXT IN" 778 112 19 0.45
      (lambda (u) (mod-mixer 'set-param! 'g-ext (* 1.2 u))) fmt-10)
    (make-cont-knob 'mix-noise "NOISE" 778 238 19 0.30
      (lambda (u) (mod-mixer 'set-param! 'g-noise (* 1.2 u))) fmt-10)

    ;; ---- 4. MODIFIERS: FILTER (top) & LOUDNESS CONTOUR (bottom) (x = 836..1152) ----
    ;; Filter row 1 (y = 148)
    (make-cont-knob 'flt-cut "CUTOFF" 892 148 21 0.48
      (lambda (u) (mod-flt 'set-param! 'cutoff-voct (hz->voct (dial->exp u 30.0 14000.0))))
      (lambda (u) (format "~aHz" (inexact->exact (round (dial->exp u 30.0 14000.0))))))
    (make-cont-knob 'flt-res "EMPHASIS" 994 148 21 0.42
      (lambda (u) (mod-flt 'set-param! 'res (* 0.96 u))) fmt-10)
    (make-cont-knob 'flt-amt "CONTOUR" 1096 148 21 0.60
      (lambda (u) (setq *flt-contour* (* 3.0 u)) (sync-minimoog-wiring!)) fmt-10)

    ;; Filter Contour ASD (y = 262)
    (make-cont-knob 'feg-atk "ATTACK" 892 262 18 0.08
      (lambda (u) (mod-feg 'set-param! 'attack (dial->exp u 0.002 3.5))) fmt-10)
    (make-cont-knob 'feg-dec "DECAY" 994 262 18 0.38
      (lambda (u) (mod-feg 'set-param! 'decay (dial->exp u 0.005 5.0))) fmt-10)
    (make-cont-knob 'feg-sus "SUSTAIN" 1096 262 18 0.25
      (lambda (u) (mod-feg 'set-param! 'sustain u)) fmt-10)

    ;; Loudness Contour ASD (y = 388)
    (make-cont-knob 'aeg-atk "ATTACK" 892 388 18 0.05
      (lambda (u) (mod-aeg 'set-param! 'attack (dial->exp u 0.002 3.5))) fmt-10)
    (make-cont-knob 'aeg-dec "DECAY" 994 388 18 0.42
      (lambda (u) (mod-aeg 'set-param! 'decay (dial->exp u 0.005 5.0))) fmt-10)
    (make-cont-knob 'aeg-sus "SUSTAIN" 1096 388 18 0.78
      (lambda (u) (mod-aeg 'set-param! 'sustain u)) fmt-10)

    ;; ---- 5. OUTPUT (x = 1162..1326) ----
    (make-cont-knob 'main-vol "VOLUME" 1216 112 21 0.84
      (lambda (u) (setq *main-vol* u) (mod-out 'set-param! 'level (* 1.15 u))) fmt-10)
    (make-cont-knob 'fb-drv "FEEDBACK" 1216 238 19 0.00
      (lambda (u) (setq *feedback-amt* (* 1.4 u)) (sync-minimoog-wiring!)) fmt-10)))

(define (find-knob id)
  (let loop ((i 0))
    (cond ((>= i (vector-length *knobs*)) #f)
          ((eq? (k-id (vector-ref *knobs* i)) id) (vector-ref *knobs* i))
          (else (loop (+ i 1))))))

(define (set-knob! id v)
  (let ((k (find-knob id)))
    (when k (k-apply! k v))))

;; ==================== Authentic Minimoog Rocker Switch Registry ====================
;; Each rocker: #(id label sub-off sub-on x y w h color get-fn toggle-fn)

(define *rockers*
  (vector
    ;; Controllers rockers
    (vector 'sw-osc-mod  "OSC MOD"  "OFF" "ON"   54 316 58 26 'blue
            (lambda () *sw-osc-mod*)
            (lambda () (setq *sw-osc-mod* (not *sw-osc-mod*)) (sync-minimoog-wiring!)))
    (vector 'sw-mod-src1 "MOD SRC"  "O3"  "FEG" 134 316 68 26 'red
            (lambda () *sw-mod-src1*)
            (lambda () (setq *sw-mod-src1* (not *sw-mod-src1*)) (sync-minimoog-wiring!)))
    ;; Oscillator 3 Keyboard Control rocker
    (vector 'sw-o3-ctrl  "OSC 3 CTRL" "LFO" "KBD" 268 426 66 24 'blue
            (lambda () *sw-osc3-ctrl*)
            (lambda () (setq *sw-osc3-ctrl* (not *sw-osc3-ctrl*)) (sync-minimoog-wiring!)))
    ;; Mixer 5 channel ON/OFF blue rockers + White/Pink rocker
    (vector 'sw-m1 "ON" "" "" 690  98 30 24 'blue
            (lambda () (mod-mixer 'on? 'in1))
            (lambda () (mod-mixer 'set-on! 'in1 (not (mod-mixer 'on? 'in1)))))
    (vector 'sw-m2 "ON" "" "" 690 224 30 24 'blue
            (lambda () (mod-mixer 'on? 'in2))
            (lambda () (mod-mixer 'set-on! 'in2 (not (mod-mixer 'on? 'in2)))))
    (vector 'sw-m3 "ON" "" "" 690 352 30 24 'blue
            (lambda () (mod-mixer 'on? 'in3))
            (lambda () (mod-mixer 'set-on! 'in3 (not (mod-mixer 'on? 'in3)))))
    (vector 'sw-me "ON" "" "" 726  98 30 24 'blue
            (lambda () (mod-mixer 'on? 'ext))
            (lambda () (mod-mixer 'set-on! 'ext (not (mod-mixer 'on? 'ext)))))
    (vector 'sw-mn "ON" "" "" 726 224 30 24 'blue
            (lambda () (mod-mixer 'on? 'noise))
            (lambda () (mod-mixer 'set-on! 'noise (not (mod-mixer 'on? 'noise)))))
    (vector 'sw-np "NOISE" "WHT" "PNK" 738 352 72 26 'white
            (lambda () *sw-noise-pink*)
            (lambda () (setq *sw-noise-pink* (not *sw-noise-pink*)) (sync-minimoog-wiring!)))
    ;; Filter top-row blue rockers: Filter Mod, Kbd Ctrl 1 (1/3), Kbd Ctrl 2 (2/3)
    (vector 'sw-fmod "FLT MOD" "OFF" "ON" 860 66 74 24 'blue
            (lambda () *sw-flt-mod*)
            (lambda () (setq *sw-flt-mod* (not *sw-flt-mod*)) (sync-minimoog-wiring!)))
    (vector 'sw-kbd1 "KBD 1/3" "OFF" "ON" 956 66 74 24 'blue
            (lambda () *sw-kbd-1*)
            (lambda () (setq *sw-kbd-1* (not *sw-kbd-1*)) (sync-minimoog-wiring!)))
    (vector 'sw-kbd2 "KBD 2/3" "OFF" "ON" 1052 66 74 24 'blue
            (lambda () *sw-kbd-2*)
            (lambda () (setq *sw-kbd-2* (not *sw-kbd-2*)) (sync-minimoog-wiring!)))
    ;; Output red rockers: Main ON/OFF & A-440 Tuning Oscillator
    (vector 'sw-main "MAIN" "OFF" "ON" 1266  98 46 26 'red
            (lambda () *sw-main-on*)
            (lambda () (setq *sw-main-on* (not *sw-main-on*)) (sync-minimoog-wiring!)))
    (vector 'sw-a440 "A-440" "OFF" "ON" 1266 224 46 26 'red
            (lambda () *sw-a440*)
            (lambda () (setq *sw-a440* (not *sw-a440*)) (sync-minimoog-wiring!)))
    ;; Left-Hand Controller blue rockers: GLIDE & DECAY (above Pitch/Mod wheels!)
    (vector 'sw-glide "GLIDE" "OFF" "ON"  54 516 74 26 'blue
            (lambda () *sw-glide*)
            (lambda () (setq *sw-glide* (not *sw-glide*)) (sync-minimoog-wiring!)))
    (vector 'sw-decay "DECAY" "OFF" "ON" 144 516 74 26 'blue
            (lambda () *sw-decay*)
            (lambda () (setq *sw-decay* (not *sw-decay*)) (sync-minimoog-wiring!)))))

;; ==================== 8 Classic Minimoog Model D Presets ====================
;; Each preset: (name demo-pattern demo-rate mod-wheel knob-alist switch-alist)

(define *presets*
  (vector
    ;; 0: Bernie Worrell / P-Funk Fat Bass
    (list "1. P-Funk / Flashlight Bass" '(41 41 44 46 48 46 44 43) 5.2 0.12
          '((o1-range 2) (o1-wave 2) (o2-range 2) (o2-freq 0.506) (o2-wave 1)
            (o3-range 1) (o3-freq 0.495) (o3-wave 2)
            (mix-1 0.90) (mix-2 0.85) (mix-3 0.72) (mix-ext 0.55) (mix-noise 0.10)
            (flt-cut 0.34) (flt-res 0.58) (flt-amt 0.76)
            (feg-atk 0.02) (feg-dec 0.34) (feg-sus 0.14)
            (aeg-atk 0.01) (aeg-dec 0.38) (aeg-sus 0.72)
            (glide 0.28) (mod-mix 0.0) (fb-drv 0.48))
          '((m1 #t) (m2 #t) (m3 #t) (me #t) (mn #f) (o3c #t) (om #f) (fm #f)
            (k1 #t) (k2 #t) (gl #f) (dc #t) (a4 #f) (np #f) (ms1 #f)))

    ;; 1: Lucky Man / Keith Emerson Portamento Lead
    (list "2. Lucky Man / Emerson Lead" '(62 69 67 64 62 60 62 64) 3.0 0.28
          '((o1-range 3) (o1-wave 2) (o2-range 3) (o2-freq 0.508) (o2-wave 3)
            (o3-range 0) (o3-freq 0.54) (o3-wave 0)
            (mix-1 0.90) (mix-2 0.82) (mix-3 0.0) (mix-ext 0.0) (mix-noise 0.0)
            (flt-cut 0.62) (flt-res 0.32) (flt-amt 0.48)
            (feg-atk 0.08) (feg-dec 0.55) (feg-sus 0.62)
            (aeg-atk 0.05) (aeg-dec 0.55) (aeg-sus 0.88)
            (glide 0.58) (mod-mix 0.0) (fb-drv 0.15))
          '((m1 #t) (m2 #t) (m3 #f) (me #f) (mn #f) (o3c #f) (om #t) (fm #f)
            (k1 #t) (k2 #t) (gl #t) (dc #t) (a4 #f) (np #f) (ms1 #f)))

    ;; 2: Rick Wakeman / Prog Synth Solo
    (list "3. Wakeman Prog Solo" '(60 64 67 71 72 67 64 62) 6.0 0.22
          '((o1-range 3) (o1-wave 2) (o2-range 4) (o2-freq 0.504) (o2-wave 4)
            (o3-range 0) (o3-freq 0.58) (o3-wave 0)
            (mix-1 0.85) (mix-2 0.78) (mix-3 0.0) (mix-ext 0.35) (mix-noise 0.0)
            (flt-cut 0.54) (flt-res 0.54) (flt-amt 0.68)
            (feg-atk 0.03) (feg-dec 0.36) (feg-sus 0.42)
            (aeg-atk 0.02) (aeg-dec 0.42) (aeg-sus 0.85)
            (glide 0.22) (mod-mix 0.0) (fb-drv 0.32))
          '((m1 #t) (m2 #t) (m3 #f) (me #t) (mn #f) (o3c #f) (om #t) (fm #f)
            (k1 #t) (k2 #t) (gl #t) (dc #t) (a4 #f) (np #f) (ms1 #f)))

    ;; 3: Kraftwerk / Giorgio Tight Sequenced Bass
    (list "4. Giorgio / Autobahn Bass" '(45 45 57 45 48 45 55 52) 7.5 0.00
          '((o1-range 2) (o1-wave 2) (o2-range 1) (o2-freq 0.502) (o2-wave 0)
            (o3-range 2) (o3-freq 0.496) (o3-wave 3)
            (mix-1 0.88) (mix-2 0.80) (mix-3 0.55) (mix-ext 0.0) (mix-noise 0.0)
            (flt-cut 0.26) (flt-res 0.62) (flt-amt 0.82)
            (feg-atk 0.01) (feg-dec 0.20) (feg-sus 0.05)
            (aeg-atk 0.01) (aeg-dec 0.22) (aeg-sus 0.30)
            (glide 0.10) (mod-mix 0.0) (fb-drv 0.20))
          '((m1 #t) (m2 #t) (m3 #t) (me #f) (mn #f) (o3c #t) (om #f) (fm #f)
            (k1 #t) (k2 #f) (gl #f) (dc #f) (a4 #f) (np #f) (ms1 #f)))

    ;; 4: Chick Corea / Jazz Fusion Lead
    (list "5. Corea Fusion Lead" '(62 65 69 72 71 69 67 64) 5.5 0.30
          '((o1-range 3) (o1-wave 1) (o2-range 3) (o2-freq 0.505) (o2-wave 4)
            (o3-range 0) (o3-freq 0.52) (o3-wave 0)
            (mix-1 0.90) (mix-2 0.72) (mix-3 0.0) (mix-ext 0.0) (mix-noise 0.12)
            (flt-cut 0.48) (flt-res 0.46) (flt-amt 0.62)
            (feg-atk 0.04) (feg-dec 0.32) (feg-sus 0.35)
            (aeg-atk 0.02) (aeg-dec 0.35) (aeg-sus 0.80)
            (glide 0.18) (mod-mix 0.0) (fb-drv 0.10))
          '((m1 #t) (m2 #t) (m3 #f) (me #f) (mn #t) (o3c #f) (om #t) (fm #f)
            (k1 #t) (k2 #t) (gl #f) (dc #t) (a4 #f) (np #t) (ms1 #f)))

    ;; 5: Stevie Wonder / Feedback Overload Squelch
    (list "6. Boogie Feedback Overload" '(43 46 48 50 48 46 43 41) 5.8 0.18
          '((o1-range 2) (o1-wave 2) (o2-range 2) (o2-freq 0.504) (o2-wave 3)
            (o3-range 0) (o3-freq 0.45) (o3-wave 0)
            (mix-1 0.95) (mix-2 0.88) (mix-3 0.0) (mix-ext 0.92) (mix-noise 0.0)
            (flt-cut 0.38) (flt-res 0.76) (flt-amt 0.84)
            (feg-atk 0.01) (feg-dec 0.28) (feg-sus 0.18)
            (aeg-atk 0.01) (aeg-dec 0.32) (aeg-sus 0.75)
            (glide 0.24) (mod-mix 0.0) (fb-drv 0.88))
          '((m1 #t) (m2 #t) (m3 #f) (me #t) (mn #f) (o3c #f) (om #f) (fm #t)
            (k1 #t) (k2 #t) (gl #f) (dc #t) (a4 #f) (np #f) (ms1 #f)))

    ;; 6: Self-Oscillating Ladder Sci-Fi FX
    (list "7. Self-Osc Ladder Sci-Fi" '(53 60 65 72 65 60 53 48) 3.4 0.72
          '((o1-range 3) (o1-wave 0) (o2-range 3) (o2-freq 0.50) (o2-wave 0)
            (o3-range 0) (o3-freq 0.62) (o3-wave 0)
            (mix-1 0.20) (mix-2 0.0) (mix-3 0.0) (mix-ext 0.0) (mix-noise 0.35)
            (flt-cut 0.52) (flt-res 0.97) (flt-amt 0.55)
            (feg-atk 0.20) (feg-dec 0.60) (feg-sus 0.50)
            (aeg-atk 0.12) (aeg-dec 0.65) (aeg-sus 0.85)
            (glide 0.65) (mod-mix 0.25) (fb-drv 0.15))
          '((m1 #t) (m2 #f) (m3 #f) (me #f) (mn #t) (o3c #f) (om #t) (fm #t)
            (k1 #t) (k2 #t) (gl #t) (dc #t) (a4 #f) (np #t) (ms1 #f)))

    ;; 7: Gary Numan / Detuned 3-Osc Analog Brass
    (list "8. 3-Osc Analog Brass" '(53 57 60 65 64 60 57 55) 3.2 0.15
          '((o1-range 3) (o1-wave 2) (o2-range 3) (o2-freq 0.510) (o2-wave 2)
            (o3-range 3) (o3-freq 0.491) (o3-wave 2)
            (mix-1 0.85) (mix-2 0.82) (mix-3 0.82) (mix-ext 0.0) (mix-noise 0.0)
            (flt-cut 0.44) (flt-res 0.34) (flt-amt 0.68)
            (feg-atk 0.28) (feg-dec 0.52) (feg-sus 0.58)
            (aeg-atk 0.18) (aeg-dec 0.55) (aeg-sus 0.85)
            (glide 0.15) (mod-mix 0.0) (fb-drv 0.15))
          '((m1 #t) (m2 #t) (m3 #t) (me #f) (mn #f) (o3c #t) (om #f) (fm #f)
            (k1 #f) (k2 #t) (gl #f) (dc #t) (a4 #f) (np #f) (ms1 #f)))))

(define *cur-preset-idx* 0)
(define *demo-playing?* #f)

(define (load-preset! idx)
  (let* ((pi  (modulo idx (vector-length *presets*)))
         (pre (vector-ref *presets* pi))
         (pat (list-ref pre 1))
         (rt  (list-ref pre 2))
         (mw  (list-ref pre 3))
         (kbs (list-ref pre 4))
         (sws (list-ref pre 5)))
    (setq *cur-preset-idx* pi)
    (for-each (lambda (kv) (set-knob! (car kv) (cadr kv))) kbs)
    (mod-wheels 'set-pitch! 0.0)
    (mod-wheels 'set-mod! mw)
    (for-each
      (lambda (sv)
        (let ((k (car sv)) (v (cadr sv)))
          (cond ((eq? k 'm1)  (mod-mixer 'set-on! 'in1 v))
                ((eq? k 'm2)  (mod-mixer 'set-on! 'in2 v))
                ((eq? k 'm3)  (mod-mixer 'set-on! 'in3 v))
                ((eq? k 'me)  (mod-mixer 'set-on! 'ext v))
                ((eq? k 'mn)  (mod-mixer 'set-on! 'noise v))
                ((eq? k 'o3c) (setq *sw-osc3-ctrl* v))
                ((eq? k 'om)  (setq *sw-osc-mod* v))
                ((eq? k 'fm)  (setq *sw-flt-mod* v))
                ((eq? k 'k1)  (setq *sw-kbd-1* v))
                ((eq? k 'k2)  (setq *sw-kbd-2* v))
                ((eq? k 'gl)  (setq *sw-glide* v))
                ((eq? k 'dc)  (setq *sw-decay* v))
                ((eq? k 'a4)  (setq *sw-a440* v))
                ((eq? k 'np)  (setq *sw-noise-pink* v))
                ((eq? k 'ms1) (setq *sw-mod-src1* v)))))
      sws)
    (mod-ks 'set-pattern! pat)
    (mod-ks 'set-param! 'rate rt)
    (if *demo-playing?* (mod-ks 'start!) (mod-ks 'stop!))
    (sync-minimoog-wiring!)))

;; Initialize all knobs to default values
(let loop ((i 0))
  (when (< i (vector-length *knobs*))
    (let ((k (vector-ref *knobs* i))) (k-apply! k (k-def k)))
    (loop (+ i 1))))

;; ==================== Live Audio Streaming, MIDI Engine & Telemetry ====================

(define *scope-buf* (make-vector 140 0.0))
(define *vu-level*  0.0)
(define *overload?* #f)

;; MIDI Connection & Monophonic Legato Note-Stack State
(define *midi-connected*  '())  ;; list of (client-id . port-id) currently subscribed
(define *midi-port-list*  '())  ;; discovered external readable ports: ((cid pid cname pname) ...)
(define *midi-held-notes* '())  ;; stack of currently pressed MIDI notes (car = active last note)
(define *midi-sustain?*   #f)   ;; CC#64 sustain pedal state
(define *midi-led-ticks*  0)    ;; front-panel MIDI activity LED decay counter
(define *midi-last-msg*   "")   ;; last MIDI event summary

(define (midi-list-external-sources)
  (if (and *has-music* *midi-in*)
      (let* ((my-cid (car (*midi-in* 'address)))
             (all    (music-midi-ports)))
        (let loop ((ps all) (acc '()))
          (if (null? ps)
              (reverse acc)
              (let* ((p     (car ps))
                     (cid   (list-ref p 0))
                     (pid   (list-ref p 1))
                     (cname (list-ref p 2))
                     (pname (list-ref p 3))
                     (can-r (list-ref p 4)))
                (if (and can-r
                         (not (= cid my-cid))
                         (not (= cid 0))
                         (not (string=? cname "System")))
                    (loop (cdr ps) (cons (list cid pid cname pname) acc))
                    (loop (cdr ps) acc))))))
      '()))

(define (midi-disconnect-all!)
  (when *midi-in*
    (for-each
      (lambda (cp)
        (try (*midi-in* 'disconnect-from! (car cp) (cdr cp)) (catch _ #f)))
      *midi-connected*)
    (setq *midi-connected* '())))

(define (midi-connect-source! cid pid)
  (when *midi-in*
    (try
      (begin
        (*midi-in* 'connect-from! cid pid)
        (setq *midi-connected* (cons (cons cid pid) *midi-connected*))
        #t)
      (catch _ #f))))

(define (midi-connect-all-external!)
  (midi-disconnect-all!)
  (let ((srcs (midi-list-external-sources))
        (cnt 0))
    (for-each
      (lambda (p)
        (when (midi-connect-source! (car p) (cadr p))
          (setq cnt (+ cnt 1))))
      srcs)
    cnt))

(define (midi-auto-connect-startup!)
  (when (and *has-music* *midi-in*)
    (let ((addr (*midi-in* 'address)))
      (println (format "  MIDI In port ready: Minimoog-D:MIDI In (~a:~a)" (car addr) (cadr addr))))
    (cond
      (*midi-arg*
       (let ((hit (music-find-midi-port *midi-arg* 'in)))
         (if hit
             (begin
               (midi-connect-source! (car hit) (cadr hit))
               (println (format "  Auto-connected MIDI In: ~a:~a (~a : ~a)"
                                (car hit) (cadr hit) (caddr hit) (cadddr hit))))
             (println (format "  Note: no MIDI In port matching ~s found." *midi-arg*)))))
      ((not *smoke?*)
       ;; Auto-connect any non-Midi-Through hardware USB MIDI controllers on startup!
       (for-each
         (lambda (p)
           (when (not (string=? (caddr p) "Midi Through"))
             (when (midi-connect-source! (car p) (cadr p))
               (println (format "  Auto-connected hardware MIDI In: ~a:~a (~a : ~a)"
                                (car p) (cadr p) (caddr p) (cadddr p))))))
         (midi-list-external-sources))))))

(define (midi-remove-note note xs)
  (filter (lambda (n) (not (= n note))) xs))

(define (midi-note-on! note vel01)
  (when *demo-playing?*
    (setq *demo-playing?* #f)
    (mod-ks 'stop!)
    (try (btn-demo 'set-text! "Demo Riff: OFF") (catch _ #f)))
  (setq *midi-held-notes* (cons note (midi-remove-note note *midi-held-notes*))
        *kb-active-midi*  note
        *midi-last-msg*   (format "~a" (midi->note note)))
  (mod-ks 'key-on! note vel01))

(define (midi-note-off! note)
  (setq *midi-held-notes* (midi-remove-note note *midi-held-notes*))
  (cond
    ;; Legato last-note priority: glide back to previously held key!
    ((pair? *midi-held-notes*)
     (let ((prev (car *midi-held-notes*)))
       (setq *kb-active-midi* prev)
       (mod-ks 'key-on! prev 0.90)))
    ;; Sustain pedal held: keep gate open until CC#64 releases
    (*midi-sustain?* #f)
    (else
     (setq *kb-active-midi* #f)
     (mod-ks 'key-off!))))

(define (midi-all-notes-off!)
  (setq *midi-held-notes* '()
        *midi-sustain?*   #f
        *kb-active-midi*  #f)
  (mod-ks 'key-off!))

(define (handle-midi-event! ev)
  (when (pair? ev)
    (let* ((tag (car ev))
           (ch  (if (and (pair? (cdr ev)) (integer? (cadr ev))) (+ (cadr ev) 1) 0))
           (ch-ok? (or (= *midi-ch* 0) (= ch 0) (= ch *midi-ch*))))
      (when ch-ok?
        (setq *midi-led-ticks* 8)
        (cond
          ((eq? tag 'note-on)
           (let ((note (caddr ev)) (vel (cadddr ev)))
             (if (> vel 0)
                 (midi-note-on! note (/ (exact->inexact vel) 127.0))
                 (midi-note-off! note))))
          ((eq? tag 'note-off)
           (midi-note-off! (caddr ev)))
          ((eq? tag 'pitch-bend)
           (let ((pb (/ (exact->inexact (caddr ev)) 8192.0)))
             (mod-wheels 'set-pitch! pb)
             (setq *midi-last-msg* (format "PB ~a" (fmt2 pb)))))
          ((eq? tag 'cc)
           (let* ((cc  (caddr ev))
                  (val (cadddr ev))
                  (u   (/ (exact->inexact val) 127.0)))
             (setq *midi-last-msg* (format "CC~a=~a" cc val))
             (cond
               ((= cc 1)   (mod-wheels 'set-mod! u))                       ;; Mod Wheel
               ((= cc 74)  (set-knob! 'flt-cut u))                         ;; Filter Cutoff
               ((= cc 71)  (set-knob! 'flt-res u))                         ;; Filter Emphasis
               ((= cc 5)   (set-knob! 'glide u))                           ;; Glide Time
               ((= cc 65)  (setq *sw-glide* (>= val 64)) (sync-minimoog-wiring!)) ;; Glide On/Off
               ((= cc 7)   (set-knob! 'main-vol u))                        ;; Main Volume
               ((= cc 64)                                                  ;; Sustain Pedal
                (setq *midi-sustain?* (>= val 64))
                (when (and (not *midi-sustain?*) (null? *midi-held-notes*))
                  (setq *kb-active-midi* #f)
                  (mod-ks 'key-off!)))
               ((or (= cc 120) (= cc 123)) (midi-all-notes-off!))))))))))

(define (audio-tick!)
  ;; Poll ALSA/PipeWire MIDI input (Notes, Legato stack, Pitch Bend, CCs!)
  (when (> *midi-led-ticks* 0)
    (setq *midi-led-ticks* (- *midi-led-ticks* 1)))
  (when *midi-in*
    (for-each handle-midi-event! (*midi-in* 'poll)))

  (when *audio-running?*
    (let ((target-q (if *audio-out* 2048 512))
          (blk 512))
      (let loop ((iters 0))
        (let ((queued (if *audio-out* (*audio-out* 'queued-frames) (* iters blk))))
          (when (and (< queued target-q) (< iters 4))
            (no-grad
              (let* ((y   (tensor-clamp (rack 'render-out blk 'out 'out) -0.98 0.98))
                     (pk  (((y 'abs) 'max) 'item)))
                (when *audio-out* (*audio-out* 'push! y))
                (setq *vu-level*  (+ (* 0.65 *vu-level*) (* 0.35 pk))
                      *overload?* (> (mod-mixer 'overload-level) 1.35))
                (let ((pts ((y 'slice 0 0 140) '->list)))
                  (let sloop ((i 0) (xs pts))
                    (when (and (< i 140) (pair? xs))
                      (vector-set! *scope-buf* i (car xs))
                      (sloop (+ i 1) (cdr xs)))))))
            (loop (+ iters 1))))))))

;; ==================== Front Panel Geometry & Keyboard Layout ====================

(define *W* 1360)
(define *H* 756)

;; Left-Hand Controller Wheels (x = 58..214, y = 568..710)
(define *PW-X* 66)  (define *PW-Y* 568) (define *PW-W* 50) (define *PW-H* 132)
(define *MW-X* 152) (define *MW-Y* 568) (define *MW-W* 50) (define *MW-H* 132)

;; Authentic 44-Key Minimoog Model D F-to-C Keyboard (F1=41 .. C5=84, 26 white keys!)
(define *KB-X0* 246)
(define *KB-Y0* 494)
(define *KB-NWHITE* 26)
(define *KB-KW* 41.5) ;; 26 * 41.5 = 1079px -> 246..1325
(define *KB-KH* 232)
(define *kb-active-midi* #f)

;; White-key semitone offsets starting from F (MIDI 41): F G A B C D E
(define *f-white-semis* '#(0 2 4 6 7 9 11))
(define (kb-white->midi idx)
  (+ 41 (* 12 (quotient idx 7)) (vector-ref *f-white-semis* (modulo idx 7))))
(define (kb-has-black? idx)
  ;; F#, G#, A#, (skip B), C#, D#, (skip E)
  (let ((m (modulo idx 7)))
    (and (< idx (- *KB-NWHITE* 1))
         (or (= m 0) (= m 1) (= m 2) (= m 4) (= m 5)))))

;; ==================== Authentic Minimoog Visual Drawing Routines ====================

(define (draw-moog-section c x y w h title)
  (c 'draw-rect x y w h "#15171b" "#5e6570" 1.5)
  ;; Classic Moog crisp white top section title banner
  (c 'draw-rect x y w 24 "#1f2329" "#5e6570" 1.2)
  (c 'draw-text (+ x (/ (- w (* (string-length title) 6.6)) 2.0)) (+ y 16.5) title "#f0f3f7" 9.5))

(define (draw-moog-knob c k selected?)
  (let* ((cx   (k-x k))
         (cy   (k-y k))
         (r    (k-r k))
         (kind (k-kind k))
         (lbl  (k-label k))
         (val  (k-fmt k))
         (u    (if (eq? kind 'rotary6) (/ (exact->inexact (k-val k)) 5.0) (k-val k)))
         (ang  (+ (* 0.75 *pi*) (* u 1.5 *pi*))))
    ;; Tick marks / 6-position labels around Moog knob skirt
    (if (eq? kind 'rotary6)
        (let ((lbls (k-labels k)))
          (let loop ((i 0))
            (when (< i 6)
              (let* ((a  (+ (* 0.75 *pi*) (* (/ i 5.0) 1.5 *pi*)))
                     (r1 (+ r 3)) (r2 (+ r 7))
                     (rt (+ r 15))
                     (s  (vector-ref lbls i))
                     (tx (+ cx (* rt (cos a)) (- (* (string-length s) 2.5))))
                     (ty (+ cy (* rt (sin a)) 3.0))
                     (hi? (= i (k-val k))))
                (c 'draw-line (+ cx (* r1 (cos a))) (+ cy (* r1 (sin a)))
                              (+ cx (* r2 (cos a))) (+ cy (* r2 (sin a)))
                              (if hi? "#ffcf40" "#9aa3b2") 1.5)
                (c 'draw-text tx ty s (if hi? "#ffcf40" "#aab4c4") 6.4))
              (loop (+ i 1)))))
        (let loop ((i 0))
          (when (<= i 10)
            (let* ((a  (+ (* 0.75 *pi*) (* (/ i 10.0) 1.5 *pi*)))
                   (r1 (+ r 3)) (r2 (+ r (if (= (modulo i 5) 0) 8 5))))
              (c 'draw-line (+ cx (* r1 (cos a))) (+ cy (* r1 (sin a)))
                            (+ cx (* r2 (cos a))) (+ cy (* r2 (sin a)))
                            (if (= (modulo i 5) 0) "#d0d6e0" "#6c7482")
                            (if (= (modulo i 5) 0) 1.6 1.0)))
            (loop (+ i 1)))))
    ;; Iconic Moog fluted black skirt + brushed silver aluminum cap + crisp white pointer!
    (c 'draw-circle (+ cx 1.5) (+ cy 2.5) (+ r 1.5) "#00000088" #f 0.0)
    (c 'draw-circle cx cy r "#121418" (if selected? "#ffcf40" "#58606d") (if selected? 2.2 1.4))
    (c 'draw-circle cx cy (* r 0.66) "#c4cbd4" "#2a2e36" 1.2)
    (c 'draw-circle cx cy (* r 0.56) "#dde2e8" #f 0.0)
    ;; White pointer line from inner cap to outer skirt edge
    (c 'draw-line (+ cx (* (* r 0.22) (cos ang))) (+ cy (* (* r 0.22) (sin ang)))
                  (+ cx (* (- r 1.5)  (cos ang))) (+ cy (* (- r 1.5)  (sin ang)))
                  "#111418" 2.6)
    (c 'draw-line (+ cx (* (* r 0.64) (cos ang))) (+ cy (* (* r 0.64) (sin ang)))
                  (+ cx (* (- r 1.5)  (cos ang))) (+ cy (* (- r 1.5)  (sin ang)))
                  "#ffffff" 2.2)
    ;; Crisp white label & value readout below knob
    (let ((ly (+ cy r (if (eq? kind 'rotary6) 24 16))))
      (c 'draw-text (- cx (* (string-length lbl) 3.1)) ly lbl "#eef2f6" 7.8)
      (when (eq? kind 'cont)
        (c 'draw-text (- cx (* (string-length val) 2.7)) (+ ly 11) val "#9aa4b4" 7.2)))))

(define (draw-rocker c sw)
  (let* ((lbl  (vector-ref sw 1))
         (soff (vector-ref sw 2))
         (son  (vector-ref sw 3))
         (x    (vector-ref sw 4))
         (y    (vector-ref sw 5))
         (w    (vector-ref sw 6))
         (h    (vector-ref sw 7))
         (col  (vector-ref sw 8))
         (on?  ((vector-ref sw 9)))
         (hi   (cond ((eq? col 'red)   "#e0382e")
                     ((eq? col 'white) "#e8ecee")
                     (else             "#2684e8")))
         (lo   (cond ((eq? col 'red)   "#5c1915")
                     ((eq? col 'white) "#686e75")
                     (else             "#133863")))
         (hw   (/ w 2.0)))
    ;; Label above rocker
    (when (> (string-length lbl) 0)
      (c 'draw-text (+ x (/ (- w (* (string-length lbl) 5.2)) 2.0)) (- y 5) lbl "#d6dde6" 7.2))
    ;; Bezel + split 3D rocker halves (left=OFF, right=ON)
    (c 'draw-rect (- x 2) (- y 2) (+ w 4) (+ h 4) "#090b0e" "#58606c" 1.2)
    (c 'draw-rect x y hw h (if on? lo hi) "#0e1014" 1.0)
    (c 'draw-rect (+ x hw) y hw h (if on? hi lo) "#0e1014" 1.0)
    ;; Center ridge line
    (c 'draw-line (+ x hw) y (+ x hw) (+ y h) "#ffffff55" 1.4)
    ;; Sub-labels inside rocker halves
    (let ((fg-l (if (and (eq? col 'white) (not on?)) "#111" "#ffffff"))
          (fg-r (if (and (eq? col 'white) on?) "#111" "#ffffff")))
      (when (> (string-length soff) 0)
        (c 'draw-text (+ x 4) (+ y 16) soff fg-l 6.8))
      (when (> (string-length son) 0)
        (c 'draw-text (+ x hw 4) (+ y 16) son fg-r 6.8)))))

(define (draw-wheel c x y w h title val bipolar?)
  (c 'draw-text (+ x (/ (- w (* (string-length title) 5.8)) 2.0)) (- y 7) title "#e0e6ee" 8.0)
  ;; Recessed aluminum slot
  (c 'draw-rect x y w h "#090b0e" "#68707d" 1.6)
  (c 'draw-rect (+ x 6) (+ y 6) (- w 12) (- h 12) "#1b1f26" "#383e48" 1.0)
  ;; Knurled wheel ridges
  (let loop ((gy (+ y 14)))
    (when (< gy (+ y h -12))
      (c 'draw-line (+ x 8) gy (+ x w -8) gy "#2c323d" 1.2)
      (loop (+ gy 8))))
  ;; Center detent mark for Pitch wheel
  (when bipolar?
    (let ((mid (+ y (/ h 2.0))))
      (c 'draw-line (- x 4) mid (+ x 4) mid "#ffcf40" 1.6)
      (c 'draw-line (+ x w -4) mid (+ x w 4) mid "#ffcf40" 1.6)))
  ;; Active thumb notch position
  (let* ((u  (if bipolar? (* 0.5 (+ 1.0 val)) val))
         (ny (+ y (- h 16) (- (* u (- h 32))))))
    (c 'draw-rect (+ x 5) (- ny 6) (- w 10) 12 "#c8d0da" "#111418" 1.4)
    (c 'draw-line (+ x 8) ny (+ x w -8) ny "#111418" 2.0)))

(define (draw-minimoog-keyboard c)
  ;; 26 Ivory White Keys (F1 .. C5)
  (let loop ((i 0))
    (when (< i *KB-NWHITE*)
      (let* ((kx   (+ *KB-X0* (* i *KB-KW*)))
             (midi (kb-white->midi i))
             (act? (and *kb-active-midi* (= *kb-active-midi* midi))))
        (c 'draw-rect kx *KB-Y0* (- *KB-KW* 1.5) *KB-KH*
                      (if act? "#ffe082" "#f6f2e8") "#2a2824" 1.2)
        ;; Subtle shadow under top lip
        (c 'draw-rect (+ kx 1) *KB-Y0* (- *KB-KW* 3.5) 8 "#00000018" #f 0.0)
        ;; Mark C keys (C2, C3, C4, C5)
        (when (= (modulo midi 12) 0)
          (c 'draw-text (+ kx 12) (+ *KB-Y0* *KB-KH* -12)
                        (format "C~a" (- (quotient midi 12) 1)) "#5a544a" 8.5)))
      (loop (+ i 1))))
  ;; 18 Ebony Black Keys
  (let loop ((i 0))
    (when (< i *KB-NWHITE*)
      (when (kb-has-black? i)
        (let* ((bx   (+ *KB-X0* (* (+ i 1) *KB-KW*) -14.5))
               (midi (+ (kb-white->midi i) 1))
               (act? (and *kb-active-midi* (= *kb-active-midi* midi))))
          (c 'draw-rect bx *KB-Y0* 27 142 (if act? "#d68a1a" "#14161a") "#08090c" 1.3)
          (c 'draw-rect (+ bx 4) (+ *KB-Y0* 6) 19 124 (if act? "#f2a93b" "#252930") #f 0.0)))
      (loop (+ i 1)))))

(define (redraw-panel! c)
  ;; 1. Warm American Walnut Hardwood Cabinet
  (c 'clear "#563119")
  (c 'draw-rect 12 10 (- *W* 24) (- *H* 20) "#6a3e21" "#341c0d" 3.0)
  ;; Upper angled matte-black brushed aluminum control panel bed
  (c 'draw-rect 24 18 (- *W* 48) 452 "#111317" "#2a170b" 2.5)
  ;; Walnut cheek bar separating Upper Control Panel & Lower Keyboard/LHC Bed
  (c 'draw-rect 16 472 (- *W* 32) 14 "#4a2914" "#2b1609" 1.5)

  ;; 2. Five Authentic Minimoog Model D Control Panel Sections
  (draw-moog-section c 34  26 192 436 "CONTROLLERS")
  (draw-moog-section c 236 26 350 436 "OSCILLATOR BANK")
  (draw-moog-section c 596 26 230 436 "MIXER")
  (draw-moog-section c 836 26 316 436 "MODIFIERS")
  (draw-moog-section c 1162 26 164 436 "OUTPUT")

  ;; Controllers MIDI Activity LED + live readout at bottom of Controllers section
  (let ((midi-on? (> *midi-led-ticks* 0)))
    (c 'draw-circle 56 426 5.5 (if midi-on? "#39f584" "#143020") "#607068" 1.0)
    (c 'draw-text 68 430 (if (> (string-length *midi-last-msg*) 0)
                             (format "MIDI IN: ~a" *midi-last-msg*)
                             "MIDI IN")
                  (if midi-on? "#6affaa" "#80909e") 7.5))

  ;; Oscillator Bank internal row dividers & badges
  (c 'draw-line 244 172 578 172 "#303640" 1.2)
  (c 'draw-line 244 298 578 298 "#303640" 1.2)
  (c 'draw-text 376 108 "OSCILLATOR 1" "#8a94a4" 8.5)
  (c 'draw-text 378 122 "(MASTER TUNE)" "#5a6370" 7.0)
  (c 'draw-text 376 190 "OSCILLATOR 2" "#8a94a4" 8.0)
  (c 'draw-text 376 310 "OSCILLATOR 3" "#8a94a4" 8.0)

  ;; Mixer Red OVERLOAD Indicator LED (next to Ext In!)
  (c 'draw-circle 808 66 5.5 (if *overload?* "#ff2a24" "#381210") "#6e7682" 1.0)
  (c 'draw-text 744 70 "OVERLOAD" (if *overload?* "#ff5e57" "#788290") 7.0)

  ;; Modifiers internal divider: FILTER (top) vs LOUDNESS CONTOUR (bottom)
  (c 'draw-text 974 110 "FILTER" "#aab4c2" 8.5)
  (c 'draw-line 846 322 1142 322 "#4c5460" 1.5)
  (c 'draw-text 940 342 "LOUDNESS CONTOUR" "#eef2f6" 8.5)

  ;; Output Section: Mini Phosphor CRT Scope, Red Power Pilot Lamp & Classic `minimoog` Badge!
  (let* ((sx 1174) (sy 296) (sw 140) (sh 76) (mid (+ sy (/ sh 2.0))))
    (c 'draw-rect sx sy sw sh "#09150e" "#4c5460" 1.5)
    (c 'draw-line sx mid (+ sx sw) mid "#173c26" 1.0)
    (let ((pts (let loop ((i 0) (acc '()))
                 (if (>= i 140)
                     (reverse acc)
                     (let* ((px (+ sx (* (/ i 139.0) sw)))
                            (v  (clamp (vector-ref *scope-buf* i) -1.0 1.0))
                            (py (- mid (* v (- (/ sh 2.0) 6)))))
                       (loop (+ i 1) (cons (list px py) acc)))))))
      (c 'draw-polyline pts "#42f584" 1.7)))
  ;; Output VU bar
  (c 'draw-rect 1174 380 140 10 "#0b0d10" "#4c5460" 1.0)
  (c 'draw-rect 1175 381 (* 138 (clamp *vu-level* 0.0 1.0)) 8
                (if (> *vu-level* 0.85) "#eb3b3b" "#39d976") #f 0.0)
  ;; Classic Silver `minimoog` Nameplate + Red Power Pilot Lamp
  (c 'draw-rect 1174 402 140 46 "#0b0d10" "#88909c" 1.5)
  (c 'draw-circle 1192 425 6.5 (if *audio-running?* "#ff3b30" "#3a1412") "#98a0ac" 1.2)
  (c 'draw-text 1206 424 "minimoog" "#eef2f6" 13)
  (c 'draw-text 1218 439 "MODEL D" "#a8b2c0" 7.5)

  ;; 3. Draw all Front-Panel Knobs & Rocker Switches
  (let loop ((i 0))
    (when (< i (vector-length *knobs*))
      (let ((k (vector-ref *knobs* i)))
        (draw-moog-knob c k (and *drag-knob* (eq? *drag-knob* k))))
      (loop (+ i 1))))
  (let loop ((i 0))
    (when (< i (vector-length *rockers*))
      (draw-rocker c (vector-ref *rockers* i))
      (loop (+ i 1))))

  ;; 4. Lower Panel: Left-Hand Controller (Pitch & Mod Wheels) + 44-Key F-to-C Keyboard!
  (c 'draw-rect 34 490 198 240 "#15171b" "#3c2312" 2.0)
  (let ((pv (((mod-wheels 'param 'pitch) 'detach) 'item))
        (mv (((mod-wheels 'param 'mod)   'detach) 'item)))
    (draw-wheel c *PW-X* *PW-Y* *PW-W* *PW-H* "PITCH" pv #t)
    (draw-wheel c *MW-X* *MW-Y* *MW-W* *MW-H* "MOD"   mv #f))
  ;; Draw the two LHC rockers on top of LHC box
  (draw-rocker c (vector-ref *rockers* (- (vector-length *rockers*) 2)))
  (draw-rocker c (vector-ref *rockers* (- (vector-length *rockers*) 1)))

  ;; Classic 44-Key F-to-C Piano Keyboard
  (c 'draw-rect (- *KB-X0* 4) (- *KB-Y0* 4) (+ (* *KB-NWHITE* *KB-KW*) 8) (+ *KB-KH* 8) "#1a120b" "#3a2110" 2.0)
  (draw-minimoog-keyboard c))

;; ==================== Hit-Testing & Interaction State ====================

(define *drag-knob* #f)
(define *drag-start-y* 0.0)
(define *drag-start-v* 0.0)
(define *drag-wheel* #f) ;; 'pitch | 'mod | #f
(define *drag-kbd?*  #f)

(define (hit-knob x y)
  (let loop ((i 0))
    (if (>= i (vector-length *knobs*))
        #f
        (let* ((k (vector-ref *knobs* i))
               (dx (- x (k-x k))) (dy (- y (k-y k)))
               (r  (+ (k-r k) 9)))
          (if (<= (+ (* dx dx) (* dy dy)) (* r r)) k (loop (+ i 1)))))))

(define (hit-rocker x y)
  (let loop ((i 0))
    (if (>= i (vector-length *rockers*))
        #f
        (let* ((sw (vector-ref *rockers* i))
               (rx (vector-ref sw 4)) (ry (vector-ref sw 5))
               (rw (vector-ref sw 6)) (rh (vector-ref sw 7)))
          (if (and (>= x (- rx 2)) (<= x (+ rx rw 2)) (>= y (- ry 2)) (<= y (+ ry rh 2)))
              sw
              (loop (+ i 1)))))))

(define (hit-keyboard x y)
  (if (and (>= x *KB-X0*) (< x (+ *KB-X0* (* *KB-NWHITE* *KB-KW*)))
           (>= y *KB-Y0*) (< y (+ *KB-Y0* *KB-KH*)))
      (let ((black-hit
              (if (< y (+ *KB-Y0* 142))
                  (let loop ((i 0))
                    (cond ((>= i *KB-NWHITE*) #f)
                          ((and (kb-has-black? i)
                                (>= x (+ *KB-X0* (* (+ i 1) *KB-KW*) -14.5))
                                (<  x (+ *KB-X0* (* (+ i 1) *KB-KW*) 12.5)))
                           (+ (kb-white->midi i) 1))
                          (else (loop (+ i 1)))))
                  #f)))
        (if black-hit
            black-hit
            (let ((wi (inexact->exact (floor (/ (- x *KB-X0*) *KB-KW*)))))
              (if (and (>= wi 0) (< wi *KB-NWHITE*)) (kb-white->midi wi) #f))))
      #f))

(define (update-wheel! which y)
  (let* ((wy (if (eq? which 'pitch) *PW-Y* *MW-Y*))
         (wh (if (eq? which 'pitch) *PW-H* *MW-H*))
         (u  (clamp (/ (- (+ wy wh -16) y) (- wh 32.0)) 0.0 1.0)))
    (if (eq? which 'pitch)
        (mod-wheels 'set-pitch! (- (* 2.0 u) 1.0))
        (mod-wheels 'set-mod! u))))

;; ==================== Qt 6 Application Window ====================

(define app (Application))
(define win (Window "Minimoog Model D — LiTorch Differentiable Eurorack Emulator" 1384 824))
(define root (VBox))
(win 'set-layout! root)

(define topbar (HBox))
(define lbl-brand (Label "MINIMOOG D"))
(define cb-preset (ComboBox))
(let loop ((i 0))
  (when (< i (vector-length *presets*))
    (cb-preset 'add-item! (car (vector-ref *presets* i)))
    (loop (+ i 1))))

;; MIDI Input Port & Channel Selectors
(define lbl-midi  (Label "MIDI In:"))
(define cb-midi   (ComboBox))
(cb-midi 'add-item! "Virtual Port Only")
(cb-midi 'add-item! "All External MIDI")
(setq *midi-port-list* (midi-list-external-sources))
(for-each
  (lambda (p)
    (cb-midi 'add-item! (format "~a:~a ~a" (car p) (cadr p) (caddr p))))
  *midi-port-list*)

(define cb-mch (ComboBox))
(cb-mch 'add-item! "Ch: Omni")
(for* (ch 1 17) (cb-mch 'add-item! (format "Ch: ~a" ch)))
(cb-mch 'set-current-index! (clamp *midi-ch* 0 16))

(define btn-mscan (Button "Scan MIDI"))
(define btn-demo  (Button "Demo Riff: OFF"))
(define btn-audio (Button "Audio: ON"))
(define lbl-stat  (Label "MIDI Ready (Notes, PitchBend, CC1/74/71/5/64/7)"))

(topbar 'add lbl-brand)
(topbar 'add cb-preset)
(topbar 'add lbl-midi)
(topbar 'add cb-midi)
(topbar 'add cb-mch)
(topbar 'add btn-mscan)
(topbar 'add btn-demo)
(topbar 'add btn-audio)
(topbar 'add lbl-stat 1)
(root 'add topbar)

(define panel (Canvas *W* *H*))
(panel 'set-keep-aspect! #t)
(root 'add panel 1)

(cb-midi 'on-change
  (lambda (idx txt)
    (midi-disconnect-all!)
    (cond
      ((= idx 0)
       (lbl-stat 'set-text!
                 (if *midi-in*
                     (let ((a (*midi-in* 'address)))
                       (format "MIDI In: Virtual port Minimoog-D (~a:~a) — patch via qpwgraph/aconnect" (car a) (cadr a)))
                     "MIDI unavailable")))
      ((= idx 1)
       (let ((n (midi-connect-all-external!)))
         (lbl-stat 'set-text! (format "MIDI In: Connected all ~a external MIDI source(s)" n))))
      (else
       (let ((pi (- idx 2)))
         (when (and (>= pi 0) (< pi (length *midi-port-list*)))
           (let ((p (list-ref *midi-port-list* pi)))
             (midi-connect-source! (car p) (cadr p))
             (lbl-stat 'set-text! (format "MIDI In connected: ~a:~a (~a : ~a)"
                                          (car p) (cadr p) (caddr p) (cadddr p))))))))))

(cb-mch 'on-change
  (lambda (idx _txt)
    (setq *midi-ch* idx)
    (lbl-stat 'set-text! (if (= idx 0) "MIDI Channel: Omni (all 16 channels)" (format "MIDI Channel: ~a" idx)))))

(btn-mscan 'on-click
  (lambda ()
    (let ((srcs (midi-list-external-sources))
          (cnt  0))
      (midi-disconnect-all!)
      (for-each
        (lambda (p)
          (when (not (string=? (caddr p) "Midi Through"))
            (when (midi-connect-source! (car p) (cadr p))
              (setq cnt (+ cnt 1)))))
        srcs)
      (if (> cnt 0)
          (lbl-stat 'set-text! (format "Scanned & connected ~a hardware MIDI controller(s)!" cnt))
          (let ((n (midi-connect-all-external!)))
            (lbl-stat 'set-text! (if (> n 0)
                                     (format "Connected ~a external MIDI source(s) (incl. Midi Through)." n)
                                     "No external MIDI keyboards found; virtual port ready.")))))))

(midi-auto-connect-startup!)

(cb-preset 'on-change
  (lambda (idx _txt)
    (load-preset! idx)
    (lbl-stat 'set-text! (format "Loaded Minimoog patch: ~a" (car (vector-ref *presets* idx))))
    (redraw-panel! panel)))

(btn-demo 'on-click
  (lambda ()
    (setq *demo-playing?* (not *demo-playing?*))
    (if *demo-playing?* (mod-ks 'start!) (mod-ks 'stop!))
    (btn-demo 'set-text! (if *demo-playing?* "Demo Riff: PLAY" "Demo Riff: OFF"))))

(btn-audio 'on-click
  (lambda ()
    (setq *audio-running?* (not *audio-running?*))
    (btn-audio 'set-text! (if *audio-running?* "Audio: ON" "Audio: MUTED"))
    (redraw-panel! panel)))

(panel 'on-mouse-press
  (lambda (x y btn)
    (let ((hk (hit-knob x y))
          (hr (hit-rocker x y))
          (km (hit-keyboard x y)))
      (cond
        ;; 1. Rocker Switch click
        (hr
         ((vector-ref hr 10))
         (lbl-stat 'set-text! (format "Switch ~a -> ~a"
                                      (vector-ref hr 1)
                                      (if ((vector-ref hr 9)) "ON" "OFF"))))
        ;; 2. Knob drag (click rotary6 to step, drag vertically for any knob, right-click resets)
        (hk
         (cond
           ((= btn 2) (k-apply! hk (k-def hk)))
           ((eq? (k-kind hk) 'rotary6)
            (setq *drag-knob* hk *drag-start-y* y *drag-start-v* (exact->inexact (k-val hk)))
            (k-apply! hk (modulo (+ (k-val hk) 1) 6)))
           (else
            (setq *drag-knob* hk *drag-start-y* y *drag-start-v* (k-val hk)))))
        ;; 3. Pitch Wheel
        ((and (>= x *PW-X*) (<= x (+ *PW-X* *PW-W*)) (>= y *PW-Y*) (<= y (+ *PW-Y* *PW-H*)))
         (setq *drag-wheel* 'pitch)
         (update-wheel! 'pitch y))
        ;; 4. Mod Wheel
        ((and (>= x *MW-X*) (<= x (+ *MW-X* *MW-W*)) (>= y *MW-Y*) (<= y (+ *MW-Y* *MW-H*)))
         (setq *drag-wheel* 'mod)
         (update-wheel! 'mod y))
        ;; 5. 44-Key Piano Keyboard
        (km
         (when *demo-playing?*
           (setq *demo-playing?* #f)
           (mod-ks 'stop!)
           (btn-demo 'set-text! "Demo Riff: OFF"))
         (setq *drag-kbd?* #t *kb-active-midi* km)
         (mod-ks 'key-on! km 0.92)))
      (redraw-panel! panel))))

(panel 'on-mouse-move
  (lambda (x y buttons)
    (cond
      (*drag-knob*
       (if (eq? (k-kind *drag-knob*) 'rotary6)
           (let ((nv (clamp (+ *drag-start-v* (/ (- *drag-start-y* y) 28.0)) 0.0 5.0)))
             (k-apply! *drag-knob* nv))
           (let ((nv (+ *drag-start-v* (/ (- *drag-start-y* y) 150.0))))
             (k-apply! *drag-knob* nv)))
       (redraw-panel! panel))
      (*drag-wheel*
       (update-wheel! *drag-wheel* y)
       (redraw-panel! panel))
      (*drag-kbd?*
       (let ((km (hit-keyboard x y)))
         (when (and km (not (equal? km *kb-active-midi*)))
           (setq *kb-active-midi* km)
           (mod-ks 'key-on! km 0.92)
           (redraw-panel! panel)))))))

(panel 'on-mouse-release
  (lambda (x y btn)
    (when *drag-knob* (setq *drag-knob* #f))
    (when *drag-wheel*
      ;; Classic Minimoog Pitch Wheel snaps back to center on release!
      (when (eq? *drag-wheel* 'pitch) (mod-wheels 'set-pitch! 0.0))
      (setq *drag-wheel* #f))
    (when *drag-kbd?*
      (setq *drag-kbd?* #f)
      (when *kb-active-midi*
        (mod-ks 'key-off! *kb-active-midi*)
        (setq *kb-active-midi* #f)))
    (redraw-panel! panel)))

;; Computer QWERTY Keyboard -> Minimoog 44-Key Keyboard
(define *qwerty-midi*
  '((z . 48) (s . 49) (x . 50) (d . 51) (c . 52) (v . 53) (g . 54) (b . 55) (h . 56) (n . 57) (j . 58) (m . 59)
    (q . 60) (|2| . 61) (w . 62) (|3| . 63) (e . 64) (r . 65) (|5| . 66) (t . 67) (|6| . 68) (y . 69) (|7| . 70) (u . 71) (i . 72)))

(panel 'on-key-press
  (lambda (ksym)
    (let ((hit (assq ksym *qwerty-midi*)))
      (when hit
        (when *demo-playing?* (setq *demo-playing?* #f) (mod-ks 'stop!) (btn-demo 'set-text! "Demo Riff: OFF"))
        (setq *kb-active-midi* (cdr hit))
        (mod-ks 'key-on! (cdr hit) 0.92)
        (redraw-panel! panel)))))

(panel 'on-key-release
  (lambda (ksym)
    (let ((hit (assq ksym *qwerty-midi*)))
      (when hit
        (mod-ks 'key-off! (cdr hit))
        (when (and *kb-active-midi* (= *kb-active-midi* (cdr hit)))
          (setq *kb-active-midi* #f))
        (redraw-panel! panel)))))

;; Load initial preset!
(load-preset! *init-pre*)
(cb-preset 'set-current-index! *cur-preset-idx*)
(redraw-panel! panel)

;; ==================== Smoke-Test vs Live Interactive Run ====================

(if *smoke?*
    (begin
      (println "=== Minimoog Model D Emulator Smoke Test ===")
      (setq *demo-playing?* #t)
      (for* (p 0 4)
        (load-preset! p)
        (audio-tick!)
        (println (format "  Preset ~a OK | VU=~a | Overload=~a"
                         (car (vector-ref *presets* p))
                         (fmt2 *vu-level*) *overload?*)))
      ;; Test real ALSA Sequencer MIDI Input loopback (Note On, Pitch Bend, CC#1, CC#74, Note Off)
      (when (and *has-music* *midi-in*)
        (setq *demo-playing?* #f)
        (mod-ks 'stop!)
        (let ((mout (MidiOut "TestMinimoogSender" "Out")))
          (mout 'connect-to! *midi-in* 0)
          (mout 'note-on! 0 'E3 110)
          (mout 'pitch-bend! 0 4096)
          (mout 'cc! 0 1 96)
          (mout 'cc! 0 74 90)
          (let ((ev0 (*midi-in* 'read 300)))
            (when (pair? ev0) (handle-midi-event! ev0)))
          (audio-tick!)
          (assert-equal *kb-active-midi* 52 "Minimoog MIDI In received E3 (MIDI 52)")
          (assert (> *midi-led-ticks* 0) "Minimoog MIDI Activity LED lit on incoming MIDI")
          (assert (> (((mod-wheels 'param 'mod) 'detach) 'item) 0.70) "Minimoog MIDI CC#1 updated Mod Wheel")
          (println (format "  MIDI Loopback OK | ActiveKey=~a | ModWheel=~a | LastMsg=~a"
                           *kb-active-midi* (fmt2 (((mod-wheels 'param 'mod) 'detach) 'item)) *midi-last-msg*))
          (mout 'note-off! 0 'E3 0)
          (audio-tick!)))
      (load-preset! 0)
      (setq *demo-playing?* #t)
      (mod-ks 'start!)
      (audio-tick!)
      (audio-tick!)
      (redraw-panel! panel)
      (panel 'save! *shot-path*)
      (println (format "  Saved Minimoog Model D screenshot -> ~a" *shot-path*))
      (when *audio-out* (*audio-out* 'close!))
      (println "=== MINIMOOG MODEL D SMOKE TEST PASSED ==="))
    (begin
      (define ui-timer (Timer))
      (define frame-cnt 0)
      (ui-timer 'on-timeout
        (lambda ()
          (audio-tick!)
          (setq frame-cnt (+ frame-cnt 1))
          (when (= (modulo frame-cnt 2) 0)
            (redraw-panel! panel))))
      (ui-timer 'start! 16)
      (win 'show)
      (println "Minimoog Model D Emulator running! (Play the 44-key keyboard, toggle Demo Riff, or connect MIDI)")
      (app 'run)
      (ui-timer 'stop!)
      (when *audio-out* (*audio-out* 'close!))))
