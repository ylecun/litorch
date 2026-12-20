;; ============================================================================
;; examples/music-audio/vcs3_synthi_aks.scm — EMS VCS3 (Putney) / Synthi AKS Emulator
;; ============================================================================
;;
;; Authentic interactive graphic emulator of the legendary 1969 EMS VCS3 / 1972
;; Synthi AKS synthesizer, powered by LiTorch's differentiable Eurorack modular
;; package (`packages/modular`) and Qt 6 Canvas (`packages/gui`).
;;
;; Front-panel modules positioned to match the original EMS VCS3 / Synthi AKS:
;;   UPPER PANEL (left -> right):
;;     - Oscillators 1, 2, 3 (Frequency, Shape, Wave 1 & 2 Levels; Osc 3 LFO/Audio)
;;     - Noise Generator (Colour, Level), Input Ch 1 & 2, Ring Modulator
;;     - Filter / Oscillator (18 dB/oct Diode Ladder: Freq, Response, Level)
;;     - Twin-Spring Reverberation (Mix + VC Mix, Decay, Level)
;;     - Analog Meter + CRT Scope & Envelope Shaper (Attack/On/Decay/Off Trapezoid,
;;       Trapezoid/Signal levels, and iconic Red Manual Trigger push-button)
;;   LOWER PANEL (left -> right):
;;     - 2D X/Y Joystick Controller + Horizontal/Vertical Range knobs
;;     - Output Channel 1 (Filter Tilt, Pan, Level)
;;     - Authentic 16 x 16 EMS Pin Matrix (Rows 1..16 -> Cols A..P) with color-coded
;;       resistor pins (White 2.7k, Red 1V/Oct, Yellow 10k, Green 68k, Blue Inv)
;;     - Output Channel 2 (Filter Tilt, Pan, Level) + Pin Tray & Master controls
;;   BOTTOM LID STRIP (Synthi AKS):
;;     - Gold-on-Black Capacitive "KS" Touchplate Keyboard (mouse + QWERTY + MIDI)
;;       & Digital Step Sequencer (Play/Stop, Record, Speed, On The Run / Doctor Who)
;;
;; Usage:
;;   ./litorch examples/music-audio/vcs3_synthi_aks.scm
;;   ./litorch examples/music-audio/vcs3_synthi_aks.scm --preset 0
;;   ./litorch examples/music-audio/vcs3_synthi_aks.scm --smoke-test --screenshot /tmp/vcs3.png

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

(define *smoke?*     (arg-flag? "--smoke-test"))
(define *audio-dev*  (arg-value "--device" (if *smoke?* "null" "default")))
(define *init-pre*   (or (string->number (arg-value "--preset" "0")) 0))
(define *midi-arg*   (arg-value "--midi-in" #f))
(define *midi-ch*    (or (string->number (arg-value "--midi-ch" "0")) 0)) ;; 0 = Omni, 1..16 = Ch
(define *shot-path*  (arg-value "--screenshot" "/tmp/vcs3_synthi_aks_panel.png"))

;; ==================== Math & Helpers ====================

(define *pi* 3.141592653589793)

(define (clamp x lo hi) (max lo (min hi x)))

(define (dial->exp u lo hi)
  ;; Map panel dial u in [0, 1] exponentially across [lo, hi]
  (let ((uc (clamp u 0.0 1.0)))
    (* lo (expt (/ hi lo) uc))))

(define (exp->dial v lo hi)
  (let ((vc (clamp v lo hi)))
    (clamp (/ (log (/ vc lo)) (log (/ hi lo))) 0.0 1.0)))

(define (fmt1 x) (/ (round (* x 10.0)) 10.0))
(define (fmt2 x) (/ (round (* x 100.0)) 100.0))

;; ==================== Authentic 16 x 16 EMS Pin Matrix Definition ====================
;; Rows 0..15 = Sources (Outputs), matching the real EMS VCS3 / Synthi AKS schematic:
(define *matrix-rows*
  (vector
    (list "1  OSC 1 SIN"  'osc1  'out1)
    (list "2  OSC 1 SAW"  'osc1  'out2)
    (list "3  OSC 2 PLS"  'osc2  'out1)
    (list "4  OSC 2 TRI"  'osc2  'out2)
    (list "5  OSC 3 PLS"  'osc3  'out1)
    (list "6  OSC 3 TRI"  'osc3  'out2)
    (list "7  NOISE"      'noise 'out)
    (list "8  IN 1 / KS"  'in1   'out)
    (list "9  IN 2 / GAT" 'in2   'out)
    (list "10 FILTER"     'flt   'out)
    (list "11 TRAPEZOID"  'env   'trapezoid)
    (list "12 ENV SIG"    'env   'signal)
    (list "13 RING MOD"   'ring  'out)
    (list "14 REVERB"     'rev   'out)
    (list "15 STICK X"    'joy   'x)
    (list "16 STICK Y"    'joy   'y)))

;; Cols 0..15 = Destinations (Inputs A..P), matching the real EMS VCS3 / Synthi AKS schematic:
(define *matrix-cols*
  (vector
    (list "A" "OUT1" 'out1 'in)
    (list "B" "OUT2" 'out2 'in)
    (list "C" "O1LV" 'out1 'level)
    (list "D" "O2LV" 'out2 'level)
    (list "E" "MTR"  'mtr  'in)
    (list "F" "FLTI" 'flt  'in)
    (list "G" "FLTF" 'flt  'cutoff)
    (list "H" "ENVI" 'env  'in)
    (list "I" "ENVD" 'env  'decay)
    (list "J" "RNGA" 'ring 'x)
    (list "K" "RNGB" 'ring 'y)
    (list "L" "REVI" 'rev  'in)
    (list "M" "REVM" 'rev  'mix)
    (list "N" "O1FR" 'osc1 'v/oct)
    (list "O" "O2FR" 'osc2 'v/oct)
    (list "P" "O3FR" 'osc3 'v/oct)))

;; Authentic EMS color-coded resistor pin types:
;;   (sym label gain fill-color rim-color)
(define *pin-types*
  (vector
    (list 'none   "Empty"         0.00 "#111418" "#2a3038")
    (list 'white  "White (2.7k)"  1.00 "#f4f4ee" "#a8aba4")
    (list 'red    "Red (1V/Oct)"  1.00 "#e62e2d" "#7a1414")
    (list 'yellow "Yellow (10k)"  0.50 "#f5c724" "#9c7b0e")
    (list 'green  "Green (68k)"   0.20 "#2ec964" "#146e34")
    (list 'blue   "Blue (Inv)"   -0.50 "#2f8ef7" "#14488a")))

(define (pin-info sym)
  (let loop ((i 0))
    (if (>= i (vector-length *pin-types*))
        (vector-ref *pin-types* 0)
        (if (eq? (car (vector-ref *pin-types* i)) sym)
            (vector-ref *pin-types* i)
            (loop (+ i 1))))))

(define (pin-next-sym sym)
  (cond ((eq? sym 'none)   'white)
        ((eq? sym 'white)  'red)
        ((eq? sym 'red)    'yellow)
        ((eq? sym 'yellow) 'green)
        ((eq? sym 'green)  'blue)
        (else              'none)))

;; 16x16 pin state matrix (stores pin symbols: 'none/'white/'red/'yellow/'green/'blue)
(define *pins* (make-vector 256 'none))
(define (pin-ref r c) (vector-ref *pins* (+ (* r 16) c)))
(define (pin-set-sym! r c sym) (vector-set! *pins* (+ (* r 16) c) sym))

;; Active pin tool in Pin Tray ('cycle or specific color symbol)
(define *pin-tool* 'cycle)
(define *hover-cell* #f) ;; (r . c) or #f
(define *briefcase-mode?* #f) ;; #f = VCS3 Putney Wood, #t = Synthi AKS Black Briefcase

;; ==================== Build the Differentiable Eurorack VCS3 Rack ====================

(define *sr* 48000.0)
(define *audio-out* #f)
(define *midi-in* #f)

(when *has-music*
  (try
    (begin
      (setq *audio-out* (AudioOut *audio-dev* 48000 2 512 #t))
      (setq *sr* (exact->inexact (*audio-out* 'sample-rate)))
      (setq *midi-in* (MidiIn "EMS-VCS3" "MIDI In")))
    (catch err
      (println "Note: Audio/MIDI init fallback:" err)
      (setq *audio-out* #f))))

(define rack (Rack *sr*))
(define mod-ks    (rack 'add! 'ks    (KSSequencer 8.5 *sr*)))
(define mod-in1   (rack 'add! 'in1   (ExternalInput 1.0 *sr*)))
(define mod-in2   (rack 'add! 'in2   (ExternalInput 1.0 *sr*)))
(define mod-osc1  (rack 'add! 'osc1  (VCS3Oscillator 'osc1 -0.5 0.50 0.70 0.85 *sr*)))
(define mod-osc2  (rack 'add! 'osc2  (VCS3Oscillator 'osc2 -1.0 0.40 0.70 0.70 *sr*)))
(define mod-osc3  (rack 'add! 'osc3  (VCS3Oscillator 'osc3  0.0 0.50 0.65 0.65 *sr*)))
(define mod-noise (rack 'add! 'noise (NoiseGen 0.55 *sr* 0.50)))
(define mod-flt   (rack 'add! 'flt   (DiodeLadderFilter 900.0 0.45 0.90 1.65 *sr*)))
(define mod-ring  (rack 'add! 'ring  (RingMod 1.4 1.0)))
(define mod-env   (rack 'add! 'env   (TrapezoidEnv 0.015 0.08 0.28 2.8 0.85 0.90 *sr*)))
(define mod-rev   (rack 'add! 'rev   (SpringReverb 0.35 0.72 0.88 *sr*)))
(define mod-joy   (rack 'add! 'joy   (Joystick 0.80 0.80 *sr*)))
(define mod-mtr   (rack 'add! 'mtr   (ExternalInput 1.0 *sr*)))
(define mod-out1  (rack 'add! 'out1  (OutputChannel 0.85 -0.45 0.0 *sr*)))
(define mod-out2  (rack 'add! 'out2  (OutputChannel 0.85  0.45 0.0 *sr*)))

(define *master-vol* 0.82)
(define *ks-triggers-env?* #t)

;; Rebuild all rack cables cleanly from internal KS wiring + 16x16 EMS Pin Matrix
(define (sync-matrix-cables!)
  (rack 'clear-cables!)
  ;; Synthi AKS internal KS wiring -> Input Ch 1 (Pitch) & Input Ch 2 (Gate/Vel)
  (rack 'patch! 'ks 'v/oct 'in1 'in 1.0)
  (rack 'patch! 'ks 'gate  'in2 'in 1.0)
  (when *ks-triggers-env?*
    (rack 'patch! 'in2 'out 'env 'gate 1.0))
  ;; Apply every inserted pin in the 16 x 16 EMS matrix
  (let r-loop ((r 0))
    (when (< r 16)
      (let c-loop ((c 0))
        (when (< c 16)
          (let ((sym (pin-ref r c)))
            (when (not (eq? sym 'none))
              (let* ((info  (pin-info sym))
                     (gain  (list-ref info 2))
                     (row   (vector-ref *matrix-rows* r))
                     (col   (vector-ref *matrix-cols* c))
                     (smod  (list-ref row 1))
                     (sjack (list-ref row 2))
                     (dmod  (list-ref col 2))
                     (djack (list-ref col 3))
                     ;; Scale pitch CV sensibly: Red pin = exact 1V/Oct, others scaled for musical FM!
                     (eff-g (cond
                              ((and (memq djack '(v/oct)) (eq? sym 'red)) gain)
                              ((memq djack '(v/oct)) (* gain 0.65))
                              (else gain))))
                (rack 'patch! smod sjack dmod djack eff-g))))
          (c-loop (+ c 1))))
      (r-loop (+ r 1)))))

;; ==================== Panel Knob Registry & Declarative Geometry ====================
;; Every physical knob on the EMS VCS3 / Synthi AKS front panel is defined here
;; with its exact (x, y) center, radius, EMS cap color, label, default dial [0..1],
;; getter/setter mapping to the Eurorack modules!

(define *knobs* '()) ;; vector built below

(define (make-knob id label x y r cap-color def-u apply-fn fmt-fn)
  ;; Knob state stored in mutable vector: #(id label x y r cap-color def-u cur-u apply-fn fmt-fn)
  (vector id label x y r cap-color def-u def-u apply-fn fmt-fn))

(define (knob-id k)    (vector-ref k 0))
(define (knob-label k) (vector-ref k 1))
(define (knob-x k)     (vector-ref k 2))
(define (knob-y k)     (vector-ref k 3))
(define (knob-r k)     (vector-ref k 4))
(define (knob-cap k)   (vector-ref k 5))
(define (knob-def k)   (vector-ref k 6))
(define (knob-u k)     (vector-ref k 7))
(define (knob-apply! k u)
  (let ((uc (clamp (exact->inexact u) 0.0 1.0)))
    (vector-set! k 7 uc)
    ((vector-ref k 8) uc)))
(define (knob-fmt k) ((vector-ref k 9) (vector-ref k 7)))

;; Authentic EMS VCS3 Knob Cap Colors:
(define *cap-red*    "#d6332c")
(define *cap-yellow* "#e5b822")
(define *cap-blue*   "#2b74c7")
(define *cap-green*  "#2ea653")
(define *cap-white*  "#e9ecee")
(define *cap-black*  "#20242a")

(define (fmt-dial u) (format "~a" (fmt1 (* 10.0 u))))

(define (build-front-panel-knobs!)
  (setq *knobs*
    (vector
      ;; ---- UPPER PANEL: COLUMN 1 — OSCILLATORS 1, 2, 3 ----
      ;; Oscillator 1 (y = 22..128)
      (make-knob 'o1-freq "FREQ" 76 72 21 *cap-red* 0.45
        (lambda (u) (mod-osc1 'set-param! 'voct (+ -3.5 (* 7.0 u))))
        (lambda (u) (format "~aHz" (inexact->exact (round (voct->hz (+ -3.5 (* 7.0 u))))))))
      (make-knob 'o1-shape "SHAPE" 162 72 18 *cap-white* 0.50
        (lambda (u) (mod-osc1 'set-param! 'shape u)) fmt-dial)
      (make-knob 'o1-l1 "SINE" 244 72 18 *cap-blue* 0.65
        (lambda (u) (mod-osc1 'set-param! 'level1 (* 1.1 u))) fmt-dial)
      (make-knob 'o1-l2 "SAW" 326 72 18 *cap-blue* 0.80
        (lambda (u) (mod-osc1 'set-param! 'level2 (* 1.1 u))) fmt-dial)

      ;; Oscillator 2 (y = 134..240)
      (make-knob 'o2-freq "FREQ" 76 184 21 *cap-yellow* 0.36
        (lambda (u) (mod-osc2 'set-param! 'voct (+ -3.5 (* 7.0 u))))
        (lambda (u) (format "~aHz" (inexact->exact (round (voct->hz (+ -3.5 (* 7.0 u))))))))
      (make-knob 'o2-shape "SHAPE" 162 184 18 *cap-white* 0.42
        (lambda (u) (mod-osc2 'set-param! 'shape u)) fmt-dial)
      (make-knob 'o2-l1 "PULSE" 244 184 18 *cap-blue* 0.70
        (lambda (u) (mod-osc2 'set-param! 'level1 (* 1.1 u))) fmt-dial)
      (make-knob 'o2-l2 "TRI" 326 184 18 *cap-blue* 0.70
        (lambda (u) (mod-osc2 'set-param! 'level2 (* 1.1 u))) fmt-dial)

      ;; Oscillator 3 — LFO / Audio (y = 246..352)
      (make-knob 'o3-freq "FREQ" 76 296 21 *cap-green* 0.42
        (lambda (u) (mod-osc3 'set-param! 'voct (+ -7.0 (* 14.0 u))))
        (lambda (u)
          (let ((hz (* 4.0 (expt 2.0 (+ -7.0 (* 14.0 u))))))
            (if (< hz 10.0) (format "~aHz" (fmt2 hz)) (format "~aHz" (inexact->exact (round hz)))))))
      (make-knob 'o3-shape "SHAPE" 162 296 18 *cap-white* 0.50
        (lambda (u) (mod-osc3 'set-param! 'shape u)) fmt-dial)
      (make-knob 'o3-l1 "PULSE" 244 296 18 *cap-blue* 0.65
        (lambda (u) (mod-osc3 'set-param! 'level1 (* 1.1 u))) fmt-dial)
      (make-knob 'o3-l2 "RAMP" 326 296 18 *cap-blue* 0.70
        (lambda (u) (mod-osc3 'set-param! 'level2 (* 1.1 u))) fmt-dial)

      ;; ---- UPPER PANEL: COLUMN 2 — NOISE, INPUT CH 1 & 2, RING MOD ----
      ;; Noise Generator (y = 22..128)
      (make-knob 'noise-col "COLOUR" 472 72 18 *cap-yellow* 0.50
        (lambda (u) (mod-noise 'set-param! 'colour u)) fmt-dial)
      (make-knob 'noise-lvl "LEVEL" 586 72 18 *cap-blue* 0.55
        (lambda (u) (mod-noise 'set-param! 'gain (* 1.2 u))) fmt-dial)

      ;; Input Amplifiers Ch 1 & Ch 2 (y = 134..240)
      (make-knob 'in1-lvl "CH 1 (KS)" 472 184 18 *cap-green* 0.85
        (lambda (u) (mod-in1 'set-param! 'level (* 1.2 u))) fmt-dial)
      (make-knob 'in2-lvl "CH 2 (GT)" 586 184 18 *cap-green* 0.85
        (lambda (u) (mod-in2 'set-param! 'level (* 1.2 u))) fmt-dial)

      ;; Ring Modulator (y = 246..352)
      (make-knob 'ring-drv "DRIVE" 472 296 18 *cap-red* 0.40
        (lambda (u) (mod-ring 'set-param! 'drive (+ 0.5 (* 3.5 u)))) fmt-dial)
      (make-knob 'ring-lvl "LEVEL" 586 296 18 *cap-blue* 0.80
        (lambda (u) (mod-ring 'set-param! 'mix u)) fmt-dial)

      ;; ---- UPPER PANEL: COLUMN 3 — FILTER / OSCILLATOR & SPRING REVERB ----
      ;; Filter / Oscillator (18 dB/oct Diode Ladder, y = 26..184)
      (make-knob 'flt-freq "FREQ" 746 106 24 *cap-yellow* 0.55
        (lambda (u) (mod-flt 'set-cutoff-hz! (dial->exp u 35.0 9500.0)))
        (lambda (u) (format "~aHz" (inexact->exact (round (dial->exp u 35.0 9500.0))))))
      (make-knob 'flt-res "RESPONSE" 846 106 20 *cap-red* 0.45
        (lambda (u) (mod-flt 'set-param! 'res (* 0.99 u))) fmt-dial)
      (make-knob 'flt-lvl "LEVEL" 936 106 19 *cap-blue* 0.80
        (lambda (u) (mod-flt 'set-param! 'level (* 1.3 u))) fmt-dial)

      ;; Twin-Spring Reverberation (y = 194..346)
      (make-knob 'rev-mix "MIX" 746 276 20 *cap-yellow* 0.35
        (lambda (u) (mod-rev 'set-param! 'mix u)) fmt-dial)
      (make-knob 'rev-dec "DECAY" 846 276 19 *cap-white* 0.72
        (lambda (u) (mod-rev 'set-param! 'decay (+ 0.15 (* 0.75 u)))) fmt-dial)
      (make-knob 'rev-lvl "LEVEL" 936 276 19 *cap-blue* 0.80
        (lambda (u) (mod-rev 'set-param! 'level (* 1.3 u))) fmt-dial)

      ;; ---- UPPER PANEL: COLUMN 4 — ENVELOPE SHAPER (TRAPEZOID) ----
      ;; Row 1 of Envelope Shaper (y = 196)
      (make-knob 'env-atk "ATTACK" 1046 198 17 *cap-white* 0.15
        (lambda (u) (mod-env 'set-param! 'attack (dial->exp u 0.002 3.0))) fmt-dial)
      (make-knob 'env-on "ON" 1122 198 17 *cap-white* 0.25
        (lambda (u) (mod-env 'set-param! 'on (if (< u 0.02) 0.0 (dial->exp u 0.004 2.5)))) fmt-dial)
      (make-knob 'env-dec "DECAY" 1198 198 17 *cap-white* 0.40
        (lambda (u) (mod-env 'set-param! 'decay (dial->exp u 0.003 4.0))) fmt-dial)
      (make-knob 'env-off "OFF/MAN" 1274 198 17 *cap-yellow* 0.30
        (lambda (u) (mod-env 'set-param! 'off (* 10.0 u)))
        (lambda (u) (if (>= (* 10.0 u) 9.5) "MAN" (fmt-dial u))))

      ;; Row 2 of Envelope Shaper (y = 294) + Red Manual Trigger Button at x = 1264, y = 294!
      (make-knob 'env-trap "TRAPEZ." 1064 296 18 *cap-green* 0.80
        (lambda (u) (mod-env 'set-param! 'trap-level (- (* 2.0 u) 0.0))) fmt-dial)
      (make-knob 'env-sig "SIGNAL" 1152 296 18 *cap-blue* 0.85
        (lambda (u) (mod-env 'set-param! 'sig-level (* 1.2 u))) fmt-dial)

      ;; ---- LOWER PANEL: JOYSTICK RANGE + OUTPUT CH 1 (LEFT) ----
      (make-knob 'joy-rx "RANGE H" 78 636 19 *cap-yellow* 0.75
        (lambda (u) (mod-joy 'set-param! 'range-x (* 1.2 u))) fmt-dial)
      (make-knob 'joy-ry "RANGE V" 166 636 19 *cap-yellow* 0.75
        (lambda (u) (mod-joy 'set-param! 'range-y (* 1.2 u))) fmt-dial)

      ;; Output Ch 1 (vertical strip right next to Matrix left edge!)
      (make-knob 'out1-tone "FILTER" 268 440 19 *cap-white* 0.50
        (lambda (u) (mod-out1 'set-param! 'tone (- (* 2.0 u) 1.0))) fmt-dial)
      (make-knob 'out1-pan "PAN" 268 542 19 *cap-yellow* 0.25
        (lambda (u) (mod-out1 'set-param! 'pan (- (* 2.0 u) 1.0))) fmt-dial)
      (make-knob 'out1-lvl "LEVEL" 268 644 21 *cap-blue* 0.80
        (lambda (u) (mod-out1 'set-param! 'level (* 1.2 u))) fmt-dial)

      ;; ---- LOWER PANEL: OUTPUT CH 2 (RIGHT) + MASTER ----
      (make-knob 'out2-tone "FILTER" 1018 440 19 *cap-white* 0.50
        (lambda (u) (mod-out2 'set-param! 'tone (- (* 2.0 u) 1.0))) fmt-dial)
      (make-knob 'out2-pan "PAN" 1018 542 19 *cap-yellow* 0.75
        (lambda (u) (mod-out2 'set-param! 'pan (- (* 2.0 u) 1.0))) fmt-dial)
      (make-knob 'out2-lvl "LEVEL" 1018 644 21 *cap-blue* 0.80
        (lambda (u) (mod-out2 'set-param! 'level (* 1.2 u))) fmt-dial)

      ;; Master Level & KS Sequencer Speed
      (make-knob 'master-vol "MASTER" 1140 644 21 *cap-red* 0.82
        (lambda (u) (setq *master-vol* u)) fmt-dial)
      (make-knob 'ks-rate "KS SPEED" 1244 644 19 *cap-green* 0.48
        (lambda (u) (mod-ks 'set-param! 'rate (dial->exp u 1.2 18.0)))
        (lambda (u) (format "~aHz" (fmt1 (dial->exp u 1.2 18.0))))))))

(build-front-panel-knobs!)

(define (find-knob id)
  (let loop ((i 0))
    (cond ((>= i (vector-length *knobs*)) #f)
          ((eq? (knob-id (vector-ref *knobs* i)) id) (vector-ref *knobs* i))
          (else (loop (+ i 1))))))

(define (set-knob! id u)
  (let ((k (find-knob id)))
    (when k (knob-apply! k u))))

;; Initialize all modules to knob defaults
(let loop ((i 0))
  (when (< i (vector-length *knobs*))
    (let ((k (vector-ref *knobs* i)))
      (knob-apply! k (knob-def k)))
    (loop (+ i 1))))

;; ==================== Iconic EMS VCS3 / Synthi AKS Presets ====================
;; Each preset: (name ks-run? ks-pattern joy-xy knob-alist pin-list)
;; Pin entries: (row col pin-sym)

(define *presets*
  (vector
    ;; 0: Pink Floyd — On The Run (Synthi AKS)
    (list "1. Pink Floyd — On The Run (AKS)" #t '(52 55 57 55 62 60 62 64) '(0.15 0.20)
          '((o1-freq 0.50) (o1-shape 0.50) (o1-l1 0.35) (o1-l2 0.85)
            (o2-freq 0.36) (o2-shape 0.35) (o2-l1 0.72) (o2-l2 0.45)
            (o3-freq 0.38) (o3-shape 0.50) (o3-l1 0.35) (o3-l2 0.75)
            (noise-col 0.65) (noise-lvl 0.45) (in1-lvl 0.83) (in2-lvl 0.85)
            (flt-freq 0.46) (flt-res 0.76) (flt-lvl 0.88)
            (rev-mix 0.34) (rev-dec 0.74) (rev-lvl 0.85)
            (env-atk 0.04) (env-on 0.10) (env-dec 0.24) (env-off 0.98) (env-trap 0.78) (env-sig 0.92)
            (joy-rx 0.75) (joy-ry 0.75)
            (out1-tone 0.50) (out1-pan 0.22) (out1-lvl 0.82)
            (out2-tone 0.55) (out2-pan 0.78) (out2-lvl 0.82)
            (ks-rate 0.58))
          '((7  13 red)     ;; IN1 (KS Pitch) -> Osc 1 Freq (1V/Oct)
            (7  14 red)     ;; IN1 (KS Pitch) -> Osc 2 Freq (1V/Oct)
            (1  5  white)   ;; Osc 1 Saw      -> Filter In
            (2  5  yellow)  ;; Osc 2 Pulse    -> Filter In
            (6  5  green)   ;; Noise          -> Filter In (hi-hat/air hiss!)
            (10 6  yellow)  ;; Trapezoid      -> Filter Freq
            (5  6  green)   ;; Osc 3 Ramp     -> Filter Freq (slow sweep)
            (14 6  yellow)  ;; Stick X        -> Filter Freq
            (15 12 yellow)  ;; Stick Y        -> Reverb Mix
            (9  7  white)   ;; Filter Out     -> Env Shaper In
            (11 0  white)   ;; Env Signal     -> Output Ch 1
            (11 11 white)   ;; Env Signal     -> Reverb In
            (13 1  white)   ;; Reverb Out     -> Output Ch 2
            (11 4  white))) ;; Env Signal     -> Meter / Scope

    ;; 1: Classic Putney Sci-Fi / BBC Radiophonic Workshop
    (list "2. Putney Sci-Fi / Doctor Who" #t '(48 55 51 58 60 55 51 48) '(-0.10 0.30)
          '((o1-freq 0.48) (o1-shape 0.65) (o1-l1 0.85) (o1-l2 0.30)
            (o2-freq 0.58) (o2-shape 0.50) (o2-l1 0.50) (o2-l2 0.70)
            (o3-freq 0.54) (o3-shape 0.50) (o3-l1 0.50) (o3-l2 0.85)
            (flt-freq 0.52) (flt-res 0.93) (flt-lvl 0.88)
            (rev-mix 0.55) (rev-dec 0.84) (rev-lvl 0.90)
            (env-atk 0.12) (env-on 0.18) (env-dec 0.38) (env-off 0.42) (env-trap 0.80) (env-sig 0.85)
            (joy-rx 0.85) (joy-ry 0.85)
            (out1-pan 0.25) (out1-lvl 0.80) (out2-pan 0.75) (out2-lvl 0.80)
            (ks-rate 0.36))
          '((7  13 red)     ;; KS Pitch       -> Osc 1 Freq
            (0  5  yellow)  ;; Osc 1 Sine     -> Filter In
            (5  6  yellow)  ;; Osc 3 Ramp     -> Filter Freq (warbling laser!)
            (14 6  white)   ;; Stick X        -> Filter Freq
            (15 15 yellow)  ;; Stick Y        -> Osc 3 Freq (vibrato rate!)
            (9  7  white)   ;; Self-osc Flt   -> Env In
            (11 11 white)   ;; Env Sig        -> Reverb In
            (11 0  yellow)  ;; Env Sig        -> Out 1
            (13 0  yellow)  ;; Reverb         -> Out 1
            (13 1  white)   ;; Reverb         -> Out 2
            (9  4  white))) ;; Filter Out     -> Meter / Scope

    ;; 2: Ring-Modulated Dalek / Metallic Bell
    (list "3. Ring-Mod Bell & Dalek" #f '(60 64 67 72) '(0.25 -0.20)
          '((o1-freq 0.44) (o1-shape 0.50) (o1-l1 0.90) (o1-l2 0.20)
            (o2-freq 0.57) (o2-shape 0.50) (o2-l1 0.20) (o2-l2 0.90)
            (o3-freq 0.45) (o3-shape 0.50) (o3-l1 0.50) (o3-l2 0.75)
            (ring-drv 0.65) (ring-lvl 0.95)
            (flt-freq 0.66) (flt-res 0.48) (flt-lvl 0.85)
            (rev-mix 0.48) (rev-dec 0.80) (rev-lvl 0.88)
            (env-atk 0.02) (env-on 0.06) (env-dec 0.48) (env-off 0.36) (env-trap 0.85) (env-sig 0.92)
            (out1-pan 0.25) (out1-lvl 0.82) (out2-pan 0.75) (out2-lvl 0.82))
          '((0  9  white)   ;; Osc 1 Sine     -> Ring Mod A
            (3  10 white)   ;; Osc 2 Tri      -> Ring Mod B
            (12 5  white)   ;; Ring Mod Out   -> Filter In
            (10 6  yellow)  ;; Trapezoid      -> Filter Freq
            (14 14 white)   ;; Stick X        -> Osc 2 Freq (metallic clang!)
            (15 6  yellow)  ;; Stick Y        -> Filter Freq
            (9  7  white)   ;; Filter Out     -> Env In
            (11 0  white)   ;; Env Signal     -> Out 1
            (11 11 white)   ;; Env Signal     -> Reverb In
            (13 1  white)   ;; Reverb         -> Out 2
            (12 4  white))) ;; Ring Mod       -> Meter / Scope

    ;; 3: Cyclic Trapezoid Space Pulse
    (list "4. Cyclic Trapezoid Pulse" #f '(48 55 60 67) '(0.0 0.0)
          '((o1-freq 0.38) (o1-shape 0.55) (o1-l1 0.60) (o1-l2 0.85)
            (o2-freq 0.382) (o2-shape 0.28) (o2-l1 0.80) (o2-l2 0.50)
            (o3-freq 0.32) (o3-shape 0.50) (o3-l1 0.40) (o3-l2 0.80)
            (flt-freq 0.38) (flt-res 0.78) (flt-lvl 0.90)
            (rev-mix 0.42) (rev-dec 0.76) (rev-lvl 0.85)
            (env-atk 0.06) (env-on 0.14) (env-dec 0.34) (env-off 0.28) (env-trap 0.90) (env-sig 0.92)
            (out1-pan 0.30) (out1-lvl 0.84) (out2-pan 0.70) (out2-lvl 0.84))
          '((1  5  white)   ;; Osc 1 Saw      -> Filter In
            (2  5  yellow)  ;; Osc 2 Pulse    -> Filter In
            (5  13 green)   ;; Osc 3 Ramp     -> Osc 1 Freq (vibrato)
            (10 6  white)   ;; Trapezoid      -> Filter Freq
            (14 6  yellow)  ;; Stick X        -> Filter Freq
            (15 8  yellow)  ;; Stick Y        -> Env Decay CV!
            (9  7  white)   ;; Filter Out     -> Env In
            (11 0  white)   ;; Env Signal     -> Out 1
            (11 11 white)   ;; Env Signal     -> Reverb In
            (13 1  white)   ;; Reverb Out     -> Out 2
            (10 4  white))) ;; Trapezoid      -> Meter / Scope

    ;; 4: Deep Putney Ambient Drone
    (list "5. Deep Putney Space Drone" #f '(48) '(0.10 0.25)
          '((o1-freq 0.34) (o1-shape 0.65) (o1-l1 0.75) (o1-l2 0.70)
            (o2-freq 0.424) (o2-shape 0.35) (o2-l1 0.55) (o2-l2 0.75)
            (o3-freq 0.22) (o3-shape 0.50) (o3-l1 0.40) (o3-l2 0.85)
            (noise-col 0.25) (noise-lvl 0.30)
            (flt-freq 0.44) (flt-res 0.64) (flt-lvl 0.85)
            (rev-mix 0.68) (rev-dec 0.88) (rev-lvl 0.92)
            (env-atk 0.50) (env-on 0.60) (env-dec 0.65) (env-off 0.50) (env-trap 0.65) (env-sig 0.80)
            (out1-tone 0.42) (out1-pan 0.15) (out1-lvl 0.80)
            (out2-tone 0.58) (out2-pan 0.85) (out2-lvl 0.80))
          '((0  5  yellow)  ;; Osc 1 Sine     -> Filter In
            (1  5  yellow)  ;; Osc 1 Saw      -> Filter In
            (3  5  yellow)  ;; Osc 2 Tri      -> Filter In
            (6  5  green)   ;; Dark Noise     -> Filter In
            (5  6  yellow)  ;; Slow Osc 3     -> Filter Freq
            (14 6  yellow)  ;; Stick X        -> Filter Freq
            (15 12 yellow)  ;; Stick Y        -> Reverb Mix
            (9  0  yellow)  ;; Filter         -> Out 1
            (9  11 white)   ;; Filter         -> Reverb In
            (13 1  white)   ;; Reverb         -> Out 2
            (13 0  green)   ;; Reverb         -> Out 1
            (9  4  white))) ;; Filter         -> Meter / Scope

    ;; 5: Noise Storm / Ocean & Cosmic Wind
    (list "6. Cosmic Wind & Surf" #f '(60) '(0.0 0.0)
          '((o3-freq 0.18) (o3-shape 0.50) (o3-l1 0.30) (o3-l2 0.90)
            (noise-col 0.42) (noise-lvl 0.95)
            (flt-freq 0.42) (flt-res 0.88) (flt-lvl 0.92)
            (rev-mix 0.72) (rev-dec 0.86) (rev-lvl 0.95)
            (out1-pan 0.20) (out1-lvl 0.84) (out2-pan 0.80) (out2-lvl 0.84))
          '((6  5  white)   ;; Noise          -> Filter In
            (5  6  white)   ;; Slow Osc 3     -> Filter Freq (ocean wave!)
            (14 6  white)   ;; Stick X        -> Filter Freq
            (15 12 white)   ;; Stick Y        -> Reverb Mix
            (9  0  yellow)  ;; Filter         -> Out 1
            (9  11 white)   ;; Filter         -> Reverb In
            (13 1  white)   ;; Reverb         -> Out 2
            (13 0  yellow)  ;; Reverb         -> Out 1
            (9  4  white))) ;; Filter         -> Meter / Scope

    ;; 6: Playable KS Touchplate & MIDI Lead
    (list "7. Playable KS / MIDI Lead" #f '(60 63 65 67 70 72) '(0.0 0.0)
          '((o1-freq 0.50) (o1-shape 0.50) (o1-l1 0.55) (o1-l2 0.85)
            (o2-freq 0.503) (o2-shape 0.38) (o2-l1 0.75) (o2-l2 0.45)
            (o3-freq 0.52) (o3-shape 0.50) (o3-l1 0.30) (o3-l2 0.40)
            (flt-freq 0.48) (flt-res 0.62) (flt-lvl 0.88)
            (rev-mix 0.32) (rev-dec 0.68) (rev-lvl 0.85)
            (env-atk 0.04) (env-on 0.08) (env-dec 0.32) (env-off 1.00) (env-trap 0.85) (env-sig 0.95)
            (out1-pan 0.35) (out1-lvl 0.84) (out2-pan 0.65) (out2-lvl 0.84))
          '((7  13 red)     ;; IN1 (KS Pitch) -> Osc 1 Freq (1V/Oct)
            (7  14 red)     ;; IN1 (KS Pitch) -> Osc 2 Freq (1V/Oct)
            (1  5  white)   ;; Osc 1 Saw      -> Filter In
            (2  5  yellow)  ;; Osc 2 Pulse    -> Filter In
            (5  13 green)   ;; Osc 3          -> Osc 1 Vibrato
            (10 6  yellow)  ;; Trapezoid      -> Filter Freq
            (14 6  yellow)  ;; Stick X        -> Filter Freq
            (9  7  white)   ;; Filter         -> Env In
            (11 0  white)   ;; Env Sig        -> Out 1
            (11 11 white)   ;; Env Sig        -> Reverb In
            (13 1  white)   ;; Reverb         -> Out 2
            (11 4  white))) ;; Env Sig        -> Meter / Scope

    ;; 7: Self-Generating Cross-Mod Chaos Matrix
    (list "8. Chaos Feedback Matrix" #f '(60) '(0.15 -0.15)
          '((o1-freq 0.42) (o1-shape 0.60) (o1-l1 0.75) (o1-l2 0.75)
            (o2-freq 0.55) (o2-shape 0.30) (o2-l1 0.70) (o2-l2 0.80)
            (o3-freq 0.48) (o3-shape 0.50) (o3-l1 0.80) (o3-l2 0.80)
            (ring-drv 0.70) (ring-lvl 0.85)
            (flt-freq 0.50) (flt-res 0.84) (flt-lvl 0.85)
            (rev-mix 0.52) (rev-dec 0.82) (rev-lvl 0.88)
            (env-atk 0.08) (env-on 0.12) (env-dec 0.30) (env-off 0.25) (env-trap 0.85) (env-sig 0.88)
            (out1-pan 0.20) (out1-lvl 0.78) (out2-pan 0.80) (out2-lvl 0.78))
          '((0  14 yellow)  ;; Osc 1 Sine     -> Osc 2 Freq (FM)
            (3  13 blue)    ;; Osc 2 Tri      -> Osc 1 Freq (Inverted cross-FM!)
            (4  15 green)   ;; Osc 3 Pulse    -> Osc 3 Freq (Self-FM!)
            (1  9  white)   ;; Osc 1 Saw      -> Ring A
            (5  10 white)   ;; Osc 3 Ramp     -> Ring B
            (12 5  white)   ;; Ring Mod       -> Filter In
            (10 6  white)   ;; Trapezoid      -> Filter Freq
            (14 13 yellow)  ;; Stick X        -> Osc 1 Freq
            (15 6  yellow)  ;; Stick Y        -> Filter Freq
            (9  7  white)   ;; Filter         -> Env In
            (11 0  white)   ;; Env Sig        -> Out 1
            (11 11 white)   ;; Env Sig        -> Reverb In
            (13 1  white)   ;; Reverb         -> Out 2
            (12 4  white)))))

(define *cur-preset-idx* 0)

(define (load-preset! idx)
  (let* ((pi  (modulo idx (vector-length *presets*)))
         (pre (vector-ref *presets* pi))
         (ks? (list-ref pre 1))
         (pat (list-ref pre 2))
         (jxy (list-ref pre 3))
         (kbs (list-ref pre 4))
         (pns (list-ref pre 5)))
    (setq *cur-preset-idx* pi)
    ;; Reset pins
    (let loop ((i 0)) (when (< i 256) (vector-set! *pins* i 'none) (loop (+ i 1))))
    ;; Apply knobs
    (for-each (lambda (kv) (set-knob! (car kv) (cadr kv))) kbs)
    ;; Apply joystick
    (mod-joy 'set-xy! (car jxy) (cadr jxy))
    ;; Apply pins
    (for-each (lambda (p) (pin-set-sym! (car p) (cadr p) (caddr p))) pns)
    ;; Apply KS sequencer
    (mod-ks 'set-pattern! pat)
    (if ks? (mod-ks 'start!) (mod-ks 'stop!))
    (sync-matrix-cables!)))

(define (randomize-scifi-patch!)
  ;; Generate an instant BBC Radiophonic Workshop experimental patch!
  (let loop ((i 0)) (when (< i 256) (vector-set! *pins* i 'none) (loop (+ i 1))))
  (let ((r01 (lambda () ((tensor-rand '(1)) 'item))))
    (set-knob! 'o1-freq (+ 0.25 (* 0.50 (r01))))
    (set-knob! 'o2-freq (+ 0.25 (* 0.55 (r01))))
    (set-knob! 'o3-freq (+ 0.20 (* 0.50 (r01))))
    (set-knob! 'flt-freq (+ 0.30 (* 0.45 (r01))))
    (set-knob! 'flt-res (+ 0.55 (* 0.40 (r01))))
    (set-knob! 'rev-mix (+ 0.30 (* 0.45 (r01))))
    (set-knob! 'env-atk (+ 0.02 (* 0.25 (r01))))
    (set-knob! 'env-dec (+ 0.15 (* 0.45 (r01))))
    (set-knob! 'env-off (+ 0.15 (* 0.35 (r01))))
    ;; Guaranteed audible routing + randomized weird modulations
    (pin-set-sym! 1 5 'white)
    (pin-set-sym! 3 9 'white)
    (pin-set-sym! 0 10 'white)
    (pin-set-sym! 12 5 'yellow)
    (pin-set-sym! 9 7 'white)
    (pin-set-sym! 11 0 'white)
    (pin-set-sym! 11 11 'white)
    (pin-set-sym! 13 1 'white)
    (pin-set-sym! 9 4 'white)
    (pin-set-sym! 14 6 'yellow)
    (pin-set-sym! 15 14 'yellow)
    (let ((mod-rows '(0 3 4 5 6 10 12))
          (mod-cols '(6 8 12 13 14 15))
          (cols     '(yellow green blue)))
      (let mloop ((k 0))
        (when (< k 5)
          (let ((rr (list-ref mod-rows (inexact->exact (floor (* (r01) (length mod-rows))))))
                (cc (list-ref mod-cols (inexact->exact (floor (* (r01) (length mod-cols))))))
                (pc (list-ref cols     (inexact->exact (floor (* (r01) (length cols)))))))
            (pin-set-sym! rr cc pc))
          (mloop (+ k 1)))))
    (sync-matrix-cables!)))

;; ==================== Live Audio Buffer, MIDI Engine & Telemetry ====================

(define *scope-buf* (make-vector 160 0.0))
(define *meter-val* 0.0)
(define *vu-left*   0.0)
(define *vu-right*  0.0)
(define *env-led*   0.0)
(define *audio-running?* #t)

;; MIDI Connection & Monophonic Legato Note-Stack State
(define *midi-connected*  '())
(define *midi-port-list*  '())
(define *midi-held-notes* '())
(define *midi-sustain?*   #f)
(define *midi-led-ticks*  0)
(define *midi-last-msg*   "")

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
        (cnt  0))
    (for-each
      (lambda (p)
        (when (midi-connect-source! (car p) (cadr p))
          (setq cnt (+ cnt 1))))
      srcs)
    cnt))

(define (midi-auto-connect-startup!)
  (when (and *has-music* *midi-in*)
    (let ((addr (*midi-in* 'address)))
      (println (format "  MIDI In port ready: EMS-VCS3:MIDI In (~a:~a)" (car addr) (cadr addr))))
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
  ;; Stop looping KS sequence when live MIDI notes arrive so you can play immediately!
  (when (mod-ks 'running?) (mod-ks 'stop!))
  (setq *midi-held-notes* (cons note (midi-remove-note note *midi-held-notes*))
        *ks-active-midi*  note
        *midi-last-msg*   (format "~a" (midi->note note)))
  (mod-ks 'key-on! note vel01))

(define (midi-note-off! note)
  (setq *midi-held-notes* (midi-remove-note note *midi-held-notes*))
  (cond
    ((pair? *midi-held-notes*)
     (let ((prev (car *midi-held-notes*)))
       (setq *ks-active-midi* prev)
       (mod-ks 'key-on! prev 0.90)))
    (*midi-sustain?* #f)
    (else
     (setq *ks-active-midi* #f)
     (mod-ks 'key-off!))))

(define (midi-all-notes-off!)
  (setq *midi-held-notes* '()
        *midi-sustain?*   #f
        *ks-active-midi*  #f)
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
           ;; +/-2 semitone pitch bend on KS 1V/Oct Pitch CV!
           (let ((pb (/ (exact->inexact (caddr ev)) 8192.0)))
             (mod-ks 'set-param! 'transpose (* pb (/ 2.0 12.0)))
             (setq *midi-last-msg* (format "PB ~a" (fmt2 pb)))))
          ((eq? tag 'cc)
           (let* ((cc  (caddr ev))
                  (val (cadddr ev))
                  (u   (/ (exact->inexact val) 127.0))
                  (bi  (- (* 2.0 u) 1.0)))
             (setq *midi-last-msg* (format "CC~a=~a" cc val))
             (cond
               ((= cc 1)   (mod-joy 'set-param! 'x bi))                ;; Mod Wheel -> Joystick X
               ((or (= cc 2) (= cc 11)) (mod-joy 'set-param! 'y bi))   ;; Breath/Expr -> Joystick Y
               ((= cc 74)  (set-knob! 'flt-freq u))                    ;; Filter Frequency
               ((= cc 71)  (set-knob! 'flt-res u))                     ;; Filter Response
               ((= cc 91)  (set-knob! 'rev-mix u))                     ;; Spring Reverb Mix
               ((= cc 7)   (set-knob! 'master-vol u))                  ;; Master Volume
               ((= cc 64)                                              ;; Sustain / Hold Gate
                (setq *midi-sustain?* (>= val 64))
                (when (and (not *midi-sustain?*) (null? *midi-held-notes*))
                  (setq *ks-active-midi* #f)
                  (mod-ks 'key-off!)))
               ((or (= cc 120) (= cc 123)) (midi-all-notes-off!))))))))))

(define (audio-tick!)
  ;; Poll ALSA/PipeWire MIDI input -> KS Pitch/Gate, Joystick, Filter, Reverb!
  (when (> *midi-led-ticks* 0)
    (setq *midi-led-ticks* (- *midi-led-ticks* 1)))
  (when *midi-in*
    (for-each handle-midi-event! (*midi-in* 'poll)))

  ;; Stream stereo blocks to async AudioOut ring buffer (keep ~1536..2048 frames queued)
  (when *audio-running?*
    (let ((target-q (if *audio-out* 2048 512))
          (blk 512))
      (let loop ((iters 0))
        (let ((queued (if *audio-out* (*audio-out* 'queued-frames) (* iters blk))))
          (when (and (< queued target-q) (< iters 4))
            (no-grad
              (let* ((res   (rack 'render blk))
                     (o1    (cdr (assq 'out1 res)))
                     (o2    (cdr (assq 'out2 res)))
                     (mtr-o (cdr (assq 'mtr  res)))
                     (env-o (cdr (assq 'env  res)))
                     (L     (tensor-clamp (* *master-vol* (+ (cdr (assq 'left o1))  (cdr (assq 'left o2))))  -0.98 0.98))
                     (R     (tensor-clamp (* *master-vol* (+ (cdr (assq 'right o1)) (cdr (assq 'right o2)))) -0.98 0.98))
                     (st    (tensor-stack (list L R) 0))
                     (m-sig (cdr (assq 'out mtr-o)))
                     (t-sig (cdr (assq 'trapezoid env-o)))
                     ;; Choose Meter signal if Col E is patched, else stereo mix!
                     (m-rms (sqrt (+ (((* m-sig m-sig) 'mean) 'item) 1e-9)))
                     (disp  (if (> m-rms 0.002) m-sig (* 0.5 (+ L R)))))
                (when *audio-out* (*audio-out* 'push! st))
                ;; Update analog VU meter + scope trace on last block
                (let* ((l-pk  (((L 'abs) 'max) 'item))
                       (r-pk  (((R 'abs) 'max) 'item))
                       (d-val ((disp 'select 0 0) 'item))
                       (e-val (((t-sig 'abs) 'max) 'item)))
                  (setq *vu-left*  (+ (* 0.65 *vu-left*)  (* 0.35 l-pk))
                        *vu-right* (+ (* 0.65 *vu-right*) (* 0.35 r-pk))
                        *meter-val* (+ (* 0.72 *meter-val*) (* 0.28 (clamp d-val -1.0 1.0)))
                        *env-led*  (clamp e-val 0.0 1.0))
                  (let ((pts ((disp 'slice 0 0 160) '->list)))
                    (let sloop ((i 0) (xs pts))
                      (when (and (< i 160) (pair? xs))
                        (vector-set! *scope-buf* i (car xs))
                        (sloop (+ i 1) (cdr xs))))))))
            (loop (+ iters 1))))))))

;; ==================== Front-Panel Layout Coordinates ====================

(define *W* 1340)
(define *H* 844)

;; Matrix geometry (Lower Center)
(define *MX-X0*   432) ;; Left edge of 16x16 holes (leaves 104px for row labels)
(define *MX-Y0*   426) ;; Top edge of 16x16 holes (leaves 48px for col labels)
(define *MX-CELL* 32)  ;; 16 * 32 = 512 px wide -> x = 432..944? Let's use 17.5px?
;; Wait: 16 * 31 = 496 px -> x = 442..938, y = 426..702 => 16 * 17 = 272 px!
;; Rectangular cells (31 wide x 17.2 tall) fit 16x16 comfortably with super legible labels!
;; Even better: square 20x20 holes? 16 * 17.5 = 280 px tall, 16 * 27 = 432 px wide!
;; Let's make holes clean 22x17.5 or 19x19 square! Wait: Lower panel height is 346px (y=366..712).
;; With 42px for column headers at top, remaining height = 304px -> 304 / 16 = 19px!
;; Let's make EVERY matrix cell a crisp 20px x 18.5px (or 24 x 18.5) — 16 * 24 = 384px wide, 16 * 18 = 288px tall!
(define *MAT-X*  448)
(define *MAT-Y*  418)
(define *MAT-CW* 31)   ;; 16 * 31 = 496px -> 448..944
(define *MAT-CH* 18)   ;; 16 * 18 = 288px -> 418..706

;; Joystick box (Lower Left)
(define *JOY-X* 42)
(define *JOY-Y* 394)
(define *JOY-S* 164)

;; Red Trigger Push-Button (Envelope Shaper bottom-right)
(define *TRIG-CX* 1252)
(define *TRIG-CY* 296)
(define *TRIG-R*  21)
(define *trig-held?* #f)

;; KS Touchplate Keyboard Geometry (Bottom Lid Strip, y = 724..836)
(define *KS-START-MIDI* 48) ;; C3
(define *KS-NUM-WHITE*  17) ;; C3 .. E5 (2.5 octaves!)
(define *KS-X0*         356)
(define *KS-Y0*         734)
(define *KS-KW*         56) ;; 17 * 56 = 952px -> 356..1308
(define *KS-KH*         94)
(define *ks-active-midi* #f)

(define *white-semis* '#(0 2 4 5 7 9 11))
(define (white-idx->midi idx)
  (+ *KS-START-MIDI* (* 12 (quotient idx 7)) (vector-ref *white-semis* (modulo idx 7))))
(define (has-black-after? idx)
  (let ((m (modulo idx 7)))
    (and (< idx (- *KS-NUM-WHITE* 1))
         (or (= m 0) (= m 1) (= m 3) (= m 4) (= m 5)))))

;; ==================== Drawing Primitives for Authentic EMS Front Panel ====================

(define (draw-section-box c x y w h title)
  (let ((panel-bg (if *briefcase-mode?* "#23272e" "#d4d8de"))
        (border   (if *briefcase-mode?* "#48505e" "#252930"))
        (hdr-bg   (if *briefcase-mode?* "#181b20" "#252930"))
        (hdr-fg   "#eef2f6"))
    (c 'draw-rect x y w h panel-bg border 1.6)
    (c 'draw-rect x y w 19 hdr-bg border 1.0)
    (c 'draw-text (+ x 8) (+ y 14) title hdr-fg 9)))

(define (draw-ems-knob c k selected?)
  (let* ((cx   (knob-x k))
         (cy   (knob-y k))
         (r    (knob-r k))
         (u    (knob-u k))
         (cap  (knob-cap k))
         (lbl  (knob-label k))
         (val  (knob-fmt k))
         (txt-c (if *briefcase-mode?* "#dce2ea" "#181c22"))
         (sub-c (if *briefcase-mode?* "#98a4b4" "#38404c"))
         ;; Dial sweeps 270 deg: -225 deg (bottom-left) to +45 deg (bottom-right)
         (ang  (+ (* 0.75 *pi*) (* u 1.5 *pi*))))
    ;; Radial tick marks 0..10 around skirt (classic EMS Vernier scale!)
    (let loop ((i 0))
      (when (<= i 10)
        (let* ((a  (+ (* 0.75 *pi*) (* (/ i 10.0) 1.5 *pi*)))
               (r1 (+ r 3))
               (r2 (+ r (if (= (modulo i 5) 0) 8 5.5)))
               (x1 (+ cx (* r1 (cos a))))
               (y1 (+ cy (* r1 (sin a))))
               (x2 (+ cx (* r2 (cos a))))
               (y2 (+ cy (* r2 (sin a)))))
          (c 'draw-line x1 y1 x2 y2 sub-c (if (= (modulo i 5) 0) 1.6 1.0)))
        (loop (+ i 1))))
    ;; Outer drop shadow & brushed aluminum skirt
    (c 'draw-circle (+ cx 1.5) (+ cy 2.0) (+ r 1.0) "#00000044" #f 0.0)
    (c 'draw-circle cx cy r "#1e2228" (if selected? "#ffbf36" "#646c78") (if selected? 2.2 1.4))
    ;; Inner EMS collet fluted body + signature color cap
    (c 'draw-circle cx cy (* r 0.72) cap "#14161a" 1.2)
    ;; Crisp white pointer line from center to outer skirt
    (let ((px (+ cx (* (- r 2) (cos ang))))
          (py (+ cy (* (- r 2) (sin ang))))
          (ix (+ cx (* (* r 0.25) (cos ang))))
          (iy (+ cy (* (* r 0.25) (sin ang)))))
      (c 'draw-line ix iy px py "#ffffff" 2.4))
    ;; Label below & value readout
    (c 'draw-text (- cx (* (string-length lbl) 3.1)) (+ cy r 16) lbl txt-c 8)
    (c 'draw-text (- cx (* (string-length val) 2.7)) (+ cy r 27) val sub-c 7.5)))

(define (draw-analog-meter-and-scope c x y w h)
  (draw-section-box c x y w h "METER / CRT SCOPE")
  ;; Left half: Vintage EMS Ivory Moving-Coil Voltmeter
  (let* ((mx (+ x 8)) (my (+ y 24)) (mw 136) (mh (- h 32))
         (cx (+ mx (/ mw 2.0))) (cy (+ my mh -10))
         (nr (- mh 24))
         (ang (+ (* -0.5 *pi*) (* *meter-val* 0.34 *pi*))))
    (c 'draw-rect mx my mw mh "#f4efe0" "#2a2d34" 1.8)
    ;; Meter scale arc ticks (-3 .. 0 .. +3 V)
    (let loop ((i -5))
      (when (<= i 5)
        (let* ((a (+ (* -0.5 *pi*) (* (/ i 5.0) 0.36 *pi*)))
               (x1 (+ cx (* (- nr 8) (cos a)))) (y1 (+ cy (* (- nr 8) (sin a))))
               (x2 (+ cx (* nr (cos a))))       (y2 (+ cy (* nr (sin a)))))
          (c 'draw-line x1 y1 x2 y2 (if (>= i 3) "#c92a2a" "#22252a") (if (= i 0) 2.0 1.2)))
        (loop (+ i 1))))
    (c 'draw-text (+ mx 12) (+ my 14) "-3" "#22252a" 7)
    (c 'draw-text (- cx 4)  (+ my 13) "0"  "#22252a" 7.5)
    (c 'draw-text (+ mx mw -22) (+ my 14) "+3" "#c92a2a" 7)
    (c 'draw-text (- cx 16) (+ my mh -18) "VOLTS" "#484c52" 7)
    ;; Moving coil needle
    (c 'draw-line cx cy (+ cx (* (- nr 2) (cos ang))) (+ cy (* (- nr 2) (sin ang))) "#d62828" 1.8)
    (c 'draw-circle cx cy 4.5 "#1e2024" "#555" 1.0))

  ;; Right half: Mini Phosphor-Green CRT Oscilloscope
  (let* ((sx (+ x 152)) (sy (+ y 24)) (sw (- w 160)) (sh (- h 32))
         (mid (+ sy (/ sh 2.0))))
    (c 'draw-rect sx sy sw sh "#08140d" "#2a3430" 1.8)
    (c 'draw-line sx mid (+ sx sw) mid "#153824" 1.0)
    (c 'draw-line (+ sx (/ sw 2.0)) sy (+ sx (/ sw 2.0)) (+ sy sh) "#153824" 1.0)
    (let ((pts (let loop ((i 0) (acc '()))
                 (if (>= i 160)
                     (reverse acc)
                     (let* ((px (+ sx (* (/ i 159.0) sw)))
                            (v  (clamp (vector-ref *scope-buf* i) -1.0 1.0))
                            (py (- mid (* v (- (/ sh 2.0) 6)))))
                       (loop (+ i 1) (cons (list px py) acc)))))))
      (c 'draw-polyline pts "#3ef57c" 1.8))))

(define (draw-joystick c)
  (let* ((x *JOY-X*) (y *JOY-Y*) (s *JOY-S*)
         (cx (+ x (/ s 2.0))) (cy (+ y (/ s 2.0)))
         (jx (((mod-joy 'param 'x) 'detach) 'item))
         (jy (((mod-joy 'param 'y) 'detach) 'item))
         (sx (+ cx (* jx (- (/ s 2.0) 14))))
         (sy (- cy (* jy (- (/ s 2.0) 14)))))
    ;; Bezel & coordinate grid
    (c 'draw-rect x y s s "#15191f" "#545d69" 2.0)
    (c 'draw-line x cy (+ x s) cy "#2a3340" 1.2)
    (c 'draw-line cx y cx (+ y s) "#2a3340" 1.2)
    (c 'draw-circle cx cy (* s 0.30) #f "#242c37" 1.0)
    (c 'draw-text (+ x 6) (+ y 13) (format "X:~a Y:~a" (fmt2 jx) (fmt2 jy)) "#8fa0b5" 7.5)
    ;; Chrome stick shaft + glossy black VCS3 ball top
    (c 'draw-circle cx cy 12 "#0b0d11" "#38404c" 1.5)
    (c 'draw-line cx cy sx sy "#b8c2ce" 5.0)
    (c 'draw-circle (+ sx 2) (+ sy 3) 14 "#00000055" #f 0.0)
    (c 'draw-circle sx sy 14 "#1c2026" "#788290" 1.8)
    (c 'draw-circle (- sx 4) (- sy 4) 4.0 "#687280" #f 0.0)))

(define (draw-pin-matrix c)
  (let* ((x0 *MAT-X*) (y0 *MAT-Y*) (cw *MAT-CW*) (ch *MAT-CH*)
         (mw (* 16 cw)) (mh (* 16 ch)))
    ;; Black anodized EMS Matrix Plate (aligned flush with y = 370 .. 714)
    (c 'draw-rect (- x0 112) 370 (+ mw 120) 344 "#111419" "#3c4450" 2.0)
    (c 'draw-text (- x0 105) 391 "EMS 16x16" "#e5b822" 8.5)
    (c 'draw-text (- x0 105) 406 "PIN MATRIX" "#8b95a5" 7.5)

    ;; Column headers A..P (Destinations)
    (let col-l ((col 0))
      (when (< col 16)
        (let* ((cx (+ x0 (* col cw)))
               (info (vector-ref *matrix-cols* col))
               (ltr  (car info))
               (lbl  (cadr info))
               (hi?  (and *hover-cell* (= (cdr *hover-cell*) col))))
          (c 'draw-text (+ cx 11) 391 ltr (if hi? "#ffcf40" "#eef2f6") 8.5)
          (c 'draw-text (+ cx 3)  406 lbl (if hi? "#ffcf40" "#9aa4b4") 6.2))
        (col-l (+ col 1))))

    ;; Row headers 1..16 (Sources) + 16x16 Holes & Resistor Pins
    (let row-l ((row 0))
      (when (< row 16)
        (let* ((ry  (+ y0 (* row ch)))
               (rinfo (vector-ref *matrix-rows* row))
               (rlbl  (car rinfo))
               (rhi?  (and *hover-cell* (= (car *hover-cell*) row))))
          ;; Subtle 4x4 EMS grouping gridlines
          (when (= (modulo row 4) 0)
            (c 'draw-line x0 ry (+ x0 mw) ry "#2d3542" 1.2))
          (c 'draw-text (- x0 106) (+ ry 12.5) rlbl (if rhi? "#ffcf40" "#c8d0dc") 7.3)
          (let col-l ((col 0))
            (when (< col 16)
              (let* ((cx   (+ x0 (* col cw)))
                     (px   (+ cx (/ cw 2.0)))
                     (py   (+ ry (/ ch 2.0)))
                     (sym  (pin-ref row col))
                     (pinfo (pin-info sym))
                     (fill (list-ref pinfo 3))
                     (rim  (list-ref pinfo 4))
                     (hov? (and *hover-cell* (= (car *hover-cell*) row) (= (cdr *hover-cell*) col))))
                (when (and (= row 0) (= (modulo col 4) 0))
                  (c 'draw-line cx y0 cx (+ y0 mh) "#2d3542" 1.2))
                ;; Socket cell highlight on hover
                (when hov?
                  (c 'draw-rect (+ cx 1) (+ ry 1) (- cw 2) (- ch 2) "#28303e" "#ffcf40" 1.0))
                ;; Brass matrix hole / inserted 3D resistor pin cap
                (if (eq? sym 'none)
                    (c 'draw-circle px py 4.2 "#06080b" "#3a424e" 1.0)
                    (begin
                      (c 'draw-circle (+ px 1.0) (+ py 1.2) 6.6 "#00000088" #f 0.0)
                      (c 'draw-circle px py 6.6 fill rim 1.5)
                      (c 'draw-circle (- px 1.8) (- py 1.8) 2.0 "#ffffff66" #f 0.0))))
              (col-l (+ col 1)))))
        (row-l (+ row 1))))

    ;; Status footer inside matrix frame
    (when *hover-cell*
      (let* ((r (car *hover-cell*)) (col (cdr *hover-cell*))
             (rinfo (vector-ref *matrix-rows* r))
             (cinfo (vector-ref *matrix-cols* col))
             (pinfo (pin-info (pin-ref r col))))
        (c 'draw-text (- x0 104) (+ y0 mh 8)
                      (format "HOLE [~a -> ~a ~a] : ~a" (car rinfo) (car cinfo) (cadr cinfo) (cadr pinfo))
                      "#ffcf40" 7.8)))))

(define (draw-pin-tray c)
  (let ((x 1078) (y 370) (w 234) (h 216))
    (draw-section-box c x y w h "PIN TRAY & PATCH")
    ;; Pin tool selector pills (Cycle + 5 authentic EMS resistor pin colors)
    (let ((tools (list (list 'cycle  "Cycle Pin"    "#8892a0" "#2a303a")
                       (list 'white  "White  2.7k"  "#f4f4ee" "#a8aba4")
                       (list 'red    "Red    1V/O"  "#e62e2d" "#7a1414")
                       (list 'yellow "Yellow 10k"   "#f5c724" "#9c7b0e")
                       (list 'green  "Green  68k"   "#2ec964" "#146e34")
                       (list 'blue   "Blue   Inv"   "#2f8ef7" "#14488a"))))
      (let loop ((i 0) (ts tools))
        (when (pair? ts)
          (let* ((t   (car ts))
                 (sym (car t))
                 (lbl (cadr t))
                 (fc  (caddr t))
                 (rc  (cadddr t))
                 (col (modulo i 2))
                 (row (quotient i 2))
                 (bx  (+ x 10 (* col 108)))
                 (by  (+ y 28 (* row 32)))
                 (sel? (eq? *pin-tool* sym)))
            (c 'draw-rect bx by 102 25 (if sel? "#2b3545" "#1b2028") (if sel? "#ffcf40" "#4a5464") (if sel? 1.8 1.0))
            (c 'draw-circle (+ bx 13) (+ by 12.5) 6.5 fc rc 1.2)
            (c 'draw-text (+ bx 24) (+ by 16) lbl "#e8edf4" 7.5))
          (loop (+ i 1) (cdr ts)))))
    ;; Action buttons inside Pin Tray: Clear Matrix & Random Sci-Fi
    (c 'draw-rect (+ x 10)  (+ y 132) 102 26 "#452024" "#a8444c" 1.2)
    (c 'draw-text (+ x 22)  (+ y 149) "CLEAR PINS" "#ffd6d8" 8)
    (c 'draw-rect (+ x 118) (+ y 132) 104 26 "#1e3a4c" "#4fa6d8" 1.2)
    (c 'draw-text (+ x 126) (+ y 149) "SCI-FI PATCH" "#d4f0ff" 8)
    ;; Stereo VU bars
    (let ((vy (+ y 168)))
      (c 'draw-text (+ x 10) (+ vy 9)  "L" "#303640" 8)
      (c 'draw-rect (+ x 24) vy 196 10 "#14181e" "#444c58" 1.0)
      (c 'draw-rect (+ x 25) (+ vy 1) (* 194 (clamp *vu-left* 0.0 1.0)) 8
                    (if (> *vu-left* 0.85) "#eb3b3b" "#39d976") #f 0.0)
      (c 'draw-text (+ x 10) (+ vy 24) "R" "#303640" 8)
      (c 'draw-rect (+ x 24) (+ vy 15) 196 10 "#14181e" "#444c58" 1.0)
      (c 'draw-rect (+ x 25) (+ vy 16) (* 194 (clamp *vu-right* 0.0 1.0)) 8
                    (if (> *vu-right* 0.85) "#eb3b3b" "#39d976") #f 0.0))))

(define (draw-ks-strip c)
  ;; Bottom Synthi AKS lid strip: KS Sequencer buttons (left) + Gold-on-Black Capacitive Touchplates (right)
  (c 'draw-rect 28 724 (- *W* 56) 110 "#121418" "#4c5460" 1.8)
  (c 'draw-text 40 742 "SYNTHI AKS — KS DIGITAL SEQUENCER" "#e5b822" 8.5)
  ;; Start/Stop & Rec buttons
  (let ((run? (mod-ks 'running?))
        (rec? (mod-ks 'recording?)))
    (c 'draw-rect 40 752 88 28 (if run? "#1e6e3c" "#252a32") (if run? "#4ef28a" "#586272") 1.5)
    (c 'draw-text 53 770 (if run? "STOP SEQ" "PLAY SEQ") "#ffffff" 8.5)
    (c 'draw-rect 136 752 88 28 (if rec? "#9e1e24" "#252a32") (if rec? "#ff545c" "#586272") 1.5)
    (c 'draw-text 152 770 (if rec? "STOP REC" "REC KS") "#ffffff" 8.5)
    (c 'draw-rect 232 752 108 28 "#252a32" "#586272" 1.2)
    (c 'draw-text 242 770 "ON THE RUN" "#ffcf40" 8)
    ;; 8 Step Playhead LEDs
    (let ((cur (mod-ks 'current-step)))
      (let loop ((i 0))
        (when (< i 8)
          (let ((on? (and run? (= (modulo cur 8) i))))
            (c 'draw-circle (+ 54 (* i 36)) 804 7 (if on? "#ffcf40" "#22262e") "#5a6270" 1.2))
          (loop (+ i 1))))
      (let ((midi-on? (> *midi-led-ticks* 0)))
        (c 'draw-circle 46 823 4.5 (if midi-on? "#39f584" "#143020") "#607068" 1.0)
        (c 'draw-text 56 826
                      (if (> (string-length *midi-last-msg*) 0)
                          (format "MIDI IN: ~a | Keys: Z..M / Q..U" *midi-last-msg*)
                          "MIDI IN | Keys: Z..M / Q..U or click touchplates")
                      (if midi-on? "#6affaa" "#8b95a5") 7.2))))

  ;; Authentic Synthi AKS Gold-on-Black Capacitive Touchplate Keyboard (17 white plates + black sharp plates)
  (let loop ((i 0))
    (when (< i *KS-NUM-WHITE*)
      (let* ((kx   (+ *KS-X0* (* i *KS-KW*)))
             (midi (white-idx->midi i))
             (act? (and *ks-active-midi* (= *ks-active-midi* midi))))
        (c 'draw-rect kx *KS-Y0* (- *KS-KW* 3) *KS-KH*
                      (if act? "#d6a428" "#171a20") "#d6a838" 1.5)
        ;; Capacitive gold PCB finger pad etching
        (c 'draw-rect (+ kx 5) (+ *KS-Y0* 56) (- *KS-KW* 13) 32
                      (if act? "#ffdf6e" "#8a6d20") "#d6a838" 1.0)
        (when (= (modulo i 7) 0)
          (c 'draw-text (+ kx 16) (+ *KS-Y0* 76) (format "C~a" (+ 3 (quotient i 7))) "#111" 8)))
      (loop (+ i 1))))
  ;; Black/Sharp capacitive plates overlaid on top
  (let loop ((i 0))
    (when (< i *KS-NUM-WHITE*)
      (when (has-black-after? i)
        (let* ((bx   (+ *KS-X0* (* (+ i 1) *KS-KW*) -19))
               (midi (+ (white-idx->midi i) 1))
               (act? (and *ks-active-midi* (= *ks-active-midi* midi))))
          (c 'draw-rect bx *KS-Y0* 34 52 (if act? "#ffcf40" "#0c0e12") "#e0b440" 1.4)
          (c 'draw-rect (+ bx 5) (+ *KS-Y0* 8) 24 36 (if act? "#ffe88a" "#6e5618") "#c49a2e" 1.0)))
      (loop (+ i 1)))))

(define (redraw-panel! c)
  ;; Outer cabinet frame: authentic VCS3 Putney warm walnut/afrormosia wood OR Synthi AKS black briefcase
  (let ((wood-bg  (if *briefcase-mode?* "#14171c" "#5c3820"))
        (wood-rim (if *briefcase-mode?* "#38404d" "#3b2212"))
        (panel-bg (if *briefcase-mode?* "#20242c" "#c8cdd4")))
    (c 'clear wood-bg)
    ;; Wooden / Briefcase cabinet inner silver aluminum faceplate
    (c 'draw-rect 18 12 (- *W* 36) (- *H* 24) panel-bg wood-rim 3.0)
    ;; Panel hinge line separating Upper Synth Panel and Lower Matrix/Joystick Panel
    (c 'draw-line 18 360 (- *W* 18) 360 "#1a1d22" 4.0)

    ;; ---- UPPER PANEL MODULES (exact authentic EMS VCS3 positions) ----
    ;; Col 1: Oscillators 1, 2, 3
    (draw-section-box c 28  22 368 106 "OSCILLATOR 1  (SINE / SAW)")
    (draw-section-box c 28 134 368 106 "OSCILLATOR 2  (PULSE / TRI-SAW)")
    (draw-section-box c 28 246 368 106 "OSCILLATOR 3  (LFO / AUDIO)")

    ;; Col 2: Noise, Input Amps, Ring Modulator
    (draw-section-box c 408  22 252 106 "NOISE GENERATOR")
    (draw-section-box c 408 134 252 106 "INPUT AMPLIFIERS  CH 1 / CH 2")
    (draw-section-box c 408 246 252 106 "RING MODULATOR")

    ;; Col 3: Filter / Oscillator & Spring Reverberation
    (draw-section-box c 672  22 316 158 "FILTER / OSCILLATOR  (18dB DIODE)")
    (draw-section-box c 672 188 316 164 "REVERBERATION  (TWIN SPRING)")

    ;; Col 4: Analog Meter + CRT Scope & Envelope Shaper (Trapezoid)
    (draw-analog-meter-and-scope c 1000 22 312 118)
    (draw-section-box c 1000 148 312 204 "ENVELOPE SHAPER  (TRAPEZOID)")

    ;; Iconic Red Manual Trigger Push-Button inside Envelope Shaper
    (c 'draw-circle (+ *TRIG-CX* 1.5) (+ *TRIG-CY* 2.0) (+ *TRIG-R* 2) "#00000055" #f 0.0)
    (c 'draw-circle *TRIG-CX* *TRIG-CY* (+ *TRIG-R* 3) "#262a30" "#68707c" 1.6)
    (c 'draw-circle *TRIG-CX* *TRIG-CY* *TRIG-R* (if *trig-held?* "#ff4d45" "#d4201c") "#7a100e" 1.8)
    (c 'draw-text (- *TRIG-CX* 14) (+ *TRIG-CY* 3) "TRIG" "#ffffff" 7.5)
    ;; Trapezoid activity LED above Trigger button
    (c 'draw-circle *TRIG-CX* (- *TRIG-CY* 34) 5.5
                   (if (> *env-led* 0.12) "#ff5e3a" "#321614") "#5a626e" 1.0)

    ;; ---- LOWER PANEL MODULES ----
    (draw-section-box c 28 370 192 344 "JOYSTICK CONTROLLER")
    (draw-joystick c)
    (draw-section-box c 228 370 84 344 "OUT 1")

    ;; Center: 16 x 16 EMS Pin Matrix
    (draw-pin-matrix c)

    ;; Right: Output Ch 2 + Pin Tray + Master
    (draw-section-box c 976 370 84 344 "OUT 2")
    (draw-pin-tray c)
    (draw-section-box c 1078 594 234 120 "MASTER & KS CLOCK")

    ;; Draw all rotary knobs on top of module faceplates
    (let loop ((i 0))
      (when (< i (vector-length *knobs*))
        (let ((k (vector-ref *knobs* i)))
          (draw-ems-knob c k (and *drag-knob* (eq? *drag-knob* k))))
        (loop (+ i 1))))

    ;; Bottom Synthi AKS KS Touchplate Keyboard & Sequencer
    (draw-ks-strip c)))

;; ==================== Mouse & Keyboard Interaction State ====================

(define *drag-knob* #f)
(define *drag-start-y* 0.0)
(define *drag-start-u* 0.0)
(define *drag-joy?* #f)

(define (hit-knob x y)
  (let loop ((i 0))
    (if (>= i (vector-length *knobs*))
        #f
        (let* ((k  (vector-ref *knobs* i))
               (dx (- x (knob-x k)))
               (dy (- y (knob-y k)))
               (r  (+ (knob-r k) 8)))
          (if (<= (+ (* dx dx) (* dy dy)) (* r r))
              k
              (loop (+ i 1)))))))

(define (hit-matrix x y)
  (let ((c (inexact->exact (floor (/ (- x *MAT-X*) *MAT-CW*))))
        (r (inexact->exact (floor (/ (- y *MAT-Y*) *MAT-CH*)))))
    (if (and (>= r 0) (< r 16) (>= c 0) (< c 16))
        (cons r c)
        #f)))

(define (hit-ks-key x y)
  (if (and (>= x *KS-X0*) (< x (+ *KS-X0* (* *KS-NUM-WHITE* *KS-KW*)))
           (>= y *KS-Y0*) (< y (+ *KS-Y0* *KS-KH*)))
      ;; Check black keys first (upper 52px)
      (let ((black-hit
              (if (< y (+ *KS-Y0* 52))
                  (let loop ((i 0))
                    (cond ((>= i *KS-NUM-WHITE*) #f)
                          ((and (has-black-after? i)
                                (>= x (+ *KS-X0* (* (+ i 1) *KS-KW*) -19))
                                (<  x (+ *KS-X0* (* (+ i 1) *KS-KW*) 15)))
                           (+ (white-idx->midi i) 1))
                          (else (loop (+ i 1)))))
                  #f)))
        (if black-hit
            black-hit
            (let ((wi (inexact->exact (floor (/ (- x *KS-X0*) *KS-KW*)))))
              (if (and (>= wi 0) (< wi *KS-NUM-WHITE*))
                  (white-idx->midi wi)
                  #f))))
      #f))

(define (update-joy-from-mouse! x y)
  (let* ((cx (+ *JOY-X* (/ *JOY-S* 2.0)))
         (cy (+ *JOY-Y* (/ *JOY-S* 2.0)))
         (r  (- (/ *JOY-S* 2.0) 14.0))
         (nx (clamp (/ (- x cx) r) -1.0 1.0))
         (ny (clamp (/ (- cy y) r) -1.0 1.0)))
    (mod-joy 'set-xy! nx ny)))

;; ==================== Build Qt 6 Application Window ====================

(define app (Application))
(define win (Window "EMS VCS3 (The Putney) / Synthi AKS — LiTorch Differentiable Modular Emulator" 1368 916))
(define root (VBox))
(win 'set-layout! root)

;; Compact Top Toolbar (Preset selector, MIDI In selector + Channel + Scan, Cabinet Style, Audio Mute)
(define topbar (HBox))
(define lbl-title (Label "EMS VCS3 / AKS"))
(define cb-preset (ComboBox))
(let loop ((i 0))
  (when (< i (vector-length *presets*))
    (cb-preset 'add-item! (car (vector-ref *presets* i)))
    (loop (+ i 1))))

;; MIDI Input Port & Channel Selectors
(define lbl-midi (Label "MIDI In:"))
(define cb-midi  (ComboBox))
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

(define btn-mscan  (Button "Scan MIDI"))
(define btn-style  (Button "Style: VCS3 Wood"))
(define btn-audio  (Button "Audio: ON"))
(define lbl-status (Label "MIDI Ready (Notes->KS Row8/9, PitchBend, CC1/2->Joystick, CC74/71/91)"))

(topbar 'add lbl-title)
(topbar 'add cb-preset)
(topbar 'add lbl-midi)
(topbar 'add cb-midi)
(topbar 'add cb-mch)
(topbar 'add btn-mscan)
(topbar 'add btn-style)
(topbar 'add btn-audio)
(topbar 'add lbl-status 1)
(root 'add topbar)

;; Main Interactive EMS Front Panel Canvas
(define panel (Canvas *W* *H*))
(panel 'set-keep-aspect! #t)
(root 'add panel 1)

(cb-midi 'on-change
  (lambda (idx _txt)
    (midi-disconnect-all!)
    (cond
      ((= idx 0)
       (lbl-status 'set-text!
                   (if *midi-in*
                       (let ((a (*midi-in* 'address)))
                         (format "MIDI In: Virtual port EMS-VCS3 (~a:~a) — patch via qpwgraph/aconnect" (car a) (cadr a)))
                       "MIDI unavailable")))
      ((= idx 1)
       (let ((n (midi-connect-all-external!)))
         (lbl-status 'set-text! (format "MIDI In: Connected all ~a external MIDI source(s)" n))))
      (else
       (let ((pi (- idx 2)))
         (when (and (>= pi 0) (< pi (length *midi-port-list*)))
           (let ((p (list-ref *midi-port-list* pi)))
             (midi-connect-source! (car p) (cadr p))
             (lbl-status 'set-text! (format "MIDI In connected: ~a:~a (~a : ~a)"
                                            (car p) (cadr p) (caddr p) (cadddr p))))))))))

(cb-mch 'on-change
  (lambda (idx _txt)
    (setq *midi-ch* idx)
    (lbl-status 'set-text! (if (= idx 0) "MIDI Channel: Omni (all 16 channels)" (format "MIDI Channel: ~a" idx)))))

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
          (lbl-status 'set-text! (format "Scanned & connected ~a hardware MIDI controller(s)!" cnt))
          (let ((n (midi-connect-all-external!)))
            (lbl-status 'set-text! (if (> n 0)
                                       (format "Connected ~a external MIDI source(s) (incl. Midi Through)." n)
                                       "No external MIDI keyboards found; virtual port ready.")))))))

(midi-auto-connect-startup!)

(cb-preset 'on-change
  (lambda (idx _txt)
    (load-preset! idx)
    (lbl-status 'set-text! (format "Preset loaded: ~a" (car (vector-ref *presets* idx))))
    (redraw-panel! panel)))

(btn-style 'on-click
  (lambda ()
    (setq *briefcase-mode?* (not *briefcase-mode?*))
    (btn-style 'set-text! (if *briefcase-mode?* "Style: Synthi AKS" "Style: VCS3 Wood"))
    (redraw-panel! panel)))

(btn-audio 'on-click
  (lambda ()
    (setq *audio-running?* (not *audio-running?*))
    (btn-audio 'set-text! (if *audio-running?* "Audio: ON" "Audio: MUTED"))))

;; Mouse Press on Front Panel
(panel 'on-mouse-press
  (lambda (x y btn)
    (let ((hk (hit-knob x y))
          (hm (hit-matrix x y))
          (ks-m (hit-ks-key x y)))
      (cond
        ;; 1. Rotary Knob drag (right-click resets knob to default!)
        (hk
         (if (= btn 2)
             (knob-apply! hk (knob-def hk))
             (begin
               (setq *drag-knob* hk *drag-start-y* y *drag-start-u* (knob-u hk)))))

        ;; 2. 2D Joystick drag (right-click centers stick!)
        ((and (>= x *JOY-X*) (<= x (+ *JOY-X* *JOY-S*))
              (>= y *JOY-Y*) (<= y (+ *JOY-Y* *JOY-S*)))
         (if (= btn 2)
             (mod-joy 'set-xy! 0.0 0.0)
             (begin
               (setq *drag-joy?* #t)
               (update-joy-from-mouse! x y))))

        ;; 3. Red Envelope Shaper Trigger Push-Button
        ((<= (+ (* (- x *TRIG-CX*) (- x *TRIG-CX*)) (* (- y *TRIG-CY*) (- y *TRIG-CY*)))
             (* (+ *TRIG-R* 4) (+ *TRIG-R* 4)))
         (setq *trig-held?* #t)
         (mod-env 'set-manual-gate! #t))

        ;; 4. 16 x 16 EMS Pin Matrix Hole
        (hm
         (let* ((r (car hm)) (c (cdr hm))
                (cur (pin-ref r c))
                (nxt (cond
                       ((= btn 2) 'none)
                       ((eq? *pin-tool* 'cycle) (pin-next-sym cur))
                       ((eq? cur *pin-tool*) 'none)
                       (else *pin-tool*))))
           (pin-set-sym! r c nxt)
           (sync-matrix-cables!)
           (let ((rinfo (vector-ref *matrix-rows* r))
                 (cinfo (vector-ref *matrix-cols* c))
                 (pinfo (pin-info nxt)))
             (lbl-status 'set-text! (format "Matrix [~a -> ~a ~a] = ~a"
                                            (car rinfo) (car cinfo) (cadr cinfo) (cadr pinfo))))))

        ;; 5. Pin Tray tool selectors & Clear / Sci-Fi buttons (y = 370..586)
        ((and (>= x 1088) (<= x 1304) (>= y 398) (<= y 490))
         (let* ((col (if (< x 1196) 0 1))
                (row (inexact->exact (floor (/ (- y 398) 32))))
                (idx (+ (* row 2) col))
                (syms '#(cycle white red yellow green blue)))
           (when (and (>= idx 0) (< idx 6))
             (setq *pin-tool* (vector-ref syms idx)))))
        ((and (>= x 1088) (<= x 1190) (>= y 502) (<= y 528))
         (let loop ((i 0)) (when (< i 256) (vector-set! *pins* i 'none) (loop (+ i 1))))
         (sync-matrix-cables!)
         (lbl-status 'set-text! "Matrix cleared (all pins pulled)."))
        ((and (>= x 1196) (<= x 1300) (>= y 502) (<= y 528))
         (randomize-scifi-patch!)
         (lbl-status 'set-text! "Generated random BBC Radiophonic Sci-Fi pin patch!"))

        ;; 6. Synthi AKS KS Sequencer buttons
        ((and (>= x 40) (<= x 128) (>= y 752) (<= y 780))
         (if (mod-ks 'running?) (mod-ks 'stop!) (mod-ks 'start!)))
        ((and (>= x 136) (<= x 224) (>= y 752) (<= y 780))
         (if (mod-ks 'recording?) (mod-ks 'stop-record!) (mod-ks 'start-record!)))
        ((and (>= x 232) (<= x 340) (>= y 752) (<= y 780))
         (mod-ks 'set-pattern! '(52 55 57 55 62 60 62 64))
         (mod-ks 'start!))

        ;; 7. Synthi AKS Gold Capacitive Touchplate Keyboard
        (ks-m
         (setq *ks-active-midi* ks-m)
         (mod-ks 'key-on! ks-m 0.92)))
      (redraw-panel! panel))))

(panel 'on-mouse-move
  (lambda (x y buttons)
    (cond
      (*drag-knob*
       (let ((nu (+ *drag-start-u* (/ (- *drag-start-y* y) 150.0))))
         (knob-apply! *drag-knob* nu)
         (redraw-panel! panel)))
      (*drag-joy?*
       (update-joy-from-mouse! x y)
       (redraw-panel! panel))
      (else
       (let ((hm (hit-matrix x y)))
         (when (not (equal? hm *hover-cell*))
           (setq *hover-cell* hm)
           (redraw-panel! panel)))))))

(panel 'on-mouse-release
  (lambda (x y btn)
    (when *drag-knob* (setq *drag-knob* #f))
    (when *drag-joy?* (setq *drag-joy?* #f))
    (when *trig-held?*
      (setq *trig-held?* #f)
      (mod-env 'set-manual-gate! #f))
    (when *ks-active-midi*
      (mod-ks 'key-off! *ks-active-midi*)
      (setq *ks-active-midi* #f))
    (redraw-panel! panel)))

;; Computer QWERTY Keyboard -> Synthi AKS Touchplates!
(define *qwerty-midi*
  '((z . 48) (s . 49) (x . 50) (d . 51) (c . 52) (v . 53) (g . 54) (b . 55) (h . 56) (n . 57) (j . 58) (m . 59)
    (q . 60) (|2| . 61) (w . 62) (|3| . 63) (e . 64) (r . 65) (|5| . 66) (t . 67) (|6| . 68) (y . 69) (|7| . 70) (u . 71) (i . 72)))

(panel 'on-key-press
  (lambda (ksym)
    (let ((hit (assq ksym *qwerty-midi*)))
      (when hit
        (setq *ks-active-midi* (cdr hit))
        (mod-ks 'key-on! (cdr hit) 0.92)
        (redraw-panel! panel)))))

(panel 'on-key-release
  (lambda (ksym)
    (let ((hit (assq ksym *qwerty-midi*)))
      (when hit
        (mod-ks 'key-off! (cdr hit))
        (when (and *ks-active-midi* (= *ks-active-midi* (cdr hit)))
          (setq *ks-active-midi* #f))
        (redraw-panel! panel)))))

;; Load initial preset!
(load-preset! *init-pre*)
(cb-preset 'set-current-index! *cur-preset-idx*)
(redraw-panel! panel)

;; ==================== Smoke-Test vs Live Interactive Run ====================

(if *smoke?*
    (begin
      (println "=== EMS VCS3 / Synthi AKS Emulator Smoke Test ===")
      ;; Render audio blocks across presets, test manual Trigger, Joystick, and Matrix
      (for* (p 0 4)
        (load-preset! p)
        (mod-env 'trigger!)
        (audio-tick!)
        (println (format "  Preset ~a OK | VU L=~a R=~a | EnvLED=~a"
                         (car (vector-ref *presets* p))
                         (fmt2 *vu-left*) (fmt2 *vu-right*) (fmt2 *env-led*))))
      ;; Test real ALSA Sequencer MIDI Input loopback (Note On, Pitch Bend, CC#1->JoyX, CC#74->Filter, Note Off)
      (when (and *has-music* *midi-in*)
        (load-preset! 6) ;; Playable KS/MIDI Lead preset
        (let ((mout (MidiOut "TestVCS3Sender" "Out")))
          (mout 'connect-to! *midi-in* 0)
          (mout 'note-on! 0 'A4 115)
          (mout 'pitch-bend! 0 4096)
          (mout 'cc! 0 1 120)
          (mout 'cc! 0 74 96)
          (let ((ev0 (*midi-in* 'read 300)))
            (when (pair? ev0) (handle-midi-event! ev0)))
          (audio-tick!)
          (assert-equal *ks-active-midi* 69 "VCS3 MIDI In received A4 (MIDI 69)")
          (assert (> *midi-led-ticks* 0) "VCS3 MIDI Activity LED lit on incoming MIDI")
          (assert (> (((mod-joy 'param 'x) 'detach) 'item) 0.70) "VCS3 MIDI CC#1 moved Joystick X")
          (println (format "  MIDI Loopback OK | ActiveKey=~a | JoyX=~a | LastMsg=~a"
                           *ks-active-midi* (fmt2 (((mod-joy 'param 'x) 'detach) 'item)) *midi-last-msg*))
          (mout 'note-off! 0 'A4 0)
          (audio-tick!)))
      (load-preset! 0)
      (audio-tick!)
      (redraw-panel! panel)
      (panel 'save! *shot-path*)
      (println (format "  Saved front-panel screenshot -> ~a" *shot-path*))
      (when *audio-out* (*audio-out* 'close!))
      (println "=== VCS3 / SYNTHI AKS SMOKE TEST PASSED ==="))
    (begin
      ;; Real-time 60 Hz Audio + Scope/Meter timer
      (define ui-timer (Timer))
      (define frame-cnt 0)
      (ui-timer 'on-timeout
        (lambda ()
          (audio-tick!)
          (setq frame-cnt (+ frame-cnt 1))
          ;; Repaint live analog meter, CRT scope, step LEDs & VU bars at ~30 FPS
          (when (= (modulo frame-cnt 2) 0)
            (redraw-panel! panel))))
      (ui-timer 'start! 16)
      (win 'show)
      (println "EMS VCS3 / Synthi AKS Emulator running! (Play touchplates, drag Joystick, or patch 16x16 Matrix)")
      (app 'run)
      (ui-timer 'stop!)
      (when *audio-out* (*audio-out* 'close!))))
