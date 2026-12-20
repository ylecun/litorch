;; ============================================================================
;; examples/music-audio/physical_instruments.scm — Physical Modeling Acoustic Synth
;; ============================================================================
;;
;; Differentiable physical modeling synthesizer for Woodwinds, Brass, and Strings,
;; built by patching `packages/modular` modules inside a live `Rack`:
;;   - Woodwinds : `WoodwindBore` (Clarinet, Sax, Flute, Double-Reed Oboe & Oboe d'amore)
;;   - Brass     : `BrassLipBore` (2nd-order mechanical Lip Valve + Flared Bell)
;;   - Strings   : `BowedString` (Helmholtz stick-slip Violin/Cello) & `KarplusStrong` (Guitar)
;;   - Resonator : `AcousticBody` (3-mode parallel Cytomic SVF body/bell resonator)
;;   - Articulation & FX : `KSSequencer`, `PitchModWheels`, `SlewLimiter`, `LFO`,
;;                         `ADSR`, `NoiseGen`, `ReverbFX`, `OutputChannel`
;;
;; Features:
;;   - 11 expressive instruments across Woodwinds, Brass & Strings + Body cross-breeding
;;   - Real-time CRT Waveform + 24-band FFT Harmonic Spectrum analyzer
;;   - Full ALSA/PipeWire MIDI Input (port/channel selector, auto-connect, mono legato
;;     note stack, Pitch Bend, CC#2 Breath / CC#1 Mod / CC#11 Expr / CC#74 Bright / CC#64 Sustain)
;;   - Playable 37-key keyboard (mouse glissando, QWERTY, MIDI) + idiomatic Demo Phrases
;;
;; Usage:
;;   ./litorch examples/music-audio/physical_instruments.scm
;;   ./litorch examples/music-audio/physical_instruments.scm --preset 6   ; Solo Violin
;;   ./litorch examples/music-audio/physical_instruments.scm --midi-in KeyStep
;;   ./litorch examples/music-audio/physical_instruments.scm --smoke-test --screenshot /tmp/physical_synth.png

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
(define *midi-ch*   (or (string->number (arg-value "--midi-ch" "0")) 0))
(define *shot-path* (arg-value "--screenshot" "/tmp/physical_instruments_panel.png"))

;; ==================== Math & Helpers ====================

(define *pi* 3.141592653589793)
(define (clamp x lo hi) (max lo (min hi x)))
(define (dial->exp u lo hi) (* lo (expt (/ hi lo) (clamp u 0.0 1.0))))
(define (fmt1 x) (/ (round (* x 10.0)) 10.0))
(define (fmt2 x) (/ (round (* x 100.0)) 100.0))

;; ==================== Build the Differentiable Physical Modeling Rack ====================

(define *sr* 48000.0)
(define *audio-out* #f)
(define *midi-in* #f)

(when *has-music*
  (try
    (begin
      (setq *audio-out* (AudioOut *audio-dev* 48000 2 512 #t))
      (setq *sr* (exact->inexact (*audio-out* 'sample-rate)))
      (setq *midi-in* (MidiIn "LiTorch-Physical" "MIDI In")))
    (catch err
      (println "Note: Audio/MIDI init fallback:" err)
      (setq *audio-out* #f))))

(define rack (Rack *sr*))
(define mod-ks     (rack 'add! 'ks     (KSSequencer 3.2 *sr*)))
(define mod-wheels (rack 'add! 'wheels (PitchModWheels 2.0 *sr*)))
(define mod-glide  (rack 'add! 'glide  (SlewLimiter 0.012 0.012 *sr*)))
(define mod-vib    (rack 'add! 'vib    (LFO 5.2 1.0 'sine *sr*)))
(define mod-env    (rack 'add! 'env    (ADSR 0.045 0.14 0.85 0.16 *sr*)))
(define mod-plkenv (rack 'add! 'plkenv (ADSR 0.001 0.008 0.0 0.006 *sr*)))
(define mod-noise  (rack 'add! 'noise  (NoiseGen 1.0 *sr* 0.55)))
(define mod-plkvca (rack 'add! 'plkvca (VCA 1.0 0.0 #f)))
(define mod-ww     (rack 'add! 'ww     (WoodwindBore 'clarinet 0.90 0.55 0.20 *sr*)))
(define mod-brass  (rack 'add! 'brass  (BrassLipBore 1.06 4.8 0.24 *sr*)))
(define mod-bow    (rack 'add! 'bow    (BowedString 0.72 0.14 0.16 *sr*)))
(define mod-ksstr  (rack 'add! 'ksstr  (KarplusStrong 0.0 0.985 0.00018 *sr*)))
(define mod-body   (rack 'add! 'body   (AcousticBody 'clarinet 0.65 0.68 *sr*)))
(define mod-rev    (rack 'add! 'rev    (ReverbFX 0.72 0.26 *sr*)))
(define mod-out    (rack 'add! 'out    (OutputChannel 0.85 0.0 0.0 *sr*)))

;; Active Acoustic Family / Engine State
(define *active-engine* 'woodwind) ;; 'woodwind | 'brass | 'bowed | 'plucked
(define *expr-level*    0.84)      ;; Breath / Bow pressure multiplier (also MIDI CC#2 / CC#11)
(define *vib-depth*     0.22)
(define *oct-shift*     0.0)       ;; V/Oct octave transposition for bass/cello/horn/trombone
(define *master-vol*    0.85)
(define *audio-running?* #t)
(define *demo-playing?* #f)
(define *cur-preset-idx* 0)

;; Rewire the modular `Rack` cleanly for the active physical engine!
(define (sync-physical-rack!)
  (rack 'clear-cables!)
  ;; 1. Shared Pitch + Glide + Pitch Bend + Gate -> Envelopes
  (rack 'patch! 'ks     'v/oct      'glide  'in   1.0)
  (rack 'patch! 'ks     'gate       'env    'gate 1.0)
  (rack 'patch! 'ks     'gate       'plkenv 'gate 1.0)
  ;; Plucked noise burst exciter (for Classical Guitar / Pizzicato!)
  (rack 'patch! 'noise  'pink       'plkvca 'in   1.0)
  (rack 'patch! 'plkenv 'out        'plkvca 'cv   1.8)

  ;; 2. Active Waveguide Engine -> AcousticBody -> Concert Hall Reverb -> Stereo Output
  (cond
    ((eq? *active-engine* 'woodwind)
     (mod-ww 'set-param! 'voct *oct-shift*)
     (rack 'patch! 'glide  'out        'ww    'v/oct   1.0)
     (rack 'patch! 'wheels 'pitch-voct 'ww    'v/oct   1.0)
     (rack 'patch! 'vib    'sine       'ww    'vibrato *vib-depth*)
     (rack 'patch! 'env    'out        'ww    'breath  *expr-level*)
     (rack 'patch! 'noise  'white      'ww    'noise   1.0)
     (rack 'patch! 'ww     'out        'body  'in      1.0))

    ((eq? *active-engine* 'brass)
     (mod-brass 'set-param! 'voct *oct-shift*)
     (rack 'patch! 'glide  'out        'brass 'v/oct   1.0)
     (rack 'patch! 'wheels 'pitch-voct 'brass 'v/oct   1.0)
     (rack 'patch! 'vib    'sine       'brass 'vibrato *vib-depth*)
     (rack 'patch! 'env    'out        'brass 'breath  (* 1.08 *expr-level*))
     (rack 'patch! 'noise  'white      'brass 'noise   1.0)
     (rack 'patch! 'brass  'out        'body  'in      1.0))

    ((eq? *active-engine* 'bowed)
     (mod-bow 'set-param! 'voct *oct-shift*)
     (rack 'patch! 'glide  'out        'bow   'v/oct   1.0)
     (rack 'patch! 'wheels 'pitch-voct 'bow   'v/oct   1.0)
     (rack 'patch! 'vib    'sine       'bow   'vibrato *vib-depth*)
     (rack 'patch! 'env    'out        'bow   'bow-vel (* 0.85 *expr-level*))
     (rack 'patch! 'noise  'pink       'bow   'noise   1.0)
     (rack 'patch! 'bow    'out        'body  'in      1.0))

    (else ;; 'plucked (Karplus-Strong Acoustic Guitar / Harp / Pizzicato)
     (mod-ksstr 'set-param! 'voct *oct-shift*)
     (rack 'patch! 'glide  'out        'ksstr 'v/oct   1.0)
     (rack 'patch! 'wheels 'pitch-voct 'ksstr 'v/oct   1.0)
     (rack 'patch! 'plkvca 'out        'ksstr 'in      (* 2.8 *expr-level*))
     (rack 'patch! 'ksstr  'out        'body  'in      1.0)))

  (rack 'patch! 'body 'out 'rev 'in 1.0)
  (rack 'patch! 'rev  'out 'out 'in 1.0))

;; ==================== 11 Expressive Physical Instrument Presets ====================
;; Each preset: (name short-name family engine ww-mode body-kind oct-shift demo-notes demo-rate knob-alist)

(define *presets*
  (vector
    ;; --- WOODWINDS (0..4) ---
    (list "1. Concert Clarinet" "Clarinet" 'woodwind 'woodwind 'clarinet 'clarinet 0.0
          '(60 62 63 67 65 63 62 60) 3.0
          '((expr 0.80) (atk 0.22) (rel 0.26) (air 0.22) (glide 0.14)
            (wg-p1 0.50) (wg-p2 0.44) (wg-damp 0.22) (vib-rt 0.42) (vib-dp 0.18)
            (body-mix 0.65) (body-res 0.42) (body-brt 0.66) (rev-mix 0.26) (rev-dec 0.68)))

    (list "2. Tenor Saxophone" "Tenor Sax" 'woodwind 'woodwind 'sax 'sax -1.0
          '(62 65 69 72 71 69 67 64) 3.6
          '((expr 0.80) (atk 0.16) (rel 0.28) (air 0.28) (glide 0.22)
            (wg-p1 0.50) (wg-p2 0.45) (wg-damp 0.20) (vib-rt 0.48) (vib-dp 0.28)
            (body-mix 0.68) (body-res 0.46) (body-brt 0.72) (rev-mix 0.30) (rev-dec 0.72)))

    (list "3. Concert Flute" "Flute" 'woodwind 'woodwind 'flute 'flute 0.0
          '(67 71 74 76 74 71 69 67) 3.2
          '((expr 0.72) (atk 0.18) (rel 0.32) (air 0.20) (glide 0.14)
            (wg-p1 0.46) (wg-p2 0.44) (wg-damp 0.24) (vib-rt 0.50) (vib-dp 0.26)
            (body-mix 0.48) (body-res 0.32) (body-brt 0.66) (rev-mix 0.34) (rev-dec 0.74)))

    (list "4. Concert Oboe" "Concert Oboe" 'woodwind 'woodwind 'oboe 'oboe 0.0
          '(69 71 72 76 74 72 71 69) 2.8
          '((expr 0.78) (atk 0.20) (rel 0.24) (air 0.14) (glide 0.12)
            (wg-p1 0.58) (wg-p2 0.36) (wg-damp 0.18) (vib-rt 0.52) (vib-dp 0.26)
            (body-mix 0.82) (body-res 0.56) (body-brt 0.76) (rev-mix 0.32) (rev-dec 0.74)))

    (list "5. Oboe d'amore" "Oboe d'amore" 'woodwind 'woodwind 'oboe-damore 'oboe-damore 0.0
          '(57 60 64 65 64 62 60 57) 2.4
          '((expr 0.76) (atk 0.26) (rel 0.32) (air 0.14) (glide 0.16)
            (wg-p1 0.50) (wg-p2 0.42) (wg-damp 0.28) (vib-rt 0.48) (vib-dp 0.28)
            (body-mix 0.84) (body-res 0.54) (body-brt 0.56) (rev-mix 0.38) (rev-dec 0.78)))

    ;; --- BRASS (5..7) ---
    (list "6. Jazz Trumpet" "Trumpet" 'brass 'brass 'clarinet 'trumpet 0.0
          '(60 64 67 72 71 67 64 62) 3.5
          '((expr 0.86) (atk 0.16) (rel 0.22) (air 0.20) (glide 0.12)
            (wg-p1 0.44) (wg-p2 0.34) (wg-damp 0.22) (vib-rt 0.46) (vib-dp 0.22)
            (body-mix 0.70) (body-res 0.50) (body-brt 0.82) (rev-mix 0.28) (rev-dec 0.70)))

    (list "7. French Horn" "French Horn" 'brass 'brass 'clarinet 'horn -1.0
          '(55 60 62 64 67 64 62 60) 2.2
          '((expr 0.82) (atk 0.36) (rel 0.40) (air 0.16) (glide 0.22)
            (wg-p1 0.40) (wg-p2 0.28) (wg-damp 0.42) (vib-rt 0.38) (vib-dp 0.16)
            (body-mix 0.78) (body-res 0.52) (body-brt 0.48) (rev-mix 0.42) (rev-dec 0.80)))

    (list "8. Tenor Trombone" "Trombone" 'brass 'brass 'clarinet 'horn -1.0
          '(53 57 60 62 60 57 55 53) 2.6
          '((expr 0.88) (atk 0.24) (rel 0.30) (air 0.18) (glide 0.48)
            (wg-p1 0.42) (wg-p2 0.32) (wg-damp 0.32) (vib-rt 0.42) (vib-dp 0.20)
            (body-mix 0.72) (body-res 0.46) (body-brt 0.62) (rev-mix 0.34) (rev-dec 0.74)))

    ;; --- STRINGS (8..10) ---
    (list "9. Solo Violin" "Violin" 'strings 'bowed 'clarinet 'violin 0.0
          '(64 67 71 76 74 71 69 67) 2.6
          '((expr 0.74) (atk 0.38) (rel 0.38) (air 0.26) (glide 0.24)
            (wg-p1 0.48) (wg-p2 0.24) (wg-damp 0.18) (vib-rt 0.56) (vib-dp 0.34)
            (body-mix 0.74) (body-res 0.56) (body-brt 0.74) (rev-mix 0.36) (rev-dec 0.78)))

    (list "10. Concert Cello" "Cello" 'strings 'bowed 'clarinet 'cello -1.0
          '(48 55 60 64 62 60 55 48) 2.1
          '((expr 0.78) (atk 0.44) (rel 0.46) (air 0.28) (glide 0.28)
            (wg-p1 0.52) (wg-p2 0.28) (wg-damp 0.24) (vib-rt 0.46) (vib-dp 0.30)
            (body-mix 0.80) (body-res 0.60) (body-brt 0.58) (rev-mix 0.38) (rev-dec 0.80)))

    (list "11. Classical Guitar" "Guitar" 'strings 'plucked 'clarinet 'guitar -1.0
          '(52 59 64 68 71 68 64 59) 3.8
          '((expr 0.92) (atk 0.02) (rel 0.35) (air 0.30) (glide 0.04)
            (wg-p1 0.92) (wg-p2 0.35) (wg-damp 0.16) (vib-rt 0.35) (vib-dp 0.00)
            (body-mix 0.72) (body-res 0.52) (body-brt 0.74) (rev-mix 0.32) (rev-dec 0.72)))))

;; ==================== Panel Knob Registry ====================

(define (make-knob id label x y r color def-u apply-fn fmt-fn)
  (vector id label x y r color def-u def-u apply-fn fmt-fn))
(define (k-id k)    (vector-ref k 0))
(define (k-label k) (vector-ref k 1))
(define (k-x k)     (vector-ref k 2))
(define (k-y k)     (vector-ref k 3))
(define (k-r k)     (vector-ref k 4))
(define (k-col k)   (vector-ref k 5))
(define (k-def k)   (vector-ref k 6))
(define (k-u k)     (vector-ref k 7))
(define (k-fmt k)   ((vector-ref k 9) (vector-ref k 7)))
(define (k-apply! k u)
  (let ((uc (clamp (exact->inexact u) 0.0 1.0)))
    (vector-set! k 7 uc)
    ((vector-ref k 8) uc)))

(define (fmt-10 u) (format "~a" (fmt1 (* 10.0 u))))

(define *knobs*
  (vector
    ;; Section 1: EXCITER & ARTICULATION (x = 26..356, y = 238..518)
    (make-knob 'expr  "BREATH/BOW" 88  314 23 "#d4a63a" 0.82
      (lambda (u) (setq *expr-level* (+ 0.10 (* 1.15 u))) (sync-physical-rack!)) fmt-10)
    (make-knob 'atk   "ATTACK"     190 314 20 "#52b788" 0.24
      (lambda (u) (mod-env 'set-param! 'attack (dial->exp u 0.004 0.85)))
      (lambda (u) (format "~ams" (inexact->exact (round (* 1000.0 (dial->exp u 0.004 0.85)))))))
    (make-knob 'rel   "RELEASE"    292 314 20 "#52b788" 0.28
      (lambda (u) (mod-env 'set-param! 'release (dial->exp u 0.015 1.8)))
      (lambda (u) (format "~ams" (inexact->exact (round (* 1000.0 (dial->exp u 0.015 1.8)))))))
    (make-knob 'air   "AIR/ROSIN"  134 434 20 "#6ca6cd" 0.25
      (lambda (u)
        (let ((nv (* 0.35 u)))
          (mod-ww    'set-param! 'noise-amt nv)
          (mod-brass 'set-param! 'noise-amt (* 0.7 nv))
          (mod-bow   'set-param! 'rosin     (* 0.6 nv))))
      fmt-10)
    (make-knob 'glide "GLIDE"      248 434 20 "#6ca6cd" 0.16
      (lambda (u)
        (let ((gt (dial->exp u 0.001 0.25)))
          (mod-glide 'set-param! 'rise gt)
          (mod-glide 'set-param! 'fall gt)))
      fmt-10)

    ;; Section 2: WAVEGUIDE PHYSICS (x = 368..714, y = 238..518)
    (make-knob 'wg-p1   "EMBOUCHURE" 434 314 23 "#e09f3e" 0.50
      (lambda (u)
        ;; Context-aware waveguide primary physics parameter!
        (mod-ww    'set-param! 'stiffness (+ 0.35 (* 1.15 u)))
        (mod-brass 'set-param! 'lip-ratio (+ 0.72 (* 0.80 u)))
        (mod-bow   'set-param! 'bow-force (+ 0.25 (* 1.15 u)))
        (mod-ksstr 'set-param! 'feedback  (+ 0.90 (* 0.092 u))))
      fmt-10)
    (make-knob 'wg-p2   "APERTURE"   542 314 21 "#e09f3e" 0.45
      (lambda (u)
        (mod-ww    'set-param! 'aperture  (+ 0.15 (* 1.05 u)))
        (mod-brass 'set-param! 'lip-q     (+ 2.2  (* 8.0 u)))
        (mod-bow   'set-param! 'bow-pos   (+ 0.08 (* 0.32 u))))
      fmt-10)
    (make-knob 'wg-damp "DAMPING"    650 314 21 "#e09f3e" 0.22
      (lambda (u)
        (mod-ww    'set-param! 'damping (+ 0.04 (* 0.82 u)))
        (mod-brass 'set-param! 'damping (+ 0.04 (* 0.82 u)))
        (mod-bow   'set-param! 'damping (+ 0.03 (* 0.80 u)))
        (mod-ksstr 'set-param! 'damp    (dial->exp u 0.00003 0.0012)))
      fmt-10)
    (make-knob 'vib-rt  "VIB RATE"   486 434 20 "#74c0fc" 0.46
      (lambda (u) (mod-vib 'set-param! 'rate (+ 1.5 (* 7.5 u))))
      (lambda (u) (format "~aHz" (fmt1 (+ 1.5 (* 7.5 u))))))
    (make-knob 'vib-dp  "VIB DEPTH"  598 434 20 "#74c0fc" 0.22
      (lambda (u) (setq *vib-depth* (* 1.2 u)) (sync-physical-rack!)) fmt-10)

    ;; Section 3: ACOUSTIC BODY RESONATOR (x = 726..1030, y = 238..518)
    (make-knob 'body-mix "BODY MIX"   786 314 21 "#c97b3a" 0.70
      (lambda (u) (mod-body 'set-param! 'body-mix u)) fmt-10)
    (make-knob 'body-res "RESONANCE"  878 314 21 "#c97b3a" 0.48
      (lambda (u) (mod-body 'set-param! 'resonance (+ 0.5 (* 1.6 u)))) fmt-10)
    (make-knob 'body-brt "BRIGHTNESS" 970 314 21 "#c97b3a" 0.68
      (lambda (u) (mod-body 'set-param! 'brightness u)) fmt-10)

    ;; Section 4: CONCERT HALL & OUTPUT (x = 1042..1334, y = 238..518)
    (make-knob 'rev-mix "HALL MIX"   1102 314 20 "#9b89d4" 0.30
      (lambda (u) (mod-rev 'set-param! 'mix (* 0.75 u))) fmt-10)
    (make-knob 'rev-dec "HALL DECAY" 1192 314 20 "#9b89d4" 0.72
      (lambda (u) (mod-rev 'set-param! 'decay (+ 0.25 (* 0.68 u)))) fmt-10)
    (make-knob 'out-pan "PAN"        1278 314 19 "#9b89d4" 0.50
      (lambda (u) (mod-out 'set-param! 'pan (- (* 2.0 u) 1.0))) fmt-10)
    (make-knob 'master  "MASTER VOL" 1114 434 22 "#d94e4e" 0.85
      (lambda (u) (setq *master-vol* u) (mod-out 'set-param! 'level (* 1.25 u))) fmt-10)))

(define (find-knob id)
  (let loop ((i 0))
    (cond ((>= i (vector-length *knobs*)) #f)
          ((eq? (k-id (vector-ref *knobs* i)) id) (vector-ref *knobs* i))
          (else (loop (+ i 1))))))

(define (set-knob! id u)
  (let ((k (find-knob id))) (when k (k-apply! k u))))

;; Dynamic context-aware labels for Waveguide Physics knobs!
(define (update-wg-knob-labels!)
  (let ((k1 (find-knob 'wg-p1))
        (k2 (find-knob 'wg-p2))
        (k3 (find-knob 'wg-damp))
        (ke (find-knob 'expr)))
    (cond
      ((eq? *active-engine* 'woodwind)
       (vector-set! ke 1 "BREATH")
       (vector-set! k1 1 (if (eq? (mod-ww 'mode) 'flute) "JET GAIN" "REED STIFF"))
       (vector-set! k2 1 (if (eq? (mod-ww 'mode) 'flute) "JET RATIO" "APERTURE"))
       (vector-set! k3 1 "BORE DAMP"))
      ((eq? *active-engine* 'brass)
       (vector-set! ke 1 "BREATH")
       (vector-set! k1 1 "LIP TENS.")
       (vector-set! k2 1 "LIP Q")
       (vector-set! k3 1 "BELL DAMP"))
      ((eq? *active-engine* 'bowed)
       (vector-set! ke 1 "BOW SPEED")
       (vector-set! k1 1 "BOW FORCE")
       (vector-set! k2 1 "BOW POS")
       (vector-set! k3 1 "STR DAMP"))
      (else
       (vector-set! ke 1 "PLUCK VEL")
       (vector-set! k1 1 "SUSTAIN")
       (vector-set! k2 1 "PICK POS")
       (vector-set! k3 1 "STR DAMP")))))

(define (load-preset! idx)
  (let* ((pi   (modulo idx (vector-length *presets*)))
         (pre  (vector-ref *presets* pi))
         (eng  (list-ref pre 3))
         (wwm  (list-ref pre 4))
         (bdy  (list-ref pre 5))
         (oct  (list-ref pre 6))
         (pat  (list-ref pre 7))
         (rt   (list-ref pre 8))
         (kbs  (list-ref pre 9)))
    (setq *cur-preset-idx* pi
          *active-engine*  eng
          *oct-shift*      oct)
    (mod-ww   'set-mode! wwm)
    (mod-body 'set-body! bdy)
    (mod-ww   'reset!)
    (mod-brass 'reset!)
    (mod-bow  'reset!)
    (mod-ksstr 'reset!)
    (mod-body 'reset!)
    (mod-env  'reset!)
    (mod-plkenv 'reset!)
    (update-wg-knob-labels!)
    (for-each (lambda (kv) (set-knob! (car kv) (cadr kv))) kbs)
    (mod-ks 'set-pattern! pat)
    (mod-ks 'set-param! 'rate rt)
    (if *demo-playing?* (mod-ks 'start!) (mod-ks 'stop!))
    (sync-physical-rack!)))

;; ==================== MIDI Engine (Auto-Connect, Legato Stack, Breath & CCs) ====================

(define *scope-buf* (make-vector 160 0.0))
(define *spec-bars* (make-vector 24 0.0))
(define *vu-left*   0.0)
(define *vu-right*  0.0)
(define *kb-active-midi* #f)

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
              (let* ((p (car ps)) (cid (list-ref p 0)) (pid (list-ref p 1))
                     (cname (list-ref p 2)) (pname (list-ref p 3)) (can-r (list-ref p 4)))
                (if (and can-r (not (= cid my-cid)) (not (= cid 0)) (not (string=? cname "System")))
                    (loop (cdr ps) (cons (list cid pid cname pname) acc))
                    (loop (cdr ps) acc))))))
      '()))

(define (midi-disconnect-all!)
  (when *midi-in*
    (for-each (lambda (cp) (try (*midi-in* 'disconnect-from! (car cp) (cdr cp)) (catch _ #f)))
              *midi-connected*)
    (setq *midi-connected* '())))

(define (midi-connect-source! cid pid)
  (when *midi-in*
    (try (begin (*midi-in* 'connect-from! cid pid)
                (setq *midi-connected* (cons (cons cid pid) *midi-connected*)) #t)
         (catch _ #f))))

(define (midi-connect-all-external!)
  (midi-disconnect-all!)
  (let ((cnt 0))
    (for-each (lambda (p) (when (midi-connect-source! (car p) (cadr p)) (setq cnt (+ cnt 1))))
              (midi-list-external-sources))
    cnt))

(define (midi-auto-connect-startup!)
  (when (and *has-music* *midi-in*)
    (let ((addr (*midi-in* 'address)))
      (println (format "  MIDI In port ready: LiTorch-Physical:MIDI In (~a:~a)" (car addr) (cadr addr))))
    (cond
      (*midi-arg*
       (let ((hit (music-find-midi-port *midi-arg* 'in)))
         (when hit
           (midi-connect-source! (car hit) (cadr hit))
           (println (format "  Auto-connected MIDI In: ~a:~a (~a : ~a)"
                            (car hit) (cadr hit) (caddr hit) (cadddr hit))))))
      ((not *smoke?*)
       (for-each
         (lambda (p)
           (when (not (string=? (caddr p) "Midi Through"))
             (when (midi-connect-source! (car p) (cadr p))
               (println (format "  Auto-connected hardware MIDI In: ~a:~a (~a : ~a)"
                                (car p) (cadr p) (caddr p) (cadddr p))))))
         (midi-list-external-sources))))))

(define (midi-remove-note note xs) (filter (lambda (n) (not (= n note))) xs))

(define (midi-note-on! note vel01)
  (when *demo-playing?*
    (setq *demo-playing?* #f)
    (mod-ks 'stop!)
    (try (btn-demo 'set-text! "Demo Phrase: OFF") (catch _ #f)))
  (when (eq? *active-engine* 'plucked) (mod-plkenv 'reset!))
  (setq *midi-held-notes* (cons note (midi-remove-note note *midi-held-notes*))
        *kb-active-midi*  note
        *midi-last-msg*   (format "~a" (midi->note note)))
  (mod-ks 'key-on! note vel01))

(define (midi-note-off! note)
  (setq *midi-held-notes* (midi-remove-note note *midi-held-notes*))
  (cond
    ((pair? *midi-held-notes*)
     (let ((prev (car *midi-held-notes*)))
       (setq *kb-active-midi* prev)
       (mod-ks 'key-on! prev 0.90)))
    (*midi-sustain?* #f)
    (else
     (setq *kb-active-midi* #f)
     (mod-ks 'key-off!))))

(define (handle-midi-event! ev)
  (when (pair? ev)
    (let* ((tag (car ev))
           (ch  (if (and (pair? (cdr ev)) (integer? (cadr ev))) (+ (cadr ev) 1) 0))
           (ch-ok? (or (= *midi-ch* 0) (= ch 0) (= ch *midi-ch*))))
      (when ch-ok?
        (setq *midi-led-ticks* 8)
        (cond
          ((eq? tag 'note-on)
           (if (> (cadddr ev) 0)
               (midi-note-on! (caddr ev) (/ (exact->inexact (cadddr ev)) 127.0))
               (midi-note-off! (caddr ev))))
          ((eq? tag 'note-off)
           (midi-note-off! (caddr ev)))
          ((eq? tag 'pitch-bend)
           (let ((pb (/ (exact->inexact (caddr ev)) 8192.0)))
             (mod-wheels 'set-pitch! pb)
             (setq *midi-last-msg* (format "PB ~a" (fmt2 pb)))))
          ((eq? tag 'cc)
           (let* ((cc (caddr ev)) (val (cadddr ev)) (u (/ (exact->inexact val) 127.0)))
             (setq *midi-last-msg* (format "CC~a=~a" cc val))
             (cond
               ((= cc 1)  (set-knob! 'vib-dp u))               ;; Mod Wheel -> Vibrato Depth
               ((or (= cc 2) (= cc 11)) (set-knob! 'expr u))   ;; Breath / Expression -> Breath/Bow!
               ((= cc 74) (set-knob! 'body-brt u))             ;; Brightness
               ((= cc 71) (set-knob! 'wg-p1 u))                ;; Embouchure / Lip / Bow Force
               ((= cc 91) (set-knob! 'rev-mix u))              ;; Hall Reverb Mix
               ((= cc 7)  (set-knob! 'master u))               ;; Master Volume
               ((= cc 64)
                (setq *midi-sustain?* (>= val 64))
                (when (and (not *midi-sustain?*) (null? *midi-held-notes*))
                  (setq *kb-active-midi* #f) (mod-ks 'key-off!)))
               ((or (= cc 120) (= cc 123))
                (setq *midi-held-notes* '() *midi-sustain?* #f *kb-active-midi* #f)
                (mod-ks 'key-off!))))))))))

;; ==================== Audio Streaming + Real-Time Spectrum Analyzer ====================

(define (audio-tick!)
  (when (> *midi-led-ticks* 0) (setq *midi-led-ticks* (- *midi-led-ticks* 1)))
  (when *midi-in* (for-each handle-midi-event! (*midi-in* 'poll)))

  (when *audio-running?*
    (let ((target-q (if *audio-out* 2048 512)) (blk 512))
      (let loop ((iters 0))
        (let ((queued (if *audio-out* (*audio-out* 'queued-frames) (* iters blk))))
          (when (and (< queued target-q) (< iters 4))
            (no-grad
              (let* ((res (rack 'render blk))
                     (o   (cdr (assq 'out res)))
                     (L   (tensor-clamp (* *master-vol* (cdr (assq 'left  o))) -0.98 0.98))
                     (R   (tensor-clamp (* *master-vol* (cdr (assq 'right o))) -0.98 0.98))
                     (st  (tensor-stack (list L R) 0))
                     (m   (* 0.5 (+ L R))))
                (when *audio-out* (*audio-out* 'push! st))
                (setq *vu-left*  (+ (* 0.65 *vu-left*)  (* 0.35 (((L 'abs) 'max) 'item)))
                      *vu-right* (+ (* 0.65 *vu-right*) (* 0.35 (((R 'abs) 'max) 'item))))
                ;; Scope trace (160 samples)
                (let ((pts ((m 'slice 0 0 160) '->list)))
                  (let sl ((i 0) (xs pts))
                    (when (and (< i 160) (pair? xs))
                      (vector-set! *scope-buf* i (car xs))
                      (sl (+ i 1) (cdr xs)))))
                ;; 24-band live FFT harmonic spectrum bars (covers ~90 Hz .. ~4.5 kHz)
                (let* ((spec (fft-rfft m 0))
                       (re   (tensor-real spec))
                       (im   (tensor-imag spec))
                       (mag  ((sqrt (+ (* re re) (* im im) 1e-10)) '->list))
                       (mv   (list->vector mag)))
                  (let bl ((b 0))
                    (when (< b 24)
                      (let* ((idx0 (+ 1 (* b 2)))
                             (idx1 (min 255 (+ idx0 2)))
                             (pk   (max (vector-ref mv idx0) (vector-ref mv idx1)))
                             (norm (clamp (/ (log (+ 1.0 (* 0.14 pk))) 3.4) 0.0 1.0)))
                        (vector-set! *spec-bars* b (+ (* 0.65 (vector-ref *spec-bars* b)) (* 0.35 norm))))
                      (bl (+ b 1)))))))
            (loop (+ iters 1))))))))

;; ==================== Front Panel Geometry & Keyboard ====================

(define *W* 1360)
(define *H* 792)

;; Left expression column: Pitch wheel + Breath/Bow Expression fader
(define *PW-X* 44)  (define *PW-Y* 576) (define *PW-W* 50) (define *PW-H* 156)
(define *EX-X* 126) (define *EX-Y* 576) (define *EX-W* 50) (define *EX-H* 156)

;; 37-Key Keyboard (C3=48 .. C6=84, 22 white keys)
(define *KB-X0* 238)
(define *KB-Y0* 540)
(define *KB-NW* 22)
(define *KB-KW* 49.8) ;; 22 * 49.8 = 1095.6 -> 238..1333
(define *KB-KH* 224)

(define *c-white-semis* '#(0 2 4 5 7 9 11))
(define (kb-white->midi i) (+ 48 (* 12 (quotient i 7)) (vector-ref *c-white-semis* (modulo i 7))))
(define (kb-has-black? i)
  (let ((m (modulo i 7)))
    (and (< i (- *KB-NW* 1)) (or (= m 0) (= m 1) (= m 3) (= m 4) (= m 5)))))

;; ==================== Drawing Routines ====================

(define (family-accent)
  (cond ((eq? *active-engine* 'woodwind) "#48c78e")
        ((eq? *active-engine* 'brass)    "#f0b840")
        (else                            "#e68a45")))

(define (draw-card c x y w h title accent)
  (c 'draw-rect x y w h "#181d25" "#3c4656" 1.6)
  (c 'draw-rect x y w 22 "#11151b" "#3c4656" 1.0)
  (c 'draw-rect x y 4 22 accent #f 0.0)
  (c 'draw-text (+ x 11) (+ y 15) title "#e8eef5" 8.8))

(define (draw-knob c k selected?)
  (let* ((cx  (k-x k)) (cy (k-y k)) (r (k-r k))
         (u   (k-u k)) (col (k-col k))
         (lbl (k-label k)) (val (k-fmt k))
         (ang (+ (* 0.75 *pi*) (* u 1.5 *pi*))))
    ;; Tick ring
    (let loop ((i 0))
      (when (<= i 10)
        (let* ((a  (+ (* 0.75 *pi*) (* (/ i 10.0) 1.5 *pi*)))
               (r1 (+ r 3)) (r2 (+ r (if (= (modulo i 5) 0) 7.5 5))))
          (c 'draw-line (+ cx (* r1 (cos a))) (+ cy (* r1 (sin a)))
                        (+ cx (* r2 (cos a))) (+ cy (* r2 (sin a)))
                        (if (= (modulo i 5) 0) "#b0bccb" "#4e5868") 1.3))
        (loop (+ i 1))))
    (c 'draw-circle (+ cx 1.5) (+ cy 2.0) (+ r 1) "#00000077" #f 0.0)
    (c 'draw-circle cx cy r "#12151a" (if selected? "#ffcf40" col) (if selected? 2.2 1.6))
    (c 'draw-circle cx cy (* r 0.68) "#242b36" "#101318" 1.0)
    (c 'draw-line (+ cx (* (* r 0.25) (cos ang))) (+ cy (* (* r 0.25) (sin ang)))
                  (+ cx (* (- r 2.0)  (cos ang))) (+ cy (* (- r 2.0)  (sin ang)))
                  "#ffffff" 2.2)
    (c 'draw-text (- cx (* (string-length lbl) 3.1)) (+ cy r 16) lbl "#e4ebf4" 7.8)
    (c 'draw-text (- cx (* (string-length val) 2.7)) (+ cy r 27) val "#8e9bb0" 7.2)))

;; Shared instrument-selector button layout: (preset-idx x y w h accent)
(define *inst-btn-rects*
  (list
    ;; Woodwinds Row A (y=58..84)
    (list 0  36  58  98 25 "#48c78e")
    (list 1 140  58  98 25 "#48c78e")
    (list 2 244  58  98 25 "#48c78e")
    ;; Woodwinds Row B — Double Reeds (y=88..113)
    (list 3  36  88 150 25 "#48c78e")
    (list 4 192  88 150 25 "#48c78e")
    ;; Brass Row (y=136..163)
    (list 5  36 136  98 27 "#f0b840")
    (list 6 140 136  98 27 "#f0b840")
    (list 7 244 136  98 27 "#f0b840")
    ;; Strings Row (y=186..213)
    (list 8  36 186  98 27 "#e68a45")
    (list 9 140 186  98 27 "#e68a45")
    (list 10 244 186 98 27 "#e68a45")))

(define (draw-instrument-grid c)
  (draw-card c 26 18 330 208 "ACOUSTIC INSTRUMENT FAMILIES" (family-accent))
  (c 'draw-text 36 52  "WOODWINDS" "#48c78e" 7.6)
  (c 'draw-text 36 130 "BRASS"     "#f0b840" 7.6)
  (c 'draw-text 36 180 "STRINGS"   "#e68a45" 7.6)
  (for-each
    (lambda (b)
      (let* ((pi   (list-ref b 0))
             (bx   (list-ref b 1)) (by (list-ref b 2))
             (bw   (list-ref b 3)) (bh (list-ref b 4))
             (fcol (list-ref b 5))
             (sn   (cadr (vector-ref *presets* pi)))
             (sel? (= pi *cur-preset-idx*)))
        (c 'draw-rect bx by bw bh (if sel? "#273446" "#13171e") (if sel? fcol "#3c4656") (if sel? 2.0 1.0))
        (c 'draw-text (+ bx 8) (+ by (* bh 0.68)) sn (if sel? "#ffffff" "#b4c0d0") 8.0)))
    *inst-btn-rects*))

(define (draw-waveguide-diagram c)
  (let ((acc (family-accent))
        (wwm (mod-ww 'mode)))
    (draw-card c 368 18 578 208 "PHYSICAL WAVEGUIDE ARCHITECTURE (LIVE MODULAR RACK)" acc)
    ;; 4 Physical Blocks connected by glowing acoustic arrows
    (let* ((exc-t (cond ((eq? *active-engine* 'woodwind)
                         (cond ((eq? wwm 'flute) "AIR-JET")
                               ((or (eq? wwm 'oboe) (eq? wwm 'oboe-damore)) "DOUBLE REED")
                               (else "SINGLE REED")))
                        ((eq? *active-engine* 'brass)    "LIP VALVE")
                        ((eq? *active-engine* 'bowed)    "BOW HAIR")
                        (else                            "PLUCK IMP.")))
           (exc-s (cond ((eq? *active-engine* 'woodwind)
                         (cond ((eq? wwm 'flute) "Laminar Jet + Chiff")
                               ((eq? wwm 'oboe) "Stiff Cane Blades")
                               ((eq? wwm 'oboe-damore) "Soft Cane Blades")
                               (else "Breath + Chiff")))
                        ((eq? *active-engine* 'brass)    "2nd-Order Spring")
                        ((eq? *active-engine* 'bowed)    "Stick-Slip Table")
                        (else                            "Noise Burst")))
           (wg-t  (cond ((eq? *active-engine* 'woodwind)
                         (cond ((eq? wwm 'clarinet) "CYLIND. BORE")
                               ((eq? wwm 'sax) "CONICAL BORE")
                               ((eq? wwm 'oboe) "NARROW CONE")
                               ((eq? wwm 'oboe-damore) "LIEBESFUSS")
                               (else "FLUTE TUBE")))
                        ((eq? *active-engine* 'brass)    "FLARED BELL")
                        ((eq? *active-engine* 'bowed)    "SPLIT STRING")
                        (else                            "KARPLUS STR.")))
           (wg-s  (cond ((eq? *active-engine* 'woodwind)
                         (cond ((eq? wwm 'oboe) "Nasal Bell Formant")
                               ((eq? wwm 'oboe-damore) "Pear Bulb-Bell Cone")
                               (else "Odd / Full Harm.")))
                        ((eq? *active-engine* 'brass)    "Bell Reflection")
                        ((eq? *active-engine* 'bowed)    "Nut + Bridge WG")
                        (else                            "Delay Resonator")))
           (bdy-s (format "Body: ~a" (mod-body 'body-kind)))
           (boxes (list (list 386  exc-t exc-s acc)
                        (list 524  wg-t  wg-s  acc)
                        (list 662  "BODY SVF" bdy-s "#c97b3a")
                        (list 800  "HALL FX" "Stereo Reverb" "#9b89d4"))))
      ;; Connecting pipes
      (c 'draw-line 506 106 524 106 acc 2.4)
      (c 'draw-line 644 106 662 106 acc 2.4)
      (c 'draw-line 782 106 800 106 "#9b89d4" 2.4)
      (for-each
        (lambda (b)
          (let ((bx (car b)) (t1 (cadr b)) (t2 (caddr b)) (bc (cadddr b)))
            (c 'draw-rect bx 64 120 84 "#11151b" bc 1.8)
            (c 'draw-text (+ bx 10) 94 t1 "#ffffff" 8.5)
            (c 'draw-text (+ bx 10) 116 t2 "#94a3b8" 7.4)))
        boxes))
    ;; Live Physics Telemetry Footer (Active Note, Frequency, Breath/Bow bar, MIDI LED)
    (let* ((note (or *kb-active-midi* 60))
           (hz   (* (midi->hz note) (expt 2.0 *oct-shift*)))
           (midi-on? (> *midi-led-ticks* 0)))
      (c 'draw-rect 386 168 534 44 "#11151b" "#323b49" 1.2)
      (c 'draw-text 398 186 (format "ACTIVE: ~a  (~a Hz)" (car (vector-ref *presets* *cur-preset-idx*))
                                    (inexact->exact (round hz))) "#e8eef5" 8.2)
      (c 'draw-circle 404 201 4.5 (if midi-on? "#39f584" "#163022") "#607068" 1.0)
      (c 'draw-text 414 204
                    (if (> (string-length *midi-last-msg*) 0)
                        (format "MIDI IN: ~a  (CC1=Vib, CC2/11=Breath/Bow, CC71=Emb, CC74=Bright)" *midi-last-msg*)
                        "MIDI IN READY  (Notes, PitchBend, CC1=Vib, CC2/11=Breath/Bow, CC74=Bright)")
                    (if midi-on? "#6affaa" "#8292a8") 7.3))))

(define (draw-analyzers c)
  (draw-card c 958 18 376 208 "WAVEFORM & HARMONIC SPECTRUM" (family-accent))
  ;; Top: CRT Time-Domain Waveform
  (let* ((sx 968) (sy 46) (sw 356) (sh 80) (mid (+ sy (/ sh 2.0))))
    (c 'draw-rect sx sy sw sh "#09140e" "#2c3a32" 1.4)
    (c 'draw-line sx mid (+ sx sw) mid "#153624" 1.0)
    (let ((pts (let loop ((i 0) (acc '()))
                 (if (>= i 160) (reverse acc)
                     (loop (+ i 1)
                           (cons (list (+ sx (* (/ i 159.0) sw))
                                       (- mid (* (clamp (vector-ref *scope-buf* i) -1.0 1.0) (- (/ sh 2.0) 5))))
                                 acc))))))
      (c 'draw-polyline pts "#42f584" 1.7)))
  ;; Bottom: 24-Band Harmonic Spectrum Bars
  (let ((bx0 968) (by0 134) (bw 356) (bh 82))
    (c 'draw-rect bx0 by0 bw bh "#0b1018" "#2a3444" 1.4)
    (let ((col (family-accent)))
      (let loop ((i 0))
        (when (< i 24)
          (let* ((v  (vector-ref *spec-bars* i))
                 (h  (* v (- bh 10)))
                 (px (+ bx0 6 (* i 14.4))))
            (c 'draw-rect px (+ by0 bh -4 (- h)) 10.5 h col #f 0.0))
          (loop (+ i 1)))))))

;; Shared Acoustic Body cross-breed selector layout (10 models in clean 4+4+2 rows)
(define *body-btn-rects*
  (list
    (list 'violin      "Violin"   740 404 64 25)
    (list 'cello       "Cello"    810 404 64 25)
    (list 'guitar      "Guitar"   880 404 64 25)
    (list 'clarinet    "Clarinet" 950 404 64 25)
    (list 'sax         "Sax"      740 435 64 25)
    (list 'flute       "Flute"    810 435 64 25)
    (list 'oboe        "Oboe"     880 435 64 25)
    (list 'oboe-damore "d'Amore"  950 435 64 25)
    (list 'trumpet     "Trumpet"  740 466 64 25)
    (list 'horn        "Horn"     810 466 64 25)))

(define (draw-body-selector c)
  ;; Interactive Acoustic Body cross-breed selector inside Section 3 (bottom half)
  (let ((cur (mod-body 'body-kind)))
    (c 'draw-text 742 394 "BODY RESONATOR MODEL (CROSS-BREEDABLE):" "#94a3b8" 7.3)
    (for-each
      (lambda (b)
        (let* ((sym (list-ref b 0)) (lbl (list-ref b 1))
               (bx  (list-ref b 2)) (by  (list-ref b 3))
               (bw  (list-ref b 4)) (bh  (list-ref b 5))
               (sel? (eq? cur sym)))
          (c 'draw-rect bx by bw bh (if sel? "#4d321c" "#12161d") (if sel? "#e68a45" "#3c4656") (if sel? 1.6 1.0))
          (c 'draw-text (+ bx 7) (+ by 16) lbl (if sel? "#ffffff" "#9eb0c6") 7.5)))
      *body-btn-rects*)))

(define (draw-output-extras c)
  ;; Stereo VU bars & Pluck/Tongue impulse button inside Section 4
  (c 'draw-rect 1188 410 130 34 "#2f2238" "#9b89d4" 1.5)
  (c 'draw-text 1202 431 "PLUCK / TONGUE" "#f0e6ff" 8.0)
  (c 'draw-text 1188 466 "L" "#94a3b8" 7.5)
  (c 'draw-rect 1200 458 118 10 "#0e1218" "#3a4454" 1.0)
  (c 'draw-rect 1201 459 (* 116 (clamp *vu-left* 0.0 1.0)) 8 "#48c78e" #f 0.0)
  (c 'draw-text 1188 482 "R" "#94a3b8" 7.5)
  (c 'draw-rect 1200 474 118 10 "#0e1218" "#3a4454" 1.0)
  (c 'draw-rect 1201 475 (* 116 (clamp *vu-right* 0.0 1.0)) 8 "#48c78e" #f 0.0))

(define (draw-wheel-or-fader c x y w h title val bipolar? accent)
  (c 'draw-text (+ x (/ (- w (* (string-length title) 5.5)) 2.0)) (- y 7) title "#dce4ee" 7.8)
  (c 'draw-rect x y w h "#0d1117" "#4c5666" 1.5)
  (let* ((u  (if bipolar? (* 0.5 (+ 1.0 val)) val))
         (ny (+ y (- h 14) (- (* u (- h 28))))))
    (when (not bipolar?)
      (c 'draw-rect (+ x 6) ny (- w 12) (- (+ y h -6) ny) accent #f 0.0))
    (when bipolar?
      (let ((mid (+ y (/ h 2.0))))
        (c 'draw-line (- x 3) mid (+ x 3) mid "#ffcf40" 1.5)
        (c 'draw-line (+ x w -3) mid (+ x w 3) mid "#ffcf40" 1.5)))
    (c 'draw-rect (+ x 4) (- ny 6) (- w 8) 12 "#d0d8e2" "#11151b" 1.3)))

(define (draw-keyboard c)
  (let loop ((i 0))
    (when (< i *KB-NW*)
      (let* ((kx (+ *KB-X0* (* i *KB-KW*)))
             (m  (kb-white->midi i))
             (act? (and *kb-active-midi* (= *kb-active-midi* m))))
        (c 'draw-rect kx *KB-Y0* (- *KB-KW* 1.5) *KB-KH*
                      (if act? (family-accent) "#f4f1ea") "#242830" 1.2)
        (when (= (modulo m 12) 0)
          (c 'draw-text (+ kx 15) (+ *KB-Y0* *KB-KH* -12)
                        (format "C~a" (- (quotient m 12) 1)) "#5a6270" 8.5)))
      (loop (+ i 1))))
  (let loop ((i 0))
    (when (< i *KB-NW*)
      (when (kb-has-black? i)
        (let* ((bx (+ *KB-X0* (* (+ i 1) *KB-KW*) -16))
               (m  (+ (kb-white->midi i) 1))
               (act? (and *kb-active-midi* (= *kb-active-midi* m))))
          (c 'draw-rect bx *KB-Y0* 30 136 (if act? (family-accent) "#14181e") "#080a0e" 1.3)
          (c 'draw-rect (+ bx 4) (+ *KB-Y0* 6) 22 118 (if act? "#ffe082" "#232a36") #f 0.0)))
      (loop (+ i 1)))))

(define (redraw-panel! c)
  (c 'clear "#101318")
  (c 'draw-rect 10 8 (- *W* 20) (- *H* 16) "#141820" "#6e5a36" 2.5)

  ;; Top row: Instrument grid, Live Waveguide Physics diagram, Waveform + FFT Spectrum
  (draw-instrument-grid c)
  (draw-waveguide-diagram c)
  (draw-analyzers c)

  ;; Middle row: 4 Modular Physical Control Sections
  (draw-card c 26   238 330 280 "EXCITER & ARTICULATION" (family-accent))
  (draw-card c 368  238 346 280 "WAVEGUIDE PHYSICS" (family-accent))
  (draw-card c 726  238 304 280 "ACOUSTIC BODY RESONATOR" "#c97b3a")
  (draw-card c 1042 238 292 280 "CONCERT HALL & OUTPUT" "#9b89d4")
  (draw-body-selector c)
  (draw-output-extras c)

  (let loop ((i 0))
    (when (< i (vector-length *knobs*))
      (let ((k (vector-ref *knobs* i)))
        (draw-knob c k (and *drag-knob* (eq? *drag-knob* k))))
      (loop (+ i 1))))

  ;; Bottom row: Expression Wheels + 37-Key Keyboard
  (draw-card c 26 530 198 244 "EXPRESSION" (family-accent))
  (let ((pv (((mod-wheels 'param 'pitch) 'detach) 'item))
        (eu (k-u (find-knob 'expr))))
    (draw-wheel-or-fader c *PW-X* *PW-Y* *PW-W* *PW-H* "PITCH" pv #t (family-accent))
    (draw-wheel-or-fader c *EX-X* *EX-Y* *EX-W* *EX-H* "BREATH" eu #f (family-accent)))
  (c 'draw-text 38 756 "CC2/11 = Breath/Bow" "#7e8ca0" 7.3)

  (c 'draw-rect (- *KB-X0* 4) (- *KB-Y0* 4) (+ (* *KB-NW* *KB-KW*) 8) (+ *KB-KH* 8) "#0c0f14" "#4a5464" 1.8)
  (draw-keyboard c))

;; ==================== Hit-Testing & Interaction ====================

(define *drag-knob* #f)
(define *drag-start-y* 0.0)
(define *drag-start-u* 0.0)
(define *drag-ctrl* #f) ;; 'pitch | 'expr | #f
(define *drag-kbd?* #f)

(define (hit-knob x y)
  (let loop ((i 0))
    (if (>= i (vector-length *knobs*)) #f
        (let* ((k (vector-ref *knobs* i))
               (dx (- x (k-x k))) (dy (- y (k-y k))) (r (+ (k-r k) 8)))
          (if (<= (+ (* dx dx) (* dy dy)) (* r r)) k (loop (+ i 1)))))))

(define (hit-keyboard x y)
  (if (and (>= x *KB-X0*) (< x (+ *KB-X0* (* *KB-NW* *KB-KW*)))
           (>= y *KB-Y0*) (< y (+ *KB-Y0* *KB-KH*)))
      (let ((bh (if (< y (+ *KB-Y0* 136))
                    (let loop ((i 0))
                      (cond ((>= i *KB-NW*) #f)
                            ((and (kb-has-black? i)
                                  (>= x (+ *KB-X0* (* (+ i 1) *KB-KW*) -16))
                                  (<  x (+ *KB-X0* (* (+ i 1) *KB-KW*) 14)))
                             (+ (kb-white->midi i) 1))
                            (else (loop (+ i 1)))))
                    #f)))
        (if bh bh
            (let ((wi (inexact->exact (floor (/ (- x *KB-X0*) *KB-KW*)))))
              (if (and (>= wi 0) (< wi *KB-NW*)) (kb-white->midi wi) #f))))
      #f))

;; ==================== Qt 6 Application Window ====================

(define app (Application))
(define win (Window "LiTorch Physical Modeling Acoustic Synth — Woodwinds, Brass & Strings" 1384 856))
(define root (VBox))
(win 'set-layout! root)

(define topbar (HBox))
(define lbl-app   (Label "PHYSICAL SYNTH"))
(define cb-preset (ComboBox))
(let loop ((i 0))
  (when (< i (vector-length *presets*))
    (cb-preset 'add-item! (car (vector-ref *presets* i)))
    (loop (+ i 1))))

(define lbl-midi  (Label "MIDI In:"))
(define cb-midi   (ComboBox))
(cb-midi 'add-item! "Virtual Port Only")
(cb-midi 'add-item! "All External MIDI")
(setq *midi-port-list* (midi-list-external-sources))
(for-each (lambda (p) (cb-midi 'add-item! (format "~a:~a ~a" (car p) (cadr p) (caddr p)))) *midi-port-list*)

(define cb-mch (ComboBox))
(cb-mch 'add-item! "Ch: Omni")
(for* (ch 1 17) (cb-mch 'add-item! (format "Ch: ~a" ch)))
(cb-mch 'set-current-index! (clamp *midi-ch* 0 16))

(define btn-mscan (Button "Scan MIDI"))
(define btn-demo  (Button "Demo Phrase: OFF"))
(define btn-audio (Button "Audio: ON"))
(define lbl-stat  (Label "Pick Woodwind / Brass / String | Play keyboard or MIDI (CC2/11=Breath/Bow)"))

(topbar 'add lbl-app)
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

(cb-preset 'on-change
  (lambda (idx _txt)
    (load-preset! idx)
    (lbl-stat 'set-text! (format "Instrument: ~a" (car (vector-ref *presets* idx))))
    (redraw-panel! panel)))

(cb-midi 'on-change
  (lambda (idx _txt)
    (midi-disconnect-all!)
    (cond
      ((= idx 0) (lbl-stat 'set-text! "MIDI In: Virtual port LiTorch-Physical (patch via qpwgraph/aconnect)"))
      ((= idx 1) (lbl-stat 'set-text! (format "MIDI In: Connected all ~a external MIDI source(s)" (midi-connect-all-external!))))
      (else
       (let ((pi (- idx 2)))
         (when (and (>= pi 0) (< pi (length *midi-port-list*)))
           (let ((p (list-ref *midi-port-list* pi)))
             (midi-connect-source! (car p) (cadr p))
             (lbl-stat 'set-text! (format "MIDI In connected: ~a:~a (~a)" (car p) (cadr p) (caddr p))))))))))

(cb-mch 'on-change (lambda (idx _txt) (setq *midi-ch* idx)))

(btn-mscan 'on-click
  (lambda ()
    (let ((cnt 0))
      (midi-disconnect-all!)
      (for-each (lambda (p)
                  (when (not (string=? (caddr p) "Midi Through"))
                    (when (midi-connect-source! (car p) (cadr p)) (setq cnt (+ cnt 1)))))
                (midi-list-external-sources))
      (lbl-stat 'set-text! (if (> cnt 0)
                               (format "Connected ~a hardware MIDI controller(s)!" cnt)
                               (format "Connected ~a external MIDI source(s)." (midi-connect-all-external!)))))))

(btn-demo 'on-click
  (lambda ()
    (setq *demo-playing?* (not *demo-playing?*))
    (if *demo-playing?* (mod-ks 'start!) (mod-ks 'stop!))
    (btn-demo 'set-text! (if *demo-playing?* "Demo Phrase: PLAY" "Demo Phrase: OFF"))))

(btn-audio 'on-click
  (lambda ()
    (setq *audio-running?* (not *audio-running?*))
    (btn-audio 'set-text! (if *audio-running?* "Audio: ON" "Audio: MUTED"))))

(define (hit-inst-btn x y)
  (let loop ((bs *inst-btn-rects*))
    (if (null? bs) #f
        (let* ((b (car bs)) (bx (list-ref b 1)) (by (list-ref b 2)) (bw (list-ref b 3)) (bh (list-ref b 4)))
          (if (and (>= x bx) (<= x (+ bx bw)) (>= y by) (<= y (+ by bh)))
              (list-ref b 0)
              (loop (cdr bs)))))))

(define (hit-body-btn x y)
  (let loop ((bs *body-btn-rects*))
    (if (null? bs) #f
        (let* ((b (car bs)) (bx (list-ref b 2)) (by (list-ref b 3)) (bw (list-ref b 4)) (bh (list-ref b 5)))
          (if (and (>= x bx) (<= x (+ bx bw)) (>= y by) (<= y (+ by bh)))
              (list-ref b 0)
              (loop (cdr bs)))))))

(panel 'on-mouse-press
  (lambda (x y btn)
    (let ((hi (hit-inst-btn x y))
          (hb (hit-body-btn x y))
          (hk (hit-knob x y))
          (km (hit-keyboard x y)))
      (cond
        ;; 1. Instrument Family Selector Grid (11 buttons)
        (hi
         (load-preset! hi)
         (cb-preset 'set-current-index! hi))
        ;; 2. Acoustic Body Resonator cross-breed buttons (10 models)
        (hb
         (mod-body 'set-body! hb)
         (lbl-stat 'set-text! (format "Acoustic Body Resonator -> ~a" hb)))
        ;; 3. Pluck / Tongue impulse button
        ((and (>= x 1188) (<= x 1318) (>= y 410) (<= y 444))
         (mod-plkenv 'reset!)
         (mod-ks 'key-on! (or *kb-active-midi* 60) 0.95))
        ;; 4. Knobs
        (hk
         (if (= btn 2)
             (k-apply! hk (k-def hk))
             (setq *drag-knob* hk *drag-start-y* y *drag-start-u* (k-u hk))))
        ;; 5. Pitch Wheel & Breath/Bow Expression Fader
        ((and (>= x *PW-X*) (<= x (+ *PW-X* *PW-W*)) (>= y *PW-Y*) (<= y (+ *PW-Y* *PW-H*)))
         (setq *drag-ctrl* 'pitch)
         (let ((u (clamp (/ (- (+ *PW-Y* *PW-H* -14) y) (- *PW-H* 28.0)) 0.0 1.0)))
           (mod-wheels 'set-pitch! (- (* 2.0 u) 1.0))))
        ((and (>= x *EX-X*) (<= x (+ *EX-X* *EX-W*)) (>= y *EX-Y*) (<= y (+ *EX-Y* *EX-H*)))
         (setq *drag-ctrl* 'expr)
         (let ((u (clamp (/ (- (+ *EX-Y* *EX-H* -14) y) (- *EX-H* 28.0)) 0.0 1.0)))
           (set-knob! 'expr u)))
        ;; 6. 37-Key Keyboard
        (km
         (when *demo-playing?* (setq *demo-playing?* #f) (mod-ks 'stop!) (btn-demo 'set-text! "Demo Phrase: OFF"))
         (when (eq? *active-engine* 'plucked) (mod-plkenv 'reset!))
         (setq *drag-kbd?* #t *kb-active-midi* km)
         (mod-ks 'key-on! km 0.92)))
      (redraw-panel! panel))))

(panel 'on-mouse-move
  (lambda (x y _btns)
    (cond
      (*drag-knob*
       (k-apply! *drag-knob* (+ *drag-start-u* (/ (- *drag-start-y* y) 150.0)))
       (redraw-panel! panel))
      ((eq? *drag-ctrl* 'pitch)
       (let ((u (clamp (/ (- (+ *PW-Y* *PW-H* -14) y) (- *PW-H* 28.0)) 0.0 1.0)))
         (mod-wheels 'set-pitch! (- (* 2.0 u) 1.0))
         (redraw-panel! panel)))
      ((eq? *drag-ctrl* 'expr)
       (let ((u (clamp (/ (- (+ *EX-Y* *EX-H* -14) y) (- *EX-H* 28.0)) 0.0 1.0)))
         (set-knob! 'expr u)
         (redraw-panel! panel)))
      (*drag-kbd?*
       (let ((km (hit-keyboard x y)))
         (when (and km (not (equal? km *kb-active-midi*)))
           (when (eq? *active-engine* 'plucked) (mod-plkenv 'reset!))
           (setq *kb-active-midi* km)
           (mod-ks 'key-on! km 0.92)
           (redraw-panel! panel)))))))

(panel 'on-mouse-release
  (lambda (x y _btn)
    (when *drag-knob* (setq *drag-knob* #f))
    (when *drag-ctrl*
      (when (eq? *drag-ctrl* 'pitch) (mod-wheels 'set-pitch! 0.0))
      (setq *drag-ctrl* #f))
    (when *drag-kbd?*
      (setq *drag-kbd?* #f)
      (when *kb-active-midi*
        (mod-ks 'key-off! *kb-active-midi*)
        (setq *kb-active-midi* #f)))
    (redraw-panel! panel)))

;; QWERTY Keyboard -> 37-Key Keyboard
(define *qwerty-midi*
  '((z . 48) (s . 49) (x . 50) (d . 51) (c . 52) (v . 53) (g . 54) (b . 55) (h . 56) (n . 57) (j . 58) (m . 59)
    (q . 60) (|2| . 61) (w . 62) (|3| . 63) (e . 64) (r . 65) (|5| . 66) (t . 67) (|6| . 68) (y . 69) (|7| . 70) (u . 71) (i . 72)))

(panel 'on-key-press
  (lambda (ksym)
    (let ((hit (assq ksym *qwerty-midi*)))
      (when hit
        (when *demo-playing?* (setq *demo-playing?* #f) (mod-ks 'stop!) (btn-demo 'set-text! "Demo Phrase: OFF"))
        (when (eq? *active-engine* 'plucked) (mod-plkenv 'reset!))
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

(midi-auto-connect-startup!)
(load-preset! *init-pre*)
(cb-preset 'set-current-index! *cur-preset-idx*)
(redraw-panel! panel)

;; ==================== Smoke-Test vs Live Interactive Run ====================

(if *smoke?*
    (begin
      (println "=== Physical Modeling Acoustic Synth Smoke Test ===")
      (setq *demo-playing?* #t)
      ;; Test all 11 instruments across Woodwinds (0..4), Brass (5..7), Strings (8..10)!
      (for* (p 0 (vector-length *presets*))
        (load-preset! p)
        (audio-tick!)
        (audio-tick!)
        (println (format "  [~a] ~a OK | VU L=~a R=~a"
                         (list-ref (vector-ref *presets* p) 2)
                         (car (vector-ref *presets* p))
                         (fmt2 *vu-left*) (fmt2 *vu-right*))))
      ;; Test real ALSA Sequencer MIDI loopback (Note On + CC#2 Breath + CC#74 Bright + Note Off)
      (when (and *has-music* *midi-in*)
        (setq *demo-playing?* #f)
        (load-preset! 4) ;; Oboe d'amore
        (let ((mout (MidiOut "TestPhysicalSender" "Out")))
          (mout 'connect-to! *midi-in* 0)
          (mout 'note-on! 0 'A4 110)
          (mout 'cc! 0 2 108)
          (mout 'cc! 0 74 100)
          (let ((ev0 (*midi-in* 'read 300)))
            (when (pair? ev0) (handle-midi-event! ev0)))
          (audio-tick!)
          (audio-tick!)
          (assert-equal *kb-active-midi* 69 "Physical Synth MIDI In received A4 (MIDI 69)")
          (assert (> *midi-led-ticks* 0) "Physical Synth MIDI LED active")
          (println (format "  MIDI Loopback OK | ActiveKey=~a | Expr=~a | LastMsg=~a"
                           *kb-active-midi* (fmt2 *expr-level*) *midi-last-msg*))
          (redraw-panel! panel)
          (panel 'save! *shot-path*)
          (mout 'note-off! 0 'A4 0)
          (audio-tick!)))
      (println (format "  Saved Physical Synth screenshot -> ~a" *shot-path*))
      (when *audio-out* (*audio-out* 'close!))
      (println "=== PHYSICAL MODELING SYNTH SMOKE TEST PASSED ==="))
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
      (println "Physical Modeling Acoustic Synth running! (Woodwinds, Brass & Strings + Live MIDI)")
      (app 'run)
      (ui-timer 'stop!)
      (when *audio-out* (*audio-out* 'close!))))
