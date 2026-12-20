;; examples/music-audio/modular_demo.scm — Differentiable Eurorack Modular Synthesizer Demo
;;
;; Demonstrates `lib/modular.scm`:
;;   1. Generative West-Coast / Eurorack Patch:
;;      Clock -> SampleAndHold (sampling Noise) -> Quantizer (minor-pentatonic)
;;      -> SlewLimiter -> VCO -> Wavefolder + RingMod -> SVF (modulated by LFO)
;;      -> VCA (shaped by ADSR) -> DelayFX -> ReverbFX
;;   2. Differentiable Eurorack Sound Matching (DDSP Inverse Synthesis):
;;      Recovers unknown LadderFilter cutoff/resonance/drive, ADSR sustain, AND
;;      a learnable patch-cable attenuverter depth from a target audio clip via
;;      PyTorch Adam + Multi-Scale STFT loss!
;;   3. Optional live PipeWire/ALSA playback (`--play`), WAV export (`--wav`),
;;      or live MIDI-to-CV modular synth (`--midi`).
;;
;; Usage:
;;   ./litorch examples/music-audio/modular_demo.scm          ; run patch + differentiable sound matching
;;   ./litorch examples/music-audio/modular_demo.scm --play   ; also play generative patch live via PipeWire/ALSA
;;   ./litorch examples/music-audio/modular_demo.scm --wav    ; also write /tmp/modular_generative.wav
;;   ./litorch examples/music-audio/modular_demo.scm --midi   ; live MIDI-to-CV playable Eurorack patch

(import "modular")

(define *play?* (and (member "--play" *args*) #t))
(define *wav?*  (and (member "--wav"  *args*) #t))
(define *midi?* (and (member "--midi" *args*) #t))

;; ==================== Demo 1: Generative West-Coast Eurorack Patch ====================

(define (build-generative-rack sr)
  (let ((rack (Rack sr)))
    (rack 'add! 'clk   (Clock 135.0 4.0 sr))              ;; 16th-note master clock
    (rack 'add! 'noise (NoiseGen 1.0 sr))                 ;; Random CV source
    (rack 'add! 'sh    (SampleAndHold))                   ;; Stepped random voltage
    (rack 'add! 'atten (Attenuverter 1.35 -0.35))         ;; Scale & transpose into 1.5-octave range
    (rack 'add! 'quant (Quantizer 'minor-pentatonic 0.0)) ;; Snap CV to C minor pentatonic
    (rack 'add! 'slew  (SlewLimiter 0.012 0.012 sr))      ;; Portamento / glide
    (rack 'add! 'vco1  (VCO 0.0 'saw 0.5 0.0 sr))         ;; Primary oscillator
    (rack 'add! 'vco2  (VCO 0.5833 'sine 0.5 0.0 sr))     ;; +7 semitones (fifth) for RingMod
    (rack 'add! 'fold  (Wavefolder 2.4 0.1 0.65))         ;; Buchla harmonic wavefolder
    (rack 'add! 'ring  (RingMod 1.2 1.0))                 ;; 4-quadrant ring modulator
    (rack 'add! 'mix   (Mixer 0.65 0.25 0.0 0.0 0.85 #t)) ;; Sum wavefolder + ring mod
    (rack 'add! 'lfo   (LFO 0.45 1.0 'sine sr))           ;; Slow filter sweep LFO
    (rack 'add! 'svf   (SVF 680.0 2.4 'lp sr))            ;; 12dB/oct Cytomic SVF
    (rack 'add! 'adsr  (ADSR 0.004 0.14 0.18 0.16 sr))    ;; Snappy percussive envelope
    (rack 'add! 'vca   (VCA 1.0 0.0 #f))                  ;; Output VCA
    (rack 'add! 'delay (DelayFX 222.0 0.42 0.32 600.0 sr));; Dotted-8th stereo-like echo
    (rack 'add! 'rev   (ReverbFX 0.72 0.28 sr))           ;; Schroeder reverb tail

    ;; Patch CV network
    (rack 'patch! 'noise 'white 'sh    'in     1.0)
    (rack 'patch! 'clk   'trig  'sh    'trig   1.0)
    (rack 'patch! 'sh    'out   'atten 'in     1.0)
    (rack 'patch! 'atten 'out   'quant 'in     1.0)
    (rack 'patch! 'quant 'out   'slew  'in     1.0)
    (rack 'patch! 'slew  'out   'vco1  'v/oct  1.0)
    (rack 'patch! 'slew  'out   'vco2  'v/oct  1.0)
    (rack 'patch! 'clk   'gate  'adsr  'gate   1.0)
    (rack 'patch! 'lfo   'uni   'svf   'cutoff 0.35)
    (rack 'patch! 'adsr  'out   'svf   'cutoff 0.55)
    ;; Patch Audio network
    (rack 'patch! 'vco1  'saw   'fold  'in     1.0)
    (rack 'patch! 'vco1  'sine  'ring  'x      1.0)
    (rack 'patch! 'vco2  'sine  'ring  'y      1.0)
    (rack 'patch! 'fold  'out   'mix   'in1    1.0)
    (rack 'patch! 'ring  'out   'mix   'in2    1.0)
    (rack 'patch! 'mix   'out   'svf   'in     1.0)
    (rack 'patch! 'svf   'lp    'vca   'in     1.0)
    (rack 'patch! 'adsr  'out   'vca   'cv     1.0)
    (rack 'patch! 'vca   'out   'delay 'in     1.0)
    (rack 'patch! 'delay 'out   'rev   'in     1.0)
    rack))

;; ==================== Demo 2: Differentiable Eurorack Inverse Synthesis ====================

(define (run-differentiable-matching!)
  (println "\n=== Differentiable Eurorack Sound Matching (PyTorch Adam + BPTT) ===")
  (define sr 12000.0)
  (define N  2048)

  (define (build-voice cutoff-hz res drive sus env-depth)
    (let ((r (Rack sr)))
      (r 'add! 'vco (VCO 0.0 'saw 0.5 0.0 sr))
      (r 'add! 'flt (LadderFilter cutoff-hz res drive sr))
      (r 'add! 'env (ADSR 0.008 0.06 sus 0.08 sr))
      (r 'add! 'vca (VCA 1.0 0.0 #f))
      (r 'patch! 'vco 'saw 'flt 'in     1.0)
      (r 'patch! 'env 'out 'flt 'cutoff env-depth #t) ;; Learnable cable attenuverter!
      (r 'patch! 'flt 'out 'vca 'in     1.0)
      (r 'patch! 'env 'out 'vca 'cv     1.0)
      r))

  (let* ((gate (tensor-cat (list (tensor-ones '(1536)) (tensor-zeros '(512))) 0))
         (ext  (list (cons 'env (list (cons 'gate gate)))))
         ;; Ground-truth target patch
         (target-rack  (build-voice 520.0 0.55 2.0 0.65 0.55))
         (target-audio (no-grad (target-rack 'render-out N 'vca 'out ext)))
         ;; Untrained student patch with very different settings
         (student-rack (build-voice 1900.0 0.15 1.1 0.30 0.15))
         (cable-gain   (list-ref (list-ref (field student-rack 'cables) 1) 4))
         (opt-params   (list ((student-rack 'module 'flt) 'param 'cutoff-voct)
                             ((student-rack 'module 'flt) 'param 'res)
                             ((student-rack 'module 'flt) 'param 'drive)
                             ((student-rack 'module 'env) 'param 'sustain)
                             cable-gain))
         (opt (optim-adam opt-params 0.07)))

    (println "Target  : cutoff=520 Hz | res=0.55 | drive=2.00 | sus=0.65 | env->cut cable=0.55")
    (for* (step 0 61)
      (student-rack 'reset!)
      (optim-zero-grad! opt)
      (let* ((pred (student-rack 'render-out N 'vca 'out ext))
             (loss (+ (multi-scale-stft-loss pred target-audio '(128 256 512))
                      (* 1.5 (((- pred target-audio) 'pow 2) 'mean)))))
        (when (= (% step 15) 0)
          (println (format "Step ~a: loss=~a | cutoff=~a Hz | res=~a | drive=~a | sus=~a | cable=~a"
                           step
                           (/ (round (* (loss 'item) 10000.0)) 10000.0)
                           (round ((student-rack 'module 'flt) 'cutoff-hz))
                           (/ (round (* ((((student-rack 'module 'flt) 'param 'res) 'detach) 'item) 100.0)) 100.0)
                           (/ (round (* ((((student-rack 'module 'flt) 'param 'drive) 'detach) 'item) 100.0)) 100.0)
                           (/ (round (* ((((student-rack 'module 'env) 'param 'sustain) 'detach) 'item) 100.0)) 100.0)
                           (/ (round (* ((cable-gain 'detach) 'item) 100.0)) 100.0))))
        (loss 'backward!)
        (optim-step! opt)))))

;; ==================== Demo 3: Live ALSA/PipeWire MIDI-to-CV Modular Mode ====================

(define (run-live-midi-modular!)
  (import "music")
  (let* ((out  (AudioOut "default" 48000 1 256 #f))
         (midi (MidiPort "LiTorchModular" "CV"))
         (sr   (out 'sample-rate))
         (rack (Rack sr))
         (m2cv (rack 'add! 'midi (MidiToCV))))
    (rack 'add! 'slew (SlewLimiter 0.015 0.015 sr))
    (rack 'add! 'vco  (VCO 0.0 'saw 0.5 0.0 sr))
    (rack 'add! 'lfo  (LFO 5.2 1.0 'sine sr))
    (rack 'add! 'flt  (LadderFilter 450.0 0.45 2.0 sr))
    (rack 'add! 'env  (ADSR 0.006 0.22 0.45 0.28 sr))
    (rack 'add! 'vca  (VCA 0.7 0.0 #f))
    (rack 'add! 'rev  (ReverbFX 0.68 0.25 sr))

    (rack 'patch! 'midi 'v/oct 'slew 'in     1.0)
    (rack 'patch! 'slew 'out   'vco  'v/oct  1.0)
    (rack 'patch! 'lfo  'sine  'vco  'pw     0.35)
    (rack 'patch! 'midi 'gate  'env  'gate   1.0)
    (rack 'patch! 'vco  'saw   'flt  'in     1.0)
    (rack 'patch! 'env  'out   'flt  'cutoff 0.75)
    (rack 'patch! 'midi 'mod   'flt  'cutoff 0.40)
    (rack 'patch! 'flt  'out   'vca  'in     1.0)
    (rack 'patch! 'env  'out   'vca  'cv     1.0)
    (rack 'patch! 'vca  'out   'rev  'in     1.0)

    (rack 'print-patch)
    (println (format "\nLive MIDI-to-CV Eurorack ready at ALSA/PipeWire port ~a:~a (Ctrl-C to exit)..."
                     (car (midi 'address)) (cadr (midi 'address))))
    (no-grad
      (let loop ()
        (for-each (lambda (ev) (m2cv 'handle-midi! ev)) (midi 'poll))
        (out 'write! (tensor-clamp (rack 'render-out (out 'period-size) 'rev 'out) -0.99 0.99))
        (loop)))))

;; ==================== Entrypoint ====================

(if *midi?*
    (run-live-midi-modular!)
    (begin
      (define gen-rack (build-generative-rack 48000.0))
      (gen-rack 'print-patch)
      (println (format "Total learnable parameters in generative rack: ~a"
                       (length (gen-rack 'parameters))))

      (when *play?*
        (println "\nPlaying 4.0 seconds of generative Eurorack patch via PipeWire/ALSA...")
        (gen-rack 'play! 'rev 'out 4.0 "default" 512))

      (when *wav?*
        (import "audio")
        (gen-rack 'reset!)
        (let ((y (no-grad (gen-rack 'render-out 96000 'rev 'out))))
          (audio-save! (tensor-clamp y -0.99 0.99) 48000 "/tmp/modular_generative.wav")
          (println "Saved /tmp/modular_generative.wav (2.0 s @ 48 kHz)")))

      (run-differentiable-matching!)))
