;; tests/test_minimoog_modules.scm — Unit & Autograd Tests for Minimoog Model D Modular Modules

(println "=== Running test_minimoog_modules.scm ===")
(import "modular")

(define sr 48000.0)

;; 1. MinimoogOsc: 6-position range (LO/32'/16'/8'/4'/2'), Sharktooth/Saw/Pulses, Osc 3 LFO mode
(let* ((o1 (MinimoogOsc 2 1 0.0 #f sr))  ;; 16' Sharktooth
       (o2 (MinimoogOsc 3 2 0.08 #f sr)) ;; 8' Saw slightly detuned
       (o3 (MinimoogOsc 0 0 0.0 #t sr))  ;; LO Triangle LFO
       (r1 (o1 'process '() 512))
       (r2 (o2 'process '() 512))
       (r3 (o3 'process '() 512)))
  (assert-equal ((cdr (assq 'out r1)) 'shape) '(512) "MinimoogOsc Osc 1 shape")
  (assert (> ((((cdr (assq 'out r1)) 'abs) 'max) 'item) 0.5) "MinimoogOsc Sharktooth audible")
  (assert (> ((((cdr (assq 'out r2)) 'abs) 'max) 'item) 0.5) "MinimoogOsc Saw audible")
  (o3 'set-kbd-track! #f)
  (assert (not (o3 'kbd-track?)) "Osc 3 keyboard tracking toggle"))

;; 2. MinimoogMixer: 5 channels, per-channel ON/OFF switches, CP3 overdrive & Overload LED telemetry
(let* ((mx (MinimoogMixer 0.9 0.9 0.0 0.8 0.2 1.5))
       (s1 (tensor-full '(256) 0.8 'dtype 'float32))
       (s2 (tensor-full '(256) 0.8 'dtype 'float32)))
  (mx 'set-on! 'in1 #t)
  (mx 'set-on! 'in2 #t)
  (mx 'set-on! 'ext #t)
  (let ((r (mx 'process (list (cons 'in1 s1) (cons 'in2 s2) (cons 'ext s1)) 256)))
    (assert (> (mx 'overload-level) 1.5) "MinimoogMixer triggers overload telemetry when driven hot")
    (assert (<= ((((cdr (assq 'out r)) 'abs) 'max) 'item) 1.0) "CP3 soft-clipper bounds output within [-1, 1]")))

;; 3. MoogContour: 3-knob ASD with Decay-Release switch ON vs OFF + BPTT autograd
(let* ((gate (tensor-cat (list (tensor-ones '(512) 'dtype 'float32)
                               (tensor-zeros '(1024) 'dtype 'float32)) 0))
       (c-on  (MoogContour 0.003 0.20 0.75 #t sr))
       (c-off (MoogContour 0.003 0.20 0.75 #f sr))
       (y-on  (cdr (assq 'out (c-on  'process (list (cons 'gate gate)) 1536))))
       (y-off (cdr (assq 'out (c-off 'process (list (cons 'gate gate)) 1536))))
       (tail-on  ((y-on  'select 0 1100) 'item))
       (tail-off ((y-off 'select 0 1100) 'item)))
  (assert (> tail-on (* 5.0 tail-off)) "DECAY switch ON sustains release tail; OFF snaps shut")
  (let ((loss ((y-on 'pow 2) 'mean)))
    (loss 'backward!)
    (assert (tensor? ((c-on 'param 'decay) 'grad)) "MoogContour decay receives BPTT gradient")))

;; 4. PitchModWheels & ToneReference (A-440)
(let* ((wh (PitchModWheels 2.0 sr))
       (a4 (ToneReference 440.0 0.4 sr)))
  (wh 'set-pitch! 1.0)
  (wh 'set-mod! 0.75)
  (let* ((rw (wh 'process '() 512))
         (pv ((cdr (assq 'pitch-voct rw)) 'select 0 511))
         (mv ((cdr (assq 'mod rw)) 'select 0 511)))
    (assert (> (pv 'item) 0.14) "Pitch wheel +1 bends up ~+2 semitones (+0.167 V/Oct)")
    (assert (> (mv 'item) 0.65) "Mod wheel outputs smooth CV"))
  (assert (< ((((cdr (assq 'out (a4 'process '() 256))) 'abs) 'max) 'item) 1e-6) "A-440 silent when OFF")
  (a4 'set-enabled! #t)
  (assert (> ((((cdr (assq 'out (a4 'process '() 256))) 'abs) 'max) 'item) 0.35) "A-440 outputs 440 Hz tone when ON"))

;; 5. Full Minimoog Model D Rack Signal Chain + Reverse-Mode Autograd
(let* ((rk   (Rack sr))
       (o1   (rk 'add! 'o1   (MinimoogOsc 2 2 0.0 #f sr)))
       (o2   (rk 'add! 'o2   (MinimoogOsc 3 1 0.06 #f sr)))
       (mix  (rk 'add! 'mix  (MinimoogMixer 0.85 0.75 0.0 0.0 0.0 1.5)))
       (flt  (rk 'add! 'flt  (LadderFilter 650.0 0.55 1.8 sr)))
       (feg  (rk 'add! 'feg  (MoogContour 0.004 0.18 0.35 #t sr)))
       (aeg  (rk 'add! 'aeg  (MoogContour 0.003 0.22 0.70 #t sr)))
       (vca  (rk 'add! 'vca  (VCA 0.9 0.0 #f))))
  (rk 'patch! 'o1  'out 'mix 'in1 1.0)
  (rk 'patch! 'o2  'out 'mix 'in2 1.0)
  (rk 'patch! 'mix 'out 'flt 'in  1.0)
  (rk 'patch! 'feg 'out 'flt 'cutoff 1.8)
  (rk 'patch! 'flt 'out 'vca 'in  1.0)
  (rk 'patch! 'aeg 'out 'vca 'cv  1.0)
  (let* ((ext (list (cons 'feg (list (cons 'gate 1.0)))
                    (cons 'aeg (list (cons 'gate 1.0)))))
         (y   (rk 'render-out 1024 'vca 'out ext))
         (rms (sqrt (+ (((* y y) 'mean) 'item) 1e-12))))
    (assert (> rms 0.05) "Full Minimoog Model D Rack produces rich audio")
    (let ((loss ((y 'pow 2) 'mean)))
      (loss 'backward!)
      (assert (tensor? ((flt 'param 'cutoff-voct) 'grad)) "Minimoog LadderFilter receives autograd gradient"))))

(println "=== ALL test_minimoog_modules.scm PASSED! ===")
