;; tests/test_modular.scm — Differentiable Eurorack Modular Synthesizer Test Suite

(println "=== Running test_modular.scm ===")

(import "modular")

(define sr 16000.0) ;; Fast sample rate for thorough unit & autograd tests

;; ==================== 1. Pitch / CV Utilities ====================

(assert-equal (< (abs (- (midi->voct 60) 0.0)) 1e-6) #t "C4 = 0.0 V/oct")
(assert-equal (< (abs (- (midi->voct 72) 1.0)) 1e-6) #t "C5 = +1.0 V/oct")
(assert-equal (< (abs (- (voct->hz 0.0) 261.625565)) 1e-3) #t "0.0 V/oct = 261.63 Hz")
(assert-equal (< (abs (- (hz->voct (voct->hz 0.75)) 0.75)) 1e-5) #t "hz->voct round-trip")

;; ==================== 2. Finite-Difference Gradchecks on C++17 BPTT Kernels ====================

(define (gradcheck name fn xval)
  (let* ((x1 (tensor (list xval) 'dtype 'float32 'requires-grad #t))
         (y  (fn x1)))
    (y 'backward!)
    (let* ((g-ana ((x1 'grad) 'item))
           (eps   (max 1e-3 (* 1e-3 (abs xval))))
           (yp    ((fn (tensor (list (+ xval eps)) 'dtype 'float32)) 'item))
           (ym    ((fn (tensor (list (- xval eps)) 'dtype 'float32)) 'item))
           (g-num (/ (- yp ym) (* 2.0 eps)))
           (rel   (/ (abs (- g-ana g-num)) (max 1e-4 (abs g-num)))))
      (assert-equal (< rel 2e-2) #t (format "gradcheck ~a (ana=~a num=~a)" name g-ana g-num)))))

(let* ((sig  (sin (tensor-linspace 0.0 12.0 64)))
       (gate (tensor-cat (list (tensor-ones '(32)) (tensor-zeros '(32))) 0))
       (z1   (tensor '(0.0) 'dtype 'float32))
       (z2   (tensor '(0.0 0.0) 'dtype 'float32))
       (z4   (tensor '(0.0 0.0 0.0 0.0) 'dtype 'float32))
       (zb   (tensor-zeros '(32) 'dtype 'float32)))
  (gradcheck "diff-slew(rise)"  (lambda (r) (((diff-slew gate r (tensor '(0.01)) z1 1000.0) 'pow 2) 'sum)) 0.015)
  (gradcheck "diff-svf(fc)"     (lambda (f) (((diff-svf sig f (tensor '(2.0)) z2 8000.0) 'pow 2) 'sum)) 900.0)
  (gradcheck "diff-svf(q)"      (lambda (q) (((diff-svf sig (tensor '(900.0)) q z2 8000.0) 'pow 2) 'sum)) 2.5)
  (gradcheck "diff-ladder(fc)"  (lambda (f) (((diff-ladder sig f (tensor '(0.4)) (tensor '(1.5)) z4 8000.0) 'pow 2) 'sum)) 800.0)
  (gradcheck "diff-ladder(res)" (lambda (r) (((diff-ladder sig (tensor '(800.0)) r (tensor '(1.5)) z4 8000.0) 'pow 2) 'sum)) 0.45)
  (gradcheck "diff-adsr(sus)"   (lambda (s) (((diff-adsr gate (tensor '(0.005)) (tensor '(0.01)) s (tensor '(0.01)) z2 1000.0) 'pow 2) 'sum)) 0.5)
  (gradcheck "diff-delay(d)"    (lambda (d) (((diff-delay sig d (tensor '(0.4)) zb) 'pow 2) 'sum)) 6.4)
  (gradcheck "diff-delay(fb)"   (lambda (f) (((diff-delay sig (tensor '(6.4)) f zb) 'pow 2) 'sum)) 0.45))

;; ==================== 3. CV Processors: Quantizer (STE), SampleAndHold, Slew, Sequencer ====================

;; Quantizer snaps to pentatonic scale AND preserves identity gradient via STE
(let* ((q (Quantizer 'pentatonic 0.0))
       (x (tensor '(0.04 0.18 0.36 0.62 0.78) 'dtype 'float32 'requires-grad #t))
       (outs (q 'process (list (cons 'in x)) 5))
       (y (cdr (assq 'out outs))))
  ;; 0.04*12=0.48 -> 0, 0.18*12=2.16 -> 2, 0.36*12=4.32 -> 4, 0.62*12=7.44 -> 7, 0.78*12=9.36 -> 9
  (assert-equal (< (abs (- (* ((y 'select 0 0) 'item) 12.0) 0.0)) 1e-4) #t "quantizer snaps 0.48 -> 0")
  (assert-equal (< (abs (- (* ((y 'select 0 1) 'item) 12.0) 2.0)) 1e-4) #t "quantizer snaps 2.16 -> 2")
  (assert-equal (< (abs (- (* ((y 'select 0 3) 'item) 12.0) 7.0)) 1e-4) #t "quantizer snaps 7.44 -> 7")
  ((y 'sum) 'backward!)
  (assert-equal (< (abs (- (((x 'grad) 'mean) 'item) 1.0)) 1e-5) #t "quantizer STE gradient = 1.0"))

;; SampleAndHold latches on rising trigger edge and backprops sum of held gradients to latched sample
(let* ((sh   (SampleAndHold))
       (x    (tensor '(0.1 0.2 0.8 0.3 0.4 0.5) 'dtype 'float32 'requires-grad #t))
       (trig (tensor '(0.0 0.0 1.0 0.0 0.0 0.0) 'dtype 'float32))
       (outs (sh 'process (list (cons 'in x) (cons 'trig trig)) 6))
       (y    (cdr (assq 'out outs))))
  (assert-equal (< (abs (- ((y 'select 0 5) 'item) 0.8)) 1e-5) #t "S&H holds latched value 0.8")
  ((y 'sum) 'backward!)
  ;; Samples 2, 3, 4, 5 all held x[2] => d(sum y)/dx[2] = 4.0!
  (assert-equal (< (abs (- (((x 'grad) 'select 0 2) 'item) 4.0)) 1e-5) #t "S&H exact gradient = 4.0"))

;; ==================== 4. Full Patched Generative Eurorack Graph ====================

(let ((rack (Rack sr)))
  (rack 'add! 'clk   (Clock 180.0 4.0 sr))
  (rack 'add! 'noise (NoiseGen 1.0 sr))
  (rack 'add! 'sh    (SampleAndHold))
  (rack 'add! 'quant (Quantizer 'minor-pentatonic 0.0))
  (rack 'add! 'slew  (SlewLimiter 0.008 0.008 sr))
  (rack 'add! 'lfo   (LFO 3.5 1.0 'sine sr))
  (rack 'add! 'vco1  (VCO 0.0 'saw 0.5 0.0 sr))
  (rack 'add! 'vco2  (VCO 0.583 'sine 0.5 0.0 sr))
  (rack 'add! 'ssaw  (SuperSaw -1.0 0.02 sr))
  (rack 'add! 'ring  (RingMod 1.2 1.0))
  (rack 'add! 'fold  (Wavefolder 2.2 0.0 1.0))
  (rack 'add! 'mix   (Mixer 0.5 0.3 0.25 0.15 1.0 #t))
  (rack 'add! 'svf   (SVF 950.0 1.8 'lp sr))
  (rack 'add! 'adsr  (ADSR 0.005 0.08 0.5 0.1 sr))
  (rack 'add! 'vca   (VCA 1.0 0.0 #f))
  (rack 'add! 'dly   (DelayFX 40.0 0.35 0.25 200.0 sr))
  (rack 'add! 'cho   (ChorusFX 1.1 2.5 0.3 sr))
  (rack 'add! 'od    (OverdriveFX 1.8 0.1 0.5))
  (rack 'add! 'rev   (ReverbFX 0.55 0.25 sr))

  ;; Patch audio & CV cables freely across the rack
  (rack 'patch! 'noise 'white  'sh    'in     1.0)
  (rack 'patch! 'clk   'trig   'sh    'trig   1.0)
  (rack 'patch! 'sh    'out    'quant 'in     1.0)
  (rack 'patch! 'quant 'out    'slew  'in     1.0)
  (rack 'patch! 'slew  'out    'vco1  'v/oct  1.0)
  (rack 'patch! 'slew  'out    'vco2  'v/oct  1.0)
  (rack 'patch! 'lfo   'sine   'vco1  'pw     0.35)
  (rack 'patch! 'vco1  'saw    'fold  'in     1.0)
  (rack 'patch! 'vco1  'sine   'ring  'x      1.0)
  (rack 'patch! 'vco2  'sine   'ring  'y      1.0)
  (rack 'patch! 'fold  'out    'mix   'in1    1.0)
  (rack 'patch! 'ring  'out    'mix   'in2    1.0)
  (rack 'patch! 'ssaw  'out    'mix   'in3    1.0)
  (rack 'patch! 'noise 'pink   'mix   'in4    1.0)
  (rack 'patch! 'mix   'out    'svf   'in     1.0)
  (rack 'patch! 'lfo   'uni    'svf   'cutoff 0.35 #t) ;; Learnable cable attenuverter!
  (rack 'patch! 'clk   'gate   'adsr  'gate   1.0)
  (rack 'patch! 'svf   'lp     'vca   'in     1.0)
  (rack 'patch! 'adsr  'out    'vca   'cv     1.0)
  (rack 'patch! 'vca   'out    'dly   'in     1.0)
  (rack 'patch! 'dly   'out    'cho   'in     1.0)
  (rack 'patch! 'cho   'out    'od    'in     1.0)
  (rack 'patch! 'od    'out    'rev   'in     1.0)

  (let* ((y (rack 'render-out 1024 'rev 'out))
         (peak (((y 'abs) 'max) 'item)))
    (assert-equal (y 'shape) '(1024) "full rack renders [1024] audio tensor")
    (assert-equal (> peak 0.02) #t "full modular rack produces audio")
    ;; Backpropagate through the ENTIRE 19-module patched rack!
    (let ((loss ((y 'pow 2) 'mean)))
      (loss 'backward!)
      (assert-equal (> (abs ((((rack 'module 'svf) 'param 'cutoff-voct) 'grad) 'item)) 0.0) #t
                    "gradient reaches SVF cutoff-voct through full 19-module rack")
      (assert-equal (> (abs ((((rack 'module 'vco1) 'param 'voct) 'grad) 'item)) 0.0) #t
                    "gradient reaches VCO1 pitch through wavefolder/SVF/VCA/FX chain")
      (assert-equal (> (abs ((((rack 'module 'rev) 'param 'mix) 'grad) 'item)) 0.0) #t
                    "gradient reaches ReverbFX mix"))))

;; ==================== 5. Cross-FM Feedback Loop Handling ====================

(let ((fb-rack (Rack sr)))
  (fb-rack 'add! 'a (VCO 0.0 'sine 0.5 0.25 sr))
  (fb-rack 'add! 'b (VCO 0.5 'sine 0.5 0.25 sr))
  (fb-rack 'patch! 'a 'sine 'b 'fm 1.0)
  (fb-rack 'patch! 'b 'sine 'a 'fm 1.0) ;; Feedback cycle!
  (let ((y1 (fb-rack 'render-out 256 'a 'sine))
        (y2 (fb-rack 'render-out 256 'a 'sine)))
    (assert-equal (y2 'shape) '(256) "feedback cross-FM loop renders cleanly without infinite recursion")
    (assert-equal (> (((y2 'abs) 'max) 'item) 0.1) #t "feedback cross-FM produces signal")))

;; ==================== 6. Additional Modules: StepSequencer, OnePole, Comb, Karplus, Atten, Crossfader ====================

(let ((r2 (Rack sr)))
  (r2 'add! 'clk  (Clock 140.0 4.0 sr))
  (r2 'add! 'seq  (StepSequencer (map midi->voct '(60 64 67 72))))
  (r2 'add! 'att  (Attenuverter 0.5 0.1))
  (r2 'add! 'ks   (KarplusStrong -1.0 0.94 0.0002 sr))
  (r2 'add! 'op   (OnePoleFilter 1200.0 sr))
  (r2 'add! 'comb (CombFilter 4.0 0.5 0.5 sr))
  (r2 'add! 'xf   (Crossfader 0.5))
  (r2 'patch! 'clk 'trig 'seq  'trig 1.0)
  (r2 'patch! 'seq 'cv   'att  'in   1.0)
  (r2 'patch! 'clk 'trig 'ks   'in   1.0)
  (r2 'patch! 'att 'out  'ks   'v/oct 1.0)
  (r2 'patch! 'ks  'out  'op   'in   1.0)
  (r2 'patch! 'op  'lp   'comb 'in   1.0)
  (r2 'patch! 'op  'lp   'xf   'a    1.0)
  (r2 'patch! 'comb 'out 'xf   'b    1.0)
  (let ((y (r2 'render-out 512 'xf 'out)))
    (assert-equal (y 'shape) '(512) "StepSequencer+Karplus+OnePole+Comb+Crossfader chain works")
    (((y 'pow 2) 'mean) 'backward!)
    (assert-equal (> ((((((r2 'module 'seq) 'param 'steps) 'grad) 'abs) 'sum) 'item) 0.0) #t
                  "StepSequencer learnable pitches receive gradients!")))

;; ==================== 7. End-to-End Differentiable Synth Parameter Recovery (Adam + STFT Loss) ====================

(define (make-voice-rack init-voct init-cutoff init-res init-sus)
  (let ((r (Rack 8000.0)))
    (r 'add! 'vco  (VCO init-voct 'saw 0.5 0.0 8000.0))
    (r 'add! 'flt  (LadderFilter init-cutoff init-res 1.5 8000.0))
    (r 'add! 'env  (ADSR 0.01 0.08 init-sus 0.08 8000.0))
    (r 'add! 'vca  (VCA 1.0 0.0 #f))
    (r 'patch! 'vco 'saw 'flt 'in     1.0)
    (r 'patch! 'env 'out 'flt 'cutoff 0.45)
    (r 'patch! 'flt 'out 'vca 'in     1.0)
    (r 'patch! 'env 'out 'vca 'cv     1.0)
    r))

(let* ((N 1024)
       (gate (tensor-cat (list (tensor-ones '(768)) (tensor-zeros '(256))) 0))
       (ext  (list (cons 'env (list (cons 'gate gate)))))
       ;; True target synth parameters
       (target-rack (make-voice-rack 0.0 650.0 0.45 0.70))
       (target-y    (no-grad (target-rack 'render-out N 'vca 'out ext)))
       ;; Student rack starts with wrong cutoff, wrong resonance, wrong sustain!
       (student-rack (make-voice-rack 0.0 1800.0 0.15 0.35))
       (params (list ((student-rack 'module 'flt) 'param 'cutoff-voct)
                     ((student-rack 'module 'flt) 'param 'res)
                     ((student-rack 'module 'env) 'param 'sustain)))
       (opt (optim-adam params 0.08))
       (loss0 0.0)
       (loss-end 0.0))
  (for* (step 0 40)
    (student-rack 'reset!)
    (optim-zero-grad! opt)
    (let* ((pred (student-rack 'render-out N 'vca 'out ext))
           (loss (+ (multi-scale-stft-loss pred target-y '(128 256))
                    (((- pred target-y) 'pow 2) 'mean))))
      (when (= step 0) (setq loss0 (loss 'item)))
      (setq loss-end (loss 'item))
      (loss 'backward!)
      (optim-step! opt)))
  (println (format "  Differentiable Eurorack Sound Match: loss ~a -> ~a | cutoff=~a Hz (target 650) res=~a (0.45) sus=~a (0.70)"
                   (/ (round (* loss0 1000.0)) 1000.0)
                   (/ (round (* loss-end 1000.0)) 1000.0)
                   (round ((student-rack 'module 'flt) 'cutoff-hz))
                   (/ (round (* ((((student-rack 'module 'flt) 'param 'res) 'detach) 'item) 100.0)) 100.0)
                   (/ (round (* ((((student-rack 'module 'env) 'param 'sustain) 'detach) 'item) 100.0)) 100.0)))
  (assert-equal (< loss-end (* 0.35 loss0)) #t "Adam reduced modular synth matching loss by >65%"))

(println "=== test_modular.scm PASSED ===")
