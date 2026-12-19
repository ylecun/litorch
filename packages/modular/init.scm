;; lib/modular.scm — Differentiable Eurorack-Style Modular Synthesizer Library
;;
;; Load via: (import "modular")
;;
;; Every module exposes named audio & control-voltage (CV) inputs and outputs,
;; patches freely to any other module inside a `Rack` (with summing inputs,
;; 1-to-many mults, learnable cable attenuverters, and automatic feedback-loop
;; handling), streams live to Linux PipeWire/ALSA (`lib/music.scm`), AND is
;; end-to-end differentiable via PyTorch Autograd + custom C++17 BPTT kernels
;; (`lib/modular_dsp.scm`).
;;
;; Signal Conventions (all 1D [N] float32 PyTorch Tensors):
;;   - Audio        : [-1.0, +1.0]
;;   - 1 V/Oct CV   : 0.0 = C4 (261.6256 Hz), +1.0 = C5, 1/12 per semitone
;;   - Gate / Trig  : 0.0 (low) / 1.0 (high)
;;   - Unipolar CV  : [0.0, 1.0]
;;   - Bipolar CV   : [-1.0, +1.0]

(load "modular_dsp.scm")

(define %mod-pi  3.141592653589793)
(define %mod-2pi 6.283185307179586)
(define %mod-c4  261.6255653005986)

;; ==================== Pitch, CV & Parameter Utilities ====================

(define (eurorack-param val . rest)
  "Create a learnable float32 PyTorch Tensor parameter for a modular synth module.\nUsage: (eurorack-param val [learnable?=#t])"
  (let ((grad? (if (null? rest) #t (car rest))))
    (cond
      ((tensor? val)
       (let ((t (val 'to 'float32)))
         (if (and grad? (not (t 'requires-grad?)))
             (tensor (t 'to-list-flat) 'dtype 'float32 'requires-grad #t)
             t)))
      ((pair? val)
       (tensor val 'dtype 'float32 'requires-grad grad?))
      (else
       (tensor (list (exact->inexact val)) 'dtype 'float32 'requires-grad grad?)))))

(define (midi->voct note)
  "Convert MIDI note number (60 = C4) or tensor to Eurorack 1V/Oct CV (0.0 = C4)."
  (/ (- note 60.0) 12.0))

(define (voct->hz cv)
  "Convert Eurorack 1V/Oct CV (scalar or differentiable Tensor) to frequency in Hz."
  (* %mod-c4 (** 2.0 cv)))

(define (hz->voct hz)
  "Convert frequency in Hz (scalar or Tensor) to Eurorack 1V/Oct CV (0.0 = C4)."
  (/ (log (/ hz %mod-c4)) (log 2.0)))

(define (%mod-as-signal val n)
  ;; Broadcast scalar, [1] tensor, or [N] tensor into a contiguous [N] float32 tensor.
  (cond
    ((tensor? val)
     (let ((t (val 'to 'float32)))
       (if (= (t 'numel) n)
           (t 'reshape (list n))
           ((t 'reshape '(1)) 'expand (list n)))))
    (else
     (tensor-full (list n) (exact->inexact val) 'dtype 'float32))))

(define (%mod-in inputs key default n)
  (let ((p (assq key inputs)))
    (if p (%mod-as-signal (cdr p) n) (%mod-as-signal default n))))

(define (%mod-in-opt inputs key n)
  (let ((p (assq key inputs)))
    (if p (%mod-as-signal (cdr p) n) #f)))

(define (%mod-frac ph)
  ;; Differentiable fractional part in [0, 1): d(frac(x))/dx = 1 everywhere
  (- ph ((tensor-floor ph) 'detach)))

(define (%mod-delay-advance buf x fb wet)
  ;; Pure functional chronological ring-buffer advance (detached for next streaming block)
  (let* ((L (car (buf 'shape)))
         (N (car (x 'shape)))
         (written ((+ x (* fb wet)) 'detach)))
    (if (< N L)
        (tensor-cat (list (buf 'slice 0 N L) written) 0)
        (written 'slice 0 (- N L) N))))

(define (%mod-scale-semitones kind)
  (cond
    ((pair? kind) kind)
    ((eq? kind 'major)            '(0 2 4 5 7 9 11))
    ((eq? kind 'minor)            '(0 2 3 5 7 8 10))
    ((eq? kind 'dorian)           '(0 2 3 5 7 9 10))
    ((eq? kind 'phrygian)         '(0 1 3 5 7 8 10))
    ((eq? kind 'lydian)           '(0 2 4 6 7 9 11))
    ((eq? kind 'mixolydian)       '(0 2 4 5 7 9 10))
    ((eq? kind 'pentatonic)       '(0 2 4 7 9))
    ((eq? kind 'minor-pentatonic) '(0 3 5 7 10))
    ((eq? kind 'blues)            '(0 3 5 6 7 10))
    ((eq? kind 'whole-tone)       '(0 2 4 6 8 10))
    (else                         '(0 1 2 3 4 5 6 7 8 9 10 11))))

;; ==================== Multi-Scale Differentiable STFT Audio Loss ====================

(define (multi-scale-stft-loss pred target . rest)
  "Compute differentiable multi-resolution STFT spectral convergence + log-magnitude L1 loss.\nUsage: (multi-scale-stft-loss pred target [fft-sizes='(256 512 1024)])"
  (let* ((sizes (if (null? rest) '(256 512 1024) (car rest)))
         (n (car (pred 'shape)))
         (eps 1e-5)
         (total (tensor '(0.0) 'dtype 'float32)))
    (for-each
      (lambda (nfft)
        (when (<= nfft n)
          (let* ((hop (max 1 (// nfft 4)))
                 (win (- 0.5 (* 0.5 (cos (* %mod-2pi (/ (tensor-arange 0 nfft 1) nfft))))))
                 (p-frames (* (tensor-unfold pred 0 nfft hop) win))
                 (t-frames (* (tensor-unfold target 0 nfft hop) win))
                 (p-spec (fft-rfft p-frames 1))
                 (t-spec (fft-rfft t-frames 1))
                 (p-mag  (sqrt (+ (* (tensor-real p-spec) (tensor-real p-spec))
                                  (* (tensor-imag p-spec) (tensor-imag p-spec))
                                  1e-9)))
                 (t-mag  (sqrt (+ (* (tensor-real t-spec) (tensor-real t-spec))
                                  (* (tensor-imag t-spec) (tensor-imag t-spec))
                                  1e-9)))
                 (l1-mag (((- p-mag t-mag) 'abs) 'mean))
                 (l1-log (((- (log (+ p-mag eps)) (log (+ t-mag eps))) 'abs) 'mean)))
            (setq total (+ total l1-mag (* 0.25 l1-log))))))
      sizes)
    (/ total (exact->inexact (max 1 (length sizes))))))

(define (amplitude-envelope-loss pred target . rest)
  "Phase-invariant RMS amplitude envelope MSE loss (matches ADSR/VCA temporal shape).\nUsage: (amplitude-envelope-loss pred target [win=256])"
  (let* ((win (if (null? rest) 256 (car rest)))
         (n   (car (pred 'shape)))
         (w   (min win n))
         (hop (max 1 (// w 2)))
         (pf  (tensor-unfold pred 0 w hop))
         (tf  (tensor-unfold target 0 w hop))
         (pe  (sqrt (+ (tensor-mean (* pf pf) 1) 1e-7)))
         (te  (sqrt (+ (tensor-mean (* tf tf) 1) 1e-7))))
    (((- pe te) 'pow 2) 'mean)))

(define (synth-match-loss pred target . rest)
  "Phase-invariant DDSP audio matching objective: Multi-Scale STFT + RMS Envelope MSE.\nUsage: (synth-match-loss pred target [fft-sizes='(128 256 512)] [env-weight=1.0])"
  (let ((sizes (if (>= (length rest) 1) (list-ref rest 0) '(128 256 512)))
        (ew    (if (>= (length rest) 2) (list-ref rest 1) 1.0)))
    (+ (multi-scale-stft-loss pred target sizes)
       (* ew (amplitude-envelope-loss pred target (car sizes))))))

(define (modular-prepare-target wav orig-sr target-sr target-len)
  "Prepare any mono/stereo waveform (from WAV or live AudioIn) for differentiable matching:\nmix to mono, resample to `target-sr`, trim leading silence, pad/crop to `target-len`, and normalize."
  (import "audio")
  (let* ((mono (audio-to-mono (wav 'to 'float32)))
         (rs   (if (= (inexact->exact (round orig-sr)) (inexact->exact (round target-sr)))
                   mono
                   (audio-resample mono orig-sr target-sr)))
         (n0   (car (rs 'shape)))
         (pk   (((rs 'abs) 'max) 'item))
         ;; Trim leading silence (find first sample > 5% of peak)
         (onset
           (if (< pk 1e-5)
               0
               (let ((thr (* 0.05 pk)))
                 (let loop ((i 0))
                   (cond ((>= i (- n0 1)) 0)
                         ((>= (abs ((rs 'select 0 i) 'item)) thr) (max 0 (- i 16)))
                         (else (loop (+ i 16))))))))
         (trimmed (rs 'slice 0 onset n0))
         (nt      (car (trimmed 'shape)))
         (sized   (cond ((= nt target-len) trimmed)
                        ((> nt target-len) (trimmed 'slice 0 0 target-len))
                        (else (tensor-cat (list trimmed (tensor-zeros (list (- target-len nt)) 'dtype 'float32)) 0)))))
    (audio-normalize sized 0.80)))

(define (modular-estimate-f0 wav sr)
  "Estimate fundamental pitch f0 (Hz) of a prepared target waveform using YIN (returns #f if unvoiced)."
  (import "audio")
  (let* ((n (car (wav 'shape)))
         (win (min 1024 n))
         (start (min (max 0 (// n 8)) (max 0 (- n win))))
         (seg (wav 'slice 0 start (+ start win)))
         (res (audio-yin-pitch seg sr 55.0 1600.0 0.25))
         (f0  (car res)))
    (if (and (number? f0) (> f0 45.0) (< f0 2000.0)) f0 #f)))

;; ==================== Base Class: EurorackModule ====================

(define-class EurorackModule ()
  "Base class for all differentiable Eurorack synthesizer modules."
  (fields (sr 48000.0)
          (param-alist '()))

  (method (set-sr! rate)
    "Set module sample rate in Hz."
    (setq sr (exact->inexact rate))
    self)

  (method (register-param! name val . rest)
    "Register a differentiable Tensor parameter `name` with initial `val` and optional [learnable?=#t]."
    (let* ((learn? (if (null? rest) #t (car rest)))
           (p (eurorack-param val learn?)))
      (setq param-alist (cons (cons name p) param-alist))
      p))

  (method (param name)
    "Retrieve the PyTorch Tensor for parameter `name`."
    (let ((p (assq name param-alist)))
      (if p (cdr p) (error "EurorackModule: unknown parameter" name))))

  (method (set-param! name val)
    "Update parameter `name` value in-place (preserving `requires-grad` if present)."
    (let* ((p (self 'param name))
           (new-t (if (tensor? val) (val 'to 'float32)
                      (if (pair? val) (tensor val 'dtype 'float32)
                          (tensor (list (exact->inexact val)) 'dtype 'float32)))))
      (no-grad
        (p 'copy! (new-t 'reshape (p 'shape))))
      self))

  (method (parameters)
    "Return list of all learnable (`requires-grad`) parameter Tensors in this module."
    (let loop ((xs param-alist) (acc '()))
      (cond ((null? xs) acc)
            (((cdar xs) 'requires-grad?)
             (loop (cdr xs) (cons (cdar xs) acc)))
            (else (loop (cdr xs) acc)))))

  (method (zero-grad!)
    "Zero gradients on all learnable parameters in this module."
    (for-each (lambda (p) (p 'zero-grad!)) (self 'parameters))
    self)

  (method (input-jacks)  '())
  (method (output-jacks) '(out))
  (method (reset!)       self)
  (method (process inputs nframes)
    (list (cons 'out (tensor-zeros (list nframes) 'dtype 'float32)))))

;; ==================== 1. Oscillators & Sound Sources ====================

(define-class VCO (EurorackModule)
  "Differentiable Eurorack VCO with simultaneous 'sine, 'tri, 'saw, 'square (PWM), 'sub, and 'out.\nInputs: 'v/oct (1V/oct), 'fm (linear/exp FM), 'pm (phase mod), 'pw (pulse-width CV)."
  (fields (phase 0.0) (wave 'saw) (fm-mode 'exp)
          p-voct p-fine p-fm-amt p-pw)

  (constructor args
    "Create VCO: `(VCO [voct=0.0] [wave='saw ('sine/'tri/'saw/'square/'sub)] [pw=0.5] [fm-amt=0.0] [sr=48000])`."
    (let ((v0  (if (>= (length args) 1) (list-ref args 0) 0.0))
          (w   (if (>= (length args) 2) (list-ref args 1) 'saw))
          (pw0 (if (>= (length args) 3) (list-ref args 2) 0.5))
          (fm0 (if (>= (length args) 4) (list-ref args 3) 0.0))
          (r   (if (>= (length args) 5) (list-ref args 4) 48000.0)))
      (setq sr (exact->inexact r) wave w)
      (setq p-voct   (self 'register-param! 'voct v0)
            p-fine   (self 'register-param! 'fine 0.0)
            p-fm-amt (self 'register-param! 'fm-amt fm0)
            p-pw     (self 'register-param! 'pw pw0))))

  (method (input-jacks)  '(v/oct fm pm pw))
  (method (output-jacks) '(out saw square tri sine sub))
  (method (set-wave! w)    "Select primary output waveform ('saw, 'square, 'tri, 'sine, 'sub)." (setq wave w) self)
  (method (set-fm-mode! m) "Select FM mode ('exp or 'lin)." (setq fm-mode m) self)
  (method (reset!)       (setq phase 0.0) self)

  (method (process inputs nframes)
    (let* ((voct-in (%mod-in-opt inputs 'v/oct nframes))
           (fm-in   (%mod-in-opt inputs 'fm nframes))
           (pm-in   (%mod-in-opt inputs 'pm nframes))
           (pw-in   (%mod-in-opt inputs 'pw nframes))
           (voct    (+ p-voct (/ p-fine 12.0)
                       (if voct-in voct-in 0.0)
                       (if (and fm-in (eq? fm-mode 'exp)) (* p-fm-amt fm-in) 0.0)))
           (hz      (tensor-clamp
                      (+ (voct->hz voct)
                         (if (and fm-in (eq? fm-mode 'lin)) (* p-fm-amt 400.0 fm-in) 0.0))
                      1.0 (* 0.48 sr)))
           (dt      (/ (%mod-as-signal hz nframes) sr))
           (ph-acc  (+ phase (tensor-cumsum dt 0)))
           (ph-mod  (if pm-in (+ ph-acc pm-in) ph-acc))
           ;; Wrap phase state for next block (detached for streaming continuity)
           (_       (let ((last-p (((ph-acc 'select 0 (- nframes 1)) 'detach) 'item)))
                      (setq phase (- last-p (floor last-p)))))
           (fph     (%mod-frac ph-mod))
           (pw      (tensor-clamp (+ p-pw (if pw-in (* 0.45 pw-in) 0.0)) 0.05 0.95))
           (s-sine  (sin (* %mod-2pi ph-mod)))
           (s-saw   (- (* 2.0 fph) 1.0))
           (s-tri   (- 1.0 (* 4.0 (abs (- fph 0.5)))))
           ;; Smooth differentiable PWM pulse wave (exact duty cycle via cos(pi*pw))
           (s-sq    (tanh (* 12.0 (- s-sine (cos (* %mod-pi pw))))))
           (s-sub   (tanh (* 10.0 (sin (* %mod-pi ph-mod)))))
           (s-out   (case wave
                      ((sine)   s-sine)
                      ((tri)    s-tri)
                      ((square) s-sq)
                      ((sub)    s-sub)
                      (else     s-saw))))
      (list (cons 'out s-out)
            (cons 'saw s-saw)
            (cons 'square s-sq)
            (cons 'tri s-tri)
            (cons 'sine s-sine)
            (cons 'sub s-sub)))))

(define-class SuperSaw (EurorackModule)
  "Differentiable 5-voice detuned SuperSaw oscillator.\nInputs: 'v/oct, 'detune. Output: 'out."
  (fields (phases '(0.0 0.17 0.37 0.61 0.83)) p-voct p-detune)

  (constructor args
    "Create SuperSaw: `(SuperSaw [voct=0.0] [detune=0.018] [sr=48000])`."
    (let ((v0 (if (>= (length args) 1) (list-ref args 0) 0.0))
          (d0 (if (>= (length args) 2) (list-ref args 1) 0.018))
          (r  (if (>= (length args) 3) (list-ref args 2) 48000.0)))
      (setq sr (exact->inexact r)
            p-voct   (self 'register-param! 'voct v0)
            p-detune (self 'register-param! 'detune d0))))

  (method (input-jacks)  '(v/oct detune))
  (method (output-jacks) '(out))
  (method (reset!)       (setq phases '(0.0 0.17 0.37 0.61 0.83)) self)

  (method (process inputs nframes)
    (let* ((voct-in (%mod-in-opt inputs 'v/oct nframes))
           (det-in  (%mod-in-opt inputs 'detune nframes))
           (voct    (+ p-voct (if voct-in voct-in 0.0)))
           (det     (tensor-clamp (+ p-detune (if det-in (* 0.05 det-in) 0.0)) 0.0 0.25))
           (spreads '(-1.0 -0.45 0.0 0.45 1.0))
           (sum-sig (tensor-zeros (list nframes) 'dtype 'float32))
           (new-phs '()))
      (let loop ((sp spreads) (ps phases))
        (when (not (null? sp))
          (let* ((hz  (tensor-clamp (voct->hz (+ voct (* (car sp) det))) 1.0 (* 0.48 sr)))
                 (dt  (/ (%mod-as-signal hz nframes) sr))
                 (ph  (+ (car ps) (tensor-cumsum dt 0)))
                 (lp  (((ph 'select 0 (- nframes 1)) 'detach) 'item))
                 (saw (- (* 2.0 (%mod-frac ph)) 1.0)))
            (setq sum-sig (+ sum-sig saw)
                  new-phs (cons (- lp (floor lp)) new-phs)))
          (loop (cdr sp) (cdr ps))))
      (setq phases (reverse new-phs))
      (list (cons 'out (* 0.22 sum-sig))))))

(define-class NoiseGen (EurorackModule)
  "Noise generator with simultaneous 'white, 'pink, 'red (Brownian), and colour-tilted 'out.\nInput: 'colour (tilt CV). Params: 'gain, 'colour (0=dark/red, 0.5=flat/white, 1=bright)."
  (fields (pink-st (tensor '(0.0) 'dtype 'float32))
          (red-st  (tensor '(0.0) 'dtype 'float32))
          (prev-w  (tensor '(0.0) 'dtype 'float32))
          p-gain p-colour)

  (constructor args
    "Create NoiseGen: `(NoiseGen [gain=1.0] [sr=48000] [colour=0.5])`."
    (let ((g (if (>= (length args) 1) (list-ref args 0) 1.0))
          (r (if (>= (length args) 2) (list-ref args 1) 48000.0))
          (c (if (>= (length args) 3) (list-ref args 2) 0.5)))
      (setq sr (exact->inexact r)
            p-gain   (self 'register-param! 'gain g)
            p-colour (self 'register-param! 'colour c))))

  (method (input-jacks)  '(colour))
  (method (output-jacks) '(out white pink red))
  (method (reset!)
    (setq pink-st (tensor '(0.0) 'dtype 'float32)
          red-st  (tensor '(0.0) 'dtype 'float32)
          prev-w  (tensor '(0.0) 'dtype 'float32))
    self)

  (method (process inputs nframes)
    (let* ((w   (tensor-clamp (* 0.35 (tensor-randn (list nframes) 'dtype 'float32)) -1.0 1.0))
           (pk  (* 2.2 (diff-slew w (tensor '(0.00045) 'dtype 'float32)
                                    (tensor '(0.00045) 'dtype 'float32) pink-st sr)))
           (rd  (* 3.0 (diff-slew w (tensor '(0.004) 'dtype 'float32)
                                    (tensor '(0.004) 'dtype 'float32) red-st sr)))
           ;; High-pass (blue/bright) noise via 1st-order difference
           (w-shift (if (> nframes 1)
                        (tensor-cat (list prev-w (w 'slice 0 0 (- nframes 1))) 0)
                        prev-w))
           (br  (tensor-clamp (* 0.85 (- w w-shift)) -1.0 1.0))
           (_   (begin
                  (setq pink-st ((pk 'slice 0 (- nframes 1) nframes) 'detach))
                  (setq red-st  ((rd 'slice 0 (- nframes 1) nframes) 'detach))
                  (setq prev-w  ((w  'slice 0 (- nframes 1) nframes) 'detach))))
           (ccv (%mod-in-opt inputs 'colour nframes))
           (col (tensor-clamp (+ p-colour (if ccv (* 0.5 ccv) 0.0)) 0.0 1.0))
           ;; Piecewise linear crossfade: 0.0=red -> 0.25=pink -> 0.5=white -> 1.0=bright
           (w-rd  (tensor-clamp (- 1.0 (* 4.0 col)) 0.0 1.0))
           (w-pk  (tensor-clamp (- 1.0 (* 4.0 (abs (- col 0.25)))) 0.0 1.0))
           (w-wh  (tensor-clamp (tensor-minimum (* 4.0 (- col 0.25)) (* 2.0 (- 1.0 col))) 0.0 1.0))
           (w-br  (tensor-clamp (* 2.0 (- col 0.5)) 0.0 1.0))
           (col-sig (+ (* w-rd (tanh rd)) (* w-pk (tanh pk)) (* w-wh w) (* w-br br)))
           (gw  (* p-gain w))
           (gpk (* p-gain (tanh pk)))
           (grd (* p-gain (tanh rd)))
           (gou (* p-gain col-sig)))
      (list (cons 'out gou) (cons 'white gw) (cons 'pink gpk) (cons 'red grd)))))

(define-class KarplusStrong (EurorackModule)
  "Differentiable Karplus-Strong plucked string / waveguide resonator.\nInputs: 'in (exciter), 'v/oct (pitch), 'feedback (decay). Output: 'out."
  (fields (buf (tensor-zeros '(2048) 'dtype 'float32))
          (slew-st (tensor '(0.0) 'dtype 'float32))
          p-voct p-fb p-damp)

  (constructor args
    "Create KarplusStrong: `(KarplusStrong [voct=-1.0] [feedback=0.97] [damp=0.00015] [sr=48000])`."
    (let ((v0 (if (>= (length args) 1) (list-ref args 0) -1.0))
          (fb (if (>= (length args) 2) (list-ref args 1) 0.97))
          (dm (if (>= (length args) 3) (list-ref args 2) 0.00015))
          (r  (if (>= (length args) 4) (list-ref args 3) 48000.0)))
      (setq sr (exact->inexact r)
            p-voct (self 'register-param! 'voct v0)
            p-fb   (self 'register-param! 'feedback fb)
            p-damp (self 'register-param! 'damp dm))))

  (method (input-jacks)  '(in v/oct feedback))
  (method (output-jacks) '(out))
  (method (reset!)
    (setq buf     (tensor-zeros '(2048) 'dtype 'float32)
          slew-st (tensor '(0.0) 'dtype 'float32))
    self)

  (method (process inputs nframes)
    (let* ((x      (%mod-in inputs 'in 0.0 nframes))
           (voct   (+ p-voct (or (%mod-in-opt inputs 'v/oct nframes) 0.0)))
           (fb-in  (%mod-in-opt inputs 'feedback nframes))
           (fb     (tensor-clamp (+ p-fb (if fb-in (* 0.2 fb-in) 0.0)) 0.0 0.996))
           (hz     (tensor-clamp (voct->hz voct) 28.0 (* 0.25 sr)))
           (dsamp  (/ sr hz))
           (raw    (diff-delay x dsamp fb buf))
           (smooth (diff-slew raw p-damp p-damp slew-st sr)))
      ;; Persist damped waveguide ring buffer & slew state across streaming blocks!
      (setq buf     (%mod-delay-advance buf x fb raw)
            slew-st ((smooth 'slice 0 (- nframes 1) nframes) 'detach))
      (list (cons 'out (tanh (* 1.35 smooth)))))))

;; ==================== 2. Modulators, Mixers & Waveshapers ====================

(define-class RingMod (EurorackModule)
  "Differentiable 4-quadrant analog Ring Modulator (x * y with optional diode warmth).\nInputs: 'x, 'y, 'drive. Output: 'out."
  (fields p-drive p-mix)

  (constructor args
    "Create RingMod: `(RingMod [drive=1.2] [mix=1.0])`."
    (let ((d (if (>= (length args) 1) (list-ref args 0) 1.2))
          (m (if (>= (length args) 2) (list-ref args 1) 1.0)))
      (setq p-drive (self 'register-param! 'drive d)
            p-mix   (self 'register-param! 'mix m))))

  (method (input-jacks)  '(x y drive))
  (method (output-jacks) '(out))
  (method (process inputs nframes)
    (let* ((x   (%mod-in inputs 'x 0.0 nframes))
           (y   (%mod-in inputs 'y 0.0 nframes))
           (din (%mod-in-opt inputs 'drive nframes))
           (dr  (tensor-clamp (+ p-drive (if din din 0.0)) 0.1 6.0))
           (rm  (tanh (* dr x y)))
           (mix (tensor-clamp p-mix 0.0 1.0)))
      (list (cons 'out (+ (* (- 1.0 mix) x) (* mix rm)))))))

(define-class VCA (EurorackModule)
  "Differentiable Voltage-Controlled Amplifier (linear or exponential response).\nInputs: 'in, 'cv. Output: 'out."
  (fields (exp-mode? #f) p-gain p-bias)

  (constructor args
    "Create VCA: `(VCA [gain=1.0] [bias=0.0] [exp?=#f])`."
    (let ((g (if (>= (length args) 1) (list-ref args 0) 1.0))
          (b (if (>= (length args) 2) (list-ref args 1) 0.0))
          (e (if (>= (length args) 3) (list-ref args 2) #f)))
      (setq exp-mode? e
            p-gain (self 'register-param! 'gain g)
            p-bias (self 'register-param! 'bias b))))

  (method (input-jacks)  '(in cv))
  (method (output-jacks) '(out))
  (method (set-exp-mode! b) "Toggle exponential (#t) vs linear (#f) VCA response." (setq exp-mode? b) self)
  (method (process inputs nframes)
    (let* ((x   (%mod-in inputs 'in 0.0 nframes))
           (cv  (%mod-in-opt inputs 'cv nframes))
           (amt (+ p-bias (if cv cv 1.0)))
           (env (if exp-mode? (* amt amt) amt)))
      (list (cons 'out (* p-gain env x))))))

(define-class Mixer (EurorackModule)
  "Differentiable 4-channel Eurorack Audio/CV Mixer with learnable channel gains & soft saturation.\nInputs: 'in1, 'in2, 'in3, 'in4. Output: 'out."
  (fields (saturate? #t) p-g1 p-g2 p-g3 p-g4 p-master)

  (constructor args
    "Create Mixer: `(Mixer [g1=1.0] [g2=1.0] [g3=1.0] [g4=1.0] [master=1.0] [saturate?=#t])`."
    (let ((g1 (if (>= (length args) 1) (list-ref args 0) 1.0))
          (g2 (if (>= (length args) 2) (list-ref args 1) 1.0))
          (g3 (if (>= (length args) 3) (list-ref args 2) 1.0))
          (g4 (if (>= (length args) 4) (list-ref args 3) 1.0))
          (ms (if (>= (length args) 5) (list-ref args 4) 1.0))
          (st (if (>= (length args) 6) (list-ref args 5) #t)))
      (setq saturate? st
            p-g1     (self 'register-param! 'g1 g1)
            p-g2     (self 'register-param! 'g2 g2)
            p-g3     (self 'register-param! 'g3 g3)
            p-g4     (self 'register-param! 'g4 g4)
            p-master (self 'register-param! 'master ms))))

  (method (input-jacks)  '(in1 in2 in3 in4))
  (method (output-jacks) '(out))
  (method (set-saturate! b) "Toggle soft tanh saturation (#t/#f)." (setq saturate? b) self)
  (method (process inputs nframes)
    (let* ((s (+ (* p-g1 (%mod-in inputs 'in1 0.0 nframes))
                 (* p-g2 (%mod-in inputs 'in2 0.0 nframes))
                 (* p-g3 (%mod-in inputs 'in3 0.0 nframes))
                 (* p-g4 (%mod-in inputs 'in4 0.0 nframes))))
           (m (* p-master s)))
      (list (cons 'out (if saturate? (tanh m) m))))))

(define-class Wavefolder (EurorackModule)
  "Differentiable Buchla-style West-Coast trigonometric Wavefolder.\nInputs: 'in, 'fold, 'sym. Output: 'out."
  (fields p-fold p-sym p-mix)

  (constructor args
    "Create Wavefolder: `(Wavefolder [fold=2.5] [sym=0.0] [mix=1.0])`."
    (let ((f (if (>= (length args) 1) (list-ref args 0) 2.5))
          (s (if (>= (length args) 2) (list-ref args 1) 0.0))
          (m (if (>= (length args) 3) (list-ref args 2) 1.0)))
      (setq p-fold (self 'register-param! 'fold f)
            p-sym  (self 'register-param! 'sym s)
            p-mix  (self 'register-param! 'mix m))))

  (method (input-jacks)  '(in fold sym))
  (method (output-jacks) '(out))
  (method (process inputs nframes)
    (let* ((x   (%mod-in inputs 'in 0.0 nframes))
           (fcv (%mod-in-opt inputs 'fold nframes))
           (scv (%mod-in-opt inputs 'sym nframes))
           (fl  (tensor-clamp (+ p-fold (if fcv (* 3.0 fcv) 0.0)) 0.5 12.0))
           (sy  (+ p-sym (if scv (* 0.5 scv) 0.0)))
           (w1  (sin (+ (* fl x) sy)))
           (w2  (sin (* 1.45 w1)))
           (mix (tensor-clamp p-mix 0.0 1.0)))
      (list (cons 'out (+ (* (- 1.0 mix) x) (* mix w2)))))))

(define-class Crossfader (EurorackModule)
  "Differentiable CV-controlled A/B Crossfader.\nInputs: 'a, 'b, 'cv (0=a, 1=b). Output: 'out."
  (fields p-pos)

  (constructor args
    "Create Crossfader: `(Crossfader [pos=0.5])`."
    (let ((p (if (>= (length args) 1) (car args) 0.5)))
      (setq p-pos (self 'register-param! 'pos p))))

  (method (input-jacks)  '(a b cv))
  (method (output-jacks) '(out))
  (method (process inputs nframes)
    (let* ((a   (%mod-in inputs 'a 0.0 nframes))
           (b   (%mod-in inputs 'b 0.0 nframes))
           (cv  (%mod-in-opt inputs 'cv nframes))
           (pos (tensor-clamp (+ p-pos (if cv cv 0.0)) 0.0 1.0)))
      (list (cons 'out (+ (* (- 1.0 pos) a) (* pos b)))))))

;; ==================== 3. Differentiable Filters (Exact C++17 BPTT) ====================

(define-class SVF (EurorackModule)
  "Differentiable 12 dB/oct Cytomic State-Variable Filter with simultaneous 'lp, 'bp, 'hp, 'notch.\nCutoff is parameterized logarithmically in V/Oct ('cutoff-voct) for smooth Adam optimization!\nInputs: 'in, 'cutoff (V/oct CV, +1.0 = +1 oct), 'res (Q CV)."
  (fields (state (tensor '(0.0 0.0) 'dtype 'float32))
          (default-out 'lp)
          p-cutoff-voct p-q)

  (constructor args
    "Create SVF: `(SVF [cutoff-hz=1200.0] [q=1.2] [default-out='lp] [sr=48000])`."
    (let ((fc (if (>= (length args) 1) (list-ref args 0) 1200.0))
          (q0 (if (>= (length args) 2) (list-ref args 1) 1.2))
          (df (if (>= (length args) 3) (list-ref args 2) 'lp))
          (r  (if (>= (length args) 4) (list-ref args 3) 48000.0)))
      (setq sr (exact->inexact r) default-out df
            p-cutoff-voct (self 'register-param! 'cutoff-voct (hz->voct fc))
            p-q           (self 'register-param! 'q q0))))

  (method (cutoff-hz)    (voct->hz ((p-cutoff-voct 'detach) 'item)))
  (method (set-default-out! o) "Select primary 'out mode ('lp, 'bp, 'hp, 'notch)." (setq default-out o) self)
  (method (input-jacks)  '(in cutoff res))
  (method (output-jacks) '(out lp bp hp notch))
  (method (reset!)       (setq state (tensor '(0.0 0.0) 'dtype 'float32)) self)

  (method (process inputs nframes)
    (let* ((x    (%mod-in inputs 'in 0.0 nframes))
           (fcv  (%mod-in-opt inputs 'cutoff nframes))
           (qcv  (%mod-in-opt inputs 'res nframes))
           (fc   (voct->hz (if fcv (+ p-cutoff-voct (* 4.0 fcv)) p-cutoff-voct)))
           (q    (if qcv (+ p-q (* 6.0 qcv)) p-q))
           (res3 (diff-svf x fc q state sr))
           (lp   (res3 'select 0 0))
           (bp   (res3 'select 0 1))
           (hp   (res3 'select 0 2))
           (ntch (+ lp hp))
           (out  (case default-out
                   ((bp)    bp)
                   ((hp)    hp)
                   ((notch) ntch)
                   (else    lp))))
      (setq state (tensor (list (((bp 'select 0 (- nframes 1)) 'detach) 'item)
                                (((lp 'select 0 (- nframes 1)) 'detach) 'item)) 'dtype 'float32))
      (list (cons 'out out) (cons 'lp lp) (cons 'bp bp) (cons 'hp hp) (cons 'notch ntch)))))

(define-class LadderFilter (EurorackModule)
  "Differentiable 24 dB/oct 4-Pole Nonlinear Moog Transistor Ladder Filter.\nCutoff is parameterized logarithmically in V/Oct ('cutoff-voct) for smooth Adam optimization!\nInputs: 'in, 'cutoff (V/oct CV), 'res (0..0.98), 'drive. Output: 'out."
  (fields (state (tensor '(0.0 0.0 0.0 0.0) 'dtype 'float32))
          p-cutoff-voct p-res p-drive)

  (constructor args
    "Create LadderFilter: `(LadderFilter [cutoff-hz=900.0] [res=0.35] [drive=1.4] [sr=48000])`."
    (let ((fc (if (>= (length args) 1) (list-ref args 0) 900.0))
          (rs (if (>= (length args) 2) (list-ref args 1) 0.35))
          (dr (if (>= (length args) 3) (list-ref args 2) 1.4))
          (r  (if (>= (length args) 4) (list-ref args 3) 48000.0)))
      (setq sr (exact->inexact r)
            p-cutoff-voct (self 'register-param! 'cutoff-voct (hz->voct fc))
            p-res         (self 'register-param! 'res rs)
            p-drive       (self 'register-param! 'drive dr))))

  (method (cutoff-hz)    (voct->hz ((p-cutoff-voct 'detach) 'item)))
  (method (input-jacks)  '(in cutoff res drive))
  (method (output-jacks) '(out))
  (method (reset!)       (setq state (tensor '(0.0 0.0 0.0 0.0) 'dtype 'float32)) self)

  (method (process inputs nframes)
    (let* ((x   (%mod-in inputs 'in 0.0 nframes))
           (fcv (%mod-in-opt inputs 'cutoff nframes))
           (rcv (%mod-in-opt inputs 'res nframes))
           (dcv (%mod-in-opt inputs 'drive nframes))
           (fc  (voct->hz (if fcv (+ p-cutoff-voct (* 4.0 fcv)) p-cutoff-voct)))
           (res (if rcv (+ p-res (* 0.5 rcv)) p-res))
           (drv (if dcv (+ p-drive (* 2.0 dcv)) p-drive))
           (y   (diff-ladder x fc res drv state sr)))
      (let ((ly (((y 'select 0 (- nframes 1)) 'detach) 'item)))
        (setq state (tensor (list ly ly ly ly) 'dtype 'float32)))
      (list (cons 'out y)))))

(define-class OnePoleFilter (EurorackModule)
  "Differentiable gentle 6 dB/oct Lowpass & Highpass filter (log V/Oct cutoff).\nInputs: 'in, 'cutoff (V/oct CV). Outputs: 'out ('lp), 'lp, 'hp."
  (fields (state (tensor '(0.0) 'dtype 'float32)) p-cutoff-voct)

  (constructor args
    "Create OnePoleFilter: `(OnePoleFilter [cutoff-hz=1500.0] [sr=48000])`."
    (let ((fc (if (>= (length args) 1) (list-ref args 0) 1500.0))
          (r  (if (>= (length args) 2) (list-ref args 1) 48000.0)))
      (setq sr (exact->inexact r)
            p-cutoff-voct (self 'register-param! 'cutoff-voct (hz->voct fc)))))

  (method (cutoff-hz)    (voct->hz ((p-cutoff-voct 'detach) 'item)))
  (method (input-jacks)  '(in cutoff))
  (method (output-jacks) '(out lp hp))
  (method (reset!)       (setq state (tensor '(0.0) 'dtype 'float32)) self)

  (method (process inputs nframes)
    (let* ((x   (%mod-in inputs 'in 0.0 nframes))
           (fcv (%mod-in-opt inputs 'cutoff nframes))
           (fc  (tensor-clamp (voct->hz (if fcv (+ p-cutoff-voct (* 4.0 fcv)) p-cutoff-voct)) 15.0 (* 0.45 sr)))
           (tau (/ 1.0 (* %mod-2pi fc)))
           (lp  (diff-slew x tau tau state sr))
           (hp  (- x lp)))
      (setq state ((lp 'slice 0 (- nframes 1) nframes) 'detach))
      (list (cons 'out lp) (cons 'lp lp) (cons 'hp hp)))))

(define-class CombFilter (EurorackModule)
  "Differentiable Resonant Comb / Flanger Filter.\nInputs: 'in, 'delay (ms CV), 'feedback. Output: 'out."
  (fields (buf (tensor-zeros '(4096) 'dtype 'float32)) p-ms p-fb p-mix)

  (constructor args
    "Create CombFilter: `(CombFilter [delay-ms=5.0] [feedback=0.65] [mix=0.5] [sr=48000])`."
    (let ((ms (if (>= (length args) 1) (list-ref args 0) 5.0))
          (fb (if (>= (length args) 2) (list-ref args 1) 0.65))
          (mx (if (>= (length args) 3) (list-ref args 2) 0.5))
          (r  (if (>= (length args) 4) (list-ref args 3) 48000.0)))
      (setq sr (exact->inexact r)
            p-ms  (self 'register-param! 'delay-ms ms)
            p-fb  (self 'register-param! 'feedback fb)
            p-mix (self 'register-param! 'mix mx))))

  (method (input-jacks)  '(in delay feedback))
  (method (output-jacks) '(out))
  (method (reset!)       (setq buf (tensor-zeros '(4096) 'dtype 'float32)) self)

  (method (process inputs nframes)
    (let* ((x    (%mod-in inputs 'in 0.0 nframes))
           (dcv  (%mod-in-opt inputs 'delay nframes))
           (fcv  (%mod-in-opt inputs 'feedback nframes))
           (ms   (tensor-clamp (+ p-ms (if dcv (* 4.0 dcv) 0.0)) 0.1 80.0))
           (ds   (* ms (/ sr 1000.0)))
           (fb   (tensor-clamp (+ p-fb (if fcv (* 0.4 fcv) 0.0)) -0.95 0.95))
           (wet  (diff-delay x ds fb buf))
           (mix  (tensor-clamp p-mix 0.0 1.0)))
      (list (cons 'out (+ (* (- 1.0 mix) x) (* mix wet)))))))

;; ==================== 4. Envelopes & LFOs ====================

(define-class LFO (EurorackModule)
  "Differentiable Low-Frequency Oscillator with simultaneous 'sine, 'tri, 'saw, 'square, and 'uni (0..1).\nInputs: 'rate (CV), 'fm."
  (fields (phase 0.0) (wave 'sine) p-rate p-depth)

  (constructor args
    "Create LFO: `(LFO [rate-hz=2.0] [depth=1.0] [wave='sine] [sr=48000])`."
    (let ((rt (if (>= (length args) 1) (list-ref args 0) 2.0))
          (dp (if (>= (length args) 2) (list-ref args 1) 1.0))
          (w  (if (>= (length args) 3) (list-ref args 2) 'sine))
          (r  (if (>= (length args) 4) (list-ref args 3) 48000.0)))
      (setq sr (exact->inexact r) wave w
            p-rate  (self 'register-param! 'rate rt)
            p-depth (self 'register-param! 'depth dp))))

  (method (input-jacks)  '(rate fm))
  (method (output-jacks) '(out sine tri saw square uni))
  (method (set-wave! w)  "Select primary LFO waveform ('sine, 'tri, 'saw, 'square, 'uni)." (setq wave w) self)
  (method (reset!)       (setq phase 0.0) self)

  (method (process inputs nframes)
    (let* ((rcv (%mod-in-opt inputs 'rate nframes))
           (fm  (%mod-in-opt inputs 'fm nframes))
           (hz  (tensor-clamp
                  (+ (* p-rate (if rcv (** 2.0 (* 2.0 rcv)) 1.0))
                     (if fm (* 3.0 fm) 0.0))
                  0.01 80.0))
           (dt  (/ (%mod-as-signal hz nframes) sr))
           (ph  (+ phase (tensor-cumsum dt 0)))
           (_   (let ((lp (((ph 'select 0 (- nframes 1)) 'detach) 'item)))
                  (setq phase (- lp (floor lp)))))
           (fph (%mod-frac ph))
           (s-sin (* p-depth (sin (* %mod-2pi ph))))
           (s-tri (* p-depth (- 1.0 (* 4.0 (abs (- fph 0.5))))))
           (s-saw (* p-depth (- (* 2.0 fph) 1.0)))
           (s-sq  (* p-depth (tanh (* 12.0 (sin (* %mod-2pi ph))))))
           (s-uni (* p-depth (+ 0.5 (* 0.5 (sin (* %mod-2pi ph))))))
           (out   (case wave
                    ((tri)    s-tri)
                    ((saw)    s-saw)
                    ((square) s-sq)
                    ((uni)    s-uni)
                    (else     s-sin))))
      (list (cons 'out out) (cons 'sine s-sin) (cons 'tri s-tri)
            (cons 'saw s-saw) (cons 'square s-sq) (cons 'uni s-uni)))))

(define-class ADSR (EurorackModule)
  "Differentiable Exponential ADSR Envelope Generator (exact C++17 BPTT).\nInputs: 'gate, 'attack, 'decay, 'sustain, 'release. Outputs: 'out, 'inv."
  (fields (state (tensor '(0.0 0.0) 'dtype 'float32))
          p-atk p-dec p-sus p-rel)

  (constructor args
    "Create ADSR: `(ADSR [attack=0.01] [decay=0.15] [sustain=0.6] [release=0.2] [sr=48000])`."
    (let ((a (if (>= (length args) 1) (list-ref args 0) 0.01))
          (d (if (>= (length args) 2) (list-ref args 1) 0.15))
          (s (if (>= (length args) 3) (list-ref args 2) 0.60))
          (l (if (>= (length args) 4) (list-ref args 3) 0.20))
          (r (if (>= (length args) 5) (list-ref args 4) 48000.0)))
      (setq sr (exact->inexact r)
            p-atk (self 'register-param! 'attack a)
            p-dec (self 'register-param! 'decay d)
            p-sus (self 'register-param! 'sustain s)
            p-rel (self 'register-param! 'release l))))

  (method (input-jacks)  '(gate attack decay sustain release))
  (method (output-jacks) '(out inv))
  (method (reset!)       (setq state (tensor '(0.0 0.0) 'dtype 'float32)) self)

  (method (process inputs nframes)
    (let* ((gate (%mod-in inputs 'gate 0.0 nframes))
           (acv  (%mod-in-opt inputs 'attack nframes))
           (dcv  (%mod-in-opt inputs 'decay nframes))
           (scv  (%mod-in-opt inputs 'sustain nframes))
           (rcv  (%mod-in-opt inputs 'release nframes))
           (a    (if acv (+ p-atk (* 0.2 acv)) p-atk))
           (d    (if dcv (+ p-dec (* 0.3 dcv)) p-dec))
           (s    (if scv (+ p-sus (* 0.5 scv)) p-sus))
           (rel  (if rcv (+ p-rel (* 0.4 rcv)) p-rel))
           (env  (diff-adsr gate a d s rel state sr)))
      (let* ((last-e (((env  'select 0 (- nframes 1)) 'detach) 'item))
             (last-g (((gate 'select 0 (- nframes 1)) 'detach) 'item))
             (prev-s ((state 'select 0 1) 'item))
             (max-e  (((env 'max) 'detach) 'item))
             (next-s (cond ((< last-g 0.5) 0.0)
                           ((or (>= max-e 0.995) (>= prev-s 1.5)) 2.0)
                           (else 1.0))))
        (setq state (tensor (list last-e next-s) 'dtype 'float32)))
      (list (cons 'out env) (cons 'inv (- 1.0 env))))))

(define-class SlewLimiter (EurorackModule)
  "Differentiable Buchla/Maths-style asymmetric Rise/Fall Slew Limiter (portamento & AR function gen).\nInputs: 'in, 'rise, 'fall. Output: 'out."
  (fields (state (tensor '(0.0) 'dtype 'float32)) p-rise p-fall)

  (constructor args
    "Create SlewLimiter: `(SlewLimiter [rise=0.02] [fall=0.05] [sr=48000])`."
    (let ((ri (if (>= (length args) 1) (list-ref args 0) 0.02))
          (fa (if (>= (length args) 2) (list-ref args 1) 0.05))
          (r  (if (>= (length args) 3) (list-ref args 2) 48000.0)))
      (setq sr (exact->inexact r)
            p-rise (self 'register-param! 'rise ri)
            p-fall (self 'register-param! 'fall fa))))

  (method (input-jacks)  '(in rise fall))
  (method (output-jacks) '(out))
  (method (reset!)       (setq state (tensor '(0.0) 'dtype 'float32)) self)

  (method (process inputs nframes)
    (let* ((x   (%mod-in inputs 'in 0.0 nframes))
           (rcv (%mod-in-opt inputs 'rise nframes))
           (fcv (%mod-in-opt inputs 'fall nframes))
           (ri  (if rcv (+ p-rise (* 0.1 rcv)) p-rise))
           (fa  (if fcv (+ p-fall (* 0.1 fcv)) p-fall))
           (y   (diff-slew x ri fa state sr)))
      (setq state ((y 'slice 0 (- nframes 1) nframes) 'detach))
      (list (cons 'out y)))))

;; ==================== 5. Control Voltage (CV) Processors ====================

(define-class Quantizer (EurorackModule)
  "Differentiable Musical Pitch Quantizer (Straight-Through Estimator preserves gradients!).\nSnaps 1V/Oct CV to any musical scale ('major, 'minor, 'pentatonic, 'dorian, 'blues, etc.).\nInputs: 'in. Outputs: 'out (quantized V/Oct), 'trig (note-change trigger)."
  (fields (scale-name 'pentatonic)
          (scale-semi '(0 2 4 5 7 9 11))
          (scale-t #f)
          p-root-semi)

  (constructor args
    "Create Quantizer: `(Quantizer [scale='pentatonic] [root-semitone=0.0])`."
    (let ((sc (if (>= (length args) 1) (list-ref args 0) 'pentatonic))
          (rt (if (>= (length args) 2) (list-ref args 1) 0.0)))
      (setq scale-name sc
            scale-semi (%mod-scale-semitones sc)
            ;; Include octave wrap (12) so nearest-note lookup is exact across boundaries
            scale-t    ((tensor (append scale-semi '(12))) 'to 'float32)
            p-root-semi (self 'register-param! 'root rt #f))))

  (method (set-scale! sc)
    "Change quantizer musical scale ('pentatonic, 'major, 'minor, 'dorian, 'blues, 'chromatic, etc.)."
    (setq scale-name sc
          scale-semi (%mod-scale-semitones sc)
          scale-t    ((tensor (append scale-semi '(12))) 'to 'float32))
    self)

  (method (input-jacks)  '(in))
  (method (output-jacks) '(out trig))

  (method (process inputs nframes)
    (let* ((x     (%mod-in inputs 'in 0.0 nframes))
           (semi  (- (* x 12.0) p-root-semi))
           (oct   ((tensor-floor (/ semi 12.0)) 'detach))
           (rem   (- semi (* oct 12.0)))
           ;; Broadcast [N, 1] vs [1, K] to find closest scale degree
           (dists (abs (- (rem 'unsqueeze 1) (scale-t 'unsqueeze 0))))
           (best-idx (tensor-argmin dists 1))
           ;; Gather nearest scale note cleanly using one-hot matmul (100% tensor ops!)
           (K     (car (scale-t 'shape)))
           (ks    (tensor-arange 0 K 1))
           (mask  ((= (best-idx 'unsqueeze 1) (ks 'unsqueeze 0)) 'to 'float32))
           (snapped (@ mask scale-t))
           (q-hard (/ (+ (* oct 12.0) snapped p-root-semi) 12.0))
           ;; Straight-Through Estimator (STE): exact quantized value forward, identity gradient backward!
           (q-ste  (+ x (( - q-hard x) 'detach)))
           ;; Change trigger pulse where quantized note jumps
           (prev   (tensor-cat (list (q-hard 'slice 0 0 1) (q-hard 'slice 0 0 (- nframes 1))) 0))
           (trig   ((> (abs (- q-hard prev)) 1e-3) 'to 'float32)))
      (list (cons 'out q-ste) (cons 'trig trig)))))

(define-class SampleAndHold (EurorackModule)
  "Differentiable Eurorack Sample-and-Hold (latches 'in on rising edge of 'trig).\nGradients flow from every held sample back to the latched input sample.\nInputs: 'in, 'trig. Output: 'out."
  (fields (state (tensor '(0.0 0.0) 'dtype 'float32)))

  (constructor ()
    (setq state (tensor '(0.0 0.0) 'dtype 'float32)))

  (method (input-jacks)  '(in trig))
  (method (output-jacks) '(out))
  (method (reset!)       (setq state (tensor '(0.0 0.0) 'dtype 'float32)) self)

  (method (process inputs nframes)
    (let* ((x    (%mod-in inputs 'in 0.0 nframes))
           (trig (%mod-in inputs 'trig 0.0 nframes))
           (y    (diff-sh x trig state))
           (last-y (((y 'select 0 (- nframes 1)) 'detach) 'item))
           (last-t (if (>= (((trig 'select 0 (- nframes 1)) 'detach) 'item) 0.5) 1.0 0.0)))
      (setq state (tensor (list last-y last-t) 'dtype 'float32))
      (list (cons 'out y)))))

(define-class Attenuverter (EurorackModule)
  "Differentiable Precision CV/Audio Attenuverter (scale * in + offset).\nInputs: 'in, 'scale, 'offset. Outputs: 'out, 'inv."
  (fields p-scale p-offset)

  (constructor args
    "Create Attenuverter: `(Attenuverter [scale=1.0] [offset=0.0])`."
    (let ((s (if (>= (length args) 1) (list-ref args 0) 1.0))
          (o (if (>= (length args) 2) (list-ref args 1) 0.0)))
      (setq p-scale  (self 'register-param! 'scale s)
            p-offset (self 'register-param! 'offset o))))

  (method (input-jacks)  '(in scale offset))
  (method (output-jacks) '(out inv))
  (method (process inputs nframes)
    (let* ((x   (%mod-in inputs 'in 0.0 nframes))
           (scv (%mod-in-opt inputs 'scale nframes))
           (ocv (%mod-in-opt inputs 'offset nframes))
           (sc  (+ p-scale (if scv scv 0.0)))
           (of  (+ p-offset (if ocv ocv 0.0)))
           (y   (+ (* sc x) of)))
      (list (cons 'out y) (cons 'inv (- y))))))

(define-class Clock (EurorackModule)
  "Eurorack Master Tempo Clock.\nOutputs: 'trig (1-sample pulses), 'gate (50% duty), 'ramp (0..1 phase), 'div2, 'div4."
  (fields (bpm 120.0) (subdiv 4.0) (phase 0.0) (step-count 0))

  (constructor args
    "Create Clock: `(Clock [bpm=120.0] [subdiv=4.0 (16th notes)] [sr=48000])`."
    (let ((b (if (>= (length args) 1) (list-ref args 0) 120.0))
          (s (if (>= (length args) 2) (list-ref args 1) 4.0))
          (r (if (>= (length args) 3) (list-ref args 2) 48000.0)))
      (setq bpm (exact->inexact b) subdiv (exact->inexact s) sr (exact->inexact r))))

  (method (input-jacks)  '())
  (method (output-jacks) '(out trig gate ramp div2 div4))
  (method (set-bpm! b)    "Set clock tempo in BPM." (setq bpm (max 10.0 (exact->inexact b))) self)
  (method (set-subdiv! s) "Set clock subdivision per beat (e.g. 1, 2, 4, 8)." (setq subdiv (max 0.25 (exact->inexact s))) self)
  (method (reset!)       (setq phase 0.0 step-count 0) self)

  (method (process inputs nframes)
    (let* ((hz   (* (/ bpm 60.0) subdiv))
           (dt   (/ hz sr))
           (idx  ((tensor-arange 0 nframes 1) 'to 'float32))
           (ph   (+ phase (* idx dt)))
           (fl   (tensor-floor ph))
           (fl-p (tensor-cat (list (tensor (list (floor (- phase dt))) 'dtype 'float32)
                                   (fl 'slice 0 0 (- nframes 1))) 0))
           (trig ((> (- fl fl-p) 0.5) 'to 'float32))
           (ramp (- ph fl))
           (gate ((< ramp 0.5) 'to 'float32))
           (step-abs (+ (exact->inexact step-count) fl))
           (div2 ((< (%mod-frac (/ step-abs 2.0)) 0.5) 'to 'float32))
           (div4 ((< (%mod-frac (/ step-abs 4.0)) 0.5) 'to 'float32)))
      (let* ((end-ph (+ phase (* nframes dt)))
             (adv    (inexact->exact (floor end-ph))))
        (setq phase (- end-ph (floor end-ph))
              step-count (+ step-count adv)))
      (list (cons 'out trig) (cons 'trig trig) (cons 'gate gate)
            (cons 'ramp ramp) (cons 'div2 div2) (cons 'div4 div4)))))

(define-class StepSequencer (EurorackModule)
  "Differentiable Eurorack Step Sequencer with learnable step CV pitches!\nInputs: 'trig. Outputs: 'out ('cv), 'cv, 'gate."
  (fields (nsteps 8) (cur-step 0) (prev-hi #f) p-steps gate-list)

  (constructor args
    "Create StepSequencer: `(StepSequencer [voct-list] [gate-list])`."
    (let* ((sv (if (>= (length args) 1) (list-ref args 0)
                   (map midi->voct '(60 63 67 70 72 70 67 63))))
           (n  (length sv))
           (gl (if (>= (length args) 2) (list-ref args 1)
                   (let loop ((k 0) (acc '()))
                     (if (>= k n) acc (loop (+ k 1) (cons 1.0 acc)))))))
      (setq nsteps n gate-list gl
            p-steps (self 'register-param! 'steps sv))))

  (method (input-jacks)  '(trig))
  (method (output-jacks) '(out cv gate))
  (method (set-step! idx voct)
    "Set step `idx` (0..nsteps-1) V/Oct pitch value in-place."
    (when (and (>= idx 0) (< idx nsteps))
      (let ((vals (let loop ((i 0) (acc '()))
                    (if (>= i nsteps) (reverse acc)
                        (loop (+ i 1)
                              (cons (if (= i idx) (exact->inexact voct)
                                        (((p-steps 'select 0 i) 'detach) 'item))
                                    acc))))))
        (self 'set-param! 'steps vals)))
    self)
  (method (set-gate! idx g)
    "Set step `idx` (0..nsteps-1) gate state (0.0 or 1.0)."
    (when (and (>= idx 0) (< idx nsteps))
      (setq gate-list
            (let loop ((i 0) (xs gate-list) (acc '()))
              (cond ((null? xs) (reverse acc))
                    ((= i idx) (loop (+ i 1) (cdr xs) (cons (exact->inexact g) acc)))
                    (else (loop (+ i 1) (cdr xs) (cons (car xs) acc)))))))
    self)
  (method (reset!)       (setq cur-step 0 prev-hi #f) self)

  (method (process inputs nframes)
    (let* ((trig      ((%mod-in inputs 'trig 0.0 nframes) 'detach))
           (prev-t    (tensor (list (if prev-hi 1.0 0.0)) 'dtype 'float32))
           (prev-trig (if (> nframes 1)
                          (tensor-cat (list prev-t (trig 'slice 0 0 (- nframes 1))) 0)
                          prev-t))
           ;; Vectorized rising-edge detection (zero per-sample Scheme loop!)
           (edges     (* ((>= trig 0.5) 'to 'int64)
                         ((< prev-trig 0.5) 'to 'int64)))
           (step-idx  (% (+ cur-step (tensor-cumsum edges 0)) nsteps))
           ;; Differentiable gather from learnable `p-steps` via one-hot matmul!
           (ks        (tensor-arange 0 nsteps 1))
           (mask      ((= (step-idx 'unsqueeze 1) (ks 'unsqueeze 0)) 'to 'float32))
           (cv        (@ mask p-steps))
           (g-ten     (tensor gate-list 'dtype 'float32))
           (gate      (@ mask g-ten)))
      (setq cur-step ((step-idx 'select 0 (- nframes 1)) 'item)
            prev-hi  (>= ((trig 'select 0 (- nframes 1)) 'item) 0.5))
      (list (cons 'out cv) (cons 'cv cv) (cons 'gate gate)))))

(define-class MidiToCV (EurorackModule)
  "Bridge live ALSA/PipeWire MIDI events (`lib/music.scm`) into Eurorack CV jacks.\nOutputs: 'v/oct, 'gate, 'vel, 'mod, 'bend."
  (fields (cur-voct 0.0) (cur-gate 0.0) (cur-vel 0.0) (cur-mod 0.0) (cur-bend 0.0) (cur-note -1))

  (constructor ()
    self)

  (method (input-jacks)  '())
  (method (output-jacks) '(out v/oct gate vel mod bend))
  (method (reset!)       (setq cur-gate 0.0 cur-note -1) self)

  (method (handle-midi! ev)
    "Feed a MIDI event from `(midi 'poll)` into this CV converter."
    (when (pair? ev)
      (case (car ev)
        ((note-on)
         (let ((n (caddr ev)) (v (cadddr ev)))
           (if (> v 0)
               (setq cur-note n cur-voct (midi->voct n)
                     cur-gate 1.0 cur-vel (/ (exact->inexact v) 127.0))
               (when (= n cur-note) (setq cur-gate 0.0)))))
        ((note-off)
         (when (= (caddr ev) cur-note) (setq cur-gate 0.0)))
        ((pitch-bend)
         (setq cur-bend (* (/ (exact->inexact (caddr ev)) 8192.0) (/ 2.0 12.0))))
        ((cc)
         (when (= (caddr ev) 1)
           (setq cur-mod (/ (exact->inexact (cadddr ev)) 127.0))))))
    self)

  (method (process inputs nframes)
    (let ((voct (tensor-full (list nframes) (+ cur-voct cur-bend) 'dtype 'float32))
          (gate (tensor-full (list nframes) cur-gate 'dtype 'float32))
          (vel  (tensor-full (list nframes) cur-vel  'dtype 'float32))
          (mod  (tensor-full (list nframes) cur-mod  'dtype 'float32))
          (bend (tensor-full (list nframes) cur-bend 'dtype 'float32)))
      (list (cons 'out voct) (cons 'v/oct voct) (cons 'gate gate)
            (cons 'vel vel) (cons 'mod mod) (cons 'bend bend)))))

;; ==================== 6. Differentiable Audio Effects ====================

(define-class DelayFX (EurorackModule)
  "Differentiable Modulated Feedback Delay / Echo.\nInputs: 'in, 'time (CV), 'feedback, 'mix. Output: 'out."
  (fields (max-samp 48000) (buf #f) p-ms p-fb p-mix)

  (constructor args
    "Create DelayFX: `(DelayFX [time-ms=220.0] [feedback=0.45] [mix=0.35] [max-ms=1000.0] [sr=48000])`."
    (let* ((ms  (if (>= (length args) 1) (list-ref args 0) 220.0))
           (fb  (if (>= (length args) 2) (list-ref args 1) 0.45))
           (mx  (if (>= (length args) 3) (list-ref args 2) 0.35))
           (mms (if (>= (length args) 4) (list-ref args 3) 1000.0))
           (r   (if (>= (length args) 5) (list-ref args 4) 48000.0)))
      (setq sr (exact->inexact r)
            max-samp (max 64 (inexact->exact (round (* mms (/ sr 1000.0)))))
            buf (tensor-zeros (list max-samp) 'dtype 'float32)
            p-ms  (self 'register-param! 'time-ms ms)
            p-fb  (self 'register-param! 'feedback fb)
            p-mix (self 'register-param! 'mix mx))))

  (method (input-jacks)  '(in time feedback mix))
  (method (output-jacks) '(out))
  (method (reset!)       (setq buf (tensor-zeros (list max-samp) 'dtype 'float32)) self)

  (method (process inputs nframes)
    (let* ((x   (%mod-in inputs 'in 0.0 nframes))
           (tcv (%mod-in-opt inputs 'time nframes))
           (fcv (%mod-in-opt inputs 'feedback nframes))
           (mcv (%mod-in-opt inputs 'mix nframes))
           (ms  (tensor-clamp (+ p-ms (if tcv (* 40.0 tcv) 0.0)) 0.5 (* 1000.0 (/ (- max-samp 2) sr))))
           (ds  (* ms (/ sr 1000.0)))
           (fb  (tensor-clamp (+ p-fb (if fcv (* 0.4 fcv) 0.0)) -0.95 0.95))
           (mix (tensor-clamp (+ p-mix (if mcv (* 0.5 mcv) 0.0)) 0.0 1.0))
           (wet (diff-delay x ds fb buf)))
      (setq buf (%mod-delay-advance buf x fb wet))
      (list (cons 'out (+ (* (- 1.0 mix) x) (* mix wet)))))))

(define-class ChorusFX (EurorackModule)
  "Differentiable Analog BBD Chorus (LFO-modulated fractional delay).\nInputs: 'in, 'rate, 'depth, 'mix. Output: 'out."
  (fields (phase 0.0) (buf (tensor-zeros '(2048) 'dtype 'float32))
          p-rate p-depth p-mix)

  (constructor args
    "Create ChorusFX: `(ChorusFX [rate-hz=0.8] [depth-ms=3.5] [mix=0.45] [sr=48000])`."
    (let ((rt (if (>= (length args) 1) (list-ref args 0) 0.8))
          (dp (if (>= (length args) 2) (list-ref args 1) 3.5))
          (mx (if (>= (length args) 3) (list-ref args 2) 0.45))
          (r  (if (>= (length args) 4) (list-ref args 3) 48000.0)))
      (setq sr (exact->inexact r)
            p-rate  (self 'register-param! 'rate rt)
            p-depth (self 'register-param! 'depth dp)
            p-mix   (self 'register-param! 'mix mx))))

  (method (input-jacks)  '(in rate depth mix))
  (method (output-jacks) '(out))
  (method (reset!)       (setq phase 0.0 buf (tensor-zeros '(2048) 'dtype 'float32)) self)

  (method (process inputs nframes)
    (let* ((x   (%mod-in inputs 'in 0.0 nframes))
           (dt  (/ (%mod-as-signal (tensor-clamp p-rate 0.05 10.0) nframes) sr))
           (ph  (+ phase (tensor-cumsum dt 0)))
           (_   (let ((lp (((ph 'select 0 (- nframes 1)) 'detach) 'item)))
                  (setq phase (- lp (floor lp)))))
           (ms  (+ 10.0 (* (tensor-clamp p-depth 0.1 8.0) (sin (* %mod-2pi ph)))))
           (ds  (* ms (/ sr 1000.0)))
           (wet (diff-delay x ds (tensor '(0.15) 'dtype 'float32) buf))
           (mix (tensor-clamp p-mix 0.0 1.0)))
      (list (cons 'out (+ (* (- 1.0 mix) x) (* mix wet)))))))

(define-class OverdriveFX (EurorackModule)
  "Differentiable Asymmetric Analog Tube/Diode Overdrive.\nInputs: 'in, 'drive, 'mix. Output: 'out."
  (fields p-drive p-asym p-mix)

  (constructor args
    "Create OverdriveFX: `(OverdriveFX [drive=3.0] [asym=0.15] [mix=1.0])`."
    (let ((d (if (>= (length args) 1) (list-ref args 0) 3.0))
          (a (if (>= (length args) 2) (list-ref args 1) 0.15))
          (m (if (>= (length args) 3) (list-ref args 2) 1.0)))
      (setq p-drive (self 'register-param! 'drive d)
            p-asym  (self 'register-param! 'asym a)
            p-mix   (self 'register-param! 'mix m))))

  (method (input-jacks)  '(in drive mix))
  (method (output-jacks) '(out))
  (method (process inputs nframes)
    (let* ((x   (%mod-in inputs 'in 0.0 nframes))
           (dcv (%mod-in-opt inputs 'drive nframes))
           (dr  (tensor-clamp (+ p-drive (if dcv (* 3.0 dcv) 0.0)) 0.5 15.0))
           (wet (- (tanh (+ (* dr x) p-asym)) (tanh p-asym)))
           (mix (tensor-clamp p-mix 0.0 1.0)))
      (list (cons 'out (+ (* (- 1.0 mix) x) (* mix wet)))))))

(define-class ReverbFX (EurorackModule)
  "Differentiable 4-Comb Schroeder Algorithmic Reverb (exact BPTT through delay bank).\nInputs: 'in, 'decay, 'mix. Output: 'out."
  (fields (b1 (tensor-zeros '(2048) 'dtype 'float32))
          (b2 (tensor-zeros '(2048) 'dtype 'float32))
          (b3 (tensor-zeros '(2048) 'dtype 'float32))
          (b4 (tensor-zeros '(2048) 'dtype 'float32))
          p-decay p-mix)

  (constructor args
    "Create ReverbFX: `(ReverbFX [decay=0.75] [mix=0.3] [sr=48000])`."
    (let ((dc (if (>= (length args) 1) (list-ref args 0) 0.75))
          (mx (if (>= (length args) 2) (list-ref args 1) 0.30))
          (r  (if (>= (length args) 3) (list-ref args 2) 48000.0)))
      (setq sr (exact->inexact r)
            p-decay (self 'register-param! 'decay dc)
            p-mix   (self 'register-param! 'mix mx))))

  (method (input-jacks)  '(in decay mix))
  (method (output-jacks) '(out))
  (method (reset!)
    (setq b1 (tensor-zeros '(2048) 'dtype 'float32)
          b2 (tensor-zeros '(2048) 'dtype 'float32)
          b3 (tensor-zeros '(2048) 'dtype 'float32)
          b4 (tensor-zeros '(2048) 'dtype 'float32))
    self)

  (method (process inputs nframes)
    (let* ((x   (%mod-in inputs 'in 0.0 nframes))
           (dcv (%mod-in-opt inputs 'decay nframes))
           (fb  (tensor-clamp (+ p-decay (if dcv (* 0.25 dcv) 0.0)) 0.05 0.94))
           (s   (/ sr 48000.0))
           (c1  (diff-delay x (tensor (list (* 1557.0 s)) 'dtype 'float32) fb b1))
           (c2  (diff-delay x (tensor (list (* 1617.0 s)) 'dtype 'float32) fb b2))
           (c3  (diff-delay x (tensor (list (* 1491.0 s)) 'dtype 'float32) fb b3))
           (c4  (diff-delay x (tensor (list (* 1422.0 s)) 'dtype 'float32) fb b4))
           (wet (* 0.25 (+ c1 c2 c3 c4)))
           (mix (tensor-clamp p-mix 0.0 1.0)))
      (setq b1 (%mod-delay-advance b1 x fb c1)
            b2 (%mod-delay-advance b2 x fb c2)
            b3 (%mod-delay-advance b3 x fb c3)
            b4 (%mod-delay-advance b4 x fb c4))
      (list (cons 'out (+ (* (- 1.0 mix) x) (* mix wet)))))))

;; ==================== 6b. EMS VCS3 / Synthi AKS Modules ====================

(define-class VCS3Oscillator (EurorackModule)
  "Differentiable EMS VCS3 / Synthi AKS Oscillator (`'osc1`, `'osc2`, or `'osc3`).
  - `'osc1`: 1 Hz .. 10 kHz; `'out1` = shapeable Sine, `'out2` = Sawtooth
  - `'osc2`: 1 Hz .. 10 kHz; `'out1` = Pulse/Square (PWM via shape), `'out2` = Ramp/Triangle/Saw (skew via shape)
  - `'osc3`: 0.025 Hz .. 500 Hz (LFO/Audio); `'out1` = Pulse/Square, `'out2` = Ramp/Triangle/Saw
Inputs: `'v/oct`, `'fm`, `'shape`. Outputs: `'out1`, `'out2`, `'out`.
Params: `'voct` (pitch), `'shape` (0..1), `'level1` (0..1), `'level2` (0..1), `'fm-amt`."
  (fields (phase 0.0) (kind 'osc1)
          p-voct p-shape p-level1 p-level2 p-fm-amt)

  (constructor args
    "Create VCS3Oscillator: `(VCS3Oscillator [kind='osc1 ('osc1/'osc2/'osc3)] [voct=0.0] [shape=0.5] [level1=0.7] [level2=0.7] [sr=48000])`."
    (let ((k   (if (>= (length args) 1) (list-ref args 0) 'osc1))
          (v0  (if (>= (length args) 2) (list-ref args 1) 0.0))
          (sh  (if (>= (length args) 3) (list-ref args 2) 0.5))
          (l1  (if (>= (length args) 4) (list-ref args 3) 0.7))
          (l2  (if (>= (length args) 5) (list-ref args 4) 0.7))
          (r   (if (>= (length args) 6) (list-ref args 5) 48000.0)))
      (setq sr (exact->inexact r) kind k)
      (setq p-voct   (self 'register-param! 'voct v0)
            p-shape  (self 'register-param! 'shape sh)
            p-level1 (self 'register-param! 'level1 l1)
            p-level2 (self 'register-param! 'level2 l2)
            p-fm-amt (self 'register-param! 'fm-amt 1.0))))

  (method (input-jacks)  '(v/oct fm shape))
  (method (output-jacks) '(out out1 out2))
  (method (reset!)       (setq phase 0.0) self)
  (method (freq-hz)
    (let ((v ((p-voct 'detach) 'item)))
      (if (eq? kind 'osc3)
          (* 4.0 (expt 2.0 v))
          (* %mod-c4 (expt 2.0 v)))))

  (method (process inputs nframes)
    (let* ((voct-in (%mod-in-opt inputs 'v/oct nframes))
           (fm-in   (%mod-in-opt inputs 'fm nframes))
           (sh-in   (%mod-in-opt inputs 'shape nframes))
           (voct    (+ p-voct
                       (if voct-in voct-in 0.0)
                       (if fm-in (* p-fm-amt fm-in) 0.0)))
           (base-hz (if (eq? kind 'osc3)
                        (* 4.0 (** 2.0 voct))
                        (voct->hz voct)))
           (min-hz  (if (eq? kind 'osc3) 0.025 1.0))
           (max-hz  (if (eq? kind 'osc3) 800.0 (* 0.45 sr)))
           (hz      (tensor-clamp base-hz min-hz max-hz))
           (dt      (/ (%mod-as-signal hz nframes) sr))
           (ph-acc  (+ phase (tensor-cumsum dt 0)))
           (_       (let ((last-p (((ph-acc 'select 0 (- nframes 1)) 'detach) 'item)))
                      (setq phase (- last-p (floor last-p)))))
           (fph     (%mod-frac ph-acc))
           (sh      (tensor-clamp (+ p-shape (if sh-in (* 0.45 sh-in) 0.0)) 0.04 0.96))
           ;; Differentiable skewed triangle/ramp/saw (shape=0.5 -> triangle, 0.05 -> saw down, 0.95 -> saw up)
           (skew-up   (- (* 2.0 (/ fph sh)) 1.0))
           (skew-dn   (- 1.0 (* 2.0 (/ (- fph sh) (- 1.0 sh)))))
           (s-tri-saw (tensor-where (fph 'lt sh) skew-up skew-dn))
           ;; Differentiable pulse/square with PWM controlled by shape
           (s-sin-raw (sin (* %mod-2pi ph-acc)))
           (s-pulse   (tanh (* 12.0 (- s-sin-raw (cos (* %mod-pi sh))))))
           ;; VCS3 Osc 1 shapeable Sine (shape=0.5 pure sine; away from 0.5 introduces warm asymmetric wavebending)
           (skew-amt  (* 2.2 (- sh 0.5)))
           (s-vcs-sin (sin (+ (* %mod-2pi ph-acc) (* skew-amt (cos (* %mod-2pi ph-acc))))))
           ;; VCS3 Osc 1 Sawtooth
           (s-saw     (- (* 2.0 fph) 1.0))
           (raw1      (if (eq? kind 'osc1) s-vcs-sin s-pulse))
           (raw2      (if (eq? kind 'osc1) s-saw s-tri-saw))
           (l1        (tensor-clamp p-level1 0.0 1.2))
           (l2        (tensor-clamp p-level2 0.0 1.2))
           (o1        (* l1 raw1))
           (o2        (* l2 raw2)))
      (list (cons 'out  (+ o1 o2))
            (cons 'out1 o1)
            (cons 'out2 o2)))))

(define-class DiodeLadderFilter (EurorackModule)
  "Differentiable EMS VCS3 18 dB/oct Diode Ladder Filter / Self-Oscillating Resonator.
Inputs: `'in`, `'cutoff`, `'res`. Output: `'out`.
Params: `'cutoff-voct`, `'res` (response up to self-oscillation), `'drive`, `'level`."
  (fields (st (tensor-zeros '(4) 'dtype 'float32))
          p-cutoff p-res p-drive p-level)

  (constructor args
    "Create DiodeLadderFilter: `(DiodeLadderFilter [cutoff-hz=900] [res=0.35] [level=0.8] [drive=1.6] [sr=48000])`."
    (let ((fc  (if (>= (length args) 1) (list-ref args 0) 900.0))
          (res (if (>= (length args) 2) (list-ref args 1) 0.35))
          (lvl (if (>= (length args) 3) (list-ref args 2) 0.80))
          (drv (if (>= (length args) 4) (list-ref args 3) 1.60))
          (r   (if (>= (length args) 5) (list-ref args 4) 48000.0)))
      (setq sr (exact->inexact r)
            p-cutoff (self 'register-param! 'cutoff-voct (hz->voct fc))
            p-res    (self 'register-param! 'res res)
            p-drive  (self 'register-param! 'drive drv)
            p-level  (self 'register-param! 'level lvl))))

  (method (input-jacks)  '(in cutoff res))
  (method (output-jacks) '(out))
  (method (reset!)       (setq st (tensor-zeros '(4) 'dtype 'float32)) self)
  (method (cutoff-hz)    (voct->hz ((p-cutoff 'detach) 'item)))
  (method (set-cutoff-hz! hz) (self 'set-param! 'cutoff-voct (hz->voct hz)) self)

  (method (process inputs nframes)
    (let* ((x     (%mod-in inputs 'in 0.0 nframes))
           (c-in  (%mod-in-opt inputs 'cutoff nframes))
           (r-in  (%mod-in-opt inputs 'res nframes))
           (fc    (tensor-clamp (voct->hz (+ p-cutoff (if c-in (* 3.2 c-in) 0.0))) 18.0 (* 0.42 sr)))
           (res   (tensor-clamp (+ p-res (if r-in (* 0.5 r-in) 0.0)) 0.0 0.992))
           ;; Tiny thermal noise seed enables authentic self-oscillation at high Response!
           (seed  (* 1e-4 (tensor-randn (list nframes) 'dtype 'float32)))
           ;; Asymmetric diode warmth into compiled C++17 ladder core
           (x-in  (+ x (* 0.08 (* x x)) seed))
           (y-raw (diff-ladder x-in fc res p-drive st sr))
           (y     (* (tensor-clamp p-level 0.0 1.5) (tanh (* 1.15 y-raw)))))
      (setq st (tensor-full '(4) (((y-raw 'select 0 (- nframes 1)) 'detach) 'item) 'dtype 'float32))
      (list (cons 'out y)))))

(define-class TrapezoidEnv (EurorackModule)
  "Differentiable EMS VCS3 Envelope Shaper (4-stage Attack / On / Decay / Off Trapezoid + Built-in VCA).
When `'off` < 9.5, auto-cycles continuously; when `'off` >= 9.5, enters Manual single-shot mode triggered by `'gate` or `(env 'trigger!)`.
Inputs: `'in` (audio to VCA), `'gate` (trigger/gate), `'decay` (decay CV).
Outputs: `'signal` (VCA-shaped audio), `'trapezoid` (envelope CV), `'out` (alias `'signal`)."
  (fields (st (tensor '(0.0 3.0 0.0 0.0) 'dtype 'float32))
          (manual-gate? #f)
          (pending-trig? #f)
          p-attack p-on p-decay p-off p-trap-lvl p-sig-lvl)

  (constructor args
    "Create TrapezoidEnv: `(TrapezoidEnv [attack=0.015] [on=0.12] [decay=0.35] [off=3.5] [trap-lvl=0.8] [sig-lvl=0.8] [sr=48000])`."
    (let ((a  (if (>= (length args) 1) (list-ref args 0) 0.015))
          (on (if (>= (length args) 2) (list-ref args 1) 0.12))
          (d  (if (>= (length args) 3) (list-ref args 2) 0.35))
          (of (if (>= (length args) 4) (list-ref args 3) 3.5))
          (tl (if (>= (length args) 5) (list-ref args 4) 0.8))
          (sl (if (>= (length args) 6) (list-ref args 5) 0.8))
          (r  (if (>= (length args) 7) (list-ref args 6) 48000.0)))
      (setq sr (exact->inexact r)
            p-attack   (self 'register-param! 'attack a)
            p-on       (self 'register-param! 'on on)
            p-decay    (self 'register-param! 'decay d)
            p-off      (self 'register-param! 'off of)
            p-trap-lvl (self 'register-param! 'trap-level tl)
            p-sig-lvl  (self 'register-param! 'sig-level sl))))

  (method (input-jacks)  '(in gate decay))
  (method (output-jacks) '(out signal trapezoid))
  (method (reset!)
    (setq st (tensor '(0.0 3.0 0.0 0.0) 'dtype 'float32)
          manual-gate? #f
          pending-trig? #f)
    self)
  (method (trigger!)
    "Momentarily press the VCS3 red Envelope Trigger button."
    (setq pending-trig? #t)
    self)
  (method (set-manual-gate! on?)
    "Hold or release the VCS3 red Envelope Trigger button."
    (setq manual-gate? (and on? #t))
    (when on? (setq pending-trig? #t))
    self)

  (method (process inputs nframes)
    (let* ((x      (%mod-in inputs 'in 0.0 nframes))
           (g-in   (%mod-in-opt inputs 'gate nframes))
           (d-in   (%mod-in-opt inputs 'decay nframes))
           (g-base (if g-in g-in (tensor-zeros (list nframes) 'dtype 'float32)))
           (g-man  (cond
                     (manual-gate?  (tensor-ones (list nframes) 'dtype 'float32))
                     (pending-trig? (begin
                                      (setq pending-trig? #f)
                                      (let ((k (min 32 nframes)))
                                        (if (< k nframes)
                                            (tensor-cat (list (tensor-ones (list k) 'dtype 'float32)
                                                              (tensor-zeros (list (- nframes k)) 'dtype 'float32)) 0)
                                            (tensor-ones (list nframes) 'dtype 'float32)))))
                     (else          (tensor-zeros (list nframes) 'dtype 'float32))))
           (gate   (tensor-maximum g-base g-man))
           ;; Voltage-controlled Decay time (exponential modulation around p-decay)
           (dec-t  (if d-in
                       (tensor-clamp (* p-decay (** 2.0 (* 2.5 d-in))) 0.002 8.0)
                       (tensor-clamp p-decay 0.002 8.0)))
           (atk-t  (tensor-clamp p-attack 0.002 8.0))
           (on-t   (tensor-clamp p-on 0.0 8.0))
           (off-t  (tensor-clamp p-off 0.0 10.0))
           (res    (diff-trapezoid gate atk-t on-t dec-t off-t st sr))
           (env    (res 'slice 0 0 nframes))
           (new-st ((res 'slice 0 nframes (+ nframes 4)) 'detach))
           (trap   (* p-trap-lvl env))
           (sig    (* p-sig-lvl env x)))
      (setq st new-st)
      (list (cons 'out       sig)
            (cons 'signal    sig)
            (cons 'trapezoid trap)))))

(define-class SpringReverb (EurorackModule)
  "Differentiable EMS VCS3 Metallic Twin-Spring Reverberation Tank with VC Mix.
Inputs: `'in`, `'mix` (VC mix!), `'decay`. Output: `'out`.
Params: `'mix` (0..1), `'decay` (0.1..0.92), `'level` (0..1.5)."
  (fields (b1 (tensor-zeros '(2400) 'dtype 'float32))
          (b2 (tensor-zeros '(2400) 'dtype 'float32))
          (b3 (tensor-zeros '(2400) 'dtype 'float32))
          (lp-st (tensor '(0.0) 'dtype 'float32))
          p-mix p-decay p-level)

  (constructor args
    "Create SpringReverb: `(SpringReverb [mix=0.35] [decay=0.72] [level=0.85] [sr=48000])`."
    (let ((mx (if (>= (length args) 1) (list-ref args 0) 0.35))
          (dc (if (>= (length args) 2) (list-ref args 1) 0.72))
          (lv (if (>= (length args) 3) (list-ref args 2) 0.85))
          (r  (if (>= (length args) 4) (list-ref args 3) 48000.0)))
      (setq sr (exact->inexact r)
            p-mix   (self 'register-param! 'mix mx)
            p-decay (self 'register-param! 'decay dc)
            p-level (self 'register-param! 'level lv))))

  (method (input-jacks)  '(in mix decay))
  (method (output-jacks) '(out))
  (method (reset!)
    (setq b1 (tensor-zeros '(2400) 'dtype 'float32)
          b2 (tensor-zeros '(2400) 'dtype 'float32)
          b3 (tensor-zeros '(2400) 'dtype 'float32)
          lp-st (tensor '(0.0) 'dtype 'float32))
    self)

  (method (process inputs nframes)
    (let* ((x   (%mod-in inputs 'in 0.0 nframes))
           (mcv (%mod-in-opt inputs 'mix nframes))
           (dcv (%mod-in-opt inputs 'decay nframes))
           (mix (tensor-clamp (+ p-mix (if mcv (* 0.5 mcv) 0.0)) 0.0 1.0))
           (fb  (tensor-clamp (+ p-decay (if dcv (* 0.25 dcv) 0.0)) 0.05 0.92))
           (s   (/ sr 48000.0))
           ;; Twin-spring characteristic prime delay lengths (~23ms, 31ms, 41ms) with bright metallic chirp
           (c1  (diff-delay x (tensor (list (* 1103.0 s)) 'dtype 'float32) fb b1))
           (c2  (diff-delay x (tensor (list (* 1487.0 s)) 'dtype 'float32) (* -0.92 fb) b2))
           (c3  (diff-delay (+ c1 (* 0.5 c2)) (tensor (list (* 1973.0 s)) 'dtype 'float32) (* 0.82 fb) b3))
           (wet-raw (* 0.42 (+ c1 c2 c3)))
           ;; Band-limit spring tank slightly (warm spring box coloration)
           (wet (diff-slew wet-raw (tensor '(0.00018) 'dtype 'float32)
                           (tensor '(0.00018) 'dtype 'float32) lp-st sr))
           (out (* (tensor-clamp p-level 0.0 1.5) (+ (* (- 1.0 mix) x) (* mix (tanh wet))))))
      (setq b1 (%mod-delay-advance b1 x fb c1)
            b2 (%mod-delay-advance b2 x (* -0.92 fb) c2)
            b3 (%mod-delay-advance b3 (+ c1 (* 0.5 c2)) (* 0.82 fb) c3)
            lp-st ((wet 'slice 0 (- nframes 1) nframes) 'detach))
      (list (cons 'out out)))))

(define-class Joystick (EurorackModule)
  "EMS VCS3 / Synthi AKS 2-Axis X/Y Joystick Controller with Horizontal & Vertical Range attenuators.
Outputs: `'x` (Horizontal CV), `'y` (Vertical CV), `'out` (alias `'x`).
Params: `'x` (-1..+1), `'y` (-1..+1), `'range-x` (0..1), `'range-y` (0..1)."
  (fields (sx (tensor '(0.0) 'dtype 'float32))
          (sy (tensor '(0.0) 'dtype 'float32))
          p-x p-y p-rx p-ry)

  (constructor args
    "Create Joystick: `(Joystick [range-x=0.8] [range-y=0.8] [sr=48000])`."
    (let ((rx (if (>= (length args) 1) (list-ref args 0) 0.8))
          (ry (if (>= (length args) 2) (list-ref args 1) 0.8))
          (r  (if (>= (length args) 3) (list-ref args 2) 48000.0)))
      (setq sr (exact->inexact r)
            p-x  (self 'register-param! 'x 0.0)
            p-y  (self 'register-param! 'y 0.0)
            p-rx (self 'register-param! 'range-x rx)
            p-ry (self 'register-param! 'range-y ry))))

  (method (input-jacks)  '())
  (method (output-jacks) '(out x y))
  (method (reset!)
    (setq sx (tensor '(0.0) 'dtype 'float32)
          sy (tensor '(0.0) 'dtype 'float32))
    self)
  (method (set-xy! xv yv)
    "Set joystick position (`xv`, `yv` in [-1.0, +1.0])."
    (self 'set-param! 'x (max -1.0 (min 1.0 (exact->inexact xv))))
    (self 'set-param! 'y (max -1.0 (min 1.0 (exact->inexact yv))))
    self)

  (method (process inputs nframes)
    (let* ((tx (%mod-as-signal (* p-x (tensor-clamp p-rx 0.0 1.5)) nframes))
           (ty (%mod-as-signal (* p-y (tensor-clamp p-ry 0.0 1.5)) nframes))
           (ox (diff-slew tx (tensor '(0.006) 'dtype 'float32) (tensor '(0.006) 'dtype 'float32) sx sr))
           (oy (diff-slew ty (tensor '(0.006) 'dtype 'float32) (tensor '(0.006) 'dtype 'float32) sy sr)))
      (setq sx ((ox 'slice 0 (- nframes 1) nframes) 'detach)
            sy ((oy 'slice 0 (- nframes 1) nframes) 'detach))
      (list (cons 'out ox) (cons 'x ox) (cons 'y oy)))))

(define-class ExternalInput (EurorackModule)
  "EMS VCS3 Input Channel Amplifier (Ch 1 / Ch 2 line/mic/CV preamp).
Input: `'in`. Output: `'out`. Params: `'level` (0..1.5)."
  (fields p-level)
  (constructor args
    "Create ExternalInput: `(ExternalInput [level=0.7] [sr=48000])`."
    (let ((lv (if (>= (length args) 1) (list-ref args 0) 0.7))
          (r  (if (>= (length args) 2) (list-ref args 1) 48000.0)))
      (setq sr (exact->inexact r)
            p-level (self 'register-param! 'level lv))))
  (method (input-jacks)  '(in))
  (method (output-jacks) '(out))
  (method (process inputs nframes)
    (let ((x (%mod-in inputs 'in 0.0 nframes)))
      (list (cons 'out (* p-level x))))))

(define-class OutputChannel (EurorackModule)
  "EMS VCS3 Output Channel (Ch 1 / Ch 2) with VCA Level CV, Pan, and continuous LP<->Flat<->HP Tone Filter.
Inputs: `'in` (audio), `'level` (VCA level CV).
Outputs: `'out` (mono), `'left`, `'right` (stereo panned).
Params: `'level` (0..1.2), `'pan` (-1=Left, 0=Center, +1=Right), `'tone` (-1=LP, 0=Flat, +1=HP)."
  (fields (lp-st (tensor '(0.0) 'dtype 'float32))
          p-level p-pan p-tone)

  (constructor args
    "Create OutputChannel: `(OutputChannel [level=0.8] [pan=0.0] [tone=0.0] [sr=48000])`."
    (let ((lv (if (>= (length args) 1) (list-ref args 0) 0.8))
          (pn (if (>= (length args) 2) (list-ref args 1) 0.0))
          (tn (if (>= (length args) 3) (list-ref args 2) 0.0))
          (r  (if (>= (length args) 4) (list-ref args 3) 48000.0)))
      (setq sr (exact->inexact r)
            p-level (self 'register-param! 'level lv)
            p-pan   (self 'register-param! 'pan pn)
            p-tone  (self 'register-param! 'tone tn))))

  (method (input-jacks)  '(in level))
  (method (output-jacks) '(out left right))
  (method (reset!)       (setq lp-st (tensor '(0.0) 'dtype 'float32)) self)

  (method (process inputs nframes)
    (let* ((x    (%mod-in inputs 'in 0.0 nframes))
           (lcv  (%mod-in-opt inputs 'level nframes))
           (gain (tensor-clamp (+ p-level (if lcv lcv 0.0)) 0.0 1.5))
           ;; Continuous LP <-> Flat <-> HP tilt filter around ~1.2 kHz
           (lp   (diff-slew x (tensor '(0.00055) 'dtype 'float32) (tensor '(0.00055) 'dtype 'float32) lp-st sr))
           (hp   (- x lp))
           (tn   (tensor-clamp p-tone -1.0 1.0))
           (w-lp (tensor-clamp (- tn) 0.0 1.0))
           (w-hp (tensor-clamp tn 0.0 1.0))
           (filt (+ (* (- 1.0 (+ w-lp w-hp)) x) (* w-lp lp) (* w-hp hp)))
           (mono (tanh (* gain filt)))
           ;; Constant-power stereo panning
           (p01  (* 0.5 (+ 1.0 (tensor-clamp p-pan -1.0 1.0))))
           (gL   (cos (* 0.5 %mod-pi p01)))
           (gR   (sin (* 0.5 %mod-pi p01))))
      (setq lp-st ((lp 'slice 0 (- nframes 1) nframes) 'detach))
      (list (cons 'out   mono)
            (cons 'left  (* gL mono))
            (cons 'right (* gR mono))))))

(define-class KSSequencer (EurorackModule)
  "EMS Synthi AKS 'KS' Touchplate Keyboard & Digital Step Sequencer.
Drives Matrix Rows 8 (Pitch 1V/Oct) and 9 (Gate/Velocity), supporting both live touchplate
keyboard playing and looping digital sequences (e.g. Pink Floyd 'On The Run'!).
Outputs: `'v/oct`, `'gate`, `'vel`, `'out` (alias `'v/oct`).
Params: `'rate` (clock Hz, 0.5..24 Hz), `'transpose` (V/Oct offset)."
  (fields (running? #f)
          (recording? #f)
          (phase 0.0)
          (step-idx 0)
          (seq-notes (vector 52 55 57 55 62 60 62 64)) ;; Iconic 'On The Run' 8-note EMS Synthi AKS pattern!
          (seq-len 8)
          (live-note 60)
          (live-gate? #f)
          (live-vel 0.9)
          p-rate p-transpose)

  (constructor args
    "Create KSSequencer: `(KSSequencer [rate-hz=8.5] [sr=48000])`."
    (let ((rt (if (>= (length args) 1) (list-ref args 0) 8.5))
          (r  (if (>= (length args) 2) (list-ref args 1) 48000.0)))
      (setq sr (exact->inexact r)
            p-rate      (self 'register-param! 'rate rt)
            p-transpose (self 'register-param! 'transpose 0.0))))

  (method (input-jacks)  '(clock transpose))
  (method (output-jacks) '(out v/oct gate vel))
  (method (reset!)       (setq phase 0.0 step-idx 0) self)
  (method (start!)       (setq running? #t recording? #f phase 0.0 step-idx 0) self)
  (method (stop!)        (setq running? #f) self)
  (method (running?)     running?)
  (method (recording?)   recording?)
  (method (current-step) step-idx)
  (method (set-pattern! note-list)
    (let ((v (list->vector note-list)))
      (setq seq-notes v seq-len (max 1 (vector-length v)) step-idx 0))
    self)
  (method (start-record!)
    (setq running? #f recording? #t seq-notes (make-vector 64 60) seq-len 0 step-idx 0)
    self)
  (method (stop-record!)
    (setq recording? #f)
    (when (= seq-len 0) (self 'set-pattern! '(52 55 57 55 62 60 62 64)))
    self)
  (method (key-on! midi-note . rest)
    (let ((vel (if (pair? rest) (car rest) 0.9)))
      (setq live-note midi-note live-gate? #t live-vel (exact->inexact vel))
      (when (and recording? (< seq-len 64))
        (vector-set! seq-notes seq-len midi-note)
        (setq seq-len (+ seq-len 1))))
    self)
  (method (key-off! . rest)
    (let ((m (if (pair? rest) (car rest) #f)))
      (when (or (not m) (= m live-note))
        (setq live-gate? #f)))
    self)

  (method (process inputs nframes)
    (let* ((tr-in (%mod-in-opt inputs 'transpose nframes))
           (rate  (max 0.25 (min 30.0 ((p-rate 'detach) 'item))))
           (step-v (if running?
                       (let* ((dt   (/ rate sr))
                              (voct-vec (make-vector nframes 0.0))
                              (gate-vec (make-vector nframes 0.0))
                              (vel-vec  (make-vector nframes 0.0)))
                         (let loop ((i 0))
                           (when (< i nframes)
                             (let* ((m  (vector-ref seq-notes (modulo step-idx (max 1 seq-len))))
                                    (vo (midi->voct m))
                                    (g  (if (< phase 0.55) 1.0 0.0)))
                               (vector-set! voct-vec i vo)
                               (vector-set! gate-vec i g)
                               (vector-set! vel-vec  i (* g 0.88))
                               (setq phase (+ phase dt))
                               (when (>= phase 1.0)
                                 (setq phase (- phase 1.0)
                                       step-idx (modulo (+ step-idx 1) (max 1 seq-len)))))
                             (loop (+ i 1))))
                         (list (tensor (vector->list voct-vec) 'dtype 'float32)
                               (tensor (vector->list gate-vec) 'dtype 'float32)
                               (tensor (vector->list vel-vec)  'dtype 'float32)))
                       (let ((vo (midi->voct live-note))
                             (g  (if live-gate? 1.0 0.0)))
                         (list (tensor-full (list nframes) vo 'dtype 'float32)
                               (tensor-full (list nframes) g  'dtype 'float32)
                               (tensor-full (list nframes) (* g live-vel) 'dtype 'float32)))))
           (v-out (+ (list-ref step-v 0) p-transpose (if tr-in tr-in 0.0)))
           (g-out (list-ref step-v 1))
           (vel-o (list-ref step-v 2)))
      (list (cons 'out   v-out)
            (cons 'v/oct v-out)
            (cons 'gate  g-out)
            (cons 'vel   vel-o)))))

;; ==================== 6c. Classic Minimoog Model D Modules ====================

(define-class MinimoogOsc (EurorackModule)
  "Differentiable Minimoog Model D Oscillator Bank VCO (Osc 1, 2, or 3).
Supports the authentic 6-position Range rotary switch (`0=LO, 1=32', 2=16', 3=8', 4=4', 5=2'`),
6-position Waveform rotary switch (`0=Tri, 1=Sharktooth/RevSaw, 2=Saw, 3=Square, 4=WidePulse, 5=NarrowPulse`),
+/-7 semitone Frequency detune, and Keyboard Tracking switch (`kbd-track?`, for Osc 3 LFO mode).
Inputs: `'v/oct`, `'fm`. Output: `'out` (plus `'raw`).
Params: `'detune` (semitones), `'tune` (master tune semitones), `'fm-amt`."
  (fields (phase 0.0)
          (range-idx 3)      ;; 0=LO, 1=32', 2=16', 3=8', 4=4', 5=2'
          (wave-idx 2)       ;; 0=Tri, 1=Sharktooth (or RevSaw for Osc 3), 2=Saw, 3=Sq, 4=Wide, 5=Narrow
          (is-osc3? #f)
          (kbd-track? #t)
          p-detune p-tune p-fm-amt)

  (constructor args
    "Create MinimoogOsc: `(MinimoogOsc [range-idx=3] [wave-idx=2] [detune-st=0.0] [is-osc3?=#f] [sr=48000])`."
    (let ((ri (if (>= (length args) 1) (list-ref args 0) 3))
          (wi (if (>= (length args) 2) (list-ref args 1) 2))
          (dt (if (>= (length args) 3) (list-ref args 2) 0.0))
          (o3 (if (>= (length args) 4) (list-ref args 3) #f))
          (r  (if (>= (length args) 5) (list-ref args 4) 48000.0)))
      (setq sr         (exact->inexact r)
            range-idx  ri
            wave-idx   wi
            is-osc3?   o3
            kbd-track? #t
            p-detune   (self 'register-param! 'detune dt)
            p-tune     (self 'register-param! 'tune 0.0)
            p-fm-amt   (self 'register-param! 'fm-amt 1.0))))

  (method (input-jacks)  '(v/oct fm))
  (method (output-jacks) '(out))
  (method (reset!)       (setq phase 0.0) self)
  (method (set-range! idx)     (setq range-idx (max 0 (min 5 idx))) self)
  (method (set-wave! idx)      (setq wave-idx  (max 0 (min 5 idx))) self)
  (method (set-kbd-track! on?) (setq kbd-track? (and on? #t)) self)
  (method (range-idx) range-idx)
  (method (wave-idx)  wave-idx)
  (method (kbd-track?) kbd-track?)

  (method (process inputs nframes)
    (let* ((voct-in (%mod-in-opt inputs 'v/oct nframes))
           (fm-in   (%mod-in-opt inputs 'fm nframes))
           ;; Range octave offsets: LO = -6 oct (~4 Hz @ C4), 32'=-2, 16'=-1, 8'=0, 4'=+1, 2'=+2
           (oct-off (vector-ref '#(-6.0 -2.0 -1.0 0.0 1.0 2.0) range-idx))
           (lo-mode? (= range-idx 0))
           ;; In LO mode, detune knob sweeps LFO rate widely (~0.15 Hz .. 28 Hz)
           (det-v   (if lo-mode?
                        (* p-detune (/ 3.5 7.0))
                        (/ p-detune 12.0)))
           (voct    (+ oct-off
                       det-v
                       (/ p-tune 12.0)
                       (if (and voct-in kbd-track? (not lo-mode?)) voct-in 0.0)
                       (if fm-in (* p-fm-amt fm-in) 0.0)))
           (min-hz  (if lo-mode? 0.08 8.0))
           (hz      (tensor-clamp (voct->hz voct) min-hz (* 0.46 sr)))
           (dt      (/ (%mod-as-signal hz nframes) sr))
           (ph-acc  (+ phase (tensor-cumsum dt 0)))
           (_       (let ((last-p (((ph-acc 'select 0 (- nframes 1)) 'detach) 'item)))
                      (setq phase (- last-p (floor last-p)))))
           (fph     (%mod-frac ph-acc))
           (s-sin   (sin (* %mod-2pi ph-acc)))
           (s-tri   (- 1.0 (* 4.0 (abs (- fph 0.5)))))
           (s-saw   (- (* 2.0 fph) 1.0))
           (s-rsaw  (- 1.0 (* 2.0 fph)))
           ;; Authentic Minimoog Model D "Sharktooth" (triangular-sawtooth hybrid!)
           (s-shark (* 0.55 (+ s-tri (* 0.85 s-saw))))
           (s-sq    (tanh (* 14.0 s-sin)))
           (s-wide  (tanh (* 14.0 (- s-sin (cos (* %mod-pi 0.34))))))
           (s-narr  (tanh (* 14.0 (- s-sin (cos (* %mod-pi 0.14))))))
           (out     (cond
                      ((= wave-idx 0) s-tri)
                      ((= wave-idx 1) (if is-osc3? s-rsaw s-shark))
                      ((= wave-idx 2) s-saw)
                      ((= wave-idx 3) s-sq)
                      ((= wave-idx 4) s-wide)
                      (else           s-narr))))
      (list (cons 'out out)))))

(define-class MinimoogMixer (EurorackModule)
  "Differentiable 5-Channel Minimoog Model D CP3-Style Overdriving Mixer.
Mixes Osc 1, Osc 2, Osc 3, External Input (with headphone-out feedback overload!), and Noise
with per-channel ON/OFF rocker switches, authentic asymmetric transistor saturation, and
real-time Overload peak metering.
Inputs: `'in1`, `'in2`, `'in3`, `'ext`, `'noise`. Output: `'out`.
Params: `'g1`, `'g2`, `'g3`, `'g-ext`, `'g-noise`, `'drive`."
  (fields (on1 #t) (on2 #t) (on3 #f) (on-ext #f) (on-noise #f)
          (overload-level 0.0)
          p-g1 p-g2 p-g3 p-gext p-gnoise p-drive)

  (constructor args
    "Create MinimoogMixer: `(MinimoogMixer [g1=0.8] [g2=0.7] [g3=0.0] [g-ext=0.0] [g-noise=0.0] [drive=1.45])`."
    (let ((v1 (if (>= (length args) 1) (list-ref args 0) 0.8))
          (v2 (if (>= (length args) 2) (list-ref args 1) 0.7))
          (v3 (if (>= (length args) 3) (list-ref args 2) 0.0))
          (ve (if (>= (length args) 4) (list-ref args 3) 0.0))
          (vn (if (>= (length args) 5) (list-ref args 4) 0.0))
          (dr (if (>= (length args) 6) (list-ref args 5) 1.45)))
      (setq p-g1     (self 'register-param! 'g1 v1)
            p-g2     (self 'register-param! 'g2 v2)
            p-g3     (self 'register-param! 'g3 v3)
            p-gext   (self 'register-param! 'g-ext ve)
            p-gnoise (self 'register-param! 'g-noise vn)
            p-drive  (self 'register-param! 'drive dr))))

  (method (input-jacks)  '(in1 in2 in3 ext noise))
  (method (output-jacks) '(out))
  (method (set-on! ch flag?)
    (let ((b (and flag? #t)))
      (cond ((eq? ch 'in1)   (setq on1 b))
            ((eq? ch 'in2)   (setq on2 b))
            ((eq? ch 'in3)   (setq on3 b))
            ((eq? ch 'ext)   (setq on-ext b))
            ((eq? ch 'noise) (setq on-noise b))))
    self)
  (method (on? ch)
    (cond ((eq? ch 'in1) on1) ((eq? ch 'in2) on2) ((eq? ch 'in3) on3)
          ((eq? ch 'ext) on-ext) ((eq? ch 'noise) on-noise) (else #f)))
  (method (overload-level) overload-level)

  (method (process inputs nframes)
    (let* ((x1  (%mod-in inputs 'in1   0.0 nframes))
           (x2  (%mod-in inputs 'in2   0.0 nframes))
           (x3  (%mod-in inputs 'in3   0.0 nframes))
           (xe  (%mod-in inputs 'ext   0.0 nframes))
           (xn  (%mod-in inputs 'noise 0.0 nframes))
           (sum (+ (if on1      (* p-g1 x1)     0.0)
                   (if on2      (* p-g2 x2)     0.0)
                   (if on3      (* p-g3 x3)     0.0)
                   (if on-ext   (* p-gext 2.2 xe) 0.0)
                   (if on-noise (* p-gnoise xn) 0.0)))
           (pk  ((((sum 'abs) 'max) 'detach) 'item))
           ;; CP3 discrete transistor stage: slight 2nd-harmonic asymmetry + warm tanh clipping
           (drv (* p-drive (+ sum (* 0.06 (* sum sum)))))
           (out (tanh (* 0.72 drv))))
      (setq overload-level pk)
      (list (cons 'out out)))))

(define-class MoogContour (EurorackModule)
  "Differentiable Minimoog Model D 3-Knob Contour Generator (Attack / Decay / Sustain)
with the authentic Left-Hand Controller `DECAY` switch (when ON, Release = Decay time;
when OFF, Release snaps shut in ~4 ms). Powered by compiled C++17 `diff-adsr` BPTT kernel.
Input: `'gate`. Outputs: `'out`, `'inv`. Params: `'attack`, `'decay`, `'sustain`."
  (fields (st (tensor '(0.0 0.0) 'dtype 'float32))
          (decay-release? #t)
          p-attack p-decay p-sustain)

  (constructor args
    "Create MoogContour: `(MoogContour [attack=0.005] [decay=0.35] [sustain=0.5] [decay-release?=#t] [sr=48000])`."
    (let ((a  (if (>= (length args) 1) (list-ref args 0) 0.005))
          (d  (if (>= (length args) 2) (list-ref args 1) 0.35))
          (s  (if (>= (length args) 3) (list-ref args 2) 0.50))
          (dr (if (>= (length args) 4) (list-ref args 3) #t))
          (r  (if (>= (length args) 5) (list-ref args 4) 48000.0)))
      (setq sr (exact->inexact r)
            decay-release? dr
            p-attack  (self 'register-param! 'attack a)
            p-decay   (self 'register-param! 'decay d)
            p-sustain (self 'register-param! 'sustain s))))

  (method (input-jacks)  '(gate))
  (method (output-jacks) '(out inv))
  (method (reset!)       (setq st (tensor '(0.0 0.0) 'dtype 'float32)) self)
  (method (set-decay-release! on?) (setq decay-release? (and on? #t)) self)
  (method (decay-release?) decay-release?)

  (method (process inputs nframes)
    (let* ((gate (%mod-in inputs 'gate 0.0 nframes))
           (rel  (if decay-release?
                     p-decay
                     (tensor '(0.004) 'dtype 'float32)))
           (env  (diff-adsr gate p-attack p-decay p-sustain rel st sr))
           (last-e (((env 'select 0 (- nframes 1)) 'detach) 'item))
           (last-g (((gate 'select 0 (- nframes 1)) 'detach) 'item)))
      (setq st (tensor (list last-e (if (>= last-g 0.5) 2.0 0.0)) 'dtype 'float32))
      (list (cons 'out env) (cons 'inv (- 1.0 env))))))

(define-class PitchModWheels (EurorackModule)
  "Minimoog Left-Hand Controller: Pitch Bend Wheel (-1..+1) & Modulation Wheel (0..1)
with smooth slew limiting to eliminate zipper noise.
Outputs: `'pitch-voct` (1V/Oct bend), `'mod` (0..1 depth), `'out` (alias `'mod`).
Params: `'pitch` (-1..+1), `'mod` (0..1), `'bend-range` (semitones, default 2.0)."
  (fields (sp (tensor '(0.0) 'dtype 'float32))
          (sm (tensor '(0.0) 'dtype 'float32))
          p-pitch p-mod p-range)

  (constructor args
    "Create PitchModWheels: `(PitchModWheels [bend-range-st=2.0] [sr=48000])`."
    (let ((br (if (>= (length args) 1) (list-ref args 0) 2.0))
          (r  (if (>= (length args) 2) (list-ref args 1) 48000.0)))
      (setq sr (exact->inexact r)
            p-pitch (self 'register-param! 'pitch 0.0)
            p-mod   (self 'register-param! 'mod   0.0)
            p-range (self 'register-param! 'bend-range br))))

  (method (input-jacks)  '())
  (method (output-jacks) '(out pitch-voct mod))
  (method (reset!)
    (setq sp (tensor '(0.0) 'dtype 'float32)
          sm (tensor '(0.0) 'dtype 'float32))
    self)
  (method (set-pitch! v) (self 'set-param! 'pitch (max -1.0 (min 1.0 (exact->inexact v)))) self)
  (method (set-mod! v)   (self 'set-param! 'mod   (max 0.0 (min 1.0 (exact->inexact v)))) self)

  (method (process inputs nframes)
    (let* ((tp (%mod-as-signal (* p-pitch (/ p-range 12.0)) nframes))
           (tm (%mod-as-signal (tensor-clamp p-mod 0.0 1.0) nframes))
           (op (diff-slew tp (tensor '(0.004) 'dtype 'float32) (tensor '(0.004) 'dtype 'float32) sp sr))
           (om (diff-slew tm (tensor '(0.005) 'dtype 'float32) (tensor '(0.005) 'dtype 'float32) sm sr)))
      (setq sp ((op 'slice 0 (- nframes 1) nframes) 'detach)
            sm ((om 'slice 0 (- nframes 1) nframes) 'detach))
      (list (cons 'out om) (cons 'pitch-voct op) (cons 'mod om)))))

(define-class ToneReference (EurorackModule)
  "Minimoog Model D built-in A-440 Hz tuning reference oscillator with ON/OFF switch.
Output: `'out`. Params: `'freq` (default 440 Hz), `'level` (default 0.35)."
  (fields (phase 0.0) (enabled? #f) p-freq p-level)

  (constructor args
    "Create ToneReference: `(ToneReference [freq=440.0] [level=0.35] [sr=48000])`."
    (let ((f (if (>= (length args) 1) (list-ref args 0) 440.0))
          (l (if (>= (length args) 2) (list-ref args 1) 0.35))
          (r (if (>= (length args) 3) (list-ref args 2) 48000.0)))
      (setq sr (exact->inexact r)
            p-freq  (self 'register-param! 'freq f)
            p-level (self 'register-param! 'level l))))

  (method (input-jacks)  '())
  (method (output-jacks) '(out))
  (method (reset!)       (setq phase 0.0) self)
  (method (set-enabled! b) (setq enabled? (and b #t)) self)
  (method (enabled?) enabled?)

  (method (process inputs nframes)
    (if enabled?
        (let* ((dt (%mod-as-signal (/ p-freq sr) nframes))
               (ph (+ phase (tensor-cumsum dt 0)))
               (lp (((ph 'select 0 (- nframes 1)) 'detach) 'item)))
          (setq phase (- lp (floor lp)))
          (list (cons 'out (* p-level (sin (* %mod-2pi ph))))))
        (list (cons 'out (tensor-zeros (list nframes) 'dtype 'float32))))))

;; ==================== 6d. Physical Modeling Acoustic Waveguide Modules ====================

(define-class WoodwindBore (EurorackModule)
  "Differentiable Physical Woodwind Digital Waveguide (`'clarinet`, `'sax`, `'flute`, `'oboe`, or `'oboe-damore`).
Models cylindrical closed-open reed bores (Clarinet: odd harmonics), conical reed bores
(Saxophone: wide cone single reed; Oboe: narrow cone double reed; Oboe d'amore: alto cone + pear-shaped
Liebesfuss bulb bell), and air-jet bores (Concert Flute: jet delay + cubic sigmoid).
Inputs: `'v/oct` (1V/Oct pitch), `'breath` (breath pressure 0..1), `'noise` (turbulence/chiff),
        `'embouchure` (stiffness/jet CV), `'vibrato` (pitch mod).
Output: `'out`.
Params: `'voct`, `'stiffness`, `'aperture`, `'damping`, `'noise-amt`, `'breath-base`."
  (fields (st (tensor-zeros '(3080) 'dtype 'float32))
          (bore-mode 'clarinet) ;; 'clarinet (0), 'sax (1), 'flute (2), 'oboe (3), 'oboe-damore (4)
          p-voct p-stiff p-aper p-damp p-noise p-breath)

  (constructor args
    "Create WoodwindBore: `(WoodwindBore [mode='clarinet ('clarinet/'sax/'flute/'oboe/'oboe-damore)] [stiffness=0.85] [aperture=0.55] [damping=0.22] [sr=48000])`."
    (let ((m  (if (>= (length args) 1) (list-ref args 0) 'clarinet))
          (sf (if (>= (length args) 2) (list-ref args 1) 0.85))
          (ap (if (>= (length args) 3) (list-ref args 2) 0.55))
          (dm (if (>= (length args) 4) (list-ref args 3) 0.22))
          (r  (if (>= (length args) 5) (list-ref args 4) 48000.0)))
      (setq sr        (exact->inexact r)
            bore-mode m
            p-voct    (self 'register-param! 'voct 0.0)
            p-stiff   (self 'register-param! 'stiffness sf)
            p-aper    (self 'register-param! 'aperture ap)
            p-damp    (self 'register-param! 'damping dm)
            p-noise   (self 'register-param! 'noise-amt 0.08)
            p-breath  (self 'register-param! 'breath-base 0.0))))

  (method (input-jacks)  '(v/oct breath noise embouchure vibrato))
  (method (output-jacks) '(out))
  (method (set-mode! m)  (setq bore-mode m) self)
  (method (mode)         bore-mode)
  (method (reset!)       (setq st (tensor-zeros '(3080) 'dtype 'float32)) self)

  (method (process inputs nframes)
    (let* ((voct-in (%mod-in-opt inputs 'v/oct nframes))
           (vib-in  (%mod-in-opt inputs 'vibrato nframes))
           (br-in   (%mod-in-opt inputs 'breath nframes))
           (ns-in   (%mod-in-opt inputs 'noise nframes))
           (em-in   (%mod-in-opt inputs 'embouchure nframes))
           (voct    (+ p-voct (if voct-in voct-in 0.0) (if vib-in (* 0.05 vib-in) 0.0)))
           (hz      (tensor-clamp (voct->hz voct) 40.0 (* 0.24 sr)))
           (br-raw  (tensor-clamp (+ p-breath (if br-in br-in 0.0)) 0.0 1.4))
           (noise   (if ns-in ns-in (* 0.35 (tensor-randn (list nframes) 'dtype 'float32))))
           ;; Scale breath turbulence with breath pressure so silence stays dead quiet!
           (breath  (* br-raw (+ 1.0 (* p-noise noise))))
           (stif    (tensor-clamp (+ p-stiff (if em-in (* 0.45 em-in) 0.0)) 0.15 1.9))
           (aper    (tensor-clamp p-aper 0.08 1.4))
           (damp    (tensor-clamp p-damp 0.02 0.92))
           (mode-i  (cond ((eq? bore-mode 'sax) 1)
                          ((eq? bore-mode 'flute) 2)
                          ((eq? bore-mode 'oboe) 3)
                          ((eq? bore-mode 'oboe-damore) 4)
                          (else 0)))
           (res     (diff-woodwind-wg (%mod-as-signal breath nframes)
                                      (%mod-as-signal hz nframes)
                                      stif aper damp st mode-i sr))
           (y       (res 'slice 0 0 nframes))
           (new-st  ((res 'slice 0 nframes (+ nframes 3080)) 'detach)))
      (setq st new-st)
      (list (cons 'out y)))))

(define-class BrassLipBore (EurorackModule)
  "Differentiable Physical Brass Waveguide (2nd-order mechanical Lip-Reed Valve + Flared Brass Bell).
Models Trumpet, French Horn, Trombone, and Tuba.
Inputs: `'v/oct` (1V/Oct pitch), `'breath` (breath pressure 0..1), `'noise` (lip buzz air),
        `'lip` (lip tension ratio CV), `'vibrato` (pitch mod).
Output: `'out`.
Params: `'voct`, `'lip-ratio`, `'lip-q`, `'damping`, `'noise-amt`, `'breath-base`."
  (fields (st (tensor-zeros '(2056) 'dtype 'float32))
          p-voct p-lrat p-lq p-damp p-noise p-breath)

  (constructor args
    "Create BrassLipBore: `(BrassLipBore [lip-ratio=1.06] [lip-q=4.8] [damping=0.25] [sr=48000])`."
    (let ((lr (if (>= (length args) 1) (list-ref args 0) 1.06))
          (lq (if (>= (length args) 2) (list-ref args 1) 4.8))
          (dm (if (>= (length args) 3) (list-ref args 2) 0.25))
          (r  (if (>= (length args) 4) (list-ref args 3) 48000.0)))
      (setq sr       (exact->inexact r)
            p-voct   (self 'register-param! 'voct 0.0)
            p-lrat   (self 'register-param! 'lip-ratio lr)
            p-lq     (self 'register-param! 'lip-q lq)
            p-damp   (self 'register-param! 'damping dm)
            p-noise  (self 'register-param! 'noise-amt 0.06)
            p-breath (self 'register-param! 'breath-base 0.0))))

  (method (input-jacks)  '(v/oct breath noise lip vibrato))
  (method (output-jacks) '(out))
  (method (reset!)       (setq st (tensor-zeros '(2056) 'dtype 'float32)) self)

  (method (process inputs nframes)
    (let* ((voct-in (%mod-in-opt inputs 'v/oct nframes))
           (vib-in  (%mod-in-opt inputs 'vibrato nframes))
           (br-in   (%mod-in-opt inputs 'breath nframes))
           (ns-in   (%mod-in-opt inputs 'noise nframes))
           (lp-in   (%mod-in-opt inputs 'lip nframes))
           (voct    (+ p-voct (if voct-in voct-in 0.0) (if vib-in (* 0.045 vib-in) 0.0)))
           (hz      (tensor-clamp (voct->hz voct) 38.0 (* 0.22 sr)))
           (br-raw  (tensor-clamp (+ p-breath (if br-in br-in 0.0)) 0.0 1.5))
           (noise   (if ns-in ns-in (* 0.35 (tensor-randn (list nframes) 'dtype 'float32))))
           (breath  (* br-raw (+ 1.0 (* p-noise noise))))
           (lrat    (tensor-clamp (+ p-lrat (if lp-in (* 0.35 lp-in) 0.0)) 0.55 2.4))
           (lq      (tensor-clamp p-lq 1.5 16.0))
           (damp    (tensor-clamp p-damp 0.02 0.92))
           (res     (diff-brass-wg (%mod-as-signal breath nframes)
                                   (%mod-as-signal hz nframes)
                                   lrat lq damp st sr))
           (y       (res 'slice 0 0 nframes))
           (new-st  ((res 'slice 0 nframes (+ nframes 2056)) 'detach)))
      (setq st new-st)
      (list (cons 'out y)))))

(define-class BowedString (EurorackModule)
  "Differentiable Physical Bowed & Plucked String Waveguide (McIntyre-Woodhouse / J.O. Smith).
Split Nut + Bridge delay lines coupled via Friedlander hyperbolic stick-slip bow reflection.
Models Violin, Viola, Cello, Contrabass (plus Pizzicato pluck via `'pluck` input!).
Inputs: `'v/oct` (pitch), `'bow-vel` (bow speed/expression 0..1), `'bow-force` (pressure CV),
        `'bow-pos` (sul ponticello <-> sul tasto CV), `'pluck` (pizzicato impulse), `'noise` (rosin), `'vibrato`.
Output: `'out` (bridge force -> feed into `AcousticBody`).
Params: `'voct`, `'bow-force`, `'bow-pos`, `'damping`, `'rosin`, `'bow-base`."
  (fields (st (tensor-zeros '(4104) 'dtype 'float32))
          p-voct p-force p-pos p-damp p-rosin p-bvel)

  (constructor args
    "Create BowedString: `(BowedString [bow-force=0.65] [bow-pos=0.14] [damping=0.18] [sr=48000])`."
    (let ((bf (if (>= (length args) 1) (list-ref args 0) 0.65))
          (bp (if (>= (length args) 2) (list-ref args 1) 0.14))
          (dm (if (>= (length args) 3) (list-ref args 2) 0.18))
          (r  (if (>= (length args) 4) (list-ref args 3) 48000.0)))
      (setq sr      (exact->inexact r)
            p-voct  (self 'register-param! 'voct 0.0)
            p-force (self 'register-param! 'bow-force bf)
            p-pos   (self 'register-param! 'bow-pos bp)
            p-damp  (self 'register-param! 'damping dm)
            p-rosin (self 'register-param! 'rosin 0.05)
            p-bvel  (self 'register-param! 'bow-base 0.0))))

  (method (input-jacks)  '(v/oct bow-vel bow-force bow-pos pluck noise vibrato))
  (method (output-jacks) '(out))
  (method (reset!)       (setq st (tensor-zeros '(4104) 'dtype 'float32)) self)

  (method (process inputs nframes)
    (let* ((voct-in (%mod-in-opt inputs 'v/oct nframes))
           (vib-in  (%mod-in-opt inputs 'vibrato nframes))
           (bv-in   (%mod-in-opt inputs 'bow-vel nframes))
           (bf-in   (%mod-in-opt inputs 'bow-force nframes))
           (bp-in   (%mod-in-opt inputs 'bow-pos nframes))
           (plk-in  (%mod-in-opt inputs 'pluck nframes))
           (ns-in   (%mod-in-opt inputs 'noise nframes))
           (voct    (+ p-voct (if voct-in voct-in 0.0) (if vib-in (* 0.045 vib-in) 0.0)))
           (hz      (tensor-clamp (voct->hz voct) 36.0 (* 0.23 sr)))
           (bv-raw  (tensor-clamp (+ p-bvel (if bv-in bv-in 0.0)) 0.0 1.2))
           (noise   (if ns-in ns-in (* 0.35 (tensor-randn (list nframes) 'dtype 'float32))))
           (bvel    (* bv-raw (+ 1.0 (* p-rosin noise))))
           (pluck   (if plk-in plk-in (tensor-zeros (list nframes) 'dtype 'float32)))
           (force   (tensor-clamp (+ p-force (if bf-in (* 0.5 bf-in) 0.0)) 0.15 1.9))
           (bpos    (tensor-clamp (+ p-pos (if bp-in (* 0.15 bp-in) 0.0)) 0.07 0.42))
           (damp    (tensor-clamp p-damp 0.01 0.90))
           (res     (diff-bowed-string-wg (%mod-as-signal bvel nframes)
                                          (%mod-as-signal pluck nframes)
                                          (%mod-as-signal hz nframes)
                                          force bpos damp st sr))
           (y       (res 'slice 0 0 nframes))
           (new-st  ((res 'slice 0 nframes (+ nframes 4104)) 'detach)))
      (setq st new-st)
      (list (cons 'out y)))))

(define-class AcousticBody (EurorackModule)
  "Differentiable Multi-Mode Acoustic Body / Soundboard / Bell Formant Resonator.
Shapes waveguide bridge/bore output through 3 parallel Cytomic SVF body modes + brightness filter.
Built-in measured body presets: `'violin`, `'cello`, `'guitar`, `'clarinet`, `'sax`, `'flute`, `'oboe`, `'oboe-damore`, `'trumpet`, `'horn`.
Inputs: `'in`, `'resonance` (CV), `'brightness` (CV). Output: `'out`.
Params: `'body-mix`, `'brightness` (0..1), `'resonance` (0.5..3.0)."
  (fields (body-kind 'violin)
          (f1 285.0) (q1 3.8) (g1 0.55)
          (f2 520.0) (q2 4.2) (g2 0.65)
          (f3 2450.0) (q3 2.8) (g3 0.45)
          (st1 (tensor '(0.0 0.0) 'dtype 'float32))
          (st2 (tensor '(0.0 0.0) 'dtype 'float32))
          (st3 (tensor '(0.0 0.0) 'dtype 'float32))
          (lp-st (tensor '(0.0 0.0) 'dtype 'float32))
          p-mix p-bright p-res)

  (constructor args
    "Create AcousticBody: `(AcousticBody [kind='violin] [body-mix=0.65] [brightness=0.65] [sr=48000])`."
    (let ((k  (if (>= (length args) 1) (list-ref args 0) 'violin))
          (mx (if (>= (length args) 2) (list-ref args 1) 0.65))
          (br (if (>= (length args) 3) (list-ref args 2) 0.65))
          (r  (if (>= (length args) 4) (list-ref args 3) 48000.0)))
      (setq sr       (exact->inexact r)
            p-mix    (self 'register-param! 'body-mix mx)
            p-bright (self 'register-param! 'brightness br)
            p-res    (self 'register-param! 'resonance 1.0))
      (self 'set-body! k)))

  (method (input-jacks)  '(in resonance brightness))
  (method (output-jacks) '(out))
  (method (body-kind)    body-kind)
  (method (reset!)
    (setq st1 (tensor '(0.0 0.0) 'dtype 'float32)
          st2 (tensor '(0.0 0.0) 'dtype 'float32)
          st3 (tensor '(0.0 0.0) 'dtype 'float32)
          lp-st (tensor '(0.0 0.0) 'dtype 'float32))
    self)
  (method (set-body! kind)
    "Load acoustic resonance modes for `'violin`, `'cello`, `'guitar`, `'clarinet`, `'sax`, `'flute`, `'oboe`, `'oboe-damore`, `'trumpet`, `'horn`."
    (setq body-kind kind)
    (case kind
      ((violin)      (setq f1 285.0  q1 3.8 g1 0.55  f2 520.0  q2 4.2 g2 0.65  f3 2450.0 q3 2.8 g3 0.50))
      ((cello)       (setq f1 108.0  q1 3.6 g1 0.65  f2 240.0  q2 4.0 g2 0.60  f3 1150.0 q3 2.6 g3 0.42))
      ((guitar)      (setq f1 104.0  q1 4.2 g1 0.70  f2 215.0  q2 3.8 g2 0.58  f3 1650.0 q3 2.2 g3 0.40))
      ((clarinet)    (setq f1 620.0  q1 2.4 g1 0.52  f2 1520.0 q2 3.0 g2 0.58  f3 3100.0 q3 2.2 g3 0.32))
      ((sax)         (setq f1 480.0  q1 2.5 g1 0.58  f2 1180.0 q2 3.2 g2 0.62  f3 2450.0 q3 2.4 g3 0.45))
      ((flute)       (setq f1 820.0  q1 2.0 g1 0.45  f2 2150.0 q2 2.4 g2 0.45  f3 4400.0 q3 1.8 g3 0.35))
      ((oboe)        (setq f1 1180.0 q1 3.6 g1 0.82  f2 2750.0 q2 3.2 g2 0.68  f3 560.0  q3 2.2 g3 0.30))
      ((oboe-damore) (setq f1 910.0  q1 3.4 g1 0.78  f2 2050.0 q2 2.8 g2 0.52  f3 440.0  q3 2.4 g3 0.48))
      ((trumpet)     (setq f1 1150.0 q1 2.8 g1 0.55  f2 2350.0 q2 3.2 g2 0.68  f3 4100.0 q3 2.4 g3 0.52))
      ((horn)        (setq f1 340.0  q1 2.8 g1 0.65  f2 780.0  q2 3.0 g2 0.60  f3 1650.0 q3 2.2 g3 0.35))
      (else          (setq f1 285.0  q1 3.5 g1 0.55  f2 600.0  q2 3.5 g2 0.55  f3 2200.0 q3 2.5 g3 0.45)))
    self)

  (method (process inputs nframes)
    (let* ((x    (%mod-in inputs 'in 0.0 nframes))
           (rcv  (%mod-in-opt inputs 'resonance nframes))
           (bcv  (%mod-in-opt inputs 'brightness nframes))
           (rmul (tensor-clamp (+ p-res (if rcv (* 0.8 rcv) 0.0)) 0.4 3.0))
           (brt  (tensor-clamp (+ p-bright (if bcv (* 0.5 bcv) 0.0)) 0.05 1.0))
           (fc-l (* 500.0 (** 26.0 brt))) ;; 500 Hz .. 13 kHz radiation lowpass
           (m1   (diff-svf x (tensor (list f1) 'dtype 'float32) (* q1 rmul) st1 sr))
           (m2   (diff-svf x (tensor (list f2) 'dtype 'float32) (* q2 rmul) st2 sr))
           (m3   (diff-svf x (tensor (list f3) 'dtype 'float32) (* q3 rmul) st3 sr))
           (bp1  (m1 'select 0 1))
           (bp2  (m2 'select 0 1))
           (bp3  (m3 'select 0 1))
           (body (+ (* g1 bp1) (* g2 bp2) (* g3 bp3)))
           (mix  (tensor-clamp p-mix 0.0 1.0))
           (blnd (+ (* (- 1.0 (* 0.55 mix)) x) (* mix body)))
           (fltd ((diff-svf blnd fc-l (tensor '(0.75) 'dtype 'float32) lp-st sr) 'select 0 0)))
      (setq st1 (tensor (list (((bp1 'select 0 (- nframes 1)) 'detach) 'item)
                              ((((m1 'select 0 0) 'select 0 (- nframes 1)) 'detach) 'item)) 'dtype 'float32)
            st2 (tensor (list (((bp2 'select 0 (- nframes 1)) 'detach) 'item)
                              ((((m2 'select 0 0) 'select 0 (- nframes 1)) 'detach) 'item)) 'dtype 'float32)
            st3 (tensor (list (((bp3 'select 0 (- nframes 1)) 'detach) 'item)
                              ((((m3 'select 0 0) 'select 0 (- nframes 1)) 'detach) 'item)) 'dtype 'float32)
            lp-st (tensor (list 0.0 (((fltd 'select 0 (- nframes 1)) 'detach) 'item)) 'dtype 'float32))
      (list (cons 'out (tanh (* 1.1 fltd)))))))

;; ==================== 7. Eurorack Modular Patchbay (`Rack`) ====================

(define-class Rack ()
  "Differentiable Eurorack Modular Patchbay.\nConnects any module's audio or CV outputs to any other module's inputs with summing, 1-to-many mults, learnable cable attenuverters, topological evaluation, feedback-cycle breaking, PyTorch autograd optimization, and live PipeWire/ALSA playback."
  (fields (sr 48000.0)
          (modules '())    ;; alist: ((name . module-obj) ...)
          (cables '())     ;; list of (src-name src-jack dst-name dst-jack gain-tensor-or-num)
          (prev-outs '())) ;; cached previous block outputs for breaking feedback loops

  (constructor args
    "Create an empty Eurorack `Rack`: `(Rack [sr=48000])`."
    (when (>= (length args) 1) (setq sr (exact->inexact (car args)))))

  (method (add! name mod)
    "Mount module `mod` in the rack under symbol `name` (syncs sample rate) and return `mod`."
    (mod 'set-sr! sr)
    (setq modules (append modules (list (cons name mod))))
    mod)

  (method (remove! name)
    "Unmount module `name` from the rack and remove all cables attached to it."
    (let ((mn (self '%resolve-name name)))
      (setq modules (filter (lambda (p) (not (eq? (car p) mn))) modules)
            cables  (filter (lambda (c) (and (not (eq? (list-ref c 0) mn))
                                             (not (eq? (list-ref c 2) mn))))
                            cables)
            prev-outs (filter (lambda (p) (not (eq? (car p) mn))) prev-outs)))
    self)

  (method (move! name delta)
    "Shift module `name` left (delta < 0) or right (delta > 0) in mount order."
    (let* ((mn  (self '%resolve-name name))
           (vec (list->vector modules))
           (n   (vector-length vec))
           (pos (let loop ((i 0))
                  (cond ((>= i n) -1)
                        ((eq? (car (vector-ref vec i)) mn) i)
                        (else (loop (+ i 1)))))))
      (when (>= pos 0)
        (let ((dst (max 0 (min (- n 1) (+ pos delta)))))
          (when (not (= pos dst))
            (let ((tmp (vector-ref vec pos)))
              (vector-set! vec pos (vector-ref vec dst))
              (vector-set! vec dst tmp)
              (setq modules (let loop ((i 0) (acc '()))
                              (if (>= i n) (reverse acc)
                                  (loop (+ i 1) (cons (vector-ref vec i) acc))))))))))
    self)

  (method (module name)
    "Retrieve mounted module by symbol `name`."
    (let ((p (assq name modules)))
      (if p (cdr p) (error "Rack: unknown module" name))))

  (method (%resolve-name m)
    (if (symbol? m)
        m
        (let loop ((xs modules))
          (cond ((null? xs) (error "Rack: module not mounted in rack" m))
                ((eq? (cdar xs) m) (caar xs))
                (else (loop (cdr xs)))))))

  (method (patch! src src-jack dst dst-jack . rest)
    "Patch `src:src-jack` -> `dst:dst-jack` with optional `[attenuverter=1.0]` and `[learnable?=#f]`.\nMultiple cables into the same input jack sum automatically."
    (let* ((sn (self '%resolve-name src))
           (dn (self '%resolve-name dst))
           (g0 (if (>= (length rest) 1) (list-ref rest 0) 1.0))
           (lr (if (>= (length rest) 2) (list-ref rest 1) #f))
           (gain (if (tensor? g0) g0
                     (if lr (eurorack-param g0 #t) (exact->inexact g0)))))
      ;; Validate module existence
      (self 'module sn)
      (self 'module dn)
      (setq cables (append cables (list (list sn src-jack dn dst-jack gain))))
      self))

  (method (unpatch! src src-jack dst dst-jack)
    "Remove patch cable connecting `src:src-jack` -> `dst:dst-jack`."
    (let ((sn (self '%resolve-name src))
          (dn (self '%resolve-name dst)))
      (setq cables
            (let loop ((cs cables) (acc '()))
              (cond ((null? cs) (reverse acc))
                    ((and (eq? (list-ref (car cs) 0) sn)
                          (eq? (list-ref (car cs) 1) src-jack)
                          (eq? (list-ref (car cs) 2) dn)
                          (eq? (list-ref (car cs) 3) dst-jack))
                     (loop (cdr cs) acc))
                    (else (loop (cdr cs) (cons (car cs) acc)))))))
    self)

  (method (clear-cables!)
    "Remove all patch cables from the rack."
    (setq cables '())
    self)

  (method (set-cable-gain! src src-jack dst dst-jack gain . rest)
    "Set/create/remove a patch cable with bipolar attenuverter `gain` (0.0 removes cable). Optional [learnable?=#f]."
    (let ((lr (if (null? rest) #f (car rest))))
      (self 'unpatch! src src-jack dst dst-jack)
      (when (or (tensor? gain) (> (abs gain) 1e-4))
        (self 'patch! src src-jack dst dst-jack gain lr)))
    self)

  (method (parameters)
    "Collect all learnable PyTorch `Tensor` parameters across all mounted modules AND learnable patch cables."
    (let ((ps '()))
      (for-each (lambda (m)
                  (setq ps (append ps ((cdr m) 'parameters))))
                modules)
      (for-each (lambda (c)
                  (let ((g (list-ref c 4)))
                    (when (and (tensor? g) (g 'requires-grad?))
                      (setq ps (append ps (list g))))))
                cables)
      ps))

  (method (zero-grad!)
    "Zero gradients on all module and cable parameters in the rack."
    (for-each (lambda (p) (p 'zero-grad!)) (self 'parameters))
    self)

  (method (reset!)
    "Reset internal state of all modules and feedback buffers."
    (for-each (lambda (m) ((cdr m) 'reset!)) modules)
    (setq prev-outs '())
    self)

  (method (%topo-order)
    ;; Kahn's topological sort over mounted modules; appends any cycle members in mount order
    ;; so feedback patches execute deterministically using 1-block delayed outputs.
    (let* ((names (map car modules))
           (indeg (map (lambda (n) (cons n 0)) names)))
      (for-each
        (lambda (c)
          (let ((sn (list-ref c 0)) (dn (list-ref c 2)))
            (when (not (eq? sn dn))
              (let ((cell (assq dn indeg)))
                (when cell (set-cdr! cell (+ (cdr cell) 1)))))))
        cables)
      (let loop ((ready (let l ((xs indeg) (acc '()))
                          (cond ((null? xs) (reverse acc))
                                ((= (cdar xs) 0) (l (cdr xs) (cons (caar xs) acc)))
                                (else (l (cdr xs) acc)))))
                 (order '()))
        (if (null? ready)
            ;; Append any remaining nodes (part of feedback cycles) in mount order
            (let rem ((xs names) (ord order))
              (cond ((null? xs) (reverse ord))
                    ((memq (car xs) ord) (rem (cdr xs) ord))
                    (else (rem (cdr xs) (cons (car xs) ord)))))
            (let* ((u (car ready))
                   (rest-r (cdr ready))
                   (next-r rest-r))
              (for-each
                (lambda (c)
                  (when (and (eq? (list-ref c 0) u) (not (eq? (list-ref c 2) u)))
                    (let ((cell (assq (list-ref c 2) indeg)))
                      (when (and cell (> (cdr cell) 0))
                        (set-cdr! cell (- (cdr cell) 1))
                        (when (= (cdr cell) 0)
                          (setq next-r (append next-r (list (car cell)))))))))
                cables)
              (loop next-r (cons u order)))))))

  (method (render nframes . rest)
    "Evaluate the patched modular graph for `nframes` samples.\nOptional `[ext-inputs]` alist of `((mod-name . ((in-jack . tensor) ...)) ...)`.\nReturns alist `((mod-name . ((out-jack . tensor) ...)) ...)` with full PyTorch autograd intact."
    (let ((ext (if (null? rest) '() (car rest)))
          (order (self '%topo-order))
          (cur-outs '()))
      (for-each
        (lambda (mname)
          (let* ((mod (self 'module mname))
                 (in-alist '()))
            ;; 1. Seed with any external inputs provided for this module
            (let ((ep (assq mname ext)))
              (when ep
                (for-each (lambda (kv)
                            (setq in-alist (cons (cons (car kv) (%mod-as-signal (cdr kv) nframes)) in-alist)))
                          (cdr ep))))
            ;; 2. Sum all incoming patch cables (using cur-outs, or prev-outs for feedback loops!)
            (for-each
              (lambda (c)
                (when (eq? (list-ref c 2) mname)
                  (let* ((sn   (list-ref c 0))
                         (sj   (list-ref c 1))
                         (dj   (list-ref c 3))
                         (gain (list-ref c 4))
                         (src-outs (or (assq sn cur-outs) (assq sn prev-outs)))
                         (sig-pair (and src-outs (assq sj (cdr src-outs))))
                         (sig (if sig-pair
                                  (%mod-as-signal (cdr sig-pair) nframes)
                                  (tensor-zeros (list nframes) 'dtype 'float32)))
                         (scaled (* gain sig))
                         (existing (assq dj in-alist)))
                    (if existing
                        (set-cdr! existing (+ (cdr existing) scaled))
                        (setq in-alist (cons (cons dj scaled) in-alist))))))
              cables)
            ;; 3. Run module DSP
            (let ((outs (mod 'process in-alist nframes)))
              (setq cur-outs (cons (cons mname outs) cur-outs)))))
        order)
      ;; Cache detached outputs for any feedback cables on the next block
      (setq prev-outs
            (map (lambda (mo)
                   (cons (car mo)
                         (map (lambda (jo) (cons (car jo) ((cdr jo) 'detach)))
                              (cdr mo))))
                 cur-outs))
      cur-outs))

  (method (render-out nframes out-mod . rest)
    "Render `nframes` samples and return the `[nframes]` Tensor from `out-mod`'s `[out-jack='out]`.\nOptional `[ext-inputs]`."
    (let* ((oj  (if (>= (length rest) 1) (list-ref rest 0) 'out))
           (ext (if (>= (length rest) 2) (list-ref rest 1) '()))
           (on  (self '%resolve-name out-mod))
           (res (self 'render nframes ext))
           (mo  (assq on res))
           (jo  (and mo (assq oj (cdr mo)))))
      (if jo (cdr jo) (error "Rack.render-out: output jack not found" (list on oj)))))

  (method (print-patch)
    "Print a clean Eurorack patch sheet of mounted modules and cables."
    (println "=== Eurorack Patch Sheet ===")
    (println "Modules:" (map car modules))
    (for-each (lambda (c)
                (let* ((g (list-ref c 4))
                       (gv (if (tensor? g) (format "~a [grad]" ((g 'detach) 'item)) g)))
                  (println (format "  ~a:~a  --(~a)-->  ~a:~a"
                                   (list-ref c 0) (list-ref c 1) gv
                                   (list-ref c 2) (list-ref c 3)))))
              cables)
    self)

  (method (play! out-mod . rest)
    "Stream this modular patch live to Linux PipeWire/ALSA (`lib/music.scm`).\nUsage: (rack 'play! out-mod [out-jack='out] [duration-s=2.0] [device=\"default\"] [block=512])"
    (import "music")
    (let* ((oj  (if (>= (length rest) 1) (list-ref rest 0) 'out))
           (dur (if (>= (length rest) 2) (list-ref rest 1) 2.0))
           (dev (if (>= (length rest) 3) (list-ref rest 2) "default"))
           (blk (if (>= (length rest) 4) (list-ref rest 3) 512))
           (ao  (AudioOut dev (inexact->exact (round sr)) 1 blk #f))
           (nblocks (max 1 (inexact->exact (round (/ (* dur sr) blk))))))
      (no-grad
        (for* (k 0 nblocks)
          (let ((y (tensor-clamp (self 'render-out blk out-mod oj) -0.99 0.99)))
            (ao 'write! y))))
      (ao 'drain!)
      (ao 'close!)
      self)))
