;; ============================================================================
;; lib/neural_synth.scm — Causal À Trous ConvNet Neural Synthesizer
;; ============================================================================
;;
;; A WaveNet / dilated-TCN neural audio synthesizer conditioned on:
;;   1. Pitch & phase sine-cosine waves: sin(h * phi(t)), cos(h * phi(t))
;;      plus register pitch encoding sin/cos(pi * norm_midi(t))
;;   2. Timbre parameter vector (continuous [B, D_timbre] or time-varying [B, D_timbre, L],
;;      plus optional learnable instrument TimbreBank embeddings)
;;   3. Breath / volume / expression control signal e(t) in [0, 1]
;;   4. Onset positional encoding: sin/cos(2*pi * t_onset / 2^k) over power-of-two periods
;;
;; Backbone: stack of causal convolutions à trous (exponentially dilated 1D convs)
;; with gated activations, residual connections, and multi-scale skip aggregation
;; giving a wide receptive field (e.g. 2047..4095 samples) for transients & body resonance.
;;
;; Usage:
;;   (import "neural_synth")

(load "lib/nnlib/nnlib.scm")
(import "audio")
(import "music")

(define %ns-pi  3.141592653589793)
(define %ns-2pi 6.283185307179586)

;; ==================== Tensor Shape Helpers ====================

(define (%ns-ensure-2d x)
  "Ensure control tensor `x` has shape [B, L] (promotes 1D [L] -> [1, L])."
  (if (= (length (x 'shape)) 1)
      (x 'unsqueeze 0)
      x))

(define (%ns-ensure-3d x)
  "Ensure channel tensor `x` has shape [B, C, L]."
  (let ((nd (length (x 'shape))))
    (cond ((= nd 1) ((x 'unsqueeze 0) 'unsqueeze 0))
          ((= nd 2) (x 'unsqueeze 1))
          (else x))))

(define (%ns-broadcast-timbre timbre B L dev)
  "Broadcast timbre parameters to [B, D_timbre, L] on `dev`."
  (let* ((t  (timbre 'to dev))
         (sh (t 'shape))
         (nd (length sh)))
    (cond
      ((= nd 1)
       ;; [D] -> [B, D, L]
       (((t 'unsqueeze 0) 'unsqueeze 2) 'expand (list B (car sh) L)))
      ((= nd 2)
       ;; [B, D] -> [B, D, L]
       ((t 'unsqueeze 2) 'expand (list (car sh) (cadr sh) L)))
      ((= nd 3)
       ;; [B, D, L]
       t)
      (else
       (error "neural-synth: timbre tensor must be 1D [D], 2D [B,D], or 3D [B,D,L]")))))

;; ==================== Control-to-Feature Conditioning Encoder ====================

(define (neural-synth-input-dim n-harmonics expr-dim n-onset-bands timbre-dim)
  "Total input channel count for `NeuralSynth`:
2*n-harmonics (phase sin/cos) + 2 (pitch sin/cos) + expr-dim + 2*n-onset-bands + timbre-dim."
  (+ (* 2 n-harmonics) 2 expr-dim (* 2 n-onset-bands) timbre-dim))

(define (neural-synth-encode-features f0-hz breath onset-samples timbre sr . opts)
  "Encode sample-rate synthesis controls into the [B, C_in, L] feature tensor for `NeuralSynth`.

Arguments:
  f0-hz         : [B, L] or [L] instantaneous pitch in Hz (<= 0 for unvoiced/rest)
  breath        : [B, L], [L], or [B, expr-dim, L] breath/volume/expression in [0, 1]
  onset-samples : [B, L] or [L] samples elapsed since current note onset (>= 0)
  timbre        : [D], [B, D], or [B, D, L] timbre parameter vector(s)
  sr            : sample rate in Hz (e.g. 16000)

Keyword options:
  'n-harmonics    4   ; number of phase harmonic sin/cos pairs (h = 1..H)
  'onset-min-pow  4   ; smallest power-of-two period 2^k (default 2^4 = 16 samples)
  'n-onset-bands  12  ; number of power-of-two onset PE bands (2^4 .. 2^15)
  'init-phase     #f  ; optional [B, 1] or scalar initial phase (radians) for streaming
  'return-phase?  #f  ; if #t, returns (list features final-phase)

Returns:
  `features` tensor of shape [B, C_in, L] (or `(list features final-phase)` if `'return-phase? #t`)."
  (let* ((cfg          (%nn-parse-opts opts
                         '((n-harmonics   . 4)
                           (onset-min-pow . 4)
                           (n-onset-bands . 12)
                           (init-phase    . #f)
                           (return-phase? . #f))))
         (n-harm       (dict-ref cfg 'n-harmonics 4))
         (min-pow      (dict-ref cfg 'onset-min-pow 4))
         (n-bands      (dict-ref cfg 'n-onset-bands 12))
         (init-phase   (dict-ref cfg 'init-phase #f))
         (ret-phase?   (dict-ref cfg 'return-phase? #f))
         (f0           (%ns-ensure-2d f0-hz))
         (dev          (f0 'device))
         (B            (f0 'size 0))
         (L            (f0 'size 1))
         (onset        ((%ns-ensure-2d onset-samples) 'to dev))
         (expr         ((%ns-ensure-3d breath) 'to dev))
         (timb         (%ns-broadcast-timbre timbre B L dev))
         ;; Active voice mask: 1.0 where f0 > 1 Hz, else 0.0
         (active       ((f0 'gt 1.0) 'to 'float32))
         (f0-safe      (tensor-maximum f0 (tensor-full (list B L) 1.0 'device dev)))
         ;; 1. Phase accumulator: phi(t) = init_phase + sum_{<=t} 2*pi * f0 / sr
         (dphi         (* (/ %ns-2pi (exact->inexact sr)) (* f0 active)))
         (phi-raw      (dphi 'cumsum 1))
         (phi          (if init-phase
                           (if (tensor? init-phase)
                               (+ phi-raw (init-phase 'to dev))
                               (+ phi-raw init-phase))
                           phi-raw))
         ;; Multi-harmonic phase sin/cos: [B, 2*H, L]
         (harm-k       ((tensor-arange 1 (+ n-harm 1) 1 'dtype 'float32 'device dev)
                        'reshape (list 1 n-harm 1)))
         (phi-h        (* (phi 'unsqueeze 1) harm-k))
         (act3         (active 'unsqueeze 1))
         (phase-sin    (* (phi-h 'sin) act3))
         (phase-cos    (* (phi-h 'cos) act3))
         ;; 2. Pitch register encoding: sin/cos of normalized MIDI pitch
         ;;    midi = 69 + 12 * log2(f0 / 440), norm in [-1, 1] over +/- 3 octaves around C4
         (midi-est     (+ 69.0 (* 12.0 (/ ((/ f0-safe 440.0) 'log) (log 2.0)))))
         (pitch-ang    (* %ns-pi (/ (- midi-est 60.0) 36.0)))
         (pitch-sin    (* ((pitch-ang 'sin) 'unsqueeze 1) act3))
         (pitch-cos    (* ((pitch-ang 'cos) 'unsqueeze 1) act3))
         ;; 3. Onset positional encoding with power-of-two periods 2^(min-pow + i)
         (pows         (let loop ((i 0) (acc '()))
                         (if (>= i n-bands)
                             (reverse acc)
                             (loop (+ i 1) (cons (/ %ns-2pi (expt 2.0 (+ min-pow i))) acc)))))
         (omega-onset  ((tensor pows 'dtype 'float32 'device dev) 'reshape (list 1 n-bands 1)))
         (onset-ang    (* (onset 'unsqueeze 1) omega-onset))
         (onset-sin    (* (onset-ang 'sin) act3))
         (onset-cos    (* (onset-ang 'cos) act3))
         ;; Concatenate all channels along dim=1: [B, C_in, L]
         (feats        (tensor-cat (list phase-sin phase-cos
                                         pitch-sin pitch-cos
                                         expr
                                         onset-sin onset-cos
                                         timb)
                                   1)))
    (if ret-phase?
        (let* ((last-phi (phi 'narrow 1 (- L 1) 1))
               ;; Wrap phase to [0, 2*pi) to preserve float32 precision over long streams
               (wrapped  (- last-phi (* %ns-2pi ((/ last-phi %ns-2pi) 'floor)))))
          (list feats wrapped))
        feats)))

;; ==================== Causal À Trous ConvNet Building Blocks ====================

(define-class CausalAtrousConv1d (Module)
  "1D Convolution à trous (dilated conv) with causal left-only padding (or centered symmetric padding).
Usage:
  (CausalAtrousConv1d in-ch out-ch kernel-size ['dilation 1] ['causal? #t] ['bias #t] ['device 'cpu])"
  (fields in-ch out-ch kernel-size (dilation 1) (causal? #t) pad-left pad-right conv)
  (constructor (ic oc ks . opts)
    (let* ((cfg    (%nn-parse-opts opts '((dilation . 1) (causal? . #t) (bias . #t) (device . cpu))))
           (d      (dict-ref cfg 'dilation 1))
           (c?     (dict-ref cfg 'causal? #t))
           (ub     (dict-ref cfg 'bias #t))
           (dev    (dict-ref cfg 'device 'cpu))
           (total  (* (- ks 1) d)))
      (setq in-ch       ic
            out-ch      oc
            kernel-size ks
            dilation    d
            causal?     c?
            pad-left    (if c? total (quotient total 2))
            pad-right   (if c? 0 (- total (quotient total 2)))
            device      dev
            conv        (Conv1d ic oc ks 1 0 'dilation d 'bias ub 'device dev))))
  (method (submodules) (list conv))
  (method (forward x)
    (let ((xp (if (and (= pad-left 0) (= pad-right 0))
                  x
                  (nn-pad x (list pad-left pad-right)))))
      (conv xp))))

(define-class AtrousBlock (Module)
  "WaveNet / TCN-style gated à trous residual + skip block:
  z   = CausalAtrousConv1d(h; dilation=d) [+ cond_proj(cond)]
  act = tanh(z_f) * sigmoid(z_g)
  h'  = (h + res_proj(act)) * 0.70710678
  sk  = skip_proj(act)
Usage:
  (AtrousBlock hidden-ch skip-ch kernel-size dilation ['cond-ch 0] ['causal? #t] ['device 'cpu])"
  (fields hidden-ch skip-ch kernel-size dilation (cond-ch 0) (causal? #t)
          dilated-conv cond-proj res-proj skip-proj)
  (constructor (hc sc ks d . opts)
    (let* ((cfg ( %nn-parse-opts opts '((cond-ch . 0) (causal? . #t) (device . cpu))))
           (cc  (dict-ref cfg 'cond-ch 0))
           (c?  (dict-ref cfg 'causal? #t))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq hidden-ch    hc
            skip-ch      sc
            kernel-size  ks
            dilation     d
            cond-ch      cc
            causal?      c?
            device       dev
            dilated-conv (CausalAtrousConv1d hc (* 2 hc) ks 'dilation d 'causal? c? 'device dev)
            cond-proj    (if (> cc 0) (Conv1d cc (* 2 hc) 1 1 0 'device dev) #f)
            res-proj     (Conv1d hc hc 1 1 0 'device dev)
            skip-proj    (Conv1d hc sc 1 1 0 'device dev))))
  (method (submodules)
    (if cond-proj
        (list dilated-conv cond-proj res-proj skip-proj)
        (list dilated-conv res-proj skip-proj)))
  (method (forward h . rest)
    (let* ((cond-in (if (pair? rest) (car rest) #f))
           (z0      (dilated-conv h))
           (z       (if (and cond-proj cond-in) (+ z0 (cond-proj cond-in)) z0))
           (parts   (z 'split hidden-ch 1))
           (zf      (car parts))
           (zg      (cadr parts))
           (act     (* (nn-tanh zf) (nn-sigmoid zg)))
           (h-next  (* (+ h (res-proj act)) 0.70710678))
           (skip    (skip-proj act)))
      (list h-next skip))))

;; ==================== Main Neural Synthesizer Module ====================

(define-class NeuralSynth (Module)
  "Causal À Trous ConvNet Neural Synthesizer.

Maps sample-rate pitch/phase sin-cos waves, timbre parameters, breath/expression,
and power-of-two onset positional encodings directly to expressive audio waveforms.

Usage:
  (NeuralSynth ['sr 16000] ['timbre-dim 8] ['n-timbres 8] ['n-harmonics 4]
               ['expr-dim 1] ['onset-min-pow 4] ['n-onset-bands 12]
               ['hidden-ch 64] ['skip-ch 64] ['kernel-size 3]
               ['dilations '(1 2 4 8 16 32 64 128 256 512)]
               ['causal? #t] ['local-cond? #t] ['device 'cpu])"
  (fields sr timbre-dim n-timbres n-harmonics expr-dim onset-min-pow n-onset-bands
          in-ch hidden-ch skip-ch kernel-size dilations causal? local-cond?
          timbre-bank in-proj blocks head-mid head-out)
  (constructor opts
    (let* ((cfg (%nn-parse-opts opts
                  '((sr            . 16000)
                    (timbre-dim    . 8)
                    (n-timbres     . 8)
                    (n-harmonics   . 4)
                    (expr-dim      . 1)
                    (onset-min-pow . 4)
                    (n-onset-bands . 12)
                    (hidden-ch     . 64)
                    (skip-ch       . 64)
                    (kernel-size   . 3)
                    (dilations     . (1 2 4 8 16 32 64 128 256 512))
                    (causal?       . #t)
                    (local-cond?   . #t)
                    (device        . cpu))))
           (sr-v     (dict-ref cfg 'sr 16000))
           (td       (dict-ref cfg 'timbre-dim 8))
           (nt       (dict-ref cfg 'n-timbres 8))
           (nh       (dict-ref cfg 'n-harmonics 4))
           (ed       (dict-ref cfg 'expr-dim 1))
           (omp      (dict-ref cfg 'onset-min-pow 4))
           (nob      (dict-ref cfg 'n-onset-bands 12))
           (hc       (dict-ref cfg 'hidden-ch 64))
           (sc       (dict-ref cfg 'skip-ch 64))
           (ks       (dict-ref cfg 'kernel-size 3))
           (dils     (dict-ref cfg 'dilations '(1 2 4 8 16 32 64 128 256 512)))
           (c?       (dict-ref cfg 'causal? #t))
           (lc?      (dict-ref cfg 'local-cond? #t))
           (dev      (dict-ref cfg 'device 'cpu))
           (ic       (neural-synth-input-dim nh ed nob td))
           (cond-c   (if lc? (+ td ed) 0))
           (blk-list (map (lambda (d)
                            (AtrousBlock hc sc ks d
                                         'cond-ch cond-c
                                         'causal? c?
                                         'device dev))
                          dils)))
      (setq sr            sr-v
            timbre-dim    td
            n-timbres     nt
            n-harmonics   nh
            expr-dim      ed
            onset-min-pow omp
            n-onset-bands nob
            in-ch         ic
            hidden-ch     hc
            skip-ch       sc
            kernel-size   ks
            dilations     dils
            causal?       c?
            local-cond?   lc?
            device        dev
            timbre-bank   (Embedding nt td 'device dev 'init-std 0.5)
            in-proj       (Conv1d ic hc 1 1 0 'device dev)
            blocks        (apply ModuleList blk-list)
            head-mid      (Conv1d sc sc 1 1 0 'device dev)
            head-out      (Conv1d sc 1  1 1 0 'device dev))))
  (method (submodules)
    (list timbre-bank in-proj blocks head-mid head-out))
  (method (receptive-field)
    "Return exact receptive field in samples: 1 + sum((kernel_size - 1) * d)."
    (let loop ((ds dilations) (acc 1))
      (if (null? ds)
          acc
          (loop (cdr ds) (+ acc (* (- kernel-size 1) (car ds)))))))
  (method (receptive-field-ms)
    (* 1000.0 (/ (exact->inexact (self 'receptive-field)) (exact->inexact sr))))
  (method (timbre-vec id-or-tensor)
    "Resolve integer instrument ID (0..n-timbres-1), list of floats, or Tensor into timbre parameters."
    (cond
      ((tensor? id-or-tensor) (id-or-tensor 'to device))
      ((integer? id-or-tensor)
       (let ((idx (tensor (list id-or-tensor) 'dtype 'int64 'device device)))
         ((timbre-bank idx) 'squeeze 0)))
      ((list? id-or-tensor)
       (tensor id-or-tensor 'dtype 'float32 'device device))
      (else
       (error "NeuralSynth: timbre must be an integer ID, float list, or Tensor"))))
  (method (encode-features f0-hz breath onset-samples timbre . rest)
    (let ((init-phase (if (pair? rest) (car rest) #f))
          (ret-phase? (if (>= (length rest) 2) (cadr rest) #f))
          (tvec       (self 'timbre-vec timbre)))
      (neural-synth-encode-features f0-hz breath onset-samples tvec sr
                                    'n-harmonics n-harmonics
                                    'onset-min-pow onset-min-pow
                                    'n-onset-bands n-onset-bands
                                    'init-phase init-phase
                                    'return-phase? ret-phase?)))
  (method (forward-features feats)
    "Run dilated ConvNet backbone directly on encoded feature tensor [B, C_in, L] -> [B, L]."
    (let* ((h0       (in-proj feats))
           (B        (feats 'size 0))
           (L        (feats 'size 2))
           ;; Local conditioning slices: expression + timbre channels (for FiLM-like injection)
           (expr-off (+ (* 2 n-harmonics) 2))
           (timb-off (- in-ch timbre-dim))
           (lcond    (if local-cond?
                         (tensor-cat (list (feats 'narrow 1 expr-off expr-dim)
                                           (feats 'narrow 1 timb-off timbre-dim))
                                     1)
                         #f))
           (n-blks   (blocks 'length))
           (inv-sq   (/ 1.0 (sqrt (exact->inexact (max 1 n-blks)))))
           (h        h0)
           (skip-sum #f))
      (blocks 'for-each
        (lambda (blk)
          (let* ((res  (if local-cond? (blk h lcond) (blk h)))
                 (hn   (car res))
                 (sk   (cadr res)))
            (set! h hn)
            (set! skip-sum (if skip-sum (+ skip-sum sk) sk)))))
      (let* ((s1  (* skip-sum inv-sq))
             (s2  (* s1 (nn-sigmoid s1)))          ;; SiLU
             (m1  (head-mid s2))
             (m2  (* m1 (nn-sigmoid m1)))          ;; SiLU
             (raw (head-out m2))                   ;; [B, 1, L]
             (wav (nn-tanh raw)))
        (wav 'squeeze 1))))                        ;; [B, L]
  (method (forward f0-hz breath onset-samples timbre . rest)
    "End-to-end differentiable synthesis: controls -> audio waveform [B, L]."
    (let* ((init-phase (if (pair? rest) (car rest) #f))
           (f0-dev     (f0-hz 'to device))
           (br-dev     (breath 'to device))
           (on-dev     (onset-samples 'to device))
           (feats      (self 'encode-features f0-dev br-dev on-dev timbre init-phase #f)))
      (self 'forward-features feats)))
  (method (synthesize-controls f0-hz breath onset-samples timbre . rest)
    "Chunked streaming synthesis of arbitrarily long 1D control curves [L] with exact causal overlap.
Returns 1D float32 CPU waveform tensor [L]."
    (let* ((chunk-size (if (pair? rest) (car rest) 8192))
           (rf         (self 'receptive-field))
           (ctx        (- rf 1))
           (L          (car (f0-hz 'shape)))
           (tvec       (self 'timbre-vec timbre))
           (chunks     '())
           (phase      (tensor-zeros '(1 1) 'device device))
           (hist-feats #f))
      (no-grad
        (let loop ((pos 0))
          (when (< pos L)
            (let* ((n       (min chunk-size (- L pos)))
                   (f0-c    ((f0-hz 'narrow 0 pos n) 'to device))
                   (br-c    ((breath 'narrow 0 pos n) 'to device))
                   (on-c    ((onset-samples 'narrow 0 pos n) 'to device))
                   (enc     (neural-synth-encode-features f0-c br-c on-c tvec sr
                              'n-harmonics n-harmonics
                              'onset-min-pow onset-min-pow
                              'n-onset-bands n-onset-bands
                              'init-phase phase
                              'return-phase? #t))
                   (cur-f   (car enc))
                   (next-p  (cadr enc))
                   (full-f  (if hist-feats (tensor-cat (list hist-feats cur-f) 2) cur-f))
                   (full-y  (self 'forward-features full-f))
                   (tot-len (full-y 'size 1))
                   (y-slice (((full-y 'narrow 1 (- tot-len n) n) 'squeeze 0) 'to 'cpu))
                   (keep    (min ctx (full-f 'size 2))))
              (set! phase next-p)
              (set! hist-feats (full-f 'narrow 2 (- (full-f 'size 2) keep) keep))
              (set! chunks (cons y-slice chunks))
              (loop (+ pos n))))))
      (tensor-cat (reverse chunks) 0)))
  (method (synthesize-notes notes duration-sec timbre . rest)
    "Render a note list `((start-sec dur-sec midi vel) ...)` via `NeuralSynth`.
Optional args: [chunk-size=8192] [vibrato-hz=5.2] [vibrato-cents=10.0]."
    (let* ((chunk-size (if (>= (length rest) 1) (list-ref rest 0) 8192))
           (vib-hz     (if (>= (length rest) 2) (list-ref rest 1) 5.2))
           (vib-cents  (if (>= (length rest) 3) (list-ref rest 2) 10.0))
           (ctrls      (notes->synth-controls notes duration-sec sr
                                              'vibrato-hz vib-hz
                                              'vibrato-cents vib-cents)))
      (self 'synthesize-controls (list-ref ctrls 0) (list-ref ctrls 1) (list-ref ctrls 2)
            timbre chunk-size))))

;; ==================== Stateful Real-Time Streamer (Live MIDI / PipeWire) ====================

(define-class NeuralSynthStreamer ()
  "Stateful real-time streaming synthesizer wrapping a trained `NeuralSynth`.
Maintains continuous phase, onset counter, and causal feature ring-buffer across audio blocks.
Usage:
  (define st (NeuralSynthStreamer synth [timbre=0]))
  (st 'note-on! 69 100)
  (define block (st 'render 512))"
  (fields synth sr timbre rf-ctx phase onset-counter active-midi target-midi
          cur-f0 cur-breath target-breath gate? hist-feats)
  (constructor (model . rest)
    (setq synth         model
          sr            (field model 'sr)
          timbre        (if (pair? rest) (car rest) 0)
          rf-ctx        (- (model 'receptive-field) 1)
          phase         (tensor-zeros '(1 1) 'device (field model 'device))
          onset-counter 0
          active-midi   60
          target-midi   60
          cur-f0        261.6256
          cur-breath    0.0
          target-breath 0.0
          gate?         #f
          hist-feats    #f))
  (method (set-timbre! t) (setq timbre t) self)
  (method (reset!)
    (setq phase         (tensor-zeros '(1 1) 'device (field synth 'device))
          onset-counter 0
          cur-breath    0.0
          target-breath 0.0
          gate?         #f
          hist-feats    #f)
    self)
  (method (note-on! note . rest)
    (let* ((vel  (if (pair? rest) (car rest) 100))
           (midi (if (symbol? note) (note->midi note) note)))
      (setq active-midi   midi
            target-midi   midi
            cur-f0        (midi->hz midi)
            target-breath (min 1.0 (max 0.05 (/ (exact->inexact vel) 127.0)))
            onset-counter 0
            gate?         #t)
      self))
  (method (note-off! . rest)
    (let ((note (if (pair? rest) (car rest) #f)))
      (when (or (not note) (= (if (symbol? note) (note->midi note) note) active-midi))
        (setq gate? #f
              target-breath 0.0)))
    self)
  (method (set-breath! val)
    (setq target-breath (min 1.0 (max 0.0 (exact->inexact val))))
    self)
  (method (handle-midi! ev)
    (when (pair? ev)
      (let ((tag (car ev)))
        (cond
          ((eq? tag 'note-on)
           (if (> (cadddr ev) 0)
               (self 'note-on! (caddr ev) (cadddr ev))
               (self 'note-off! (caddr ev))))
          ((eq? tag 'note-off)
           (self 'note-off! (caddr ev)))
          ((and (eq? tag 'cc) (= (caddr ev) 2)) ;; MIDI CC#2 = Breath Controller
           (self 'set-breath! (/ (exact->inexact (cadddr ev)) 127.0))))))
    self)
  (method (render n-frames)
    "Render the next `n-frames` audio samples as a 1D float32 CPU tensor."
    (let* ((dev     (field synth 'device))
           (f0-list '())
           (br-list '())
           (on-list '())
           (smooth  0.04))
      (let loop ((i 0))
        (when (< i n-frames)
          (set! cur-breath (+ cur-breath (* smooth (- target-breath cur-breath))))
          (let* ((active? (> cur-breath 0.002))
                 (f0-v    (if active? cur-f0 0.0))
                 (on-v    (if active? (exact->inexact onset-counter) 0.0)))
            (set! f0-list (cons f0-v f0-list))
            (set! br-list (cons cur-breath br-list))
            (set! on-list (cons on-v on-list))
            (when active? (set! onset-counter (+ onset-counter 1))))
          (loop (+ i 1))))
      (no-grad
        (let* ((f0-t   (tensor (reverse f0-list) 'dtype 'float32 'device dev))
               (br-t   (tensor (reverse br-list) 'dtype 'float32 'device dev))
               (on-t   (tensor (reverse on-list) 'dtype 'float32 'device dev))
               (tvec   (synth 'timbre-vec timbre))
               (enc    (neural-synth-encode-features f0-t br-t on-t tvec sr
                         'n-harmonics   (field synth 'n-harmonics)
                         'onset-min-pow (field synth 'onset-min-pow)
                         'n-onset-bands (field synth 'n-onset-bands)
                         'init-phase    phase
                         'return-phase? #t))
               (cur-f  (car enc))
               (next-p (cadr enc))
               (full-f (if hist-feats (tensor-cat (list hist-feats cur-f) 2) cur-f))
               (full-y (synth 'forward-features full-f))
               (tot    (full-y 'size 1))
               (out    (((full-y 'narrow 1 (- tot n-frames) n-frames) 'squeeze 0) 'to 'cpu))
               (keep   (min rf-ctx (full-f 'size 2))))
          (setq phase      next-p
                hist-feats (full-f 'narrow 2 (- (full-f 'size 2) keep) keep))
          out)))))

;; ==================== Differentiable Batched Multi-Scale STFT + Waveform Loss ====================

(define (batched-multi-scale-stft-loss pred target . rest)
  "Device-aware batched multi-resolution STFT loss (spectral convergence + log-magnitude L1).
Accepts 1D [L] or 2D [B, L] tensors on CPU or XPU/CUDA.
Usage: (batched-multi-scale-stft-loss pred target [fft-sizes='(128 256 512 1024)])"
  (let* ((sizes (if (pair? rest) (car rest) '(128 256 512 1024)))
         (p     (%ns-ensure-2d pred))
         (t     (%ns-ensure-2d target))
         (dev   (p 'device))
         (L     (p 'size 1))
         (eps   1e-5)
         (total (tensor '(0.0) 'dtype 'float32 'device dev))
         (used  0))
    (for-each
      (lambda (nfft)
        (when (<= nfft L)
          (let* ((hop    (max 1 (quotient nfft 4)))
                 (ar     (tensor-arange 0 nfft 1 'dtype 'float32 'device dev))
                 (hann   ((- 0.5 (* 0.5 ((* ar (/ %ns-2pi (exact->inexact nfft))) 'cos)))
                          'reshape (list 1 1 nfft)))
                 (pf     (* (tensor-unfold p 1 nfft hop) hann))
                 (tf     (* (tensor-unfold t 1 nfft hop) hann))
                 (ps     (fft-rfft pf 2))
                 (ts     (fft-rfft tf 2))
                 (pr     (tensor-real ps))
                 (pi     (tensor-imag ps))
                 (tr     (tensor-real ts))
                 (ti     (tensor-imag ts))
                 (pmag   (sqrt (+ (* pr pr) (* pi pi) 1e-8)))
                 (tmag   (sqrt (+ (* tr tr) (* ti ti) 1e-8)))
                 ;; Spectral convergence + log magnitude L1
                 (diff   (- pmag tmag))
                 (sc     (/ (sqrt (+ ((* diff diff) 'mean) 1e-8))
                            (+ (sqrt (+ ((* tmag tmag) 'mean) 1e-8)) 1e-4)))
                 (l1-log (((- ((+ pmag eps) 'log) ((+ tmag eps) 'log)) 'abs) 'mean)))
            (set! total (+ total sc (* 0.5 l1-log)))
            (set! used (+ used 1)))))
      sizes)
    (/ total (exact->inexact (max 1 used)))))

(define (neural-synth-loss pred target . rest)
  "Combined Neural Synthesizer training objective:
  Multi-Scale STFT (spectral convergence + log-mag L1) + phase-aligned waveform L1.
Usage: (neural-synth-loss pred target [fft-sizes='(128 256 512 1024)] [wave-weight=0.5])"
  (let* ((sizes  (if (>= (length rest) 1) (list-ref rest 0) '(128 256 512 1024)))
         (wave-w (if (>= (length rest) 2) (list-ref rest 1) 0.5))
         (p      (%ns-ensure-2d pred))
         (t      (%ns-ensure-2d target))
         (stft-l (batched-multi-scale-stft-loss p t sizes))
         (wav-l  (nn-l1-loss p t)))
    (+ stft-l (* wave-w wav-l))))

;; ==================== Note Sequence -> Sample-Rate Control Curves ====================

(define (notes->synth-controls notes duration-sec sr . opts)
  "Convert a monophonic note list `((start-sec dur-sec midi vel) ...)` into sample-rate tensors:
  `(list f0-hz breath onset-samples)` each of shape `[L]` (float32 CPU).
Automatically synthesizes smooth breath attack/release envelopes, gentle expressive vibrato,
and onset sample counters that reset on every note attack.

Options:
  'vibrato-hz     5.2
  'vibrato-cents  10.0
  'attack-sec     0.020
  'release-sec    0.045
  'legato-glide   0.012"
  (let* ((cfg       (%nn-parse-opts opts
                      '((vibrato-hz    . 5.2)
                        (vibrato-cents . 10.0)
                        (attack-sec    . 0.020)
                        (release-sec   . 0.045)
                        (legato-glide  . 0.012))))
         (vib-hz    (dict-ref cfg 'vibrato-hz 5.2))
         (vib-cents (dict-ref cfg 'vibrato-cents 10.0))
         (att-s     (dict-ref cfg 'attack-sec 0.020))
         (rel-s     (dict-ref cfg 'release-sec 0.045))
         (L         (max 1 (inexact->exact (round (* duration-sec sr)))))
         (f0-vec    (make-vector L 0.0))
         (br-vec    (make-vector L 0.0))
         (on-vec    (make-vector L 0.0))
         (sr-f      (exact->inexact sr)))
    (for-each
      (lambda (ev)
        (let* ((t0      (exact->inexact (list-ref ev 0)))
               (dur     (exact->inexact (list-ref ev 1)))
               (midi    (let ((n (list-ref ev 2))) (if (symbol? n) (note->midi n) n)))
               (vel     (if (>= (length ev) 4) (exact->inexact (list-ref ev 3)) 0.85))
               (vel01   (if (> vel 1.5) (/ vel 127.0) vel))
               (base-hz (midi->hz midi))
               (s0      (max 0 (inexact->exact (round (* t0 sr-f)))))
               (s1      (min L (inexact->exact (round (* (+ t0 dur) sr-f)))))
               (att-n   (max 1 (inexact->exact (round (* (min att-s (* 0.35 dur)) sr-f)))))
               (rel-n   (max 1 (inexact->exact (round (* (min rel-s (* 0.45 dur)) sr-f)))))
               (ndur    (max 1 (- s1 s0))))
          (let loop ((i s0))
            (when (< i s1)
              (let* ((dt     (- i s0))
                     (rem    (- s1 i))
                     (t-note (/ (exact->inexact dt) sr-f))
                     ;; Smooth S-curve breath envelope with subtle phrasing swell
                     (env-a  (if (< dt att-n)
                                 (sin (* 0.5 %ns-pi (/ (exact->inexact dt) (exact->inexact att-n))))
                                 1.0))
                     (env-r  (if (< rem rel-n)
                                 (sin (* 0.5 %ns-pi (/ (exact->inexact rem) (exact->inexact rel-n))))
                                 1.0))
                     (swell  (+ 0.90 (* 0.10 (sin (* %ns-pi (/ (exact->inexact dt) (exact->inexact ndur)))))))
                     (br     (* vel01 env-a env-r swell))
                     ;; Delayed expressive vibrato (ramps in after 140 ms)
                     (vib-amt (min 1.0 (max 0.0 (/ (- t-note 0.14) 0.25))))
                     (vib-mul (expt 2.0 (/ (* vib-cents vib-amt (sin (* %ns-2pi vib-hz t-note))) 1200.0)))
                     (hz     (* base-hz vib-mul)))
                (vector-set! f0-vec i hz)
                (vector-set! br-vec i br)
                (vector-set! on-vec i (exact->inexact dt)))
              (loop (+ i 1))))))
      notes)
    (list (tensor (vector->list f0-vec) 'dtype 'float32)
          (tensor (vector->list br-vec) 'dtype 'float32)
          (tensor (vector->list on-vec) 'dtype 'float32))))

;; ==================== Built-In Expressive Multi-Timbre Target Instruments ====================
;;
;; Physically inspired analytic target instruments (0..3) so you can train and evaluate
;; the Neural Synthesizer immediately without external audio, AND also mix with real WAVs:
;;   0 = 'sax     : Jazz Tenor Saxophone (reed nonlinearity, chiff attack, warm lower formants)
;;   1 = 'trumpet : Muted Jazz Trumpet (Harmon-mute bright upper harmonics driven by breath)
;;   2 = 'rhodes  : Fender Rhodes Electric Piano (bell-like fast-decaying tine + warm fundamental)
;;   3 = 'bass    : Acoustic Upright Bass (woody pluck onset transient + warm decaying body)

(define *neural-synth-instrument-names*
  (vector "Tenor Sax" "Muted Trumpet" "Rhodes EP" "Upright Bass"))

(define (neural-synth-target-instrument inst-id f0-hz breath onset-samples sr)
  "Generate expressive reference audio `[B, L]` for instrument ID `0..3` (or symbol `'sax/'trumpet/'rhodes/'bass`)
directly from `(f0-hz, breath, onset-samples)` tensors. Runs fast & vectorized on CPU or XPU."
  (let* ((id     (cond ((eq? inst-id 'sax) 0)
                       ((eq? inst-id 'trumpet) 1)
                       ((eq? inst-id 'rhodes) 2)
                       ((eq? inst-id 'bass) 3)
                       (else (modulo inst-id 4))))
         (f0     (%ns-ensure-2d f0-hz))
         (dev    (f0 'device))
         (B      (f0 'size 0))
         (L      (f0 'size 1))
         (br     ((%ns-ensure-2d breath) 'to dev))
         (on     ((%ns-ensure-2d onset-samples) 'to dev))
         (t-on   (/ on (exact->inexact sr)))
         (active ((f0 'gt 1.0) 'to 'float32))
         (dphi   (* (/ %ns-2pi (exact->inexact sr)) (* f0 active)))
         (phi    (dphi 'cumsum 1))
         ;; Register-dependent spectral rolloff (higher pitches naturally have fewer harmonics)
         (f0-n   (/ f0 440.0)))
    (cond
      ;; 0: Tenor Saxophone — rich warm reed harmonics + onset chiff + soft saturation
      ((= id 0)
       (let* ((b2     (* br br))
              (chiff  (* (tensor-randn (list B L) 'device dev)
                         (((- (* 38.0 t-on)) 'exp) 'mul 0.14)
                         br active))
              ;; Harmonic stack with reed formant weighting & breath-driven brightness
              (h1     (* (phi 'sin) 0.55))
              (h2     (* ((phi 'mul 2.0) 'sin) (* 0.42 (+ 0.35 (* 0.65 br)))))
              (h3     (* ((phi 'mul 3.0) 'sin) (* 0.32 (+ 0.20 (* 0.80 b2)))))
              (h4     (* ((phi 'mul 4.0) 'sin) (* 0.18 b2)))
              (h5     (* ((phi 'mul 5.0) 'sin) (* 0.11 b2)))
              (h6     (* ((phi 'mul 6.0) 'sin) (* 0.06 b2)))
              (raw    (* (+ h1 h2 h3 h4 h5 h6) br active))
              (sat    (nn-tanh (* (+ raw chiff) 1.35))))
         (* sat 0.85)))

      ;; 1: Muted Jazz Trumpet — nasal mid-high formant emphasis, brassy lip attack
      ((= id 1)
       (let* ((att-br (+ 1.0 (* 0.85 ((- (* 28.0 t-on)) 'exp))))
              (b2     (* br br))
              (h1     (* (phi 'sin) 0.28))
              (h2     (* ((phi 'mul 2.0) 'sin) 0.40))
              (h3     (* ((phi 'mul 3.0) 'sin) (* 0.48 (+ 0.25 (* 0.75 br)))))
              (h4     (* ((phi 'mul 4.0) 'sin) (* 0.36 b2 att-br)))
              (h5     (* ((phi 'mul 5.0) 'sin) (* 0.25 b2 att-br)))
              (h6     (* ((phi 'mul 6.0) 'sin) (* 0.16 b2)))
              (h7     (* ((phi 'mul 7.0) 'sin) (* 0.09 b2)))
              (raw    (* (+ h1 h2 h3 h4 h5 h6 h7) br active)))
         (* (nn-tanh (* raw 1.15)) 0.85)))

      ;; 2: Fender Rhodes Electric Piano — fast-decaying bell tine + warm fundamental + tremolo
      ((= id 2)
       (let* ((body-d ((- (* 2.4 t-on)) 'exp))
              (tine-d ((- (* 18.0 t-on)) 'exp))
              (trem   (+ 0.90 (* 0.10 ((* %ns-2pi (* 4.2 t-on)) 'sin))))
              (fund   (* (phi 'sin) 0.72 body-d))
              (h2     (* ((phi 'mul 2.0) 'sin) (* 0.22 ((- (* 5.0 t-on)) 'exp))))
              (h3     (* ((phi 'mul 3.0) 'sin) (* 0.14 ((- (* 9.0 t-on)) 'exp))))
              (tine   (* ((phi 'mul 7.0) 'sin) (* 0.28 tine-d br)))
              (raw    (* (+ fund h2 h3 tine) br trem active)))
         (* (nn-tanh (* raw 1.10)) 0.88)))

      ;; 3: Acoustic Upright Bass — woody plucked finger attack + deep warm decaying body
      (else
       (let* ((d1     ((- (* 3.2 t-on)) 'exp))
              (d2     ((- (* 8.5 t-on)) 'exp))
              (d3     ((- (* 18.0 t-on)) 'exp))
              (thump  (* ((phi 'mul 0.5) 'sin) (* 0.25 ((- (* 45.0 t-on)) 'exp))))
              (h1     (* (phi 'sin) 0.82 d1))
              (h2     (* ((phi 'mul 2.0) 'sin) (* 0.36 d2)))
              (h3     (* ((phi 'mul 3.0) 'sin) (* 0.18 d3)))
              (h4     (* ((phi 'mul 4.0) 'sin) (* 0.09 ((- (* 30.0 t-on)) 'exp))))
              (raw    (* (+ h1 h2 h3 h4 thump) br active)))
         (* (nn-tanh (* raw 1.15)) 0.90))))))

;; ==================== Training Batch Sampler & Real WAV Extractor ====================

(define (%ns-rand-uniform lo hi)
  (+ lo (* (- hi lo) ((tensor-rand '(1)) 'item))))

(define (%ns-sample-note-controls L sr inst-id)
  "Sample one expressive training segment of length `L` with 1..3 notes, varied pitch/vibrato/breath."
  (let* ((dur-s    (/ (exact->inexact L) (exact->inexact sr)))
         ;; Instrument-appropriate pitch range (MIDI)
         (midi-lo  (cond ((= inst-id 3) 34) ((= inst-id 2) 48) ((= inst-id 0) 48) (else 55)))
         (midi-hi  (cond ((= inst-id 3) 56) ((= inst-id 2) 76) ((= inst-id 0) 74) (else 82)))
         (n-notes  (+ 1 (inexact->exact (floor (%ns-rand-uniform 0.0 2.99)))))
         (seg-dur  (/ dur-s (exact->inexact n-notes)))
         (notes    (let loop ((k 0) (acc '()))
                     (if (>= k n-notes)
                         (reverse acc)
                         (let* ((t0   (+ (* k seg-dur) (%ns-rand-uniform 0.0 (* 0.10 seg-dur))))
                                (nd   (* seg-dur (%ns-rand-uniform 0.72 0.96)))
                                (midi (+ midi-lo (inexact->exact (floor (%ns-rand-uniform 0.0 (exact->inexact (- midi-hi midi-lo)))))))
                                (vel  (%ns-rand-uniform 0.45 1.0)))
                           (loop (+ k 1) (cons (list t0 nd midi vel) acc))))))
         (vib-c    (if (or (= inst-id 0) (= inst-id 1)) (%ns-rand-uniform 4.0 18.0) 0.0)))
    (notes->synth-controls notes dur-s sr
                           'vibrato-hz (%ns-rand-uniform 4.5 6.2)
                           'vibrato-cents vib-c
                           'attack-sec (if (or (= inst-id 2) (= inst-id 3)) 0.005 (%ns-rand-uniform 0.015 0.055))
                           'release-sec (%ns-rand-uniform 0.025 0.070))))

(define (neural-synth-sample-batch batch-size seq-len sr . rest)
  "Sample a randomized multi-timbre training batch:
  `(list f0-batch breath-batch onset-batch inst-ids target-wav)`
  where `f0/breath/onset/target` have shape `[B, L]` and `inst-ids` is `[B]` int64.
Optional args: [n-instruments=4] [device='cpu]."
  (let* ((n-inst (if (>= (length rest) 1) (list-ref rest 0) 4))
         (dev    (if (>= (length rest) 2) (list-ref rest 1) 'cpu))
         (f0s    '())
         (brs    '())
         (ons    '())
         (ids    '())
         (tgts   '()))
    (let loop ((b 0))
      (when (< b batch-size)
        (let* ((inst (modulo (+ b (inexact->exact (floor (%ns-rand-uniform 0.0 (exact->inexact n-inst))))) n-inst))
               (ctrl (%ns-sample-note-controls seq-len sr inst))
               (f0   (list-ref ctrl 0))
               (br   (list-ref ctrl 1))
               (on   (list-ref ctrl 2))
               (tgt  ((neural-synth-target-instrument inst f0 br on sr) 'squeeze 0)))
          (set! f0s  (cons f0 f0s))
          (set! brs  (cons br brs))
          (set! ons  (cons on ons))
          (set! ids  (cons inst ids))
          (set! tgts (cons tgt tgts)))
        (loop (+ b 1))))
    (list ((tensor-stack (reverse f0s) 0) 'to dev)
          ((tensor-stack (reverse brs) 0) 'to dev)
          ((tensor-stack (reverse ons) 0) 'to dev)
          (tensor (reverse ids) 'dtype 'int64 'device dev)
          ((tensor-stack (reverse tgts) 0) 'to dev))))

(define (neural-synth-extract-from-wav wav-path . opts)
  "Extract `(list f0-hz breath onset-samples waveform sr)` from a monophonic instrument WAV file
using LiTorch's YIN pitch tracker and RMS envelope detector (`lib/audio.scm`), ready for training `NeuralSynth`!

Options:
  'target-sr   16000
  'fmin        55.0
  'fmax        1200.0
  'hop         256
  'win         1024
  'onset-ratio 1.8"
  (let* ((cfg     (%nn-parse-opts opts
                    '((target-sr   . 16000)
                      (fmin        . 55.0)
                      (fmax        . 1200.0)
                      (hop         . 256)
                      (win         . 1024)
                      (onset-ratio . 1.8))))
         (t-sr    (dict-ref cfg 'target-sr 16000))
         (fmin    (dict-ref cfg 'fmin 55.0))
         (fmax    (dict-ref cfg 'fmax 1200.0))
         (hop     (dict-ref cfg 'hop 256))
         (win     (dict-ref cfg 'win 1024))
         (loaded  (audio-load wav-path))
         (raw-sig (audio-to-mono (car loaded)))
         (orig-sr (cadr loaded))
         (sig     (audio-normalize
                    (if (= (inexact->exact (round orig-sr)) t-sr)
                        raw-sig
                        (audio-resample raw-sig orig-sr t-sr))
                    0.92))
         (L       (car (sig 'shape)))
         ;; Frame-rate YIN pitch contour & RMS breath contour
         (f0-fr   (audio-pitch-track sig t-sr win hop fmin fmax))
         (frames  (audio-frame sig win hop #t))
         (rms-fr  (sqrt (+ (tensor-mean (* frames frames) 1) 1e-8)))
         (rms-pk  (max 1e-5 ((rms-fr 'max) 'item)))
         (br-fr   (/ rms-fr rms-pk))
         ;; Upsample frame-rate f0 & breath to sample-rate [L] via 1D bilinear interpolation
         (f0-sr   ((nn-interpolate (((f0-fr 'unsqueeze 0) 'unsqueeze 0) 'unsqueeze 0)
                                   (list 1 L) 'bilinear #f)
                   'reshape (list L)))
         (br-sr   ((nn-interpolate (((br-fr 'unsqueeze 0) 'unsqueeze 0) 'unsqueeze 0)
                                   (list 1 L) 'bilinear #f)
                   'reshape (list L)))
         ;; Detect note onsets from breath rise or pitch jump (> 0.8 semitone)
         (br-list (br-sr '->list))
         (f0-list (f0-sr '->list))
         (on-vec  (make-vector L 0.0)))
    (let loop ((i 0) (bs br-list) (fs f0-list) (prev-b 0.0) (prev-f 0.0) (cnt 0))
      (when (and (< i L) (pair? bs) (pair? fs))
        (let* ((b      (car bs))
               (f      (car fs))
               (voiced (and (> b 0.04) (> f fmin)))
               (pitch-jump (and voiced (> prev-f fmin)
                                (> (abs (log (/ f prev-f))) 0.048)))
               (new-on (and voiced (or (<= prev-b 0.04) pitch-jump)))
               (ncnt   (cond ((not voiced) 0)
                             (new-on 0)
                             (else (+ cnt 1)))))
          (vector-set! on-vec i (if voiced (exact->inexact ncnt) 0.0))
          (loop (+ i 1) (cdr bs) (cdr fs) b f ncnt))))
    (list f0-sr br-sr (tensor (vector->list on-vec) 'dtype 'float32) sig t-sr)))

;; ==================== Training Helper ====================

(define (neural-synth-train! synth . opts)
  "Train `NeuralSynth` on multi-timbre expressive instrument audio using AdamW + CosineLR
and batched Multi-Scale STFT + Waveform L1 loss.

Options:
  'steps       200
  'batch-size  8
  'seq-len     4096
  'lr          2e-3
  'min-lr      2e-4
  'n-inst      4
  'fft-sizes   '(128 256 512 1024)
  'wave-weight 0.5
  'log-every   25
  'save-dir    #f

Returns final loss (float)."
  (let* ((cfg     (%nn-parse-opts opts
                    '((steps       . 200)
                      (batch-size  . 8)
                      (seq-len     . 4096)
                      (lr          . 2e-3)
                      (min-lr      . 2e-4)
                      (n-inst      . 4)
                      (fft-sizes   . (128 256 512 1024))
                      (wave-weight . 0.5)
                      (log-every   . 25)
                      (save-dir    . #f))))
         (steps   (dict-ref cfg 'steps 200))
         (bs      (dict-ref cfg 'batch-size 8))
         (seq-len (dict-ref cfg 'seq-len 4096))
         (lr      (dict-ref cfg 'lr 2e-3))
         (min-lr  (dict-ref cfg 'min-lr 2e-4))
         (n-inst  (dict-ref cfg 'n-inst 4))
         (ffts    (dict-ref cfg 'fft-sizes '(128 256 512 1024)))
         (wave-w  (dict-ref cfg 'wave-weight 0.5))
         (log-ev  (dict-ref cfg 'log-every 25))
         (sdir    (dict-ref cfg 'save-dir #f))
         (dev     (field synth 'device))
         (sr      (field synth 'sr))
         (opt     (optim-adamw (synth 'parameters) lr 0.9 0.99 1e-8 1e-4))
         (sched   (CosineLRScheduler lr min-lr (max 5 (quotient steps 10)) steps))
         (last-l  0.0))
    (synth 'train!)
    (let loop ((step 1))
      (when (<= step steps)
        (sched 'step! opt step)
        (optim-zero-grad! opt)
        (let* ((batch  (neural-synth-sample-batch bs seq-len sr n-inst dev))
               (f0     (list-ref batch 0))
               (br     (list-ref batch 1))
               (on     (list-ref batch 2))
               (ids    (list-ref batch 3))
               (target (list-ref batch 4))
               (tvecs  ((field synth 'timbre-bank) ids))
               (pred   (synth f0 br on tvecs))
               (loss   (neural-synth-loss pred target ffts wave-w)))
          (loss 'backward!)
          (clip-grad-norm! (synth 'parameters) 1.0)
          (optim-step! opt)
          (set! last-l (loss 'item))
          (when (or (= step 1) (= step steps) (= (modulo step log-ev) 0))
            (println (format "  [NeuralSynth] step ~a/~a | loss: ~a | lr: ~a"
                             step steps
                             (/ (round (* last-l 10000.0)) 10000.0)
                             (/ (round (* (optim-lr opt) 100000.0)) 100000.0)))))
        (loop (+ step 1))))
    (when sdir
      (synth 'save-weights! sdir)
      (println (format "  Saved NeuralSynth checkpoint -> ~a" sdir)))
    (synth 'eval!)
    last-l))
