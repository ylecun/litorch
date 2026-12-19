;; ============================================================================
;; examples/neural_synth/neural_synth_demo.scm — Causal À Trous ConvNet Neural Synthesizer Demo
;; ============================================================================
;;
;; Trains a WaveNet / dilated-TCN Neural Synthesizer conditioned on:
;;   - Pitch & phase sine-cosine waves: sin(h*phi), cos(h*phi) + register sin/cos
;;   - Learnable & continuous timbre parameters (Sax, Muted Trumpet, Rhodes, Upright Bass)
;;   - Breath / volume / expression control e(t)
;;   - Power-of-two onset positional encoding: sin/cos(2*pi * t_onset / 2^k)
;;
;; Usage:
;;   ./litorch examples/neural_synth/neural_synth_demo.scm                          ; train + render demo WAVs
;;   ./litorch examples/neural_synth/neural_synth_demo.scm --steps 150 --play       ; train & play via PipeWire/ALSA
;;   ./litorch examples/neural_synth/neural_synth_demo.scm --load ckpt/ns --midi    ; play live from USB MIDI keyboard
;;   ./litorch examples/neural_synth/neural_synth_demo.scm --train-wav horn.wav     ; fine-tune on a real WAV recording

(import "neural_synth")

(define (arg-flag? flag) (and (member flag *args*) #t))
(define (arg-value flag default)
  (let loop ((xs *args*))
    (cond ((or (null? xs) (null? (cdr xs))) default)
          ((string=? (car xs) flag) (cadr xs))
          (else (loop (cdr xs))))))

(define *steps*     (or (string->number (arg-value "--steps" "120")) 120))
(define *batch*     (or (string->number (arg-value "--batch" "8")) 8))
(define *seq-len*   (or (string->number (arg-value "--seq-len" "4096")) 4096))
(define *sr*        (or (string->number (arg-value "--sr" "16000")) 16000))
(define *play?*     (arg-flag? "--play"))
(define *midi?*     (arg-flag? "--midi"))
(define *save-dir*  (arg-value "--save" "checkpoints/neural_synth"))
(define *load-dir*  (arg-value "--load" #f))
(define *train-wav* (arg-value "--train-wav" #f))
(define *out-wav*   (arg-value "--out" "neural_synth_showcase.wav"))
(define *dev*       (torch-default-device))

(println "======================================================================")
(println "  LiTorch Neural Synthesizer — Causal Convolutions à Trous (WaveNet)")
(println "======================================================================")
(println (format "  Device: ~a | Sample rate: ~a Hz" *dev* *sr*))

(define synth
  (NeuralSynth
    'sr            *sr*
    'timbre-dim    8
    'n-timbres     4
    'n-harmonics   4
    'expr-dim      1
    'onset-min-pow 4
    'n-onset-bands 12
    'hidden-ch     48
    'skip-ch       48
    'kernel-size   3
    'dilations     '(1 2 4 8 16 32 64 128 256 512)
    'causal?       #t
    'device        *dev*))

(println (format "  Receptive field: ~a samples (~a ms) | Parameters: ~a"
                 (synth 'receptive-field)
                 (/ (round (* (synth 'receptive-field-ms) 10.0)) 10.0)
                 (synth 'num-parameters)))

(cond
  (*load-dir*
   (synth 'load-weights! *load-dir*)
   (synth 'eval!)
   (println (format "  Loaded pretrained weights from ~a" *load-dir*)))

  (*train-wav*
   (println (format "\nExtracting pitch/breath/onset controls from ~a ..." *train-wav*))
   (let* ((ext   (neural-synth-extract-from-wav *train-wav* 'target-sr *sr*))
          (f0    (list-ref ext 0))
          (br    (list-ref ext 1))
          (on    (list-ref ext 2))
          (wav   (list-ref ext 3))
          (L     (car (wav 'shape)))
          (seg   (min *seq-len* L))
          (opt   (optim-adamw (synth 'parameters) 2e-3 0.9 0.99 1e-8 1e-4)))
     (println (format "  Extracted ~a samples (~a s). Training for ~a steps..."
                      L (/ (round (* (/ (exact->inexact L) *sr*) 100.0)) 100.0) *steps*))
     (synth 'train!)
     (let loop ((step 1))
       (when (<= step *steps*)
         (optim-zero-grad! opt)
         (let* ((max-off (max 1 (- L seg)))
                (off     (inexact->exact (floor (* max-off ((tensor-rand '(1)) 'item)))))
                (f0-c    ((f0  'narrow 0 off seg) 'unsqueeze 0))
                (br-c    ((br  'narrow 0 off seg) 'unsqueeze 0))
                (on-c    ((on  'narrow 0 off seg) 'unsqueeze 0))
                (tgt-c   (((wav 'narrow 0 off seg) 'unsqueeze 0) 'to *dev*))
                (pred    (synth f0-c br-c on-c 0))
                (loss    (neural-synth-loss pred tgt-c '(128 256 512 1024) 0.5)))
           (loss 'backward!)
           (clip-grad-norm! (synth 'parameters) 1.0)
           (optim-step! opt)
           (when (or (= step 1) (= step *steps*) (= (modulo step 20) 0))
             (println (format "  [WAV Train] step ~a/~a | loss: ~a"
                              step *steps* (/ (round (* (loss 'item) 10000.0)) 10000.0)))))
         (loop (+ step 1))))
     (synth 'eval!)
     (when *save-dir* (synth 'save-weights! *save-dir*))))

  (else
   (println (format "\nTraining multi-timbre NeuralSynth (4 instruments, ~a steps)..." *steps*))
   (neural-synth-train! synth
                        'steps      *steps*
                        'batch-size *batch*
                        'seq-len    *seq-len*
                        'lr         2.5e-3
                        'min-lr     2.5e-4
                        'n-inst     4
                        'log-every  (max 1 (quotient *steps* 6))
                        'save-dir   *save-dir*)))

;; ==================== Showcase Synthesis: Bebop ii-V-I Lick + Timbre Morph ====================

;; Classic bebop ii-V-I enclosure lick in Bb major (Dm7 -> G7 -> Cmaj7 transposed to concert C)
(define bebop-lick
  (list
    '(0.00 0.24 62 0.85)   ;; D4
    '(0.25 0.22 65 0.88)   ;; F4
    '(0.48 0.22 69 0.92)   ;; A4
    '(0.71 0.22 72 0.95)   ;; C5
    '(0.94 0.20 71 0.90)   ;; B4 (3rd of G7)
    '(1.15 0.20 70 0.86)   ;; Bb4 (chromatic passing)
    '(1.36 0.20 69 0.88)   ;; A4
    '(1.57 0.20 68 0.84)   ;; Ab4 (b9 of G7)
    '(1.78 0.22 67 0.90)   ;; G4
    '(2.01 0.20 65 0.86)   ;; F4
    '(2.22 0.65 64 0.92))) ;; E4 (3rd of Cmaj7, held with vibrato)

(define bass-lick
  (list
    '(0.00 0.48 38 0.90)   ;; D2
    '(0.50 0.48 41 0.86)   ;; F2
    '(1.00 0.48 43 0.92)   ;; G2
    '(1.50 0.48 47 0.88)   ;; B2
    '(2.00 0.85 48 0.95))) ;; C3

(if *midi?*
    (begin
      (println "\n[Live MIDI Mode] Patch your MIDI keyboard to 'LiTorch:NeuralSynth' in qpwgraph/aconnect.")
      (println "Press Ctrl-C to exit.")
      (let ((midi (MidiIn "LiTorch" "NeuralSynth"))
            (out  (AudioOut "default" *sr* 1 512 #t))
            (st   (NeuralSynthStreamer synth 0)))
        (let loop ()
          (for-each (lambda (ev) (st 'handle-midi! ev)) (midi 'poll))
          (out 'write! (st 'render 512))
          (loop))))
    (begin
      (println "\nRendering bebop ii-V-I showcase across learned timbres...")
      (let* ((wav-sax   (synth 'synthesize-notes bebop-lick 3.0 0 4096 5.4 14.0))
             (wav-trp   (synth 'synthesize-notes bebop-lick 3.0 1 4096 5.0 10.0))
             (wav-rh    (synth 'synthesize-notes bebop-lick 3.0 2 4096 0.0 0.0))
             (wav-bass  (synth 'synthesize-notes bass-lick  3.0 3 4096 0.0 0.0))
             ;; Continuous timbre morph: linearly interpolate Tenor Sax (0) -> Muted Trumpet (1)
             (ctrls     (notes->synth-controls bebop-lick 3.0 *sr*))
             (L         (car ((car ctrls) 'shape)))
             (t0        ((synth 'timbre-vec 0) 'reshape (list 1 8 1)))
             (t1        ((synth 'timbre-vec 1) 'reshape (list 1 8 1)))
             (alpha     ((tensor-linspace 0.0 1.0 L 'device *dev*) 'reshape (list 1 1 L)))
             (t-morph   (+ (* t0 (- 1.0 alpha)) (* t1 alpha)))
             (wav-morph (no-grad (((synth (list-ref ctrls 0) (list-ref ctrls 1) (list-ref ctrls 2) t-morph)
                                   'squeeze 0) 'to 'cpu)))
             (gap       (tensor-zeros (list (quotient *sr* 4))))
             ;; Combine: Sax + Bass duo -> Trumpet -> Rhodes -> Continuous Sax-to-Trumpet Morph
             (duo       (audio-normalize (+ (* wav-sax 0.65) (* wav-bass 0.55)) 0.90))
             (showcase  (audio-normalize
                          (tensor-cat (list duo gap wav-trp gap wav-rh gap wav-morph) 0)
                          0.92)))
        (audio-save! showcase *sr* *out-wav*)
        (println (format "  Saved showcase audio -> ~a (~a s, ~a Hz)"
                         *out-wav*
                         (/ (round (* (/ (exact->inexact (car (showcase 'shape))) *sr*) 10.0)) 10.0)
                         *sr*))
        (when *play?*
          (println "  Playing via PipeWire/ALSA...")
          (audio-play showcase *sr*)))))
