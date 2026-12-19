;; ============================================================================
;; examples/jazz_composer/jazz_composer_demo.scm — End-to-End Bebop/Hardbop Composer + Neural Synth
;; ============================================================================
;;
;; Combines both LiTorch music ML systems into a full AI Jazz Quartet:
;;   1. `JazzPianoRollPredictor` (`lib/jazz_composer.scm`):
;;      Causal Transformer trained on piano-roll representations of bebop & hardbop
;;      standards (plus any `.jazzroll.scm` files extracted from real audio via
;;      Meta Demucs + CQT/YIN or MIDI using `scripts/extract_jazz_pianoroll.py`).
;;   2. `NeuralSynth` (`lib/neural_synth.scm`):
;;      Causal À Trous ConvNet synthesizer driven by pitch/phase sin-cos waves,
;;      timbre embeddings, breath/expression curves, and power-of-two onset PE.
;;
;; The composed 3-track piano roll (Solo Horn + Rhodes Comping + Walking Bass) is
;; rendered directly through `NeuralSynth` with swing feel and subtle ride cymbal!
;;
;; Usage:
;;   ./litorch examples/jazz_composer/jazz_composer_demo.scm
;;   ./litorch examples/jazz_composer/jazz_composer_demo.scm --standard "Giant Steps" --solo-inst trumpet --play
;;   ./litorch examples/jazz_composer/jazz_composer_demo.scm --data-dir data/jazz --jazz-steps 200 --synth-steps 150
;;   ./litorch examples/jazz_composer/jazz_composer_demo.scm --load-jazz ckpt/jazz --load-synth ckpt/ns --play

(import "neural_synth")
(import "jazz_composer")

(define (arg-flag? flag) (and (member flag *args*) #t))
(define (arg-value flag default)
  (let loop ((xs *args*))
    (cond ((or (null? xs) (null? (cdr xs))) default)
          ((string=? (car xs) flag) (cadr xs))
          (else (loop (cdr xs))))))

(define *standard*    (arg-value "--standard" "Confirmation"))
(define *data-dir*    (arg-value "--data-dir" "data/jazz"))
(define *jazz-steps*  (or (string->number (arg-value "--jazz-steps" "120")) 120))
(define *synth-steps* (or (string->number (arg-value "--synth-steps" "100")) 100))
(define *temp*        (or (string->number (arg-value "--temp" "0.95")) 0.95))
(define *sr*          (or (string->number (arg-value "--sr" "16000")) 16000))
(define *solo-inst*   (arg-value "--solo-inst" "sax"))
(define *load-jazz*   (arg-value "--load-jazz" #f))
(define *load-synth*  (arg-value "--load-synth" #f))
(define *save-jazz*   (arg-value "--save-jazz" "checkpoints/jazz_composer"))
(define *save-synth*  (arg-value "--save-synth" "checkpoints/neural_synth"))
(define *out-wav*     (arg-value "--out" "jazz_neural_quartet.wav"))
(define *out-roll*    (arg-value "--out-roll" "jazz_composed.jazzroll.scm"))
(define *play?*       (arg-flag? "--play"))
(define *dev*         (torch-default-device))

(println "=========================================================================")
(println "  LiTorch AI Jazz Quartet — Bebop Piano-Roll Composer -> Neural Synth")
(println "=========================================================================")
(println (format "  Device: ~a | Standard: ~a | Solo: ~a | SR: ~a Hz"
                 *dev* *standard* *solo-inst* *sr*))

;; ==================== 1. Jazz Piano-Roll Predictor ====================

(define jazz-model
  (JazzPianoRollPredictor
    'embed-dim 192
    'n-head    6
    'n-layer   4
    'max-seq   256
    'dropout   0.1
    'device    *dev*))

(println (format "\n[1/4] JazzPianoRollPredictor (~a params)" (jazz-model 'num-parameters)))

(if *load-jazz*
    (begin
      (jazz-model 'load-weights! *load-jazz*)
      (jazz-model 'eval!)
      (println (format "  Loaded pretrained jazz weights from ~a" *load-jazz*)))
    (begin
      (println "  Building bebop & hardbop piano-roll corpus...")
      (let ((corpus (jazz-build-training-corpus
                      'data-dir           (if (directory? *data-dir*) *data-dir* #f)
                      'standards-per-tune 3
                      'steps-per-beat     4
                      'device             *dev*)))
        (println (format "  Corpus size: ~a pieces across ~a standards (+ extracted files)"
                         (length corpus) (length *jazz-standards*)))
        (jazz-train! jazz-model corpus
                     'steps      *jazz-steps*
                     'batch-size 8
                     'seq-len    128
                     'lr         2e-3
                     'min-lr     2e-4
                     'log-every  (max 1 (quotient *jazz-steps* 6))
                     'save-dir   *save-jazz*))))

;; ==================== 2. Compose New Bebop/Hardbop Chorus ====================

(println (format "\n[2/4] Autoregressively composing over \"~a\" changes (temp=~a)..." *standard* *temp*))

(define std-info (jazz-find-standard *standard*))
(define composed
  (jazz-compose jazz-model (list-ref std-info 2)
                'title       (string-append (list-ref std-info 0) " (LiTorch AI Chorus)")
                'bpm         (list-ref std-info 1)
                'temperature *temp*))

(jazz-print-pianoroll composed 64)
(jazz-save-piece! composed *out-roll*)
(println (format "  Saved composed piano roll -> ~a" *out-roll*))

;; ==================== 3. Causal À Trous Neural Synthesizer ====================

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

(println (format "\n[3/4] NeuralSynth (~a params, RF=~a samples / ~a ms)"
                 (synth 'num-parameters)
                 (synth 'receptive-field)
                 (/ (round (* (synth 'receptive-field-ms) 10.0)) 10.0)))

(if *load-synth*
    (begin
      (synth 'load-weights! *load-synth*)
      (synth 'eval!)
      (println (format "  Loaded pretrained NeuralSynth weights from ~a" *load-synth*)))
    (neural-synth-train! synth
                         'steps      *synth-steps*
                         'batch-size 8
                         'seq-len    4096
                         'lr         2.5e-3
                         'min-lr     2.5e-4
                         'n-inst     4
                         'log-every  (max 1 (quotient *synth-steps* 5))
                         'save-dir   *save-synth*))

;; ==================== 4. Render Jazz Composition through NeuralSynth ====================

(define solo-id (if (string=? *solo-inst* "trumpet") 1 0))

(println (format "\n[4/4] Rendering composed piano roll through NeuralSynth (~a + Rhodes + Upright Bass)..."
                 (vector-ref *neural-synth-instrument-names* solo-id)))

(define quartet-wav
  (jazz-render-with-neural-synth composed synth
                                 'solo-timbre solo-id
                                 'comp-timbre 2
                                 'bass-timbre 3
                                 'swing       0.62
                                 'drums?      #t
                                 'reverb?     #t
                                 'chunk-size  8192))

(audio-save! quartet-wav *sr* *out-wav*)
(println (format "  Saved AI Jazz Quartet audio -> ~a (~a s @ ~a Hz, RMS=~a)"
                 *out-wav*
                 (/ (round (* (/ (exact->inexact (car (quartet-wav 'shape))) *sr*) 10.0)) 10.0)
                 *sr*
                 (/ (round (* (audio-rms quartet-wav) 10000.0)) 10000.0)))

(when *play?*
  (println "  Playing via PipeWire/ALSA...")
  (audio-play quartet-wav *sr*))
