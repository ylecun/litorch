;; tests/test_neural_synth.scm — Tests for Causal À Trous ConvNet Neural Synthesizer

(println "=== Running test_neural_synth.scm ===")
(import "neural_synth")

(define dev (torch-default-device))

;; 1. Conv1d dilation & CausalAtrousConv1d strict causality check
(let* ((conv (CausalAtrousConv1d 4 4 3 'dilation 4 'causal? #t 'device 'cpu))
       (x1   (tensor-randn '(1 4 32)))
       ;; Perturb only future samples t >= 16
       (mask (tensor-cat (list (tensor-zeros '(1 4 16)) (tensor-ones '(1 4 16))) 2))
       (x2   (+ x1 (* mask 5.0)))
       (y1   (conv x1))
       (y2   (conv x2))
       (past-diff ((((- (y1 'narrow 2 0 16) (y2 'narrow 2 0 16)) 'abs) 'max) 'item))
       (fut-diff  ((((- (y1 'narrow 2 16 16) (y2 'narrow 2 16 16)) 'abs) 'max) 'item)))
  (assert-equal (y1 'shape) '(1 4 32) "CausalAtrousConv1d preserves length")
  (assert (< past-diff 1e-6) "CausalAtrousConv1d has ZERO future leakage into t < 16")
  (assert (> fut-diff 1e-3) "CausalAtrousConv1d responds to perturbations at t >= 16"))

;; 2. Feature encoding dimensions (pitch/phase sin-cos + breath + power-of-2 onset PE + timbre)
(let* ((sr   16000)
       (L    512)
       (f0   (tensor-full (list 2 L) 220.0))
       (br   (tensor-full (list 2 L) 0.8))
       (on   ((tensor-arange 0 L 1 'dtype 'float32) 'unsqueeze 0))
       (on2  (tensor-cat (list on on) 0))
       (timb (tensor-randn '(2 8)))
       (enc  (neural-synth-encode-features f0 br on2 timb sr
               'n-harmonics 4 'onset-min-pow 4 'n-onset-bands 12 'return-phase? #t))
       (feat (car enc))
       (phi  (cadr enc)))
  (assert-equal (feat 'shape) (list 2 (neural-synth-input-dim 4 1 12 8) L)
                "Encoded feature tensor shape matches 2*H + 2 + expr + 2*bands + timbre")
  (assert-equal (phi 'shape) '(2 1) "Returned final phase shape [B, 1]")
  ;; Verify power-of-two onset PE channel is bounded in [-1, 1]
  (assert (<= ((((feat 'narrow 1 11 24) 'abs) 'max) 'item) 1.0001)
          "Onset positional encodings bounded in [-1, 1]"))

;; 3. Full NeuralSynth causality, receptive field, and autograd training convergence
(let* ((synth (NeuralSynth 'sr 16000
                           'timbre-dim 8
                           'n-timbres 4
                           'n-harmonics 4
                           'onset-min-pow 4
                           'n-onset-bands 10
                           'hidden-ch 24
                           'skip-ch 24
                           'kernel-size 3
                           'dilations '(1 2 4 8 16 32 64 128)
                           'causal? #t
                           'device dev)))
  ;; RF = 1 + 2*(1+2+4+8+16+32+64+128) = 1 + 2*255 = 511
  (assert-equal (synth 'receptive-field) 511 "Exact receptive field for dilations 1..128")

  ;; Strict end-to-end causality check on full NeuralSynth
  (no-grad
    (let* ((L   128)
           (f0  (tensor-full (list 1 L) 330.0 'device dev))
           (br1 (tensor-full (list 1 L) 0.7 'device dev))
           (br2 (tensor-cat (list (tensor-full '(1 64) 0.7 'device dev)
                                  (tensor-full '(1 64) 0.1 'device dev)) 1))
           (on  ((tensor-arange 0 L 1 'dtype 'float32 'device dev) 'unsqueeze 0))
           (y1  (synth f0 br1 on 0))
           (y2  (synth f0 br2 on 0))
           (leak ((((- (y1 'narrow 1 0 64) (y2 'narrow 1 0 64)) 'abs) 'max) 'item)))
      (assert (< leak 1e-5) "Full NeuralSynth is strictly causal (zero leakage from future breath)")))

  ;; Training convergence on multi-timbre targets
  (let* ((b0    (neural-synth-sample-batch 4 1024 16000 4 dev))
         (t0    ((field synth 'timbre-bank) (list-ref b0 3)))
         (l0    ((neural-synth-loss (synth (list-ref b0 0) (list-ref b0 1) (list-ref b0 2) t0)
                                    (list-ref b0 4)) 'item))
         (l-end (neural-synth-train! synth 'steps 20 'batch-size 4 'seq-len 1024
                                     'lr 3e-3 'log-every 10)))
    (assert (< l-end l0) "NeuralSynth training loss decreases cleanly"))

  ;; Streaming chunked synthesis & real-time NeuralSynthStreamer
  (let* ((notes (list '(0.0 0.18 60 0.9) '(0.20 0.22 67 0.85)))
         (wav   (synth 'synthesize-notes notes 0.5 0 1024))
         (st    (NeuralSynthStreamer synth 1)))
    (assert-equal (wav 'shape) '(8000) "synthesize-notes renders exact duration at 16 kHz")
    (assert (> (audio-rms wav) 0.01) "synthesize-notes produces non-silent waveform")
    (st 'note-on! 'A4 100)
    (let ((blk1 (st 'render 256))
          (blk2 (st 'render 256)))
      (assert-equal (blk1 'shape) '(256) "Streamer block 1 shape")
      (assert-equal (blk2 'shape) '(256) "Streamer block 2 shape")
      (assert (> (audio-rms blk2) 0.005) "Streamer produces audible block"))

    ;; Real WAV control extraction round-trip
    (let* ((tmp-wav "/tmp/litorch_ns_extract_test.wav"))
      (audio-save! (audio-normalize wav 0.9) 16000 tmp-wav)
      (let ((ext (neural-synth-extract-from-wav tmp-wav 'target-sr 16000)))
        (assert-equal (car ((list-ref ext 0) 'shape)) 8000 "Extracted f0 length matches WAV")
        (assert-equal (car ((list-ref ext 1) 'shape)) 8000 "Extracted breath length matches WAV")
        (assert-equal (car ((list-ref ext 2) 'shape)) 8000 "Extracted onset PE length matches WAV")))))

(println "=== ALL test_neural_synth.scm PASSED! ===")
