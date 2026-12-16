;; tests/test_jazz_composer.scm — Tests for Bebop/Hardbop Jazz Composition System & NeuralSynth Bridge

(println "=== Running test_jazz_composer.scm ===")
(import "neural_synth")
(import "jazz_composer")

(define dev (torch-default-device))

;; 1. Jazz chord parsing, transposition, and feature encoding
(let ((dm7   (jazz-parse-chord "Dm7"))
      (g7    (jazz-parse-chord "G7"))
      (f#h   (jazz-parse-chord "F#m7b5"))
      (tr-g7 (jazz-transpose-chord "G7" 5)))
  (assert-equal (car dm7) 2 "Dm7 root = D (2)")
  (assert-equal (cadr dm7) 'm7 "Dm7 quality = m7")
  (assert-equal (car g7) 7 "G7 root = G (7)")
  (assert-equal (cadr g7) 'dom7 "G7 quality = dom7")
  (assert-equal (car f#h) 6 "F#m7b5 root = F# (6)")
  (assert-equal (cadr f#h) 'm7b5 "F#m7b5 quality = m7b5")
  (assert (string=? tr-g7 "C7") "G7 transposed +5 semitones = C7")
  (assert-equal (length (jazz-chord-feature-list "Bbmaj7")) *jazz-chord-dim* "Chord feature dim = 30")
  (assert-equal (length (jazz-meter-feature-list 6 4)) *jazz-meter-dim* "Meter feature dim = 8"))

;; 2. Built-in standards corpus generation, `.jazzroll.scm` save/load, and dense tensor round-trip
(let* ((std   (jazz-find-standard "Confirmation"))
       (piece (jazz-generate-standard-piece std 'transpose 0 'choruses 1 'steps-per-beat 4))
       (tmp   "/tmp/litorch_jazz_test.jazzroll.scm"))
  (assert (> (length (jazz-piece-track piece 'solo)) 20) "Standard generates rich bebop solo")
  (assert (> (length (jazz-piece-track piece 'comp)) 20) "Standard generates piano comping")
  (assert (> (length (jazz-piece-track piece 'bass)) 20) "Standard generates walking bass")

  ;; Save & reload S-expression `.jazzroll.scm`
  (jazz-save-piece! piece tmp)
  (let* ((loaded (jazz-load-piece tmp))
         (ts     (jazz-piece->tensors loaded 'cpu))
         (roll   (car ts))
         (cond-t (cadr ts))
         (dec-s  (jazz-roll-tensor->notes roll 0))
         (dec-c  (jazz-roll-tensor->notes roll 1))
         (dec-b  (jazz-roll-tensor->notes roll 2)))
    (assert (string=? (jazz-piece-field loaded 'title) "Confirmation") "Title preserved on reload")
    (assert-equal (roll 'size 1) *jazz-roll-dim* "Piano roll dim = 360")
    (assert-equal (cond-t 'size 1) (+ *jazz-chord-dim* *jazz-meter-dim*) "Cond dim = 38")
    (assert (> (length dec-s) 15) "Solo notes survive dense tensor round-trip")
    (assert (> (length dec-c) 15) "Comp notes survive dense tensor round-trip")
    (assert (> (length dec-b) 15) "Bass notes survive dense tensor round-trip")))

;; 3. JazzPianoRollPredictor training & autoregressive composition
(let* ((corpus (jazz-build-training-corpus 'standards-per-tune 2 'steps-per-beat 4 'device dev))
       (model  (JazzPianoRollPredictor 'embed-dim 128 'n-head 4 'n-layer 2 'max-seq 128 'device dev)))
  (assert-equal (length corpus) (* 2 (length *jazz-standards*)) "Corpus contains all transposed standards")

  (let* ((item  (car corpus))
         (r0    ((car item) 'narrow 0 0 64))
         (c0    ((cadr item) 'narrow 0 0 64))
         (l-pre ((model 'loss (r0 'unsqueeze 0) (c0 'unsqueeze 0) (r0 'unsqueeze 0)) 'item))
         (l-end (jazz-train! model corpus 'steps 40 'batch-size 8 'seq-len 64 'lr 3e-3 'log-every 20)))
    (assert (< l-end l-pre) "JazzPianoRollPredictor training loss decreases cleanly"))

  ;; Autoregressively compose a short 4-bar ii-V-I-VI bebop chorus
  (let* ((chart    '((4 . "Dm7") (4 . "G7") (4 . "Cmaj7") (4 . "A7")))
         (composed (jazz-compose model chart 'title "Test ii-V-I" 'bpm 160.0 'temperature 0.95)))
    (jazz-print-pianoroll composed)
    (assert (> (length (jazz-piece-track composed 'solo)) 4) "Composed piece has solo horn notes")
    (assert (> (length (jazz-piece-track composed 'comp)) 4) "Composed piece has piano comping notes")
    (assert (> (length (jazz-piece-track composed 'bass)) 4) "Composed piece has walking bass notes")

    ;; 4. End-to-end Bridge: render the composed jazz piece through NeuralSynth!
    (let* ((synth (NeuralSynth 'sr 16000 'hidden-ch 16 'skip-ch 16
                               'dilations '(1 2 4 8 16 32) 'device dev))
           (wav   (jazz-render-with-neural-synth composed synth
                                                 'solo-timbre 0 'comp-timbre 2 'bass-timbre 3
                                                 'drums? #t 'reverb? #f 'chunk-size 4096)))
      (assert (> (car (wav 'shape)) 16000) "NeuralSynth renders multi-second jazz quartet audio")
      (assert (> (audio-rms wav) 0.05) "Rendered jazz quartet audio has strong signal level"))))

(println "=== ALL test_jazz_composer.scm PASSED! ===")
