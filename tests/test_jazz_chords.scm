;; tests/test_jazz_chords.scm — Tests for Jazz-Chord-Progressions-Corpus Dataset & Predictor

(println "=== Running test_jazz_chords.scm ===")
(import "jazz_chords")
(import "jazz_composer")

(define dev (torch-default-device))

;; 1. Load dataset in absolute mode & verify splits, vocab, and metadata
(define ds (JazzChordsDataset "data/jazz_chords" 'mode 'absolute 'device dev))
(assert-equal (field ds 'vocab-size) 140 "Vocab size = 140")
(assert (> ((field ds 'train-offsets) 'size 0) 2000) "Train split has >2000 jazz standards")
(assert (> ((field ds 'val-offsets) 'size 0) 150)    "Val split has >150 jazz standards")
(assert (> ((field ds 'test-offsets) 'size 0) 150)   "Test split has >150 jazz standards")
(assert-equal ((field ds 'chord-chroma) 'shape) '(140 12) "Chord chroma table shape [140, 12]")
(assert-equal ((field ds 'transpose-table) 'shape) '(12 140) "Transpose table shape [12, 140]")

;; 2. Verify encode/decode & exact 12-semitone transposition equivariance on XPU/CPU
(let* ((prompt '("<BOS>" "<TS_4_4>" "<BAR>" "Dm7" "<BAR>" "G7" "<BAR>" "Cmaj7"))
       (ids    (ds 'encode prompt))
       (t-ids  (tensor ids 'dtype 'int64 'device dev))
       ;; Transpose +5 semitones: Dm7 -> Gm7, G7 -> C7, Cmaj7 -> Fmaj7
       (tr5    (((ds 'transpose-tokens t-ids 5) 'to 'cpu) '->list))
       (dec5   (ds 'decode tr5))
       ;; Transpose +12 semitones = identity
       (tr12   (((ds 'transpose-tokens t-ids 12) 'to 'cpu) '->list)))
  (assert-equal dec5 '("<BOS>" "<TS_4_4>" "<BAR>" "Gm7" "<BAR>" "C7" "<BAR>" "Fmaj7")
                "Transposing Dm7-G7-Cmaj7 up +5 semitones yields Gm7-C7-Fmaj7")
  (assert-equal tr12 ids "Transposing by 12 semitones is exact identity"))

;; 3. Song search, chart retrieval, and compatibility with `lib/jazz_composer.scm`
(let ((jones (ds 'find-songs "Have You Met Miss Jones"))
      (miles (ds 'find-composer "Miles Davis"))
      (chart-info (ds 'get-song-chart "Giant Steps")))
  (assert (pair? jones) "Found 'Have You Met Miss Jones' in corpus")
  (assert (pair? miles) "Found Miles Davis compositions in corpus")
  (assert (pair? chart-info) "Retrieved beat-annotated chord chart for Giant Steps")
  ;; Feed retrieved real corpus chart directly into `jazz-generate-standard-piece`!
  (let ((piece (jazz-generate-standard-piece (list (car chart-info) 180.0 (caddr chart-info)))))
    (assert (> (length (jazz-piece-track piece 'solo)) 10) "Corpus chart renders cleanly into jazz_composer")))

;; 4. Verify relative (key-normalized) dataset mode loads cleanly
(let ((ds-rel (JazzChordsDataset "data/jazz_chords" 'mode 'relative 'device 'cpu)))
  (let ((b (ds-rel 'sample-batch 'train 4 32 'augment-keys? #f)))
    (assert-equal ((car b) 'shape) '(4 32) "Relative-mode batch shape [4, 32]")))

;; 5. Train JazzChordPredictor on XPU and verify loss/perplexity improvement & generation
(let* ((model (JazzChordPredictor (field ds 'vocab-size)
                'block-size 96 'n-layer 2 'n-head 4 'n-embd 96 'dropout 0.05 'device dev))
       (ev0   (model 'evaluate ds 'val 'batches 5 'batch-size 8 'seq-len 64))
       (_     (jazz-chords-train! model ds 'steps 40 'batch-size 16 'seq-len 64
                                  'lr 4e-3 'augment-keys? #t 'log-every 20))
       (ev1   (model 'evaluate ds 'val 'batches 5 'batch-size 8 'seq-len 64))
       (preds (model 'predict-next ds '("<BOS>" "<TS_4_4>" "<BAR>" "Dm7" "<BAR>" "G7" "<BAR>") 5))
       (gen   (model 'generate-progression ds '("<BOS>" "<TS_4_4>" "<BAR>" "Dm7" "<BAR>")
                     'max-bars 8 'max-tokens 40 'temperature 0.9 'topk 10))
       (chart (ds 'tokens->chart gen 4)))
  (println (format "  Val loss: ~a -> ~a | PPL: ~a -> ~a | Top-5 acc: ~a%"
                   (/ (round (* (car ev0) 1000.0)) 1000.0)
                   (/ (round (* (car ev1) 1000.0)) 1000.0)
                   (/ (round (* (cadr ev0) 10.0)) 10.0)
                   (/ (round (* (cadr ev1) 10.0)) 10.0)
                   (/ (round (* (cadddr ev1) 1000.0)) 10.0)))
  (assert (< (car ev1) (car ev0)) "Validation loss drops cleanly during training")
  (assert-equal (length preds) 5 "predict-next returns top-5 chord candidates")
  (assert (> (length gen) 6) "generate-progression generates new chord tokens")
  (assert (pair? chart) "tokens->chart converts generated progression into beat-annotated chart"))

(println "=== ALL test_jazz_chords.scm PASSED! ===")
