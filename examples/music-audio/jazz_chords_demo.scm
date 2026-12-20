;; ============================================================================
;; examples/music-audio/jazz_chords_demo.scm — Jazz Chord Progression Predictive Model Demo
;; ============================================================================
;;
;; Trains a Causal Transformer (`JazzChordPredictor`) on Carey Bunks' 2,614-song
;; Jazz-Chord-Progressions-Corpus (230,308 bar-aligned chord tokens, 12-key
;; transposition augmentation -> 26,844 effective training progressions).
;;
;; Evaluates held-out validation perplexity & top-1/top-5 next-chord accuracy,
;; inspects harmonic predictions after classic jazz progressions, generates brand-new
;; 16-bar jazz standards, and optionally synthesizes a generated tune via `jazz_composer`
;; + `audio-play`!
;;
;; Usage:
;;   ./litorch examples/music-audio/jazz_chords_demo.scm
;;   ./litorch examples/music-audio/jazz_chords_demo.scm --steps 400 --mode absolute --save checkpoints/jazz_chords
;;   ./litorch examples/music-audio/jazz_chords_demo.scm --mode relative --steps 300   ; key-invariant (Roman numeral) mode
;;   ./litorch examples/music-audio/jazz_chords_demo.scm --load checkpoints/jazz_chords --temp 0.85

(import "jazz_chords")

(define (arg-flag? flag) (and (member flag *args*) #t))
(define (arg-value flag default)
  (let loop ((xs *args*))
    (cond ((or (null? xs) (null? (cdr xs))) default)
          ((string=? (car xs) flag) (cadr xs))
          (else (loop (cdr xs))))))

(define *data-dir* (arg-value "--data-dir" "data/jazz_chords"))
(define *mode*     (if (string=? (arg-value "--mode" "absolute") "relative") 'relative 'absolute))
(define *steps*    (or (string->number (arg-value "--steps" "250")) 250))
(define *batch*    (or (string->number (arg-value "--batch" "32")) 32))
(define *seq-len*  (or (string->number (arg-value "--seq-len" "96")) 96))
(define *temp*     (or (string->number (arg-value "--temp" "0.85")) 0.85))
(define *load-dir* (arg-value "--load" #f))
(define *save-dir* (arg-value "--save" "checkpoints/jazz_chords"))
(define *dev*      (torch-default-device))

(println "=========================================================================")
(println "  LiTorch Jazz Chord Progression Predictor (2,614 Real Book Standards)")
(println "=========================================================================")

(define ds (JazzChordsDataset *data-dir* 'mode *mode* 'device *dev*))
(ds 'summary)

;; Quick corpus inspection
(let ((parker (ds 'find-composer "Charlie Parker"))
      (jones  (ds 'find-songs "Have You Met Miss Jones")))
  (println (format "\nCorpus lookup: ~a Charlie Parker tunes found." (length parker)))
  (when (pair? jones)
    (let* ((m    (car jones))
           (toks (ds 'get-song-tokens m)))
      (println (format "Sample song: ~a by ~a (key=~a, ~a bars, split=~a)"
                       (list-ref m 1) (list-ref m 2) (list-ref m 3) (list-ref m 7) (list-ref m 8)))
      (println (ds 'format-bars toks 4)))))

;; Build Causal Transformer predictive model
(define model
  (JazzChordPredictor (field ds 'vocab-size)
    'block-size 128
    'n-layer    4
    'n-head     6
    'n-embd     192
    'dropout    0.1
    'norm       'rmsnorm
    'mlp        'swiglu
    'device     *dev*))

(println (format "\nJazzChordPredictor: ~a parameters on ~a" (model 'num-parameters) *dev*))

(if *load-dir*
    (begin
      (model 'load-weights! *load-dir*)
      (model 'eval!)
      (println (format "Loaded weights from ~a" *load-dir*)))
    (begin
      (println (format "Training for ~a steps (batch=~a, seq=~a, 12-key aug=~a)..."
                       *steps* *batch* *seq-len* (eq? *mode* 'absolute)))
      (jazz-chords-train! model ds
                          'steps         *steps*
                          'batch-size    *batch*
                          'seq-len       *seq-len*
                          'lr            3e-3
                          'min-lr        3e-4
                          'augment-keys? (eq? *mode* 'absolute)
                          'log-every     (max 1 (quotient *steps* 5))
                          'save-dir      *save-dir*)))

;; Held-out validation evaluation
(let ((ev (model 'evaluate ds 'val 'batches 20 'batch-size 16 'seq-len *seq-len*)))
  (println (format "\nValidation metrics -> loss: ~a | perplexity: ~a | top-1 acc: ~a% | top-5 acc: ~a%"
                   (/ (round (* (list-ref ev 0) 10000.0)) 10000.0)
                   (/ (round (* (list-ref ev 1) 100.0)) 100.0)
                   (/ (round (* (list-ref ev 2) 1000.0)) 10.0)
                   (/ (round (* (list-ref ev 3) 1000.0)) 10.0))))

;; Inspect next-chord predictions on classic jazz ii-V setups
(println "\nNext-chord predictions after: | Dm7 | G7 |")
(for-each
  (lambda (pair-p)
    (println (format "  ~a : ~a%" (car pair-p) (/ (round (* (cadr pair-p) 1000.0)) 10.0))))
  (model 'predict-next ds '("<BOS>" "<TS_4_4>" "<BAR>" "Dm7" "<BAR>" "G7" "<BAR>") 6))

(println "\nNext-chord predictions after: | Fmaj7 | Em7b5 A7alt | Dm7 |")
(for-each
  (lambda (pair-p)
    (println (format "  ~a : ~a%" (car pair-p) (/ (round (* (cadr pair-p) 1000.0)) 10.0))))
  (model 'predict-next ds '("<BOS>" "<TS_4_4>" "<BAR>" "Fmaj7" "<BAR>" "Em7b5" "A7alt" "<BAR>" "Dm7" "<BAR>") 6))

;; Generate two brand-new 16-bar jazz chord progressions!
(println (format "\nGenerated 16-bar Jazz Standard #1 (starting from | Bbmaj7 | G7 |, temp=~a):" *temp*))
(define gen1 (model 'generate-progression ds
                    '("<BOS>" "<TS_4_4>" "<BAR>" "Bbmaj7" "<BAR>" "G7" "<BAR>")
                    'max-bars 16 'max-tokens 72 'temperature *temp* 'topk 10))
(println (ds 'format-bars gen1 4))

(println (format "\nGenerated 16-bar Jazz Standard #2 (starting from | Cm7 | F7 |, temp=~a):" *temp*))
(define gen2 (model 'generate-progression ds
                    '("<BOS>" "<TS_4_4>" "<BAR>" "Cm7" "<BAR>" "F7" "<BAR>")
                    'max-bars 16 'max-tokens 72 'temperature *temp* 'topk 10))
(println (ds 'format-bars gen2 4))

;; Show direct chart conversion ready for `lib/jazz_composer.scm`!
(let ((chart (ds 'tokens->chart gen1 4)))
  (println (format "\nConverted generated progression #1 -> ~a beat-annotated chord spans (ready for `jazz-compose`!)."
                   (length chart))))
