;; ============================================================================
;; lib/jazz_chords.scm — Jazz Chord Progressions Corpus Dataset & Predictor
;; ============================================================================
;;
;; LiTorch dataset loader and predictive modeling library for Carey Bunks'
;; Jazz-Chord-Progressions-Corpus (2,614 jazz standards, 230,308 bar-aligned tokens,
;; 140-token canonical jazz chord vocabulary, leak-free train/val/test splits).
;;
;; Generated via:
;;   python3 scripts/build_jazz_chords_dataset.py
;;
;; Provides:
;;   - `JazzChordsDataset`: fast LibTorch tensor + metadata loader with:
;;       * `absolute` (original keys) and `relative` (key-normalized to C) modes
;;       * O(1) 12-key transposition augmentation on CPU / XPU / CUDA
;;       * `encode` / `decode` / `format-bars` / `tokens->chart` (bridges to `jazz_composer`!)
;;       * song search by title / composer / split + chart extraction for all 2,614 tunes
;;   - `JazzChordPredictor`: RMSNorm + SwiGLU Causal Transformer (built on `GPT`) with:
;;       * `loss`, `evaluate` (NLL, perplexity, top-1 & top-5 chord accuracy)
;;       * `predict-next` (top-k next-chord probability distribution)
;;       * `generate-progression` (autoregressive jazz standard composer with bar/EOS stopping)
;;   - `jazz-chords-train!`: AdamW + CosineLR + 12-key transposition augmentation trainer
;;
;; Usage:
;;   (import "jazz_chords")

(import "nnlib")

;; ==================== String Helper Utilities ====================

(define (%jch-downcase s)
  (let* ((n (string-length s))
         (out '()))
    (let loop ((i 0))
      (if (>= i n)
          (apply string-append (reverse out))
          (let* ((ch (substring s i (+ i 1)))
                 (lo (cond ((string=? ch "A") "a") ((string=? ch "B") "b")
                           ((string=? ch "C") "c") ((string=? ch "D") "d")
                           ((string=? ch "E") "e") ((string=? ch "F") "f")
                           ((string=? ch "G") "g") ((string=? ch "H") "h")
                           ((string=? ch "I") "i") ((string=? ch "J") "j")
                           ((string=? ch "K") "k") ((string=? ch "L") "l")
                           ((string=? ch "M") "m") ((string=? ch "N") "n")
                           ((string=? ch "O") "o") ((string=? ch "P") "p")
                           ((string=? ch "Q") "q") ((string=? ch "R") "r")
                           ((string=? ch "S") "s") ((string=? ch "T") "t")
                           ((string=? ch "U") "u") ((string=? ch "V") "v")
                           ((string=? ch "W") "w") ((string=? ch "X") "x")
                           ((string=? ch "Y") "y") ((string=? ch "Z") "z")
                           (else ch))))
            (set! out (cons lo out))
            (loop (+ i 1)))))))

(define (%jch-contains-ci? haystack needle)
  (let* ((h  (%jch-downcase haystack))
         (nd (%jch-downcase needle))
         (nh (string-length h))
         (nn (string-length nd)))
    (cond ((= nn 0) #t)
          ((> nn nh) #f)
          (else
           (let loop ((i 0))
             (cond ((> (+ i nn) nh) #f)
                   ((string=? (substring h i (+ i nn)) nd) #t)
                   (else (loop (+ i 1)))))))))

(define (%jch-rand-int n)
  (inexact->exact (floor (* (exact->inexact n) ((tensor-rand '(1)) 'item)))))

(define (%jch-assoc-val alist key default)
  (let ((hit (assoc key alist)))
    (if hit (cadr hit) default)))

(define (%jch-list-tail xs k)
  (let loop ((cur xs) (n k))
    (if (or (<= n 0) (null? cur))
        cur
        (loop (cdr cur) (- n 1)))))

;; ==================== JazzChordsDataset ====================

(define-class JazzChordsDataset ()
  "LiTorch dataset interface for the 2,614-song Jazz-Chord-Progressions-Corpus.

Usage:
  (define ds (JazzChordsDataset))
  (define ds (JazzChordsDataset \"data/jazz_chords\" 'mode 'absolute 'device 'xpu))

Key methods:
  (ds 'summary)
  (ds 'sample-batch 'train 32 96 'augment-keys? #t)   ; -> (list x y) [B, T] int64
  (ds 'encode '(\"<BOS>\" \"<TS_4_4>\" \"<BAR>\" \"Dm7\" \"<BAR>\" \"G7\" \"<BAR>\" \"Cmaj7\"))
  (ds 'decode id-list)
  (ds 'format-bars id-list [bars-per-line=4])
  (ds 'tokens->chart id-list [beats-per-bar=4])       ; compatible with `lib/jazz_composer.scm`!
  (ds 'find-songs \"Giant Steps\")
  (ds 'find-composer \"Charlie Parker\")
  (ds 'get-song-tokens meta-entry)
  (ds 'get-song-chart \"Have You Met Miss Jones\")"
  (fields data-dir mode device
          vocab-size pad-id bos-id eos-id bar-id nc-id chord-offset num-qualities
          ts-4-4-id ts-3-4-id ts-other-id
          id->str str->id
          train-tokens val-tokens test-tokens
          train-offsets val-offsets test-offsets
          transpose-table chord-chroma
          songs-meta songs-charts)
  (constructor rest
    (let* ((dir  (if (and (pair? rest) (string? (car rest))) (car rest) "data/jazz_chords"))
           (opts (if (and (pair? rest) (string? (car rest))) (cdr rest) rest))
           (cfg  (%nn-parse-opts opts '((mode . absolute) (device . cpu))))
           (m    (dict-ref cfg 'mode 'absolute))
           (dev  (dict-ref cfg 'device 'cpu))
           (vraw (read-string (read-file (string-append dir "/vocab.scm"))))
           (vbody (if (and (pair? vraw) (eq? (car vraw) 'jazz-chords-vocab)) (cdr vraw) vraw))
           (vsz   (%jch-assoc-val vbody 'vocab-size 140))
           (tlist (cdr (assoc 'tokens vbody)))
           (i2s   (make-vector vsz "<UNK>"))
           (s2i   (make-dict))
           (suf   (if (eq? m 'relative) "_rel_tokens.pt" "_tokens.pt")))
      (for-each
        (lambda (entry)
          (let ((id  (car entry))
                (str (cadr entry)))
            (vector-set! i2s id str)
            (dict-set! s2i str id)))
        tlist)
      (setq data-dir        dir
            mode            m
            device          dev
            vocab-size      vsz
            pad-id          (%jch-assoc-val vbody 'pad-id 0)
            bos-id          (%jch-assoc-val vbody 'bos-id 1)
            eos-id          (%jch-assoc-val vbody 'eos-id 2)
            bar-id          (%jch-assoc-val vbody 'bar-id 3)
            nc-id           (%jch-assoc-val vbody 'nc-id 4)
            chord-offset    (%jch-assoc-val vbody 'chord-offset 5)
            num-qualities   (%jch-assoc-val vbody 'num-qualities 11)
            ts-4-4-id       (%jch-assoc-val vbody 'ts-4-4-id 137)
            ts-3-4-id       (%jch-assoc-val vbody 'ts-3-4-id 138)
            ts-other-id     (%jch-assoc-val vbody 'ts-other-id 139)
            id->str         i2s
            str->id         s2i
            train-tokens    ((tensor-load (string-append dir "/train" suf)) 'to dev)
            val-tokens      ((tensor-load (string-append dir "/val"   suf)) 'to dev)
            test-tokens     ((tensor-load (string-append dir "/test"  suf)) 'to dev)
            train-offsets   (tensor-load (string-append dir "/train_offsets.pt"))
            val-offsets     (tensor-load (string-append dir "/val_offsets.pt"))
            test-offsets    (tensor-load (string-append dir "/test_offsets.pt"))
            transpose-table ((tensor-load (string-append dir "/transpose_table.pt")) 'to dev)
            chord-chroma    ((tensor-load (string-append dir "/chord_chroma.pt")) 'to dev)
            songs-meta      (read-string (read-file (string-append dir "/songs_meta.scm")))
            songs-charts    #f))) ;; lazy-loaded on first chart request

  (method (to! dev)
    (setq device          dev
          train-tokens    (train-tokens 'to dev)
          val-tokens      (val-tokens 'to dev)
          test-tokens     (test-tokens 'to dev)
          transpose-table (transpose-table 'to dev)
          chord-chroma    (chord-chroma 'to dev))
    self)

  (method (split-tokens split)
    (cond ((eq? split 'train) train-tokens)
          ((eq? split 'val)   val-tokens)
          ((eq? split 'test)  test-tokens)
          (else (error "JazzChordsDataset: split must be 'train, 'val, or 'test"))))

  (method (split-offsets split)
    (cond ((eq? split 'train) train-offsets)
          ((eq? split 'val)   val-offsets)
          ((eq? split 'test)  test-offsets)
          (else (error "JazzChordsDataset: split must be 'train, 'val, or 'test"))))

  (method (summary)
    (println (format "JazzChordsDataset (~a, mode=~a, device=~a, vocab=~a):"
                     data-dir mode device vocab-size))
    (println (format "  train: ~a songs | ~a tokens" (train-offsets 'size 0) (train-tokens 'size 0)))
    (println (format "  val  : ~a songs | ~a tokens" (val-offsets 'size 0)   (val-tokens 'size 0)))
    (println (format "  test : ~a songs | ~a tokens" (test-offsets 'size 0)  (test-tokens 'size 0)))
    self)

  (method (token->str id)
    (if (and (>= id 0) (< id vocab-size))
        (vector-ref id->str id)
        "<UNK>"))

  (method (str->token s)
    "Encode a chord or control string (accepts both canonical names like \"Dm7\", \"Cmaj7\"
and aliases like \"FM7\", \"C#m7\", \"Fo7\", \"|\")."
    (let ((hit (dict-ref str->id s #f)))
      (if hit
          hit
          (cond
            ((string=? s "|") bar-id)
            ;; Normalize common enharmonic sharp spellings & M7/o7 aliases
            (else
             (let* ((len (string-length s))
                    (c0  (if (> len 0) (substring s 0 1) "C"))
                    (c1  (if (> len 1) (substring s 1 2) ""))
                    (has-acc (or (string=? c1 "#") (string=? c1 "b")))
                    (rstr (if has-acc (substring s 0 2) c0))
                    (qraw (if has-acc (substring s 2 len) (substring s 1 len)))
                    (pc   (cond ((or (string=? rstr "C")  (string=? rstr "B#")) 0)
                                ((or (string=? rstr "Db") (string=? rstr "C#")) 1)
                                ((string=? rstr "D")  2)
                                ((or (string=? rstr "Eb") (string=? rstr "D#")) 3)
                                ((or (string=? rstr "E")  (string=? rstr "Fb")) 4)
                                ((or (string=? rstr "F")  (string=? rstr "E#")) 5)
                                ((or (string=? rstr "Gb") (string=? rstr "F#")) 6)
                                ((string=? rstr "G")  7)
                                ((or (string=? rstr "Ab") (string=? rstr "G#")) 8)
                                ((string=? rstr "A")  9)
                                ((or (string=? rstr "Bb") (string=? rstr "A#")) 10)
                                ((or (string=? rstr "B")  (string=? rstr "Cb")) 11)
                                (else -1)))
                    (qid  (cond ((or (string=? qraw "") (string=? qraw "maj") (string=? qraw "6") (string=? qraw "69")) 0)
                                ((or (string=? qraw "maj7") (string=? qraw "M7") (string=? qraw "M9")) 1)
                                ((or (string=? qraw "m") (string=? qraw "m6")) 2)
                                ((or (string=? qraw "m7") (string=? qraw "m9") (string=? qraw "m11")) 3)
                                ((or (string=? qraw "mM7") (string=? qraw "mMaj7")) 4)
                                ((or (string=? qraw "7") (string=? qraw "9") (string=? qraw "13")) 5)
                                ((or (string=? qraw "7alt") (string=? qraw "7b9") (string=? qraw "7#9") (string=? qraw "7+")) 6)
                                ((or (string=? qraw "sus") (string=? qraw "7sus4") (string=? qraw "sus4")) 7)
                                ((or (string=? qraw "m7b5") (string=? qraw "h7")) 8)
                                ((or (string=? qraw "dim7") (string=? qraw "o7") (string=? qraw "o") (string=? qraw "dim")) 9)
                                ((or (string=? qraw "aug") (string=? qraw "+")) 10)
                                (else 5))))
               (if (>= pc 0)
                   (+ chord-offset (* pc num-qualities) qid)
                   nc-id)))))))

  (method (encode str-list)
    (map (lambda (s) (self 'str->token s)) str-list))

  (method (decode id-list)
    (map (lambda (id) (self 'token->str id)) id-list))

  (method (transpose-tokens ids-tensor semitones)
    "Instant O(1) transposition of any int64 token tensor by `semitones` (0..11) on `device`."
    (let* ((k   (modulo semitones 12))
           (row (transpose-table 'select 0 k))
           (sh  (ids-tensor 'shape))
           (fl  ((ids-tensor 'to device) 'reshape '(-1))))
      ((row 'index-select 0 fl) 'reshape sh)))

  (method (sample-batch split batch-size seq-len . opts)
    "Sample a randomized training/eval mini-batch `(list bx by)` of shape `[B, seq-len]` int64.
Options:
  'augment-keys? #t   ; randomly transpose each sequence across all 12 keys (ignored in 'relative mode)
  'device        dev  ; target device (defaults to dataset's device)"
    (let* ((cfg   (%nn-parse-opts opts (list (cons 'augment-keys? #t) (cons 'device device))))
           (aug?  (and (dict-ref cfg 'augment-keys? #t) (eq? mode 'absolute)))
           (dev   (dict-ref cfg 'device device))
           (toks  (self 'split-tokens split))
           (N     (toks 'size 0))
           (max-i (max 1 (- N seq-len 1)))
           (xs    '())
           (ys    '()))
      (let loop ((b 0))
        (when (< b batch-size)
          (let* ((i   (%jch-rand-int max-i))
                 (seg (toks 'narrow 0 i (+ seq-len 1)))
                 (tr  (if aug?
                          (self 'transpose-tokens seg (%jch-rand-int 12))
                          seg)))
            (set! xs (cons (tr 'narrow 0 0 seq-len) xs))
            (set! ys (cons (tr 'narrow 0 1 seq-len) ys)))
          (loop (+ b 1))))
      (list ((tensor-stack xs 0) 'to dev)
            ((tensor-stack ys 0) 'to dev))))

  (method (format-bars id-list . rest)
    "Format a list of token IDs into a readable Real Book style 4-bars-per-line string."
    (let* ((bpl   (if (pair? rest) (car rest) 4))
           (strs  (self 'decode id-list))
           (bars  '())
           (cur   '()))
      (for-each
        (lambda (s)
          (cond
            ((or (string=? s "<PAD>") (string=? s "<BOS>") (string=? s "<EOS>")
                 (string=? s "<TS_4_4>") (string=? s "<TS_3_4>") (string=? s "<TS_OTHER>"))
             #f)
            ((string=? s "<BAR>")
             (when (pair? cur)
               (set! bars (cons (reverse cur) bars))
               (set! cur '())))
            (else
             (set! cur (cons s cur)))))
        strs)
      (when (pair? cur) (set! bars (cons (reverse cur) bars)))
      (let ((all-bars (reverse bars)))
        (let loop ((bs all-bars) (k 0) (lines '()) (line ""))
          (if (null? bs)
              (let ((final (if (> (string-length line) 0) (cons line lines) lines)))
                (string-join (reverse final) "\n"))
              (let* ((bstr  (string-join (car bs) " "))
                     (nline (string-append line (if (= (modulo k bpl) 0) "| " " ") bstr " |")))
                (if (= (modulo (+ k 1) bpl) 0)
                    (loop (cdr bs) (+ k 1) (cons nline lines) "")
                    (loop (cdr bs) (+ k 1) lines nline))))))))

  (method (tokens->chart id-list . rest)
    "Convert a token ID sequence into a beat-annotated chord chart `((beats . \"Chord\") ...)`
directly compatible with `lib/jazz_composer.scm`'s `jazz-compose` and `jazz-generate-standard-piece`!"
    (let* ((bpb   (if (pair? rest) (exact->inexact (car rest)) 4.0))
           (strs  (self 'decode id-list))
           (bars  '())
           (cur   '())
           (chart '()))
      (for-each
        (lambda (s)
          (cond
            ((string=? s "<TS_3_4>") (set! bpb 3.0))
            ((or (string=? s "<PAD>") (string=? s "<BOS>") (string=? s "<EOS>")
                 (string=? s "<TS_4_4>") (string=? s "<TS_OTHER>"))
             #f)
            ((string=? s "<BAR>")
             (when (pair? cur)
               (set! bars (cons (reverse cur) bars))
               (set! cur '())))
            (else (set! cur (cons s cur)))))
        strs)
      (when (pair? cur) (set! bars (cons (reverse cur) bars)))
      (for-each
        (lambda (b)
          (let ((dur (/ bpb (exact->inexact (max 1 (length b))))))
            (for-each
              (lambda (c)
                (let* ((clean (if (string=? c "NC") "Cmaj7" c))
                       (n     (string-length clean))
                       ;; Map canonical qualities (maj, m, sus, aug, mM7) cleanly to jazz_composer symbols
                       (mapped
                         (cond
                           ((and (> n 3) (string=? (substring clean (- n 3) n) "maj"))
                            (string-append clean "7"))
                           ((and (> n 3) (string=? (substring clean (- n 3) n) "mM7"))
                            (string-append (substring clean 0 (- n 3)) "m6"))
                           ((and (> n 3) (string=? (substring clean (- n 3) n) "sus"))
                            (string-append (substring clean 0 (- n 3)) "7"))
                           ((and (> n 3) (string=? (substring clean (- n 3) n) "aug"))
                            (string-append (substring clean 0 (- n 3)) "7"))
                           ((and (> n 1) (string=? (substring clean (- n 1) n) "m")
                                 (not (and (> n 3) (string=? (substring clean (- n 3) n) "dim"))))
                            (string-append clean "7"))
                           (else clean))))
                  (set! chart (cons (cons dur mapped) chart))))
              b)))
        (reverse bars))
      (reverse chart)))

  (method (find-songs query)
    "Search all 2,614 songs by case-insensitive title substring."
    (filter (lambda (m) (%jch-contains-ci? (list-ref m 1) query)) songs-meta))

  (method (find-composer query)
    "Search all 2,614 songs by case-insensitive composer substring."
    (filter (lambda (m) (%jch-contains-ci? (list-ref m 2) query)) songs-meta))

  (method (get-song-tokens meta-entry)
    "Return the exact token ID list for a `songs-meta` entry `(id title ... split offset len)`."
    (let* ((sp   (list-ref meta-entry 8))
           (off  (list-ref meta-entry 9))
           (len  (list-ref meta-entry 10))
           (toks (self 'split-tokens sp)))
      (((toks 'narrow 0 off len) 'to 'cpu) '->list)))

  (method (get-song-chart title-query)
    "Return `(list title key chord-chart)` for the first song matching `title-query`."
    (when (not songs-charts)
      (setq songs-charts (read-string (read-file (string-append data-dir "/songs_charts.scm")))))
    (let loop ((xs songs-charts))
      (cond ((null? xs) #f)
            ((%jch-contains-ci? (list-ref (car xs) 1) title-query)
             (list (list-ref (car xs) 1) (list-ref (car xs) 2) (list-ref (car xs) 4)))
            (else (loop (cdr xs)))))))

;; ==================== JazzChordPredictor (Causal Transformer) ====================

(define-class JazzChordPredictor (Module)
  "Causal Transformer predictive model for jazz chord progressions (built on `GPT` with
RMSNorm + SwiGLU blocks and weight-tied LM head).

Usage:
  (define model (JazzChordPredictor 140 ['block-size 128] ['n-layer 4] ['n-head 4]
                                    ['n-embd 192] ['dropout 0.1] ['device 'xpu]))"
  (fields vocab-size block-size gpt)
  (constructor (vsz . opts)
    (let* ((cfg (%nn-parse-opts opts
                  '((block-size . 128)
                    (n-layer    . 4)
                    (n-head     . 4)
                    (n-embd     . 192)
                    (dropout    . 0.1)
                    (norm       . rmsnorm)
                    (mlp        . swiglu)
                    (device     . cpu))))
           (bs  (dict-ref cfg 'block-size 128))
           (nl  (dict-ref cfg 'n-layer 4))
           (nh  (dict-ref cfg 'n-head 4))
           (ne  (dict-ref cfg 'n-embd 192))
           (dp  (dict-ref cfg 'dropout 0.1))
           (nk  (dict-ref cfg 'norm 'rmsnorm))
           (mk  (dict-ref cfg 'mlp 'swiglu))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq vocab-size vsz
            block-size bs
            device     dev
            gpt        (GPT vsz bs nl nh ne 'dropout dp 'norm nk 'mlp mk 'device dev))))
  (method (submodules) (list gpt))
  (method (forward idx) (gpt (idx 'to device)))
  (method (loss idx targets) (gpt 'loss (idx 'to device) (targets 'to device)))

  (method (evaluate ds split . opts)
    "Evaluate mean NLL loss, perplexity, top-1, and top-5 next-token accuracy on `'val` or `'test`.
Returns `(list loss perplexity top1-acc top5-acc)`."
    (let* ((cfg    (%nn-parse-opts opts '((batches . 20) (batch-size . 16) (seq-len . 96))))
           (nb     (dict-ref cfg 'batches 20))
           (bs     (dict-ref cfg 'batch-size 16))
           (sl     (min (dict-ref cfg 'seq-len 96) block-size))
           (tot-l  0.0)
           (tot-n  0)
           (hit1   0)
           (hit5   0))
      (self 'eval!)
      (no-grad
        (let loop ((k 0))
          (when (< k nb)
            (let* ((batch  (ds 'sample-batch split bs sl 'augment-keys? #f 'device device))
                   (bx     (car batch))
                   (by     (cadr batch))
                   (logits (self 'forward bx))
                   (B      (logits 'size 0))
                   (T      (logits 'size 1))
                   (V      (logits 'size 2))
                   (flat-l (logits 'reshape (list (* B T) V)))
                   (flat-y (by 'reshape (list (* B T))))
                   (loss   ((nn-cross-entropy flat-l flat-y) 'item))
                   (tk     (flat-l 'topk 5 1))
                   (idx5   ((cadr tk) 'to 'cpu))
                   (y-cpu  (flat-y 'to 'cpu))
                   (top1   (idx5 'select 1 0))
                   (c1     (((top1 'eq y-cpu) 'to 'float32) 'sum))
                   (c5     ((((idx5 'eq (y-cpu 'unsqueeze 1)) 'to 'float32) 'sum 1) 'gt 0.5)))
              (set! tot-l (+ tot-l loss))
              (set! hit1  (+ hit1 (inexact->exact (round (c1 'item)))))
              (set! hit5  (+ hit5 (inexact->exact (round (((c5 'to 'float32) 'sum) 'item)))))
              (set! tot-n (+ tot-n (* B T))))
            (loop (+ k 1)))))
      (let* ((mean-l (/ tot-l (exact->inexact nb)))
             (ppl    (exp (min 20.0 mean-l)))
             (acc1   (/ (exact->inexact hit1) (exact->inexact (max 1 tot-n))))
             (acc5   (/ (exact->inexact hit5) (exact->inexact (max 1 tot-n)))))
        (list mean-l ppl acc1 acc5))))

  (method (predict-next ds prompt-tokens . rest)
    "Return top-k `(token-str probability)` predictions for the next token after `prompt-tokens`."
    (let* ((k    (if (pair? rest) (car rest) 8))
           (ids  (if (and (pair? prompt-tokens) (string? (car prompt-tokens)))
                     (ds 'encode prompt-tokens)
                     prompt-tokens))
           (n    (length ids))
           (win  (if (> n block-size) (%jch-list-tail ids (- n block-size)) ids)))
      (self 'eval!)
      (no-grad
        (let* ((inp    ((tensor win 'dtype 'int64 'device device) 'unsqueeze 0))
               (logits (self 'forward inp))
               (last-l (((logits 'narrow 1 (- (length win) 1) 1) 'squeeze 0) 'squeeze 0))
               (probs  ((last-l 'softmax 0) 'to 'cpu))
               (tk     (probs 'topk k 0))
               (vals   ((car tk) '->list))
               (idxs   ((cadr tk) '->list)))
          (map (lambda (id p) (list (ds 'token->str id) p)) idxs vals)))))

  (method (generate-progression ds prompt-tokens . opts)
    "Autoregressively generate a jazz chord progression starting from `prompt-tokens`
(list of strings or token IDs). Stops automatically on `<EOS>` or after `max-bars` bars.

Options:
  'max-tokens  96
  'max-bars    32
  'temperature 0.85
  'topk        12

Returns full token ID list."
    (let* ((cfg    (%nn-parse-opts opts
                     '((max-tokens  . 96)
                       (max-bars    . 32)
                       (temperature . 0.85)
                       (topk        . 12))))
           (max-t  (dict-ref cfg 'max-tokens 96))
           (max-b  (dict-ref cfg 'max-bars 32))
           (temp   (max 0.1 (dict-ref cfg 'temperature 0.85)))
           (topk   (dict-ref cfg 'topk 12))
           (bos    (field ds 'bos-id))
           (eos    (field ds 'eos-id))
           (bar    (field ds 'bar-id))
           (init   (if (and (pair? prompt-tokens) (string? (car prompt-tokens)))
                       (ds 'encode prompt-tokens)
                       prompt-tokens))
           (seq    (if (pair? init) init (list bos (field ds 'ts-4-4-id) bar)))
           (bars-seen (length (filter (lambda (t) (= t bar)) seq))))
      (self 'eval!)
      (no-grad
        (let loop ((step 0) (cur seq) (nb bars-seen))
          (if (or (>= step max-t) (> nb max-b))
              cur
              (let* ((n      (length cur))
                     (win    (if (> n block-size) (%jch-list-tail cur (- n block-size)) cur))
                     (inp    ((tensor win 'dtype 'int64 'device device) 'unsqueeze 0))
                     (logits (self 'forward inp))
                     (last-l (/ (((logits 'narrow 1 (- (length win) 1) 1) 'squeeze 0) 'squeeze 0) temp))
                     (tk     ((last-l 'to 'cpu) 'topk (min topk vocab-size) 0))
                     (vals   ((car tk) 'softmax 0))
                     (p-list (vals '->list))
                     (i-list ((cadr tk) '->list))
                     ;; Sample from top-k softmax
                     (r      ((tensor-rand '(1)) 'item))
                     (pick   (let s-loop ((ps p-list) (is i-list) (acc 0.0))
                               (if (null? (cdr ps))
                                   (car is)
                                   (let ((na (+ acc (car ps))))
                                     (if (>= na r) (car is) (s-loop (cdr ps) (cdr is) na)))))))
                (if (= pick eos)
                    (append cur (list eos))
                    (loop (+ step 1)
                          (append cur (list pick))
                          (if (= pick bar) (+ nb 1) nb))))))))))

;; ==================== Training Loop ====================

(define (jazz-chords-train! model ds . opts)
  "Train `JazzChordPredictor` on `JazzChordsDataset` with AdamW, Cosine LR, gradient clipping,
and 12-key transposition augmentation.

Options:
  'steps         300
  'batch-size    32
  'seq-len       96
  'lr            3e-3
  'min-lr        3e-4
  'augment-keys? #t
  'log-every     50
  'save-dir      #f"
  (let* ((cfg     (%nn-parse-opts opts
                    '((steps         . 300)
                      (batch-size    . 32)
                      (seq-len       . 96)
                      (lr            . 3e-3)
                      (min-lr        . 3e-4)
                      (augment-keys? . #t)
                      (log-every     . 50)
                      (save-dir      . #f))))
         (steps   (dict-ref cfg 'steps 300))
         (bs      (dict-ref cfg 'batch-size 32))
         (sl      (min (dict-ref cfg 'seq-len 96) (field model 'block-size)))
         (lr      (dict-ref cfg 'lr 3e-3))
         (min-lr  (dict-ref cfg 'min-lr 3e-4))
         (aug?    (dict-ref cfg 'augment-keys? #t))
         (log-ev  (dict-ref cfg 'log-every 50))
         (sdir    (dict-ref cfg 'save-dir #f))
         (dev     (field model 'device))
         (opt     (optim-adamw (model 'parameters) lr 0.9 0.95 1e-8 0.01))
         (sched   (CosineLRScheduler lr min-lr (max 10 (quotient steps 10)) steps))
         (last-l  0.0))
    (model 'train!)
    (let loop ((step 1))
      (when (<= step steps)
        (sched 'step! opt step)
        (optim-zero-grad! opt)
        (let* ((batch (ds 'sample-batch 'train bs sl 'augment-keys? aug? 'device dev))
               (loss  (model 'loss (car batch) (cadr batch))))
          (loss 'backward!)
          (clip-grad-norm! (model 'parameters) 1.0)
          (optim-step! opt)
          (set! last-l (loss 'item))
          (when (or (= step 1) (= step steps) (= (modulo step log-ev) 0))
            (println (format "  [JazzChords] step ~a/~a | train-loss: ~a | ppl: ~a | lr: ~a"
                             step steps
                             (/ (round (* last-l 10000.0)) 10000.0)
                             (/ (round (* (exp (min 20.0 last-l)) 100.0)) 100.0)
                             (/ (round (* (optim-lr opt) 100000.0)) 100000.0)))))
        (loop (+ step 1))))
    (when sdir
      (model 'save-weights! sdir)
      (println (format "  Saved JazzChordPredictor checkpoint -> ~a" sdir)))
    (model 'eval!)
    last-l))
