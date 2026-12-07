;; lib/nnlib/tokenizer.scm — Text Tokenizers
;;
;; Provides: Tokenizer (base), CharTokenizer, WordTokenizer

(define (%nn-sort-strings strs)
  "Deterministic lexicographic insertion sort on a list of strings."
  (fold-left
    (lambda (acc s)
      (let ins ((xs acc))
        (cond ((null? xs) (list s))
              ((string<? s (car xs)) (cons s xs))
              (else (cons (car xs) (ins (cdr xs)))))))
    '() strs))

(define (%nn-split-whitespace str)
  "Split string `str` into a list of non-empty whitespace-delimited tokens."
  (let ((n (string-length str)))
    (let loop ((i 0) (cur "") (acc '()))
      (if (>= i n)
          (reverse (if (> (string-length cur) 0) (cons cur acc) acc))
          (let ((ch (string-ref str i)))
            (if (or (eq? ch #\space) (eq? ch #\newline) (eq? ch #\tab) (eq? ch #\return))
                (loop (+ i 1) "" (if (> (string-length cur) 0) (cons cur acc) acc))
                (loop (+ i 1) (string-append cur (format "~a" ch)) acc)))))))

(define-class Tokenizer ()
  "Abstract base class for text tokenizers mapping strings <-> lists of integer token IDs."
  (fields stoi itos (vocab-size 0))
  (method (encode str)
    "Encode string `str` to a list of integer token IDs."
    (error "Tokenizer.encode: must be overridden by subclass"))
  (method (decode ids)
    "Decode a list of integer token IDs back to a string."
    (error "Tokenizer.decode: must be overridden by subclass"))
  (method (encode-tensor str . rest)
    "Encode string `str` directly into an int64 PyTorch Tensor (optional `device`)."
    (let ((dev (if (pair? rest) (car rest) 'cpu)))
      (tensor (self 'encode str) 'dtype 'int64 'device dev))))

(define-class CharTokenizer (Tokenizer)
  "Character-level tokenizer built from the sorted unique characters in a text corpus.
Usage:
  (define tok (CharTokenizer text))
  (tok 'encode \"hello\")  ; => list of int IDs
  (tok 'decode ids)       ; => string"
  (constructor (text)
    (let ((seen (make-dict))
          (chars '())
          (n (string-length text)))
      (let loop ((i 0))
        (when (< i n)
          (let ((k (format "~a" (string-ref text i))))
            (unless (dict-has? seen k)
              (dict-set! seen k #t)
              (set! chars (cons k chars))))
          (loop (+ i 1))))
      (let ((sorted (%nn-sort-strings chars)))
        (setq stoi (make-dict)
              itos (list->vector sorted)
              vocab-size (length sorted))
        (let loop ((i 0) (xs sorted))
          (when (not (null? xs))
            (dict-set! stoi (car xs) i)
            (loop (+ i 1) (cdr xs)))))))
  (method (encode str)
    (let ((n (string-length str)))
      (let loop ((i 0) (acc '()))
        (if (>= i n)
            (reverse acc)
            (let* ((k  (format "~a" (string-ref str i)))
                   (id (dict-ref stoi k 0)))
              (loop (+ i 1) (cons id acc)))))))
  (method (decode ids)
    (string-join (map (lambda (id) (vector-ref itos id)) ids) "")))

(define-class WordTokenizer (Tokenizer)
  "Whitespace word-level tokenizer with special tokens: `<pad>` (0), `<unk>` (1), `<bos>` (2), `<eos>` (3).
Usage:
  (define tok (WordTokenizer corpus-text))
  (tok 'encode \"to be or not\")
  (tok 'decode ids)"
  (fields (pad-id 0) (unk-id 1) (bos-id 2) (eos-id 3))
  (constructor (text)
    (let ((seen (make-dict))
          (words '())
          (specials '("<pad>" "<unk>" "<bos>" "<eos>")))
      (for-each (lambda (s) (dict-set! seen s #t)) specials)
      (for-each (lambda (w)
                  (unless (dict-has? seen w)
                    (dict-set! seen w #t)
                    (set! words (cons w words))))
                (%nn-split-whitespace text))
      (let ((all (append specials (%nn-sort-strings words))))
        (setq stoi (make-dict)
              itos (list->vector all)
              vocab-size (length all))
        (let loop ((i 0) (xs all))
          (when (not (null? xs))
            (dict-set! stoi (car xs) i)
            (loop (+ i 1) (cdr xs)))))))
  (method (encode str)
    (map (lambda (w) (dict-ref stoi w unk-id)) (%nn-split-whitespace str)))
  (method (decode ids)
    (string-join (map (lambda (id) (vector-ref itos id)) ids) " ")))
