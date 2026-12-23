;; ============================================================================
;; packages/os/data_formats.scm — Time Helpers, JSON, CSV/TSV & INI/TOML Config I/O
;; ============================================================================

;; ==================== Time & Duration Utilities ====================

(define (now) "Return current Unix epoch timestamp in seconds (float)." (time-now))
(define (iso-now) "Return current local time in ISO-8601 format." (time-format "%Y-%m-%dT%H:%M:%S%z"))
(define (iso-utc . rest)
  "Return UTC time in ISO-8601 `YYYY-MM-DDTHH:MM:SSZ` format (optional epoch float)."
  (if (null? rest)
      (time-format "%Y-%m-%dT%H:%M:%SZ" (time-now) #t)
      (time-format "%Y-%m-%dT%H:%M:%SZ" (car rest) #t)))
(define (format-time fmt . rest) "Format Unix epoch (default now) using `strftime` format `fmt`." (apply time-format fmt rest))
(define (parse-time str fmt . rest) "Parse date/time string `str` using `strptime` format `fmt` -> epoch float or `#f`." (apply time-parse str fmt rest))

(define (call-with-timer fn)
  "Run `(fn)` and return `(cons elapsed-ms result)` using monotonic steady clock."
  (let* ((t0 (time-monotonic))
         (res (fn))
         (ms (* 1000.0 (- (time-monotonic) t0))))
    (cons ms res)))

(define-macro (with-timer . body)
  "Evaluate `body...` and return `(cons elapsed-ms value)`."
  `(,call-with-timer (lambda () ,@body)))

;; ==================== RFC 8259 JSON Parser & Serializer ====================
;; JSON mapping:
;;   object  <-> LiTorch dict
;;   array   <-> LiTorch list (or vector when serializing)
;;   string  <-> string
;;   number  <-> int / float
;;   true    <-> #t
;;   false   <-> #f
;;   null    <-> 'null

(define (%json-hex4 s pos)
  (let ((n (string-length s)))
    (when (> (+ pos 4) n) (error "json-parse: truncated \\u escape"))
    (fold-left
      (lambda (acc i)
        (let ((b (os-byte-at s (+ pos i))))
          (+ (* acc 16)
             (cond ((and (>= b 48) (<= b 57)) (- b 48))
                   ((and (>= b 65) (<= b 70)) (+ 10 (- b 65)))
                   ((and (>= b 97) (<= b 102)) (+ 10 (- b 97)))
                   (else (error "json-parse: invalid hex digit in \\u escape"))))))
      0 '(0 1 2 3))))

(define (%json-utf8 cp)
  (cond ((< cp 128) (os-byte->str cp))
        ((< cp 2048)
         (string-append (os-byte->str (| 192 (>> cp 6)))
                        (os-byte->str (| 128 (& cp 63)))))
        ((< cp 65536)
         (string-append (os-byte->str (| 224 (>> cp 12)))
                        (os-byte->str (| 128 (& (>> cp 6) 63)))
                        (os-byte->str (| 128 (& cp 63)))))
        (else
         (string-append (os-byte->str (| 240 (>> cp 18)))
                        (os-byte->str (| 128 (& (>> cp 12) 63)))
                        (os-byte->str (| 128 (& (>> cp 6) 63)))
                        (os-byte->str (| 128 (& cp 63)))))))

(define (json-parse text)
  "Parse RFC 8259 JSON string `text` into LiTorch values (dict, list, string, int/float, `#t`/`#f`, `'null`)."
  (let* ((s (%os-to-str text))
         (n (string-length s))
         (idx 0))
    (letrec
      ((skip-ws
        (lambda ()
          (while (and (< idx n)
                      (let ((b (os-byte-at s idx)))
                        (or (= b 32) (= b 9) (= b 10) (= b 13))))
            (set! idx (+ idx 1)))))
       (parse-str
        (lambda ()
          (set! idx (+ idx 1))  ; consume opening "
          (let loop ((chunks '()))
            (when (>= idx n) (error "json-parse: unterminated string"))
            (let ((b (os-byte-at s idx)))
              (cond
                ((= b 34)  ; "
                 (set! idx (+ idx 1))
                 (string-join (reverse chunks) ""))
                ((= b 92)  ; backslash
                 (set! idx (+ idx 1))
                 (when (>= idx n) (error "json-parse: unterminated escape"))
                 (let ((eb (os-byte-at s idx)))
                   (set! idx (+ idx 1))
                   (cond
                     ((= eb 34) (loop (cons "\"" chunks)))
                     ((= eb 92) (loop (cons "\\" chunks)))
                     ((= eb 47) (loop (cons "/" chunks)))
                     ((= eb 98) (loop (cons (os-byte->str 8) chunks)))
                     ((= eb 102) (loop (cons (os-byte->str 12) chunks)))
                     ((= eb 110) (loop (cons "\n" chunks)))
                     ((= eb 114) (loop (cons "\r" chunks)))
                     ((= eb 116) (loop (cons "\t" chunks)))
                     ((= eb 117)
                      (let ((cp (%json-hex4 s idx)))
                        (set! idx (+ idx 4))
                        (loop (cons (%json-utf8 cp) chunks))))
                     (else (error "json-parse: invalid escape sequence")))))
                (else
                 (let ((start idx))
                   (while (and (< idx n)
                               (let ((c (os-byte-at s idx)))
                                 (and (!= c 34) (!= c 92))))
                     (set! idx (+ idx 1)))
                   (loop (cons (substring s start idx) chunks)))))))))
       (parse-num
        (lambda ()
          (let ((start idx))
            (when (and (< idx n) (= (os-byte-at s idx) 45)) (set! idx (+ idx 1)))
            (while (and (< idx n)
                        (let ((b (os-byte-at s idx)))
                          (or (and (>= b 48) (<= b 57))
                              (= b 46) (= b 101) (= b 69) (= b 43) (= b 45))))
              (set! idx (+ idx 1)))
            (let* ((tok (substring s start idx))
                   (num (%os-parse-number tok)))
              (unless num (error "json-parse: invalid number:" tok))
              num))))
       (parse-arr
        (lambda ()
          (set! idx (+ idx 1))  ; consume [
          (skip-ws)
          (if (and (< idx n) (= (os-byte-at s idx) 93))
              (begin (set! idx (+ idx 1)) '())
              (let loop ((acc '()))
                (let ((v (parse-val)))
                  (skip-ws)
                  (when (>= idx n) (error "json-parse: unterminated array"))
                  (let ((b (os-byte-at s idx)))
                    (cond ((= b 44) (set! idx (+ idx 1)) (loop (cons v acc)))
                          ((= b 93) (set! idx (+ idx 1)) (reverse (cons v acc)))
                          (else (error "json-parse: expected ',' or ']' in array")))))))))
       (parse-obj
        (lambda ()
          (set! idx (+ idx 1))  ; consume {
          (skip-ws)
          (let ((d (make-dict)))
            (if (and (< idx n) (= (os-byte-at s idx) 125))
                (begin (set! idx (+ idx 1)) d)
                (let loop ()
                  (skip-ws)
                  (unless (and (< idx n) (= (os-byte-at s idx) 34))
                    (error "json-parse: expected string key in object"))
                  (let ((k (parse-str)))
                    (skip-ws)
                    (unless (and (< idx n) (= (os-byte-at s idx) 58))
                      (error "json-parse: expected ':' after object key"))
                    (set! idx (+ idx 1))
                    (dict-set! d k (parse-val))
                    (skip-ws)
                    (when (>= idx n) (error "json-parse: unterminated object"))
                    (let ((b (os-byte-at s idx)))
                      (cond ((= b 44) (set! idx (+ idx 1)) (loop))
                            ((= b 125) (set! idx (+ idx 1)) d)
                            (else (error "json-parse: expected ',' or '}' in object"))))))))))
       (parse-val
        (lambda ()
          (skip-ws)
          (when (>= idx n) (error "json-parse: unexpected end of input"))
          (let ((b (os-byte-at s idx)))
            (cond
              ((= b 123) (parse-obj))
              ((= b 91)  (parse-arr))
              ((= b 34)  (parse-str))
              ((and (= b 116) (<= (+ idx 4) n) (string=? (substring s idx (+ idx 4)) "true"))
               (set! idx (+ idx 4)) #t)
              ((and (= b 102) (<= (+ idx 5) n) (string=? (substring s idx (+ idx 5)) "false"))
               (set! idx (+ idx 5)) #f)
              ((and (= b 110) (<= (+ idx 4) n) (string=? (substring s idx (+ idx 4)) "null"))
               (set! idx (+ idx 4)) 'null)
              ((or (= b 45) (and (>= b 48) (<= b 57))) (parse-num))
              (else (error (format "json-parse: unexpected character at index ~a" idx))))))))
      (let ((res (parse-val)))
        (skip-ws)
        (when (< idx n) (error (format "json-parse: trailing characters at index ~a" idx)))
        res))))

(define (%json-escape-str s)
  (let ((n (string-length s)))
    (let loop ((i 0) (acc (list "\"")))
      (if (>= i n)
          (string-join (reverse (cons "\"" acc)) "")
          (let ((b (os-byte-at s i)))
            (loop (+ i 1)
                  (cons (cond ((= b 34) "\\\"")
                              ((= b 92) "\\\\")
                              ((= b 8)  "\\b")
                              ((= b 12) "\\f")
                              ((= b 10) "\\n")
                              ((= b 13) "\\r")
                              ((= b 9)  "\\t")
                              ((< b 32) (string-append "\\u00"
                                          (%os-hex-digit (quotient b 16))
                                          (%os-hex-digit (remainder b 16))))
                              (else (substring s i (+ i 1))))
                        acc)))))))

(define (json-stringify val . rest)
  "Serialize LiTorch value (dict, list, vector, string, number, bool, `'null`) to a JSON string.
Options: `'indent #f` (integer spaces for pretty printing, e.g. `'indent 2`)."
  (let* ((cfg (%os-parse-opts rest '((indent . #f))))
         (ind (dict-ref cfg 'indent))
         (spaces (lambda (k)
                   (let loop ((i k) (acc '()))
                     (if (<= i 0) (string-join acc "") (loop (- i 1) (cons " " acc)))))))
    (letrec ((ser
              (lambda (v depth)
                (cond
                  ((eq? v 'null) "null")
                  ((boolean? v) (if v "true" "false"))
                  ((number? v) (number->string v))
                  ((string? v) (%json-escape-str v))
                  ((symbol? v) (%json-escape-str (symbol->string v)))
                  ((vector? v) (ser (vector->list v) depth))
                  ((null? v) "[]")
                  ((list? v)
                   (if (not ind)
                       (string-append "[" (string-join (map (lambda (x) (ser x (+ depth 1))) v) ",") "]")
                       (let* ((pad (spaces (* ind (+ depth 1))))
                              (close-pad (spaces (* ind depth)))
                              (items (map (lambda (x) (string-append pad (ser x (+ depth 1)))) v)))
                         (string-append "[\n" (string-join items ",\n") "\n" close-pad "]"))))
                  ((dict? v)
                   (let* ((key->str (lambda (k)
                                      (cond ((string? k) k)
                                            ((symbol? k) (symbol->string k))
                                            (else (format "~a" k)))))
                          (ks (%os-merge-sort (dict-keys v)
                                (lambda (a b) (string<? (key->str a) (key->str b))))))
                     (if (null? ks)
                         "{}"
                         (if (not ind)
                             (string-append "{"
                               (string-join
                                 (map (lambda (k)
                                        (string-append (%json-escape-str (key->str k)) ":" (ser (dict-ref v k) (+ depth 1))))
                                      ks)
                                 ",")
                               "}")
                             (let* ((pad (spaces (* ind (+ depth 1))))
                                    (close-pad (spaces (* ind depth)))
                                    (items (map (lambda (k)
                                                  (string-append pad (%json-escape-str (key->str k)) ": "
                                                                 (ser (dict-ref v k) (+ depth 1))))
                                                ks)))
                               (string-append "{\n" (string-join items ",\n") "\n" close-pad "}"))))))
                  (else (error "json-stringify: unsupported value type:" v))))))
      (ser val 0))))

(define (json-read-file path)
  "Read and parse a JSON file."
  (json-parse (read-file (%os-to-str path))))

(define (json-write-file path val . rest)
  "Serialize `val` as JSON and write it to `path` (supports `'indent 2`)."
  (write-file (%os-to-str path) (string-append (apply json-stringify val rest) "\n"))
  path)

;; ==================== RFC 4180 CSV / TSV Parser & Writer ====================

(define (csv-parse text . rest)
  "Parse RFC 4180 CSV/TSV string into a list of row lists (strings).
Options: `'delim \",\"`."
  (let* ((cfg (%os-parse-opts rest '((delim . ","))))
         (delim-b (os-byte-at (dict-ref cfg 'delim) 0))
         (s (%os-to-str text))
         (n (string-length s))
         (i 0)
         (rows '()))
    (while (< i n)
      (let ((row '()) (row-done? #f))
        (while (not row-done?)
          (if (and (< i n) (= (os-byte-at s i) 34))
              ;; Quoted field
              (begin
                (set! i (+ i 1))
                (let loop ((chunks '()))
                  (cond
                    ((>= i n) (set! row (cons (string-join (reverse chunks) "") row)))
                    ((= (os-byte-at s i) 34)
                     (if (and (< (+ i 1) n) (= (os-byte-at s (+ i 1)) 34))
                         (begin (set! i (+ i 2)) (loop (cons "\"" chunks)))
                         (begin (set! i (+ i 1))
                                (set! row (cons (string-join (reverse chunks) "") row)))))
                    (else
                     (let ((st i))
                       (while (and (< i n) (!= (os-byte-at s i) 34)) (set! i (+ i 1)))
                       (loop (cons (substring s st i) chunks)))))))
              ;; Unquoted field
              (let ((st i))
                (while (and (< i n)
                            (let ((b (os-byte-at s i)))
                              (and (!= b delim-b) (!= b 10) (!= b 13))))
                  (set! i (+ i 1)))
                (set! row (cons (substring s st i) row))))
          (cond
            ((>= i n) (set! row-done? #t))
            ((= (os-byte-at s i) delim-b) (set! i (+ i 1)))
            ((= (os-byte-at s i) 13)
             (set! i (+ i 1))
             (when (and (< i n) (= (os-byte-at s i) 10)) (set! i (+ i 1)))
             (set! row-done? #t))
            ((= (os-byte-at s i) 10)
             (set! i (+ i 1))
             (set! row-done? #t))
            (else (set! row-done? #t))))
        (set! rows (cons (reverse row) rows))))
    (reverse rows)))

(define (csv-stringify rows . rest)
  "Serialize list of rows (each a list of strings/values) to RFC 4180 CSV/TSV string.
Options: `'delim \",\"`."
  (let* ((cfg (%os-parse-opts rest '((delim . ","))))
         (delim (dict-ref cfg 'delim))
         (fmt-cell
          (lambda (v)
            (let ((s (%os-to-str v)))
              (if (or (os-str-find s delim) (os-str-find s "\"") (os-str-find s "\n") (os-str-find s "\r"))
                  (string-append "\"" (os-str-replace s "\"" "\"\"") "\"")
                  s)))))
    (string-join (map (lambda (r) (string-join (map fmt-cell r) delim)) rows) "\n")))

(define (csv-read-file path . rest)
  "Read and parse a CSV/TSV file."
  (apply csv-parse (read-file (%os-to-str path)) rest))

(define (csv-write-file path rows . rest)
  "Serialize `rows` to CSV/TSV and write to `path`."
  (write-file (%os-to-str path) (string-append (apply csv-stringify rows rest) "\n"))
  path)

(define (csv->dicts rows)
  "Convert parsed CSV rows (first row = header) into a list of dicts."
  (if (null? rows)
      '()
      (let ((hdr (car rows)))
        (map (lambda (row)
               (let ((d (make-dict)))
                 (let loop ((ks hdr) (vs row))
                   (when (and (pair? ks) (pair? vs))
                     (dict-set! d (car ks) (car vs))
                     (loop (cdr ks) (cdr vs))))
                 d))
             (cdr rows)))))

;; ==================== INI & TOML-Lite Config Parsers ====================

(define (ini-parse text)
  "Parse `.ini`/`.cfg` text into nested dicts (`section -> key -> string-value`, top-level keys under `\"default\"`)."
  (let ((root (make-dict))
        (cur-sec "default"))
    (for-each
      (lambda (raw)
        (let ((line (os-str-trim raw)))
          (unless (or (string=? line "") (os-str-starts-with? line "#") (os-str-starts-with? line ";"))
            (cond
              ((and (os-str-starts-with? line "[") (os-str-ends-with? line "]"))
               (set! cur-sec (os-str-trim (substring line 1 (- (string-length line) 1))))
               (unless (dict-has? root cur-sec) (dict-set! root cur-sec (make-dict))))
              ((os-str-find line "=")
               (let* ((eq (os-str-find line "="))
                      (k (os-str-trim (substring line 0 eq)))
                      (v (os-str-trim (substring line (+ eq 1) (string-length line)))))
                 (unless (dict-has? root cur-sec) (dict-set! root cur-sec (make-dict)))
                 (dict-set! (dict-ref root cur-sec) k v)))))))
      (os-str-lines (%os-to-str text)))
    root))

(define (ini-read-file path)
  "Read and parse an INI config file."
  (ini-parse (read-file (%os-to-str path))))

(define (%toml-strip-comment s)
  (let ((n (string-length s)))
    (let loop ((i 0) (in-dq? #f) (in-sq? #f))
      (if (>= i n)
          (os-str-trim s)
          (let ((b (os-byte-at s i)))
            (cond ((and (= b 92) in-dq?) (loop (+ i 2) in-dq? in-sq?))
                  ((and (= b 34) (not in-sq?)) (loop (+ i 1) (not in-dq?) in-sq?))
                  ((and (= b 39) (not in-dq?)) (loop (+ i 1) in-dq? (not in-sq?)))
                  ((and (= b 35) (not in-dq?) (not in-sq?)) (os-str-trim (substring s 0 i)))
                  (else (loop (+ i 1) in-dq? in-sq?))))))))

(define (%toml-parse-val raw)
  (let ((s (os-str-trim raw)))
    (cond
      ((string=? s "true") #t)
      ((string=? s "false") #f)
      ((and (os-str-starts-with? s "\"") (os-str-ends-with? s "\""))
       (json-parse s))
      ((and (os-str-starts-with? s "'") (os-str-ends-with? s "'"))
       (substring s 1 (- (string-length s) 1)))
      ((and (os-str-starts-with? s "[") (os-str-ends-with? s "]"))
       (let ((inner (os-str-trim (substring s 1 (- (string-length s) 1)))))
         (if (string=? inner "")
             '()
             (let* ((n (string-length inner)))
               (let loop ((i 0) (st 0) (depth 0) (in-q #f) (acc '()))
                 (if (>= i n)
                     (let ((tail (os-str-trim (substring inner st n))))
                       (reverse (if (string=? tail "") acc (cons (%toml-parse-val tail) acc))))
                     (let ((b (os-byte-at inner i)))
                       (cond
                         ((and (= b 92) (eq? in-q 'dq)) (loop (+ i 2) st depth in-q acc))
                         ((and (= b 34) (not (eq? in-q 'sq)))
                          (loop (+ i 1) st depth (if (eq? in-q 'dq) #f 'dq) acc))
                         ((and (= b 39) (not (eq? in-q 'dq)))
                          (loop (+ i 1) st depth (if (eq? in-q 'sq) #f 'sq) acc))
                         ((and (not in-q) (= b 91)) (loop (+ i 1) st (+ depth 1) in-q acc))
                         ((and (not in-q) (= b 93)) (loop (+ i 1) st (- depth 1) in-q acc))
                         ((and (not in-q) (= depth 0) (= b 44))
                          (loop (+ i 1) (+ i 1) 0 #f
                                (cons (%toml-parse-val (substring inner st i)) acc)))
                         (else (loop (+ i 1) st depth in-q acc))))))))))
      ((%os-parse-number (os-str-replace s "_" ""))
       => (lambda (num) num))
      (else s))))

(define (toml-parse text)
  "Parse TOML configuration text (tables `[a.b]`, strings, ints/floats, booleans, inline arrays, comments) into nested dicts."
  (let ((root (make-dict))
        (cur #f))
    (set! cur root)
    (for-each
      (lambda (raw)
        (let ((line (%toml-strip-comment raw)))
          (unless (string=? line "")
            (cond
              ((and (os-str-starts-with? line "[") (os-str-ends-with? line "]"))
               (let* ((hdr (os-str-trim (substring line 1 (- (string-length line) 1))))
                      (segs (map os-str-trim (os-str-split hdr "."))))
                 (let loop ((d root) (xs segs))
                   (if (null? xs)
                       (set! cur d)
                       (let ((k (car xs)))
                         (unless (dict-has? d k) (dict-set! d k (make-dict)))
                         (loop (dict-ref d k) (cdr xs)))))))
              ((os-str-find line "=")
               (let* ((eq (os-str-find line "="))
                      (k (os-str-trim (substring line 0 eq)))
                      (v (%toml-parse-val (substring line (+ eq 1) (string-length line)))))
                 (dict-set! cur k v)))))))
      (os-str-lines (%os-to-str text)))
    root))

(define (toml-read-file path)
  "Read and parse a TOML configuration file."
  (toml-parse (read-file (%os-to-str path))))
