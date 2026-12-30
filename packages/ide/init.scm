;; ============================================================================
;; lib/ide.scm — LiTorch IDE Written in LiTorch (Qt 6)
;; ============================================================================
;;
;; Load via: (import "ide")
;; Launch:   (litorch-ide [initial-file])
;;
;; Features:
;;   - Resizable split-pane Qt 6 workspace: Code Editor (left) + Live REPL (right)
;;   - Lisp/Scheme syntax highlighting, line numbers, current-line highlight,
;;     and live matching/mismatched parenthesis highlighting
;;   - Dual Editor Keybinding Modes (switchable live via toolbar, Alt-E, or REPL `:emacs`/`:standard`):
;;       * EMACS mode    : C-f/b/n/p/a/e, M-f/b/</>, C-v/M-v, C-SPC (mark), C-g (quit),
;;                         C-d, C-k (kill-line), C-w (kill-region), M-w (copy-region),
;;                         C-y (yank), C-/ (undo), C-t (transpose), C-s (find), Tab (Lisp indent),
;;                         C-x C-s (save), C-x C-f (open), C-x C-e (eval sexp before point),
;;                         C-x h (mark-all), C-x o (switch pane), C-c C-c (eval top-level form),
;;                         C-c C-l (run buffer), C-c C-r (eval region), C-c C-z (switch pane)
;;       * STANDARD mode : Ctrl+S/O/N/F/C/X/V/Z/Y/A, F5 / Ctrl+Enter (run buffer),
;;                         Shift+Enter (eval sexp/selection), Tab (Lisp indent)
;;   - Live Interactive REPL with stdout capture (`println`/`display`), balanced-paren
;;     multi-line input, command history (Up/Down or M-p/M-n), and `:p`/`:help`/`:gc`/`:clear`!

(import "gui")
(try (import "pretty") (catch _ #f))

;; ==================== Qt Key Constants ====================

(define *IDE-K-ESC*    16777216)
(define *IDE-K-TAB*    16777217)
(define *IDE-K-BS*     16777219)
(define *IDE-K-RET*    16777220)
(define *IDE-K-ENTER*  16777221)
(define *IDE-K-LEFT*   16777234)
(define *IDE-K-UP*     16777235)
(define *IDE-K-RIGHT*  16777236)
(define *IDE-K-DOWN*   16777237)
(define *IDE-K-F5*     16777268)
(define *IDE-K-SPACE*  32)

(define (%ide-modifier-only-key? k)
  (and (>= k 16777248) (<= k 16777255)))

;; ==================== Lisp Buffer & S-Expression Utilities ====================

(define (%ide-ws? ch)
  (or (eq? ch #\space) (eq? ch #\tab) (eq? ch #\newline) (eq? ch #\return)))

(define (%ide-delim? ch)
  (or (%ide-ws? ch) (eq? ch #\() (eq? ch #\)) (eq? ch #\[) (eq? ch #\]) (eq? ch #\") (eq? ch #\;)))

(define (%ide-line-start txt pos)
  (let loop ((i (- (min pos (string-length txt)) 1)))
    (cond ((< i 0) 0)
          ((eq? (string-ref txt i) #\newline) (+ i 1))
          (else (loop (- i 1))))))

(define (%ide-line-end txt pos)
  (let ((n (string-length txt)))
    (let loop ((i (min pos n)))
      (cond ((>= i n) n)
            ((eq? (string-ref txt i) #\newline) i)
            (else (loop (+ i 1)))))))

(define (%ide-prev-line-pos txt pos)
  (let* ((ls  (%ide-line-start txt pos))
         (col (- pos ls)))
    (if (= ls 0)
        0
        (let* ((prev-end (- ls 1))
               (prev-start (%ide-line-start txt prev-end)))
          (min prev-end (+ prev-start col))))))

(define (%ide-next-line-pos txt pos)
  (let* ((n   (string-length txt))
         (ls  (%ide-line-start txt pos))
         (le  (%ide-line-end txt pos))
         (col (- pos ls)))
    (if (>= le n)
        n
        (let* ((next-start (+ le 1))
               (next-end (%ide-line-end txt next-start)))
          (min next-end (+ next-start col))))))

(define (%ide-page-move txt pos lines-delta)
  (let loop ((k (abs lines-delta)) (p pos))
    (if (<= k 0)
        p
        (loop (- k 1)
              (if (> lines-delta 0) (%ide-next-line-pos txt p) (%ide-prev-line-pos txt p))))))

(define (%ide-word-forward txt pos)
  (let ((n (string-length txt)) (i (min pos (string-length txt))))
    (while (and (< i n) (%ide-delim? (string-ref txt i))) (setq i (+ i 1)))
    (while (and (< i n) (not (%ide-delim? (string-ref txt i)))) (setq i (+ i 1)))
    i))

(define (%ide-word-backward txt pos)
  (let ((i (- (min pos (string-length txt)) 1)))
    (while (and (>= i 0) (%ide-delim? (string-ref txt i))) (setq i (- i 1)))
    (while (and (>= i 0) (not (%ide-delim? (string-ref txt i)))) (setq i (- i 1)))
    (+ i 1)))

(define (%ide-first-nonws txt pos)
  (let ((ls (%ide-line-start txt pos))
        (le (%ide-line-end txt pos)))
    (let loop ((i ls))
      (if (and (< i le) (or (eq? (string-ref txt i) #\space) (eq? (string-ref txt i) #\tab)))
          (loop (+ i 1))
          i))))

(define (%ide-line-offset txt target-line)
  "Return character offset of the start of 1-based line `target-line`."
  (let ((n (string-length txt))
        (tgt (max 1 target-line)))
    (let loop ((i 0) (ln 1))
      (cond ((>= ln tgt) i)
            ((>= i n) (%ide-line-start txt n))
            ((eq? (string-ref txt i) #\newline) (loop (+ i 1) (+ ln 1)))
            (else (loop (+ i 1) ln))))))

(define (%ide-vim-word-start txt pos)
  "Move forward to start of next word (Vim `w` motion)."
  (let ((n (string-length txt)) (i (min pos (string-length txt))))
    (when (< i n)
      (let ((c (string-ref txt i)))
        (cond
          ((%ide-ws? c)
           (while (and (< i n) (%ide-ws? (string-ref txt i))) (setq i (+ i 1))))
          ((%ide-delim? c)
           (while (and (< i n) (%ide-delim? (string-ref txt i)) (not (%ide-ws? (string-ref txt i))))
             (setq i (+ i 1)))
           (while (and (< i n) (%ide-ws? (string-ref txt i))) (setq i (+ i 1))))
          (else
           (while (and (< i n) (not (%ide-delim? (string-ref txt i)))) (setq i (+ i 1)))
           (while (and (< i n) (%ide-ws? (string-ref txt i))) (setq i (+ i 1)))))))
    i))

(define (%ide-vim-word-end txt pos)
  "Move forward to end of current or next word (Vim `e` motion)."
  (let ((n (string-length txt)) (i (min (+ pos 1) (string-length txt))))
    (while (and (< i n) (%ide-ws? (string-ref txt i))) (setq i (+ i 1)))
    (when (< i n)
      (if (%ide-delim? (string-ref txt i))
          (while (and (< (+ i 1) n) (%ide-delim? (string-ref txt (+ i 1))) (not (%ide-ws? (string-ref txt (+ i 1)))))
            (setq i (+ i 1)))
          (while (and (< (+ i 1) n) (not (%ide-delim? (string-ref txt (+ i 1)))))
            (setq i (+ i 1)))))
    (min i (max 0 (- n 1)))))

(define (%ide-vim-match-paren txt pos)
  "Vim `%` motion: jump to matching `()` or `[]` delimiter on or after `pos` on current line."
  (let* ((n  (string-length txt))
         (le (%ide-line-end txt pos))
         (scan (let loop ((i (min pos n)))
                 (if (>= i le)
                     -1
                     (let ((c (string-ref txt i)))
                       (if (or (eq? c #\() (eq? c #\)) (eq? c #\[) (eq? c #\]))
                           i
                           (loop (+ i 1))))))))
    (if (< scan 0)
        pos
        (let* ((c (string-ref txt scan))
               (m (if (or (eq? c #\() (eq? c #\[))
                      (%ide-find-close-paren txt scan)
                      (%ide-find-open-paren txt scan))))
          (if (>= m 0) m pos)))))

(define (%ide-vim-lines-range txt pos count)
  "Return `(list start end)` covering `count` full lines starting at `pos` (including newline for linewise delete/yank)."
  (let* ((n  (string-length txt))
         (ls (%ide-line-start txt pos))
         (end-line-end
           (let loop ((k (max 1 count)) (p ls))
             (let ((le (%ide-line-end txt p)))
               (if (or (<= k 1) (>= le n))
                   le
                   (loop (- k 1) (+ le 1)))))))
    (cond
      ((< end-line-end n) (list ls (+ end-line-end 1)))
      ((> ls 0)           (list (- ls 1) end-line-end))
      (else               (list ls end-line-end)))))

(define (%ide-digits-str->int s default-val)
  (if (or (not (string? s)) (= (string-length s) 0))
      default-val
      (let ((n (string-length s)))
        (let loop ((i 0) (acc 0))
          (if (>= i n)
              (max 1 acc)
              (let* ((c (string-ref s i))
                     (d (let lp ((j 0))
                          (cond ((>= j 10) -1)
                                ((eq? (string-ref "0123456789" j) c) j)
                                (else (lp (+ j 1)))))))
                (if (>= d 0)
                    (loop (+ i 1) (+ (* acc 10) d))
                    default-val)))))))

(define (%ide-find-open-paren txt close-pos)
  "Given index of `)` or `]`, find matching opening `(` or `[`, or -1."
  (let ((depth 0) (in-str? #f))
    (let loop ((i close-pos))
      (if (< i 0)
          -1
          (let ((c (string-ref txt i)))
            (when (and (eq? c #\") (or (= i 0) (not (eq? (string-ref txt (- i 1)) #\\))))
              (setq in-str? (not in-str?)))
            (if in-str?
                (loop (- i 1))
                (cond
                  ((or (eq? c #\)) (eq? c #\]))
                   (setq depth (+ depth 1)) (loop (- i 1)))
                  ((or (eq? c #\() (eq? c #\[))
                   (setq depth (- depth 1))
                   (if (= depth 0) i (loop (- i 1))))
                  (else (loop (- i 1))))))))))

(define (%ide-find-close-paren txt open-pos)
  "Given index of `(` or `[`, find matching closing `)` or `]`, or -1."
  (let ((n (string-length txt)) (depth 0) (in-str? #f) (in-cmt? #f))
    (let loop ((i open-pos))
      (if (>= i n)
          -1
          (let ((c (string-ref txt i)))
            (cond
              (in-cmt?
               (when (eq? c #\newline) (setq in-cmt? #f))
               (loop (+ i 1)))
              (in-str?
               (when (and (eq? c #\") (or (= i 0) (not (eq? (string-ref txt (- i 1)) #\\))))
                 (setq in-str? #f))
               (loop (+ i 1)))
              ((eq? c #\;) (setq in-cmt? #t) (loop (+ i 1)))
              ((eq? c #\") (setq in-str? #t) (loop (+ i 1)))
              ((or (eq? c #\() (eq? c #\[))
               (setq depth (+ depth 1)) (loop (+ i 1)))
              ((or (eq? c #\)) (eq? c #\]))
               (setq depth (- depth 1))
               (if (= depth 0) i (loop (+ i 1))))
              (else (loop (+ i 1)))))))))

(define (%ide-sexp-before txt pos)
  "Extract the complete S-expression immediately preceding `pos` (for Emacs `C-x C-e`), or #f."
  (let ((i (- (min pos (string-length txt)) 1)))
    (while (and (>= i 0) (%ide-ws? (string-ref txt i))) (setq i (- i 1)))
    (if (< i 0)
        #f
        (let ((c (string-ref txt i)))
          (cond
            ((or (eq? c #\)) (eq? c #\]))
             (let ((open (%ide-find-open-paren txt i)))
               (if (>= open 0) (substring txt open (+ i 1)) #f)))
            ((eq? c #\")
             (let loop ((j (- i 1)))
               (cond ((< j 0) #f)
                     ((and (eq? (string-ref txt j) #\")
                           (or (= j 0) (not (eq? (string-ref txt (- j 1)) #\\))))
                      (substring txt j (+ i 1)))
                     (else (loop (- j 1))))))
            (else
             (let ((start i))
               (while (and (> start 0) (not (%ide-delim? (string-ref txt (- start 1)))))
                 (setq start (- start 1)))
               ;; Include leading quote `'` if present
               (when (and (> start 0) (eq? (string-ref txt (- start 1)) #\'))
                 (setq start (- start 1)))
               (substring txt start (+ i 1)))))))))

(define (%ide-top-form-at txt pos)
  "Extract the enclosing top-level `( ... )` form around `pos` (for Emacs `C-c C-c`), or fallback to sexp-before."
  (let ((n (string-length txt)) (i 0) (in-str? #f) (in-cmt? #f) (depth 0)
        (cur-start -1) (found #f))
    (while (and (< i n) (not found))
      (let ((c (string-ref txt i)))
        (cond
          (in-cmt? (when (eq? c #\newline) (setq in-cmt? #f)))
          (in-str? (when (and (eq? c #\") (or (= i 0) (not (eq? (string-ref txt (- i 1)) #\\))))
                     (setq in-str? #f)))
          ((eq? c #\;) (setq in-cmt? #t))
          ((eq? c #\") (setq in-str? #t))
          ((or (eq? c #\() (eq? c #\[))
           (when (= depth 0) (setq cur-start i))
           (setq depth (+ depth 1)))
          ((or (eq? c #\)) (eq? c #\]))
           (setq depth (max 0 (- depth 1)))
           (when (and (= depth 0) (>= cur-start 0))
             (when (and (>= pos cur-start) (<= pos (+ i 1)))
               (setq found (substring txt cur-start (+ i 1))))
             (setq cur-start -1)))))
      (setq i (+ i 1)))
    (or found (%ide-sexp-before txt pos))))

(define (%ide-parens-balanced? txt)
  "Return #t if parentheses, brackets, and string quotes in `txt` are properly matched, closed, and non-empty."
  (let ((n (string-length txt)) (i 0) (stk '()) (bad? #f) (in-str? #f) (in-cmt? #f) (has-non-ws? #f))
    (while (and (< i n) (not bad?))
      (let ((c (string-ref txt i)))
        (unless (%ide-ws? c) (setq has-non-ws? #t))
        (cond
          (in-cmt? (when (eq? c #\newline) (setq in-cmt? #f)))
          (in-str? (when (and (eq? c #\") (or (= i 0) (not (eq? (string-ref txt (- i 1)) #\\))))
                     (setq in-str? #f)))
          ((eq? c #\;) (setq in-cmt? #t))
          ((eq? c #\") (setq in-str? #t))
          ((or (eq? c #\() (eq? c #\[)) (setq stk (cons c stk)))
          ((eq? c #\))
           (if (and (pair? stk) (eq? (car stk) #\())
               (setq stk (cdr stk))
               (setq bad? #t)))
          ((eq? c #\])
           (if (and (pair? stk) (eq? (car stk) #\[))
               (setq stk (cdr stk))
               (setq bad? #t)))))
      (setq i (+ i 1)))
    (and has-non-ws? (not bad?) (not in-str?) (null? stk))))

(define (%ide-compute-indent txt line-start)
  "Compute Lisp indentation spaces for the line starting at `line-start`."
  (let ((i 0) (depth 0) (in-str? #f) (in-cmt? #f))
    (while (< i line-start)
      (let ((c (string-ref txt i)))
        (cond
          (in-cmt? (when (eq? c #\newline) (setq in-cmt? #f)))
          (in-str? (when (and (eq? c #\") (or (= i 0) (not (eq? (string-ref txt (- i 1)) #\\))))
                     (setq in-str? #f)))
          ((eq? c #\;) (setq in-cmt? #t))
          ((eq? c #\") (setq in-str? #t))
          ((or (eq? c #\() (eq? c #\[)) (setq depth (+ depth 1)))
          ((or (eq? c #\)) (eq? c #\])) (setq depth (max 0 (- depth 1))))))
      (setq i (+ i 1)))
    (* 2 depth)))

(define (%ide-spaces k)
  (let loop ((i 0) (s ""))
    (if (>= i k) s (loop (+ i 1) (string-append s " ")))))

(define (%ide-str-find hay needle start)
  (let ((hn (string-length hay)) (nn (string-length needle)))
    (cond
      ((= nn 0) -1)
      ((> (+ start nn) hn) -1)
      (else
       (let loop ((i start))
         (cond ((> (+ i nn) hn) -1)
               ((string=? (substring hay i (+ i nn)) needle) i)
               (else (loop (+ i 1)))))))))

(define (%ide-basename path)
  (if (not (string? path))
      "untitled.scm"
      (let loop ((i (- (string-length path) 1)))
        (cond ((< i 0) path)
              ((eq? (string-ref path i) #\/) (substring path (+ i 1) (string-length path)))
              (else (loop (- i 1)))))))

;; ==================== Autocomplete, Call-Tip & Live Code Cell Helpers ====================

(define (%ide-sym-char? c)
  (not (or (%ide-ws? c) (eq? c #\() (eq? c #\)) (eq? c #\[) (eq? c #\])
           (eq? c #\") (eq? c #\') (eq? c #\`) (eq? c #\,) (eq? c #\;))))

(define (%ide-token-before txt pos)
  "Return `(list start-idx end-idx token-str)` for the identifier immediately ending at `pos`."
  (let* ((n (string-length txt))
         (e (min pos n))
         (s (let lp ((i e))
              (if (and (> i 0) (%ide-sym-char? (string-ref txt (- i 1))))
                  (lp (- i 1))
                  i))))
    (list s e (substring txt s e))))

(define (%ide-enclosing-head txt pos)
  "Find the head operator symbol of the innermost `(...` enclosing `pos`, or `#f`."
  (let ((n (string-length txt))
        (i (- (min pos (string-length txt)) 1))
        (depth 0))
    (let lp ((k i) (d 0))
      (cond
        ((< k 0) #f)
        ((eq? (string-ref txt k) #\)) (lp (- k 1) (+ d 1)))
        ((eq? (string-ref txt k) #\()
         (if (= d 0)
             ;; Read symbol immediately after `(`
             (let* ((s (+ k 1))
                    (e (let rlp ((j s))
                         (if (and (< j n) (%ide-sym-char? (string-ref txt j))) (rlp (+ j 1)) j))))
               (if (> e s) (substring txt s e) #f))
             (lp (- k 1) (- d 1))))
        (else (lp (- k 1) d))))))

(define (%ide-first-line s)
  (if (not (string? s))
      ""
      (let ((nl (%ide-str-find s "\n" 0)))
        (if (>= nl 0) (substring s 0 nl) s))))

(define (%ide-lcp strs)
  "Compute longest common prefix of a non-empty list of strings."
  (if (null? strs)
      ""
      (let loop ((pref (car strs)) (xs (cdr strs)))
        (if (or (null? xs) (= (string-length pref) 0))
            pref
            (let* ((s (car xs))
                   (m (min (string-length pref) (string-length s)))
                   (k (let lp ((i 0))
                        (if (and (< i m) (eq? (string-ref pref i) (string-ref s i)))
                            (lp (+ i 1))
                            i))))
              (loop (substring pref 0 k) (cdr xs)))))))

(define (%ide-complete-candidates tok genv)
  "Return sorted list of completion strings for `tok` (supports global symbols, `obj.method`, and `mod.sym`)."
  (let ((dot (%ide-str-find tok "." 0)))
    (if (>= dot 1)
        ;; Dot completion: prefix before `.` is an object instance or module
        (let* ((lhs  (substring tok 0 dot))
               (rhs  (substring tok (+ dot 1) (string-length tok)))
               (rlen (string-length rhs))
               (val  (try (eval (string->symbol lhs) genv) (catch _ #f)))
               (names
                 (cond
                   ((instance? val)
                    (let ((cls (class-of val)))
                      (append (map symbol->string (class-methods cls))
                              (map symbol->string (class-fields cls)))))
                   ((module? val)
                    (map symbol->string (module-bindings val)))
                   (else '())))
               (hits (filter (lambda (nm)
                               (and (>= (string-length nm) rlen)
                                    (string=? (substring nm 0 rlen) rhs)))
                             names)))
          (map (lambda (nm) (string-append lhs "." nm)) hits))
        ;; Global symbol + special form completion
        (let* ((specials '("define" "define-class" "define-method" "define-macro" "define-native"
                           "define-native-autograd" "lambda" "let" "let*" "letrec" "cond" "case"
                           "when" "unless" "begin" "set!" "setq" "for" "for*" "while" "repeat"
                           "match" "match-lambda" "match-let" "import" "from-import" "no-grad"
                           "with-autocast" "try" "catch" "dwim" "define-dwim"))
               (tlen (string-length tok))
               (sp-hits (filter (lambda (s)
                                  (and (>= (string-length s) tlen)
                                       (string=? (substring s 0 tlen) tok)))
                                specials))
               (g-hits  (try (map (lambda (p) (string-append tok (symbol->string (car p))))
                                  (%global-symbols-with-prefix tok))
                             (catch _ '()))))
          (let lp ((xs (append sp-hits g-hits)) (acc '()))
            (cond ((null? xs) (reverse acc))
                  ((member (car xs) acc) (lp (cdr xs) acc))
                  (else (lp (cdr xs) (cons (car xs) acc)))))))))

(define (%ide-lookup-calltip tok genv)
  "Look up a concise 1-line docstring/signature for `tok` (or `#f`)."
  (if (or (not (string? tok)) (= (string-length tok) 0))
      #f
      (try
        (let ((dot (%ide-str-find tok "." 0)))
          (if (>= dot 1)
              (let* ((lhs (substring tok 0 dot))
                     (rhs (substring tok (+ dot 1) (string-length tok)))
                     (val (eval (string->symbol lhs) genv)))
                (cond
                  ((and (instance? val) (> (string-length rhs) 0))
                   (let ((d (try (eval (list 'doc (class-name (class-of val)) (string->symbol rhs)) genv)
                                 (catch _ #f))))
                     (if (and (string? d) (> (string-length d) 0))
                         (format "~a.~a — ~a" lhs rhs (%ide-first-line d))
                         (format "~a.~a (method of ~a)" lhs rhs (class-name (class-of val))))))
                  ((and (module? val) (> (string-length rhs) 0) (module-has? val (string->symbol rhs)))
                   (let ((d (try (doc (module-ref val (string->symbol rhs))) (catch _ #f))))
                     (if (and (string? d) (> (string-length d) 0))
                         (format "~a.~a — ~a" lhs rhs (%ide-first-line d))
                         #f)))
                  (else #f)))
              (let* ((sym (string->symbol tok))
                     (d   (try (eval (list 'doc sym) genv) (catch _ #f))))
                (if (and (string? d) (> (string-length d) 0))
                    (format "~a — ~a" tok (%ide-first-line d))
                    #f))))
        (catch _ #f))))

(define (%ide-cell-at txt pos)
  "Extract the `;; %%` code cell enclosing `pos` -> `(list title code-str)`.
If no `;; %%` markers exist, falls back to the entire buffer."
  (let* ((n (string-length txt))
         (is-marker? (lambda (ls)
                       (let ((le (%ide-line-end txt ls)))
                         (and (>= (- le ls) 5)
                              (string=? (substring txt ls (+ ls 5)) ";; %%")))))
         ;; Collect all marker line starts
         (markers
           (let loop ((i 0) (acc '()))
             (if (>= i n)
                 (reverse acc)
                 (let ((le (%ide-line-end txt i)))
                   (loop (+ le 1) (if (is-marker? i) (cons i acc) acc)))))))
    (if (null? markers)
        (list "buffer" txt)
        (let* ((prev-m (let lp ((ms markers) (best -1))
                         (cond ((null? ms) best)
                               ((<= (car ms) pos) (lp (cdr ms) (car ms)))
                               (else best))))
               (next-m (let lp ((ms markers))
                         (cond ((null? ms) n)
                               ((> (car ms) pos) (car ms))
                               (else (lp (cdr ms))))))
               (start  (if (< prev-m 0) 0 (+ (%ide-line-end txt prev-m) 1)))
               (title  (if (< prev-m 0)
                           "Cell 0"
                           (let* ((le (%ide-line-end txt prev-m))
                                  (raw (%ide-trim-ws (substring txt (+ prev-m 5) le))))
                             (if (> (string-length raw) 0) raw "Cell")))))
          (list title (substring txt (min start n) (min next-m n)))))))

;; ==================== Default Welcome Buffer ====================

(define *ide-welcome-code*
";; Welcome to the LiTorch IDE (written in LiTorch + Qt 6)!
;;
;; Shortcuts:
;;   EMACS mode    : C-f/b/n/p/a/e, M-f/b/</>, C-SPC (mark), C-k/w/y (kill/yank),
;;                   C-x C-e (eval sexp before cursor), C-c C-c (eval top-level form),
;;                   C-c C-l (run entire buffer), C-x C-s (save), C-x o (switch pane)
;;   STANDARD mode : Ctrl+S (save), Ctrl+O (open), Ctrl+F (find), F5 / Ctrl+Enter (run buffer),
;;                   Shift+Enter (eval sexp or selection), Ctrl+C/X/V/Z/Y
;;
;; Try placing your cursor after any form and pressing C-x C-e (Emacs) or Shift+Enter (Standard)!

(import \"nnlib\")

;; 1. Define a differentiable PyTorch Module right in LiTorch
(define-class TinyMLP (Module)
  (fields fc1 fc2)
  (constructor (in-dim hid-dim out-dim)
    (setq fc1 (Linear in-dim hid-dim)
          fc2 (Linear hid-dim out-dim)))
  (method (submodules) (list fc1 fc2))
  (method (forward x)
    (fc2 (nn-gelu (fc1 x)))))

;; 2. Train on synthetic data with Adam
(define (run-demo)
  (torch-manual-seed! 42)
  (let* ((net (TinyMLP 4 16 2))
         (opt (optim-adam (net 'parameters) 0.03))
         (x   (tensor-randn '(8 4)))
         (y   (tensor-randn '(8 2))))
    (for* (step 0 30)
      (optim-zero-grad! opt)
      (let ((loss (nn-mse-loss (net x) y)))
        (when (= (modulo step 10) 0)
          (println (format \"step ~a | loss = ~a\" step (loss 'item))))
        (loss 'backward!)
        (optim-step! opt)))
    (let ((final-loss (no-grad ((nn-mse-loss (net x) y) 'item))))
      (println (format \"Done! Final MSE loss = ~a\" final-loss))
      final-loss)))

(run-demo)
")

;; ==================== Color Themes & Preferences Definitions ====================

(define *ide-theme-names*
  '("One Dark" "Dracula" "Solarized Dark" "Monokai" "Gruvbox Dark" "Light (Emacs)"))

(define *ide-themes*
  (list
    (cons "One Dark"
      '((ui-bg "#1a1d24") (ui-fg "#d7dae0") (btn-bg "#262b36") (btn-border "#3a4152")
        (ed-bg "#1e222a") (ed-fg "#abb2bf") (repl-in-bg "#181b22") (sel-bg "#3e4451")
        (gutter-bg "#181c24") (gutter-border "#2c323f") (gutter-fg "#5c6370") (gutter-active "#e5c07b")
        (cur-line "#232834") (paren-bg "#2c4f5e") (paren-fg "#61efce")
        (mode-bg "#252b38") (mode-fg "#e5c07b") (repl-status-fg "#98c379")
        (syn-kw "#c678dd") (syn-builtin "#61afef") (syn-type "#e5c07b") (syn-num "#d19a66")
        (syn-sym "#56b6c2") (syn-colon "#e06c75") (syn-str "#98c379") (syn-cmt "#636d83")))
    (cons "Dracula"
      '((ui-bg "#21222c") (ui-fg "#f8f8f2") (btn-bg "#2d303e") (btn-border "#44475a")
        (ed-bg "#282a36") (ed-fg "#f8f8f2") (repl-in-bg "#21222c") (sel-bg "#44475a")
        (gutter-bg "#21222c") (gutter-border "#383a59") (gutter-fg "#6272a4") (gutter-active "#f1fa8c")
        (cur-line "#323544") (paren-bg "#44475a") (paren-fg "#50fa7b")
        (mode-bg "#2d303e") (mode-fg "#bd93f9") (repl-status-fg "#50fa7b")
        (syn-kw "#ff79c6") (syn-builtin "#8be9fd") (syn-type "#ffb86c") (syn-num "#bd93f9")
        (syn-sym "#8be9fd") (syn-colon "#ff5555") (syn-str "#f1fa8c") (syn-cmt "#6272a4")))
    (cons "Solarized Dark"
      '((ui-bg "#00212b") (ui-fg "#93a1a1") (btn-bg "#073642") (btn-border "#225360")
        (ed-bg "#002b36") (ed-fg "#839496") (repl-in-bg "#00212b") (sel-bg "#073642")
        (gutter-bg "#00212b") (gutter-border "#073642") (gutter-fg "#586e75") (gutter-active "#b58900")
        (cur-line "#073642") (paren-bg "#0e4b5a") (paren-fg "#2aa198")
        (mode-bg "#073642") (mode-fg "#b58900") (repl-status-fg "#859900")
        (syn-kw "#859900") (syn-builtin "#268bd2") (syn-type "#b58900") (syn-num "#d33682")
        (syn-sym "#2aa198") (syn-colon "#dc322f") (syn-str "#2aa198") (syn-cmt "#586e75")))
    (cons "Monokai"
      '((ui-bg "#1e1f1c") (ui-fg "#f8f8f2") (btn-bg "#2d2e27") (btn-border "#49483e")
        (ed-bg "#272822") (ed-fg "#f8f8f2") (repl-in-bg "#1e1f1c") (sel-bg "#49483e")
        (gutter-bg "#20211c") (gutter-border "#3e3d32") (gutter-fg "#75715e") (gutter-active "#e6db74")
        (cur-line "#33342c") (paren-bg "#49483e") (paren-fg "#a6e22e")
        (mode-bg "#2d2e27") (mode-fg "#e6db74") (repl-status-fg "#a6e22e")
        (syn-kw "#f92672") (syn-builtin "#66d9ef") (syn-type "#a6e22e") (syn-num "#ae81ff")
        (syn-sym "#fd971f") (syn-colon "#f92672") (syn-str "#e6db74") (syn-cmt "#75715e")))
    (cons "Gruvbox Dark"
      '((ui-bg "#1d2021") (ui-fg "#ebdbb2") (btn-bg "#32302f") (btn-border "#504945")
        (ed-bg "#282828") (ed-fg "#ebdbb2") (repl-in-bg "#1d2021") (sel-bg "#504945")
        (gutter-bg "#202020") (gutter-border "#3c3836") (gutter-fg "#7c6f64") (gutter-active "#fabd2f")
        (cur-line "#32302f") (paren-bg "#504945") (paren-fg "#8ec07c")
        (mode-bg "#32302f") (mode-fg "#fabd2f") (repl-status-fg "#b8bb26")
        (syn-kw "#fb4934") (syn-builtin "#83a598") (syn-type "#fabd2f") (syn-num "#d3869b")
        (syn-sym "#8ec07c") (syn-colon "#fe8019") (syn-str "#b8bb26") (syn-cmt "#928374")))
    (cons "Light (Emacs)"
      '((ui-bg "#eceff4") (ui-fg "#2e3440") (btn-bg "#e2e6ee") (btn-border "#b8c0ce")
        (ed-bg "#ffffff") (ed-fg "#24292e") (repl-in-bg "#f6f8fa") (sel-bg "#cce2ff")
        (gutter-bg "#f3f5f8") (gutter-border "#d8dee9") (gutter-fg "#7c8594") (gutter-active "#005cc5")
        (cur-line "#f0f4fa") (paren-bg "#b7e4c7") (paren-fg "#0b6e4f")
        (mode-bg "#dde3ec") (mode-fg "#1f2937") (repl-status-fg "#15803d")
        (syn-kw "#8839ef") (syn-builtin "#005cc5") (syn-type "#b07219") (syn-num "#d73a49")
        (syn-sym "#0f766e") (syn-colon "#c026d3") (syn-str "#22863a") (syn-cmt "#6a737d")))))

(define *ide-editor-color-specs*
  '((ed-bg         "Editor Background")
    (ed-fg         "Editor Text")
    (ui-bg         "Window Background")
    (gutter-bg     "Gutter Background")
    (gutter-fg     "Line Numbers")
    (cur-line      "Current Line")
    (sel-bg        "Selection")
    (paren-bg      "Matching Paren")))

(define *ide-syntax-color-specs*
  '((syn-kw        "Keywords")
    (syn-builtin   "Builtins / PyTorch")
    (syn-type      "Classes / Types")
    (syn-str       "Strings")
    (syn-num       "Numbers & Bools")
    (syn-sym       "Quoted Symbols")
    (syn-colon     "Meta-Commands")
    (syn-cmt       "Comments")))

(define (%ide-hex-digit? c)
  (let ((hex "0123456789abcdefABCDEF"))
    (let lp ((i 0))
      (cond ((>= i 22) #f)
            ((eq? (string-ref hex i) c) #t)
            (else (lp (+ i 1)))))))

(define (%ide-valid-hex? s)
  (and (string? s)
       (= (string-length s) 7)
       (eq? (string-ref s 0) #\#)
       (%ide-hex-digit? (string-ref s 1))
       (%ide-hex-digit? (string-ref s 2))
       (%ide-hex-digit? (string-ref s 3))
       (%ide-hex-digit? (string-ref s 4))
       (%ide-hex-digit? (string-ref s 5))
       (%ide-hex-digit? (string-ref s 6))))

(define (%ide-default-prefs-path)
  (let ((home (getenv "HOME")))
    (if (and (string? home) (> (string-length home) 0))
        (string-append home "/.litorch_ide_prefs.scm")
        ".litorch_ide_prefs.scm")))

(define (%ide-list-index lst target)
  (let loop ((xs lst) (i 0))
    (cond ((null? xs) -1)
          ((string=? (car xs) target) i)
          (else (loop (cdr xs) (+ i 1))))))

;; ==================== Multi-Language / Natural-Language -> LiTorch Translator ====================

(define *ide-translator-llm* #f
  "Optional custom LLM function `(lambda (prompt) -> litorch-code-string)` for the IDE Translator window. When `#f`, uses `lib/dwim.scm` (`agy` / `*dwim-backend*`).")

(define *ide-translator-modes*
  '("Auto-Detect"
    "Python / PyTorch (AST — Fast Offline)"
    "Natural Language (LLM / DWIM)"
    "Python / PyTorch (LLM / DWIM)"
    "C / C++ (LLM / DWIM)"
    "Julia (LLM / DWIM)"
    "MATLAB / Octave (LLM / DWIM)"
    "Rust / JS / Other (LLM / DWIM)"))

(define *ide-translator-samples*
  (list
    (list "PyTorch: MLP Module"
          "Python / PyTorch (AST — Fast Offline)"
"import torch
import torch.nn as nn

class ResidualMLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        return x + self.fc2(h)
")
    (list "PyTorch: Training Step"
          "Python / PyTorch (AST — Fast Offline)"
"import torch
import torch.nn as nn

def train_step(model, opt, x, y):
    opt.zero_grad()
    pred = model(x)
    loss = nn.functional.mse_loss(pred, y)
    loss.backward()
    opt.step()
    return loss.item()
")
    (list "Natural Language: ResNet Block"
          "Natural Language (LLM / DWIM)"
"Write a LiTorch Module subclass called ResBlock with two 3x3 Conv2d layers, BatchNorm2d, ReLU activations, and a residual skip connection."
)
    (list "C++: Dot Product Kernel"
          "C / C++ (LLM / DWIM)"
"double dot_product(const std::vector<double>& a, const std::vector<double>& b) {
    double acc = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}
")
    (list "Julia: Numerically Stable Softmax"
          "Julia (LLM / DWIM)"
"function stable_softmax(x)
    m = maximum(x)
    ex = exp.(x .- m)
    return ex ./ sum(ex)
end
")))

(define (%ide-trim-ws s)
  (let* ((n (string-length s))
         (a (let lp ((i 0)) (if (and (< i n) (%ide-ws? (string-ref s i))) (lp (+ i 1)) i)))
         (b (let lp ((i n)) (if (and (> i a) (%ide-ws? (string-ref s (- i 1)))) (lp (- i 1)) i))))
    (substring s a b)))

(define (%ide-contains-any? txt needles)
  (let loop ((xs needles))
    (cond ((null? xs) #f)
          ((>= (%ide-str-find txt (car xs) 0) 0) #t)
          (else (loop (cdr xs))))))

(define (%ide-looks-like-python? src)
  (and (not (%ide-contains-any? src '("#include" "std::" "void " "int main(" "fn main" "function " "console.log")))
       (%ide-contains-any? src
         '("def " "class " "import torch" "import nn" "from torch" "torch." "nn." "self." "elif " "range(" "super().__init__"))))

(define (%ide-ensure-translate-loaded!)
  (try torch->litorch
       (catch _ (import "translate"))))

(define (%ide-ensure-dwim-loaded!)
  (try %dwim-call-agy
       (catch _ (import "dwim"))))

(define (%ide-translate-via-llm src lang-label)
  (%ide-ensure-dwim-loaded!)
  (let* ((live-docs (%dwim-collect-live-docs src '()))
         (extra-ctx (if (and (string? *dwim-extra-context*) (> (string-length *dwim-extra-context*) 0))
                        (string-append "\nEXTRA CONTEXT:\n" *dwim-extra-context* "\n")
                        ""))
         (make-prompt
           (lambda (prev-err)
             (string-append
               "You are a LiTorch Scheme code translator and synthesizer inside the LiTorch IDE.\n"
               "CRITICAL RULES:\n"
               "- Do NOT use any tools, do NOT inspect files, and do NOT run commands.\n"
               "- Translate the input into clean, idiomatic, well-indented LiTorch Scheme code.\n"
               "- Preserve function/class definitions using `(define ...)` or `(define-class ...)`.\n"
               "- You may emit multiple top-level forms (e.g. `(import \"nnlib\")` followed by definitions) if appropriate.\n"
               "- Reply with ONLY valid LiTorch Scheme code — NO markdown code fences and NO prose explanation.\n\n"
               *dwim-litorch-reference*
               live-docs
               extra-ctx
               (format "\nSOURCE LANGUAGE / MODE: ~a\n" lang-label)
               "\nINPUT TO TRANSLATE:\n"
               src
               "\n"
               (if prev-err
                   (format "\nYour previous output failed to parse as LiTorch Scheme with error: ~a\nFix it and reply with ONLY valid LiTorch Scheme code.\n" prev-err)
                   ""))))
         (call-llm
           (lambda (prompt)
             (if (procedure? *ide-translator-llm*)
                 (*ide-translator-llm* prompt)
                 (%dwim-call-agy prompt *dwim-model* *dwim-effort* *dwim-timeout*)))))
    (let retry ((attempt 0) (prev-err #f))
      (let* ((raw  (call-llm (make-prompt prev-err)))
             (code (%ide-trim-ws (%dwim-extract-code raw)))
             (chk  (try (let ((fs (read-all-string code)))
                          (if (null? fs) (list #f "empty output") (list #t code)))
                        (catch err (list #f (format "~a" err))))))
        (if (car chk)
            (cadr chk)
            (if (< attempt 1)
                (retry (+ attempt 1) (cadr chk))
                (error (format "LLM translation produced invalid Scheme (~a):\n~a" (cadr chk) code))))))))

(define (%ide-translate-code src mode-str)
  "Translate `src` into LiTorch Scheme according to `mode-str`. Returns `(list ok? code-or-error engine-label)`."
  (let ((trimmed (%ide-trim-ws src)))
    (if (= (string-length trimmed) 0)
        (list #f "Please enter Python/PyTorch, natural language, or code to translate." "empty")
        (cond
          ((string=? mode-str "Python / PyTorch (AST — Fast Offline)")
           (try
             (begin
               (%ide-ensure-translate-loaded!)
               (list #t (torch->litorch trimmed) "Python/PyTorch AST"))
             (catch e
               (list #f (format "~a" e) "Python/PyTorch AST"))))

          ((string=? mode-str "Auto-Detect")
           (if (%ide-looks-like-python? trimmed)
               (try
                 (begin
                   (%ide-ensure-translate-loaded!)
                   (list #t (torch->litorch trimmed) "Auto -> Python/PyTorch AST"))
                 (catch _
                   (try
                     (list #t (%ide-translate-via-llm trimmed "Python / PyTorch") "Auto -> LLM/DWIM")
                     (catch e2
                       (list #f (format "~a" e2) "Auto -> LLM/DWIM")))))
               (try
                 (list #t (%ide-translate-via-llm trimmed "Auto-Detect (Natural Language or Code)") "Auto -> LLM/DWIM")
                 (catch e
                   (list #f (format "~a" e) "Auto -> LLM/DWIM")))))

          (else
           (try
             (list #t (%ide-translate-via-llm trimmed mode-str) (format "LLM/DWIM (~a)" mode-str))
             (catch e
               (list #f (format "~a" e) "LLM/DWIM"))))))))

;; ==================== Main LiTorchIDE Class ====================

(define-class LiTorchIDE ()
  "Full LiTorch IDE written in LiTorch (Qt 6) with Code Editor (Emacs, Standard & Vim modes), live REPL, Preferences panel, and multi-language Translator window."
  (fields
    (mode 'emacs)          ; 'emacs | 'standard | 'vim
    (current-file #f)
    (modified? #f)
    (mark-pos #f)          ; Emacs active mark offset (or #f)
    (kill-ring "")         ; Emacs kill-ring buffer
    (chord #f)             ; #f | 'cx | 'cc
    ;; Vim modal state
    (vim-state 'normal)    ; 'normal | 'insert | 'visual | 'cmd
    (vim-op #f)            ; #f | 'd | 'c | 'y | 'g | 'r | '> | '< | '= | 'leader
    (vim-count "")         ; numeric repeat prefix digits
    (vim-reg "")           ; yank/delete register
    (vim-reg-line? #f)     ; #t if register holds linewise text (yy/dd)
    (vim-vstart #f)        ; anchor offset in Visual mode
    (vim-vcur #f)          ; logical cursor offset in Visual mode
    (vim-vline? #f)        ; #t for linewise Visual (V)
    (vim-cmd "")           ; Ex command line buffer (`:` mode)
    (repl-history '())     ; list of past REPL input strings (newest first)
    (repl-hist-idx -1)
    ;; Appearance preferences
    (font-family "Monospace")
    (font-size 11)
    (theme-name "One Dark")
    colors                 ; dict of color-key -> "#rrggbb"
    (font-list '())
    ;; Main Widgets
    win root splitter
    editor repl-out repl-in
    cb-mode cb-examples ed-find
    btn-translate btn-inspect btn-cell btn-font-dec btn-font-inc btn-prefs lbl-font-size
    ed-hdr repl-lbl in-lbl lbl-calltip
    lbl-mode-line lbl-repl-status
    ;; Completion cycle state
    (comp-cands '())
    (comp-idx 0)
    (comp-start -1)
    (comp-end -1)
    ;; Preferences Panel Widgets
    (prefs-win #f)
    (prefs-cb-font #f)
    (prefs-sp-size #f)
    (prefs-cb-theme #f)
    (prefs-color-ui '())   ; list of (key swatch-btn hex-edit)
    (prefs-syncing? #f)
    ;; Optional Translator Window Widgets
    (tr-win #f)
    (tr-cb-mode #f)
    (tr-cb-sample #f)
    (tr-src #f)
    (tr-out #f)
    (tr-hdr-src #f)
    (tr-hdr-out #f)
    (tr-status #f)
    ;; Optional Visual Tensor / Plot / Memory Inspector Window
    (insp-win #f)
    (insp-expr #f)
    (insp-meta #f)
    (insp-canvas #f)
    (insp-status #f)
    (insp-last-expr ""))

  (constructor args
    "Create a LiTorchIDE: `(LiTorchIDE ['file path] ['mode 'emacs|'standard] ['load-prefs? #t|#f])`."
    (let ((init-file #f)
          (load-prefs? #t))
      (let loop ((xs args))
        (when (and (pair? xs) (pair? (cdr xs)))
          (cond ((eq? (car xs) 'file)        (setq init-file (cadr xs)))
                ((eq? (car xs) 'mode)        (setq mode (cadr xs)))
                ((eq? (car xs) 'load-prefs?) (setq load-prefs? (cadr xs))))
          (loop (cddr xs))))
      (setq colors (make-dict)
            font-list (qt-list-monospace-fonts))
      (self '%load-theme-dict! "One Dark")
      (when load-prefs?
        (let ((p (%ide-default-prefs-path)))
          (when (file-exists? p)
            (self 'load-preferences! p))))
      (self '%build-ui!)
      (self 'apply-preferences!)
      (if (and init-file (file-exists? init-file))
          (self 'open-file! init-file)
          (begin
            (editor.set-text! *ide-welcome-code*)
            (setq modified? #f)
            (self '%update-mode-line!)))
      (self '%repl-banner!)))

  ;; ==================== Mode Switching & Status ====================

  (method (set-mode! new-mode)
    "Switch editor keybinding mode between `'emacs`, `'standard`, and `'vim`."
    (setq mode new-mode
          chord #f
          mark-pos #f
          vim-state 'normal
          vim-op #f
          vim-count ""
          vim-vstart #f
          vim-vcur #f
          vim-vline? #f
          vim-cmd "")
    (when editor
      (editor.set-cursor-pos! (editor.cursor-pos) #f))
    (when cb-mode
      (cb-mode.set-current-index! (cond ((eq? mode 'emacs) 0)
                                        ((eq? mode 'standard) 1)
                                        (else 2))))
    (self '%update-mode-line!)
    self)

  (method (%update-mode-line! . rest)
    (let* ((msg  (if (pair? rest) (car rest) #f))
           (mtag (cond
                   ((eq? mode 'emacs) "EMACS")
                   ((eq? mode 'standard) "STD")
                   ((eq? vim-state 'insert) "VIM:INSERT")
                   ((eq? vim-state 'visual) (if vim-vline? "VIM:V-LINE" "VIM:VISUAL"))
                   ((eq? vim-state 'cmd) "VIM:CMD")
                   (else "VIM:NORMAL")))
           (fn   (%ide-basename current-file))
           (mod  (if modified? " *" ""))
           (ln   (editor.cursor-line))
           (col  (editor.cursor-col))
           (mk   (if mark-pos (format " | Mark:~a" mark-pos) ""))
           (vpend (if (eq? mode 'vim)
                      (let ((p (string-append vim-count
                                              (cond ((eq? vim-op 'd) "d")
                                                    ((eq? vim-op 'c) "c")
                                                    ((eq? vim-op 'y) "y")
                                                    ((eq? vim-op 'g) "g")
                                                    ((eq? vim-op 'r) "r")
                                                    ((eq? vim-op '>) ">")
                                                    ((eq? vim-op '<) "<")
                                                    ((eq? vim-op '=) "=")
                                                    ((eq? vim-op 'leader) "\\")
                                                    (else "")))))
                        (if (> (string-length p) 0) (string-append " | " p) ""))
                      ""))
           (ch   (cond ((eq? chord 'cx) " | C-x -")
                       ((eq? chord 'cc) " | C-c -")
                       (else vpend)))
           (extra (if msg (string-append "  |  " msg) "")))
      (when lbl-mode-line
        (if (and (eq? mode 'vim) (eq? vim-state 'cmd))
            (lbl-mode-line.set-text! (format " [VIM:CMD]  :~a_" vim-cmd))
            (lbl-mode-line.set-text!
              (format " [~a]  ~a~a   Ln ~a, Col ~a~a~a~a" mtag fn mod ln col mk ch extra))))))

  ;; ==================== File Operations ====================

  (method (new-file!)
    (setq current-file #f modified? #f mark-pos #f chord #f)
    (editor.set-text! ";; New LiTorch script\n\n")
    (editor.set-cursor-pos! (string-length (editor.text)))
    (self '%update-mode-line! "New buffer"))

  (method (open-file! path)
    (try
      (let ((txt (read-file path)))
        (editor.set-text! txt)
        (setq current-file path modified? #f mark-pos #f chord #f)
        (self '%update-mode-line! (format "Opened ~a" (%ide-basename path)))
        #t)
      (catch e
        (self '%update-mode-line! (format "Open error: ~a" e))
        #f)))

  (method (open-dialog!)
    (let ((p (win 'open-file-dialog "Open LiTorch File" "LiTorch (*.scm);;All Files (*)")))
      (when (and (string? p) (> (string-length p) 0))
        (self 'open-file! p))))

  (method (save-file! . rest)
    (let ((target (if (pair? rest) (car rest) current-file)))
      (if (and (string? target) (> (string-length target) 0))
          (try
            (begin
              (write-file target (editor.text))
              (setq current-file target modified? #f)
              (self '%update-mode-line! (format "Wrote ~a" (%ide-basename target)))
              #t)
            (catch e
              (self '%update-mode-line! (format "Save error: ~a" e))
              #f))
          (self 'save-as-dialog!))))

  (method (save-as-dialog!)
    (let ((p (win 'save-file-dialog "Save LiTorch File" "LiTorch (*.scm);;All Files (*)")))
      (when (and (string? p) (> (string-length p) 0))
        (self 'save-file! p))))

  (method (find-next! . rest)
    (let ((q (if (pair? rest) (car rest) (ed-find.text))))
      (when (and (string? q) (> (string-length q) 0))
        (let* ((txt (editor.text))
               (cur (editor.cursor-pos))
               (hit (%ide-str-find txt q cur))
               (hit2 (if (>= hit 0) hit (%ide-str-find txt q 0))))
          (if (>= hit2 0)
              (begin
                (editor.set-selection! hit2 (+ hit2 (string-length q)))
                (editor.set-focus!)
                (self '%update-mode-line! (format "Found ~s" q)))
              (self '%update-mode-line! (format "Not found: ~s" q)))))))

  ;; ==================== Lisp Indentation Helper ====================

  (method (%indent-current-line! ed)
    (let* ((txt  (ed 'text))
           (pos  (ed 'cursor-pos))
           (ls   (%ide-line-start txt pos))
           (le   (%ide-line-end txt pos))
           (ind  (%ide-compute-indent txt ls))
           ;; Find first non-space char on current line
           (fnws (let loop ((i ls))
                   (if (and (< i le) (or (eq? (string-ref txt i) #\space) (eq? (string-ref txt i) #\tab)))
                       (loop (+ i 1))
                       i))))
      (ed 'replace-range! ls fnws (%ide-spaces ind))
      (ed 'set-cursor-pos! (+ ls ind))))

  ;; ==================== Emacs & Standard Key Handlers ====================

  (method (%move-cursor-emacs! ed new-pos)
    (if mark-pos
        (ed 'set-selection! mark-pos new-pos)
        (ed 'set-cursor-pos! new-pos #f)))

  (method (%handle-editor-key ed key text ctrl? alt? shift? is-repl?)
    ;; Global quick-toggle Alt+E to cycle Emacs -> Standard -> Vim -> Emacs
    (cond
      ((and alt? (not ctrl?) (= key 69)) ; Alt-E
       (self 'set-mode! (cond ((eq? mode 'emacs) 'standard)
                              ((eq? mode 'standard) 'vim)
                              (else 'emacs)))
       #t)

      ;; F5 always runs the entire editor buffer
      ((= key *IDE-K-F5*)
       (self 'eval-buffer!)
       #t)

      ;; Font size zoom: Ctrl+= / Ctrl++ (increase), Ctrl+- (decrease), Ctrl+, (Preferences)
      ((and ctrl? (not alt?) (or (= key 61) (= key 43)))
       (self 'increase-font-size!)
       #t)
      ((and ctrl? (not alt?) (= key 45))
       (self 'decrease-font-size!)
       #t)
      ((and ctrl? (not alt?) (= key 44))
       (self 'open-preferences!)
       #t)
      ;; Ctrl+Shift+T: Open optional multi-language / NL -> LiTorch Translator window
      ((and ctrl? shift? (not alt?) (= key 84))
       (self 'open-translator!)
       #t)
      ;; Ctrl+Shift+I: Open Visual Tensor & Value Inspector window
      ((and ctrl? shift? (not alt?) (= key 73))
       (self 'open-inspector!)
       #t)
      ;; Ctrl+Shift+Enter: Run current `;; %%` code cell
      ((and ctrl? shift? (not alt?) (or (= key *IDE-K-RET*) (= key *IDE-K-ENTER*)) (not is-repl?))
       (self 'eval-cell!)
       #t)
      ;; Live Autocomplete: Alt+/ (all modes) or Ctrl+Space (Standard / Vim)
      ((or (and alt? (not ctrl?) (= key 47))
           (and ctrl? (not alt?) (not (eq? mode 'emacs)) (= key *IDE-K-SPACE*)))
       (self 'complete-at-cursor! ed)
       #t)

      ;; REPL-specific Return & History handling
      ((and is-repl? (or (= key *IDE-K-RET*) (= key *IDE-K-ENTER*)))
       (cond
         (shift? #f) ; Shift+Enter inserts newline in REPL input
         ((or ctrl? (%ide-parens-balanced? (ed 'text)))
          (self 'submit-repl-input!)
          #t)
         (else
          ;; Auto-indent newline when parens are unclosed
          (ed 'insert! "\n")
          (self '%indent-current-line! ed)
          #t)))

      ((and is-repl? (or (and (not ctrl?) (not alt?) (= key *IDE-K-UP*) (= (ed 'cursor-line) 1))
                         (and alt? (= key 80)))) ; Up at first line or M-p
       (self '%repl-history-step! 1)
       #t)
      ((and is-repl? (or (and (not ctrl?) (not alt?) (= key *IDE-K-DOWN*)
                              (= (%ide-line-end (ed 'text) (ed 'cursor-pos)) (string-length (ed 'text))))
                         (and alt? (= key 78)))) ; Down at last line or M-n
       (self '%repl-history-step! -1)
       #t)

      ;; ---- EMACS MODE ----
      ((eq? mode 'emacs)
       (self '%handle-emacs-key ed key text ctrl? alt? shift? is-repl?))

      ;; ---- VIM MODE ----
      ((and (eq? mode 'vim) (not is-repl?))
       (self '%handle-vim-key ed key text ctrl? alt? shift?))

      ;; ---- STANDARD / REGULAR MODE (and REPL input in Vim/Standard) ----
      (else
       (self '%handle-standard-key ed key text ctrl? alt? shift? is-repl?))))

  (method (%handle-standard-key ed key text ctrl? alt? shift? is-repl?)
    (cond
      ;; Ctrl+S -> Save
      ((and ctrl? (not alt?) (= key 83)) (self 'save-file!) #t)
      ;; Ctrl+O -> Open
      ((and ctrl? (not alt?) (= key 79)) (self 'open-dialog!) #t)
      ;; Ctrl+N -> New
      ((and ctrl? (not alt?) (= key 78)) (self 'new-file!) #t)
      ;; Ctrl+F -> Focus Find bar
      ((and ctrl? (not alt?) (= key 70)) (ed-find.set-focus!) #t)
      ;; Ctrl+Enter -> Run Buffer
      ((and ctrl? (or (= key *IDE-K-RET*) (= key *IDE-K-ENTER*)) (not is-repl?))
       (self 'eval-buffer!) #t)
      ;; Shift+Enter -> Eval selection or S-expr before cursor
      ((and shift? (or (= key *IDE-K-RET*) (= key *IDE-K-ENTER*)) (not is-repl?))
       (let ((sel (ed 'selected-text)))
         (if (> (string-length sel) 0)
             (self 'eval-code! sel "selection")
             (self 'eval-sexp-at-cursor!)))
       #t)
      ;; Tab -> Smart Lisp indentation
      ((and (= key *IDE-K-TAB*) (not ctrl?) (not alt?))
       (self '%indent-current-line! ed)
       #t)
      (else #f))) ; Let Qt handle standard typing, Ctrl+C/X/V/Z/Y/A, arrows, Shift-select!

  ;; ==================== Vim Modal Key Handler ====================

  (method (%vim-enter-normal! ed . rest)
    (let ((msg (if (pair? rest) (car rest) #f))
          (cur (or vim-vcur (ed 'cursor-pos))))
      (setq vim-state 'normal
            vim-op #f
            vim-count ""
            vim-vstart #f
            vim-vcur #f
            vim-vline? #f
            vim-cmd "")
      (ed 'set-cursor-pos! cur #f)
      (if msg
          (self '%update-mode-line! msg)
          (self '%update-mode-line!))))

  (method (%vim-move! ed new-pos)
    (let* ((txt (ed 'text))
           (n   (string-length txt))
           (p   (max 0 (min new-pos n))))
      (if (and (eq? vim-state 'visual) vim-vstart)
          (begin
            (setq vim-vcur p)
            (if vim-vline?
                (let* ((a (min vim-vstart p))
                       (b (max vim-vstart p))
                       (ls (%ide-line-start txt a))
                       (le (%ide-line-end txt b))
                       (end (if (< le n) (+ le 1) le)))
                  (if (>= p vim-vstart)
                      (ed 'set-selection! ls end)
                      (ed 'set-selection! end ls)))
                (let* ((lo (min vim-vstart p))
                       (hi (min n (+ (max vim-vstart p) 1))))
                  (if (>= p vim-vstart)
                      (ed 'set-selection! lo hi)
                      (ed 'set-selection! hi lo)))))
          (ed 'set-cursor-pos! p #f))))

  (method (%vim-apply-op! ed op a b linewise?)
    (let* ((txt (ed 'text))
           (n   (string-length txt))
           (lo  (max 0 (min a b)))
           (hi  (min n (max a b))))
      (when (< lo hi)
        (let ((seg (substring txt lo hi)))
          (cond
            ((eq? op 'y)
             (setq vim-reg seg vim-reg-line? linewise?)
             (ed 'set-cursor-pos! lo #f)
             (self '%update-mode-line! (format "Yanked ~a chars" (- hi lo))))
            ((eq? op 'd)
             (setq vim-reg seg vim-reg-line? linewise?)
             (ed 'replace-range! lo hi "")
             (self '%update-mode-line! (format "Deleted ~a chars" (- hi lo))))
            ((eq? op 'c)
             (setq vim-reg seg vim-reg-line? linewise?)
             (ed 'replace-range! lo hi "")
             (setq vim-state 'insert vim-op #f vim-count "")
             (self '%update-mode-line! "-- INSERT --")))))))

  (method (%vim-motion-target txt pos ch key cnt)
    "Compute `(list target-pos inclusive?)` for a Vim motion, or `#f` if not a motion."
    (let ((n (string-length txt))
          (repeat-fn (lambda (fn p k)
                       (let lp ((i k) (cur p))
                         (if (<= i 0) cur (lp (- i 1) (fn txt cur)))))))
      (cond
        ((or (string=? ch "h") (= key *IDE-K-LEFT*))
         (list (max 0 (- pos cnt)) #f))
        ((or (string=? ch "l") (= key *IDE-K-RIGHT*))
         (list (min n (+ pos cnt)) #f))
        ((or (string=? ch "j") (= key *IDE-K-DOWN*))
         (list (repeat-fn %ide-next-line-pos pos cnt) #f))
        ((or (string=? ch "k") (= key *IDE-K-UP*))
         (list (repeat-fn %ide-prev-line-pos pos cnt) #f))
        ((string=? ch "w")
         (list (repeat-fn %ide-vim-word-start pos cnt) #f))
        ((string=? ch "b")
         (list (repeat-fn %ide-word-backward pos cnt) #f))
        ((string=? ch "e")
         (list (repeat-fn %ide-vim-word-end pos cnt) #t))
        ((and (string=? ch "0") (= (string-length vim-count) 0))
         (list (%ide-line-start txt pos) #f))
        ((string=? ch "^")
         (list (%ide-first-nonws txt pos) #f))
        ((string=? ch "$")
         (list (%ide-line-end txt pos) #f))
        ((string=? ch "%")
         (list (%ide-vim-match-paren txt pos) #t))
        ((string=? ch "G")
         (if (> (string-length vim-count) 0)
             (list (%ide-line-offset txt cnt) #f)
             (list n #f)))
        (else #f))))

  (method (%vim-exec-ex! ed raw-cmd)
    (let ((cmd (%ide-trim-ws raw-cmd)))
      (self '%vim-enter-normal! ed)
      (cond
        ((= (string-length cmd) 0) #t)
        ((or (string=? cmd "w") (string=? cmd "write"))
         (self 'save-file!))
        ((and (> (string-length cmd) 2) (string=? (substring cmd 0 2) "w "))
         (self 'save-file! (%ide-trim-ws (substring cmd 2 (string-length cmd)))))
        ((or (string=? cmd "e") (string=? cmd "edit"))
         (self 'open-dialog!))
        ((and (> (string-length cmd) 2) (string=? (substring cmd 0 2) "e "))
         (self 'open-file! (%ide-trim-ws (substring cmd 2 (string-length cmd)))))
        ((or (string=? cmd "new") (string=? cmd "enew"))
         (self 'new-file!))
        ((or (string=? cmd "eval") (string=? cmd "run"))
         (self 'eval-buffer!))
        ((string=? cmd "sexp")
         (self 'eval-sexp-at-cursor!))
        ((string=? cmd "emacs")
         (self 'set-mode! 'emacs))
        ((or (string=? cmd "standard") (string=? cmd "std"))
         (self 'set-mode! 'standard))
        ((or (string=? cmd "prefs") (string=? cmd "preferences"))
         (self 'open-preferences!))
        ((or (string=? cmd "tr") (string=? cmd "translate"))
         (self 'open-translator!))
        ((and (> (string-length cmd) 6) (string=? (substring cmd 0 6) "theme "))
         (let ((tn (%ide-trim-ws (substring cmd 6 (string-length cmd)))))
           (unless (self 'set-theme! tn)
             (self '%update-mode-line! (format "Unknown theme: ~a" tn)))))
        ((or (string=? cmd "q") (string=? cmd "quit"))
         (self '%update-mode-line! "Use window close to exit IDE (or :new for fresh buffer)"))
        ((string=? cmd "clear")
         (self '%repl-banner!))
        ;; Pure digits -> jump to line number `:42`
        ((let ((n (string-length cmd)))
           (let lp ((i 0))
             (cond ((>= i n) #t)
                   ((>= (%ide-str-find "0123456789" (substring cmd i (+ i 1)) 0) 0) (lp (+ i 1)))
                   (else #f))))
         (let* ((ln  (%ide-digits-str->int cmd 1))
                (off (%ide-line-offset (ed 'text) ln)))
           (ed 'set-cursor-pos! off #f)
           (self '%update-mode-line! (format "Line ~a" ln))))
        (else
         (self '%update-mode-line! (format "Unknown Ex command: :~a" cmd))))))

  (method (%handle-vim-key ed key text ctrl? alt? shift?)
    ;; Ignore bare Shift/Ctrl/Alt modifier presses so chords/counts aren't disturbed
    (cond
      ((%ide-modifier-only-key? key) #t)

      ;; Escape or Ctrl+[ always returns to NORMAL mode
      ((or (= key *IDE-K-ESC*) (and ctrl? (not alt?) (= key 91)))
       (self '%vim-enter-normal! ed)
       #t)

      ;; ---- VIM COMMAND (`:`) SUB-MODE ----
      ((eq? vim-state 'cmd)
       (cond
         ((or (= key *IDE-K-RET*) (= key *IDE-K-ENTER*))
          (self '%vim-exec-ex! ed vim-cmd)
          #t)
         ((= key *IDE-K-BS*)
          (if (= (string-length vim-cmd) 0)
              (self '%vim-enter-normal! ed)
              (begin
                (setq vim-cmd (substring vim-cmd 0 (- (string-length vim-cmd) 1)))
                (self '%update-mode-line!)))
          #t)
         ((and (not ctrl?) (not alt?) (> (string-length text) 0))
          (setq vim-cmd (string-append vim-cmd text))
          (self '%update-mode-line!)
          #t)
         (else #t)))

      ;; ---- VIM INSERT SUB-MODE ----
      ((eq? vim-state 'insert)
       (cond
         ((and ctrl? (or (= key *IDE-K-RET*) (= key *IDE-K-ENTER*)))
          (self 'eval-buffer!) #t)
         ((and shift? (or (= key *IDE-K-RET*) (= key *IDE-K-ENTER*)))
          (let ((sel (ed 'selected-text)))
            (if (> (string-length sel) 0)
                (self 'eval-code! sel "selection")
                (self 'eval-sexp-at-cursor!)))
          #t)
         ((and (= key *IDE-K-TAB*) (not ctrl?) (not alt?))
          (self '%indent-current-line! ed) #t)
         (else #f))) ; Native Qt typing, Backspace, Enter, arrows, clipboard

      ;; ---- VIM NORMAL & VISUAL SUB-MODES ----
      (else
       (self '%handle-vim-normal-or-visual ed key text ctrl? alt? shift?))))

  (method (%handle-vim-normal-or-visual ed key text ctrl? alt? shift?)
    (let* ((txt (ed 'text))
           (n   (string-length txt))
           (pos (if (and (eq? vim-state 'visual) vim-vcur) vim-vcur (ed 'cursor-pos)))
           (ch  (if (and (not ctrl?) (not alt?) (> (string-length text) 0)) text ""))
           (cnt (%ide-digits-str->int vim-count 1)))
      (cond
        ;; Ctrl shortcuts in Normal/Visual
        ((and ctrl? (not alt?) (= key 82)) ; Ctrl+R -> Redo
         (ed 'redo!) (setq vim-op #f vim-count "") (self '%update-mode-line! "Redo") #t)
        ((and ctrl? (not alt?) (= key 68)) ; Ctrl+D -> Half-page down
         (self '%vim-move! ed (%ide-page-move txt pos (* 12 cnt))) (setq vim-count "") #t)
        ((and ctrl? (not alt?) (= key 85)) ; Ctrl+U -> Half-page up
         (self '%vim-move! ed (%ide-page-move txt pos (* -12 cnt))) (setq vim-count "") #t)
        ((and ctrl? (not alt?) (= key 70)) ; Ctrl+F -> Page down
         (self '%vim-move! ed (%ide-page-move txt pos (* 22 cnt))) (setq vim-count "") #t)
        ((and ctrl? (not alt?) (= key 66)) ; Ctrl+B -> Page up
         (self '%vim-move! ed (%ide-page-move txt pos (* -22 cnt))) (setq vim-count "") #t)
        ((and ctrl? (or (= key *IDE-K-RET*) (= key *IDE-K-ENTER*)))
         (self 'eval-buffer!) #t)
        ((and shift? (or (= key *IDE-K-RET*) (= key *IDE-K-ENTER*)))
         (self 'eval-region!) #t)

        ;; Pending `r` (replace single character)
        ((eq? vim-op 'r)
         (setq vim-op #f vim-count "")
         (when (and (> (string-length ch) 0) (< pos n) (not (eq? (string-ref txt pos) #\newline)))
           (ed 'replace-range! pos (+ pos 1) ch)
           (ed 'set-cursor-pos! pos #f))
         (self '%update-mode-line!)
         #t)

        ;; Pending `leader` (`\` or `,`) -> LiTorch Lisp eval & pane commands
        ((eq? vim-op 'leader)
         (setq vim-op #f vim-count "")
         (cond
           ((string=? ch "e") (self 'eval-sexp-at-cursor!))
           ((string=? ch "c") (self 'eval-top-form-at-cursor!))
           ((string=? ch "l") (self 'eval-buffer!))
           ((string=? ch "r") (self 'eval-region!))
           ((string=? ch "z") (self '%toggle-pane-focus! #f))
           ((string=? ch "w") (self 'save-file!))
           (else (self '%update-mode-line! "Unknown leader command")))
         #t)

        ;; Pending `g` prefix (`gg` -> line 1 / line N)
        ((eq? vim-op 'g)
         (let ((target-ln (if (> (string-length vim-count) 0) cnt 1)))
           (setq vim-op #f vim-count "")
           (cond
             ((string=? ch "g")
              (self '%vim-move! ed (%ide-line-offset txt target-ln))
              (self '%update-mode-line!))
             (else (self '%update-mode-line!))))
         #t)

        ;; Pending `>` / `<` / `=` indentation operators
        ((or (eq? vim-op '>) (eq? vim-op '<) (eq? vim-op '=))
         (let ((op vim-op))
           (setq vim-op #f vim-count "")
           (cond
             ((and (eq? op '>) (string=? ch ">"))
              (let ((ls (%ide-line-start txt pos)))
                (ed 'replace-range! ls ls "  ")
                (ed 'set-cursor-pos! (+ pos 2) #f)))
             ((and (eq? op '<) (string=? ch "<"))
              (let* ((ls (%ide-line-start txt pos))
                     (le (%ide-line-end txt pos))
                     (rem (let lp ((i ls) (k 0))
                            (if (and (< k 2) (< i le) (eq? (string-ref txt i) #\space))
                                (lp (+ i 1) (+ k 1)) k))))
                (when (> rem 0)
                  (ed 'replace-range! ls (+ ls rem) ""))))
             ((and (eq? op '=) (string=? ch "="))
              (self '%indent-current-line! ed)))
           (self '%update-mode-line!))
         #t)

        ;; Pending `d`, `c`, `y` operators
        ((or (eq? vim-op 'd) (eq? vim-op 'c) (eq? vim-op 'y))
         (let ((op vim-op))
           (cond
             ;; Digits after operator accumulate count (e.g. d2w, d3j)
             ((and (> (string-length ch) 0)
                   (>= (%ide-str-find "123456789" ch 0) 0))
              (setq vim-count (string-append vim-count ch))
              (self '%update-mode-line!)
              #t)
             ((and (string=? ch "0") (> (string-length vim-count) 0))
              (setq vim-count (string-append vim-count "0"))
              (self '%update-mode-line!)
              #t)
             ;; Doubled operator: dd, yy, cc
             ((or (and (eq? op 'd) (string=? ch "d"))
                  (and (eq? op 'y) (string=? ch "y"))
                  (and (eq? op 'c) (string=? ch "c")))
              (setq vim-op #f vim-count "")
              (if (eq? op 'c)
                  (let* ((ls (%ide-line-start txt pos))
                         (le (%ide-line-end txt pos)))
                    (setq vim-reg (substring txt ls le) vim-reg-line? #f)
                    (ed 'replace-range! ls le "")
                    (self '%indent-current-line! ed)
                    (setq vim-state 'insert)
                    (self '%update-mode-line! "-- INSERT --"))
                  (let ((rng (%ide-vim-lines-range txt pos cnt)))
                    (self '%vim-apply-op! ed op (car rng) (cadr rng) #t)))
              #t)
             ;; Operator + motion (dw, db, de, d$, d0, d^, d%, dG, etc.)
             (else
              (let ((m (self '%vim-motion-target txt pos ch key cnt)))
                (setq vim-op #f vim-count "")
                (if m
                    (let* ((tgt  (car m))
                           (inc? (cadr m))
                           (lo   (min pos tgt))
                           (hi   (max pos tgt))
                           (hi2  (if (and inc? (< hi n)) (+ hi 1) hi)))
                      (self '%vim-apply-op! ed op lo hi2 #f))
                    (self '%update-mode-line!)))
              #t))))

        ;; Numeric count digits (1-9, or 0 when count already started)
        ((and (eq? vim-state 'normal)
              (> (string-length ch) 0)
              (or (>= (%ide-str-find "123456789" ch 0) 0)
                  (and (string=? ch "0") (> (string-length vim-count) 0))))
         (setq vim-count (string-append vim-count ch))
         (self '%update-mode-line!)
         #t)

        ;; VISUAL-mode specific actions (d, x, y, c, s, =, Enter)
        ((and (eq? vim-state 'visual)
              (or (string=? ch "d") (string=? ch "x") (string=? ch "y")
                  (string=? ch "c") (string=? ch "s") (string=? ch "=")
                  (= key *IDE-K-RET*) (= key *IDE-K-ENTER*)))
         (let ((a (ed 'selection-start))
               (b (ed 'selection-end))
               (vl? vim-vline?))
           (cond
             ((or (= key *IDE-K-RET*) (= key *IDE-K-ENTER*))
              (self 'eval-region!)
              (self '%vim-enter-normal! ed))
             ((or (string=? ch "d") (string=? ch "x"))
              (self '%vim-apply-op! ed 'd a b vl?)
              (self '%vim-enter-normal! ed))
             ((string=? ch "y")
              (self '%vim-apply-op! ed 'y a b vl?)
              (self '%vim-enter-normal! ed))
             ((or (string=? ch "c") (string=? ch "s"))
              (self '%vim-apply-op! ed 'c a b vl?)
              (setq vim-vstart #f vim-vline? #f))
             ((string=? ch "=")
              (self '%indent-current-line! ed)
              (self '%vim-enter-normal! ed "Indented"))))
         #t)

        ;; Motions (shared by NORMAL & VISUAL)
        ((let ((m (self '%vim-motion-target txt pos ch key cnt)))
           (if m
               (begin
                 (setq vim-count "")
                 (self '%vim-move! ed (car m))
                 (self '%update-mode-line!)
                 #t)
               #f))
         #t)

        ;; Sub-mode & command triggers (NORMAL & VISUAL)
        ((string=? ch "v")
         (if (and (eq? vim-state 'visual) (not vim-vline?))
             (self '%vim-enter-normal! ed)
             (begin
               (setq vim-state 'visual vim-vline? #f vim-vstart pos vim-vcur pos vim-count "")
               (ed 'set-selection! pos (min n (+ pos 1)))
               (self '%update-mode-line! "-- VISUAL --")))
         #t)
        ((string=? ch "V")
         (if (and (eq? vim-state 'visual) vim-vline?)
             (self '%vim-enter-normal! ed)
             (let* ((ls (%ide-line-start txt pos))
                    (le (%ide-line-end txt pos))
                    (end (if (< le n) (+ le 1) le)))
               (setq vim-state 'visual vim-vline? #t vim-vstart ls vim-vcur pos vim-count "")
               (ed 'set-selection! ls end)
               (self '%update-mode-line! "-- VISUAL LINE --")))
         #t)
        ((string=? ch ":")
         (setq vim-state 'cmd vim-cmd "" vim-op #f vim-count "")
         (self '%update-mode-line!)
         #t)
        ((string=? ch "/")
         (setq vim-count "")
         (ed-find.set-focus!)
         #t)
        ((string=? ch "n")
         (setq vim-count "")
         (self 'find-next!)
         #t)

        ;; Entering INSERT mode (i, I, a, A, o, O, s, S)
        ((string=? ch "i")
         (setq vim-state 'insert vim-count "")
         (self '%update-mode-line! "-- INSERT --") #t)
        ((string=? ch "I")
         (setq vim-state 'insert vim-count "")
         (ed 'set-cursor-pos! (%ide-first-nonws txt pos) #f)
         (self '%update-mode-line! "-- INSERT --") #t)
        ((string=? ch "a")
         (setq vim-state 'insert vim-count "")
         (let ((le (%ide-line-end txt pos)))
           (ed 'set-cursor-pos! (min le (+ pos 1)) #f))
         (self '%update-mode-line! "-- INSERT --") #t)
        ((string=? ch "A")
         (setq vim-state 'insert vim-count "")
         (ed 'set-cursor-pos! (%ide-line-end txt pos) #f)
         (self '%update-mode-line! "-- INSERT --") #t)
        ((string=? ch "o")
         (setq vim-state 'insert vim-count "")
         (let ((le (%ide-line-end txt pos)))
           (ed 'set-cursor-pos! le #f)
           (ed 'insert! "\n")
           (self '%indent-current-line! ed))
         (self '%update-mode-line! "-- INSERT --") #t)
        ((string=? ch "O")
         (setq vim-state 'insert vim-count "")
         (let ((ls (%ide-line-start txt pos)))
           (ed 'set-cursor-pos! ls #f)
           (ed 'insert! "\n")
           (ed 'set-cursor-pos! ls #f)
           (self '%indent-current-line! ed))
         (self '%update-mode-line! "-- INSERT --") #t)
        ((string=? ch "s")
         (let ((end (min n (+ pos cnt))))
           (when (< pos end)
             (setq vim-reg (substring txt pos end) vim-reg-line? #f)
             (ed 'replace-range! pos end "")))
         (setq vim-state 'insert vim-count "")
         (self '%update-mode-line! "-- INSERT --") #t)
        ((string=? ch "S")
         (let ((ls (%ide-line-start txt pos)) (le (%ide-line-end txt pos)))
           (setq vim-reg (substring txt ls le) vim-reg-line? #f)
           (ed 'replace-range! ls le "")
           (self '%indent-current-line! ed))
         (setq vim-state 'insert vim-count "")
         (self '%update-mode-line! "-- INSERT --") #t)

        ;; Single-key Normal edits: x, X, D, C, Y, J, p, P, u
        ((string=? ch "x")
         (let* ((le (%ide-line-end txt pos))
                (end (min le (+ pos cnt))))
           (setq vim-count "")
           (when (< pos end)
             (setq vim-reg (substring txt pos end) vim-reg-line? #f)
             (ed 'replace-range! pos end "")))
         (self '%update-mode-line!) #t)
        ((string=? ch "X")
         (let* ((ls (%ide-line-start txt pos))
                (st (max ls (- pos cnt))))
           (setq vim-count "")
           (when (< st pos)
             (setq vim-reg (substring txt st pos) vim-reg-line? #f)
             (ed 'replace-range! st pos "")))
         (self '%update-mode-line!) #t)
        ((string=? ch "D")
         (setq vim-count "")
         (self '%vim-apply-op! ed 'd pos (%ide-line-end txt pos) #f) #t)
        ((string=? ch "C")
         (setq vim-count "")
         (self '%vim-apply-op! ed 'c pos (%ide-line-end txt pos) #f) #t)
        ((string=? ch "Y")
         (let ((rng (%ide-vim-lines-range txt pos cnt)))
           (setq vim-count "")
           (self '%vim-apply-op! ed 'y (car rng) (cadr rng) #t)) #t)
        ((string=? ch "J")
         (setq vim-count "")
         (let ((le (%ide-line-end txt pos)))
           (when (< le n)
             (let* ((nxt (+ le 1))
                    (fnws (%ide-first-nonws txt nxt)))
               (ed 'replace-range! le fnws " ")
               (ed 'set-cursor-pos! le #f))))
         (self '%update-mode-line!) #t)
        ((string=? ch "p")
         (setq vim-count "")
         (when (> (string-length vim-reg) 0)
           (if vim-reg-line?
               (let* ((le (%ide-line-end txt pos))
                      (body (if (and (> (string-length vim-reg) 0)
                                     (eq? (string-ref vim-reg (- (string-length vim-reg) 1)) #\newline))
                                (substring vim-reg 0 (- (string-length vim-reg) 1))
                                vim-reg)))
                 (ed 'set-cursor-pos! le #f)
                 (ed 'insert! (string-append "\n" body))
                 (ed 'set-cursor-pos! (+ le 1) #f))
               (let ((ins-pos (min (%ide-line-end txt pos) (+ pos 1))))
                 (ed 'set-cursor-pos! ins-pos #f)
                 (ed 'insert! vim-reg))))
         (self '%update-mode-line! "Pasted") #t)
        ((string=? ch "P")
         (setq vim-count "")
         (when (> (string-length vim-reg) 0)
           (if vim-reg-line?
               (let* ((ls (%ide-line-start txt pos))
                      (body (if (and (> (string-length vim-reg) 0)
                                     (eq? (string-ref vim-reg (- (string-length vim-reg) 1)) #\newline))
                                vim-reg
                                (string-append vim-reg "\n"))))
                 (ed 'set-cursor-pos! ls #f)
                 (ed 'insert! body)
                 (ed 'set-cursor-pos! ls #f))
               (ed 'insert! vim-reg)))
         (self '%update-mode-line! "Pasted") #t)
        ((string=? ch "u")
         (setq vim-count "")
         (ed 'undo!)
         (self '%update-mode-line! "Undo") #t)

        ;; Start operator-pending prefixes: d, c, y, g, r, >, <, =, \ or , (leader)
        ((string=? ch "d") (setq vim-op 'd) (self '%update-mode-line!) #t)
        ((string=? ch "c") (setq vim-op 'c) (self '%update-mode-line!) #t)
        ((string=? ch "y") (setq vim-op 'y) (self '%update-mode-line!) #t)
        ((string=? ch "g") (setq vim-op 'g) (self '%update-mode-line!) #t)
        ((string=? ch "r") (setq vim-op 'r) (self '%update-mode-line!) #t)
        ((string=? ch ">") (setq vim-op '>) (self '%update-mode-line!) #t)
        ((string=? ch "<") (setq vim-op '<) (self '%update-mode-line!) #t)
        ((string=? ch "=") (setq vim-op '=) (self '%update-mode-line!) #t)
        ((or (string=? ch "\\") (string=? ch ","))
         (setq vim-op 'leader) (self '%update-mode-line!) #t)

        ;; Consume unbound keys in Normal/Visual mode so typing never corrupts buffer!
        (else #t))))

  (method (%handle-emacs-key ed key text ctrl? alt? shift? is-repl?)
    ;; 1. Handle active two-key chords (`C-x ...` and `C-c ...`)
    (cond
      ((eq? chord 'cx)
       (setq chord #f)
       (cond
         ((and ctrl? (= key 71)) (self '%update-mode-line! "Quit") #t) ; C-x C-g
         ((and ctrl? (= key 83)) (self 'save-file!) #t)               ; C-x C-s
         ((and ctrl? (= key 70)) (self 'open-dialog!) #t)             ; C-x C-f
         ((and ctrl? (= key 69)) (self 'eval-sexp-at-cursor!) #t)     ; C-x C-e
         ((and (not ctrl?) (= key 72))                                ; C-x h (mark whole buffer)
          (ed 'select-all!) (self '%update-mode-line! "Marked whole buffer") #t)
         ((and (not ctrl?) (= key 85)) (ed 'undo!) (self '%update-mode-line! "Undo") #t) ; C-x u
         ((and (not ctrl?) (= key 79)) (self '%toggle-pane-focus! is-repl?) #t)          ; C-x o
         ((and (not ctrl?) (= key 75)) (self 'new-file!) #t)                             ; C-x k
         (else (self '%update-mode-line! "Unknown C-x chord") #t)))

      ((eq? chord 'cc)
       (setq chord #f)
       (cond
         ((and ctrl? (= key 71)) (self '%update-mode-line! "Quit") #t)  ; C-c C-g
         ((and ctrl? (= key 67)) (self 'eval-top-form-at-cursor!) #t)   ; C-c C-c
         ((and ctrl? (= key 76)) (self 'eval-buffer!) #t)               ; C-c C-l
         ((and ctrl? (= key 82)) (self 'eval-region!) #t)               ; C-c C-r
         ((and ctrl? (= key 90)) (self '%toggle-pane-focus! is-repl?) #t) ; C-c C-z
         (else (self '%update-mode-line! "Unknown C-c chord") #t)))

      ;; 2. Prefix keys: C-x and C-c
      ((and ctrl? (not alt?) (= key 88)) ; C-x
       (setq chord 'cx) (self '%update-mode-line!) #t)
      ((and ctrl? (not alt?) (= key 67)) ; C-c
       (setq chord 'cc) (self '%update-mode-line!) #t)

      ;; 3. C-g: keyboard-quit (cancel mark & selection)
      ((and ctrl? (not alt?) (= key 71))
       (setq mark-pos #f chord #f)
       (ed 'set-cursor-pos! (ed 'cursor-pos) #f)
       (self '%update-mode-line! "Quit")
       #t)

      ;; 4. C-SPC: set mark
      ((and ctrl? (not alt?) (= key *IDE-K-SPACE*))
       (setq mark-pos (ed 'cursor-pos))
       (self '%update-mode-line! "Mark set")
       #t)

      ;; 5. Navigation: C-f, C-b, C-n, C-p, C-a, C-e, C-v
      ((and ctrl? (not alt?) (= key 70)) ; C-f
       (self '%move-cursor-emacs! ed (+ (ed 'cursor-pos) 1)) #t)
      ((and ctrl? (not alt?) (= key 66)) ; C-b
       (self '%move-cursor-emacs! ed (- (ed 'cursor-pos) 1)) #t)
      ((and ctrl? (not alt?) (= key 78)) ; C-n
       (self '%move-cursor-emacs! ed (%ide-next-line-pos (ed 'text) (ed 'cursor-pos))) #t)
      ((and ctrl? (not alt?) (= key 80)) ; C-p
       (self '%move-cursor-emacs! ed (%ide-prev-line-pos (ed 'text) (ed 'cursor-pos))) #t)
      ((and ctrl? (not alt?) (= key 65)) ; C-a
       (self '%move-cursor-emacs! ed (%ide-line-start (ed 'text) (ed 'cursor-pos))) #t)
      ((and ctrl? (not alt?) (= key 69)) ; C-e
       (self '%move-cursor-emacs! ed (%ide-line-end (ed 'text) (ed 'cursor-pos))) #t)
      ((and ctrl? (not alt?) (= key 86)) ; C-v (page down)
       (self '%move-cursor-emacs! ed (%ide-page-move (ed 'text) (ed 'cursor-pos) 18)) #t)

      ;; 6. Meta (Alt) navigation & kill-ring copy: M-f, M-b, M-v, M-<, M->, M-w
      ((and alt? (not ctrl?) (= key 70)) ; M-f
       (self '%move-cursor-emacs! ed (%ide-word-forward (ed 'text) (ed 'cursor-pos))) #t)
      ((and alt? (not ctrl?) (= key 66)) ; M-b
       (self '%move-cursor-emacs! ed (%ide-word-backward (ed 'text) (ed 'cursor-pos))) #t)
      ((and alt? (not ctrl?) (= key 86)) ; M-v (page up)
       (self '%move-cursor-emacs! ed (%ide-page-move (ed 'text) (ed 'cursor-pos) -18)) #t)
      ((and alt? (not ctrl?) (= key 60)) ; M-< (beginning of buffer)
       (self '%move-cursor-emacs! ed 0) #t)
      ((and alt? (not ctrl?) (= key 62)) ; M-> (end of buffer)
       (self '%move-cursor-emacs! ed (string-length (ed 'text))) #t)
      ((and alt? (not ctrl?) (= key 87)) ; M-w (copy region to kill-ring)
       (let* ((a (ed 'selection-start)) (b (ed 'selection-end)) (txt (ed 'text)))
         (when (< a b)
           (setq kill-ring (substring txt a b) mark-pos #f)
           (ed 'copy!)
           (ed 'set-cursor-pos! (ed 'cursor-pos) #f)
           (self '%update-mode-line! (format "Saved ~a chars to kill-ring" (- b a)))))
       #t)

      ;; 7. S-expression navigation: C-M-f / C-M-b
      ((and ctrl? alt? (= key 70)) ; C-M-f
       (let* ((txt (ed 'text)) (p (ed 'cursor-pos)) (n (string-length txt)))
         (while (and (< p n) (%ide-ws? (string-ref txt p))) (setq p (+ p 1)))
         (when (< p n)
           (let ((c (string-ref txt p)))
             (if (or (eq? c #\() (eq? c #\[))
                 (let ((cl (%ide-find-close-paren txt p)))
                   (when (>= cl 0) (self '%move-cursor-emacs! ed (+ cl 1))))
                 (self '%move-cursor-emacs! ed (%ide-word-forward txt p))))))
       #t)
      ((and ctrl? alt? (= key 66)) ; C-M-b
       (let* ((txt (ed 'text)) (p (- (ed 'cursor-pos) 1)))
         (while (and (>= p 0) (%ide-ws? (string-ref txt p))) (setq p (- p 1)))
         (when (>= p 0)
           (let ((c (string-ref txt p)))
             (if (or (eq? c #\)) (eq? c #\]))
                 (let ((op (%ide-find-open-paren txt p)))
                   (when (>= op 0) (self '%move-cursor-emacs! ed op)))
                 (self '%move-cursor-emacs! ed (%ide-word-backward txt (+ p 1)))))))
       #t)

      ;; 8. Editing: C-d, C-k, C-w, C-y, C-/ (or C-_), C-t, C-s, Tab
      ((and ctrl? (not alt?) (= key 68)) ; C-d (delete forward char)
       (let ((p (ed 'cursor-pos)) (n (string-length (ed 'text))))
         (when (< p n) (ed 'replace-range! p (+ p 1) "")))
       #t)
      ((and ctrl? (not alt?) (= key 75)) ; C-k (kill to end of line)
       (let* ((txt (ed 'text)) (p (ed 'cursor-pos)) (le (%ide-line-end txt p)) (n (string-length txt)))
         (let ((end (if (and (= p le) (< le n)) (+ le 1) le)))
           (when (> end p)
             (setq kill-ring (substring txt p end) mark-pos #f)
             (ed 'replace-range! p end "")
             (self '%update-mode-line! "Killed line"))))
       #t)
      ((and ctrl? (not alt?) (= key 87)) ; C-w (kill region)
       (let* ((a (ed 'selection-start)) (b (ed 'selection-end)) (txt (ed 'text)))
         (when (< a b)
           (setq kill-ring (substring txt a b) mark-pos #f)
           (ed 'replace-range! a b "")
           (self '%update-mode-line! (format "Killed ~a chars" (- b a)))))
       #t)
      ((and ctrl? (not alt?) (= key 89)) ; C-y (yank from kill-ring)
       (when (> (string-length kill-ring) 0)
         (setq mark-pos #f)
         (ed 'insert! kill-ring)
         (self '%update-mode-line! "Yanked"))
       #t)
      ((and ctrl? (not alt?) (or (= key 47) (= key 95))) ; C-/ or C-_ (undo)
       (ed 'undo!) (self '%update-mode-line! "Undo") #t)
      ((and ctrl? (not alt?) (= key 84)) ; C-t (transpose chars)
       (let* ((txt (ed 'text)) (p (ed 'cursor-pos)) (n (string-length txt)))
         (when (and (>= p 1) (< p n))
           (let ((c1 (substring txt (- p 1) p))
                 (c2 (substring txt p (+ p 1))))
             (ed 'replace-range! (- p 1) (+ p 1) (string-append c2 c1)))))
       #t)
      ((and ctrl? (not alt?) (or (= key 83) (= key 82))) ; C-s / C-r (search)
       (ed-find.set-focus!) #t)
      ((and (= key *IDE-K-TAB*) (not ctrl?) (not alt?))
       (self '%indent-current-line! ed) #t)
      (else #f)))

  (method (%toggle-pane-focus! from-repl?)
    (if from-repl?
        (begin (editor.set-focus!) (self '%update-mode-line! "Focus: Editor"))
        (begin (repl-in.set-focus!) (self '%update-mode-line! "Focus: REPL"))))

  ;; ==================== Live Evaluation & REPL Engine ====================

  (method (%repl-append! text)
    (repl-out.append! text)
    (repl-out.scroll-to-bottom!))

  (method (%repl-banner!)
    (repl-out.clear!)
    (self '%repl-append! ";; LiTorch IDE Interactive REPL")
    (self '%repl-append! ";; Meta-commands: :help  :p <obj>  :gc  :emacs  :standard  :clear")
    (self '%repl-append! ";; Editor eval:   C-x C-e / Shift+Enter (sexp) | C-c C-c (top form) | F5 / C-c C-l (buffer)\n"))

  (method (%repl-history-step! delta)
    (when (pair? repl-history)
      (let* ((max-i (- (length repl-history) 1))
             (nxt   (max -1 (min max-i (+ repl-hist-idx delta)))))
        (setq repl-hist-idx nxt)
        (if (< nxt 0)
            (repl-in.set-text! "")
            (begin
              (repl-in.set-text! (list-ref repl-history nxt))
              (repl-in.set-cursor-pos! (string-length (repl-in.text))))))))

  (method (eval-code! code label)
    "Evaluate one or more LiTorch expressions from `code`, capturing stdout & showing result in the REPL pane."
    (let* ((len (string-length code))
           (s0  (let lp ((i 0)) (if (and (< i len) (%ide-ws? (string-ref code i))) (lp (+ i 1)) i)))
           (s1  (let lp ((i len)) (if (and (> i s0) (%ide-ws? (string-ref code (- i 1)))) (lp (- i 1)) i)))
           (trimmed (substring code s0 s1)))
      (when (> (string-length trimmed) 0)
        (let ((nlines (let lp ((i 0) (c 1))
                        (if (>= i (string-length trimmed)) c
                            (lp (+ i 1) (if (eq? (string-ref trimmed i) #\newline) (+ c 1) c))))))
          (if (> nlines 8)
              (self '%repl-append! (format ";; --- Evaluating ~a (~a lines) ---" label nlines))
              (self '%repl-append! (format "litorch> ~a" trimmed)))))
      (cond
        ((= (string-length trimmed) 0) '())
        ((or (string=? trimmed ":clear") (string=? trimmed ":cls"))
         (self '%repl-banner!)
         '())
        ((string=? trimmed ":emacs")
         (self 'set-mode! 'emacs)
         (self '%repl-append! "=> Switched editor to EMACS mode\n")
         'emacs)
        ((or (string=? trimmed ":standard") (string=? trimmed ":std"))
         (self 'set-mode! 'standard)
         (self '%repl-append! "=> Switched editor to STANDARD mode\n")
         'standard)
        ((string=? trimmed ":vim")
         (self 'set-mode! 'vim)
         (self '%repl-append! "=> Switched editor to VIM mode (NORMAL)\n")
         'vim)
        ((string=? trimmed ":gc")
         (let ((res (qt-capture-stdout-call (lambda () (gc-stats)))))
           (self '%repl-append! (format "=> ~a\n" (cadr res)))
           (cadr res)))
        ((or (string=? trimmed ":prefs") (string=? trimmed ":preferences"))
         (self 'open-preferences!)
         (self '%repl-append! "=> Opened Preferences panel\n")
         #t)
        ((or (string=? trimmed ":translate") (string=? trimmed ":tr"))
         (self 'open-translator!)
         (self '%repl-append! "=> Opened Translator window\n")
         #t)
        ((or (string=? trimmed ":inspect") (string=? trimmed ":inspector"))
         (self 'open-inspector!)
         (self '%repl-append! "=> Opened Visual Inspector window\n")
         #t)
        ((and (> (string-length trimmed) 9) (string=? (substring trimmed 0 9) ":inspect "))
         (let ((expr-s (substring trimmed 9 (string-length trimmed))))
           (self 'open-inspector!)
           (self 'inspect-expr! expr-s)
           (self '%repl-append! (format "=> Inspected ~a\n" expr-s))
           #t))
        ((and (> (string-length trimmed) 6) (string=? (substring trimmed 0 6) ":plot "))
         (let ((expr-s (substring trimmed 6 (string-length trimmed))))
           (self 'open-inspector!)
           (self 'plot-expr! expr-s)
           (self '%repl-append! (format "=> Plotted ~a\n" expr-s))
           #t))
        ((string=? trimmed ":cell")
         (self 'eval-cell!))
        ((and (> (string-length trimmed) 7) (string=? (substring trimmed 0 7) ":theme "))
         (let ((tn (substring trimmed 7 (string-length trimmed))))
           (if (self 'set-theme! tn)
               (begin (self '%repl-append! (format "=> Applied theme: ~a\n" tn)) tn)
               (begin (self '%repl-append! (format "Unknown theme ~s. Available: ~a\n" tn *ide-theme-names*)) #f))))
        ((or (string=? trimmed ":help") (string=? trimmed ":h"))
         (self '%repl-append!
               ";; LiTorch IDE Quick Reference:\n;;   EMACS: C-f/b/n/p/a/e, M-f/b/</>, C-SPC, C-k/w/y, C-x C-e (eval sexp),\n;;          C-c C-c (eval top form), C-c C-l (run buffer), C-x C-s (save), C-x o (switch pane)\n;;   VIM:   h/j/k/l, w/b/e, 0/^/$, gg/G, %, i/I/a/A/o/O, v/V, dd/yy/cc/dw/p/P/u/C-r,\n;;          \\e (eval sexp), \\c (top form), \\l (buffer), :w/:run/:<line>, Esc -> NORMAL\n;;   STD:   Ctrl+S/O/N/F/C/X/V/Z/Y/A, Shift+Enter (eval sexp), F5/Ctrl+Enter (run buffer)\n;;   TOOLS: Alt+E (cycle mode), Ctrl+=/- (font), Ctrl+, (:prefs), Ctrl+Shift+T (:translate)\n;;   REPL:  :h <sym>, :p <expr>, :gc, :emacs, :standard, :vim, :prefs, :translate, :theme <name>, :clear\n")
         #t)
        ((or (and (> (string-length trimmed) 3) (string=? (substring trimmed 0 3) ":h "))
             (and (> (string-length trimmed) 6) (string=? (substring trimmed 0 6) ":help ")))
         (let* ((arg-str (if (string=? (substring trimmed 0 3) ":h ")
                             (substring trimmed 3 (string-length trimmed))
                             (substring trimmed 6 (string-length trimmed))))
                (genv (qt-global-env))
                (res (qt-capture-stdout-call
                       (lambda ()
                         (let ((forms (read-all-string (string-append "(help " arg-str ")"))))
                           (when (pair? forms)
                             (eval (car forms) genv)))))))
           (let ((out (caddr res)))
             (when (> (string-length out) 0)
               (let ((olen (string-length out)))
                 (self '%repl-append! (if (eq? (string-ref out (- olen 1)) #\newline)
                                          (substring out 0 (- olen 1))
                                          out)))))
           (unless (car res)
             (self '%repl-append! (format "Error: ~a" (cadr res))))
           (self '%repl-append! "")
           (cadr res)))
        ((and (> (string-length trimmed) 3) (string=? (substring trimmed 0 3) ":p "))
         (let* ((expr-str (substring trimmed 3 (string-length trimmed)))
                (genv (qt-global-env))
                (res (qt-capture-stdout-call
                       (lambda ()
                         (let ((forms (read-all-string expr-str)))
                           (when (pair? forms)
                             (pretty (eval (car forms) genv))))))))
           (let ((out (caddr res)))
             (when (> (string-length out) 0)
               (let ((olen (string-length out)))
                 (self '%repl-append! (if (eq? (string-ref out (- olen 1)) #\newline)
                                          (substring out 0 (- olen 1))
                                          out)))))
           (unless (car res)
             (self '%repl-append! (format "Error: ~a" (cadr res))))
           (self '%repl-append! "")
           (cadr res)))
        (else
         (let* ((t0   (time-ms))
                (genv (qt-global-env))
                (res  (qt-capture-stdout-call
                        (lambda ()
                          (let ((forms (read-all-string trimmed)))
                            (let loop ((fs forms) (last '()))
                              (if (null? fs)
                                  last
                                  (loop (cdr fs) (eval (car fs) genv))))))))
                (dt  (/ (round (* (- (time-ms) t0) 10.0)) 10.0))
                (ok? (car res))
                (val (cadr res))
                (out (caddr res)))
           (when (> (string-length out) 0)
             (let ((olen (string-length out)))
               (self '%repl-append! (if (eq? (string-ref out (- olen 1)) #\newline)
                                        (substring out 0 (- olen 1))
                                        out))))
           (if ok?
               (begin
                 (self '%repl-append! (format "=> ~a\n" val))
                 (when lbl-repl-status
                   (lbl-repl-status.set-text! (format "OK (~a) in ~a ms" label dt)))
                 val)
               (begin
                 (self '%repl-append! (format "Error (~a): ~a\n" label val))
                 (when lbl-repl-status
                   (lbl-repl-status.set-text! (format "Error in ~a" label)))
                 #f)))))))

  (method (eval-sexp-at-cursor!)
    (let ((sx (%ide-sexp-before (editor.text) (editor.cursor-pos))))
      (if sx
          (self 'eval-code! sx "sexp")
          (self '%update-mode-line! "No S-expression before cursor"))))

  (method (eval-top-form-at-cursor!)
    (let ((tf (%ide-top-form-at (editor.text) (editor.cursor-pos))))
      (if tf
          (self 'eval-code! tf "defun")
          (self '%update-mode-line! "No top-level form at cursor"))))

  (method (eval-region!)
    (let ((sel (editor.selected-text)))
      (if (> (string-length sel) 0)
          (self 'eval-code! sel "region")
          (self 'eval-sexp-at-cursor!))))

  (method (eval-buffer!)
    (self 'eval-code! (editor.text) (%ide-basename current-file)))

  (method (submit-repl-input!)
    (let ((txt (repl-in.text)))
      (when (> (string-length txt) 0)
        (setq repl-history (cons txt repl-history)
              repl-hist-idx -1)
        (repl-in.clear!)
        (self 'eval-code! txt "REPL"))))

  ;; ==================== Preferences, Themes, Fonts & Colors ====================

  (method (%color key)
    (dict-ref colors key "#1e222a"))

  (method (%load-theme-dict! tname)
    (let ((entry (assoc tname *ide-themes*)))
      (if entry
          (begin
            (setq theme-name tname)
            (for-each (lambda (kv) (dict-set! colors (car kv) (cadr kv))) (cdr entry))
            #t)
          #f)))

  (method (set-font-size! pt)
    "Set editor & REPL font size in points (clamped 6..32) and apply immediately."
    (setq font-size (max 6 (min 32 (inexact->exact (round pt)))))
    (self 'apply-preferences!)
    self)

  (method (increase-font-size! . rest)
    "Increase editor & REPL font size by delta (default 1 pt)."
    (let ((d (if (pair? rest) (car rest) 1)))
      (self 'set-font-size! (+ font-size d))))

  (method (decrease-font-size! . rest)
    "Decrease editor & REPL font size by delta (default 1 pt)."
    (let ((d (if (pair? rest) (car rest) 1)))
      (self 'set-font-size! (- font-size d))))

  (method (set-font! fam . rest)
    "Set monospace font family and optional point size, applying live."
    (when (and (string? fam) (> (string-length fam) 0))
      (setq font-family fam))
    (when (pair? rest)
      (setq font-size (max 6 (min 32 (inexact->exact (round (car rest)))))))
    (self 'apply-preferences!)
    self)

  (method (set-theme! tname)
    "Apply a built-in color theme preset live (`One Dark`, `Dracula`, `Solarized Dark`, `Monokai`, `Gruvbox Dark`, `Light (Emacs)`)."
    (if (self '%load-theme-dict! tname)
        (begin
          (self 'apply-preferences!)
          (self '%update-mode-line! (format "Theme: ~a" tname))
          #t)
        #f))

  (method (set-color! key hex)
    "Set an individual IDE or syntax color key (e.g. `'ed-bg`, `'syn-kw`) to a `#RRGGBB` hex string live."
    (if (%ide-valid-hex? hex)
        (begin
          (dict-set! colors key hex)
          (setq theme-name "Custom")
          (self 'apply-preferences!)
          #t)
        #f))

  (method (reset-preferences!)
    "Restore default font (`Monospace` 11pt) and `One Dark` color theme."
    (setq font-family "Monospace"
          font-size 11)
    (self '%load-theme-dict! "One Dark")
    (self 'apply-preferences!)
    (self '%update-mode-line! "Preferences reset to defaults")
    self)

  (method (save-preferences! . rest)
    "Save font, font size, theme, and color preferences as S-expressions to disk."
    (let ((path (if (pair? rest) (car rest) (%ide-default-prefs-path))))
      (try
        (let* ((c-lines
                 (map (lambda (k) (format "    (~a ~s)" k (dict-ref colors k)))
                      (dict-keys colors)))
               (body (string-append
                       ";; LiTorch IDE saved preferences\n"
                       "(\n"
                       (format "  (font-family ~s)\n" font-family)
                       (format "  (font-size ~a)\n" font-size)
                       (format "  (theme ~s)\n" theme-name)
                       "  (colors\n"
                       (string-join c-lines "\n")
                       "\n  )\n)\n")))
          (write-file path body)
          (self '%update-mode-line! (format "Saved prefs -> ~a" (%ide-basename path)))
          #t)
        (catch e
          (self '%update-mode-line! (format "Prefs save error: ~a" e))
          #f))))

  (method (load-preferences! . rest)
    "Load saved font, font size, theme, and color preferences from disk."
    (let ((path (if (pair? rest) (car rest) (%ide-default-prefs-path))))
      (try
        (if (file-exists? path)
            (let ((forms (read-all-string (read-file path))))
              (when (and (pair? forms) (pair? (car forms)))
                (for-each
                  (lambda (item)
                    (when (pair? item)
                      (cond
                        ((eq? (car item) 'font-family)
                         (when (string? (cadr item)) (setq font-family (cadr item))))
                        ((eq? (car item) 'font-size)
                         (when (number? (cadr item))
                           (setq font-size (max 6 (min 32 (inexact->exact (round (cadr item))))))))
                        ((eq? (car item) 'theme)
                         (when (string? (cadr item))
                           (if (assoc (cadr item) *ide-themes*)
                               (self '%load-theme-dict! (cadr item))
                               (setq theme-name (cadr item)))))
                        ((eq? (car item) 'colors)
                         (for-each
                           (lambda (kv)
                             (when (and (pair? kv) (pair? (cdr kv)) (%ide-valid-hex? (cadr kv)))
                               (dict-set! colors (car kv) (cadr kv))))
                           (cdr item))))))
                  (car forms)))
              (when win (self 'apply-preferences!))
              #t)
            #f)
        (catch _ #f))))

  (method (apply-preferences!)
    "Apply current font family, font size, UI theme, editor colors, and syntax colors live across the IDE."
    (when win
      (let ((ui-bg      (self '%color 'ui-bg))
            (ui-fg      (self '%color 'ui-fg))
            (btn-bg     (self '%color 'btn-bg))
            (btn-border (self '%color 'btn-border))
            (ed-bg      (self '%color 'ed-bg))
            (ed-fg      (self '%color 'ed-fg))
            (repl-in-bg (self '%color 'repl-in-bg))
            (sel-bg     (self '%color 'sel-bg))
            (g-bg       (self '%color 'gutter-bg))
            (g-brd      (self '%color 'gutter-border))
            (g-fg       (self '%color 'gutter-fg))
            (g-act      (self '%color 'gutter-active))
            (cur-ln     (self '%color 'cur-line))
            (par-bg     (self '%color 'paren-bg))
            (par-fg     (self '%color 'paren-fg))
            (mode-bg    (self '%color 'mode-bg))
            (mode-fg    (self '%color 'mode-fg))
            (rst-fg     (self '%color 'repl-status-fg))
            (s-kw       (self '%color 'syn-kw))
            (s-bi       (self '%color 'syn-builtin))
            (s-ty       (self '%color 'syn-type))
            (s-nm       (self '%color 'syn-num))
            (s-sy       (self '%color 'syn-sym))
            (s-co       (self '%color 'syn-colon))
            (s-st       (self '%color 'syn-str))
            (s-cm       (self '%color 'syn-cmt)))
        (win.set-style!
          (format
            "QWidget { background: ~a; color: ~a; }
             QLabel, QPushButton, QComboBox, QLineEdit, QDoubleSpinBox { font-family: sans-serif; font-size: 12px; }
             QPushButton { background: ~a; border: 1px solid ~a; border-radius: 4px; padding: 4px 9px; color: ~a; }
             QPushButton:hover { border-color: ~a; }
             QComboBox, QLineEdit, QDoubleSpinBox { background: ~a; border: 1px solid ~a; border-radius: 4px; padding: 3px 6px; color: ~a; }
             QPlainTextEdit { background: ~a; color: ~a; border: 1px solid ~a; selection-background-color: ~a; }
             QSplitter::handle { background: ~a; width: 4px; }"
            ui-bg ui-fg btn-bg btn-border ui-fg s-bi
            btn-bg btn-border ui-fg
            ed-bg ed-fg g-brd sel-bg g-brd))
        (when ed-hdr
          (ed-hdr.set-style! (format "color: ~a; font-weight: bold; font-size: 11px; padding: 2px 4px;" s-bi)))
        (when repl-lbl
          (repl-lbl.set-style! (format "color: ~a; font-weight: bold; font-size: 11px;" rst-fg)))
        (when in-lbl
          (in-lbl.set-style! (format "color: ~a; font-family: monospace; font-size: 10px;" g-fg)))
        (when lbl-mode-line
          (lbl-mode-line.set-style!
            (format "background: ~a; color: ~a; font-family: monospace; font-size: 11px; padding: 3px 6px; border-radius: 3px;"
                    mode-bg mode-fg)))
        (when lbl-repl-status
          (lbl-repl-status.set-style!
            (format "background: ~a; color: ~a; font-family: monospace; font-size: 11px; padding: 3px 6px; border-radius: 3px;"
                    mode-bg rst-fg)))
        (when lbl-font-size
          (lbl-font-size.set-text! (format "~apt" font-size))
          (lbl-font-size.set-style!
            (format "color: ~a; font-family: monospace; font-weight: bold; font-size: 11px; padding: 0px 3px;" ui-fg)))
        (when repl-in
          (repl-in.set-style!
            (format "QPlainTextEdit { background: ~a; color: ~a; border: 1px solid ~a; selection-background-color: ~a; max-height: 112px; }"
                    repl-in-bg ed-fg btn-border sel-bg)))
        ;; Apply font, gutter/paren colors, and syntax colors to all three CodeEditor widgets
        (for-each
          (lambda (ed)
            (when ed
              (ed 'set-font! font-family font-size)
              (ed 'set-colors! g-bg g-brd g-fg g-act cur-ln par-bg par-fg)
              (ed 'set-syntax-colors! s-kw s-bi s-ty s-nm s-sy s-co s-st s-cm)))
          (list editor repl-out repl-in))
        ;; Keep Preferences, Translator & Inspector windows in sync if open
        (when lbl-calltip
          (lbl-calltip.set-style!
            (format "background: ~a; color: ~a; font-family: monospace; font-size: 10px; padding: 2px 6px; border-radius: 2px;"
                    ui-bg s-bi)))
        (self '%sync-prefs-panel!)
        (self '%sync-translator-window!)
        (self '%sync-inspector-window!)))
    self)

  (method (%sync-prefs-panel!)
    (when (and prefs-win (not prefs-syncing?))
      (setq prefs-syncing? #t)
      (let ((ui-bg      (self '%color 'ui-bg))
            (ui-fg      (self '%color 'ui-fg))
            (btn-bg     (self '%color 'btn-bg))
            (btn-border (self '%color 'btn-border))
            (s-bi       (self '%color 'syn-builtin)))
        (prefs-win.set-style!
          (format
            "QWidget { background: ~a; color: ~a; font-family: sans-serif; font-size: 12px; }
             QPushButton { background: ~a; border: 1px solid ~a; border-radius: 4px; padding: 4px 10px; color: ~a; }
             QPushButton:hover { border-color: ~a; }
             QComboBox, QLineEdit, QDoubleSpinBox { background: ~a; border: 1px solid ~a; border-radius: 4px; padding: 3px 6px; color: ~a; }"
            ui-bg ui-fg btn-bg btn-border ui-fg s-bi btn-bg btn-border ui-fg)))
      (when prefs-cb-font
        (let ((fi (%ide-list-index font-list font-family)))
          (when (>= fi 0) (prefs-cb-font.set-current-index! fi))))
      (when prefs-sp-size
        (prefs-sp-size.set-value! font-size))
      (when prefs-cb-theme
        (let ((ti (%ide-list-index (append *ide-theme-names* '("Custom")) theme-name)))
          (when (>= ti 0) (prefs-cb-theme.set-current-index! ti))))
      (for-each
        (lambda (row)
          (let* ((k   (car row))
                 (sw  (cadr row))
                 (ed  (caddr row))
                 (hex (self '%color k)))
            (sw.set-style! (format "background: ~a; border: 1px solid #8892a4; border-radius: 4px;" hex))
            (unless (string=? (ed.text) hex)
              (ed.set-text! hex))))
        prefs-color-ui)
      (setq prefs-syncing? #f)))

  (method (%build-prefs-panel!)
    (setq prefs-win (Window "LiTorch IDE — Preferences (Font, Size & Colors)" 660 560)
          prefs-color-ui '())
    (let ((lay (VBox)))
      (lay.set-margins! 14 14 14 14)
      (lay.set-spacing! 10)

      ;; ---- Section 1: Typography ----
      (let ((hdr-font (Label "FONT & SIZE"))
            (row-font (HBox))
            (lbl-fam  (Label "Font Family:"))
            (lbl-sz   (Label "Size (pt):"))
            (btn-sm   (Button "A-"))
            (btn-lg   (Button "A+")))
        (hdr-font.set-style! "font-weight: bold; font-size: 11px; color: #61afef;")
        (setq prefs-cb-font (ComboBox)
              prefs-sp-size (SpinBox 6 32 font-size))
        (prefs-cb-font.add-items! font-list)
        (prefs-sp-size.set-decimals! 0)
        (prefs-sp-size.set-step! 1)
        (btn-sm.set-fixed-size! 36 28)
        (btn-lg.set-fixed-size! 36 28)
        (btn-sm.set-tooltip! "Decrease font size")
        (btn-lg.set-tooltip! "Increase font size")

        (prefs-cb-font.on-change
          (lambda (_idx fam)
            (unless prefs-syncing?
              (self 'set-font! fam))))
        (prefs-sp-size.on-change
          (lambda (v)
            (unless prefs-syncing?
              (self 'set-font-size! v))))
        (btn-sm.on-click (lambda () (self 'decrease-font-size!)))
        (btn-lg.on-click (lambda () (self 'increase-font-size!)))

        (row-font.set-spacing! 8)
        (row-font.add lbl-fam 0)
        (row-font.add prefs-cb-font 1)
        (row-font.add lbl-sz 0)
        (row-font.add btn-sm 0)
        (row-font.add prefs-sp-size 0)
        (row-font.add btn-lg 0)
        (lay.add hdr-font 0)
        (lay.add row-font 0))

      ;; ---- Section 2: Color Theme Preset ----
      (let ((hdr-th (Label "COLOR THEME PRESET"))
            (row-th (HBox))
            (lbl-th (Label "Theme:")))
        (hdr-th.set-style! "font-weight: bold; font-size: 11px; color: #98c379;")
        (setq prefs-cb-theme (ComboBox))
        (prefs-cb-theme.add-items! (append *ide-theme-names* '("Custom")))
        (prefs-cb-theme.on-change
          (lambda (_idx tname)
            (unless (or prefs-syncing? (string=? tname "Custom"))
              (self 'set-theme! tname))))
        (row-th.set-spacing! 8)
        (row-th.add lbl-th 0)
        (row-th.add prefs-cb-theme 1)
        (lay.add hdr-th 0)
        (lay.add row-th 0))

      ;; ---- Section 3: Individual Color Swatches (2 Columns: Editor/UI | Lisp Syntax) ----
      (let ((hdr-col (Label "CUSTOMIZE INDIVIDUAL COLORS  (Click swatch for color picker, or edit #RRGGBB)"))
            (cols-h  (HBox))
            (ed-col  (VBox))
            (sy-col  (VBox))
            (ed-sub  (Label "Editor & UI"))
            (sy-sub  (Label "Lisp Syntax Highlighting"))
            (ed-grid (Grid))
            (sy-grid (Grid)))
        (hdr-col.set-style! "font-weight: bold; font-size: 11px; color: #e5c07b;")
        (ed-sub.set-style!  "font-weight: bold; font-size: 11px;")
        (sy-sub.set-style!  "font-weight: bold; font-size: 11px;")
        (ed-grid.set-spacing! 6)
        (sy-grid.set-spacing! 6)

        (let ((add-color-rows
                (lambda (grid specs)
                  (let loop ((xs specs) (r 0))
                    (when (pair? xs)
                      (let* ((k    (caar xs))
                             (name (cadar xs))
                             (lbl  (Label name))
                             (sw   (Button ""))
                             (hex  (LineEdit (self '%color k))))
                        (sw.set-fixed-size! 34 24)
                        (sw.set-tooltip! (format "Pick color for ~a" name))
                        (hex.set-fixed-size! 86 26)
                        (sw.on-click
                          (lambda ()
                            (let ((chosen (prefs-win 'color-dialog (self '%color k) (format "Choose ~a" name))))
                              (when (and (string? chosen) (%ide-valid-hex? chosen))
                                (self 'set-color! k chosen)))))
                        (hex.on-return
                          (lambda ()
                            (let ((s (hex.text)))
                              (when (%ide-valid-hex? s)
                                (self 'set-color! k s)))))
                        (hex.on-change
                          (lambda (s)
                            (when (and (not prefs-syncing?) (%ide-valid-hex? s))
                              (self 'set-color! k s))))
                        (grid.add-at lbl r 0)
                        (grid.add-at sw  r 1)
                        (grid.add-at hex r 2)
                        (setq prefs-color-ui (cons (list k sw hex) prefs-color-ui)))
                      (loop (cdr xs) (+ r 1)))))))
          (add-color-rows ed-grid *ide-editor-color-specs*)
          (add-color-rows sy-grid *ide-syntax-color-specs*))

        (ed-col.add ed-sub 0)
        (ed-col.add ed-grid 0)
        (ed-col.add-stretch 1)
        (sy-col.add sy-sub 0)
        (sy-col.add sy-grid 0)
        (sy-col.add-stretch 1)
        (cols-h.set-spacing! 20)
        (cols-h.add ed-col 1)
        (cols-h.add sy-col 1)
        (lay.add hdr-col 0)
        (lay.add cols-h 1))

      ;; ---- Bottom Action Buttons ----
      (let ((btns      (HBox))
            (btn-reset (Button "Reset Defaults"))
            (btn-save  (Button "Save Preferences"))
            (btn-close (Button "Close")))
        (btn-save.set-style! "background: #1f5c3e; border-color: #38a169; color: #ffffff; font-weight: bold;")
        (btn-reset.on-click (lambda () (self 'reset-preferences!)))
        (btn-save.on-click  (lambda () (self 'save-preferences!) (prefs-win.hide)))
        (btn-close.on-click (lambda () (prefs-win.hide)))
        (btns.set-spacing! 8)
        (btns.add btn-reset 0)
        (btns.add-stretch 1)
        (btns.add btn-save 0)
        (btns.add btn-close 0)
        (lay.add btns 0))

      (prefs-win.set-layout! lay))
    (self '%sync-prefs-panel!))

  (method (open-preferences!)
    "Open (or focus) the Preferences panel to customize font, font size, theme, and individual colors."
    (unless prefs-win
      (self '%build-prefs-panel!))
    (self '%sync-prefs-panel!)
    (prefs-win.show)
    self)

  (method (close-preferences!)
    "Hide/close the Preferences panel if open."
    (when prefs-win (prefs-win.close))
    self)

  (method (save-prefs-screenshot! path)
    "Capture a PNG screenshot of the Preferences panel window."
    (unless prefs-win (self 'open-preferences!))
    (prefs-win.save-screenshot! path))

  ;; ==================== Optional Multi-Language / NL -> LiTorch Translator Window ====================

  (method (%sync-translator-window!)
    (when tr-win
      (let ((ui-bg      (self '%color 'ui-bg))
            (ui-fg      (self '%color 'ui-fg))
            (btn-bg     (self '%color 'btn-bg))
            (btn-border (self '%color 'btn-border))
            (ed-bg      (self '%color 'ed-bg))
            (ed-fg      (self '%color 'ed-fg))
            (sel-bg     (self '%color 'sel-bg))
            (g-bg       (self '%color 'gutter-bg))
            (g-brd      (self '%color 'gutter-border))
            (g-fg       (self '%color 'gutter-fg))
            (g-act      (self '%color 'gutter-active))
            (cur-ln     (self '%color 'cur-line))
            (par-bg     (self '%color 'paren-bg))
            (par-fg     (self '%color 'paren-fg))
            (mode-bg    (self '%color 'mode-bg))
            (mode-fg    (self '%color 'mode-fg))
            (s-kw       (self '%color 'syn-kw))
            (s-bi       (self '%color 'syn-builtin))
            (s-ty       (self '%color 'syn-type))
            (s-nm       (self '%color 'syn-num))
            (s-sy       (self '%color 'syn-sym))
            (s-co       (self '%color 'syn-colon))
            (s-st       (self '%color 'syn-str))
            (s-cm       (self '%color 'syn-cmt)))
        (tr-win.set-style!
          (format
            "QWidget { background: ~a; color: ~a; }
             QLabel, QPushButton, QComboBox, QLineEdit { font-family: sans-serif; font-size: 12px; }
             QPushButton { background: ~a; border: 1px solid ~a; border-radius: 4px; padding: 4px 10px; color: ~a; }
             QPushButton:hover { border-color: ~a; }
             QComboBox, QLineEdit { background: ~a; border: 1px solid ~a; border-radius: 4px; padding: 3px 6px; color: ~a; }
             QPlainTextEdit { background: ~a; color: ~a; border: 1px solid ~a; selection-background-color: ~a; }
             QSplitter::handle { background: ~a; width: 4px; }"
            ui-bg ui-fg btn-bg btn-border ui-fg s-bi
            btn-bg btn-border ui-fg
            ed-bg ed-fg g-brd sel-bg g-brd))
        (when tr-hdr-src
          (tr-hdr-src.set-style! (format "color: ~a; font-weight: bold; font-size: 11px; padding: 2px 4px;" s-ty)))
        (when tr-hdr-out
          (tr-hdr-out.set-style! (format "color: ~a; font-weight: bold; font-size: 11px; padding: 2px 4px;" s-bi)))
        (when tr-status
          (tr-status.set-style!
            (format "background: ~a; color: ~a; font-family: monospace; font-size: 11px; padding: 3px 6px; border-radius: 3px;"
                    mode-bg mode-fg)))
        (when tr-src
          (tr-src.set-font! font-family font-size)
          (tr-src.set-colors! g-bg g-brd g-fg g-act cur-ln par-bg par-fg))
        (when tr-out
          (tr-out.set-font! font-family font-size)
          (tr-out.set-colors! g-bg g-brd g-fg g-act cur-ln par-bg par-fg)
          (tr-out.set-syntax-colors! s-kw s-bi s-ty s-nm s-sy s-co s-st s-cm)))))

  (method (%build-translator-window!)
    (setq tr-win (Window "LiTorch IDE — Translate to LiTorch (PyTorch / Natural Language / Code)" 980 620))
    (let ((lay     (VBox))
          (top-bar (HBox))
          (lbl-src (Label "Source:"))
          (btn-tr  (Button "Translate (Ctrl+Enter)"))
          (btn-ti  (Button "Translate && Insert"))
          (sp      (Splitter 'horizontal))
          (left-w  (Widget))
          (left-v  (VBox))
          (right-w (Widget))
          (right-v (VBox))
          (bot-bar (HBox))
          (btn-ins (Button "Insert at Cursor"))
          (btn-iev (Button "Insert && Eval"))
          (btn-clr (Button "Clear"))
          (btn-cls (Button "Close")))
      (lay.set-margins! 10 10 10 10)
      (lay.set-spacing! 8)

      (setq tr-cb-mode   (ComboBox)
            tr-cb-sample (ComboBox "Load Sample...")
            tr-hdr-src   (Label "SOURCE INPUT  (Python/PyTorch, Natural Language, C/C++, Julia, MATLAB, ...)")
            tr-hdr-out   (Label "GENERATED LITORCH CODE  (Editable Preview — Lisp Highlighted)")
            tr-src       (CodeEditor #t #f)
            tr-out       (CodeEditor #t #t)
            tr-status    (Label "Ready — enter Python/PyTorch, natural language, or code and press Translate (Ctrl+Enter)"))

      (tr-cb-mode.add-items! *ide-translator-modes*)
      (for-each (lambda (s) (tr-cb-sample.add-item! (car s))) *ide-translator-samples*)

      (btn-tr.set-style!  "background: #5b21b6; border-color: #a78bfa; color: #ffffff; font-weight: bold;")
      (btn-ti.set-style!  "background: #1f5c3e; border-color: #38a169; color: #ffffff; font-weight: bold;")
      (btn-ins.set-style! "background: #1d4ed8; border-color: #60a5fa; color: #ffffff; font-weight: bold;")
      (btn-iev.set-style! "background: #1f5c3e; border-color: #38a169; color: #ffffff; font-weight: bold;")

      (tr-src.set-text!
"# Write Python/PyTorch, plain English, C++, Julia, etc., then press Ctrl+Enter!
import torch
import torch.nn as nn

class ResidualMLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        return x + self.fc2(h)
")

      ;; Shortcuts inside Translator source editor: Ctrl+Enter = Translate, Ctrl+Shift+Enter = Translate & Insert
      (tr-src.on-key-press
        (lambda (k _txt ctrl? alt? shift?)
          (cond
            ((and ctrl? shift? (or (= k *IDE-K-RET*) (= k *IDE-K-ENTER*)))
             (self 'translate-and-insert!) #t)
            ((and ctrl? (not alt?) (or (= k *IDE-K-RET*) (= k *IDE-K-ENTER*)))
             (self 'translate-source!) #t)
            (else #f))))

      (tr-cb-sample.on-change
        (lambda (idx _txt)
          (when (> idx 0)
            (let ((sample (list-ref *ide-translator-samples* (- idx 1))))
              (let ((mi (%ide-list-index *ide-translator-modes* (cadr sample))))
                (when (>= mi 0) (tr-cb-mode.set-current-index! mi)))
              (tr-src.set-text! (caddr sample))
              (tr-status.set-text! (format "Loaded sample: ~a — click Translate (Ctrl+Enter)" (car sample)))))))

      (btn-tr.on-click  (lambda () (self 'translate-source!)))
      (btn-ti.on-click  (lambda () (self 'translate-and-insert!)))
      (btn-ins.on-click (lambda () (self 'insert-translation!)))
      (btn-iev.on-click (lambda () (self 'insert-and-eval-translation!)))
      (btn-clr.on-click (lambda () (tr-src.clear!) (tr-out.clear!) (tr-status.set-text! "Cleared")))
      (btn-cls.on-click (lambda () (tr-win.hide)))

      (top-bar.set-spacing! 6)
      (top-bar.add lbl-src 0)
      (top-bar.add tr-cb-mode 1)
      (top-bar.add tr-cb-sample 0)
      (top-bar.add btn-tr 0)
      (top-bar.add btn-ti 0)
      (lay.add top-bar 0)

      (left-v.set-margins! 2 2 2 2)
      (left-v.set-spacing! 3)
      (left-v.add tr-hdr-src 0)
      (left-v.add tr-src 1)
      (left-w.set-layout! left-v)

      (right-v.set-margins! 2 2 2 2)
      (right-v.set-spacing! 3)
      (right-v.add tr-hdr-out 0)
      (right-v.add tr-out 1)
      (right-w.set-layout! right-v)

      (sp.add left-w)
      (sp.add right-w)
      (sp.set-sizes! '(470 490))
      (lay.add sp 1)

      (bot-bar.set-spacing! 8)
      (bot-bar.add tr-status 1)
      (bot-bar.add btn-ins 0)
      (bot-bar.add btn-iev 0)
      (bot-bar.add btn-clr 0)
      (bot-bar.add btn-cls 0)
      (lay.add bot-bar 0)

      (tr-win.set-layout! lay))
    (self '%sync-translator-window!))

  (method (open-translator!)
    "Open the optional Translator window (Python/PyTorch, Natural Language, or other languages -> LiTorch)."
    (unless tr-win
      (self '%build-translator-window!))
    (self '%sync-translator-window!)
    (tr-win.show)
    (tr-src.set-focus!)
    self)

  (method (close-translator!)
    "Close the optional Translator window if open."
    (when tr-win (tr-win.close))
    self)

  (method (translate-source! . rest)
    "Translate source text into LiTorch Scheme and populate the Translator preview pane.
Optional args: `(ide 'translate-source! [src-text] [mode-str])`."
    (unless tr-win (self '%build-translator-window!))
    (let* ((src      (if (and (pair? rest) (string? (car rest))) (car rest) (tr-src.text)))
           (mode-str (if (and (pair? rest) (pair? (cdr rest)) (string? (cadr rest)))
                         (cadr rest)
                         (tr-cb-mode.current-text)))
           (t0       (time-ms)))
      (when (and (pair? rest) (string? (car rest)))
        (tr-src.set-text! src))
      (tr-status.set-text! (format "Translating (~a)..." mode-str))
      (qt-process-events)
      (let* ((res    (%ide-translate-code src mode-str))
             (ok?    (car res))
             (output (cadr res))
             (engine (caddr res))
             (dt     (/ (round (* (- (time-ms) t0) 10.0)) 10.0)))
        (if ok?
            (begin
              (tr-out.set-text! output)
              (tr-status.set-text! (format "OK via ~a in ~a ms (~a chars) — click 'Insert at Cursor'"
                                           engine dt (string-length output)))
              output)
            (begin
              (tr-status.set-text! (format "Translation error (~a): ~a" engine output))
              #f)))))

  (method (insert-translation! . rest)
    "Insert generated LiTorch code (or explicit `code` arg) into the main LiTorch editor at the current cursor position."
    (let ((code (if (and (pair? rest) (string? (car rest)))
                    (car rest)
                    (if tr-out (tr-out.text) ""))))
      (if (= (string-length (%ide-trim-ws code)) 0)
          (begin
            (when tr-status (tr-status.set-text! "Nothing to insert — click Translate first"))
            #f)
          (let* ((ln  (editor.cursor-line))
                 (col (editor.cursor-col)))
            (editor.insert! code)
            (editor.set-focus!)
            (self '%update-mode-line! (format "Inserted ~a translated chars at Ln ~a, Col ~a"
                                              (string-length code) ln col))
            (when tr-status
              (tr-status.set-text! (format "Inserted ~a chars at Ln ~a, Col ~a"
                                           (string-length code) ln col)))
            #t))))

  (method (translate-and-insert! . rest)
    "Translate source text and immediately insert the generated LiTorch code at the main editor's cursor."
    (let ((code (apply self 'translate-source! rest)))
      (if code
          (self 'insert-translation! code)
          #f)))

  (method (insert-and-eval-translation!)
    "Insert the previewed LiTorch code at the main editor's cursor and immediately evaluate it in the live REPL."
    (let ((code (if tr-out (tr-out.text) "")))
      (if (self 'insert-translation! code)
          (self 'eval-code! code "translated")
          #f)))

  (method (save-translator-screenshot! path)
    "Capture a PNG screenshot of the Translator window."
    (unless tr-win (self 'open-translator!))
    (tr-win.save-screenshot! path))

  ;; ==================== Live Autocomplete, Call-Tips & Code Cells ====================

  (method (%update-calltip!)
    (when (and editor lbl-calltip)
      (let* ((txt  (editor.text))
             (pos  (editor.cursor-pos))
             (tok  (caddr (%ide-token-before txt pos)))
             (genv (qt-global-env))
             (tip  (or (and (> (string-length tok) 0) (%ide-lookup-calltip tok genv))
                       (let ((hd (%ide-enclosing-head txt pos)))
                         (and hd (%ide-lookup-calltip hd genv))))))
        (if tip
            (lbl-calltip.set-text! (string-append " Doc: " tip))
            (lbl-calltip.set-text! " Tip: Alt+/ (complete symbol/method) | Ctrl+Shift+Enter (Run ;; %% cell) | Ctrl+Shift+I (Inspector)")))))

  (method (complete-at-cursor! . rest)
    "Complete the global symbol, OOP `obj.method`, or `mod.sym` at cursor (cycles candidates on repeat)."
    (let* ((ed   (if (pair? rest) (car rest) editor))
           (txt  (ed 'text))
           (pos  (ed 'cursor-pos))
           (info (%ide-token-before txt pos))
           (s    (car info))
           (e    (cadr info))
           (tok  (caddr info)))
      (cond
        ;; Cycle existing completion list if cursor is right where we last completed
        ((and (pair? comp-cands) (= s comp-start) (= e comp-end))
         (let* ((nxt  (modulo (+ comp-idx 1) (length comp-cands)))
                (cand (list-ref comp-cands nxt)))
           (setq comp-idx nxt
                 comp-end (+ comp-start (string-length cand)))
           (ed 'replace-range! s e cand)
           (when lbl-calltip
             (lbl-calltip.set-text!
               (format " Complete [~a/~a]: ~a" (+ nxt 1) (length comp-cands) cand)))
           cand))
        ((= (string-length tok) 0)
         (setq comp-cands '())
         #f)
        (else
         (let ((cands (%ide-complete-candidates tok (qt-global-env))))
           (cond
             ((null? cands)
              (setq comp-cands '())
              (when lbl-calltip (lbl-calltip.set-text! (format " No completions for ~s" tok)))
              #f)
             ((= (length cands) 1)
              (let ((c (car cands)))
                (setq comp-cands '())
                (ed 'replace-range! s e c)
                (self '%update-calltip!)
                c))
             (else
              (let* ((lcp (%ide-lcp cands))
                     (ins (if (> (string-length lcp) (string-length tok)) lcp (car cands)))
                     (preview (let lp ((xs cands) (k 0) (acc '()))
                                (if (or (null? xs) (>= k 6))
                                    (string-join (reverse acc) "  ")
                                    (lp (cdr xs) (+ k 1) (cons (car xs) acc))))))
                (setq comp-cands cands
                      comp-idx   0
                      comp-start s
                      comp-end   (+ s (string-length ins)))
                (ed 'replace-range! s e ins)
                (when lbl-calltip
                  (lbl-calltip.set-text!
                    (format " Completions (~a): ~a" (length cands) preview)))
                ins))))))))

  (method (eval-cell!)
    "Evaluate the enclosing `;; %%` code cell at cursor in the live REPL (auto-updating Inspector if open)."
    (let* ((cell  (%ide-cell-at (editor.text) (editor.cursor-pos)))
           (title (car cell))
           (code  (cadr cell))
           (val   (self 'eval-code! code (string-append "cell:" title))))
      (when (and insp-win (tensor? val))
        (self 'inspect-value! val (string-append "cell: " title)))
      val))

  ;; ==================== Visual Tensor, Plot & Memory Inspector Window ====================

  (method (%sync-inspector-window!)
    (when insp-win
      (let ((ui-bg      (self '%color 'ui-bg))
            (ui-fg      (self '%color 'ui-fg))
            (btn-bg     (self '%color 'btn-bg))
            (btn-border (self '%color 'btn-border))
            (ed-bg      (self '%color 'ed-bg))
            (ed-fg      (self '%color 'ed-fg))
            (g-brd      (self '%color 'gutter-border))
            (sel-bg     (self '%color 'sel-bg))
            (s-bi       (self '%color 'syn-builtin))
            (mode-bg    (self '%color 'mode-bg))
            (mode-fg    (self '%color 'mode-fg)))
        (insp-win.set-style!
          (format
            "QWidget { background: ~a; color: ~a; }
             QLabel, QPushButton, QLineEdit { font-family: sans-serif; font-size: 12px; }
             QPushButton { background: ~a; border: 1px solid ~a; border-radius: 4px; padding: 4px 10px; color: ~a; }
             QPushButton:hover { border-color: ~a; }
             QLineEdit { background: ~a; border: 1px solid ~a; border-radius: 4px; padding: 3px 6px; color: ~a; }
             QPlainTextEdit { background: ~a; color: ~a; border: 1px solid ~a; selection-background-color: ~a; }"
            ui-bg ui-fg btn-bg btn-border ui-fg s-bi btn-bg btn-border ui-fg ed-bg ed-fg g-brd sel-bg))
        (when insp-meta (insp-meta.set-font! font-family font-size))
        (when insp-status
          (insp-status.set-style!
            (format "background: ~a; color: ~a; font-family: monospace; font-size: 11px; padding: 3px 6px; border-radius: 3px;"
                    mode-bg mode-fg))))))

  (method (%build-inspector-window!)
    (setq insp-win (Window "LiTorch IDE — Visual Tensor, Plot & Memory Inspector" 820 500))
    (let ((lay     (VBox))
          (top     (HBox))
          (lbl-e   (Label "Expr:"))
          (btn-go  (Button "Inspect"))
          (btn-plt (Button "Plot 1D"))
          (btn-mem (Button "GC / Profile"))
          (btn-cls (Button "Close"))
          (sp      (Splitter 'horizontal))
          (left-w  (Widget))
          (left-v  (VBox))
          (right-w (Widget))
          (right-v (VBox))
          (lhdr    (Label "VALUE / TENSOR / OBJECT METADATA"))
          (rhdr    (Label "VISUAL PREVIEW  (2D Heatmap / RGB Image / 1D Plot)")))
      (lay.set-margins! 10 10 10 10)
      (lay.set-spacing! 8)
      (lhdr.set-style! "color: #61afef; font-weight: bold; font-size: 11px;")
      (rhdr.set-style! "color: #98c379; font-weight: bold; font-size: 11px;")
      (btn-go.set-style!  "background: #1d4ed8; border-color: #60a5fa; color: #ffffff; font-weight: bold;")
      (btn-plt.set-style! "background: #1f5c3e; border-color: #38a169; color: #ffffff; font-weight: bold;")

      (setq insp-expr   (LineEdit)
            insp-meta   (CodeEditor #f #t)
            insp-canvas (PlotCanvas 380 340)
            insp-status (Label "Enter any LiTorch expression or tensor variable to inspect / visualize"))
      (insp-expr.set-placeholder! "e.g. (tensor-randn '(32 32)) or net or (gc-stats)")
      (insp-meta.set-readonly! #t)
      (insp-meta.set-wrap! #t)
      (insp-canvas.set-keep-aspect! #t)
      (insp-canvas.clear "#181c24")

      (btn-go.on-click  (lambda () (self 'inspect-expr! (insp-expr.text))))
      (insp-expr.on-return (lambda () (self 'inspect-expr! (insp-expr.text))))
      (btn-plt.on-click (lambda () (self 'plot-expr! (insp-expr.text))))
      (btn-mem.on-click (lambda () (self 'inspect-memory!)))
      (btn-cls.on-click (lambda () (insp-win.hide)))

      (top.set-spacing! 6)
      (top.add lbl-e 0)
      (top.add insp-expr 1)
      (top.add btn-go 0)
      (top.add btn-plt 0)
      (top.add btn-mem 0)
      (top.add btn-cls 0)
      (lay.add top 0)

      (left-v.set-margins! 2 2 2 2)
      (left-v.add lhdr 0)
      (left-v.add insp-meta 1)
      (left-w.set-layout! left-v)

      (right-v.set-margins! 2 2 2 2)
      (right-v.add rhdr 0)
      (right-v.add insp-canvas 1)
      (right-w.set-layout! right-v)

      (sp.add left-w)
      (sp.add right-w)
      (sp.set-sizes! '(400 390))
      (lay.add sp 1)
      (lay.add insp-status 0)
      (insp-win.set-layout! lay))
    (self '%sync-inspector-window!))

  (method (open-inspector!)
    "Open the Visual Tensor, Plot & Memory Inspector window."
    (unless insp-win (self '%build-inspector-window!))
    (self '%sync-inspector-window!)
    (insp-win.show)
    self)

  (method (inspect-value! val . rest)
    "Inspect any LiTorch value (`Tensor`, OOP instance, dict, list, procedure) in the Visual Inspector."
    (unless insp-win (self '%build-inspector-window!))
    (let ((label (if (pair? rest) (car rest) "value")))
      (cond
        ((tensor? val)
         (let* ((cpu  ((val 'detach) 'to 'cpu))
                (sh   (cpu 'shape))
                (nd   (cpu 'ndim))
                (dt   (cpu 'dtype))
                (dev  (val 'device))
                (nel  (cpu 'numel))
                (f32  (cpu 'to 'float32))
                (mn   (if (> nel 0) ((f32 'min) 'item) 0.0))
                (mx   (if (> nel 0) ((f32 'max) 'item) 0.0))
                (mu   (if (> nel 0) ((f32 'mean) 'item) 0.0))
                (sd   (if (> nel 1) ((tensor-std f32) 'item) 0.0))
                (rg   (val 'requires-grad?))
                (hasg (try (tensor? (val 'grad)) (catch _ #f)))
                (txt  (string-append
                        (format ";; Tensor Inspection: ~a\n" label)
                        (format "shape         : ~a  (~aD, numel=~a)\n" sh nd nel)
                        (format "dtype / dev   : ~a on ~a\n" dt dev)
                        (format "requires-grad : ~a  |  has-grad: ~a\n" rg hasg)
                        (format "min / max     : ~a  ..  ~a\n" mn mx)
                        (format "mean / std    : ~a  +/-  ~a\n" mu sd)
                        (if (<= nel 64)
                            (format "\nvalues:\n~a\n" (f32 'to-list))
                            "\n(tensor has > 64 elements — shown visually on right)"))))
           (insp-meta.set-text! txt)
           ;; Render visually: 2D/3D/4D -> heatmap/image; 1D -> line plot!
           (cond
             ((and (= nd 2) (> (car sh) 0) (> (cadr sh) 0))
              (insp-canvas.set-tensor! f32 #t))
             ((and (= nd 3) (or (= (car sh) 1) (= (car sh) 3) (= (caddr sh) 3) (= (caddr sh) 4)))
              (insp-canvas.set-tensor! f32 #t))
             ((and (= nd 4) (> (car sh) 0))
              (insp-canvas.set-tensor! (f32 [0]) #t))
             ((and (= nd 1) (>= nel 2))
              (insp-canvas.plot! (f32 'to-list) "#61afef" (format "~a (len=~a)" label nel)))
             (else
              (insp-canvas.clear "#181c24")
              (insp-canvas.draw-text 20 160 (format "Scalar Tensor = ~a" mu) "#e5c07b" 14)))
           (insp-status.set-text! (format "Tensor ~a | shape=~a dtype=~a" label sh dt))))

        ((instance? val)
         (let* ((cls   (class-of val))
                (cname (class-name cls))
                (fs    (class-fields cls))
                (ms    (class-methods cls))
                (flines (map (lambda (f)
                               (let ((fv (field val f)))
                                 (format "  ~a = ~a (~a)" f (if (tensor? fv) (format "#<Tensor ~a>" (fv 'shape)) fv) (type-of fv))))
                             fs))
                (txt (string-append
                       (format ";; OOP Instance: ~a (~a)\n" label cname)
                       (format "Class   : ~a\n" cname)
                       (format "Fields (~a):\n~a\n\n" (length fs) (string-join flines "\n"))
                       (format "Methods (~a): ~a\n" (length ms) ms))))
           (insp-meta.set-text! txt)
           (insp-canvas.clear "#181c24")
           (insp-canvas.draw-text 18 150 (format "#<~a>" cname) "#e5c07b" 14)
           (insp-status.set-text! (format "Instance of ~a (~a fields, ~a methods)" cname (length fs) (length ms)))))

        ((and (list? val) (>= (length val) 2) (number? (car val)))
         (insp-meta.set-text! (format ";; Numeric List: ~a (len=~a)\n~a\n" label (length val) val))
         (insp-canvas.plot! val "#98c379" (format "~a (n=~a)" label (length val)))
         (insp-status.set-text! (format "Plotted numeric list ~a (len=~a)" label (length val))))

        (else
         (let ((res (qt-capture-stdout-call (lambda () (pretty val)))))
           (insp-meta.set-text! (format ";; Value: ~a (~a)\n~a\n" label (type-of val)
                                        (if (> (string-length (caddr res)) 0) (caddr res) val)))
           (insp-canvas.clear "#181c24")
           (insp-canvas.draw-text 18 150 (format "type: ~a" (type-of val)) "#61afef" 13)
           (insp-status.set-text! (format "Inspected ~a (~a)" label (type-of val)))))))
    self)

  (method (inspect-expr! expr-str)
    "Evaluate `expr-str` in global env and display it in the Visual Inspector."
    (unless insp-win (self '%build-inspector-window!))
    (setq insp-last-expr expr-str)
    (insp-expr.set-text! expr-str)
    (try
      (let ((forms (read-all-string expr-str)))
        (when (pair? forms)
          (let ((val (eval (car forms) (qt-global-env))))
            (self 'inspect-value! val expr-str)
            val)))
      (catch e
        (insp-status.set-text! (format "Inspect error: ~a" e))
        #f)))

  (method (plot! ys . rest)
    "Plot a 1D Tensor or numeric list directly in the Visual Inspector's `PlotCanvas`."
    (unless insp-win (self 'open-inspector!))
    (let* ((title (if (pair? rest) (car rest) "Plot"))
           (lst   (if (tensor? ys) (((ys 'detach) 'to 'cpu) 'to-list) ys)))
      (insp-canvas.plot! lst "#61efce" title)
      (insp-meta.set-text! (format ";; Live Plot: ~a\npoints: ~a\nmin: ~a  max: ~a\n"
                                   title (length lst) (apply min lst) (apply max lst)))
      (insp-status.set-text! (format "Plotted ~a (~a pts)" title (length lst)))
      self))

  (method (plot-expr! expr-str)
    (unless insp-win (self '%build-inspector-window!))
    (insp-expr.set-text! expr-str)
    (try
      (let* ((forms (read-all-string expr-str))
             (val   (and (pair? forms) (eval (car forms) (qt-global-env)))))
        (self 'plot! val expr-str))
      (catch e
        (insp-status.set-text! (format "Plot error: ~a" e))
        #f)))

  (method (inspect-memory!)
    "Display live GC memory stats, devices, and VM profiler table inside the Inspector."
    (unless insp-win (self '%build-inspector-window!))
    (let* ((gs (gc-stats))
           (ps (try (vm-profile-stats) (catch _ '())))
           (plines (let lp ((xs ps) (k 0) (acc '()))
                     (if (or (null? xs) (>= k 12))
                         (reverse acc)
                         (let ((r (car xs)))
                           (lp (cdr xs) (+ k 1)
                               (cons (format "  ~a  calls=~a  total=~a ms"
                                             (dict-ref r 'name) (dict-ref r 'calls)
                                             (/ (round (* (dict-ref r 'total-ms) 1000)) 1000.0))
                                     acc)))))))
      (insp-meta.set-text!
        (string-append
          ";; Live GC & Memory Explorer\n"
          (format "Devices       : ~a (default: ~a)\n" (torch-devices) (torch-default-device))
          (format "Live objects  : ~a (peak: ~a)\n" (dict-ref gs 'live-objects 0) (dict-ref gs 'peak-live-objects 0))
          (format "Total allocs  : ~a  |  frees: ~a\n" (dict-ref gs 'total-allocs 0) (dict-ref gs 'total-frees 0))
          (format "Cycles freed  : ~a  (collections: ~a)\n\n" (dict-ref gs 'cycles-freed 0) (dict-ref gs 'cycle-collections 0))
          ";; VM Profiler Hot Functions\n"
          (if (null? plines) "  (run (profile-run ...) to populate VM profile)\n" (string-join plines "\n"))))
      (insp-status.set-text! (format "GC live=~a objects | devices=~a" (dict-ref gs 'live-objects 0) (torch-devices)))
      gs))

  (method (save-inspector-screenshot! path)
    "Capture a PNG screenshot of the Visual Inspector window."
    (unless insp-win (self 'open-inspector!))
    (insp-win.save-screenshot! path))

  ;; ==================== Build Qt 6 IDE Layout ====================

  (method (%build-ui!)
    (setq win (Window "LiTorch IDE — Code Editor & Interactive REPL" 1380 820)
          root (VBox))
    ;; Set LiTorch (∇λ) application & window icon if available
    (try
      (let* ((exe-dir (executable-dir))
             (icon (or (and (file-exists? "docs/assets/litorch-icon-dark.png") "docs/assets/litorch-icon-dark.png")
                       (and exe-dir (file-exists? (string-append exe-dir "/docs/assets/litorch-icon-dark.png"))
                            (string-append exe-dir "/docs/assets/litorch-icon-dark.png")))))
        (when icon
          (qt-app-set-icon! icon)
          (win.set-icon! icon)))
      (catch _ #f))

    ;; ---- Top Toolbar ----
    (let ((tbar      (HBox))
          (btn-new   (Button "New"))
          (btn-open  (Button "Open..."))
          (btn-save  (Button "Save"))
          (btn-run   (Button "Run Buffer (F5)"))
          (btn-sexp  (Button "Eval S-expr"))
          (btn-find  (Button "Find")))
      (setq btn-cell      (Button "Run Cell")
            btn-translate (Button "Translate...")
            btn-inspect   (Button "Inspect...")
            btn-font-dec  (Button "A-")
            lbl-font-size (Label (format "~apt" font-size))
            btn-font-inc  (Button "A+")
            btn-prefs     (Button "Prefs..."))
      (btn-run.set-style!       "background: #1f5c3e; border-color: #38a169; color: #ffffff; font-weight: bold;")
      (btn-sexp.set-style!      "background: #1d4ed8; border-color: #60a5fa; color: #ffffff; font-weight: bold;")
      (btn-cell.set-style!      "background: #0f766e; border-color: #2dd4bf; color: #ffffff; font-weight: bold;")
      (btn-translate.set-style! "background: #5b21b6; border-color: #a78bfa; color: #ffffff; font-weight: bold;")
      (btn-inspect.set-style!   "background: #9a3412; border-color: #fb923c; color: #ffffff; font-weight: bold;")
      (btn-cell.set-tooltip!      "Evaluate current `;; %%` code cell (Ctrl+Shift+Enter)")
      (btn-translate.set-tooltip! "Translate Python/PyTorch, Natural Language, or other code into LiTorch (Ctrl+Shift+T)")
      (btn-inspect.set-tooltip!   "Open Visual Tensor, Plot & Memory Inspector (Ctrl+Shift+I)")
      (btn-font-dec.set-tooltip!  "Decrease font size (Ctrl+-)")
      (btn-font-inc.set-tooltip!  "Increase font size (Ctrl+=)")
      (btn-prefs.set-tooltip!     "Open Preferences: font, size, themes & colors (Ctrl+,)")
      (setq cb-mode (ComboBox "Mode: Emacs" "Mode: Standard" "Mode: Vim")
            cb-examples (ComboBox "Load Example..."
                                  "examples/core/teaser.scm"
                                  "examples/deep-learning/mlp_xor.scm"
                                  "examples/algorithms/gofai_demo.scm"
                                  "examples/homoiconic-ai/cwm_trace_demo.scm"
                                  "examples/homoiconic-ai/proof_world_model_demo.scm")
            ed-find (LineEdit))
      (ed-find.set-placeholder! "Find in buffer...")
      (cb-mode.set-current-index! (cond ((eq? mode 'emacs) 0)
                                        ((eq? mode 'standard) 1)
                                        (else 2)))

      (btn-new.on-click      (lambda () (self 'new-file!)))
      (btn-open.on-click     (lambda () (self 'open-dialog!)))
      (btn-save.on-click     (lambda () (self 'save-file!)))
      (btn-run.on-click      (lambda () (self 'eval-buffer!)))
      (btn-sexp.on-click     (lambda () (self 'eval-sexp-at-cursor!)))
      (btn-find.on-click      (lambda () (self 'find-next!)))
      (ed-find.on-return      (lambda () (self 'find-next!)))
      (btn-cell.on-click      (lambda () (self 'eval-cell!)))
      (btn-translate.on-click (lambda () (self 'open-translator!)))
      (btn-inspect.on-click   (lambda () (self 'open-inspector!)))
      (btn-font-dec.on-click  (lambda () (self 'decrease-font-size!)))
      (btn-font-inc.on-click  (lambda () (self 'increase-font-size!)))
      (btn-prefs.on-click     (lambda () (self 'open-preferences!)))
      (cb-mode.on-change      (lambda (idx _txt)
                                (self 'set-mode! (cond ((= idx 0) 'emacs)
                                                       ((= idx 1) 'standard)
                                                       (else 'vim)))))
      (cb-examples.on-change
        (lambda (idx txt)
          (when (> idx 0)
            (let ((p (or (resolve-load-path txt) txt)))
              (when (file-exists? p) (self 'open-file! p))))))

      (tbar.set-spacing! 5)
      (tbar.add btn-new)
      (tbar.add btn-open)
      (tbar.add btn-save)
      (tbar.add btn-run)
      (tbar.add btn-sexp)
      (tbar.add btn-cell)
      (tbar.add btn-translate)
      (tbar.add btn-inspect)
      (tbar.add cb-mode)
      (tbar.add cb-examples)
      (tbar.add ed-find)
      (tbar.add btn-find)
      (tbar.add btn-font-dec)
      (tbar.add lbl-font-size)
      (tbar.add btn-font-inc)
      (tbar.add btn-prefs)
      (root.add tbar 0))

    ;; ---- Main Horizontal Splitter: Code Editor (Left) | Live REPL (Right) ----
    (setq splitter (Splitter 'horizontal))

    ;; Left Pane: Code Editor + Live Call-Tip Strip + Mode Line
    (let ((left-w (Widget))
          (left-v (VBox)))
      (setq ed-hdr (Label "CODE EDITOR  (Lisp Highlighting + Matching Parens + Auto-Indent)")
            editor (CodeEditor #t #t)
            lbl-calltip   (Label " Tip: Alt+/ (complete symbol/method) | Ctrl+Shift+Enter (Run ;; %% cell) | Ctrl+Shift+I (Inspector)")
            lbl-mode-line (Label " [EMACS] untitled.scm  Ln 1, Col 1"))
      (editor.on-key-press
        (lambda (k txt ctrl? alt? shift?)
          (self '%handle-editor-key editor k txt ctrl? alt? shift? #f)))
      (editor.on-cursor-change
        (lambda (_pos _ln _col)
          (self '%update-mode-line!)
          (self '%update-calltip!)))
      (editor.on-change
        (lambda () (unless modified? (setq modified? #t) (self '%update-mode-line!))))
      (left-v.set-margins! 2 2 2 2)
      (left-v.set-spacing! 3)
      (left-v.add ed-hdr 0)
      (left-v.add editor 1)
      (left-v.add lbl-calltip 0)
      (left-v.add lbl-mode-line 0)
      (left-w.set-layout! left-v)
      (splitter.add left-w))

    ;; Right Pane: REPL Transcript + Multi-Line REPL Input + Controls
    (let ((right-w   (Widget))
          (right-v   (VBox))
          (repl-hdr  (HBox))
          (btn-eval  (Button "Eval"))
          (btn-clr   (Button "Clear"))
          (btn-pp    (Button ":p Help")))
      (setq repl-lbl (Label "INTERACTIVE LITORCH REPL")
            in-lbl   (Label "litorch>  (Enter: eval if balanced | Shift+Enter: newline | Up/Down or M-p/M-n: history)")
            repl-out (CodeEditor #f #t)
            repl-in  (CodeEditor #f #t)
            lbl-repl-status (Label "Ready"))
      (repl-out.set-readonly! #t)
      (repl-out.set-wrap! #t)
      (repl-in.set-min-size! 240 86)

      (repl-in.on-key-press
        (lambda (k txt ctrl? alt? shift?)
          (self '%handle-editor-key repl-in k txt ctrl? alt? shift? #t)))
      (btn-eval.on-click (lambda () (self 'submit-repl-input!)))
      (btn-clr.on-click  (lambda () (self '%repl-banner!)))
      (btn-pp.on-click   (lambda () (self 'eval-code! ":help" "help")))

      (repl-hdr.add repl-lbl 1)
      (repl-hdr.add btn-eval 0)
      (repl-hdr.add btn-clr 0)
      (repl-hdr.add btn-pp 0)

      (right-v.set-margins! 2 2 2 2)
      (right-v.set-spacing! 3)
      (right-v.add repl-hdr 0)
      (right-v.add repl-out 1)
      (right-v.add in-lbl 0)
      (right-v.add repl-in 0)
      (right-v.add lbl-repl-status 0)
      (right-w.set-layout! right-v)
      (splitter.add right-w))

    (splitter.set-sizes! '(790 570))
    (root.add splitter 1)
    (win.set-layout! root))

  (method (show!)
    (win.show)
    (editor.set-focus!)
    self)

  (method (close!)
    (when prefs-win (prefs-win.close))
    (when tr-win (tr-win.close))
    (when insp-win (insp-win.close))
    (win.close)
    self)

  (method (save-screenshot! path)
    (win.save-screenshot! path)))

(define (litorch-ide . args)
  "Launch the LiTorch Qt 6 IDE: `(litorch-ide ['file \"path.scm\"] ['mode 'emacs|'standard])`."
  (let ((ide (apply LiTorchIDE args)))
    (ide.show!)
    ide))
