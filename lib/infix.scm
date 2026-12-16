;; lib/infix.scm — Infix Mathematical & PyTorch Expression Macro for LiTorch
;;
;; Loaded automatically at startup. Provides three complementary syntaxes:
;;   1. Curly-brace reader sugar:   {(a+b)*c}   {W @ x + b}   {sin(x)**2 + cos(x)**2}
;;   2. String infix macro:         (infix "(a+b)*c")
;;   3. Unquoted S-expr infix form: (infix (a + b) * c)  /  (infix lr * grad + bias)
;;
;; All forms expand at macro-expansion / compile time into standard Lisp S-expressions
;; (zero runtime parsing overhead when compiled by the bytecode VM), and follow exact
;; Python / PyTorch operator precedence, associativity, and slicing semantics.
;;
;; Inspect any expansion without evaluating via:
;;   (infix-expand "(a+b)*c")      ; => (* (+ a b) c)
;;   (infix-expand '((a + b) * c)) ; => (* (+ a b) c)

;; ==================== Character Helpers ====================

(define (%inf-digit? ch)
  (let ((s (substring ch 0 1)))
    (and (not (string<? s "0")) (not (string<? "9" s)))))

(define (%inf-alpha? ch)
  (or (and (not (string<? ch "a")) (not (string<? "z" ch)))
      (and (not (string<? ch "A")) (not (string<? "Z" ch)))
      (string=? ch "_")))

(define (%inf-ident-cont? ch)
  (or (%inf-alpha? ch)
      (%inf-digit? ch)
      (string=? ch "?")
      (string=? ch "!")))

(define (%inf-ws? ch)
  (or (string=? ch " ") (string=? ch "\t")
      (string=? ch "\n") (string=? ch "\r")))

(define (%inf-lisp-delim? ch)
  (or (%inf-ws? ch)
      (string=? ch "(") (string=? ch ")")
      (string=? ch "[") (string=? ch "]")
      (string=? ch "{") (string=? ch "}")
      (string=? ch ",") (string=? ch ";")
      (string=? ch "\"")))

;; ==================== String Tokenizer ====================

(define (%inf-char-at s i)
  (substring s i (+ i 1)))

(define (%inf-tokenize s)
  (let ((n (string-length s))
        (toks '()))
    (define (emit! kind val)
      (set! toks (cons (cons kind val) toks)))
    (define (at i)
      (if (< i n) (%inf-char-at s i) ""))
    (define (peek2 i)
      (if (<= (+ i 2) n) (substring s i (+ i 2)) ""))
    (define (peek3 i)
      (if (<= (+ i 3) n) (substring s i (+ i 3)) ""))

    (let loop ((i 0))
      (cond
        ((>= i n)
         (list->vector (reverse (cons (cons 'eof #f) toks))))

        ;; Whitespace
        ((%inf-ws? (at i))
         (loop (+ i 1)))

        ;; Semicolon comment to end of line
        ((string=? (at i) ";")
         (let skip ((j (+ i 1)))
           (if (or (>= j n) (string=? (at j) "\n"))
               (loop (+ j 1))
               (skip (+ j 1)))))

        ;; String literal "..."
        ((string=? (at i) "\"")
         (let scan ((j (+ i 1)) (esc #f))
           (cond
             ((>= j n) (error "infix: unterminated string literal"))
             (esc (scan (+ j 1) #f))
             ((string=? (at j) "\\") (scan (+ j 1) #t))
             ((string=? (at j) "\"")
              (emit! 'str (read-string (substring s i (+ j 1))))
              (loop (+ j 1)))
             (else (scan (+ j 1) #f)))))

        ;; Lisp escape: $(expr ...) or $scheme-ident
        ((string=? (at i) "$")
         (cond
           ((and (< (+ i 1) n) (string=? (at (+ i 1)) "("))
            ;; Scan matching parentheses
            (let scan ((j (+ i 2)) (depth 1) (in-str #f) (esc #f))
              (cond
                ((>= j n) (error "infix: unterminated $(...) Lisp escape"))
                (in-str
                 (cond
                   (esc (scan (+ j 1) depth #t #f))
                   ((string=? (at j) "\\") (scan (+ j 1) depth #t #t))
                   ((string=? (at j) "\"") (scan (+ j 1) depth #f #f))
                   (else (scan (+ j 1) depth #t #f))))
                ((string=? (at j) "\"") (scan (+ j 1) depth #t #f))
                ((string=? (at j) "(") (scan (+ j 1) (+ depth 1) #f #f))
                ((string=? (at j) ")")
                 (if (= depth 1)
                     (begin
                       (emit! 'lisp (read-string (substring s (+ i 1) (+ j 1))))
                       (loop (+ j 1)))
                     (scan (+ j 1) (- depth 1) #f #f)))
                (else (scan (+ j 1) depth #f #f)))))
           (else
            ;; Scan full Scheme identifier (allows hyphens, etc.)
            (let scan ((j (+ i 1)))
              (if (and (< j n) (not (%inf-lisp-delim? (at j))))
                  (scan (+ j 1))
                  (if (= j (+ i 1))
                      (error "infix: expected identifier or (...) after '$'")
                      (begin
                        (emit! 'lisp (string->symbol (substring s (+ i 1) j)))
                        (loop j))))))))

        ;; Scheme boolean literal #t / #f
        ((and (string=? (at i) "#") (< (+ i 1) n)
              (or (string=? (at (+ i 1)) "t") (string=? (at (+ i 1)) "f")))
         (emit! 'bool (string=? (at (+ i 1)) "t"))
         (loop (+ i 2)))

        ;; Quoted symbol literal 'sym (e.g., x.to('float64))
        ((string=? (at i) "'")
         (let scan ((j (+ i 1)))
           (if (and (< j n) (not (%inf-lisp-delim? (at j))))
               (scan (+ j 1))
               (if (= j (+ i 1))
                   (error "infix: expected symbol after quote (')")
                   (begin
                     (emit! 'quote (string->symbol (substring s (+ i 1) j)))
                     (loop j))))))

        ;; Ellipsis ...
        ((string=? (peek3 i) "...")
         (emit! 'ellipsis '...)
         (loop (+ i 3)))

        ;; Numbers: 123, 3.14, .5, 1e-5, 2.5E+3
        ((or (%inf-digit? (at i))
             (and (string=? (at i) ".") (< (+ i 1) n) (%inf-digit? (at (+ i 1)))))
         (let* ((j (let d1 ((k i))
                     (if (and (< k n) (%inf-digit? (at k))) (d1 (+ k 1)) k)))
                (j (if (and (< j n) (string=? (at j) ".")
                            (not (string=? (peek2 j) "..")))
                       (let d2 ((k (+ j 1)))
                         (if (and (< k n) (%inf-digit? (at k))) (d2 (+ k 1)) k))
                       j))
                (j (if (and (< j n) (or (string=? (at j) "e") (string=? (at j) "E")))
                       (let* ((k1 (+ j 1))
                              (k2 (if (and (< k1 n)
                                           (or (string=? (at k1) "+") (string=? (at k1) "-")))
                                      (+ k1 1)
                                      k1)))
                         (let d3 ((k k2))
                           (if (and (< k n) (%inf-digit? (at k))) (d3 (+ k 1)) k)))
                       j))
                (raw (substring s i j))
                (norm (if (string=? (substring raw 0 1) ".")
                          (string-append "0" raw)
                          raw))
                (num (string->number norm)))
           (unless num
             (error (format "infix: invalid number literal ~s" raw)))
           (emit! 'num num)
           (loop j)))

        ;; Identifiers & keywords
        ((%inf-alpha? (at i))
         (let scan ((j (+ i 1)))
           (if (and (< j n) (%inf-ident-cont? (at j)))
               (scan (+ j 1))
               (let* ((word (substring s i j))
                      (sym  (string->symbol word)))
                 (emit! 'ident sym)
                 (loop j)))))

        ;; Two-character operators
        ((member (peek2 i) '("**" "//" "==" "!=" "<=" ">=" "<<" ">>" "+=" "-=" "*=" "/="))
         (emit! 'op (string->symbol (peek2 i)))
         (loop (+ i 2)))

        ;; Single-character operators & punctuation
        ((member (at i) '("+" "-" "*" "/" "%" "@" "=" "<" ">" "&" "|" "^" "~"
                          "(" ")" "[" "]" "," ":" "."))
         (emit! 'op (string->symbol (at i)))
         (loop (+ i 1)))

        (else
         (error (format "infix: unexpected character ~s at position ~a" (at i) i)))))))

;; ==================== Parser State Helpers ====================

(define (%inf-make-parser tok-vec)
  (vector tok-vec 0 (vector-length tok-vec)))

(define (%inf-peek st)
  (vector-ref (vector-ref st 0) (vector-ref st 1)))

(define (%inf-peek-kind st) (car (%inf-peek st)))
(define (%inf-peek-val st)  (cdr (%inf-peek st)))

(define (%inf-next! st)
  (let ((tok (%inf-peek st))
        (pos (vector-ref st 1))
        (len (vector-ref st 2)))
    (when (< (+ pos 1) len)
      (vector-set! st 1 (+ pos 1)))
    tok))

(define (%inf-match-op? st sym)
  (and (eq? (%inf-peek-kind st) 'op)
       (eq? (%inf-peek-val st) sym)))

(define (%inf-match-kw? st sym)
  (and (eq? (%inf-peek-kind st) 'ident)
       (eq? (%inf-peek-val st) sym)))

(define (%inf-expect-op! st sym)
  (if (%inf-match-op? st sym)
      (%inf-next! st)
      (error (format "infix: expected '~a', got ~s" sym (%inf-peek st)))))

;; ==================== Slice Helpers ====================

(define (%inf-slice-call? expr)
  (and (pair? expr)
       (= (length expr) 2)
       (let ((arg (cadr expr)))
         (and (pair? arg)
              (eq? (car arg) 'list)
              (pair? (cdr arg))
              (equal? (cadr arg) ''%slice-spec)))))

;; Parse PyTorch/NumPy bracket slice items inside `[ ... ]`:
;;   t[2:6, :]       -> (t (list '%slice-spec (list 'slice 2 6 #f) (list 'slice #f #f #f)))
;;   t[(t > 0)]      -> (t (list '%slice-spec (> t 0)))
;;   t[..., None, :] -> (t (list '%slice-spec '... 'None (list 'slice #f #f #f)))
(define (%inf-parse-slice-spec st)
  (%inf-expect-op! st (string->symbol "["))
  (let loop ((items '()))
    (cond
      ((%inf-match-op? st (string->symbol "]"))
       (%inf-next! st)
       (cons 'list (cons ''%slice-spec (reverse items))))
      (else
       (let ((item (%inf-parse-slice-item st)))
         (when (%inf-match-op? st (string->symbol ","))
           (%inf-next! st))
         (loop (cons item items)))))))

(define (%inf-slice-item-end? st)
  (or (%inf-match-op? st (string->symbol ","))
      (%inf-match-op? st (string->symbol "]"))
      (eq? (%inf-peek-kind st) 'eof)))

(define (%inf-parse-slice-item st)
  (cond
    ;; Ellipsis ...
    ((eq? (%inf-peek-kind st) 'ellipsis)
     (%inf-next! st)
     ''...)
    ;; None / none
    ((and (eq? (%inf-peek-kind st) 'ident)
          (or (eq? (%inf-peek-val st) 'None) (eq? (%inf-peek-val st) 'none)))
     (%inf-next! st)
     ''None)
    (else
     (let ((p0 #f) (has0 #f))
       (unless (or (%inf-match-op? st ':) (%inf-slice-item-end? st))
         (set! p0 (%inf-parse-expr st))
         (set! has0 #t))
       (if (not (%inf-match-op? st ':))
           (if has0 p0 (error "infix: empty slice item inside '[...]'"))
           (begin
             (%inf-next! st)  ; consume first ':'
             (let ((p1 #f) (p2 #f))
               (unless (or (%inf-match-op? st ':) (%inf-slice-item-end? st))
                 (set! p1 (%inf-parse-expr st)))
               (when (%inf-match-op? st ':)
                 (%inf-next! st)  ; consume second ':'
                 (unless (%inf-slice-item-end? st)
                   (set! p2 (%inf-parse-expr st))))
               (list 'list ''slice p0 p1 p2))))))))

;; ==================== Recursive-Descent Grammar ====================

(define (%inf-parse-expr st)
  (%inf-parse-assign st))

(define (%inf-parse-assign st)
  (let ((lhs (%inf-parse-or st)))
    (cond
      ((%inf-match-op? st '=)
       (%inf-next! st)
       (let ((rhs (%inf-parse-assign st)))
         (cond
           ((symbol? lhs)
            (list 'set! lhs rhs))
           ((%inf-slice-call? lhs)
            (list (car lhs) (cadr lhs) rhs))
           (else
            (error (format "infix: invalid assignment target ~s" lhs))))))
      ((and (eq? (%inf-peek-kind st) 'op)
            (memq (%inf-peek-val st) '(+= -= *= /=)))
       (let* ((op (%inf-peek-val st))
              (base (cond ((eq? op '+=) '+)
                          ((eq? op '-=) '-)
                          ((eq? op '*=) '*)
                          (else '/))))
         (%inf-next! st)
         (let ((rhs (%inf-parse-assign st)))
           (unless (symbol? lhs)
             (error (format "infix: compound assignment requires variable target, got ~s" lhs)))
           (list 'set! lhs (list base lhs rhs)))))
      (else lhs))))

(define (%inf-parse-or st)
  (let loop ((acc (%inf-parse-and st)))
    (if (%inf-match-kw? st 'or)
        (begin (%inf-next! st)
               (loop (list 'or acc (%inf-parse-and st))))
        acc)))

(define (%inf-parse-and st)
  (let loop ((acc (%inf-parse-not st)))
    (if (%inf-match-kw? st 'and)
        (begin (%inf-next! st)
               (loop (list 'and acc (%inf-parse-not st))))
        acc)))

(define (%inf-parse-not st)
  (if (%inf-match-kw? st 'not)
      (begin (%inf-next! st)
             (list 'not (%inf-parse-not st)))
      (%inf-parse-cmp st)))

(define (%inf-cmp-op? tok)
  (and (eq? (car tok) 'op)
       (memq (cdr tok) '(== != < <= > >=))))

(define (%inf-map-cmp-op sym)
  (if (eq? sym '==) '= sym))

(define (%inf-build-cmp-chain first pairs)
  ;; pairs = ((op1 . rhs1) (op2 . rhs2) ...)
  (cond
    ((null? pairs) first)
    ((null? (cdr pairs))
     (list (caar pairs) first (cdar pairs)))
    (else
     ;; If all comparison ops are identical (e.g. 0 < x < 1), emit (< 0 x 1),
     ;; which works natively on both scalars and PyTorch tensors!
     (let ((op0 (caar pairs)))
       (if (every (lambda (p) (eq? (car p) op0)) pairs)
           (cons op0 (cons first (map cdr pairs)))
           ;; Mixed comparison chain (e.g. 0 <= x < 1): bind intermediate values once
           ;; and combine pairwise with `&` (works for both Scheme bools and Bool tensors!).
           (let loop ((prev first) (rest pairs) (bindings '()) (checks '()))
             (let* ((op (caar rest))
                    (rhs (cdar rest))
                    (has-next (not (null? (cdr rest)))))
               (if (and has-next (not (symbol? rhs)) (not (number? rhs)))
                   (let ((tmp (gensym "cmp")))
                     (loop tmp (cdr rest)
                           (cons (list tmp rhs) bindings)
                           (cons (list op prev tmp) checks)))
                   (let ((new-checks (cons (list op prev rhs) checks)))
                     (if has-next
                         (loop rhs (cdr rest) bindings new-checks)
                         (let ((body (cons '& (reverse new-checks))))
                           (if (null? bindings)
                               body
                               (list 'let* (reverse bindings) body)))))))))))))

(define (%inf-parse-cmp st)
  (let ((first (%inf-parse-bitor st)))
    (let loop ((pairs '()))
      (if (%inf-cmp-op? (%inf-peek st))
          (let ((op (%inf-map-cmp-op (cdr (%inf-next! st))))
                (rhs (%inf-parse-bitor st)))
            (loop (cons (cons op rhs) pairs)))
          (%inf-build-cmp-chain first (reverse pairs))))))

(define (%inf-parse-bitor st)
  (let loop ((acc (%inf-parse-bitxor st)))
    (if (%inf-match-op? st '|)
        (begin (%inf-next! st)
               (loop (list '| acc (%inf-parse-bitxor st))))
        acc)))

(define (%inf-parse-bitxor st)
  (let loop ((acc (%inf-parse-bitand st)))
    (if (%inf-match-op? st '^)
        (begin (%inf-next! st)
               (loop (list '^ acc (%inf-parse-bitand st))))
        acc)))

(define (%inf-parse-bitand st)
  (let loop ((acc (%inf-parse-shift st)))
    (if (%inf-match-op? st '&)
        (begin (%inf-next! st)
               (loop (list '& acc (%inf-parse-shift st))))
        acc)))

(define (%inf-parse-shift st)
  (let loop ((acc (%inf-parse-add st)))
    (cond
      ((%inf-match-op? st '<<)
       (%inf-next! st)
       (loop (list '<< acc (%inf-parse-add st))))
      ((%inf-match-op? st '>>)
       (%inf-next! st)
       (loop (list '>> acc (%inf-parse-add st))))
      (else acc))))

(define (%inf-parse-add st)
  (let loop ((acc (%inf-parse-mul st)))
    (cond
      ((%inf-match-op? st '+)
       (%inf-next! st)
       (loop (list '+ acc (%inf-parse-mul st))))
      ((%inf-match-op? st '-)
       (%inf-next! st)
       (loop (list '- acc (%inf-parse-mul st))))
      (else acc))))

(define (%inf-parse-mul st)
  (let loop ((acc (%inf-parse-unary st)))
    (if (and (eq? (%inf-peek-kind st) 'op)
             (memq (%inf-peek-val st) '(* / // % @)))
        (let ((op (cdr (%inf-next! st))))
          (loop (list op acc (%inf-parse-unary st))))
        acc)))

(define (%inf-parse-unary st)
  (cond
    ((%inf-match-op? st '+)
     (%inf-next! st)
     (%inf-parse-unary st))
    ((%inf-match-op? st '-)
     (%inf-next! st)
     (list '- (%inf-parse-unary st)))
    ((%inf-match-op? st '~)
     (%inf-next! st)
     (list '~ (%inf-parse-unary st)))
    (else (%inf-parse-power st))))

(define (%inf-parse-power st)
  (let ((base (%inf-parse-postfix st)))
    (if (%inf-match-op? st '**)
        (begin (%inf-next! st)
               (list '** base (%inf-parse-unary st)))
        base)))

(define (%inf-parse-arg-list st)
  (%inf-expect-op! st (string->symbol "("))
  (if (%inf-match-op? st (string->symbol ")"))
      (begin (%inf-next! st) '())
      (let loop ((args (list (%inf-parse-expr st))))
        (if (%inf-match-op? st (string->symbol ","))
            (begin (%inf-next! st)
                   (if (%inf-match-op? st (string->symbol ")"))
                       (begin (%inf-next! st) (reverse args))
                       (loop (cons (%inf-parse-expr st) args))))
            (begin (%inf-expect-op! st (string->symbol ")"))
                   (reverse args))))))

(define (%inf-parse-postfix st)
  (let loop ((expr (%inf-parse-primary st)))
    (cond
      ;; Function call: f(a, b, ...)
      ((%inf-match-op? st (string->symbol "("))
       (let ((args (%inf-parse-arg-list st)))
         (loop (cons expr args))))

      ;; Tensor slicing / indexing: t[1:4, :], t[i], t[(t > 0)]
      ((%inf-match-op? st (string->symbol "["))
       (let ((spec (%inf-parse-slice-spec st)))
         (loop (list expr spec))))

      ;; Method call / property: x.grad -> (x 'grad), x.reshape(2, 3) -> (x 'reshape 2 3)
      ((%inf-match-op? st (string->symbol "."))
       (%inf-next! st)
       (unless (eq? (%inf-peek-kind st) 'ident)
         (error (format "infix: expected method name after '.', got ~s" (%inf-peek st))))
       (let ((meth (cdr (%inf-next! st))))
         (if (%inf-match-op? st (string->symbol "("))
             (let ((args (%inf-parse-arg-list st)))
               (loop (cons expr (cons (list 'quote meth) args))))
             (loop (list expr (list 'quote meth))))))

      (else expr))))

(define (%inf-parse-primary st)
  (let ((tok (%inf-peek st)))
    (cond
      ((eq? (car tok) 'num)  (%inf-next! st) (cdr tok))
      ((eq? (car tok) 'str)  (%inf-next! st) (cdr tok))
      ((eq? (car tok) 'bool) (%inf-next! st) (cdr tok))
      ((eq? (car tok) 'lisp) (%inf-next! st) (cdr tok))
      ((eq? (car tok) 'quote)
       (%inf-next! st)
       (list 'quote (cdr tok)))
      ((eq? (car tok) 'ident)
       (%inf-next! st)
       (let ((sym (cdr tok)))
         (cond ((or (eq? sym 'true) (eq? sym 'True)) #t)
               ((or (eq? sym 'false) (eq? sym 'False)) #f)
               (else sym))))
      ((%inf-match-op? st (string->symbol "("))
       (%inf-next! st)
       (let ((e (%inf-parse-expr st)))
         (%inf-expect-op! st (string->symbol ")"))
         e))
      (else
       (error (format "infix: unexpected token ~s" tok))))))

(define (%infix-parse-string str)
  (let* ((toks (%inf-tokenize str))
         (st   (%inf-make-parser toks))
         (expr (%inf-parse-expr st)))
    (unless (eq? (%inf-peek-kind st) 'eof)
      (error (format "infix: unexpected trailing token ~s in ~s" (%inf-peek st) str)))
    expr))

;; ==================== Unquoted S-Expression Infix Mode ====================
;; Handles forms like:
;;   (infix (a + b) * c)
;;   (infix learning-rate * grad + bias)
;;   (infix (sin x) ** 2 + (cos x) ** 2)

(define %inf-sexpr-binops
  '(+ - * / // % @ ** = == != < <= > >= & | ^ << >> and or += -= *= /=))

(define (%inf-sexpr-infix-list? form)
  ;; A sublist like (a + b) or ((a + b) * c) is an infix group when its second
  ;; element is a binary infix operator (whereas (+ a b) and (sin x) are normal prefix calls).
  (and (pair? form)
       (pair? (cdr form))
       (pair? (cddr form))
       (symbol? (cadr form))
       (memq (cadr form) %inf-sexpr-binops)
       #t))

(define (%inf-sexpr->tokens forms)
  (let ((toks '()))
    (for-each
      (lambda (x)
        (cond
          ((and (symbol? x) (or (memq x %inf-sexpr-binops) (memq x '(~ not))))
           (if (memq x '(and or not))
               (set! toks (cons (cons 'ident x) toks))
               (set! toks (cons (cons 'op x) toks))))
          ((%inf-sexpr-infix-list? x)
           (set! toks (cons (cons 'lisp (%infix-parse-forms x)) toks)))
          (else
           (set! toks (cons (cons 'lisp x) toks)))))
      forms)
    (list->vector (reverse (cons (cons 'eof #f) toks)))))

(define (%infix-parse-forms forms)
  (cond
    ((null? forms)
     (error "infix: empty expression"))
    ((and (null? (cdr forms)) (string? (car forms)))
     (%infix-parse-string (car forms)))
    ((and (null? (cdr forms)) (%inf-sexpr-infix-list? (car forms)))
     (%infix-parse-forms (car forms)))
    ((null? (cdr forms))
     (car forms))
    (else
     (let* ((toks (%inf-sexpr->tokens forms))
            (st   (%inf-make-parser toks))
            (expr (%inf-parse-expr st)))
       (unless (eq? (%inf-peek-kind st) 'eof)
         (error (format "infix: unexpected trailing token ~s" (%inf-peek st))))
       expr))))

;; ==================== Public API ====================

(define (infix-expand form)
  "Expand an infix string or token list into its LiTorch Scheme S-expression without evaluating it.
Examples:
  (infix-expand \"(a+b)*c\")      => (* (+ a b) c)
  (infix-expand \"W @ x + b\")    => (+ (@ W x) b)
  (infix-expand '((a + b) * c)) => (* (+ a b) c)"
  (cond
    ((string? form) (%infix-parse-string form))
    ((pair? form)   (%infix-parse-forms form))
    (else form)))

(define-macro (infix . args)
  "Expand and evaluate an infix mathematical / PyTorch expression at compile time.
Supports three styles:
  1. Curly-brace syntax (reader sugar): {(a+b)*c}  {W @ x + b}  {sin(x)**2 + cos(x)**2}
  2. String form:                       (infix \"(a+b)*c\")
  3. Unquoted S-expression form:        (infix (a + b) * c)  (infix lr * grad + bias)

Operators (PyTorch precedence, lowest to highest):
  =, +=, -=, *=, /=   assignment (including slice assignment t[1:3] = 0.0)
  or, and, not        short-circuit logical operators
  ==, !=, <, <=, >, >= comparisons with chaining (0 < x < 1)
  |, ^, &, <<, >>     bitwise & boolean-mask operators
  +, -                addition & subtraction
  *, /, //, %, @      multiply, true div, floor div, modulo, matmul
  +, -, ~             unary prefix (binds looser than **: -x**2 => (- (** x 2)))
  **                  right-associative power (2**3**2 => 512)
  f(x), t[1:4, :], x.m calls, PyTorch tensor slicing, and OOP method dispatch

Escape arbitrary Scheme identifiers/expressions inside strings or {...} with $name or $(expr)."
  (%infix-parse-forms args))
