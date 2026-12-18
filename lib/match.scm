;; ============================================================================
;; lib/match.scm — Algebraic Pattern Matching for LiTorch
;; ============================================================================
;;
;; Provides expressive, macro-compiled pattern matching over Scheme values,
;; lists, dotted pairs, vectors, dicts, OOP class instances, and PyTorch Tensor
;; shapes, with `when` guard clauses and `and`/`or`/`not`/`?` combinators.
;;
;; Syntax:
;;   (match expr
;;     (pattern body ...)
;;     (pattern (when guard) body ...)
;;     ...)
;;
;;   (match-lambda (pat body ...) ...)
;;   (match-let ((pat expr) ...) body ...)
;;
;; Supported patterns:
;;   _                         wildcard (matches anything)
;;   x                         variable binding
;;   42 / "hi" / #t / #f / #\a literal match (equal?)
;;   'sym / '(a b)             quoted datum match (equal?)
;;   (p1 p2 ...)               proper list match (also handles dotted (h . t))
;;   (cons p1 p2)              pair destructuring
;;   (list p1 p2 ...)          explicit proper list match
;;   (vec p1 p2 ...)           vector match
;;   (? pred [pat])            predicate test (and optional nested pattern)
;;   (and p1 p2 ...)           conjunction / as-pattern: (and whole (a b))
;;   (or p1 p2 ...)            disjunction (alternatives)
;;   (not p)                   negation
;;   (dict (k1 p1) ...)        dict key-value destructuring
;;   (obj Class (f1 p1) ...)   OOP instance class + field destructuring
;;   (tensor shape-pat [dt])   PyTorch Tensor shape (and optional dtype) match

(define %match-gensym-seq 0)

(define (%match-gensym prefix)
  (set! %match-gensym-seq (+ %match-gensym-seq 1))
  (string->symbol (format "%m_~a_~a" prefix %match-gensym-seq)))

(define (%match-compile-pat pat val-sym ok-expr fail-sym)
  "Compile pattern `pat` matching value in `val-sym`; run `ok-expr` on success or `(fail-sym)` on failure."
  (cond
    ;; Wildcard
    ((eq? pat '_) ok-expr)

    ;; Empty list literal
    ((null? pat)
     `(if (null? ,val-sym) ,ok-expr (,fail-sym)))

    ;; Atomic literals (numbers, strings, booleans, chars)
    ((or (number? pat) (string? pat) (boolean? pat) (char? pat))
     `(if (equal? ,val-sym ,pat) ,ok-expr (,fail-sym)))

    ;; Variable binding
    ((symbol? pat)
     `(let ((,pat ,val-sym)) ,ok-expr))

    ;; Vector literal pattern #(p1 p2 ...)
    ((vector? pat)
     (%match-compile-pat (cons 'vec (vector->list pat)) val-sym ok-expr fail-sym))

    ;; Compound patterns
    ((pair? pat)
     (let ((head (car pat))
           (tail (cdr pat)))
       (cond
         ;; Quoted datum: 'foo or '(1 2)
         ((eq? head 'quote)
          `(if (equal? ,val-sym ,pat) ,ok-expr (,fail-sym)))

         ;; Predicate pattern: (? pred) or (? pred sub-pat)
         ((eq? head '?)
          (let ((pred (car tail))
                (rest (cdr tail)))
            (if (null? rest)
                `(if (,pred ,val-sym) ,ok-expr (,fail-sym))
                `(if (,pred ,val-sym)
                     ,(%match-compile-pat (car rest) val-sym ok-expr fail-sym)
                     (,fail-sym)))))

         ;; Conjunction / as-pattern: (and p1 p2 ...)
         ((eq? head 'and)
          (if (null? tail)
              ok-expr
              (%match-compile-pat
                (car tail) val-sym
                (%match-compile-pat (cons 'and (cdr tail)) val-sym ok-expr fail-sym)
                fail-sym)))

         ;; Disjunction: (or p1 p2 ...)
         ((eq? head 'or)
          (cond
            ((null? tail) `(,fail-sym))
            ((null? (cdr tail))
             (%match-compile-pat (car tail) val-sym ok-expr fail-sym))
            (else
             (let ((next-f (%match-gensym "or")))
               `(let ((,next-f (lambda ()
                                 ,(%match-compile-pat (cons 'or (cdr tail)) val-sym ok-expr fail-sym))))
                  ,(%match-compile-pat (car tail) val-sym ok-expr next-f))))))

         ;; Negation: (not p)
         ((eq? head 'not)
          (let ((inner-f (%match-gensym "not")))
            `(let ((,inner-f (lambda () ,ok-expr)))
               ,(%match-compile-pat (car tail) val-sym `(,fail-sym) inner-f))))

         ;; Explicit pair: (cons p1 p2)
         ((eq? head 'cons)
          (let ((a (%match-gensym "car"))
                (d (%match-gensym "cdr")))
            `(if (pair? ,val-sym)
                 (let ((,a (car ,val-sym))
                       (,d (cdr ,val-sym)))
                   ,(%match-compile-pat (car tail) a
                      (%match-compile-pat (cadr tail) d ok-expr fail-sym)
                      fail-sym))
                 (,fail-sym))))

         ;; Explicit list: (list p1 p2 ...)
         ((eq? head 'list)
          (%match-compile-list-pat tail val-sym ok-expr fail-sym))

         ;; Vector: (vec p1 p2 ...)
         ((eq? head 'vec)
          (let ((len (length tail)))
            `(if (and (vector? ,val-sym) (= (vector-length ,val-sym) ,len))
                 ,(let loop ((ps tail) (i 0))
                    (if (null? ps)
                        ok-expr
                        (let ((ev (%match-gensym "ve")))
                          `(let ((,ev (vector-ref ,val-sym ,i)))
                             ,(%match-compile-pat (car ps) ev (loop (cdr ps) (+ i 1)) fail-sym)))))
                 (,fail-sym))))

         ;; Dict destructuring: (dict (k1 p1) (k2 p2) ...)
         ((eq? head 'dict)
          `(if (dict? ,val-sym)
               ,(let loop ((kvs tail))
                  (if (null? kvs)
                      ok-expr
                      (let* ((kv   (car kvs))
                             (k    (car kv))
                             (kexp (if (or (string? k) (and (pair? k) (eq? (car k) 'quote))) k (list 'quote k)))
                             (p    (cadr kv))
                             (vv   (%match-gensym "dv")))
                        `(if (dict-has? ,val-sym ,kexp)
                             (let ((,vv (dict-ref ,val-sym ,kexp)))
                               ,(%match-compile-pat p vv (loop (cdr kvs)) fail-sym))
                             (,fail-sym)))))
               (,fail-sym)))

         ;; OOP instance destructuring: (obj ClassName (field1 p1) ...)
         ((eq? head 'obj)
          (let ((cls (car tail))
                (fspecs (cdr tail)))
            `(if (is-a? ,val-sym ,cls)
                 ,(let loop ((fs fspecs))
                    (if (null? fs)
                        ok-expr
                        (let* ((fsp (car fs))
                               (fn  (car fsp))
                               (fexp (if (and (pair? fn) (eq? (car fn) 'quote)) fn (list 'quote fn)))
                               (p   (cadr fsp))
                               (fv  (%match-gensym "fv")))
                          `(if (has-field? ,val-sym ,fexp)
                               (let ((,fv (field ,val-sym ,fexp)))
                                 ,(%match-compile-pat p fv (loop (cdr fs)) fail-sym))
                               (,fail-sym)))))
                 (,fail-sym))))

         ;; PyTorch Tensor shape & optional dtype destructuring:
         ;; (tensor (B C H W)) or (tensor shape-var) or (tensor (B C) 'float32)
         ((eq? head 'tensor)
          (let ((sh-pat (if (pair? tail) (car tail) '_))
                (dt-pat (if (and (pair? tail) (pair? (cdr tail))) (cadr tail) '_))
                (sh-v   (%match-gensym "tsh"))
                (dt-v   (%match-gensym "tdt")))
            `(if (tensor? ,val-sym)
                 (let ((,sh-v (,val-sym 'shape))
                       (,dt-v (,val-sym 'dtype)))
                   ,(%match-compile-pat sh-pat sh-v
                      (%match-compile-pat dt-pat dt-v ok-expr fail-sym)
                      fail-sym))
                 (,fail-sym))))

         ;; Default: treat compound pattern `(p1 p2 ...)` or `(h . t)` as pair/list destructuring!
         (else
          (%match-compile-list-pat pat val-sym ok-expr fail-sym)))))

    (else (error "match: unsupported pattern:" pat))))

(define (%match-compile-list-pat pat val-sym ok-expr fail-sym)
  (cond
    ((null? pat)
     `(if (null? ,val-sym) ,ok-expr (,fail-sym)))
    ((pair? pat)
     (let ((a (%match-gensym "hd"))
           (d (%match-gensym "tl")))
       `(if (pair? ,val-sym)
            (let ((,a (car ,val-sym))
                  (,d (cdr ,val-sym)))
              ,(%match-compile-pat (car pat) a
                 (%match-compile-list-pat (cdr pat) d ok-expr fail-sym)
                 fail-sym))
            (,fail-sym))))
    (else
     ;; Dotted tail variable/pattern: `(a b . rest)`
     (%match-compile-pat pat val-sym ok-expr fail-sym))))

(define (%match-compile-clauses val-sym clauses)
  (if (null? clauses)
      `(error "match: no matching clause for value:" ,val-sym)
      (let* ((cl     (car clauses))
             (pat    (car cl))
             (rest   (cdr cl))
             (fail-s (%match-gensym "fail"))
             (has-guard? (and (pair? rest) (pair? (car rest)) (eq? (caar rest) 'when)))
             (guard  (if has-guard? (cadar rest) #t))
             (body   (if has-guard? (cdr rest) rest))
             (body-e (if (= (length body) 1) (car body) (cons 'begin body)))
             (ok-e   (if has-guard?
                         `(if ,guard ,body-e (,fail-s))
                         body-e)))
        `(let ((,fail-s (lambda () ,(%match-compile-clauses val-sym (cdr clauses)))))
           ,(%match-compile-pat pat val-sym ok-e fail-s)))))

(define-macro (match expr . clauses)
  "Algebraic pattern matching over values, lists, dotted pairs, vectors, dicts, OOP objects, and PyTorch Tensor shapes.
Usage: `(match val (pat [(when guard)] body ...) ...)`."
  (let ((v (%match-gensym "val")))
    `(let ((,v ,expr))
       ,(%match-compile-clauses v clauses))))

(define-macro (match-lambda . clauses)
  "Create a 1-argument function that pattern-matches its argument via `match`."
  (let ((arg (%match-gensym "arg")))
    `(lambda (,arg) (match ,arg ,@clauses))))

(define-macro (match-let bindings . body)
  "Destructuring `let` binding one or more patterns via `match`: `(match-let (((a b) '(1 2))) (+ a b))`."
  (if (null? bindings)
      (if (= (length body) 1) (car body) (cons 'begin body))
      (let ((b (car bindings)))
        `(match ,(cadr b)
           (,(car b) (match-let ,(cdr bindings) ,@body))))))
