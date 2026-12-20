;; ============================================================================
;; packages/sat/formula.scm — Symbolic SAT Model, Tseitin CNF, Cardinality,
;;                            Pseudo-Boolean Constraints & DIMACS I/O
;; ============================================================================

;; ==================== Canonical Variable Keys ====================

(define (%sat-var-key name)
  (cond ((string? name) (string-append "s:" name))
        ((symbol? name) (string-append "y:" (symbol->string name)))
        ((integer? name) (string-append "i:" (format "~a" name)))
        (else (string-append "e:" (format "~a" name)))))

;; ==================== SatModel (Symbolic OOP Frontend) ====================

(define-class SatModel ()
  "High-level symbolic SAT modeling frontend wrapping `CDCLSolver`.
Supports arbitrary Lisp keys (symbols, strings, lists like `'(cell 0 3 5)`),
Tseitin compilation of arbitrary nested Boolean S-expressions, Sinz Sequential
Counter cardinality constraints, BDD-compiled Pseudo-Boolean linear constraints,
incremental `push!`/`pop!`, assumptions, and model decoding!

Usage:
  (define m (SatModel))
  (m 'add-formula! '(=> (and a b) c))
  (m 'add-formula! '(xor a c))
  (m 'at-most-k! '(a b c d) 2)
  (m 'solve)  ; => #dict(a -> #t, b -> #f, ...)"
  (fields
    (solver #f)
    (key->var #f)         ; dict: canonical key -> integer var ID
    (var->name #f)        ; dict: string(var ID) -> original user name
    (user-vars '()))      ; list of (name . var-id) in declaration order

  (constructor args
    (let ((init-cap (if (and (pair? args) (integer? (car args))) (car args) 32)))
      (setq solver    (CDCLSolver init-cap)
            key->var  (make-dict)
            var->name (make-dict)
            user-vars '())))

  (method (solver) solver)
  (method (stats)  (solver 'stats))
  (method (user-vars) user-vars)

  (method (var name)
    "Get or create the integer literal for symbolic variable `name` (symbol, string, or S-expr)."
    (if (integer? name)
        (begin
          (solver '%ensure-var! (abs name))
          name)
        (let ((k (%sat-var-key name)))
          (if (dict-has? key->var k)
              (dict-ref key->var k)
              (let ((v (solver 'new-var!)))
                (dict-set! key->var k v)
                (dict-set! var->name (format "~a" v) name)
                (setq user-vars (cons (cons name v) user-vars))
                v)))))

  (method (bool name) (self 'var name))

  (method (fresh-var!)
    "Allocate an internal auxiliary variable (not shown in decoded user models)."
    (solver 'new-var!))

  (method (reserve-vars! n)
    "Reserve integer variable IDs `1..n` before calling encodings that allocate auxiliary variables."
    (solver 'reserve-vars! n))

  (method (lit x)
    "Convert a symbolic literal (`'a`, `'(not a)`, or integer `3` / `-3`) to a signed integer literal."
    (cond
      ((integer? x) (begin (solver '%ensure-var! (abs x)) x))
      ((and (pair? x) (eq? (car x) 'not) (pair? (cdr x)))
       (- (self 'lit (cadr x))))
      (else (self 'var x))))

  (method (add-clause! lits)
    "Add a clause of symbolic or integer literals."
    (solver 'add-clause! (map (lambda (x) (self 'lit x)) lits))
    self)

  (method (push!) (solver 'push!))
  (method (pop!)  (solver 'pop!))

  ;; ---- Tseitin Transformation for Arbitrary Nested Boolean S-Expressions ----

  (method (%tseitin expr)
    "Compile Boolean S-expression `expr` into CNF, returning a literal (or `#t` / `#f`)."
    (cond
      ((boolean? expr) expr)
      ((integer? expr) (begin (solver '%ensure-var! (abs expr)) expr))
      ((or (symbol? expr) (string? expr)) (self 'var expr))
      ((pair? expr)
       (let ((op   (car expr))
             (args (cdr expr)))
         (cond
           ((eq? op 'not)
            (let ((a (self '%tseitin (car args))))
              (cond ((eq? a #t) #f)
                    ((eq? a #f) #t)
                    (else (- a)))))

           ((eq? op 'and)
            (let ((lits '()) (is-false #f))
              (for-each
                (lambda (sub)
                  (unless is-false
                    (let ((l (self '%tseitin sub)))
                      (cond ((eq? l #f) (setq is-false #t))
                            ((eq? l #t) #f)
                            (else (setq lits (cons l lits)))))))
                args)
              (cond
                (is-false #f)
                ((null? lits) #t)
                ((null? (cdr lits)) (car lits))
                (else
                 (let ((z (self 'fresh-var!)))
                   ;; z <=> (l1 & l2 & ...)
                   (for-each (lambda (l) (solver 'add-clause! (list (- z) l))) lits)
                   (solver 'add-clause! (cons z (map (lambda (l) (- l)) lits)))
                   z)))))

           ((eq? op 'or)
            (let ((lits '()) (is-true #f))
              (for-each
                (lambda (sub)
                  (unless is-true
                    (let ((l (self '%tseitin sub)))
                      (cond ((eq? l #t) (setq is-true #t))
                            ((eq? l #f) #f)
                            (else (setq lits (cons l lits)))))))
                args)
              (cond
                (is-true #t)
                ((null? lits) #f)
                ((null? (cdr lits)) (car lits))
                (else
                 (let ((z (self 'fresh-var!)))
                   ;; z <=> (l1 | l2 | ...)
                   (for-each (lambda (l) (solver 'add-clause! (list (- l) z))) lits)
                   (solver 'add-clause! (cons (- z) lits))
                   z)))))

           ((or (eq? op '=>) (eq? op 'implies))
            (self '%tseitin (list 'or (list 'not (car args)) (cadr args))))

           ((or (eq? op '<=>) (eq? op 'iff) (eq? op '=))
            (let ((a (self '%tseitin (car args)))
                  (b (self '%tseitin (cadr args))))
              (cond
                ((eq? a #t) b)
                ((eq? a #f) (if (boolean? b) (not b) (- b)))
                ((eq? b #t) a)
                ((eq? b #f) (- a))
                (else
                 (let ((z (self 'fresh-var!)))
                   ;; z <=> (a <=> b)
                   (solver 'add-clause! (list (- z) (- a) b))
                   (solver 'add-clause! (list (- z) a (- b)))
                   (solver 'add-clause! (list z a b))
                   (solver 'add-clause! (list z (- a) (- b)))
                   z)))))

           ((eq? op 'xor)
            (cond
              ((null? args) #f)
              ((null? (cdr args)) (self '%tseitin (car args)))
              (else
               (let lp ((acc (self '%tseitin (car args))) (rest (cdr args)))
                 (if (null? rest)
                     acc
                     (let ((b (self '%tseitin (car rest))))
                       (lp (cond
                             ((eq? acc #f) b)
                             ((eq? acc #t) (if (boolean? b) (not b) (- b)))
                             ((eq? b #f) acc)
                             ((eq? b #t) (- acc))
                             (else
                              (let ((z (self 'fresh-var!)))
                                (solver 'add-clause! (list (- z) (- acc) (- b)))
                                (solver 'add-clause! (list (- z) acc b))
                                (solver 'add-clause! (list z (- acc) b))
                                (solver 'add-clause! (list z acc (- b)))
                                z)))
                           (cdr rest))))))))

           ((eq? op 'ite)
            (let ((c (self '%tseitin (car args)))
                  (t (self '%tseitin (cadr args)))
                  (e (self '%tseitin (caddr args))))
              (cond
                ((eq? c #t) t)
                ((eq? c #f) e)
                (else (self '%tseitin (list 'and (list '=> c t) (list '=> (list 'not c) e)))))))

           ((eq? op 'nand) (self '%tseitin (list 'not (cons 'and args))))
           ((eq? op 'nor)  (self '%tseitin (list 'not (cons 'or args))))

           ;; Otherwise treat list itself as a compound symbolic variable name like `(cell 0 1 5)`
           (else (self 'var expr)))))
      (else (self 'var expr))))

  (method (add-formula! expr)
    "Assert an arbitrary Boolean S-expression formula (and/or/not/=>/<=>/xor/ite/nand/nor)."
    (cond
      ;; Direct top-level conjunction avoids unnecessary root auxiliary variable
      ((and (pair? expr) (eq? (car expr) 'and))
       (for-each (lambda (sub) (self 'add-formula! sub)) (cdr expr)))
      ;; Direct top-level disjunction of simple literals compiles straight to 1 clause
      ((and (pair? expr) (eq? (car expr) 'or)
            (every (lambda (x)
                     (or (symbol? x) (integer? x)
                         (and (pair? x) (eq? (car x) 'not) (pair? (cdr x))
                              (or (symbol? (cadr x)) (integer? (cadr x))))))
                   (cdr expr)))
       (self 'add-clause! (cdr expr)))
      (else
       (let ((r (self '%tseitin expr)))
         (cond
           ((eq? r #t) #t)
           ((eq? r #f) (solver 'add-clause! '()))
           (else (solver 'add-clause! (list r)))))))
    self)

  ;; ---- Cardinality Constraints (Sinz Sequential Counter) ----

  (method (at-least-one! lits)
    "Assert at least one literal in `lits` is true."
    (self 'add-clause! lits)
    self)

  (method (at-most-one! lits)
    "Assert at most one literal in `lits` is true (pairwise for n<=6, Sinz sequential counter O(n) for n>6)."
    (let* ((ls (map (lambda (x) (self 'lit x)) lits))
           (n  (length ls)))
      (cond
        ((<= n 1) self)
        ((<= n 6)
         (let ((v (list->vector ls)))
           (for* (i 0 n)
             (for* (j (+ i 1) n)
               (solver 'add-clause! (list (- (vector-ref v i)) (- (vector-ref v j)))))))
         self)
        (else
         ;; Sinz sequential counter for k=1: n-1 aux vars s_0..s_{n-2}
         (let ((x (list->vector ls))
               (s (make-vector (- n 1) 0)))
           (for* (i 0 (- n 1)) (vector-set! s i (self 'fresh-var!)))
           (solver 'add-clause! (list (- (vector-ref x 0)) (vector-ref s 0)))
           (for* (i 1 (- n 1))
             (solver 'add-clause! (list (- (vector-ref x i)) (vector-ref s i)))
             (solver 'add-clause! (list (- (vector-ref s (- i 1))) (vector-ref s i)))
             (solver 'add-clause! (list (- (vector-ref x i)) (- (vector-ref s (- i 1))))))
           (solver 'add-clause! (list (- (vector-ref x (- n 1))) (- (vector-ref s (- n 2))))))
         self))))

  (method (exactly-one! lits)
    "Assert exactly one literal in `lits` is true."
    (self 'at-least-one! lits)
    (self 'at-most-one! lits)
    self)

  (method (at-most-k! lits k)
    "Assert at most `k` literals in `lits` are true using the Sinz (2005) Sequential Counter (`O(n*k)` clauses)."
    (let* ((ls (map (lambda (x) (self 'lit x)) lits))
           (n  (length ls)))
      (cond
        ((< k 0) (solver 'add-clause! '()) self)
        ((= k 0)
         (for-each (lambda (l) (solver 'add-clause! (list (- l)))) ls)
         self)
        ((= k 1) (self 'at-most-one! ls))
        ((>= k n) self)
        (else
         (let ((x (list->vector ls))
               ;; s[i][j] for i in 0..n-2, j in 0..k-1
               (s (make-vector (- n 1) #f)))
           (for* (i 0 (- n 1))
             (let ((row (make-vector k 0)))
               (for* (j 0 k) (vector-set! row j (self 'fresh-var!)))
               (vector-set! s i row)))
           (define (sref i j) (vector-ref (vector-ref s i) j))
           ;; i = 0
           (solver 'add-clause! (list (- (vector-ref x 0)) (sref 0 0)))
           (for* (j 1 k)
             (solver 'add-clause! (list (- (sref 0 j)))))
           ;; 1 <= i <= n-2
           (for* (i 1 (- n 1))
             (let ((xi (vector-ref x i)))
               (solver 'add-clause! (list (- xi) (sref i 0)))
               (solver 'add-clause! (list (- (sref (- i 1) 0)) (sref i 0)))
               (for* (j 1 k)
                 (solver 'add-clause! (list (- xi) (- (sref (- i 1) (- j 1))) (sref i j)))
                 (solver 'add-clause! (list (- (sref (- i 1) j)) (sref i j))))
               (solver 'add-clause! (list (- xi) (- (sref (- i 1) (- k 1)))))))
           ;; i = n-1
           (solver 'add-clause! (list (- (vector-ref x (- n 1))) (- (sref (- n 2) (- k 1)))))
           self)))))

  (method (at-least-k! lits k)
    "Assert at least `k` literals in `lits` are true."
    (let* ((ls (map (lambda (x) (self 'lit x)) lits))
           (n  (length ls)))
      (cond
        ((<= k 0) self)
        ((> k n) (solver 'add-clause! '()) self)
        ((= k 1) (self 'at-least-one! ls))
        (else (self 'at-most-k! (map (lambda (l) (- l)) ls) (- n k))))))

  (method (exactly-k! lits k)
    "Assert exactly `k` literals in `lits` are true."
    (self 'at-most-k! lits k)
    (self 'at-least-k! lits k)
    self)

  ;; ---- Pseudo-Boolean (Linear 0-1) Constraints via Memoized BDD-to-CNF ----

  (method (pb-le! weights lits rhs)
    "Assert integer linear 0-1 constraint `sum_i weights[i] * lits[i] <= rhs`.
Supports negative weights (auto-normalized). Compiled via exact memoized BDD-to-CNF."
    (let ((nw '())
          (nl '())
          (b  (inexact->exact (floor rhs))))
      ;; Normalize negative weights & drop zero weights
      (let lp ((ws weights) (ls lits))
        (when (and (pair? ws) (pair? ls))
          (let ((w (inexact->exact (round (car ws))))
                (l (self 'lit (car ls))))
            (cond
              ((> w 0) (setq nw (cons w nw) nl (cons l nl)))
              ((< w 0) (setq nw (cons (- w) nw) nl (cons (- l) nl) b (+ b (- w))))))
          (lp (cdr ws) (cdr ls))))
      (let* ((wv (list->vector (reverse nw)))
             (lv (list->vector (reverse nl)))
             (n  (vector-length wv))
             (total (let lp ((i 0) (acc 0))
                      (if (>= i n) acc (lp (+ i 1) (+ acc (vector-ref wv i)))))))
        (cond
          ((< b 0) (solver 'add-clause! '()) self)
          ((<= total b) self)
          ((every (lambda (w) (= w 1)) nw)
           (self 'at-most-k! (vector->list lv) b))
          (else
           ;; Suffix sums for aggressive BDD pruning
           (let ((rem (make-vector (+ n 1) 0))
                 (memo (make-dict)))
             (let lp ((i (- n 1)))
               (when (>= i 0)
                 (vector-set! rem i (+ (vector-ref rem (+ i 1)) (vector-ref wv i)))
                 (lp (- i 1))))
             (define (build idx cur)
               (cond
                 ((> cur b) #f)
                 ((<= (+ cur (vector-ref rem idx)) b) #t)
                 (else
                  (let ((key (format "~a:~a" idx cur)))
                    (if (dict-has? memo key)
                        (dict-ref memo key)
                        (let* ((lo (build (+ idx 1) cur))
                               (hi (build (+ idx 1) (+ cur (vector-ref wv idx))))
                               (xi (vector-ref lv idx))
                               (res
                                 (cond
                                   ((equal? lo hi) lo)
                                   ((and (eq? lo #t) (eq? hi #f)) (- xi))
                                   (else
                                    (let ((z (self 'fresh-var!)))
                                      ;; z => (if xi then hi else lo)
                                      (unless (eq? lo #t)
                                        (if (eq? lo #f)
                                            (solver 'add-clause! (list (- z) xi))
                                            (solver 'add-clause! (list (- z) lo))))
                                      (unless (eq? hi #t)
                                        (if (eq? hi #f)
                                            (solver 'add-clause! (list (- z) (- xi)))
                                            (solver 'add-clause! (list (- z) (- xi) hi))))
                                      z)))))
                          (dict-set! memo key res)
                          res))))))
             (let ((root (build 0 0)))
               (cond
                 ((eq? root #t) self)
                 ((eq? root #f) (solver 'add-clause! '()) self)
                 (else (solver 'add-clause! (list root)) self)))))))))

  (method (pb-ge! weights lits rhs)
    "Assert integer linear 0-1 constraint `sum_i weights[i] * lits[i] >= rhs`."
    (self 'pb-le! (map (lambda (w) (- w)) weights) lits (- rhs)))

  (method (pb-eq! weights lits rhs)
    "Assert integer linear 0-1 constraint `sum_i weights[i] * lits[i] == rhs`."
    (self 'pb-le! weights lits rhs)
    (self 'pb-ge! weights lits rhs))

  ;; ---- Solving & Decoding ----

  (method (%decode-vec mv)
    (let ((res (make-dict)))
      (for-each
        (lambda (pair)
          (let ((name (car pair))
                (vid  (cdr pair)))
            (let ((k (cond ((symbol? name) name)
                           ((string? name) name)
                           (else (format "~a" name)))))
              (dict-set! res k (vector-ref mv vid)))))
        user-vars)
      res))

  (method (solve . opts)
    "Solve the model. Returns `#f` (UNSAT), `'unknown`, or a `#dict` mapping user variable names -> `#t`/`#f`."
    (let* ((cfg    (%sat-parse-kw opts))
           (assump (map (lambda (x) (self 'lit x)) (dict-ref cfg 'assumptions '())))
           (mv     (apply solver 'solve 'return-vector? #t 'assumptions assump opts)))
      (cond
        ((vector? mv) (self '%decode-vec mv))
        (else mv))))

  (method (sat? . opts)
    "Return `#t` if the model is satisfiable, `#f` otherwise."
    (not (not (apply self 'solve opts))))

  (method (unsat-core)
    "Return the UNSAT core from the last failed assumption solve as symbolic names/literals."
    (map (lambda (l)
           (let* ((v (abs l))
                  (nm (dict-ref var->name (format "~a" v) v)))
             (if (> l 0) nm (list 'not nm))))
         (solver 'unsat-core)))

  (method (all-solutions . opts)
    "Enumerate all distinct solutions over declared user variables (up to `'limit`, default 100)."
    (let* ((cfg   (%sat-parse-kw opts))
           (limit (dict-ref cfg 'limit 100))
           (pvars (map cdr (reverse user-vars))))
      (solver 'push!)
      (let ((sols '()))
        (let lp ((count 0))
          (when (< count limit)
            (let ((mv (solver 'solve 'return-vector? #t)))
              (when (vector? mv)
                (setq sols (cons (self '%decode-vec mv) sols))
                (let ((block (map (lambda (v) (if (vector-ref mv v) (- v) v)) pvars)))
                  (solver 'add-clause! block)
                  (lp (+ count 1)))))))
        (solver 'pop!)
        (reverse sols)))))

;; ==================== One-Line Symbolic Formula Helpers ====================

(define (formula-solve expr)
  "Find a satisfying truth assignment (`#dict`) for Boolean S-expression `expr`, or `#f` if UNSAT."
  (let ((m (SatModel)))
    (m 'add-formula! expr)
    (m 'solve)))

(define (tautology? expr)
  "Return `#t` iff Boolean S-expression `expr` is a tautology (valid under all truth assignments)."
  (let ((m (SatModel)))
    (m 'add-formula! (list 'not expr))
    (not (m 'solve))))

(define (entails? premises conclusion)
  "Return `#t` iff list of `premises` logically entails `conclusion` (`premises |= conclusion`)."
  (let ((m (SatModel)))
    (for-each (lambda (p) (m 'add-formula! p)) premises)
    (m 'add-formula! (list 'not conclusion))
    (not (m 'solve))))

;; ==================== DIMACS CNF & WCNF Parser / Writer ====================

(define (%sat-split-ws str)
  (let ((n (string-length str))
        (toks '())
        (start -1))
    (for* (i 0 n)
      (let* ((c (string-ref str i))
             (ws (or (eq? c #\space) (eq? c #\tab) (eq? c #\newline) (eq? c #\return))))
        (if ws
            (when (>= start 0)
              (setq toks (cons (substring str start i) toks)
                    start -1))
            (when (< start 0)
              (setq start i)))))
    (when (>= start 0)
      (setq toks (cons (substring str start n) toks)))
    (reverse toks)))

(define (%sat-split-lines str)
  (let ((n (string-length str))
        (lines '())
        (start 0))
    (for* (i 0 n)
      (when (eq? (string-ref str i) #\newline)
        (setq lines (cons (substring str start i) lines)
              start (+ i 1))))
    (when (<= start n)
      (setq lines (cons (substring str start n) lines)))
    (reverse lines)))

(define (parse-dimacs-cnf str)
  "Parse a DIMACS CNF string into `#dict('num-vars N 'num-clauses M 'clauses ((...) ...))`."
  (let ((num-vars 0)
        (num-clauses 0)
        (clauses '())
        (cur '()))
    (for-each
      (lambda (line)
        (let ((toks (%sat-split-ws line)))
          (when (pair? toks)
            (let ((head (car toks)))
              (cond
                ((string=? head "c") #f)
                ((string=? head "p")
                 (when (>= (length toks) 4)
                   (setq num-vars    (inexact->exact (string->number (caddr toks)))
                         num-clauses (inexact->exact (string->number (cadddr toks))))))
                ((or (string=? head "%") (string=? head "0")) #f)
                (else
                 (for-each
                   (lambda (tk)
                     (let ((num (try (string->number tk) (catch _ #f))))
                       (when num
                         (let ((iv (inexact->exact num)))
                           (if (= iv 0)
                               (begin
                                 (setq clauses (cons (reverse cur) clauses)
                                       cur '()))
                               (begin
                                 (when (> (abs iv) num-vars) (setq num-vars (abs iv)))
                                 (setq cur (cons iv cur))))))))
                   toks)))))))
      (%sat-split-lines str))
    (when (pair? cur)
      (setq clauses (cons (reverse cur) clauses)))
    (let ((cls (reverse clauses)))
      (make-dict 'num-vars num-vars 'num-clauses (length cls) 'clauses cls))))

(define (load-dimacs-cnf path)
  "Read and parse a DIMACS `.cnf` file from disk."
  (parse-dimacs-cnf (read-file path)))

(define (write-dimacs-cnf num-vars clauses)
  "Format `(num-vars, clauses)` as a standard DIMACS CNF string."
  (let ((lines (list (format "p cnf ~a ~a" num-vars (length clauses)))))
    (for-each
      (lambda (cl)
        (let ((s (string-join (append (map (lambda (l) (format "~a" l)) cl) '("0")) " ")))
          (setq lines (cons s lines))))
      clauses)
    (string-append (string-join (reverse lines) "\n") "\n")))

(define (parse-dimacs-wcnf str)
  "Parse a DIMACS Weighted Partial MaxSAT (`.wcnf`) string into `#dict('num-vars 'top 'hard 'soft)`."
  (let ((num-vars 0)
        (top #f)
        (hard '())
        (soft '()))
    (for-each
      (lambda (line)
        (let ((toks (%sat-split-ws line)))
          (when (pair? toks)
            (let ((head (car toks)))
              (cond
                ((string=? head "c") #f)
                ((string=? head "p")
                 (when (>= (length toks) 4)
                   (setq num-vars (inexact->exact (string->number (caddr toks))))
                   (when (>= (length toks) 5)
                     (setq top (string->number (list-ref toks 4))))))
                ((string=? head "h")
                 ;; New WCNF 2022 format: `h l1 l2 ... 0`
                 (let ((lits '()))
                   (for-each (lambda (tk)
                               (let ((iv (inexact->exact (string->number tk))))
                                 (unless (= iv 0)
                                   (when (> (abs iv) num-vars) (setq num-vars (abs iv)))
                                   (setq lits (cons iv lits)))))
                             (cdr toks))
                   (setq hard (cons (reverse lits) hard))))
                (else
                 (let ((w (try (string->number head) (catch _ #f))))
                   (when w
                     (let ((lits '()))
                       (for-each (lambda (tk)
                                   (let ((iv (inexact->exact (string->number tk))))
                                     (unless (= iv 0)
                                       (when (> (abs iv) num-vars) (setq num-vars (abs iv)))
                                       (setq lits (cons iv lits)))))
                                 (cdr toks))
                       (let ((cl (reverse lits)))
                         (if (and top (>= w top))
                             (setq hard (cons cl hard))
                             (setq soft (cons (cons w cl) soft)))))))))))))
      (%sat-split-lines str))
    (make-dict 'num-vars num-vars 'top top 'hard (reverse hard) 'soft (reverse soft))))
