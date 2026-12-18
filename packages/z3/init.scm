;; ============================================================================
;; lib/z3.scm — Microsoft Z3 SMT Solver Bridge (via Dynamic C FFI)
;; ============================================================================
;;
;; Load via: (import "z3")
;; Setup:    bash scripts/setup_z3.sh   (installs libz3.so into .opt/z3)
;;           or system `libz3.so` / Homebrew `libz3.dylib` on macOS
;;
;; Because SMT-LIB2 uses Lisp S-expressions natively, LiTorch expressions map
;; cleanly onto Z3 with zero C++ compilation overhead!
;;
;; Quick start:
;;   (import "z3")
;;   (define s (Z3Solver))
;;   (s.declare 'x 'Int)
;;   (s.declare 'y 'Int)
;;   (s.assert! '(= (+ (* 2 x) y) 10))
;;   (s.assert! '(and (> x 2) (> y 0)))
;;   (s.check)   ; => 'sat
;;   (s.model)   ; => #dict((x . 3) (y . 4))
;;
;;   ;; Formal theorem proving (proves validity by checking UNSAT of negation):
;;   (z3-prove '(=> (and (> x 0) (> y 0)) (> (+ x y) 0)) '((x Int) (y Int)))  ; => #t

(define (%z3-find-lib)
  (let* ((macos? (eq? (try (os-platform) (catch _ 'linux)) 'macos))
         (cands (if macos?
                    '(".opt/z3/z3/lib/libz3.dylib"
                      "/opt/homebrew/lib/libz3.dylib"
                      "/usr/local/lib/libz3.dylib"
                      "libz3.dylib")
                    '(".opt/z3/z3/lib/libz3.so"
                      "../.opt/z3/z3/lib/libz3.so"
                      "libz3.so"
                      "libz3.so.4"))))
    (let loop ((xs cands))
      (if (null? xs)
          (error "lib/z3.scm: libz3 not found — run `bash scripts/setup_z3.sh` or install libz3")
          (let* ((p   (car xs))
                 (res (or (resolve-load-path p) p))
                 (h   (try (ffi-open res) (catch _ #f))))
            (if h h (loop (cdr xs))))))))

(define %z3-lib (%z3-find-lib))

;; Direct C API bindings into libz3 via libffi
(define %z3-mk-config             (ffi-fn %z3-lib "Z3_mk_config"             'pointer '()))
(define %z3-del-config            (ffi-fn %z3-lib "Z3_del_config"            'void    '(pointer)))
(define %z3-mk-context            (ffi-fn %z3-lib "Z3_mk_context"            'pointer '(pointer)))
(define %z3-del-context           (ffi-fn %z3-lib "Z3_del_context"           'void    '(pointer)))
(define %z3-mk-solver             (ffi-fn %z3-lib "Z3_mk_solver"             'pointer '(pointer)))
(define %z3-solver-inc-ref        (ffi-fn %z3-lib "Z3_solver_inc_ref"        'void    '(pointer pointer)))
(define %z3-solver-dec-ref        (ffi-fn %z3-lib "Z3_solver_dec_ref"        'void    '(pointer pointer)))
(define %z3-solver-push           (ffi-fn %z3-lib "Z3_solver_push"           'void    '(pointer pointer)))
(define %z3-solver-pop            (ffi-fn %z3-lib "Z3_solver_pop"            'void    '(pointer pointer uint32)))
(define %z3-solver-reset          (ffi-fn %z3-lib "Z3_solver_reset"          'void    '(pointer pointer)))
(define %z3-solver-from-string    (ffi-fn %z3-lib "Z3_solver_from_string"    'void    '(pointer pointer string)))
(define %z3-solver-check          (ffi-fn %z3-lib "Z3_solver_check"          'int32   '(pointer pointer)))
(define %z3-solver-get-model      (ffi-fn %z3-lib "Z3_solver_get_model"      'pointer '(pointer pointer)))
(define %z3-model-inc-ref         (ffi-fn %z3-lib "Z3_model_inc_ref"         'void    '(pointer pointer)))
(define %z3-model-dec-ref         (ffi-fn %z3-lib "Z3_model_dec_ref"         'void    '(pointer pointer)))
(define %z3-model-to-string       (ffi-fn %z3-lib "Z3_model_to_string"       'string  '(pointer pointer)))
(define %z3-model-get-num-consts  (ffi-fn %z3-lib "Z3_model_get_num_consts"  'uint32  '(pointer pointer)))
(define %z3-model-get-const-decl  (ffi-fn %z3-lib "Z3_model_get_const_decl"  'pointer '(pointer pointer uint32)))
(define %z3-model-get-const-interp (ffi-fn %z3-lib "Z3_model_get_const_interp" 'pointer '(pointer pointer pointer)))
(define %z3-get-decl-name         (ffi-fn %z3-lib "Z3_get_decl_name"         'pointer '(pointer pointer)))
(define %z3-get-symbol-string     (ffi-fn %z3-lib "Z3_get_symbol_string"     'string  '(pointer pointer)))
(define %z3-ast-to-string         (ffi-fn %z3-lib "Z3_ast_to_string"         'string  '(pointer pointer)))
(define %z3-eval-smtlib2-string   (ffi-fn %z3-lib "Z3_eval_smtlib2_string"   'string  '(pointer string)))
(define %z3-get-full-version      (ffi-fn %z3-lib "Z3_get_full_version"      'string  '()))

(define (z3-version)
  "Return the loaded Z3 shared library version string."
  (%z3-get-full-version))

;; ==================== S-Expression <-> SMT-LIB2 Formatting & Parsing ====================

(define (%z3-expr->smt2 e)
  "Format a LiTorch S-expression (or raw SMT-LIB2 string) into SMT-LIB2 syntax."
  (cond
    ((string? e) e)
    ((boolean? e) (if e "true" "false"))
    ((number? e)
     (if (< e 0) (format "(- ~a)" (- e)) (format "~a" e)))
    ((symbol? e)
     (cond ((eq? e '!=) "distinct")
           ((eq? e 'implies) "=>")
           (else (symbol->string e))))
    ((pair? e)
     (cond
       ((eq? (car e) '!=)
        (format "(distinct ~a)" (string-join (map %z3-expr->smt2 (cdr e)) " ")))
       ((eq? (car e) 'implies)
        (format "(=> ~a)" (string-join (map %z3-expr->smt2 (cdr e)) " ")))
       (else
        (format "(~a)" (string-join (map %z3-expr->smt2 e) " ")))))
    (else (format "~a" e))))

(define (%z3-parse-val-str s)
  "Convert a Z3 AST value string (e.g. \"42\", \"(- 7)\", \"(/ 3.0 2.0)\", \"true\") into a Scheme value."
  (cond
    ((string=? s "true")  #t)
    ((string=? s "false") #f)
    (else
     (let ((forms (try (read-all-string s) (catch _ '()))))
       (if (null? forms)
           s
           (let ((f (car forms)))
             (cond
               ((number? f) f)
               ((and (pair? f) (eq? (car f) '-) (= (length f) 2) (number? (cadr f)))
                (- (cadr f)))
               ((and (pair? f) (eq? (car f) '/) (= (length f) 3)
                     (number? (cadr f)) (number? (caddr f)))
                (/ (* 1.0 (cadr f)) (* 1.0 (caddr f))))
               ((and (pair? f) (eq? (car f) '-) (= (length f) 2)
                     (pair? (cadr f)) (eq? (caadr f) '/))
                (- (/ (* 1.0 (cadr (cadr f))) (* 1.0 (caddr (cadr f))))))
               (else s))))))))

;; ==================== Z3Solver OOP Wrapper ====================

(define-class Z3Solver ()
  "Incremental Z3 SMT Solver accepting Lisp S-expression declarations and constraints."
  (fields cfg ctx solver (decls '()) (closed? #f))

  (constructor ()
    (setq cfg (%z3-mk-config)
          ctx (%z3-mk-context cfg)
          solver (%z3-mk-solver ctx))
    (%z3-solver-inc-ref ctx solver))

  (method (%ensure-open!)
    (when closed? (error "Z3Solver: solver is closed")))

  (method (declare name sort)
    "Declare a symbolic constant: `(s.declare 'x 'Int)`, `'Real`, `'Bool`, or `'(_ BitVec 8)`."
    (self '%ensure-open!)
    (let ((line (format "(declare-const ~a ~a)\n" name (%z3-expr->smt2 sort))))
      (setq decls (cons (cons name sort) decls))
      (%z3-solver-from-string ctx solver line))
    name)

  (method (int name)  "Declare an Int variable."  (self 'declare name 'Int))
  (method (real name) "Declare a Real variable."  (self 'declare name 'Real))
  (method (bool name) "Declare a Bool variable."  (self 'declare name 'Bool))
  (method (bv name bits) "Declare a BitVec variable." (self 'declare name (list '_ 'BitVec bits)))

  (method (assert! expr)
    "Add an S-expression (or SMT-LIB2 string) constraint to the solver."
    (self '%ensure-open!)
    (let ((smt2 (format "(assert ~a)\n" (%z3-expr->smt2 expr))))
      (%z3-solver-from-string ctx solver smt2))
    self)

  (method (push!) "Push an incremental backtracking scope." (self '%ensure-open!) (%z3-solver-push ctx solver) self)
  (method (pop! . rest)
    "Pop `n` (default 1) backtracking scopes."
    (self '%ensure-open!)
    (%z3-solver-pop ctx solver (if (pair? rest) (car rest) 1))
    self)
  (method (reset!) "Reset all assertions." (self '%ensure-open!) (%z3-solver-reset ctx solver) self)

  (method (check)
    "Check satisfiability -> `'sat`, `'unsat`, or `'unknown`."
    (self '%ensure-open!)
    (let ((rc (%z3-solver-check ctx solver)))
      (cond ((= rc 1)  'sat)
            ((= rc -1) 'unsat)
            (else      'unknown))))

  (method (model)
    "Extract satisfying assignment as a Scheme `dict` (mapping variable symbol -> number/bool), or `#f` if unsat."
    (self '%ensure-open!)
    (let ((m (%z3-solver-get-model ctx solver)))
      (if (ffi-null? m)
          #f
          (begin
            (%z3-model-inc-ref ctx m)
            (let ((n (%z3-model-get-num-consts ctx m))
                  (d (make-dict)))
              (for* (i 0 n)
                (let* ((decl   (%z3-model-get-const-decl ctx m i))
                       (sym    (%z3-get-decl-name ctx decl))
                       (name   (%z3-get-symbol-string ctx sym))
                       (interp (%z3-model-get-const-interp ctx m decl))
                       (vstr   (%z3-ast-to-string ctx interp)))
                  (dict-set! d (string->symbol name) (%z3-parse-val-str vstr))))
              (%z3-model-dec-ref ctx m)
              d)))))

  (method (model-string)
    "Return Z3's raw formatted model string."
    (self '%ensure-open!)
    (let ((m (%z3-solver-get-model ctx solver)))
      (if (ffi-null? m)
          ""
          (begin
            (%z3-model-inc-ref ctx m)
            (let ((s (%z3-model-to-string ctx m)))
              (%z3-model-dec-ref ctx m)
              s)))))

  (method (eval-smt2 script-str)
    "Evaluate a raw SMT-LIB2 script string directly in this Z3 context and return Z3's output string."
    (self '%ensure-open!)
    (%z3-eval-smtlib2-string ctx script-str))

  (method (close!)
    (unless closed?
      (setq closed? #t)
      (%z3-solver-dec-ref ctx solver)
      (%z3-del-context ctx)
      (%z3-del-config cfg))
    #t))

;; ==================== High-Level Convenience Helpers ====================

(define (z3-solve constraints vars)
  "Solve a list of S-expression `constraints` over `vars` (`'((x Int) (y Real) ...)`).
Returns a satisfying model `dict`, or `#f` if UNSAT."
  (let ((s (Z3Solver)))
    (for-each (lambda (v) (s 'declare (car v) (cadr v))) vars)
    (for-each (lambda (c) (s 'assert! c)) constraints)
    (let* ((st  (s 'check))
           (res (if (eq? st 'sat) (s 'model) #f)))
      (s 'close!)
      res)))

(define (z3-prove formula vars . rest)
  "Formally prove `formula` is valid for all assignments to `vars` (`'((x Int) ...)`),
optionally given a list of `assumptions`. Returns `#t` if valid (QED), or a counterexample model `dict`."
  (let ((assumptions (if (pair? rest) (car rest) '()))
        (s (Z3Solver)))
    (for-each (lambda (v) (s 'declare (car v) (cadr v))) vars)
    (for-each (lambda (a) (s 'assert! a)) assumptions)
    (s 'assert! (list 'not formula))
    (let* ((st  (s 'check))
           (res (if (eq? st 'unsat) #t (s 'model))))
      (s 'close!)
      res)))
