;; ============================================================================
;; lib/gofai.scm — GOFAI (Good Old-Fashioned AI) Symbolic & Neuro-Symbolic Engine
;; ============================================================================
;;
;; Load via: (import "gofai")
;;
;; A complete classical AI reasoning suite built idiomatically in LiTorch:
;;   1. Unification Engine       — Logic variables (`?x`, `?_`), Robinson unification
;;                                 with occurs-check, deep substitution, standardize-apart.
;;   2. Backward Chaining        — Prolog-style SLD resolution (`KnowledgeBase`) with
;;                                 `and`/`or`/`not` (NAF), arithmetic `is`/comparisons,
;;                                 cycle protection, and full derivation proof trees (`explain`).
;;   3. Forward Chaining & Fuzzy — Fixpoint Datalog / Production Rule engine with
;;                                 MYCIN certainty factors AND differentiable PyTorch
;;                                 Tensor soft-logic (`fuzzy-and`, `fuzzy-or`, `fuzzy-not`).
;;   4. CSP Solver               — Finite-domain Constraint Satisfaction (`CSPSolver`)
;;                                 with AC-3 arc consistency + MRV backtracking.
;;   5. STRIPS Planner           — Classical action-schema planner (`STRIPSPlanner`) with
;;                                 BFS and A* (relaxed delete-free heuristic).
;;   6. Minsky Frame System      — Frame-based semantic network (`FrameKB`) with multiple
;;                                 inheritance, defaults, overrides, and `if-needed` demons.

;; ==================== 1. Logic Variables & Robinson Unification ====================

(define (lvar? x)
  "Return #t if `x` is a logic variable symbol starting with `?` (e.g. `?x`, `?person`, `?_`)."
  (and (symbol? x)
       (let ((s (symbol->string x)))
         (and (>= (string-length s) 2)
              (eq? (string-ref s 0) #\?)))))

(define (wildcard? x)
  "Return #t if `x` is the anonymous wildcard logic variable `?_`."
  (eq? x '?_))

(define (%gofai-assoc-ref env var)
  (let loop ((xs env))
    (cond ((null? xs) #f)
          ((eq? (caar xs) var) (car xs))
          (else (loop (cdr xs))))))

(define (walk term subst)
  "Follow variable bindings in substitution alist `subst` until reaching a non-variable or unbound variable."
  (if (and (lvar? term) (not (wildcard? term)))
      (let ((b (%gofai-assoc-ref subst term)))
        (if b (walk (cdr b) subst) term))
      term))

(define (occurs? var term subst)
  "Occurs-check: return #t if logic variable `var` occurs inside `term` under `subst`."
  (let ((t (walk term subst)))
    (cond
      ((eq? t var) #t)
      ((pair? t) (or (occurs? var (car t) subst)
                     (occurs? var (cdr t) subst)))
      (else #f))))

(define (unify u v . rest)
  "Robinson unification with occurs-check.
Usage: `(unify u v [subst='()])` -> extended substitution alist, or `#f` on failure."
  (let* ((subst (if (null? rest) '() (car rest)))
         (u1    (if (eq? subst #f) #f (walk u subst)))
         (v1    (if (eq? subst #f) #f (walk v subst))))
    (cond
      ((eq? subst #f) #f)
      ((or (wildcard? u1) (wildcard? v1)) subst)
      ((equal? u1 v1) subst)
      ((lvar? u1)
       (if (occurs? u1 v1 subst) #f (cons (cons u1 v1) subst)))
      ((lvar? v1)
       (if (occurs? v1 u1 subst) #f (cons (cons v1 u1) subst)))
      ((and (pair? u1) (pair? v1))
       (let ((s1 (unify (car u1) (car v1) subst)))
         (if (eq? s1 #f) #f (unify (cdr u1) (cdr v1) s1))))
      (else #f))))

(define (substitute term subst)
  "Deeply replace all bound logic variables in `term` according to substitution `subst`."
  (let ((t (walk term subst)))
    (cond
      ((pair? t) (cons (substitute (car t) subst) (substitute (cdr t) subst)))
      (else t))))

(define (collect-lvars term)
  "Return a deduplicated list of all non-wildcard logic variables appearing in `term`."
  (let ((seen '()))
    (define (scan x)
      (cond
        ((and (lvar? x) (not (wildcard? x)))
         (unless (memq x seen) (setq seen (cons x seen))))
        ((pair? x) (scan (car x)) (scan (cdr x)))))
    (scan term)
    (reverse seen)))

(define (ground? term)
  "Return #t if `term` contains no logic variables."
  (cond
    ((lvar? term) #f)
    ((pair? term) (and (ground? (car term)) (ground? (cdr term))))
    (else #t)))

(define %gofai-var-counter 0)

(define (rename-vars term)
  "Standardize apart: replace every logic variable in `term` with a fresh unique `?var_N`."
  (let ((rmap '()))
    (define (ren x)
      (cond
        ((wildcard? x) '?)
        ((lvar? x)
         (let ((b (%gofai-assoc-ref rmap x)))
           (if b
               (cdr b)
               (begin
                 (setq %gofai-var-counter (+ %gofai-var-counter 1))
                 (let ((nv (string->symbol (format "~a_~a" (symbol->string x) %gofai-var-counter))))
                   (setq rmap (cons (cons x nv) rmap))
                   nv)))))
        ((pair? x) (cons (ren (car x)) (ren (cdr x))))
        (else x)))
    ;; Keep wildcards as `?_`
    (define (ren2 x)
      (cond
        ((wildcard? x) '?_)
        ((lvar? x)
         (let ((b (%gofai-assoc-ref rmap x)))
           (if b
               (cdr b)
               (begin
                 (setq %gofai-var-counter (+ %gofai-var-counter 1))
                 (let ((nv (string->symbol (format "~a_~a" (symbol->string x) %gofai-var-counter))))
                   (setq rmap (cons (cons x nv) rmap))
                   nv)))))
        ((pair? x) (cons (ren2 (car x)) (ren2 (cdr x))))
        (else x)))
    (ren2 term)))

;; ==================== 2. Fuzzy & Differentiable Soft-Logic Operators ====================
;; Work seamlessly on BOTH scalar floats (MYCIN / fuzzy logic) AND PyTorch Tensors (autograd)!

(define (fuzzy-not a)
  "Soft logical NOT: `1 - a` (works on floats and PyTorch Tensors with autograd)."
  (- 1.0 a))

(define (fuzzy-and a b . rest)
  "Soft logical AND (default product t-norm `a * b` for smooth gradients; optional `'godel` for `min(a,b)` or `'lukasiewicz`)."
  (let ((mode (if (null? rest) 'product (car rest))))
    (case mode
      ((product)     (* a b))
      ((godel min)   (if (or (tensor? a) (tensor? b)) (tensor-minimum a b) (min a b)))
      ((lukasiewicz) (let ((s (- (+ a b) 1.0)))
                       (if (tensor? s) (tensor-clamp s 0.0 1.0) (max 0.0 s))))
      (else (error "fuzzy-and: unknown mode:" mode)))))

(define (fuzzy-or a b . rest)
  "Soft logical OR (default probabilistic sum `a + b - a*b` for smooth gradients; optional `'godel` for `max(a,b)` or `'lukasiewicz`)."
  (let ((mode (if (null? rest) 'product (car rest))))
    (case mode
      ((product)     (- (+ a b) (* a b)))
      ((godel max)   (if (or (tensor? a) (tensor? b)) (tensor-maximum a b) (max a b)))
      ((lukasiewicz) (let ((s (+ a b)))
                       (if (tensor? s) (tensor-clamp s 0.0 1.0) (min 1.0 s))))
      (else (error "fuzzy-or: unknown mode:" mode)))))

(define (fuzzy-implies a b . rest)
  "Soft implication `a -> b`: Reichenbach `1 - a + a*b` (product) or Lukasiewicz `min(1, 1 - a + b)`."
  (let ((mode (if (null? rest) 'product (car rest))))
    (case mode
      ((product)     (+ (- 1.0 a) (* a b)))
      ((lukasiewicz) (let ((s (+ (- 1.0 a) b)))
                       (if (tensor? s) (tensor-clamp s 0.0 1.0) (min 1.0 s))))
      (else (fuzzy-or (fuzzy-not a) b mode)))))

;; ==================== 3. KnowledgeBase: Backward & Forward Chaining ====================

(define (%gofai-eval-arith expr subst)
  "Evaluate an arithmetic S-expression after substituting logic variables (for `(is ?x (+ ?a ?b))`)."
  (let ((e (substitute expr subst)))
    (cond
      ((number? e) e)
      ((tensor? e) e)
      ((pair? e)
       (let ((op (car e))
             (as (map (lambda (a) (%gofai-eval-arith a subst)) (cdr e))))
         (case op
           ((+)        (apply + as))
           ((-)        (apply - as))
           ((*)        (apply * as))
           ((/)        (apply / as))
           ((modulo %) (modulo (car as) (cadr as)))
           ((quotient //) (quotient (car as) (cadr as)))
           ((abs)      (abs (car as)))
           ((min)      (apply min as))
           ((max)      (apply max as))
           ((sqrt)     (sqrt (car as)))
           ((**)       (** (car as) (cadr as)))
           (else (error "gofai arithmetic: unknown op:" op)))))
      (else (error "gofai arithmetic: unbound or non-numeric term:" e)))))

(define-class KnowledgeBase ()
  "GOFAI Logical Knowledge Base supporting:
  - Horn-clause facts & rules (with optional certainty factors / PyTorch tensor weights)
  - Prolog-style SLD-resolution backward chaining (`query`, `prove`, `explain`)
  - Fixpoint production-rule forward chaining (`forward-chain!`) with provenance & MYCIN CF"
  (fields
    (facts '())          ; list of `(term . cf)` (default cf = 1.0)
    (rules '())          ; list of `(list name head body-goals cf)`
    (justifications (make-dict)) ; fact-key -> `(list rule-name premise-facts cf)`
    (rule-seq 0))

  (constructor () self)

  (method (clear!)
    (setq facts '() rules '() justifications (make-dict) rule-seq 0)
    self)

  (method (%fact-key term)
    (format "~a" term))

  (method (fact! term . rest)
    "Assert a fact `(kb 'fact! '(parent tom bob) [cf=1.0])`. Updates CF via MYCIN combine if already present."
    (let ((cf (if (null? rest) 1.0 (car rest))))
      (let loop ((xs facts) (acc '()) (found? #f))
        (cond
          ((null? xs)
           (if found?
               (setq facts (reverse acc))
               (setq facts (append facts (list (cons term cf))))))
          ((equal? (caar xs) term)
           (let ((combined (fuzzy-or (cdar xs) cf 'product)))
             (loop (cdr xs) (cons (cons term combined) acc) #t)))
          (else (loop (cdr xs) (cons (car xs) acc) found?)))))
    self)

  (method (retract! pattern)
    "Retract all facts unifying with `pattern`."
    (setq facts (filter (lambda (fc) (eq? (unify (car fc) pattern) #f)) facts))
    self)

  (method (rule! head . body-and-opts)
    "Assert a Horn-clause rule:
  `(kb 'rule! head premise1 premise2 ...)`
or with optional name & certainty factor:
  `(kb 'rule! head premise1 ... 'name \"my-rule\" 'cf 0.85)`"
    (let ((rname #f) (cf 1.0) (body '()))
      (let loop ((xs body-and-opts))
        (when (pair? xs)
          (cond
            ((and (eq? (car xs) 'name) (pair? (cdr xs)))
             (setq rname (cadr xs)) (loop (cddr xs)))
            ((and (eq? (car xs) 'cf) (pair? (cdr xs)))
             (setq cf (cadr xs)) (loop (cddr xs)))
            (else
             (setq body (append body (list (car xs))))
             (loop (cdr xs))))))
      (setq rule-seq (+ rule-seq 1))
      (let ((rn (or rname (format "R~a" rule-seq))))
        (setq rules (append rules (list (list rn head body cf))))))
    self)

  (method (fact-cf term)
    "Return the certainty factor (or Tensor truth value) of ground fact `term`, or `0.0` if absent."
    (let loop ((xs facts))
      (cond ((null? xs) 0.0)
            ((equal? (caar xs) term) (cdar xs))
            (else (loop (cdr xs))))))

  (method (all-facts)
    "Return list of all asserted/derived fact terms."
    (map car facts))

  ;; ---- Backward Chaining (Prolog SLD Resolution + Proof Tree) ----

  (method (%prove-goals goals subst depth max-depth ancestors max-sols on-sol)
    ;; Calls `(on-sol final-subst proof-list)` for each solution up to `max-sols`
    (let ((sol-count 0))
      (define (solve gs sub d anc)
        (when (< sol-count max-sols)
          (if (null? gs)
              (begin
                (setq sol-count (+ sol-count 1))
                (on-sol sub '()))
              (let ((g (substitute (car gs) sub))
                    (rem (cdr gs)))
                (self '%prove-one g sub d max-depth anc
                  (lambda (sub1 proof1)
                    (when (< sol-count max-sols)
                      (solve rem sub1 d anc)
                      #f))
                  ;; For proof collection we use explicit continuation below
                  #f)))))
      ;; Clean CPS proof-collecting solver
      (define (solve-cps gs sub d anc k)
        (when (< sol-count max-sols)
          (if (null? gs)
              (begin
                (setq sol-count (+ sol-count 1))
                (k sub '()))
              (let ((g   (substitute (car gs) sub))
                    (rem (cdr gs)))
                (self '%prove-single g sub d max-depth anc
                  (lambda (sub1 p1)
                    (when (< sol-count max-sols)
                      (solve-cps rem sub1 d anc
                        (lambda (sub2 ps)
                          (k sub2 (cons p1 ps)))))))))))
      (solve-cps goals subst depth ancestors on-sol)))

  (method (%prove-single goal subst depth max-depth ancestors cont)
    (when (<= depth max-depth)
      (let ((op (if (pair? goal) (car goal) #f)))
        (cond
          ;; Built-in logical combinators & constraints
          ((eq? op 'and)
           (self '%prove-goals (cdr goal) subst depth max-depth ancestors 64
             (lambda (s ps) (cont s (list 'and ps)))))

          ((eq? op 'or)
           (for-each
             (lambda (branch)
               (self '%prove-single (substitute branch subst) subst depth max-depth ancestors cont))
             (cdr goal)))

          ((eq? op 'not)
           ;; Negation as failure (NAF): succeeds iff subgoal has 0 proofs
           (let ((found? #f))
             (self '%prove-single (substitute (cadr goal) subst) subst (+ depth 1) max-depth ancestors
               (lambda (s p) (setq found? #t)))
             (unless found?
               (cont subst (list 'not-proven (cadr goal))))))

          ((eq? op '=)
           (let ((s1 (unify (cadr goal) (caddr goal) subst)))
             (when s1 (cont s1 (list 'builtin '= (substitute (cadr goal) s1))))))

          ((eq? op '!=)
           (let ((s1 (unify (cadr goal) (caddr goal) subst)))
             (when (eq? s1 #f)
               (cont subst (list 'builtin '!= (cadr goal) (caddr goal))))))

          ((eq? op 'is)
           (let* ((val (%gofai-eval-arith (caddr goal) subst))
                  (s1  (unify (cadr goal) val subst)))
             (when s1 (cont s1 (list 'builtin 'is (cadr goal) val)))))

          ((memq op '(< <= > >=))
           (let* ((a (%gofai-eval-arith (cadr goal) subst))
                  (b (%gofai-eval-arith (caddr goal) subst))
                  (ok (case op ((<) (< a b)) ((<=) (<= a b)) ((>) (> a b)) ((>=) (>= a b)))))
             (when ok (cont subst (list 'builtin op a b)))))

          ((eq? op 'member)
           (let ((x  (cadr goal))
                 (ls (substitute (caddr goal) subst)))
             (when (list? ls)
               (for-each
                 (lambda (el)
                   (let ((s1 (unify x el subst)))
                     (when s1 (cont s1 (list 'builtin 'member el)))))
                 ls))))

          (else
           ;; Cycle detection for ground goals
           (let ((cycle? (and (ground? goal)
                              (let loop ((as ancestors))
                                (cond ((null? as) #f)
                                      ((equal? (car as) goal) #t)
                                      (else (loop (cdr as))))))))
             (unless cycle?
               (let ((anc2 (if (ground? goal) (cons goal ancestors) ancestors)))
                 ;; 1. Try matching asserted facts
                 (for-each
                   (lambda (fc)
                     (let* ((f  (rename-vars (car fc)))
                            (s1 (unify goal f subst)))
                       (when s1
                         (cont s1 (list 'fact (substitute goal s1) (cdr fc))))))
                   facts)
                 ;; 2. Try matching rules (Horn clauses)
                 (for-each
                   (lambda (rl)
                     (let* ((rname  (list-ref rl 0))
                            (fresh  (rename-vars (cons (list-ref rl 1) (list-ref rl 2))))
                            (rhead  (car fresh))
                            (rbody  (cdr fresh))
                            (rcf    (list-ref rl 3))
                            (s1     (unify goal rhead subst)))
                       (when s1
                         (if (null? rbody)
                             (cont s1 (list 'rule rname (substitute goal s1) rcf '()))
                             (self '%prove-goals rbody s1 (+ depth 1) max-depth anc2 64
                               (lambda (s2 sub-proofs)
                                 (cont s2 (list 'rule rname (substitute goal s2) rcf sub-proofs))))))))
                   rules)))))))))

  (method (query goal . opts)
    "Backward-chaining Prolog query! Returns a list of binding alists (one per solution) for logic vars in `goal`.
Usage: `(kb 'query '(grandparent tom ?who) ['max-depth 32] ['max-solutions 64])`"
    (let ((max-d 32) (max-s 64))
      (let loop ((xs opts))
        (when (and (pair? xs) (pair? (cdr xs)))
          (cond ((eq? (car xs) 'max-depth)     (setq max-d (cadr xs)))
                ((eq? (car xs) 'max-solutions) (setq max-s (cadr xs))))
          (loop (cddr xs))))
      (let ((qvars (collect-lvars goal))
            (sols  '()))
        (self '%prove-goals (list goal) '() 0 max-d '() max-s
          (lambda (sub _proof)
            (let ((bindings (map (lambda (v) (cons v (substitute v sub))) qvars)))
              (unless (member bindings sols)
                (setq sols (cons bindings sols))))))
        (reverse sols))))

  (method (prove? goal . opts)
    "Return #t if `goal` is provable from the knowledge base via backward chaining."
    (not (null? (apply send self 'query goal opts))))

  (method (explain goal . opts)
    "Prove `goal` and return a list of full derivation proof trees explaining how `goal` was derived."
    (let ((max-d 32) (max-s 8))
      (let loop ((xs opts))
        (when (and (pair? xs) (pair? (cdr xs)))
          (cond ((eq? (car xs) 'max-depth)     (setq max-d (cadr xs)))
                ((eq? (car xs) 'max-solutions) (setq max-s (cadr xs))))
          (loop (cddr xs))))
      (let ((proofs '()))
        (self '%prove-goals (list goal) '() 0 max-d '() max-s
          (lambda (sub ps)
            (setq proofs (cons (list 'conclusion (substitute goal sub) 'proof (car ps)) proofs))))
        (reverse proofs))))

  ;; ---- Forward Chaining (Fixpoint Production Engine + MYCIN / Differentiable Fuzzy CF) ----

  (method (%match-premises premises subst cf-acc norm-mode on-match)
    (if (null? premises)
        (on-match subst cf-acc '())
        (let ((p   (substitute (car premises) subst))
              (rem (cdr premises)))
          (cond
            ((and (pair? p) (eq? (car p) '!=))
             (when (eq? (unify (cadr p) (caddr p) subst) #f)
               (self '%match-premises rem subst cf-acc norm-mode on-match)))
            ((and (pair? p) (eq? (car p) 'is))
             (let* ((val (%gofai-eval-arith (caddr p) subst))
                    (s1  (unify (cadr p) val subst)))
               (when s1 (self '%match-premises rem s1 cf-acc norm-mode on-match))))
            ((and (pair? p) (memq (car p) '(< <= > >=)))
             (let* ((a (%gofai-eval-arith (cadr p) subst))
                    (b (%gofai-eval-arith (caddr p) subst))
                    (ok (case (car p) ((<) (< a b)) ((<=) (<= a b)) ((>) (> a b)) ((>=) (>= a b)))))
               (when ok (self '%match-premises rem subst cf-acc norm-mode on-match))))
            ((and (pair? p) (eq? (car p) 'not))
             ;; Negated premise succeeds if no fact currently unifies with it
             (let ((any? #f))
               (for-each (lambda (fc) (when (unify (cadr p) (car fc) subst) (setq any? #t))) facts)
               (unless any?
                 (self '%match-premises rem subst cf-acc norm-mode on-match))))
            (else
             (for-each
               (lambda (fc)
                 (let ((s1 (unify p (car fc) subst)))
                   (when s1
                     (let ((new-cf (fuzzy-and cf-acc (cdr fc) norm-mode)))
                       (self '%match-premises rem s1 new-cf norm-mode
                         (lambda (s2 c2 used)
                           (on-match s2 c2 (cons (car fc) used))))))))
               facts))))))

  (method (forward-chain! . opts)
    "Run fixpoint forward chaining over all rules, deriving all entailed facts & certainty factors.
Uses refraction so each `(rule, conclusion, premise-binding)` fires once; multiple distinct rules
deriving the same conclusion combine cleanly via MYCIN / fuzzy-or!
Options: `['max-iters 50]` `['t-norm 'product|'godel|'lukasiewicz]`.
Returns the list of newly derived `(fact . cf)` pairs."
    (let ((max-it 50) (tnorm 'product) (all-new '()) (fired (make-dict)))
      (let loop ((xs opts))
        (when (and (pair? xs) (pair? (cdr xs)))
          (cond ((eq? (car xs) 'max-iters) (setq max-it (cadr xs)))
                ((eq? (car xs) 't-norm)    (setq tnorm (cadr xs))))
          (loop (cddr xs))))
      (let iter ((k 0))
        (when (< k max-it)
          (let ((batch '()))
            (for-each
              (lambda (rl)
                (let ((rname (list-ref rl 0))
                      (rhead (list-ref rl 1))
                      (rbody (list-ref rl 2))
                      (rcf   (list-ref rl 3)))
                  (self '%match-premises rbody '() 1.0 tnorm
                    (lambda (sub prem-cf used-facts)
                      (let ((concl (substitute rhead sub)))
                        (when (ground? concl)
                          (let ((fkey (format "~a|~a|~a" rname concl used-facts)))
                            (unless (dict-has? fired fkey)
                              (let ((derived-cf (fuzzy-and prem-cf rcf tnorm)))
                                (setq batch (cons (list concl derived-cf rname used-facts fkey) batch)))))))))))
              rules)
            (let ((changed? #f))
              (for-each
                (lambda (item)
                  (let* ((concl (list-ref item 0))
                         (dcf   (list-ref item 1))
                         (rname (list-ref item 2))
                         (used  (list-ref item 3))
                         (fkey  (list-ref item 4))
                         (key   (self '%fact-key concl)))
                    (unless (dict-has? fired fkey)
                      (dict-set! fired fkey #t)
                      (let ((exists? (let f ((xs facts))
                                       (cond ((null? xs) #f)
                                             ((equal? (caar xs) concl) (car xs))
                                             (else (f (cdr xs)))))))
                        (if (not exists?)
                            (begin
                              (setq facts (append facts (list (cons concl dcf)))
                                    all-new (cons (cons concl dcf) all-new)
                                    changed? #t)
                              (dict-set! justifications key (list rname used dcf)))
                            (let ((comb (fuzzy-or (cdr exists?) dcf tnorm)))
                              (setq facts
                                    (map (lambda (fc)
                                           (if (equal? (car fc) concl) (cons concl comb) fc))
                                         facts)
                                    changed? #t)
                              (dict-set! justifications key (list rname used comb))))))))
                (reverse batch))
              (when changed? (iter (+ k 1)))))))
      (reverse all-new)))

  (method (why fact)
    "Explain why `fact` is in working memory (from forward chaining justifications or asserted base fact)."
    (let ((j (dict-ref justifications (self '%fact-key fact) #f)))
      (if j
          (list 'derived-by (list-ref j 0) 'from (list-ref j 1) 'cf (list-ref j 2))
          (if (not (= (let ((c (self 'fact-cf fact))) (if (tensor? c) 1.0 c)) 0.0))
              (list 'asserted-fact fact 'cf (self 'fact-cf fact))
              (list 'unknown fact))))))

;; ==================== 4. Constraint Satisfaction Problem (CSP) Solver ====================

(define-class CSPSolver ()
  "Finite-domain Constraint Satisfaction Problem solver with AC-3 arc consistency
and Minimum Remaining Values (MRV) backtracking search.
Supports unary, binary, and arbitrary n-ary constraints!"
  (fields
    (vars '())         ; list of variable symbols
    (domains (make-dict)) ; var -> list of domain values
    (constraints '())) ; list of `(list var-list predicate-fn)`

  (constructor () self)

  (method (add-var! name domain)
    "Add variable `name` with finite list of allowed values `domain`."
    (unless (memq name vars)
      (setq vars (append vars (list name))))
    (dict-set! domains name domain)
    self)

  (method (add-constraint! var-list pred)
    "Add constraint over `var-list` (e.g. `'(WA NT)` with `(lambda (a b) (not (eq? a b)))`)."
    (setq constraints (append constraints (list (list var-list pred))))
    self)

  (method (add-all-different! var-list)
    "Convenience helper: add pairwise `not equal?` binary constraints across all pairs in `var-list`."
    (let loop1 ((xs var-list))
      (when (pair? xs)
        (let loop2 ((ys (cdr xs)))
          (when (pair? ys)
            (self 'add-constraint! (list (car xs) (car ys))
                  (lambda (a b) (not (equal? a b))))
            (loop2 (cdr ys))))
        (loop1 (cdr xs))))
    self)

  (method (%clone-domains d)
    (let ((nd (make-dict)))
      (for-each (lambda (v) (dict-set! nd v (dict-ref d v))) vars)
      nd))

  (method (%consistent? var val assignment)
    ;; Check every constraint whose variables are all assigned (with var=val)
    (let ((ok #t))
      (for-each
        (lambda (c)
          (when ok
            (let ((cvars (car c))
                  (pred  (cadr c)))
              (when (memq var cvars)
                (let ((all-assigned? #t) (vals '()))
                  (for-each
                    (lambda (cv)
                      (cond
                        ((eq? cv var) (setq vals (append vals (list val))))
                        ((dict-has? assignment cv) (setq vals (append vals (list (dict-ref assignment cv)))))
                        (else (setq all-assigned? #f))))
                    cvars)
                  (when all-assigned?
                    (unless (apply pred vals)
                      (setq ok #f))))))))
        constraints)
      ok))

  (method (%ac3! doms)
    "Enforce Arc Consistency (AC-3) over all binary constraints; returns #f on domain wipeout."
    ;; Collect binary arcs `(list xi xj pred-in-order)`
    (let ((arcs '()) (neighbors (make-dict)))
      (for-each (lambda (v) (dict-set! neighbors v '())) vars)
      (for-each
        (lambda (c)
          (let ((cvars (car c)) (pred (cadr c)))
            (cond
              ((= (length cvars) 1)
               ;; Immediately filter unary constraints
               (let* ((v (car cvars))
                      (kept (filter pred (dict-ref doms v))))
                 (dict-set! doms v kept)))
              ((= (length cvars) 2)
               (let ((x (car cvars)) (y (cadr cvars)))
                 (setq arcs (cons (list x y pred) arcs))
                 (setq arcs (cons (list y x (lambda (b a) (pred a b))) arcs))
                 (dict-set! neighbors x (cons (list y x (lambda (b a) (pred a b))) (dict-ref neighbors x)))
                 (dict-set! neighbors y (cons (list x y pred) (dict-ref neighbors y))))))))
        constraints)
      ;; Check unary wipeout
      (let ((ok #t))
        (for-each (lambda (v) (when (null? (dict-ref doms v)) (setq ok #f))) vars)
        (if (not ok)
            #f
            (let loop ((queue arcs))
              (if (null? queue)
                  #t
                  (let* ((arc  (car queue))
                         (xi   (list-ref arc 0))
                         (xj   (list-ref arc 1))
                         (pred (list-ref arc 2))
                         (di   (dict-ref doms xi))
                         (dj   (dict-ref doms xj))
                         (revised? #f)
                         (new-di '()))
                    (for-each
                      (lambda (vx)
                        (let ((has-support?
                                (let find ((ys dj))
                                  (cond ((null? ys) #f)
                                        ((pred vx (car ys)) #t)
                                        (else (find (cdr ys)))))))
                          (if has-support?
                              (setq new-di (cons vx new-di))
                              (setq revised? #t))))
                      di)
                    (if revised?
                        (let ((nd (reverse new-di)))
                          (if (null? nd)
                              #f
                              (begin
                                (dict-set! doms xi nd)
                                (let ((extra (filter (lambda (a) (not (eq? (car a) xj)))
                                                     (dict-ref neighbors xi))))
                                  (loop (append (cdr queue) extra))))))
                        (loop (cdr queue))))))))))

  (method (%select-mrv assignment doms)
    ;; Minimum Remaining Values heuristic: pick unassigned variable with smallest domain
    (let ((best-v #f) (best-len 999999))
      (for-each
        (lambda (v)
          (unless (dict-has? assignment v)
            (let ((l (length (dict-ref doms v))))
              (when (< l best-len)
                (setq best-v v best-len l)))))
        vars)
      best-v))

  (method (solve . opts)
    "Solve the CSP using AC-3 + MRV Backtracking!
Options: `['max-solutions 1]` `['ac3? #t]`.
Returns a list of solution dicts (or a single solution dict if `max-solutions=1` and found, else `#f` when calling `solve-one`)."
    (let ((max-sols 1) (use-ac3? #t))
      (let loop ((xs opts))
        (when (and (pair? xs) (pair? (cdr xs)))
          (cond ((eq? (car xs) 'max-solutions) (setq max-sols (cadr xs)))
                ((eq? (car xs) 'ac3?)          (setq use-ac3? (cadr xs))))
          (loop (cddr xs))))
      (let ((doms0 (self '%clone-domains domains))
            (sols  '()))
        (define (bt assign doms)
          (when (< (length sols) max-sols)
            (let ((var (self '%select-mrv assign doms)))
              (if (not var)
                  ;; All variables assigned! Save copy
                  (let ((sol (make-dict)))
                    (for-each (lambda (v) (dict-set! sol v (dict-ref assign v))) vars)
                    (setq sols (cons sol sols)))
                  (for-each
                    (lambda (val)
                      (when (and (< (length sols) max-sols)
                                 (self '%consistent? var val assign))
                        (let ((next-a (make-dict))
                              (next-d (self '%clone-domains doms)))
                          (for-each (lambda (v)
                                      (when (dict-has? assign v)
                                        (dict-set! next-a v (dict-ref assign v))))
                                    vars)
                          (dict-set! next-a var val)
                          (dict-set! next-d var (list val))
                          (when (or (not use-ac3?) (self '%ac3! next-d))
                            (bt next-a next-d)))))
                    (dict-ref doms var))))))
        (when (or (not use-ac3?) (self '%ac3! doms0))
          (bt (make-dict) doms0))
        (reverse sols))))

  (method (solve-one)
    "Return the first CSP solution Dict, or `#f` if unsatisfiable."
    (let ((ss (self 'solve 'max-solutions 1)))
      (if (null? ss) #f (car ss)))))

;; ==================== 5. STRIPS Classical Planner (BFS & A*) ====================

(define (%gofai-set-has? st fact)
  (let loop ((xs st))
    (cond ((null? xs) #f)
          ((equal? (car xs) fact) #t)
          (else (loop (cdr xs))))))

(define (%gofai-set-subset? sub sup)
  (let loop ((xs sub))
    (cond ((null? xs) #t)
          ((%gofai-set-has? sup (car xs)) (loop (cdr xs)))
          (else #f))))

(define (%gofai-canonical-state st)
  ;; Sort string representations so equal fact-sets hash identically!
  (let ((strs (map (lambda (f) (format "~a" f)) st)))
    ;; Simple insertion sort on strings
    (define (ins s sorted)
      (cond ((null? sorted) (list s))
            ((string=? s (car sorted)) sorted)
            ((string<? s (car sorted)) (cons s sorted))
            (else (cons (car sorted) (ins s (cdr sorted))))))
    (let ((sorted (fold-left (lambda (acc s) (ins s acc)) '() strs)))
      (string-join sorted "|"))))

(define-class STRIPSPlanner ()
  "Classical STRIPS Action-Schema Planner supporting BFS and A* (with relaxed delete-free heuristic)."
  (fields
    (actions '())) ; list of `(list name params preconds add-list del-list neq-pairs)`

  (constructor () self)

  (method (add-action! name params preconds add-list del-list . rest)
    "Register a STRIPS action schema:
  `(planner 'add-action! 'stack '(?x ?y) '((holding ?x) (clear ?y)) '((on ?x ?y) (clear ?x) (handempty)) '((holding ?x) (clear ?y)) ['neq '((?x ?y))])`"
    (let ((neqs '()))
      (let loop ((xs rest))
        (when (and (pair? xs) (pair? (cdr xs)))
          (when (eq? (car xs) 'neq) (setq neqs (cadr xs)))
          (loop (cddr xs))))
      (setq actions (append actions (list (list name params preconds add-list del-list neqs)))))
    self)

  (method (%ground-applicable state)
    ;; Find all ground `(list action-term add-list del-list)` applicable in `state`
    (let ((res '()))
      (define (match-pre pres subst neqs on-hit)
        (if (null? pres)
            (let ((ok #t))
              (for-each (lambda (np)
                          (when (equal? (substitute (car np) subst) (substitute (cadr np) subst))
                            (setq ok #f)))
                        neqs)
              (when ok (on-hit subst)))
            (let ((p (substitute (car pres) subst)))
              (for-each
                (lambda (fact)
                  (let ((s1 (unify p fact subst)))
                    (when s1 (match-pre (cdr pres) s1 neqs on-hit))))
                state))))
      (for-each
        (lambda (act)
          (let ((aname  (list-ref act 0))
                (params (list-ref act 1))
                (pres   (list-ref act 2))
                (adds   (list-ref act 3))
                (dels   (list-ref act 4))
                (neqs   (list-ref act 5)))
            (match-pre pres '() neqs
              (lambda (sub)
                (let ((g-params (map (lambda (p) (substitute p sub)) params)))
                  (when (ground? g-params)
                    (setq res (cons (list (cons aname g-params)
                                          (map (lambda (a) (substitute a sub)) adds)
                                          (map (lambda (d) (substitute d sub)) dels))
                                    res))))))))
        actions)
      (reverse res)))

  (method (%apply-action state adds dels)
    (let ((kept (filter (lambda (f) (not (%gofai-set-has? dels f))) state)))
      (fold-left (lambda (acc a) (if (%gofai-set-has? acc a) acc (cons a acc))) kept adds)))

  (method (%heuristic state goals)
    ;; Unsatisfied goal count (fast admissible-guided heuristic for A*)
    (let ((miss 0))
      (for-each (lambda (g) (unless (%gofai-set-has? state g) (setq miss (+ miss 1)))) goals)
      miss))

  (method (plan init-state goal-facts . opts)
    "Find a plan (list of ground action terms) transforming `init-state` into a state satisfying `goal-facts`.
Options: `['strategy 'astar|'bfs]` `['max-expansions 5000]`.
Returns a dict with `'plan`, `'length`, `'expansions`, and `'final-state` (or `#f` if unsolvable)."
    (let ((strategy 'astar) (max-exp 5000))
      (let loop ((xs opts))
        (when (and (pair? xs) (pair? (cdr xs)))
          (cond ((eq? (car xs) 'strategy)       (setq strategy (cadr xs)))
                ((eq? (car xs) 'max-expansions) (setq max-exp (cadr xs))))
          (loop (cddr xs))))
      (let ((visited (make-dict))
            (h0 (if (eq? strategy 'astar) (self '%heuristic init-state goal-facts) 0))
            (expansions 0))
        ;; Frontier node: `(list f g state rev-plan)`
        (define (insert-sorted node q)
          (if (or (null? q) (<= (car node) (caar q)))
              (cons node q)
              (cons (car q) (insert-sorted node (cdr q)))))
        (dict-set! visited (%gofai-canonical-state init-state) 0)
        (let loop ((open (list (list h0 0 init-state '()))))
          (cond
            ((or (null? open) (>= expansions max-exp)) #f)
            (else
             (let* ((cur   (car open))
                    (g     (list-ref cur 1))
                    (st    (list-ref cur 2))
                    (rplan (list-ref cur 3))
                    (rest  (cdr open)))
               (if (%gofai-set-subset? goal-facts st)
                   (let ((d (make-dict)))
                     (dict-set! d 'plan (reverse rplan))
                     (dict-set! d 'length g)
                     (dict-set! d 'expansions expansions)
                     (dict-set! d 'final-state st)
                     d)
                   (begin
                     (setq expansions (+ expansions 1))
                     (let ((next-open rest))
                       (for-each
                         (lambda (ga)
                           (let* ((act-term (list-ref ga 0))
                                  (nst      (self '%apply-action st (list-ref ga 1) (list-ref ga 2)))
                                  (key      (%gofai-canonical-state nst))
                                  (ng       (+ g 1)))
                             (when (or (not (dict-has? visited key))
                                       (< ng (dict-ref visited key)))
                               (dict-set! visited key ng)
                               (let* ((h (if (eq? strategy 'astar) (self '%heuristic nst goal-facts) 0))
                                      (node (list (+ ng h) ng nst (cons act-term rplan))))
                                 (setq next-open
                                       (if (eq? strategy 'astar)
                                           (insert-sorted node next-open)
                                           (append next-open (list node))))))))
                         (self '%ground-applicable st))
                       (loop next-open))))))))))))

;; ==================== 6. Minsky Frame-Based Semantic Network ====================

(define-class FrameKB ()
  "Minsky Frame-based semantic network supporting multiple `is-a` inheritance,
default slot values, overriding, and procedural `if-needed` demons."
  (fields
    (frames (make-dict))) ; frame-sym -> dict of `('parents . list)` + slots + `('demons . dict)`

  (constructor () self)

  (method (define-frame! name parents . slot-pairs)
    "Define a frame with parent list and alternating slot/value pairs:
  `(fkb 'define-frame! 'penguin '(bird) 'can-fly #f 'habitat 'antarctica)`"
    (let ((fd (make-dict)) (demons (make-dict)))
      (dict-set! fd '__parents parents)
      (dict-set! fd '__demons demons)
      (let loop ((xs slot-pairs))
        (when (and (pair? xs) (pair? (cdr xs)))
          (if (and (pair? (cadr xs)) (eq? (car (cadr xs)) 'if-needed))
              (dict-set! demons (car xs) (cadr (cadr xs)))
              (dict-set! fd (car xs) (cadr xs)))
          (loop (cddr xs))))
      (dict-set! frames name fd))
    self)

  (method (set-demon! frame-name slot fn)
    "Attach a procedural `if-needed` demon `(lambda (fkb frame-name) ...)` to `slot` on `frame-name`."
    (let ((fd (dict-ref frames frame-name)))
      (dict-set! (dict-ref fd '__demons) slot fn))
    self)

  (method (is-a? frame-name ancestor)
    "Return #t if `frame-name` equals `ancestor` or inherits from `ancestor` transitively."
    (cond
      ((eq? frame-name ancestor) #t)
      ((not (dict-has? frames frame-name)) #f)
      (else
       (let loop ((ps (dict-ref (dict-ref frames frame-name) '__parents '())))
         (cond ((null? ps) #f)
               ((self 'is-a? (car ps) ancestor) #t)
               (else (loop (cdr ps))))))))

  (method (slot-get frame-name slot . rest)
    "Retrieve `slot` from `frame-name` via BFS over the `is-a` inheritance hierarchy, invoking `if-needed` demons."
    (let ((default (if (null? rest) #f (car rest)))
          (visited (make-dict)))
      (let loop ((queue (list frame-name)))
        (if (null? queue)
            default
            (let ((cur (car queue)))
              (if (or (dict-has? visited cur) (not (dict-has? frames cur)))
                  (loop (cdr queue))
                  (begin
                    (dict-set! visited cur #t)
                    (let* ((fd     (dict-ref frames cur))
                           (demons (dict-ref fd '__demons)))
                      (cond
                        ((dict-has? fd slot) (dict-ref fd slot))
                        ((dict-has? demons slot) ((dict-ref demons slot) self frame-name))
                        (else (loop (append (cdr queue) (dict-ref fd '__parents '()))))))))))))))
