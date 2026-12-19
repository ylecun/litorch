;; ============================================================================
;; packages/nevergrad/instrumentation.scm — Parameterization (`ng.p.*`) & RNG
;; ============================================================================
;;
;; Inspired directly by Facebook Nevergrad's `ng.p` instrumentation system:
;; Every optimizer works internally on an unconstrained standardized latent
;; vector `z in R^D`, while `Parameter` objects map seamlessly between `z`
;; and rich structured domain objects:
;;   - `Array`            : unconstrained or bounded PyTorch Tensor of any shape
;;   - `Scalar`           : continuous, bounded, or integer scalar
;;   - `Log`              : log-scaled scalar (e.g. learning rates 1e-5 .. 1e-1)
;;   - `Choice`           : categorical choice via softmax/argmax over logits
;;   - `TransitionChoice` : ordered discrete choice along a 1D latent axis
;;   - `Instrumentation`  : composes named kwargs / mixed parameters into a dict!
;;   - `Tuple`            : composes positional mixed parameters into a list!

;; ==================== Deterministic Seeded PRNG ====================

(define *ng-rng-state* 987654321)

(define (seed! s)
  "Seed the Nevergrad PRNG for reproducible ask-and-tell optimization runs."
  (setq *ng-rng-state* (max 1 (modulo (inexact->exact (abs (round s))) 2147483647)))
  *ng-rng-state*)

(define (%ng-rand)
  "Uniform float in `(0, 1)` via Park-Miller MLCG."
  (setq *ng-rng-state* (modulo (* *ng-rng-state* 48271) 2147483647))
  (/ (* 1.0 *ng-rng-state*) 2147483647.0))

(define (%ng-randint n)
  (if (<= n 1) 0 (min (- n 1) (inexact->exact (floor (* (%ng-rand) n))))))

(define (%ng-randn)
  "Standard normal `N(0, 1)` sample via Box-Muller."
  (let ((u1 (max 1e-12 (%ng-rand)))
        (u2 (%ng-rand)))
    (* (sqrt (* -2.0 (log u1))) (cos (* 6.283185307179586 u2)))))

(define (%ng-cauchy)
  "Standard Cauchy(0, 1) heavy-tailed sample."
  (let ((u (+ 1e-7 (* (- 1.0 2e-7) (%ng-rand)))))
    (tan (* 3.141592653589793 (- u 0.5)))))

(define (%ng-randn-vec n)
  (let lp ((i 0) (acc '()))
    (if (>= i n) (reverse acc) (lp (+ i 1) (cons (%ng-randn) acc)))))

(define (%ng-rand-vec n)
  (let lp ((i 0) (acc '()))
    (if (>= i n) (reverse acc) (lp (+ i 1) (cons (%ng-rand) acc)))))

(define (%ng-parse-kw opts)
  (let ((d (make-dict)))
    (let lp ((xs opts))
      (when (and (pair? xs) (pair? (cdr xs)))
        (dict-set! d (car xs) (cadr xs))
        (lp (cddr xs))))
    d))

;; Smooth bounded transforms: R <-> [lo, hi] via tanh/atanh
(define (%ng-tanh x)
  (let ((c (max -18.0 (min 18.0 (* 1.0 x)))))
    (let ((e2 (exp (* 2.0 c))))
      (/ (- e2 1.0) (+ e2 1.0)))))

(define (%ng-atanh y)
  (let ((c (max -0.999999 (min 0.999999 (* 1.0 y)))))
    (* 0.5 (log (/ (+ 1.0 c) (- 1.0 c))))))

(define (%ng-bound-fwd z lo hi sigma)
  "Map latent `z in R` -> domain value respecting optional `lo` / `hi` bounds."
  (cond
    ((and lo hi)
     (let ((u (* 0.5 (+ 1.0 (%ng-tanh (* 0.5 z))))))
       (+ lo (* u (- hi lo)))))
    (lo (+ lo (exp (max -18.0 (min 18.0 (* sigma z))))))
    (hi (- hi (exp (max -18.0 (min 18.0 (* sigma z))))))
    (else (* sigma z))))

(define (%ng-bound-inv val lo hi sigma)
  "Inverse map domain value -> latent `z in R`."
  (cond
    ((and lo hi)
     (let* ((span (max 1e-12 (- hi lo)))
            (u    (max 1e-6 (min (- 1.0 1e-6) (/ (- (* 1.0 val) lo) span)))))
       (* 2.0 (%ng-atanh (- (* 2.0 u) 1.0)))))
    (lo (/ (log (max 1e-12 (- (* 1.0 val) lo))) (max 1e-12 sigma)))
    (hi (/ (log (max 1e-12 (- hi (* 1.0 val)))) (max 1e-12 sigma)))
    (else (/ (* 1.0 val) (max 1e-12 sigma)))))

(define (%ng-vec-slice vec offset len)
  (let lp ((i 0) (acc '()))
    (if (>= i len) (reverse acc)
        (lp (+ i 1) (cons (list-ref vec (+ offset i)) acc)))))

;; ==================== Candidate Object ====================

(define-class Candidate ()
  "Nevergrad Candidate returned by `(opt 'ask)` and passed back to `(opt 'tell cand loss)`.
Access decoded domain value via `(cand 'value)`, standardized latent float64 list via `(cand 'data)`,
and optimizer metadata via `(cand 'meta)`."
  (fields
    (param #f)
    (latent '())        ; flat list of D float64 numbers in standardized space
    (decoded #f)        ; cached decoded value (Tensor, scalar, choice, or Instrumentation dict)
    (loss #f)           ; reported loss (filled by `tell`)
    (constraints '())   ; optional constraint violation values (>0 means violated)
    (meta #f))          ; dict for optimizer-specific bookkeeping (index, parent, sigma...)

  (constructor (p z-list . rest)
    (setq param   p
          latent  (if (tensor? z-list) ((tensor-to (z-list 'detach) 'float64) '->list)
                      (map (lambda (v) (* 1.0 v)) z-list))
          decoded (p 'decode latent)
          meta    (if (pair? rest) (car rest) (make-dict))))

  (method (value) decoded)
  (method (data) latent)
  (method (data-tensor) (tensor latent 'dtype 'float64))
  (method (dimension) (length latent))
  (method (loss) loss)
  (method (set-loss! v) (setq loss (* 1.0 v)) self)
  (method (constraints) constraints)
  (method (set-constraints! cs) (setq constraints cs) self)
  (method (meta) meta)
  (method (spawn-child z-new . rest)
    (Candidate param z-new (if (pair? rest) (car rest) (make-dict)))))

;; ==================== Parameter Base & Concrete Parameterizations ====================

(define-class Parameter ()
  "Abstract base class for Nevergrad-style search space parameterizations (`ng.p.*`)."
  (fields
    (dim 1)
    (init-latent '())
    (has-discrete? #f)
    (has-bounds? #f))

  (method (dimension) dim)
  (method (standardized-data) init-latent)
  (method (discrete?) has-discrete?)
  (method (bounded?) has-bounds?)
  (method (decode z-list) z-list)
  (method (encode val) init-latent)
  (method (spawn-child z-list . rest)
    (Candidate self z-list (if (pair? rest) (car rest) (make-dict))))
  (method (sample)
    "Sample a random `Candidate` from standard normal latent coordinates."
    (self 'spawn-child (%ng-randn-vec dim))))

;; ---- 1. Array: continuous/bounded PyTorch Tensor of arbitrary shape ----
(define-class Array (Parameter)
  "PyTorch Tensor parameter of shape `sh`: `(Array 'shape '(10) ['init ...] ['lower ...] ['upper ...] ['sigma 1.0])`
or shorthand `(Array '(10) [opts...])` or `(Array 10 [opts...])`."
  (fields
    (shape '(1))
    (lower #f)
    (upper #f)
    (sigma 1.0)
    (as-list? #f))

  (constructor args
    (let* ((sh-first? (and (pair? args) (or (list? (car args)) (integer? (car args)))))
           (sh0 (if sh-first?
                    (if (integer? (car args)) (list (car args)) (car args))
                    #f))
           (cfg (%ng-parse-kw (if sh-first? (cdr args) args)))
           (init-v (dict-ref cfg 'init #f))
           (sh  (or sh0
                    (dict-ref cfg 'shape #f)
                    (and (tensor? init-v) (init-v 'shape))
                    (and (list? init-v) (list (length init-v)))
                    '(1)))
           (n   (fold-left * 1 sh))
           (lo  (dict-ref cfg 'lower #f))
           (hi  (dict-ref cfg 'upper #f))
           (sg  (* 1.0 (dict-ref cfg 'sigma 1.0))))
      (setq shape sh dim n lower (and lo (* 1.0 lo)) upper (and hi (* 1.0 hi))
            sigma sg as-list? (dict-ref cfg 'as-list? #f)
            has-discrete? #f
            has-bounds? (not (not (or lo hi))))
      (if init-v
          (let ((flat (cond ((tensor? init-v) ((tensor-to ((init-v 'detach) 'reshape (list n)) 'float64) '->list))
                            ((list? init-v)   (map (lambda (v) (* 1.0 v)) init-v))
                            (else (let lp ((i 0) (a '())) (if (>= i n) a (lp (+ i 1) (cons (* 1.0 init-v) a))))))))
            (setq init-latent (map (lambda (v) (%ng-bound-inv v lower upper sigma)) flat)))
          (setq init-latent (let lp ((i 0) (a '())) (if (>= i n) a (lp (+ i 1) (cons 0.0 a))))))))

  (method (decode z-list)
    (let ((vals (map (lambda (z) (%ng-bound-fwd z lower upper sigma)) z-list)))
      (if as-list?
          vals
          ((tensor vals 'dtype 'float64) 'reshape shape))))

  (method (encode val)
    (let ((flat (if (tensor? val)
                    ((tensor-to ((val 'detach) 'reshape (list dim)) 'float64) '->list)
                    (map (lambda (v) (* 1.0 v)) val))))
      (map (lambda (v) (%ng-bound-inv v lower upper sigma)) flat))))

;; ---- 2. Scalar: continuous, bounded, or integer scalar ----
(define-class Scalar (Parameter)
  "Scalar parameter: `(Scalar ['init 0.0] ['lower #f] ['upper #f] ['integer? #f] ['sigma 1.0])`."
  (fields
    (lower #f)
    (upper #f)
    (sigma 1.0)
    (integer? #f))

  (constructor opts
    (let* ((cfg (%ng-parse-kw opts))
           (lo  (dict-ref cfg 'lower #f))
           (hi  (dict-ref cfg 'upper #f))
           (sg  (* 1.0 (dict-ref cfg 'sigma 1.0)))
           (int? (dict-ref cfg 'integer? #f))
           (iv  (dict-ref cfg 'init (cond ((and lo hi) (* 0.5 (+ lo hi))) (lo (+ lo 1.0)) (hi (- hi 1.0)) (else 0.0)))))
      (setq dim 1 lower (and lo (* 1.0 lo)) upper (and hi (* 1.0 hi))
            sigma sg integer? (not (not int?))
            has-discrete? (not (not int?))
            has-bounds? (not (not (or lo hi)))
            init-latent (list (%ng-bound-inv iv lower upper sigma)))))

  (method (decode z-list)
    (let ((v (%ng-bound-fwd (car z-list) lower upper sigma)))
      (if integer? (inexact->exact (round v)) v)))

  (method (encode val)
    (list (%ng-bound-inv val lower upper sigma))))

;; ---- 3. Log: log-scaled continuous scalar (ideal for learning rates & regularization!) ----
(define-class Log (Parameter)
  "Log-scaled scalar parameter: `(Log 'lower 1e-5 'upper 1e-1 ['init ...] ['base 10.0])`."
  (fields
    (log-lo -5.0)
    (log-hi -1.0)
    (base 10.0))

  (constructor opts
    (let* ((cfg (%ng-parse-kw opts))
           (b   (* 1.0 (dict-ref cfg 'base 10.0)))
           (lb  (log b))
           (lo  (* 1.0 (dict-ref cfg 'lower 1e-4)))
           (hi  (* 1.0 (dict-ref cfg 'upper 1.0)))
           (llo (/ (log (max 1e-30 lo)) lb))
           (lhi (/ (log (max 1e-30 hi)) lb))
           (iv  (dict-ref cfg 'init (expt b (* 0.5 (+ llo lhi)))))
           (liv (/ (log (max 1e-30 (* 1.0 iv))) lb)))
      (setq dim 1 base b log-lo llo log-hi lhi
            has-discrete? #f has-bounds? #t
            init-latent (list (%ng-bound-inv liv llo lhi 1.0)))))

  (method (decode z-list)
    (expt base (%ng-bound-fwd (car z-list) log-lo log-hi 1.0)))

  (method (encode val)
    (list (%ng-bound-inv (/ (log (max 1e-30 (* 1.0 val))) (log base)) log-lo log-hi 1.0))))

;; ---- 4. Choice: categorical / discrete unordered choice ----
(define-class Choice (Parameter)
  "Categorical discrete choice parameter: `(Choice '(\"relu\" \"gelu\" \"silu\"))`.
Encoded as `K` latent logits (argmax selection)."
  (fields (choices '()))

  (constructor (items . _rest)
    (let ((k (length items)))
      (setq choices items dim k has-discrete? #t has-bounds? #f
            init-latent (let lp ((i 0) (a '())) (if (>= i k) a (lp (+ i 1) (cons 0.0 a)))))))

  (method (decode z-list)
    (let ((best-i 0) (best-v -1e300))
      (for* (i 0 (length z-list))
        (let ((v (list-ref z-list i)))
          (when (> v best-v) (setq best-v v best-i i))))
      (list-ref choices best-i)))

  (method (encode val)
    (let lp ((xs choices) (acc '()))
      (if (null? xs) (reverse acc)
          (lp (cdr xs) (cons (if (equal? (car xs) val) 1.0 0.0) acc))))))

;; ---- 5. TransitionChoice: ordered discrete choice along a 1D axis ----
(define-class TransitionChoice (Parameter)
  "Ordered discrete choice parameter: `(TransitionChoice '(16 32 64 128 256))`.
Encoded on a single 1D latent coordinate so adjacent choices are neighbors!"
  (fields (choices '()))

  (constructor (items . _rest)
    (setq choices items dim 1 has-discrete? #t has-bounds? #t
          init-latent '(0.0)))

  (method (decode z-list)
    (let* ((k   (length choices))
           (u   (* 0.5 (+ 1.0 (%ng-tanh (* 0.5 (car z-list))))))
           (idx (min (- k 1) (max 0 (inexact->exact (floor (* u k)))))))
      (list-ref choices idx)))

  (method (encode val)
    (let* ((k (length choices))
           (idx (let lp ((xs choices) (i 0))
                  (cond ((null? xs) 0)
                        ((equal? (car xs) val) i)
                        (else (lp (cdr xs) (+ i 1)))))))
      (list (%ng-bound-inv (/ (+ idx 0.5) (* 1.0 k)) 0.0 1.0 1.0)))))

;; ---- 6. Instrumentation / Dict: composite named mixed parameter space ----
(define-class Instrumentation (Parameter)
  "Compose arbitrary named mixed parameters (`Scalar`, `Log`, `Array`, `Choice`, `TransitionChoice`)
into a single flat latent space `z in R^D` decoding to a Scheme `dict`!
Usage:
  (define space (ng.Instrumentation
                  'lr     (ng.Log 'lower 1e-4 'upper 1e-1)
                  'hidden (ng.TransitionChoice '(32 64 128 256))
                  'act    (ng.Choice '(\"relu\" \"gelu\" \"tanh\"))
                  'w      (ng.Array '(4) 'lower -2.0 'upper 2.0)))"
  (fields
    (entries '()))   ; list of `(key param offset len)`

  (constructor kvs
    (let ((off 0) (ents '()) (init '()) (disc? #f) (bnd? #f))
      (let lp ((xs kvs))
        (when (and (pair? xs) (pair? (cdr xs)))
          (let* ((k (car xs))
                 (p (cadr xs))
                 (d (p 'dimension)))
            (setq ents  (append ents (list (list k p off d)))
                  init  (append init (p 'standardized-data))
                  off   (+ off d)
                  disc? (or disc? (p 'discrete?))
                  bnd?  (or bnd?  (p 'bounded?))))
          (lp (cddr xs))))
      (setq entries ents dim off init-latent init
            has-discrete? disc? has-bounds? bnd?)))

  (method (decode z-list)
    (let ((d (make-dict)))
      (for-each
        (lambda (ent)
          (let* ((k   (list-ref ent 0))
                 (p   (list-ref ent 1))
                 (off (list-ref ent 2))
                 (len (list-ref ent 3))
                 (sub (%ng-vec-slice z-list off len)))
            (dict-set! d k (p 'decode sub))))
        entries)
      d))

  (method (encode val-dict)
    (let ((out '()))
      (for-each
        (lambda (ent)
          (let* ((k (list-ref ent 0))
                 (p (list-ref ent 1)))
            (setq out (append out (p 'encode (dict-ref val-dict k))))))
        entries)
      out)))

;; ---- 7. Tuple: positional composite mixed parameter space ----
(define-class Tuple (Parameter)
  "Compose positional mixed parameters into a list of decoded values."
  (fields (entries '()))

  (constructor params
    (let ((off 0) (ents '()) (init '()) (disc? #f) (bnd? #f))
      (for-each
        (lambda (p)
          (let ((d (p 'dimension)))
            (setq ents  (append ents (list (list p off d)))
                  init  (append init (p 'standardized-data))
                  off   (+ off d)
                  disc? (or disc? (p 'discrete?))
                  bnd?  (or bnd?  (p 'bounded?)))))
        params)
      (setq entries ents dim off init-latent init
            has-discrete? disc? has-bounds? bnd?)))

  (method (decode z-list)
    (map (lambda (ent)
           ((list-ref ent 0) 'decode (%ng-vec-slice z-list (list-ref ent 1) (list-ref ent 2))))
         entries)))

(define (%ng-ensure-param p)
  "Allow passing either a `Parameter` object OR an integer dimension `d` (auto-wrapped in `(Array d)`!)."
  (cond
    ((is-a? p Parameter) p)
    ((integer? p) (Array p))
    ((list? p)    (Array p))
    (else (error "nevergrad: expected Parameter or integer dimension, got" p))))
