;; ============================================================================
;; lib/dl_opt.scm — Homoiconic Deep Learning Graph Optimizer & Kernel Fuser
;; ============================================================================
;;
;; Exploits LiTorch's homoiconicity (`code == AST data`) + `lib/match.scm` +
;; `lib/sym.scm` + `define-native-autograd` to optimize deep learning graphs:
;;
;;   1. Algebraic & Numerical Stability Rewrites (`dl-rewrite`):
;;        - `(log (tensor-sum (exp x) [d]))` -> `(tensor-logsumexp x [d])`
;;        - `(log (nn-softmax x d))`         -> `(nn-log-softmax x d)`
;;        - `(log (+ 1 (exp x)))`            -> `(nn-softplus x)`
;;        - `(* x (nn-sigmoid x))`           -> `(nn-silu x)`
;;        - Double-transpose, redundant ReLU, double negation, 0/1 identities
;;   2. Optimal Matrix-Chain Parenthesization (`dl-opt-matmul`):
;;        - Dynamic programming over known tensor shapes to minimize exact matmul FLOPs!
;;   3. Common Subexpression Elimination (`dl-cse`):
;;        - Hoists repeated pure tensor subexpressions into shared `let*` bindings.
;;   4. Automatic Elementwise Subgraph Fusion (`dl-fuse-kernels`):
;;        - Finds maximal multi-op elementwise subgraphs and JIT-compiles each into a
;;          single fused C++17 `define-native-autograd` (analytical forward+backward!)
;;          or OpenMP `define-native` kernel with zero intermediate tensor allocations.
;;   5. Inference Module Folding (`fold-conv-bn`, `optimize-sequential`):
;;        - Algebraically folds `Conv2d + BatchNorm2d` into a single fused `Conv2d`,
;;          and strips no-op `Identity` / eval-mode `Dropout` layers.
;;   6. Top-level macro `(define-optimized (fn args...) [opts...] body)`!

(import "match")
(import "sym")

(define %dl-opt-seq 0)
(define (%dl-gensym prefix)
  (setq %dl-opt-seq (+ %dl-opt-seq 1))
  (string->symbol (format "%dl_~a_~a" prefix %dl-opt-seq)))

;; ==================== 1. Algebraic & Numerical Stability Rewrites ====================

(define (%dl-rewrite-once expr)
  (match expr
    ((? number? n) n)
    ((? symbol? s) s)

    ;; Numerical stability: log(sum(exp(x))) -> logsumexp
    (('log ('tensor-sum ('exp x)))
     (list 'tensor-logsumexp (%dl-rewrite-once x) -1))
    (('log ('tensor-sum ('exp x) d))
     (list 'tensor-logsumexp (%dl-rewrite-once x) d))
    (('log ('nn-softmax x d))
     (list 'nn-log-softmax (%dl-rewrite-once x) d))
    (('log ('+ 1 ('exp x)))
     (list 'nn-softplus (%dl-rewrite-once x)))
    (('log ('+ 1.0 ('exp x)))
     (list 'nn-softplus (%dl-rewrite-once x)))
    (('log ('+ ('exp x) 1))
     (list 'nn-softplus (%dl-rewrite-once x)))
    (('log ('+ ('exp x) 1.0))
     (list 'nn-softplus (%dl-rewrite-once x)))

    ;; SiLU / Swish pattern: (* x (nn-sigmoid x)) -> (nn-silu x)
    (('* x ('nn-sigmoid y)) (when (equal? x y))
     (list 'nn-silu (%dl-rewrite-once x)))
    (('* ('nn-sigmoid y) x) (when (equal? x y))
     (list 'nn-silu (%dl-rewrite-once x)))

    ;; Redundant activations & double transposes / negations
    (('nn-relu ('nn-relu x))
     (list 'nn-relu (%dl-rewrite-once x)))
    ((t-inner ('quote 't))
     (match t-inner
       ((inner ('quote 't)) (%dl-rewrite-once inner))
       (_ (list (%dl-rewrite-once t-inner) ''t))))
    (('tensor-transpose ('tensor-transpose x a b) c d) (when (and (equal? a c) (equal? b d)))
     (%dl-rewrite-once x))
    (('- ('- x))
     (%dl-rewrite-once x))

    ;; Algebraic identities
    (('+ x 0) (%dl-rewrite-once x))
    (('+ 0 x) (%dl-rewrite-once x))
    (('+ x 0.0) (%dl-rewrite-once x))
    (('+ 0.0 x) (%dl-rewrite-once x))
    (('- x 0) (%dl-rewrite-once x))
    (('- x 0.0) (%dl-rewrite-once x))
    (('* x 1) (%dl-rewrite-once x))
    (('* 1 x) (%dl-rewrite-once x))
    (('* x 1.0) (%dl-rewrite-once x))
    (('* 1.0 x) (%dl-rewrite-once x))
    (('/ x 1) (%dl-rewrite-once x))
    (('/ x 1.0) (%dl-rewrite-once x))
    (('** x 1) (%dl-rewrite-once x))
    (('expt x 1) (%dl-rewrite-once x))

    ;; Recurse on compound forms (skipping quote)
    (('quote _) expr)
    ((op . args)
     (cons (if (pair? op) (%dl-rewrite-once op) op)
           (map %dl-rewrite-once args)))))

(define (dl-rewrite expr)
  "Apply algebraic, redundancy, and numerical-stability rewrite rules to fixed point."
  (let loop ((cur expr) (k 0))
    (if (>= k 10)
        cur
        (let ((nxt (%dl-rewrite-once cur)))
          (if (equal? nxt cur) cur (loop nxt (+ k 1)))))))

;; ==================== 2. Optimal Matrix-Chain Parenthesization (DP) ====================

(define (%dl-matmul-op? op)
  (or (eq? op 'tensor-matmul) (eq? op '@)))

(define (%dl-flatten-matmul expr)
  "Flatten nested binary matmul chain into ordered list of factor expressions."
  (if (and (pair? expr) (= (length expr) 3) (%dl-matmul-op? (car expr)))
      (append (%dl-flatten-matmul (cadr expr))
              (%dl-flatten-matmul (caddr expr)))
      (list expr)))

(define (%dl-infer-2d-shape expr shape-env)
  (cond
    ((and (symbol? expr) (dict? shape-env) (dict-has? shape-env expr))
     (dict-ref shape-env expr))
    ((and (pair? expr) (= (length expr) 3) (%dl-matmul-op? (car expr)))
     (let ((sa (%dl-infer-2d-shape (cadr expr) shape-env))
           (sb (%dl-infer-2d-shape (caddr expr) shape-env)))
       (if (and (pair? sa) (= (length sa) 2) (pair? sb) (= (length sb) 2))
           (list (car sa) (cadr sb))
           #f)))
    (else #f)))

(define (dl-matmul-flops expr shape-env)
  "Compute total exact matmul FLOPs (`2*M*K*N`) in `expr` given `shape-env` dict of `sym -> '(R C)`."
  (cond
    ((not (pair? expr)) 0)
    ((and (= (length expr) 3) (%dl-matmul-op? (car expr)))
     (let* ((a  (cadr expr))
            (b  (caddr expr))
            (sa (%dl-infer-2d-shape a shape-env))
            (sb (%dl-infer-2d-shape b shape-env))
            (here (if (and (pair? sa) (= (length sa) 2) (pair? sb) (= (length sb) 2))
                      (* 2 (car sa) (cadr sa) (cadr sb))
                      0)))
       (+ here (dl-matmul-flops a shape-env) (dl-matmul-flops b shape-env))))
    (else
     (let lp ((xs (cdr expr)) (acc 0))
       (if (null? xs) acc (lp (cdr xs) (+ acc (dl-matmul-flops (car xs) shape-env))))))))

(define (%dl-chain-dp factors dims)
  "Classic O(n^3) matrix-chain DP returning optimally parenthesized `tensor-matmul` S-expression."
  (let* ((n (length factors))
         (fvec (list->vector factors))
         (dvec (list->vector dims)) ; length n+1: factor i has shape (d[i], d[i+1])
         (dp   (make-vector (* n n) 0))
         (spl  (make-vector (* n n) 0))
         (idx  (lambda (i j) (+ (* i n) j))))
    (for (len 2 n)
      (for* (i 0 (+ (- n len) 1))
        (let ((j (+ i len -1))
              (best 1e30)
              (best-k i))
          (for* (k i j)
            (let ((cost (+ (vector-ref dp (idx i k))
                           (vector-ref dp (idx (+ k 1) j))
                           (* 2 (vector-ref dvec i)
                                (vector-ref dvec (+ k 1))
                                (vector-ref dvec (+ j 1))))))
              (when (< cost best)
                (setq best cost best-k k))))
          (vector-set! dp  (idx i j) best)
          (vector-set! spl (idx i j) best-k))))
    (define (build i j)
      (if (= i j)
          (vector-ref fvec i)
          (let ((k (vector-ref spl (idx i j))))
            (list 'tensor-matmul (build i k) (build (+ k 1) j)))))
    (build 0 (- n 1))))

(define (dl-opt-matmul expr shape-env)
  "Re-associate any matrix-multiplication chain `(A @ B @ C ...)` to minimize exact FLOPs given `shape-env`."
  (if (not (pair? expr))
      expr
      (if (and (= (length expr) 3) (%dl-matmul-op? (car expr)))
          (let* ((factors (map (lambda (f) (dl-opt-matmul f shape-env))
                               (%dl-flatten-matmul expr)))
                 (shapes  (map (lambda (f) (%dl-infer-2d-shape f shape-env)) factors))
                 (all-2d? (and (>= (length factors) 3)
                               (let lp ((ss shapes))
                                 (cond ((null? ss) #t)
                                       ((and (pair? (car ss)) (= (length (car ss)) 2)) (lp (cdr ss)))
                                       (else #f))))))
            (if all-2d?
                ;; Verify adjacent inner dimensions match
                (let* ((dims (cons (caar shapes) (map cadr shapes)))
                       (compat? (let lp ((ss shapes))
                                  (cond ((or (null? ss) (null? (cdr ss))) #t)
                                        ((= (cadr (car ss)) (car (cadr ss))) (lp (cdr ss)))
                                        (else #f)))))
                  (if compat?
                      (%dl-chain-dp factors dims)
                      (list (car expr) (dl-opt-matmul (cadr expr) shape-env)
                                       (dl-opt-matmul (caddr expr) shape-env))))
                (list (car expr) (dl-opt-matmul (cadr expr) shape-env)
                                 (dl-opt-matmul (caddr expr) shape-env))))
          (if (eq? (car expr) 'quote)
              expr
              (cons (car expr) (map (lambda (a) (dl-opt-matmul a shape-env)) (cdr expr)))))))

;; ==================== 3. Common Subexpression Elimination (CSE) ====================

(define (%dl-pure-op? op)
  (not (not (memq op '(+ - * / ** expt exp log sqrt sin cos tan tanh abs
                       nn-relu nn-sigmoid nn-gelu nn-silu nn-softplus nn-softmax nn-log-softmax
                       tensor-matmul @ tensor-add tensor-sub tensor-mul tensor-div
                       tensor-sum tensor-mean tensor-logsumexp tensor-transpose)))))

(define (%dl-pure-expr? e)
  (and (pair? e)
       (%dl-pure-op? (car e))
       (let lp ((xs (cdr e)))
         (cond ((null? xs) #t)
               ((or (number? (car xs)) (symbol? (car xs)) (%dl-pure-expr? (car xs)))
                (lp (cdr xs)))
               (else #f)))))

(define (dl-cse expr)
  "Hoist repeated pure tensor subexpressions in `expr` into shared `let*` bindings."
  (let ((counts (make-dict))
        (order  '()))
    (define (scan e)
      (when (pair? e)
        (unless (or (eq? (car e) 'quote) (eq? (car e) 'lambda))
          (for-each scan (cdr e))
          (when (%dl-pure-expr? e)
            (let ((k (format "~s" e)))
              (if (dict-has? counts k)
                  (dict-set! counts k (+ (dict-ref counts k) 1))
                  (begin
                    (dict-set! counts k 1)
                    (setq order (cons (cons k e) order)))))))))
    (scan expr)
    ;; Collect subexpressions appearing >= 2 times (in bottom-up order!)
    (let ((bindings '())
          (repl-map (make-dict)))
      (define (subst e)
        (if (not (pair? e))
            e
            (let ((k (format "~s" e)))
              (if (dict-has? repl-map k)
                  (dict-ref repl-map k)
                  (if (eq? (car e) 'quote)
                      e
                      (cons (car e) (map subst (cdr e))))))))
      (for-each
        (lambda (ke)
          (let ((k (car ke)) (sub (cdr ke)))
            (when (>= (dict-ref counts k 0) 2)
              (let ((var (%dl-gensym "cse"))
                    (rhs (subst sub)))
                (setq bindings (cons (list var rhs) bindings))
                (dict-set! repl-map k var)))))
        (reverse order))
      (if (null? bindings)
          expr
          `(let* ,(reverse bindings) ,(subst expr))))))

;; ==================== 4. Automatic Elementwise Subgraph Fusion -> C++17 Kernels ====================

(define (%dl-ewise-op->sym op)
  (case op
    ((+ - * / ** expt exp log sqrt sin cos tan sinh cosh tanh abs) op)
    ((nn-sigmoid)  'sigmoid)
    ((nn-softplus) 'softplus)
    ((nn-relu)     'relu)
    (else #f)))

(define (%dl-ewise-depth e)
  "Return nesting depth of elementwise ops in `e` (0 if not an elementwise op)."
  (if (and (pair? e) (%dl-ewise-op->sym (car e)))
      (let lp ((xs (cdr e)) (mx 0))
        (if (null? xs)
            (+ 1 mx)
            (lp (cdr xs) (max mx (%dl-ewise-depth (car xs))))))
      0))

(define (%dl-extract-ewise e var-bindings)
  "Walk a maximal elementwise subgraph, mapping non-elementwise leaf expressions to fresh variable symbols.
Returns `(list sym-expr updated-var-bindings)` where `var-bindings` is list of `(var-sym . leaf-expr)`."
  (cond
    ((number? e) (list e var-bindings))
    ((and (pair? e) (%dl-ewise-op->sym (car e)))
     (let ((sop (%dl-ewise-op->sym (car e))))
       (let lp ((xs (cdr e)) (vb var-bindings) (args '()))
         (if (null? xs)
             (list (cons sop (reverse args)) vb)
             (let ((r (%dl-extract-ewise (car xs) vb)))
               (lp (cdr xs) (cadr r) (cons (car r) args)))))))
    (else
     ;; Reuse existing var if same leaf expression appears multiple times in the fused kernel!
     (let ((hit (let lp ((xs var-bindings))
                  (cond ((null? xs) #f)
                        ((equal? (cdar xs) e) (caar xs))
                        (else (lp (cdr xs)))))))
       (if hit
           (list hit var-bindings)
           (let ((v (string->symbol (format "arg~a" (length var-bindings)))))
             (list v (append var-bindings (list (cons v e))))))))))

(define (dl-fuse-kernels expr . rest)
  "Automatically detect maximal elementwise subgraphs (depth >= 2) in `expr` and JIT-compile each
into a single fused C++17 `define-native-autograd` (default) or OpenMP `define-native` kernel!
Optional `[autograd?=#t] [min-depth=2]`. Returns `(list fused-expr compiled-kernel-names)`."
  (let* ((autograd? (if (>= (length rest) 1) (car rest) #t))
         (min-depth (if (>= (length rest) 2) (cadr rest) 2))
         (kernels   '()))
    (define (walk e)
      (cond
        ((not (pair? e)) e)
        ((or (eq? (car e) 'quote) (eq? (car e) 'lambda)) e)
        ((>= (%dl-ewise-depth e) min-depth)
         (let* ((ext   (%dl-extract-ewise e '()))
                (sexp  (car ext))
                (vbind (cadr ext))
                (vars  (map car vbind))
                (leafs (map (lambda (p) (walk (cdr p))) vbind)))
           (if (null? vars)
               e
               (let ((kname (%dl-gensym "fused")))
                 (if autograd?
                     (sym->native-autograd kname sexp vars)
                     (sym->native-tensor   kname sexp vars))
                 (setq kernels (cons kname kernels))
                 (cons kname leafs)))))
        (else
         (cons (car e) (map walk (cdr e))))))
    (let ((out (walk expr)))
      (list out (reverse kernels)))))

(define (dl-gpu-source expr . rest)
  "Extract all fusible elementwise subgraphs (depth >= 2) from `expr` (after `dl-rewrite` + `dl-cse`)
and return a list of `(kernel-name . gpu-source-string)` pairs for the requested backend.
Optional arguments: `[backend='cuda] [autograd?=#t] [min-depth=2]`.
Supported backends: `'cuda` (NVIDIA CUDA `.cu`), `'mps` / `'metal` (Apple Metal MSL), `'xpu` / `'sycl` (Intel SYCL)."
  (let* ((backend   (if (>= (length rest) 1) (car rest) 'cuda))
         (autograd? (if (>= (length rest) 2) (cadr rest) #t))
         (min-depth (if (>= (length rest) 3) (caddr rest) 2))
         (e1        (dl-cse (dl-rewrite expr)))
         (idx       0)
         (acc       '()))
    (define (emit-one kname sexp vars)
      (cond
        ((eq? backend 'cuda) (sym->cuda-source kname sexp vars autograd?))
        ((or (eq? backend 'mps) (eq? backend 'metal)) (sym->metal-source kname sexp vars autograd?))
        ((or (eq? backend 'xpu) (eq? backend 'sycl))  (sym->sycl-source kname sexp vars autograd?))
        (else (error "dl-gpu-source: unknown backend (expected 'cuda, 'metal/'mps, or 'sycl/'xpu):" backend))))
    (define (walk e)
      (cond
        ((not (pair? e)) #f)
        ((or (eq? (car e) 'quote) (eq? (car e) 'lambda)) #f)
        ((>= (%dl-ewise-depth e) min-depth)
         (let* ((ext   (%dl-extract-ewise e '()))
                (sexp  (car ext))
                (vbind (cadr ext))
                (vars  (map car vbind)))
           (unless (null? vars)
             (setq idx (+ idx 1))
             (let ((kname (string->symbol (format "dl_fused_~a" idx))))
               (setq acc (cons (cons kname (emit-one kname sexp vars)) acc)))
             (for-each (lambda (p) (walk (cdr p))) vbind))))
        (else (for-each walk (cdr e)))))
    (walk e1)
    (reverse acc)))

;; ==================== 5. Full Pipeline & `define-optimized` Macro ====================

(define (dl-optimize expr . rest)
  "Run the full homoiconic DL optimization pipeline on S-expression `expr`:
  1. Algebraic & numerical stability rewrites (`dl-rewrite`)
  2. Optimal MatMul chain parenthesization (`dl-opt-matmul`, when `'shapes` dict provided)
  3. Common Subexpression Elimination (`dl-cse`)
  4. Automatic elementwise subgraph fusion -> C++17 + GPU (CUDA/Metal/SYCL) fused kernels (`dl-fuse-kernels`)
Options: `'shapes dict`, `'fuse? #t|#f`, `'autograd? #t|#f`, `'cse? #t|#f`, `'gpu? 'auto|'cuda|'mps|'xpu|'off|#f`.
Returns dict with `'expr`, `'kernels`, `'flops-before`, `'flops-after`, `'gpu-backend`."
  (let ((shapes    #f)
        (fuse?     #t)
        (autograd? #t)
        (cse?      #t)
        (gpu-opt   'inherit))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'shapes)    (setq shapes    (cadr xs)))
              ((eq? (car xs) 'fuse?)     (setq fuse?     (cadr xs)))
              ((eq? (car xs) 'autograd?) (setq autograd? (cadr xs)))
              ((eq? (car xs) 'cse?)      (setq cse?      (cadr xs)))
              ((eq? (car xs) 'gpu?)      (setq gpu-opt   (cadr xs))))
        (lp (cddr xs))))
    (let* ((saved-gpu *gpu-codegen*)
           (_         (unless (eq? gpu-opt 'inherit)
                        (set! *gpu-codegen* (if (not gpu-opt) 'off gpu-opt))))
           (active-be (gpu-codegen-active-backend))
           (result
            (try
              (let* ((fl0  (if shapes (dl-matmul-flops expr shapes) 0))
                     (e1   (dl-rewrite expr))
                     (e2   (if shapes (dl-opt-matmul e1 shapes) e1))
                     (fl1  (if shapes (dl-matmul-flops e2 shapes) 0))
                     (e3   (if cse? (dl-cse e2) e2))
                     (fr   (if fuse? (dl-fuse-kernels e3 autograd?) (list e3 '())))
                     (res  (make-dict)))
                (dict-set! res 'expr         (car fr))
                (dict-set! res 'kernels      (cadr fr))
                (dict-set! res 'flops-before fl0)
                (dict-set! res 'flops-after  fl1)
                (dict-set! res 'gpu-backend  active-be)
                res)
              (catch err
                (set! *gpu-codegen* saved-gpu)
                (error err)))))
      (set! *gpu-codegen* saved-gpu)
      result)))

(define-macro (define-optimized sig body . opts)
  "Define a function whose body is automatically optimized by `dl-optimize` (rewrites + CSE + fused C++17/GPU kernels!).
Usage: `(define-optimized (my-block x y) (+ (* 2.0 (nn-sigmoid (+ x y))) (tanh x)))`."
  (let* ((fname (car sig))
         (args  (cdr sig))
         (opt-r (apply dl-optimize body opts))
         (opt-b (dict-ref opt-r 'expr)))
    `(define (,fname ,@args) ,opt-b)))

;; ==================== 6. Inference Module Folding (Conv2d + BatchNorm2d) ====================

(define (fold-conv-bn conv bn)
  "Algebraically fold an eval-mode `BatchNorm2d` into its preceding `Conv2d`, returning a single
equivalent `Conv2d` with zero BatchNorm runtime overhead!"
  (no-grad
    (let* ((w       ((field conv 'weight) 'detach))
           (b-orig  (let ((cb (field conv 'bias)))
                      (if (tensor? cb) (cb 'detach) (tensor-zeros (list (car (w 'shape)))))))
           (rm      ((field bn 'running-mean) 'detach))
           (rv      ((field bn 'running-var) 'detach))
           (eps     (field bn 'eps))
           (gamma   (if (and (has-field? bn 'weight) (tensor? (field bn 'weight)))
                        ((field bn 'weight) 'detach)
                        (tensor-ones (rm 'shape))))
           (beta    (if (and (has-field? bn 'bias) (tensor? (field bn 'bias)))
                        ((field bn 'bias) 'detach)
                        (tensor-zeros (rm 'shape))))
           (inv-std (/ 1.0 (sqrt (+ rv eps))))
           (scale   (* gamma inv-std))
           (w-fused (* w (scale 'reshape (list (car (w 'shape)) 1 1 1))))
           (b-fused (+ (* (- b-orig rm) scale) beta))
           (wsh     (w 'shape))
           (out-c   (list-ref wsh 0))
           (in-c    (list-ref wsh 1))
           (kh      (list-ref wsh 2))
           (stride  (field conv 'stride))
           (padding (field conv 'padding))
           (fused   (Conv2d in-c out-c kh stride padding)))
      (set-field! fused 'weight ((w-fused 'clone) 'requires-grad! #t))
      (set-field! fused 'bias   ((b-fused 'clone) 'requires-grad! #t))
      fused)))

(define (optimize-sequential seq-model)
  "Optimize an eval-mode `Sequential` model for inference:
  - Folds adjacent `(Conv2d, BatchNorm2d)` pairs into a single fused `Conv2d`
  - Strips `Identity` and `Dropout` layers
Returns a new optimized `Sequential` module."
  (let ((ls (field seq-model 'layers)))
    (let loop ((xs ls) (acc '()))
      (cond
        ((null? xs)
         (apply Sequential (reverse acc)))
        ((and (pair? (cdr xs))
              (instance? (car xs)) (eq? (class-name (class-of (car xs))) 'Conv2d)
              (instance? (cadr xs)) (eq? (class-name (class-of (cadr xs))) 'BatchNorm2d))
         (loop (cddr xs) (cons (fold-conv-bn (car xs) (cadr xs)) acc)))
        ((and (instance? (car xs))
              (memq (class-name (class-of (car xs))) '(Identity Dropout)))
         (loop (cdr xs) acc))
        (else
         (loop (cdr xs) (cons (car xs) acc)))))))
