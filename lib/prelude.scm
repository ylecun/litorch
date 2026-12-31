;; LiTorch Standard Scheme Prelude

(define (caar x) "Return (car (car x))." (car (car x)))
(define (cadr x) "Return (car (cdr x))." (car (cdr x)))
(define (cdar x) "Return (cdr (car x))." (cdr (car x)))
(define (cddr x) "Return (cdr (cdr x))." (cdr (cdr x)))
(define (caaar x) "Return (car (car (car x)))." (car (car (car x))))
(define (caadr x) "Return (car (car (cdr x)))." (car (car (cdr x))))
(define (cadar x) "Return (car (cdr (car x)))." (car (cdr (car x))))
(define (caddr x) "Return (car (cdr (cdr x)))." (car (cdr (cdr x))))
(define (cdaar x) "Return (cdr (car (car x)))." (cdr (car (car x))))
(define (cdadr x) "Return (cdr (car (cdr x)))." (cdr (car (cdr x))))
(define (cddar x) "Return (cdr (cdr (car x)))." (cdr (cdr (car x))))
(define (cdddr x) "Return (cdr (cdr (cdr x)))." (cdr (cdr (cdr x))))
(define (cadddr x) "Return (car (cdr (cdr (cdr x))))." (car (cdr (cdr (cdr x)))))

(define first car "Return the first element of a pair/list (alias for car).")
(define second cadr "Return the second element of a list (alias for cadr).")
(define third caddr "Return the third element of a list (alias for caddr).")
(define fourth cadddr "Return the fourth element of a list (alias for cadddr).")
(define rest cdr "Return the tail of a pair/list (alias for cdr).")

(define (identity x)
  "Return x unchanged."
  x)

(define (constantly x)
  "Return a variadic procedure that ignores its arguments and always returns x."
  (lambda _ x))

(define (compose f g)
  "Return the function composition (lambda args (f (apply g args)))."
  (lambda args (f (apply g args))))

(define (flip f)
  "Return a 2-argument procedure that calls (f b a)."
  (lambda (a b) (f b a)))

(define foldl fold-left "Left fold (alias for fold-left).")
(define reduce fold-left "Left fold (alias for fold-left): (reduce proc init lst).")
(define foldr fold-right "Right fold (alias for fold-right).")

(define (memq x lst)
  "Find the first sublist of lst whose car is eq? to x, or #f if not found."
  (cond ((null? lst) #f)
        ((eq? x (car lst)) lst)
        (else (memq x (cdr lst)))))

(define (member x lst)
  "Find the first sublist of lst whose car is equal? to x, or #f if not found."
  (cond ((null? lst) #f)
        ((equal? x (car lst)) lst)
        (else (member x (cdr lst)))))

(define (assq key alist)
  "Find the first pair in alist whose car is eq? to key, or #f."
  (cond ((null? alist) #f)
        ((eq? key (caar alist)) (car alist))
        (else (assq key (cdr alist)))))

(define (assoc key alist)
  "Find the first pair in alist whose car is equal? to key, or #f."
  (cond ((null? alist) #f)
        ((equal? key (caar alist)) (car alist))
        (else (assoc key (cdr alist)))))

(define (iota n . rest)
  "Return a list of n numbers starting at start (default 0) increasing by step (default 1)."
  (let ((start (if (null? rest) 0 (car rest)))
        (step  (if (or (null? rest) (null? (cdr rest))) 1 (cadr rest))))
    (let loop ((i 0) (acc '()))
      (if (>= i n)
          (reverse acc)
          (loop (+ i 1) (cons (+ start (* i step)) acc))))))

(define (any pred lst)
  "Return #t if pred holds for at least one element of lst, else #f."
  (cond ((null? lst) #f)
        ((pred (car lst)) #t)
        (else (any pred (cdr lst)))))

(define (every pred lst)
  "Return #t if pred holds for every element of lst, else #f."
  (cond ((null? lst) #t)
        ((not (pred (car lst))) #f)
        (else (every pred (cdr lst)))))

(define (zip . lists)
  "Transpose lists into a list of tuples: (zip '(1 2) '(a b)) => ((1 a) (2 b))."
  (apply map list lists))

(define (flatten lst)
  "Recursively flatten nested lists into a single flat list."
  (cond ((null? lst) '())
        ((pair? (car lst)) (append (flatten (car lst)) (flatten (cdr lst))))
        (else (cons (car lst) (flatten (cdr lst))))))

;; PyTorch autograd & AMP convenience macros: (no-grad body...), (enable-grad body...), (with-autocast dev dtype body...)
(define-macro (no-grad . body)
  "Evaluate body... inside a PyTorch NoGradGuard (disabling autograd tracking)."
  `(with-no-grad (lambda () ,@body)))

(define-macro (enable-grad . body)
  "Evaluate body... with PyTorch autograd explicitly enabled (even inside a no-grad block)."
  `(with-enable-grad (lambda () ,@body)))

(define-macro (with-autocast device dtype . body)
  "Evaluate `body...` inside a PyTorch Automatic Mixed Precision (AMP) autocast guard
on `device` (`'cpu`, `'xpu`, `'cuda`, `'mps`) with `dtype` (`'bfloat16` or `'float16`)."
  `(torch-autocast-call ,device ,dtype (lambda () ,@body)))

;; ==================== Lush-Style Loop Constructs & Gensym ====================

(define %gensym-counter 0)
(define (gensym . rest)
  "Generate a fresh unique symbol with optional string/symbol prefix."
  (set! %gensym-counter (+ %gensym-counter 1))
  (let ((pfx (if (null? rest)
                 "g"
                 (if (symbol? (car rest)) (symbol->string (car rest)) (car rest)))))
    (string->symbol (format "__~a_~a__" pfx %gensym-counter))))

(define-macro (while cond-expr . body)
  "Lush-style while loop: `(while cond body...)`.
Repeatedly evaluates `body...` while `cond` is truthy (not `#f`).
Returns the value of the last expression in the final iteration, or `()` if 0 iterations.
Compiles to a direct zero-allocation VM jump loop inside functions."
  (let ((loop-sym (gensym "while_loop"))
        (res-sym  (gensym "while_res"))
        (tmp-sym  (gensym "while_tmp")))
    (if (null? body)
        `(let ,loop-sym ((,res-sym '()))
           (let ((,tmp-sym ,cond-expr))
             (if ,tmp-sym
                 (,loop-sym ,tmp-sym)
                 ,res-sym)))
        `(let ,loop-sym ((,res-sym '()))
           (if ,cond-expr
               (let ((,tmp-sym ,(cons 'begin body)))
                 (,loop-sym ,tmp-sym))
               ,res-sym)))))

(define-macro (for spec . body)
  "Lush-style inclusive numerical loop: `(for (var start end [step]) body...)`.
Iterates `var` from `start` through `end` (inclusive) by `step` (default 1;
supports positive and negative steps, integers and floats).
Returns the value of the last expression in the final iteration, or `()` if 0 iterations.
Compiles to a direct zero-allocation VM jump loop inside functions."
  (when (or (not (list? spec)) (< (length spec) 3) (> (length spec) 4) (not (symbol? (car spec))))
    (error "for: expects (for (var start end [step]) body...)"))
  (let ((var       (car spec))
        (start-e   (cadr spec))
        (end-e     (caddr spec))
        (has-step? (= (length spec) 4))
        (end-sym   (gensym "for_end"))
        (step-sym  (gensym "for_step"))
        (loop-sym  (gensym "for_loop"))
        (res-sym   (gensym "for_res"))
        (tmp-sym   (gensym "for_tmp"))
        (body-form (if (null? body) ''() (cons 'begin body))))
    (if (not has-step?)
        `(let ((,end-sym ,end-e))
           (let ,loop-sym ((,var ,start-e) (,res-sym '()))
             (if (<= ,var ,end-sym)
                 (let ((,tmp-sym ,body-form))
                   (,loop-sym (+ ,var 1) ,tmp-sym))
                 ,res-sym)))
        `(let ((,end-sym ,end-e)
               (,step-sym ,(cadddr spec)))
           (when (= ,step-sym 0)
             (error "for: step cannot be 0"))
           (if (> ,step-sym 0)
               (let ,loop-sym ((,var ,start-e) (,res-sym '()))
                 (if (<= ,var ,end-sym)
                     (let ((,tmp-sym ,body-form))
                       (,loop-sym (+ ,var ,step-sym) ,tmp-sym))
                     ,res-sym))
               (let ,loop-sym ((,var ,start-e) (,res-sym '()))
                 (if (>= ,var ,end-sym)
                     (let ((,tmp-sym ,body-form))
                       (,loop-sym (+ ,var ,step-sym) ,tmp-sym))
                     ,res-sym)))))))

(define-macro (for* spec . body)
  "Lush-style exclusive numerical loop: `(for* (var start end [step]) body...)`.
Like `for`, but stops before `end` (`< end` for positive step, `> end` for negative step).
Returns the value of the last expression in the final iteration, or `()` if 0 iterations."
  (when (or (not (list? spec)) (< (length spec) 3) (> (length spec) 4) (not (symbol? (car spec))))
    (error "for*: expects (for* (var start end [step]) body...)"))
  (let ((var       (car spec))
        (start-e   (cadr spec))
        (end-e     (caddr spec))
        (has-step? (= (length spec) 4))
        (end-sym   (gensym "forx_end"))
        (step-sym  (gensym "forx_step"))
        (loop-sym  (gensym "forx_loop"))
        (res-sym   (gensym "forx_res"))
        (tmp-sym   (gensym "forx_tmp"))
        (body-form (if (null? body) ''() (cons 'begin body))))
    (if (not has-step?)
        `(let ((,end-sym ,end-e))
           (let ,loop-sym ((,var ,start-e) (,res-sym '()))
             (if (< ,var ,end-sym)
                 (let ((,tmp-sym ,body-form))
                   (,loop-sym (+ ,var 1) ,tmp-sym))
                 ,res-sym)))
        `(let ((,end-sym ,end-e)
               (,step-sym ,(cadddr spec)))
           (when (= ,step-sym 0)
             (error "for*: step cannot be 0"))
           (if (> ,step-sym 0)
               (let ,loop-sym ((,var ,start-e) (,res-sym '()))
                 (if (< ,var ,end-sym)
                     (let ((,tmp-sym ,body-form))
                       (,loop-sym (+ ,var ,step-sym) ,tmp-sym))
                     ,res-sym))
               (let ,loop-sym ((,var ,start-e) (,res-sym '()))
                 (if (> ,var ,end-sym)
                     (let ((,tmp-sym ,body-form))
                       (,loop-sym (+ ,var ,step-sym) ,tmp-sym))
                     ,res-sym)))))))

(define-macro (repeat n . body)
  "Lush-style counted loop: `(repeat n body...)`.
Evaluates `body...` `n` times, returning the last value (or `()` if `n <= 0`)."
  (let ((loop-sym  (gensym "rep_loop"))
        (i-sym     (gensym "rep_i"))
        (res-sym   (gensym "rep_res"))
        (tmp-sym   (gensym "rep_tmp"))
        (body-form (if (null? body) ''() (cons 'begin body))))
    `(let ,loop-sym ((,i-sym ,n) (,res-sym '()))
       (if (> ,i-sym 0)
           (let ((,tmp-sym ,body-form))
             (,loop-sym (- ,i-sym 1) ,tmp-sym))
           ,res-sym))))

(define-macro (define-constant name val . doc)
  "Define a global/module binding `name` and immediately protect it against redefinition or mutation.
Usage: `(define-constant PI 3.141592653589793 [\"docstring\"])`."
  (if (null? doc)
      `(begin (define ,name ,val) (protect! ',name))
      `(begin (define ,name ,val ,(car doc)) (protect! ',name))))

;; Simple assertion helpers
(define (assert-equal actual expected . msg)
  "Assert that actual is equal? to expected, raising an error with optional msg otherwise."
  (unless (equal? actual expected)
    (error (format "assert-equal failed~a: expected ~s, got ~s"
                   (if (null? msg) "" (string-append " (" (car msg) ")"))
                   expected actual)))
  #t)

(define (assert-near actual expected tol . msg)
  "Assert that (abs (- actual expected)) < tol, raising an error with optional msg otherwise."
  (unless (< (abs (- actual expected)) tol)
    (error (format "assert-near failed~a: expected ~a (+/- ~a), got ~a"
                   (if (null? msg) "" (string-append " (" (car msg) ")"))
                   expected tol actual)))
  #t)

;; ==================== Library Search Path & Redefined `load` ====================

(define %raw-load load)

(define (%path-ends-with? s suffix)
  (let ((ns (string-length s))
        (nf (string-length suffix)))
    (and (>= ns nf)
         (equal? (substring s (- ns nf) ns) suffix))))

(define (%path-dirname path)
  (let ((n (string-length path)))
    (let loop ((i (- n 1)))
      (cond ((< i 0) "")
            ((or (eq? (string-ref path i) #\/) (eq? (string-ref path i) #\\))
             (if (= i 0) (substring path 0 1) (substring path 0 i)))
            (else (loop (- i 1)))))))

(define (%path-join dir file)
  (cond ((or (equal? dir "") (equal? dir ".")) file)
        ((%path-ends-with? dir "/") (string-append dir file))
        (else (string-append dir "/" file))))

(define (%split-colon s)
  (let ((n (string-length s)))
    (let loop ((i 0) (start 0) (acc '()))
      (cond ((>= i n)
             (reverse (if (> i start) (cons (substring s start i) acc) acc)))
            ((eq? (string-ref s i) #\:)
             (loop (+ i 1) (+ i 1)
                   (if (> i start) (cons (substring s start i) acc) acc)))
            (else (loop (+ i 1) start acc))))))

(define (%dedup-strings lst)
  (let loop ((xs lst) (seen '()) (acc '()))
    (cond ((null? xs) (reverse acc))
          ((member (car xs) seen) (loop (cdr xs) seen acc))
          (else (loop (cdr xs) (cons (car xs) seen) (cons (car xs) acc))))))

(define (%build-default-load-path)
  (let ((dirs '())
        (env-path (getenv "LITORCH_PATH"))
        (exe-dir  (executable-dir)))
    (when env-path
      (set! dirs (append dirs (%split-colon env-path))))
    (when (directory? "lib")
      (set! dirs (append dirs (cons "lib" (list-subdirs "lib")))))
    (when exe-dir
      (let ((exe-lib (%path-join exe-dir "lib")))
        (when (directory? exe-lib)
          (set! dirs (append dirs (cons exe-lib (list-subdirs exe-lib)))))
        (set! dirs (append dirs (list exe-dir)))))
    (%dedup-strings dirs)))

(define *load-path* (%build-default-load-path)
  "List of library directories searched by `load` (includes `lib` and its subdirectories, plus `LITORCH_PATH`).")

(define *loaded-files* (make-dict)
  "Dictionary of resolved file paths already loaded via `libload`.")

(define (add-load-path! dir . rest)
  "Add directory `dir` (and optionally its subdirectories if `'recursive` is passed) to `*load-path*`."
  (let* ((rec? (and (pair? rest) (or (eq? (car rest) #t) (eq? (car rest) 'recursive))))
         (new-dirs (if rec? (cons dir (list-subdirs dir)) (list dir))))
    (set! *load-path* (%dedup-strings (append new-dirs *load-path*)))
    *load-path*))

(define addpath add-load-path!
  "Lush-style alias for `add-load-path!`.")

(define (%path-is-abs? p)
  (let ((n (string-length p)))
    (or (and (> n 0) (or (eq? (string-ref p 0) #\/) (eq? (string-ref p 0) #\\)))
        (and (>= n 2) (eq? (string-ref p 1) #\:)))))

(define (resolve-load-path name)
  "Resolve library/file `name` using search order:
  1. Current working directory (.)
  2. Directory of the file currently being loaded
  3. Each directory in `*load-path*` (including `lib` and its subdirectories)
Automatically tries appending `.scm` if omitted (and `.dll` alternatives on Windows). Returns resolved path string or `#f`."
  (let* ((win? (eq? (try (os-platform) (catch _ 'linux)) 'windows))
         (variants
          (cond
            ((%path-ends-with? name ".scm") (list name))
            ((and win? (%path-ends-with? name ".so"))
             (let* ((base (substring name 0 (- (string-length name) 3)))
                    (dll  (string-append base ".dll")))
               (list name dll)))
            (else (list name (string-append name ".scm")))))
         (try-variants
          (lambda (dir)
            (let loop ((vs variants))
              (if (null? vs)
                  #f
                  (let ((cand (if dir (%path-join dir (car vs)) (car vs))))
                    (if (regular-file? cand)
                        cand
                        (loop (cdr vs)))))))))
    (if (%path-is-abs? name)
        (try-variants #f)
        (let* ((cur-file (current-load-file))
               (cur-dir  (if cur-file (%path-dirname cur-file) ""))
               (search-dirs
                (%dedup-strings
                  (append (list ".")
                          (if (> (string-length cur-dir) 0) (list cur-dir) '())
                          *load-path*))))
          (let loop ((ds search-dirs))
            (if (null? ds)
                #f
                (let ((hit (try-variants (car ds))))
                  (if hit hit (loop (cdr ds))))))))))

(define (load path)
  "Load and evaluate Scheme source file `path`.
Searches in order:
  1. Current working directory
  2. Directory of the file currently being loaded
  3. Directories in `*load-path*` (defaults to `lib`, its subdirectories such as `lib/nnlib`, and `LITORCH_PATH`)
Automatically appends `.scm` if omitted."
  (let ((resolved (resolve-load-path path)))
    (unless resolved
      (error (format "load: cannot find ~s (searched cwd, current file dir, and *load-path* = ~s)"
                     path *load-path*)))
    (%raw-load resolved)))

(define (libload path)
  "Lush-style load-once: resolve and load `path` via `*load-path*` only if not already loaded."
  (let ((resolved (resolve-load-path path)))
    (unless resolved
      (error (format "libload: cannot find ~s (searched cwd, current file dir, and *load-path* = ~s)"
                     path *load-path*)))
    (if (dict-has? *loaded-files* resolved)
        #f
        (begin
          (dict-set! *loaded-files* resolved #t)
          (try
            (%raw-load resolved)
            (catch err
              (dict-delete! *loaded-files* resolved)
              (error err)))
          #t))))

(define import libload
  "Alias for `libload`: resolve and load a library file once via `*load-path*`.")

;; Mixed-Precision Automatic Casting (AMP) macro
(define-macro (with-autocast . args)
  "Run `body...` inside PyTorch Automatic Mixed Precision (`at::autocast`).
Forms:
  (with-autocast body...)                    ; default device (`torch-default-device`), `'bfloat16`
  (with-autocast 'cpu 'bfloat16 body...)     ; explicit device & dtype (`'bfloat16` or `'float16`)
  (with-autocast ('xpu 'bfloat16) body...)   ; parenthesized `(device dtype)` header"
  (let* ((has-pair-hdr (and (pair? args) (pair? (car args))
                            (not (eq? (caar args) 'quote))
                            (= (length (car args)) 2)))
         (has-two-syms (and (not has-pair-hdr) (>= (length args) 3)
                            (pair? (car args)) (eq? (caar args) 'quote)
                            (pair? (cadr args)) (eq? (caadr args) 'quote)))
         (dev  (cond (has-pair-hdr (caar args))
                     (has-two-syms (car args))
                     (else '(torch-default-device))))
         (dt   (cond (has-pair-hdr (cadar args))
                     (has-two-syms (cadr args))
                     (else ''bfloat16)))
         (body (cond (has-pair-hdr (cdr args))
                     (has-two-syms (cddr args))
                     (else args))))
    `(torch-autocast-call ,dev ,dt (lambda () ,@body))))

;; ==================== On-Demand PyTorch Backend Autoloading ====================
;; Core `litorch` starts without linking libtorch or libtorch_xpu (~10 MiB RSS).
;; Installing lightweight lazy autoload stubs in the prelude keeps every PyTorch
;; primitive available transparently while deferring `build/liblitorch_torch.so`
;; loading until the first call (or an explicit `(torch-load!)`).

(define *torch-autoload-symbols*
  '(tensor tensor-zeros tensor-ones tensor-empty tensor-full tensor-eye
    tensor-arange tensor-linspace tensor-logspace tensor-rand tensor-randn tensor-randint
    tensor-randperm tensor-zeros-like tensor-ones-like tensor-full-like tensor-rand-like tensor-randn-like
    tensor-from-ptr torch-manual-seed! tensor-shape tensor-size tensor-ndim tensor-numel
    tensor-dtype tensor-device tensor-strides tensor-contiguous? tensor-requires-grad? tensor-item
    tensor->list tensor-clone tensor-detach tensor-contiguous tensor-to tensor-data-ptr
    tensor-ref tensor-set! tensor-slice tensor-select tensor-narrow tensor-index-select
    tensor-gather tensor-masked-select tensor-masked-fill tensor-where tensor-nonzero tensor-reshape
    tensor-view tensor-transpose tensor-t tensor-permute tensor-squeeze tensor-unsqueeze
    tensor-flatten tensor-expand tensor-repeat tensor-cat tensor-stack tensor-split
    tensor-chunk tensor-flip tensor-roll tensor-unfold tensor-add tensor-sub
    tensor-mul tensor-div tensor-floor-div tensor-remainder tensor-pow tensor-clamp
    tensor-add! tensor-sub! tensor-mul! tensor-div! tensor-zero! tensor-fill!
    tensor-copy! tensor-neg tensor-abs tensor-reciprocal tensor-exp tensor-expm1
    tensor-log tensor-log2 tensor-log10 tensor-log1p tensor-sqrt tensor-rsqrt
    tensor-sin tensor-cos tensor-tan tensor-asin tensor-acos tensor-atan
    tensor-sinh tensor-cosh tensor-tanh tensor-sigmoid tensor-floor tensor-ceil
    tensor-round tensor-trunc tensor-sign tensor-erf tensor-lgamma tensor-isnan
    tensor-isinf tensor-logical-not tensor-atan2 tensor-eq tensor-ne tensor-lt
    tensor-le tensor-gt tensor-ge tensor-allclose? tensor-equal? tensor-logical-and
    tensor-logical-or tensor-maximum tensor-minimum tensor-sum tensor-mean tensor-prod
    tensor-std tensor-var tensor-min tensor-max tensor-argmin tensor-argmax
    tensor-cumsum tensor-cumprod tensor-all tensor-any tensor-norm tensor-topk
    tensor-sort tensor-argsort tensor-unique tensor-matmul tensor-mm tensor-bmm
    tensor-mv tensor-dot tensor-outer tensor-einsum tensor-kron tensor-trace
    tensor-diag tensor-tril tensor-triu linalg-inv linalg-pinv linalg-det
    linalg-slogdet linalg-solve linalg-lstsq linalg-cholesky linalg-qr linalg-svd
    linalg-eigh linalg-matrix-rank linalg-norm fft-fft fft-ifft fft-rfft
    fft-irfft fft-fft2 fft-ifft2 fft-fftshift fft-ifftshift tensor-real
    tensor-imag tensor-angle tensor-conj tensor-complex tensor-polar tensor-histc
    nn-relu nn-leaky-relu nn-gelu nn-silu nn-elu nn-sigmoid
    nn-tanh nn-softmax nn-log-softmax nn-softplus nn-linear nn-conv1d
    nn-conv2d nn-conv3d nn-conv-transpose2d nn-max-pool1d nn-avg-pool1d nn-max-pool2d
    nn-max-pool3d nn-avg-pool3d nn-group-norm nn-avg-pool2d nn-adaptive-avg-pool2d nn-layer-norm
    nn-batch-norm nn-dropout nn-embedding nn-scaled-dot-product-attention nn-pad nn-interpolate
    nn-affine-grid nn-grid-sample nn-unfold nn-mse-loss nn-l1-loss nn-smooth-l1-loss
    nn-cross-entropy nn-nll-loss nn-bce-loss nn-bce-with-logits-loss nn-kl-div-loss nn-cosine-similarity
    tensor-requires-grad! tensor-is-leaf? tensor-backward! tensor-grad tensor-zero-grad! tensor-retain-grad! tensor-grad-fn?
    with-no-grad with-enable-grad autograd-grad autograd-save! autograd-saved autograd-function
    optim-sgd optim-adam optim-adamw optim-step! optim-zero-grad! optim-lr
    optim-set-lr! optim-set-weight-decay! optim-set-momentum! tensor-save tensor-load torch-version
    torch-config torch-cuda-available? torch-cuda-device-count torch-cuda-synchronize! torch-xpu-available? torch-xpu-device-count
    torch-xpu-synchronize! torch-mps-available? torch-mps-synchronize! torch-mkldnn-available? torch-openmp-available? torch-devices
    torch-default-device torch-num-threads torch-set-num-threads! torch-autocast-enabled? torch-autocast-call)
  "List of PyTorch builtins lazily autoloaded via `build/liblitorch_torch.so` on first call.")

(%torch-install-autoloads! *torch-autoload-symbols*)
