;; ============================================================================
;; lib/shape_verify.scm — Static Symbolic Tensor Shape Verification & Solver
;; ============================================================================
;;
;; Powered by Microsoft Z3 (`lib/z3.scm`) + LiTorch homoiconicity!
;;
;; Statically proves tensor shape safety BEFORE allocating or running a single
;; tensor op — for BOTH `nnlib` models (`Sequential`, `Residual`, `Conv2d`,
;; `MaxPool2d`, `Flatten`, `Linear`, `BatchNorm2d`, `LayerNorm`, `GroupNorm`,
;; `ConvTranspose2d`, `AdaptiveAvgPool2d`, ...) AND raw LiTorch tensor ASTs!
;;
;; Three flagship capabilities:
;;   1. `(verify-model-shapes model input-shape [assumptions])`
;;        Formally proves that `model` will NEVER suffer a shape/dimension error
;;        for ANY input tensor matching `input-shape` + `assumptions` — OR finds
;;        a concrete Z3 counterexample input shape that triggers the exact bug!
;;   2. `(solve-valid-input-shape model input-shape [assumptions])`
;;        Runs Z3 *backwards* through conv/pool/flatten/linear equations to
;;        synthesize concrete valid input dimensions (e.g. what image size (H, W)
;;        feeds a Conv->Pool->Flatten->Linear(400, 10) classifier!).
;;   3. `(verify-expr-shapes expr shape-env [assumptions])`
;;        Statically verifies raw LiTorch tensor S-expressions (`tensor-matmul`/`@`,
;;        broadcasting `+`/`-`/`*`/`/`, `nn-linear`, `tensor-transpose`, `tensor-cat`,
;;        `tensor-sum`, `let`/`let*`, ...), returning `'verified` + symbolic output
;;        shape OR a concrete Z3 counterexample on mismatch!

(import "z3")

;; ==================== Symbolic Integer Expression Helpers ====================

(define %sv-reserved-ops
  '(+ - * div mod = != < <= > >= and or not ite => implies))

(define (%sv-collect-syms expr acc)
  "Collect all free symbolic dimension variable names in `expr`."
  (cond
    ((symbol? expr)
     (if (or (memq expr %sv-reserved-ops) (memq expr acc))
         acc
         (cons expr acc)))
    ((pair? expr)
     (fold-left (lambda (a x) (%sv-collect-syms x a)) acc (cdr expr)))
    (else acc)))

(define (%sv-collect-from-list xs acc)
  (fold-left (lambda (a x) (%sv-collect-syms x a)) acc xs))

(define (%sv-simp e)
  "Lightweight algebraic simplification of symbolic integer expressions."
  (cond
    ((not (pair? e)) e)
    ((eq? (car e) '+)
     (let* ((args (map %sv-simp (cdr e)))
            (nums (filter number? args))
            (syms (filter (lambda (x) (not (number? x))) args))
            (nsum (fold-left + 0 nums)))
       (cond
         ((null? syms) nsum)
         ((= nsum 0)
          (if (= (length syms) 1) (car syms) (cons '+ syms)))
         (else
          (cons '+ (append syms (list nsum)))))))
    ((eq? (car e) '-)
     (let ((args (map %sv-simp (cdr e))))
       (cond
         ((and (= (length args) 1) (number? (car args)))
          (- (car args)))
         ((and (= (length args) 2) (number? (car args)) (number? (cadr args)))
          (- (car args) (cadr args)))
         ((and (= (length args) 2) (equal? (cadr args) 0))
          (car args))
         ((and (= (length args) 2) (equal? (car args) (cadr args)))
          0)
         (else (cons '- args)))))
    ((eq? (car e) '*)
     (let* ((args  (map %sv-simp (cdr e)))
            (nums  (filter number? args))
            (syms  (filter (lambda (x) (not (number? x))) args))
            (nprod (fold-left * 1 nums)))
       (cond
         ((= nprod 0) 0)
         ((null? syms) nprod)
         ((= nprod 1)
          (if (= (length syms) 1) (car syms) (cons '* syms)))
         (else
          (cons '* (cons nprod syms))))))
    ((eq? (car e) 'div)
     (let ((a (%sv-simp (cadr e)))
           (b (%sv-simp (caddr e))))
       (cond
         ((equal? b 1) a)
         ((and (number? a) (number? b) (> b 0) (>= a 0))
          (quotient a b))
         (else (list 'div a b)))))
    ((eq? (car e) 'ite)
     (let ((c (%sv-simp (cadr e)))
           (t (%sv-simp (caddr e)))
           (f (%sv-simp (cadddr e))))
       (if (equal? t f) t (list 'ite c t f))))
    (else (cons (car e) (map %sv-simp (cdr e))))))

(define (%sv-eval-with-model expr model)
  "Substitute Z3 model assignments into symbolic integer expression `expr` and evaluate."
  (cond
    ((number? expr) expr)
    ((symbol? expr)
     (if (and (dict? model) (dict-has? model expr))
         (dict-ref model expr)
         expr))
    ((pair? expr)
     (let ((op (car expr)))
       (cond
         ((eq? op '+)
          (let ((vs (map (lambda (x) (%sv-eval-with-model x model)) (cdr expr))))
            (if (every number? vs) (fold-left + 0 vs) (cons '+ vs))))
         ((eq? op '-)
          (let ((vs (map (lambda (x) (%sv-eval-with-model x model)) (cdr expr))))
            (if (every number? vs)
                (if (= (length vs) 1) (- (car vs)) (- (car vs) (cadr vs)))
                (cons '- vs))))
         ((eq? op '*)
          (let ((vs (map (lambda (x) (%sv-eval-with-model x model)) (cdr expr))))
            (if (every number? vs) (fold-left * 1 vs) (cons '* vs))))
         ((eq? op 'div)
          (let ((a (%sv-eval-with-model (cadr expr) model))
                (b (%sv-eval-with-model (caddr expr) model)))
            (if (and (number? a) (number? b) (> b 0))
                (quotient a b)
                (list 'div a b))))
         ((eq? op 'ite)
          (let* ((cond-e (cadr expr))
                 (t-e    (%sv-eval-with-model (caddr expr) model))
                 (f-e    (%sv-eval-with-model (cadddr expr) model)))
            (if (and (pair? cond-e) (eq? (car cond-e) '=))
                (let ((lhs (%sv-eval-with-model (cadr cond-e) model))
                      (rhs (%sv-eval-with-model (caddr cond-e) model)))
                  (if (and (number? lhs) (number? rhs))
                      (if (= lhs rhs) t-e f-e)
                      (list 'ite cond-e t-e f-e)))
                (list 'ite cond-e t-e f-e))))
         (else expr))))
    (else expr)))

(define (%sv-pair v)
  (if (pair? v) v (list v v)))

(define (%sv-last xs)
  (list-ref xs (- (length xs) 1)))

(define (%sv-replace-last xs val)
  (let ((n (length xs)))
    (let loop ((i 0) (rest xs) (acc '()))
      (if (= i (- n 1))
          (reverse (cons val acc))
          (loop (+ i 1) (cdr rest) (cons (car rest) acc))))))

(define (%sv-slice xs start end)
  "Return sublist of `xs` for indices [start, end] inclusive."
  (let loop ((i 0) (rest xs) (acc '()))
    (cond
      ((null? rest) (reverse acc))
      ((and (>= i start) (<= i end)) (loop (+ i 1) (cdr rest) (cons (car rest) acc)))
      (else (loop (+ i 1) (cdr rest) acc)))))

(define (%sv-take xs k)
  (if (or (<= k 0) (null? xs)) '() (cons (car xs) (%sv-take (cdr xs) (- k 1)))))

(define (%sv-drop xs k)
  (if (or (<= k 0) (null? xs)) xs (%sv-drop (cdr xs) (- k 1))))

(define (%sv-find pred xs)
  (cond ((null? xs) #f)
        ((pred (car xs)) (car xs))
        (else (%sv-find pred (cdr xs)))))

(define (%sv-conv-dim dim pad dil k stride)
  "Compute `(cons valid-constraint out-dim)` for 1D/2D conv or pool dimension."
  (let* ((ek   (%sv-simp `(+ (* ,dil (- ,k 1)) 1)))
         (num  (%sv-simp `(- (+ ,dim (* 2 ,pad)) ,ek)))
         (ok   `(>= ,num 0))
         (out  (%sv-simp `(+ (div ,num ,stride) 1))))
    (cons ok out)))

(define (%sv-conv-transpose-dim dim pad dil k stride out-pad)
  (let* ((out (%sv-simp `(+ (* (- ,dim 1) ,stride) (- (* 2 ,pad)) (* ,dil (- ,k 1)) ,out-pad 1)))
         (ok  `(> ,out 0)))
    (cons ok out)))

;; ==================== Symbolic Propagation Through nnlib Modules ====================

(define %sv-passthrough-classes
  '(Identity Dropout ReLU LeakyReLU GELU SiLU ELU Tanh Sigmoid Softmax LogSoftmax Softplus))

(define (%sv-make-obl layer-idx layer-type reason formula)
  (let ((d (make-dict)))
    (dict-set! d 'layer-index layer-idx)
    (dict-set! d 'layer-type  layer-type)
    (dict-set! d 'reason      reason)
    (dict-set! d 'constraint  formula)
    d))

(define (%sv-propagate-module mod in-shape layer-idx)
  "Symbolically propagate `in-shape` through `nnlib` module `mod`.
Returns a dict with:
  `'ok?` (#t/#f), `'out-shape` (symbolic shape list),
  `'obligations` (list of obligation dicts), `'trace` (list of step entries),
  or `'error` (reason string) on static rank mismatch."
  (let* ((cls  (if (instance? mod) (class-name (class-of mod)) 'Unknown))
         (rank (length in-shape))
         (res  (make-dict)))
    (define (ok out-sh obls tr)
      (dict-set! res 'ok? #t)
      (dict-set! res 'out-shape out-sh)
      (dict-set! res 'obligations obls)
      (dict-set! res 'trace tr)
      res)
    (define (fail reason)
      (dict-set! res 'ok? #f)
      (dict-set! res 'layer-index layer-idx)
      (dict-set! res 'layer-type  cls)
      (dict-set! res 'reason      reason)
      res)
    (cond
      ;; Sequential container: walk child layers in order
      ((eq? cls 'Sequential)
       (let ((layers (field mod 'layers)))
         (let loop ((i 0) (xs layers) (cur in-shape) (obls '()) (tr '()))
           (if (null? xs)
               (ok cur (reverse obls) (reverse tr))
               (let ((step (%sv-propagate-module (car xs) cur i)))
                 (if (not (dict-ref step 'ok?))
                     step
                     (loop (+ i 1)
                           (cdr xs)
                           (dict-ref step 'out-shape)
                           (append (reverse (dict-ref step 'obligations)) obls)
                           (append (reverse (dict-ref step 'trace)) tr))))))))

      ;; Shape-preserving activations & regularization
      ((memq cls %sv-passthrough-classes)
       (ok in-shape '() (list (list layer-idx cls in-shape in-shape))))

      ;; Linear: [..., in-features] -> [..., out-features]
      ((eq? cls 'Linear)
       (if (< rank 1)
           (fail (format "Linear expects rank >= 1, got rank ~a" rank))
           (let* ((in-f  (field mod 'in-features))
                  (out-f (field mod 'out-features))
                  (last-d (%sv-last in-shape))
                  (out-sh (%sv-replace-last in-shape out-f))
                  (obl    (%sv-make-obl layer-idx 'Linear
                                        (format "Linear in-features mismatch: expected ~a, got ~a" in-f last-d)
                                        `(= ,last-d ,in-f))))
             (ok out-sh (list obl) (list (list layer-idx 'Linear in-shape out-sh))))))

      ;; Conv2d: [B, C_in, H, W] -> [B, C_out, H_out, W_out]
      ((eq? cls 'Conv2d)
       (if (not (= rank 4))
           (fail (format "Conv2d expects 4D input [B, C, H, W], got rank ~a (~a)" rank in-shape))
           (let* ((ic   (field mod 'in-ch))
                  (oc   (field mod 'out-ch))
                  (ks   (%sv-pair (field mod 'kernel-size)))
                  (st   (%sv-pair (field mod 'stride)))
                  (pd   (%sv-pair (field mod 'padding)))
                  (dl   (%sv-pair (field mod 'dilation)))
                  (B    (list-ref in-shape 0))
                  (C    (list-ref in-shape 1))
                  (H    (list-ref in-shape 2))
                  (W    (list-ref in-shape 3))
                  (hr   (%sv-conv-dim H (car pd)  (car dl)  (car ks)  (car st)))
                  (wr   (%sv-conv-dim W (cadr pd) (cadr dl) (cadr ks) (cadr st)))
                  (out-sh (list B oc (cdr hr) (cdr wr)))
                  (obls (list
                          (%sv-make-obl layer-idx 'Conv2d
                                        (format "Conv2d channel mismatch: expected ~a, got ~a" ic C)
                                        `(= ,C ,ic))
                          (%sv-make-obl layer-idx 'Conv2d
                                        (format "Conv2d input height ~a too small for kernel ~a (pad=~a, dil=~a)" H (car ks) (car pd) (car dl))
                                        (car hr))
                          (%sv-make-obl layer-idx 'Conv2d
                                        (format "Conv2d input width ~a too small for kernel ~a (pad=~a, dil=~a)" W (cadr ks) (cadr pd) (cadr dl))
                                        (car wr)))))
             (ok out-sh obls (list (list layer-idx 'Conv2d in-shape out-sh))))))

      ;; Conv1d: [B, C_in, L] -> [B, C_out, L_out]
      ((eq? cls 'Conv1d)
       (if (not (= rank 3))
           (fail (format "Conv1d expects 3D input [B, C, L], got rank ~a" rank))
           (let* ((ic   (field mod 'in-ch))
                  (oc   (field mod 'out-ch))
                  (k    (field mod 'kernel-size))
                  (st   (field mod 'stride))
                  (pd   (field mod 'padding))
                  (dl   (field mod 'dilation))
                  (B    (list-ref in-shape 0))
                  (C    (list-ref in-shape 1))
                  (L    (list-ref in-shape 2))
                  (lr   (%sv-conv-dim L pd dl k st))
                  (out-sh (list B oc (cdr lr)))
                  (obls (list
                          (%sv-make-obl layer-idx 'Conv1d
                                        (format "Conv1d channel mismatch: expected ~a, got ~a" ic C)
                                        `(= ,C ,ic))
                          (%sv-make-obl layer-idx 'Conv1d
                                        (format "Conv1d input length ~a too small for kernel ~a" L k)
                                        (car lr)))))
             (ok out-sh obls (list (list layer-idx 'Conv1d in-shape out-sh))))))

      ;; ConvTranspose2d: [B, C_in, H, W] -> [B, C_out, H_out, W_out]
      ((eq? cls 'ConvTranspose2d)
       (if (not (= rank 4))
           (fail (format "ConvTranspose2d expects 4D input [B, C, H, W], got rank ~a" rank))
           (let* ((ic   (field mod 'in-ch))
                  (oc   (field mod 'out-ch))
                  (ks   (%sv-pair (field mod 'kernel-size)))
                  (st   (%sv-pair (field mod 'stride)))
                  (pd   (%sv-pair (field mod 'padding)))
                  (opd  (%sv-pair (field mod 'output-padding)))
                  (B    (list-ref in-shape 0))
                  (C    (list-ref in-shape 1))
                  (H    (list-ref in-shape 2))
                  (W    (list-ref in-shape 3))
                  (hr   (%sv-conv-transpose-dim H (car pd)  1 (car ks)  (car st)  (car opd)))
                  (wr   (%sv-conv-transpose-dim W (cadr pd) 1 (cadr ks) (cadr st) (cadr opd)))
                  (out-sh (list B oc (cdr hr) (cdr wr)))
                  (obls (list
                          (%sv-make-obl layer-idx 'ConvTranspose2d
                                        (format "ConvTranspose2d channel mismatch: expected ~a, got ~a" ic C)
                                        `(= ,C ,ic))
                          (%sv-make-obl layer-idx 'ConvTranspose2d "ConvTranspose2d output height must be > 0" (car hr))
                          (%sv-make-obl layer-idx 'ConvTranspose2d "ConvTranspose2d output width must be > 0" (car wr)))))
             (ok out-sh obls (list (list layer-idx 'ConvTranspose2d in-shape out-sh))))))

      ;; MaxPool2d / AvgPool2d: [B, C, H, W] -> [B, C, H_out, W_out]
      ((or (eq? cls 'MaxPool2d) (eq? cls 'AvgPool2d))
       (if (not (= rank 4))
           (fail (format "~a expects 4D input [B, C, H, W], got rank ~a" cls rank))
           (let* ((ks   (%sv-pair (field mod 'kernel-size)))
                  (st   (%sv-pair (field mod 'stride)))
                  (pd   (%sv-pair (field mod 'padding)))
                  (B    (list-ref in-shape 0))
                  (C    (list-ref in-shape 1))
                  (H    (list-ref in-shape 2))
                  (W    (list-ref in-shape 3))
                  (hr   (%sv-conv-dim H (car pd)  1 (car ks)  (car st)))
                  (wr   (%sv-conv-dim W (cadr pd) 1 (cadr ks) (cadr st)))
                  (out-sh (list B C (cdr hr) (cdr wr)))
                  (obls (list
                          (%sv-make-obl layer-idx cls
                                        (format "~a input height ~a too small for kernel ~a" cls H (car ks))
                                        (car hr))
                          (%sv-make-obl layer-idx cls
                                        (format "~a input width ~a too small for kernel ~a" cls W (cadr ks))
                                        (car wr)))))
             (ok out-sh obls (list (list layer-idx cls in-shape out-sh))))))

      ;; MaxPool1d / AvgPool1d
      ((or (eq? cls 'MaxPool1d) (eq? cls 'AvgPool1d))
       (if (not (= rank 3))
           (fail (format "~a expects 3D input [B, C, L], got rank ~a" cls rank))
           (let* ((k  (field mod 'kernel-size))
                  (st (field mod 'stride))
                  (pd (field mod 'padding))
                  (B  (list-ref in-shape 0))
                  (C  (list-ref in-shape 1))
                  (L  (list-ref in-shape 2))
                  (lr (%sv-conv-dim L pd 1 k st))
                  (out-sh (list B C (cdr lr)))
                  (obls (list (%sv-make-obl layer-idx cls (format "~a input length ~a too small" cls L) (car lr)))))
             (ok out-sh obls (list (list layer-idx cls in-shape out-sh))))))

      ;; AdaptiveAvgPool2d: [B, C, H, W] -> [B, C, oh, ow]
      ((eq? cls 'AdaptiveAvgPool2d)
       (if (not (= rank 4))
           (fail (format "AdaptiveAvgPool2d expects 4D input, got rank ~a" rank))
           (let* ((osz (%sv-pair (field mod 'output-size)))
                  (out-sh (list (list-ref in-shape 0) (list-ref in-shape 1) (car osz) (cadr osz))))
             (ok out-sh '() (list (list layer-idx 'AdaptiveAvgPool2d in-shape out-sh))))))

      ;; BatchNorm2d: [B, C, H, W]
      ((eq? cls 'BatchNorm2d)
       (if (not (= rank 4))
           (fail (format "BatchNorm2d expects 4D input, got rank ~a" rank))
           (let* ((nf (field mod 'num-features))
                  (C  (list-ref in-shape 1))
                  (obl (%sv-make-obl layer-idx 'BatchNorm2d
                                     (format "BatchNorm2d channels mismatch: expected ~a, got ~a" nf C)
                                     `(= ,C ,nf))))
             (ok in-shape (list obl) (list (list layer-idx 'BatchNorm2d in-shape in-shape))))))

      ;; BatchNorm1d: [B, C] or [B, C, L]
      ((eq? cls 'BatchNorm1d)
       (if (not (or (= rank 2) (= rank 3)))
           (fail (format "BatchNorm1d expects 2D or 3D input, got rank ~a" rank))
           (let* ((nf (field mod 'num-features))
                  (C  (list-ref in-shape 1))
                  (obl (%sv-make-obl layer-idx 'BatchNorm1d
                                     (format "BatchNorm1d channels mismatch: expected ~a, got ~a" nf C)
                                     `(= ,C ,nf))))
             (ok in-shape (list obl) (list (list layer-idx 'BatchNorm1d in-shape in-shape))))))

      ;; GroupNorm: [B, C, ...]
      ((eq? cls 'GroupNorm)
       (if (< rank 2)
           (fail (format "GroupNorm expects rank >= 2, got rank ~a" rank))
           (let* ((nc (field mod 'num-channels))
                  (C  (list-ref in-shape 1))
                  (obl (%sv-make-obl layer-idx 'GroupNorm
                                     (format "GroupNorm channels mismatch: expected ~a, got ~a" nc C)
                                     `(= ,C ,nc))))
             (ok in-shape (list obl) (list (list layer-idx 'GroupNorm in-shape in-shape))))))

      ;; LayerNorm: trailing dims match normalized-shape
      ((eq? cls 'LayerNorm)
       (let* ((nsh (field mod 'normalized-shape))
              (k   (length nsh)))
         (if (< rank k)
             (fail (format "LayerNorm expects rank >= ~a, got rank ~a" k rank))
             (let* ((tail (%sv-drop in-shape (- rank k)))
                    (obls (map (lambda (pair)
                                 (%sv-make-obl layer-idx 'LayerNorm
                                               (format "LayerNorm trailing dim mismatch: expected ~a, got ~a" (cdr pair) (car pair))
                                               `(= ,(car pair) ,(cdr pair))))
                               (map cons tail nsh))))
               (ok in-shape obls (list (list layer-idx 'LayerNorm in-shape in-shape)))))))

      ;; RMSNorm: last dim matches dim
      ((eq? cls 'RMSNorm)
       (if (< rank 1)
           (fail (format "RMSNorm expects rank >= 1, got rank ~a" rank))
           (let* ((d (field mod 'dim))
                  (last-d (%sv-last in-shape))
                  (obl (%sv-make-obl layer-idx 'RMSNorm
                                     (format "RMSNorm last dim mismatch: expected ~a, got ~a" d last-d)
                                     `(= ,last-d ,d))))
             (ok in-shape (list obl) (list (list layer-idx 'RMSNorm in-shape in-shape))))))

      ;; Flatten: collapses [start-dim..end-dim] into symbolic product!
      ((eq? cls 'Flatten)
       (let* ((sd0 (field mod 'start-dim))
              (ed0 (field mod 'end-dim))
              (sd  (if (< sd0 0) (+ rank sd0) sd0))
              (ed  (if (< ed0 0) (+ rank ed0) ed0)))
         (if (or (< sd 0) (>= ed rank) (> sd ed))
             (fail (format "Flatten invalid dim range [~a, ~a] for rank ~a" sd ed rank))
             (let* ((before (%sv-take in-shape sd))
                    (mid    (%sv-slice in-shape sd ed))
                    (after  (%sv-drop in-shape (+ ed 1)))
                    (prod   (if (= (length mid) 1) (car mid) (%sv-simp (cons '* mid))))
                    (out-sh (append before (list prod) after)))
               (ok out-sh '() (list (list layer-idx 'Flatten in-shape out-sh)))))))

      ;; Embedding: [...] -> [..., embedding-dim]
      ((eq? cls 'Embedding)
       (if (< rank 1)
           (fail "Embedding expects rank >= 1")
           (let ((out-sh (append in-shape (list (field mod 'embedding-dim)))))
             (ok out-sh '() (list (list layer-idx 'Embedding in-shape out-sh))))))

      ;; Residual: skip(x) + inner(x) must have matching shapes!
      ((eq? cls 'Residual)
       (let* ((inner (field mod 'inner))
              (sc    (field mod 'shortcut))
              (r-in  (%sv-propagate-module inner in-shape layer-idx)))
         (if (not (dict-ref r-in 'ok?))
             r-in
             (let* ((r-sc  (if sc (%sv-propagate-module sc in-shape layer-idx)
                               (let ((d (make-dict)))
                                 (dict-set! d 'ok? #t)
                                 (dict-set! d 'out-shape in-shape)
                                 (dict-set! d 'obligations '())
                                 (dict-set! d 'trace '())
                                 d))))
               (if (not (dict-ref r-sc 'ok?))
                   r-sc
                   (let ((sh1 (dict-ref r-in 'out-shape))
                         (sh2 (dict-ref r-sc 'out-shape)))
                     (if (not (= (length sh1) (length sh2)))
                         (fail (format "Residual branch rank mismatch: inner=~a vs skip=~a" sh1 sh2))
                         (let ((eq-obls
                                (map (lambda (p)
                                       (%sv-make-obl layer-idx 'Residual
                                                     (format "Residual skip mismatch: inner dim ~a != skip dim ~a" (car p) (cdr p))
                                                     `(= ,(car p) ,(cdr p))))
                                     (map cons sh1 sh2))))
                           (ok sh1
                               (append (dict-ref r-in 'obligations)
                                       (dict-ref r-sc 'obligations)
                                       eq-obls)
                               (list (list layer-idx 'Residual in-shape sh1)))))))))))

      (else
       (fail (format "Unsupported module class for static shape verification: ~a" cls))))))

;; ==================== Z3 Proof & Synthesis Engine ====================

(define (%sv-extract-user-model full-model user-syms)
  (let ((d (make-dict)))
    (for-each (lambda (s)
                (when (and (dict? full-model) (dict-has? full-model s))
                  (dict-set! d s (dict-ref full-model s))))
              user-syms)
    d))

(define (%sv-check-obligations obligations user-syms assumptions)
  "Use Z3 to formally prove every obligation holds universally under `assumptions` + `sym > 0`.
Returns `#t` if all obligations are universally valid (QED!), or returns the first failing
obligation dict augmented with `'counterexample`."
  (let ((s (Z3Solver))
        (all-syms (%sv-collect-from-list
                   (append assumptions (map (lambda (o) (dict-ref o 'constraint)) obligations))
                   user-syms)))
    (for-each (lambda (sym)
                (s 'int sym)
                (s 'assert! `(> ,sym 0)))
              all-syms)
    (for-each (lambda (a) (s 'assert! a)) assumptions)
    (let loop ((obls obligations))
      (if (null? obls)
          (begin (s 'close!) #t)
          (let* ((o (car obls))
                 (c (dict-ref o 'constraint)))
            (s 'push!)
            (s 'assert! `(not ,c))
            (let ((st (s 'check)))
              (if (eq? st 'unsat)
                  (begin
                    (s 'pop!)
                    ;; Obligation proven! Assert it as a known fact for downstream layers
                    (s 'assert! c)
                    (loop (cdr obls)))
                  (let* ((m  (if (eq? st 'sat) (s 'model) #f))
                         (ce (%sv-extract-user-model m user-syms)))
                    (s 'close!)
                    (dict-set! o 'status 'error)
                    (dict-set! o 'counterexample ce)
                    o))))))))

(define (verify-model-shapes model input-shape . rest)
  "Statically verify tensor shapes across `model` for symbolic `input-shape` (e.g. `'(B 3 H W)`).
Optional `assumptions`: list of SMT S-exprs such as `'((>= H 16) (>= W 16) (= H W))`.
Returns a dict:
  - On success: `'status => 'verified`, `'output-shape`, `'trace`, `'checks`
  - On bug:     `'status => 'error`, `'layer-index`, `'layer-type`, `'reason`, `'constraint`, `'counterexample`"
  (let* ((assumptions (if (pair? rest) (car rest) '()))
         (user-syms   (%sv-collect-from-list input-shape '()))
         (prop        (%sv-propagate-module model input-shape 0)))
    (if (not (dict-ref prop 'ok?))
        (begin
          (dict-set! prop 'status 'error)
          (dict-set! prop 'counterexample (make-dict))
          prop)
        (let* ((obls (dict-ref prop 'obligations))
               (chk  (%sv-check-obligations obls user-syms assumptions)))
          (if (eq? chk #t)
              (let ((out (make-dict)))
                (dict-set! out 'status       'verified)
                (dict-set! out 'input-shape  input-shape)
                (dict-set! out 'output-shape (dict-ref prop 'out-shape))
                (dict-set! out 'trace        (dict-ref prop 'trace))
                (dict-set! out 'checks       (length obls))
                out)
              chk)))))

(define (solve-valid-input-shape model input-shape . rest)
  "Use Z3 backwards through `model`'s symbolic shape equations to SYNTHESIZE a concrete valid
input shape matching symbolic template `input-shape` (e.g. `'(B 3 H W)`) and optional `assumptions`
(e.g. `'((= B 4) (= H W))`).
Returns a dict with `'status` (`'sat` or `'unsat`), `'solution` (dict), `'input-shape`, `'output-shape`."
  (let* ((assumptions (if (pair? rest) (car rest) '()))
         (user-syms   (%sv-collect-from-list input-shape '()))
         (prop        (%sv-propagate-module model input-shape 0))
         (out         (make-dict)))
    (if (not (dict-ref prop 'ok?))
        (begin
          (dict-set! out 'status 'error)
          (dict-set! out 'reason (dict-ref prop 'reason))
          out)
        (let* ((obls     (dict-ref prop 'obligations))
               (all-syms (%sv-collect-from-list
                          (append assumptions (map (lambda (o) (dict-ref o 'constraint)) obls))
                          user-syms))
               (s        (Z3Solver)))
          (for-each (lambda (sym)
                      (s 'int sym)
                      (s 'assert! `(> ,sym 0)))
                    all-syms)
          (for-each (lambda (a) (s 'assert! a)) assumptions)
          (for-each (lambda (o) (s 'assert! (dict-ref o 'constraint))) obls)
          (let ((st (s 'check)))
            (if (eq? st 'sat)
                (let* ((m      (s 'model))
                       (sol    (%sv-extract-user-model m user-syms))
                       (in-c   (map (lambda (d) (%sv-eval-with-model d m)) input-shape))
                       (out-c  (map (lambda (d) (%sv-eval-with-model d m)) (dict-ref prop 'out-shape))))
                  (s 'close!)
                  (dict-set! out 'status       'sat)
                  (dict-set! out 'solution     sol)
                  (dict-set! out 'input-shape  in-c)
                  (dict-set! out 'output-shape out-c)
                  out)
                (begin
                  (s 'close!)
                  (dict-set! out 'status st)
                  out)))))))

;; ==================== AST-Level Symbolic Tensor Shape Verification ====================

(define %sv-unary-tensor-ops
  '(exp log sqrt tanh sin cos abs neg
    nn-relu nn-sigmoid nn-silu nn-gelu nn-tanh nn-softmax nn-log-softmax nn-softplus
    tensor-abs tensor-neg tensor-exp tensor-log tensor-sqrt))

(define %sv-binary-bcast-ops
  '(+ - * / tensor-add tensor-sub tensor-mul tensor-div))

(define (%sv-broadcast-shapes sh1 sh2 expr)
  "Compute PyTorch/NumPy broadcasted symbolic shape + Z3 compatibility obligations.
Returns `(cons obligations out-shape)`."
  (let* ((r1 (length sh1))
         (r2 (length sh2))
         (rm (max r1 r2))
         (p1 (append (let lp ((k (- rm r1)) (a '())) (if (<= k 0) a (lp (- k 1) (cons 1 a)))) sh1))
         (p2 (append (let lp ((k (- rm r2)) (a '())) (if (<= k 0) a (lp (- k 1) (cons 1 a)))) sh2)))
    (let loop ((xs p1) (ys p2) (obls '()) (out '()))
      (if (null? xs)
          (cons (reverse obls) (reverse out))
          (let ((a (car xs)) (b (car ys)))
            (cond
              ((equal? a b) (loop (cdr xs) (cdr ys) obls (cons a out)))
              ((equal? a 1) (loop (cdr xs) (cdr ys) obls (cons b out)))
              ((equal? b 1) (loop (cdr xs) (cdr ys) obls (cons a out)))
              (else
               (let ((obl (%sv-make-obl 0 'Broadcast
                                        (format "Incompatible broadcast dims ~a and ~a in ~a" a b expr)
                                        `(or (= ,a ,b) (= ,a 1) (= ,b 1))))
                     (dim `(ite (= ,a 1) ,b ,a)))
                 (loop (cdr xs) (cdr ys) (cons obl obls) (cons dim out))))))))))

(define (%sv-propagate-expr expr env)
  "Symbolically propagate tensor shapes through a LiTorch S-expression AST.
Returns `(list ok? shape obligations error-reason)`."
  (cond
    ((number? expr)
     (list #t '() '() #f))
    ((symbol? expr)
     (if (dict-has? env expr)
         (list #t (dict-ref env expr) '() #f)
         (list #f #f '() (format "Unknown tensor variable: ~a" expr))))
    ((not (pair? expr))
     (list #t '() '() #f))
    (else
     (let ((op (car expr)) (args (cdr expr)))
       (cond
         ;; `let` / `let*` local shape bindings
         ((or (eq? op 'let) (eq? op 'let*))
          (let ((bindings (car args))
                (body     (cadr args))
                (new-env  (make-dict)))
            (for-each (lambda (k) (dict-set! new-env k (dict-ref env k))) (dict-keys env))
            (let loop ((bs bindings) (obls '()))
              (if (null? bs)
                  (let ((rb (%sv-propagate-expr body new-env)))
                    (if (car rb)
                        (list #t (cadr rb) (append obls (caddr rb)) #f)
                        rb))
                  (let* ((b  (car bs))
                         (vr (car b))
                         (ex (cadr b))
                         (r  (%sv-propagate-expr ex (if (eq? op 'let*) new-env env))))
                    (if (not (car r))
                        r
                        (begin
                          (dict-set! new-env vr (cadr r))
                          (loop (cdr bs) (append obls (caddr r))))))))))

         ;; Unary elementwise ops preserve shape
         ((memq op %sv-unary-tensor-ops)
          (%sv-propagate-expr (car args) env))

         ;; Transpose method `(x 't)`
         ((and (= (length args) 1) (equal? (car args) ''t))
          (let ((rx (%sv-propagate-expr op env)))
            (if (not (car rx))
                rx
                (let ((sh (cadr rx)))
                  (if (not (= (length sh) 2))
                      (list #f #f '() (format "(.t) expects 2D tensor, got rank ~a (~a)" (length sh) sh))
                      (list #t (list (cadr sh) (car sh)) (caddr rx) #f))))))

         ;; `(tensor-transpose x d0 d1)`
         ((eq? op 'tensor-transpose)
          (let ((rx (%sv-propagate-expr (car args) env)))
            (if (not (car rx))
                rx
                (let* ((sh (cadr rx))
                       (rk (length sh))
                       (d0 (let ((v (cadr args)))  (if (< v 0) (+ rk v) v)))
                       (d1 (let ((v (caddr args))) (if (< v 0) (+ rk v) v))))
                  (if (or (< d0 0) (>= d0 rk) (< d1 0) (>= d1 rk))
                      (list #f #f '() (format "tensor-transpose dims (~a, ~a) out of range for rank ~a" d0 d1 rk))
                      (let ((v0 (list-ref sh d0))
                            (v1 (list-ref sh d1)))
                        (let lp ((i 0) (xs sh) (acc '()))
                          (if (null? xs)
                              (list #t (reverse acc) (caddr rx) #f)
                              (lp (+ i 1) (cdr xs)
                                  (cons (cond ((= i d0) v1) ((= i d1) v0) (else (car xs))) acc))))))))))

         ;; Matrix multiplication: `tensor-matmul` / `@`
         ((or (eq? op 'tensor-matmul) (eq? op '@))
          (let ((ra (%sv-propagate-expr (car args) env))
                (rb (%sv-propagate-expr (cadr args) env)))
            (cond
              ((not (car ra)) ra)
              ((not (car rb)) rb)
              (else
               (let* ((sa (cadr ra)) (sb (cadr rb))
                      (rka (length sa)) (rkb (length sb)))
                 (cond
                   ((or (< rka 2) (< rkb 2))
                    (list #f #f '() (format "MatMul expects rank >= 2, got ~a and ~a" sa sb)))
                   ((and (= rka 2) (= rkb 2))
                    (let ((M (car sa)) (K1 (cadr sa)) (K2 (car sb)) (N (cadr sb)))
                      (list #t (list M N)
                            (append (caddr ra) (caddr rb)
                                    (list (%sv-make-obl 0 'MatMul
                                                        (format "MatMul inner dim mismatch: ~a != ~a in ~a" K1 K2 expr)
                                                        `(= ,K1 ,K2))))
                            #f)))
                   ((= rkb 2)
                    ;; [..., K1] @ [K2, N] -> [..., N]
                    (let ((K1 (%sv-last sa)) (K2 (car sb)) (N (cadr sb)))
                      (list #t (%sv-replace-last sa N)
                            (append (caddr ra) (caddr rb)
                                    (list (%sv-make-obl 0 'MatMul
                                                        (format "MatMul inner dim mismatch: ~a != ~a in ~a" K1 K2 expr)
                                                        `(= ,K1 ,K2))))
                            #f)))
                   (else
                    ;; Batched ND @ ND: broadcast leading dims, check K1 == K2
                    (let* ((lead-a (%sv-take sa (- rka 2)))
                           (lead-b (%sv-take sb (- rkb 2)))
                           (M  (list-ref sa (- rka 2)))
                           (K1 (list-ref sa (- rka 1)))
                           (K2 (list-ref sb (- rkb 2)))
                           (N  (list-ref sb (- rkb 1)))
                           (br (%sv-broadcast-shapes lead-a lead-b expr)))
                      (list #t (append (cdr br) (list M N))
                            (append (caddr ra) (caddr rb) (car br)
                                    (list (%sv-make-obl 0 'MatMul
                                                        (format "Batched MatMul inner dim mismatch: ~a != ~a in ~a" K1 K2 expr)
                                                        `(= ,K1 ,K2))))
                            #f)))))))))

         ;; `nn-linear`: (nn-linear x w [b])
         ((eq? op 'nn-linear)
          (let ((rx (%sv-propagate-expr (car args) env))
                (rw (%sv-propagate-expr (cadr args) env)))
            (cond
              ((not (car rx)) rx)
              ((not (car rw)) rw)
              (else
               (let ((sx (cadr rx)) (sw (cadr rw)))
                 (if (or (< (length sx) 1) (not (= (length sw) 2)))
                     (list #f #f '() (format "nn-linear invalid ranks: x=~a, w=~a" sx sw))
                     (let* ((obls (append (caddr rx) (caddr rw)
                                          (list (%sv-make-obl 0 'nn-linear
                                                              (format "nn-linear in_features mismatch: ~a != ~a" (%sv-last sx) (cadr sw))
                                                              `(= ,(%sv-last sx) ,(cadr sw))))))
                            (obls2 (if (>= (length args) 3)
                                       (let ((rb (%sv-propagate-expr (caddr args) env)))
                                         (if (not (car rb))
                                             rb
                                             (let ((sb (cadr rb)))
                                               (if (not (= (length sb) 1))
                                                   (list #f #f '() (format "nn-linear bias must be 1D, got ~a" sb))
                                                   (append obls (caddr rb)
                                                           (list (%sv-make-obl 0 'nn-linear
                                                                               (format "nn-linear bias mismatch: ~a != ~a" (car sb) (car sw))
                                                                               `(= ,(car sb) ,(car sw)))))))))
                                       obls)))
                       (if (and (pair? obls2) (eq? (car obls2) #f))
                           obls2
                           (list #t (%sv-replace-last sx (car sw)) obls2 #f)))))))))

         ;; Elementwise binary broadcasting ops: +, -, *, /, tensor-add, ...
         ((memq op %sv-binary-bcast-ops)
          (let loop ((xs args) (cur-sh '()) (obls '()))
            (if (null? xs)
                (list #t cur-sh obls #f)
                (let ((r (%sv-propagate-expr (car xs) env)))
                  (if (not (car r))
                      r
                      (let* ((sh (cadr r))
                             (br (%sv-broadcast-shapes cur-sh sh expr)))
                        (loop (cdr xs) (cdr br) (append obls (caddr r) (car br)))))))))

         ;; `(tensor-sum x [dim] [keepdim])` / `(tensor-mean x [dim] [keepdim])`
         ((or (eq? op 'tensor-sum) (eq? op 'tensor-mean))
          (let ((rx (%sv-propagate-expr (car args) env)))
            (if (not (car rx))
                rx
                (let ((sh (cadr rx)))
                  (if (= (length args) 1)
                      (list #t '() (caddr rx) #f)
                      (let* ((rk (length sh))
                             (d0 (cadr args))
                             (d  (if (< d0 0) (+ rk d0) d0))
                             (kd (and (>= (length args) 3) (caddr args))))
                        (if (or (< d 0) (>= d rk))
                            (list #f #f '() (format "~a dim ~a out of range for rank ~a" op d0 rk))
                            (let ((out-sh (if kd
                                              (append (%sv-take sh d) (list 1) (%sv-drop sh (+ d 1)))
                                              (append (%sv-take sh d) (%sv-drop sh (+ d 1))))))
                              (list #t out-sh (caddr rx) #f)))))))))

         ;; `(tensor-cat (list t1 t2 ...) dim)`
         ((eq? op 'tensor-cat)
          (let* ((list-form (car args))
                 (ts (if (and (pair? list-form) (eq? (car list-form) 'list)) (cdr list-form) '()))
                 (d0 (if (>= (length args) 2) (cadr args) 0)))
            (if (null? ts)
                (list #f #f '() "tensor-cat requires a non-empty `(list ...)` of tensors")
                (let ((rs (map (lambda (t) (%sv-propagate-expr t env)) ts)))
                  (let ((bad (%sv-find (lambda (r) (not (car r))) rs)))
                    (if bad
                        bad
                        (let* ((sh0 (cadr (car rs)))
                               (rk  (length sh0))
                               (d   (if (< d0 0) (+ rk d0) d0)))
                          (if (or (< d 0) (>= d rk))
                              (list #f #f '() (format "tensor-cat dim ~a out of range for rank ~a" d0 rk))
                              (let lp ((rest (cdr rs))
                                       (cat-dim (list-ref sh0 d))
                                       (obls (caddr (car rs))))
                                (if (null? rest)
                                    (list #t
                                          (append (%sv-take sh0 d) (list (%sv-simp cat-dim)) (%sv-drop sh0 (+ d 1)))
                                          obls #f)
                                    (let ((sh (cadr (car rest))))
                                      (if (not (= (length sh) rk))
                                          (list #f #f '() (format "tensor-cat rank mismatch: ~a vs ~a" sh0 sh))
                                          (let ((dim-obls '()))
                                            (for* (i 0 rk)
                                              (unless (= i d)
                                                (setq dim-obls
                                                      (cons (%sv-make-obl 0 'tensor-cat
                                                                          (format "tensor-cat dim ~a mismatch: ~a != ~a" i (list-ref sh0 i) (list-ref sh i))
                                                                          `(= ,(list-ref sh0 i) ,(list-ref sh i)))
                                                            dim-obls))))
                                            (lp (cdr rest)
                                                `(+ ,cat-dim ,(list-ref sh d))
                                                (append obls (caddr (car rest)) (reverse dim-obls))))))))))))))))

         (else
          (list #f #f '() (format "Unsupported AST op for shape verification: ~a" op))))))))

(define (verify-expr-shapes expr shape-env . rest)
  "Statically verify tensor shapes of raw LiTorch S-expression `expr` given `shape-env`
(a dict or alist mapping variable symbols to symbolic shapes, e.g. `'((A B M K) (B B K N))` or dict).
Optional `assumptions`: list of SMT S-expressions.
Returns a dict: `'status => 'verified` + `'output-shape` + `'checks`, OR `'status => 'error` + `'counterexample`."
  (let* ((assumptions (if (pair? rest) (car rest) '()))
         (env (if (dict? shape-env)
                  shape-env
                  (let ((d (make-dict)))
                    (for-each (lambda (p) (dict-set! d (car p) (cdr p))) shape-env)
                    d)))
         (user-syms (fold-left (lambda (acc k) (%sv-collect-from-list (dict-ref env k) acc))
                               '() (dict-keys env)))
         (prop (%sv-propagate-expr expr env)))
    (if (not (car prop))
        (let ((d (make-dict)))
          (dict-set! d 'status 'error)
          (dict-set! d 'reason (cadddr prop))
          (dict-set! d 'counterexample (make-dict))
          d)
        (let* ((out-sh (cadr prop))
               (obls   (caddr prop))
               (chk    (%sv-check-obligations obls user-syms assumptions)))
          (if (eq? chk #t)
              (let ((out (make-dict)))
                (dict-set! out 'status       'verified)
                (dict-set! out 'output-shape out-sh)
                (dict-set! out 'checks       (length obls))
                out)
              chk)))))
