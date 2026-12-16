;; Full PyTorch Backend Tensor Class Test Suite

(println "=== Running test_tensor.scm ===")
(println "PyTorch version:" (torch-version) "| CUDA available:" (torch-cuda-available?))
(torch-manual-seed! 1234)

;; 1. Creation, Metadata & OOP Method Dispatch
(define a (tensor '((1.0 2.0 3.0) (4.0 5.0 6.0))))
(assert-equal (tensor? a) #t "tensor?")
(assert-equal (a 'shape) '(2 3) "OOP shape")
(assert-equal (a 'ndim) 2 "OOP ndim")
(assert-equal (a 'numel) 6 "OOP numel")
(assert-equal (a 'dtype) 'float32 "OOP dtype")
(assert-equal (a 'device) 'cpu "OOP device")
(assert-equal (a '->list) '((1.0 2.0 3.0) (4.0 5.0 6.0)) "tensor->list")
(assert-equal (tensor-shape (tensor-zeros '(3 4 5))) '(3 4 5) "zeros shape")
(assert-equal ((tensor-ones '(2 2) 'dtype 'float64) 'dtype) 'float64 "explicit float64 dtype")
(assert-equal ((tensor-eye 3) '->list) '((1.0 0.0 0.0) (0.0 1.0 0.0) (0.0 0.0 1.0)) "eye")
(assert-equal ((tensor-arange 0 10 2) '->list) '(0 2 4 6 8) "arange")
(assert-equal (tensor-allclose? (tensor-linspace 0.0 1.0 5) (tensor '(0.0 0.25 0.5 0.75 1.0))) #t "linspace")
(assert-equal ((tensor-full '(2 2) 7) '->list) '((7 7) (7 7)) "full")

;; 2. Indexing, Slicing & Mutation
(assert-equal ((a 'ref 1 2) 'item) 6.0 "tensor-ref multi-index")
(define m (tensor-zeros '(2 3)))
(m 'set! 0 1 9.0)
(m 'set! 1 2 4.0)
(assert-equal (m '->list) '((0.0 9.0 0.0) (0.0 0.0 4.0)) "tensor-set!")
(assert-equal ((a 'slice 1 0 2) '->list) '((1.0 2.0) (4.0 5.0)) "tensor-slice")
(assert-equal ((a 'select 0 1) '->list) '(4.0 5.0 6.0) "tensor-select")
(assert-equal ((tensor-masked-select a (tensor-gt a 3.0)) '->list) '(4.0 5.0 6.0) "masked-select")
(assert-equal ((tensor-where (tensor-gt a 3.0) a 0.0) '->list) '((0.0 0.0 0.0) (4.0 5.0 6.0)) "tensor-where")

;; 3. Shape Manipulation
(assert-equal ((a 'reshape '(3 2)) 'shape) '(3 2) "reshape")
(assert-equal ((a 't) '->list) '((1.0 4.0) (2.0 5.0) (3.0 6.0)) "transpose 2D")
(assert-equal ((tensor-unsqueeze a 0) 'shape) '(1 2 3) "unsqueeze")
(assert-equal ((tensor-squeeze (tensor-unsqueeze a 0) 0) 'shape) '(2 3) "squeeze")
(assert-equal ((tensor-flatten a) '->list) '(1.0 2.0 3.0 4.0 5.0 6.0) "flatten")
(assert-equal ((tensor-cat (list a a) 0) 'shape) '(4 3) "cat dim=0")
(assert-equal ((tensor-stack (list a a) 0) 'shape) '(2 2 3) "stack")
(assert-equal (length (tensor-chunk a 2 0)) 2 "chunk")
(assert-equal ((tensor-flip (tensor '(1 2 3)) '(0)) '->list) '(3 2 1) "flip")

;; 4. Elementwise Math, In-place Ops, Reductions & Sorting
(define b (tensor '((10.0 20.0 30.0) (40.0 50.0 60.0))))
(assert-equal ((send a 'add b) '->list) '((11.0 22.0 33.0) (44.0 55.0 66.0)) "send add")
(assert-equal ((tensor-mul a 2.0) '->list) '((2.0 4.0 6.0) (8.0 10.0 12.0)) "scalar mul")
(assert-equal ((tensor-sum a) 'item) 21.0 "sum")
(assert-equal ((tensor-mean a) 'item) 3.5 "mean")
(assert-equal ((tensor-sum a 0) '->list) '(5.0 7.0 9.0) "sum dim=0")
(assert-equal ((tensor-argmax a) 'item) 5 "argmax")

(define inp (tensor '(1.0 2.0 3.0)))
(inp 'mul! 3.0)
(inp 'add! 1.0)
(assert-equal (inp '->list) '(4.0 7.0 10.0) "in-place mul! and add!")

(define unsorted (tensor '(3.0 1.0 4.0 1.5 9.0 2.0)))
(define top2 (tensor-topk unsorted 2))
(assert-equal ((car top2) '->list) '(9.0 4.0) "topk values")
(assert-equal ((cadr top2) '->list) '(4 2) "topk indices")

;; 5. Linear Algebra (BLAS & torch::linalg)
(define M1 (tensor '((1.0 2.0) (3.0 4.0)) 'dtype 'float64))
(define M2 (tensor '((5.0 6.0) (7.0 8.0)) 'dtype 'float64))
(assert-equal ((M1 'matmul M2) '->list) '((19.0 22.0) (43.0 50.0)) "matmul")
(assert-equal ((tensor-einsum "ij,jk->ik" M1 M2) '->list) '((19.0 22.0) (43.0 50.0)) "einsum")
(assert-near  ((linalg-det M1) 'item) -2.0 1e-10 "linalg-det")
(assert-equal (tensor-allclose? (tensor-matmul M1 (linalg-inv M1)) (tensor-eye 2 'dtype 'float64)) #t "linalg-inv")

;; Linear system Ax = b
(define A (tensor '((3.0 1.0) (1.0 2.0)) 'dtype 'float64))
(define rhs (tensor '(9.0 8.0) 'dtype 'float64))
(define sol (linalg-solve A rhs))
(assert-equal (tensor-allclose? sol (tensor '(2.0 3.0) 'dtype 'float64)) #t "linalg-solve")

;; Cholesky, QR, SVD, Eigh
(define spd (tensor '((4.0 2.0) (2.0 3.0)) 'dtype 'float64))
(define L (linalg-cholesky spd))
(assert-equal (tensor-allclose? (tensor-matmul L (L 't)) spd) #t "linalg-cholesky")

(define qr-res (linalg-qr M1))
(assert-equal (tensor-allclose? (tensor-matmul (car qr-res) (cadr qr-res)) M1) #t "linalg-qr")

(define svd-res (linalg-svd M1))
(let ((U (car svd-res)) (S (cadr svd-res)) (Vh (caddr svd-res)))
  (assert-equal (tensor-allclose? (tensor-matmul (tensor-matmul U (tensor-diag S)) Vh) M1) #t "linalg-svd"))

(define eigh-res (linalg-eigh spd))
(let ((vals (car eigh-res)) (vecs (cadr eigh-res)))
  (assert-equal (tensor-allclose? (tensor-matmul spd vecs)
                                  (tensor-matmul vecs (tensor-diag vals))) #t "linalg-eigh"))

;; 6. FFT round-trip
(define sig (tensor '(1.0 2.0 3.0 4.0 3.0 2.0 1.0 0.0) 'dtype 'float64))
(define rec (fft-irfft (fft-rfft sig) 8))
(assert-equal (tensor-allclose? sig rec) #t "rfft/irfft round-trip")

;; 7. Neural Network Functional Ops
(define x-img (tensor-randn '(2 3 8 8)))
(define conv-w (tensor-randn '(4 3 3 3)))
(define conv-b (tensor-zeros '(4)))
(define conv-out (nn-conv2d x-img conv-w conv-b 1 1))
(assert-equal (conv-out 'shape) '(2 4 8 8) "nn-conv2d shape")
(assert-equal ((nn-max-pool2d conv-out 2) 'shape) '(2 4 4 4) "nn-max-pool2d shape")
(assert-equal ((nn-adaptive-avg-pool2d conv-out '(1 1)) 'shape) '(2 4 1 1) "nn-adaptive-avg-pool2d")

(define ln-out (nn-layer-norm (tensor '((1.0 2.0 3.0 4.0))) '(4)))
(assert-near ((ln-out 'mean) 'item) 0.0 1e-5 "nn-layer-norm zero mean")

(define emb-w (tensor '((1.0 2.0) (3.0 4.0) (5.0 6.0))))
(assert-equal ((nn-embedding (tensor '(2 0)) emb-w) '->list) '((5.0 6.0) (1.0 2.0)) "nn-embedding")

;; Scaled dot-product attention (Transformer primitive!)
(define q (tensor-randn '(1 2 4 8)))
(define k (tensor-randn '(1 2 4 8)))
(define v (tensor-randn '(1 2 4 8)))
(assert-equal ((nn-scaled-dot-product-attention q k v #f #t) 'shape) '(1 2 4 8) "nn-scaled-dot-product-attention")

;; Softmax & Cross Entropy
(define probs (nn-softmax (tensor '(1.0 2.0 3.0)) 0))
(assert-near ((probs 'sum) 'item) 1.0 1e-6 "softmax sums to 1")
(define ce (nn-cross-entropy (tensor '((2.0 0.5 -1.0) (-1.0 3.0 0.0))) (tensor '(0 1))))
(assert (< (ce 'item) 0.5) "cross-entropy low for confident correct logits")

;; 8. Autograd & Higher-Order Derivatives
;; f(x) = x^3 + 2x => f'(x) = 3x^2 + 2, f''(x) = 6x. At x = 3: f'=29, f''=18
(define x-ag (tensor 3.0 'dtype 'float64 'requires-grad #t))
(define y-ag (tensor-add (tensor-pow x-ag 3.0) (tensor-mul x-ag 2.0)))
(define dy-dx (car (autograd-grad y-ag x-ag #f #t #t)))
(assert-near (dy-dx 'item) 29.0 1e-10 "first derivative via autograd-grad")
(define d2y-dx2 (car (autograd-grad dy-dx x-ag)))
(assert-near (d2y-dx2 'item) 18.0 1e-10 "second derivative via autograd-grad")

;; Standard backward! and no-grad
(define w-ag (tensor '(2.0 3.0) 'requires-grad #t))
(define z-ag (tensor-sum (tensor-pow w-ag 2.0)))
(z-ag 'backward!)
(assert-equal ((w-ag 'grad) '->list) '(4.0 6.0) "backward! gradient")
(no-grad
  (define ng (tensor-mul w-ag 5.0))
  (assert-equal (ng 'requires-grad?) #f "no-grad disables gradient tracking"))

;; 9. Optimizer test (minimize (p - 5)^2 using Adam)
(define p (tensor '(0.0) 'requires-grad #t))
(define opt (optim-adam (list p) 0.2))
(let loop ((i 0))
  (when (< i 150)
    (opt 'zero-grad!)
    (let ((loss (tensor-pow (tensor-sub p 5.0) 2.0)))
      (loss 'backward!)
      (opt 'step!))
    (loop (+ i 1))))
(assert-near (p 'item) 5.0 1e-2 "Adam optimizer converges to minimum")

;; 10. Serialization round-trip
(define orig (tensor '((1.5 -2.5) (3.25 4.75)) 'dtype 'float64))
(tensor-save orig "/tmp/litorch_test_tensor.pt")
(define loaded (tensor-load "/tmp/litorch_test_tensor.pt"))
(assert-equal (tensor-equal? orig loaded) #t "tensor-save / tensor-load round-trip")

;; 11. PyTorch / NumPy `[...]` bracket slicing & in-place assignment
(let* ((m ((tensor-arange 0 24 'dtype 'int64) 'reshape '(6 4)))
       (v (tensor-arange 0 10 'dtype 'int64)))
  ;; Basic 1D & 2D range slices
  (assert-equal ((m [2:5, :]) 'shape) '(3 4) "m[2:5, :] shape")
  (assert-equal ((m [2:5, :]) '->list) '((8 9 10 11) (12 13 14 15) (16 17 18 19)) "m[2:5, :] values")
  (assert-equal ((m [1:4, 1:3]) '->list) '((5 6) (9 10) (13 14)) "m[1:4, 1:3]")
  (assert-equal ((m [:, 0:4:2]) '->list) '((0 2) (4 6) (8 10) (12 14) (16 18) (20 22)) "m[:, 0:4:2] step")
  (assert-equal ((m [2:5 :]) '->list) ((m [2:5, :]) '->list) "space-separated m[2:5 :]")
  ;; Open bounds & single indices & negative indices
  (assert-equal ((v [:4]) '->list) '(0 1 2 3) "v[:4]")
  (assert-equal ((v [7:]) '->list) '(7 8 9) "v[7:]")
  (assert-equal ((m [0, 3]) 'item) 3 "m[0, 3]")
  (assert-equal ((m [-1, -1]) 'item) 23 "m[-1, -1]")
  ;; Negative steps (NumPy reverse / strided reverse)
  (assert-equal ((v [::-1]) '->list) '(9 8 7 6 5 4 3 2 1 0) "v[::-1]")
  (assert-equal ((v [::-2]) '->list) '(9 7 5 3 1) "v[::-2]")
  (assert-equal ((v [6:1:-2]) '->list) '(6 4 2) "v[6:1:-2]")
  (assert-equal ((m [::-1, -1]) '->list) '(23 19 15 11 7 3) "m[::-1, -1]")
  ;; Ellipsis (...) and axis insertion (None)
  (let ((t3 ((tensor-arange 0 24 'dtype 'int64) 'reshape '(2 3 4))))
    (assert-equal ((t3 [..., -1]) 'shape) '(2 3) "t3[..., -1] shape")
    (assert-equal ((t3 [1, ..., 2]) '->list) '(14 18 22) "t3[1, ..., 2]")
    (assert-equal ((m [:, None, :]) 'shape) '(6 1 4) "m[:, None, :] unsqueeze"))
  ;; Dynamic variables & arbitrary expressions inside [...] (also inside VM functions!)
  (define (dyn-slice mat r0 r1 c)
    (mat [r0:(+ r1 1), c]))
  (assert-equal ((dyn-slice m 1 3 2) '->list) '(6 10 14) "dynamic variables & exprs in [...] inside VM fn")
  ;; Boolean mask & integer index tensor
  (assert-equal ((v [(v 'gt 6)]) '->list) '(7 8 9) "boolean mask v[(v 'gt 6)]")
  (let ((idx (tensor '(5 1 3) 'dtype 'int64)))
    (assert-equal ((m [idx, 0]) '->list) '(20 4 12) "index tensor m[idx, 0]"))
  ;; In-place slice assignment: (t [...] val)
  (let ((w (tensor-zeros '(4 4))))
    (w [1:3, 1:3] 5.0)
    (assert-equal ((w [1, 1]) 'item) 5.0 "in-place scalar slice assignment")
    (assert-equal ((w [0, 0]) 'item) 0.0 "outside slice untouched")
    (w [0, 0:2] (tensor '(7.0 8.0)))
    (assert-equal ((w [0, :2]) '->list) '(7.0 8.0) "in-place tensor slice assignment")))

;; 12. PyTorch runtime errors caught cleanly by Lisp try/catch
(assert-equal
  (try (tensor-matmul (tensor-zeros '(2 3)) (tensor-zeros '(4 5)))
       (catch err (string? err)))
  #t
  "PyTorch shape mismatch caught as LispError")

;; 13. Overloaded PyTorch-semantics operators (+, -, *, /, @, //, %, **, math, cmp, bitwise)
(let ((a (tensor '(1.0 2.0 3.0)))
      (b (tensor '(4.0 5.0 6.0)))
      (ai (tensor '(1 2 3) 'dtype 'int64))
      (bi (tensor '(4 5 6) 'dtype 'int64)))

  ;; Basic arithmetic, variadic, unary, scalar-left & scalar-right
  (assert-equal ((+ a b) '->list) '(5.0 7.0 9.0) "tensor + tensor")
  (assert-equal ((+ a b 1.0) '->list) '(6.0 8.0 10.0) "variadic tensor +")
  (assert-equal ((+ 1 2 a) '->list) '(4.0 5.0 6.0) "leading scalars + tensor")
  (assert-equal ((+ a) '->list) '(1.0 2.0 3.0) "unary + tensor")
  (assert-equal ((- a) '->list) '(-1.0 -2.0 -3.0) "unary - tensor")
  (assert-equal ((- b a) '->list) '(3.0 3.0 3.0) "tensor - tensor")
  (assert-equal ((- 10.0 a) '->list) '(9.0 8.0 7.0) "scalar - tensor")
  (assert-equal ((- a 1.0 0.5) '->list) '(-0.5 0.5 1.5) "variadic tensor -")
  (assert-equal ((* a b) '->list) '(4.0 10.0 18.0) "tensor * tensor")
  (assert-equal ((* 2.0 a 3.0) '->list) '(6.0 12.0 18.0) "variadic scalar * tensor")
  (assert-equal ((/ b a) '->list) '(4.0 2.5 2.0) "tensor / tensor")
  (assert-equal ((/ (tensor '(2.0 4.0))) '->list) '(0.5 0.25) "unary / reciprocal")
  (assert-equal ((/ 12.0 a) '->list) '(12.0 6.0 4.0) "scalar / tensor")

  ;; Exact PyTorch dtype promotion rules
  (assert-equal ((+ ai 2) 'dtype) 'int64 "int64 + int stays int64")
  (assert-equal ((+ ai 2.5) 'dtype) 'float32 "int64 + float promotes to float32")
  (assert-equal ((+ ai 2.5) '->list) '(3.5 4.5 5.5) "int64 + float preserves fractional part")
  (assert-equal ((+ a 2.5) 'dtype) 'float32 "float32 + float stays float32")
  (assert-equal ((/ bi ai) 'dtype) 'float32 "int64 / int64 true division promotes to float32")
  (assert-equal ((/ bi ai) '->list) '(4.0 2.5 2.0) "int64 / int64 values")

  ;; Broadcasting
  (let ((col (tensor '((1.0) (10.0))))
        (row (tensor '((1.0 2.0 3.0)))))
    (assert-equal ((+ col row) '->list) '((2.0 3.0 4.0) (11.0 12.0 13.0)) "broadcast +")
    (assert-equal ((* col row) '->list) '((1.0 2.0 3.0) (10.0 20.0 30.0)) "broadcast *"))

  ;; Matrix multiplication (@)
  (let ((m1 (tensor '((1.0 2.0) (3.0 4.0))))
        (m2 (tensor '((5.0 6.0) (7.0 8.0))))
        (m3 (tensor '((1.0 0.0) (0.0 1.0)))))
    (assert-equal ((@ m1 m2) '->list) '((19.0 22.0) (43.0 50.0)) "@ matmul")
    (assert-equal ((@ m1 m2 m3) '->list) '((19.0 22.0) (43.0 50.0)) "chained @ matmul"))

  ;; Floor div (//), truncated div (quotient), Python modulo (% / modulo), C fmod (remainder), power (** / expt)
  (let ((neg (tensor '(-7 -5 5 7) 'dtype 'int64)))
    (assert-equal ((// neg 3) '->list) '(-3 -2 1 2) "PyTorch // floor division")
    (assert-equal ((quotient neg 3) '->list) '(-2 -1 1 2) "Scheme quotient trunc division")
    (assert-equal ((% neg 3) '->list) '(2 1 2 1) "PyTorch % modulo")
    (assert-equal ((modulo neg 3) '->list) '(2 1 2 1) "Scheme modulo on tensor")
    (assert-equal ((remainder neg 3) '->list) '(-1 -2 2 1) "Scheme remainder (fmod) on tensor"))
  (assert-equal ((// 7 (tensor '(2 3) 'dtype 'int64)) '->list) '(3 2) "scalar // tensor")
  (assert-equal ((% 10 (tensor '(3 4) 'dtype 'int64)) '->list) '(1 2) "scalar % tensor")
  (assert-equal ((** a 2) '->list) '(1.0 4.0 9.0) "tensor ** scalar")
  (assert-equal ((expt 2.0 a) '->list) '(2.0 4.0 8.0) "scalar expt tensor")
  (assert-equal ((** a (tensor '(2.0 3.0 1.0))) '->list) '(1.0 8.0 3.0) "tensor ** tensor")

  ;; abs, min, max
  (let ((v (tensor '(-3.0 0.0 2.0 -1.0))))
    (assert-equal ((abs v) '->list) '(3.0 0.0 2.0 1.0) "abs tensor")
    (assert-near ((min v) 'item) -3.0 1e-6 "unary min tensor")
    (assert-near ((max v) 'item) 2.0 1e-6 "unary max tensor")
    (assert-equal ((max v 0.0) '->list) '(0.0 0.0 2.0 0.0) "max tensor scalar (ReLU)")
    (assert-equal ((min 0.0 v) '->list) '(-3.0 0.0 0.0 -1.0) "min scalar tensor")
    (assert-equal ((min a b (tensor '(2.0 2.0 2.0))) '->list) '(1.0 2.0 2.0) "variadic min tensor"))

  ;; Unary & 2-arg math functions
  (assert (tensor-allclose? (sqrt (tensor '(4.0 9.0 16.0))) (tensor '(2.0 3.0 4.0))) "sqrt tensor")
  (assert (tensor-allclose? (log (exp a)) a) "log/exp tensor")
  (assert (tensor-allclose? (+ (** (sin a) 2) (** (cos a) 2)) (tensor '(1.0 1.0 1.0))) "sin^2+cos^2=1")
  (assert (tensor-allclose? (atan (tan (tensor '(0.2 0.5)))) (tensor '(0.2 0.5)) 1e-5 1e-5) "atan/tan tensor")
  (assert (tensor-allclose? (asin (sin (tensor '(0.2 0.5)))) (tensor '(0.2 0.5)) 1e-5 1e-5) "asin/sin tensor")
  (assert (tensor-allclose? (acos (cos (tensor '(0.2 0.5)))) (tensor '(0.2 0.5)) 1e-5 1e-5) "acos/cos tensor")
  (assert (tensor-allclose? (tanh (tensor '(0.0))) (tensor '(0.0))) "tanh tensor")
  (assert (tensor-allclose? (- (** (cosh a) 2) (** (sinh a) 2)) (tensor '(1.0 1.0 1.0)) 1e-4 1e-4) "cosh^2-sinh^2=1")
  (assert (tensor-allclose? (atan (tensor '(1.0 0.0)) (tensor '(0.0 1.0))) (tensor '(1.5707964 0.0)) 1e-4 1e-4) "atan2 tensor")
  (let ((f (tensor '(-1.7 -1.2 1.2 1.7))))
    (assert-equal ((floor f) '->list) '(-2.0 -2.0 1.0 1.0) "floor tensor")
    (assert-equal ((ceiling f) '->list) '(-1.0 -1.0 2.0 2.0) "ceiling tensor")
    (assert-equal ((round f) '->list) '(-2.0 -1.0 1.0 2.0) "round tensor")
    (assert-equal ((trunc f) '->list) '(-1.0 -1.0 1.0 1.0) "trunc tensor"))

  ;; Comparisons (=, !=, <, <=, >, >=) including scalar-left & chained comparisons
  (let ((t (tensor '(1 2 3 4 5) 'dtype 'int64)))
    (assert-equal ((= t 3) '->list) '(#f #f #t #f #f) "tensor = scalar")
    (assert-equal ((!= t 3) '->list) '(#t #t #f #t #t) "tensor != scalar")
    (assert-equal ((< t 3) '->list) '(#t #t #f #f #f) "tensor < scalar")
    (assert-equal ((<= t 3) '->list) '(#t #t #t #f #f) "tensor <= scalar")
    (assert-equal ((> t 3) '->list) '(#f #f #f #t #t) "tensor > scalar")
    (assert-equal ((>= t 3) '->list) '(#f #f #t #t #t) "tensor >= scalar")
    (assert-equal ((< 2 t) '->list) '(#f #f #t #t #t) "scalar < tensor")
    (assert-equal ((>= 3 t) '->list) '(#t #t #t #f #f) "scalar >= tensor")
    (assert-equal ((< 1 t 5) '->list) '(#f #t #t #t #f) "chained scalar < tensor < scalar")
    (assert-equal ((< 5 1 t) '->list) '(#f #f #f #f #f) "chained false scalar prefix with tensor")
    ;; Bitwise & boolean mask operators + PyTorch bracket masking
    (assert-equal ((t [(& (> t 1) (< t 5))]) '->list) '(2 3 4) "masking with & and comparisons")
    (assert-equal ((t [(| (= t 1) (= t 5))]) '->list) '(1 5) "masking with | and =")
    (assert-equal ((t [(~ (= t 3))]) '->list) '(1 2 4 5) "masking with ~")
    (assert-equal ((^ (tensor '(#t #t #f #f)) (tensor '(#t #f #t #f))) '->list)
                  '(#f #t #t #f) "bool tensor ^ xor")
    (assert-equal ((& (tensor '(6 5) 'dtype 'int64) 3) '->list) '(2 1) "int tensor & scalar")
    (assert-equal ((<< (tensor '(1 2 3) 'dtype 'int64) 2) '->list) '(4 8 12) "int tensor <<")
    (assert-equal ((>> (tensor '(8 16 32) 'dtype 'int64) 2) '->list) '(2 4 8) "int tensor >>"))

  ;; Autograd through overloaded operators
  (let* ((x (tensor '(1.0 2.0 3.0) 'requires-grad #t))
         (y (tensor-sum (+ (* 2.0 (** x 2)) (* 3.0 x) 1.0))))
    (y 'backward!)
    (assert (tensor-allclose? (x 'grad) (tensor '(7.0 11.0 15.0))) "autograd through + * **"))

  ;; Bytecode-VM compiled closure exercising VM fast-path fallback opcodes
  ;; (ADD2, SUB2, MUL2, DIV2, NEG1, ADD_IMM, SUB_IMM, ADD_LOCAL_IMM, SUB_LOCAL_IMM,
  ;;  ADD_LOCAL_LOCAL, LT_LOCAL_IMM, EQ_LOCAL_IMM, LT2, LE2, GT2, GE2, NUM_EQ2)
  (let ((vm-poly (lambda (x y)
                   (let ((s (+ x y)))
                     (+ (- (* (- s) 2) 1) (+ x 3) (- y 1) (/ x 2)))))
        (vm-cmps (lambda (x)
                   (list (< x 3) (= x 2) (<= x 2) (> x 1) (>= x 3)))))
    (assert-equal ((vm-poly (tensor '(2.0 4.0)) (tensor '(1.0 2.0))) '->list)
                  '(-1.0 -3.0)
                  "VM fast-path fallback arithmetic on tensors")
    (let ((res (vm-cmps (tensor '(1 2 3) 'dtype 'int64))))
      (assert-equal ((list-ref res 0) '->list) '(#t #t #f) "VM LT_LOCAL_IMM tensor")
      (assert-equal ((list-ref res 1) '->list) '(#f #t #f) "VM EQ_LOCAL_IMM tensor")
      (assert-equal ((list-ref res 2) '->list) '(#t #t #f) "VM LE2 tensor")
      (assert-equal ((list-ref res 3) '->list) '(#f #t #t) "VM GT2 tensor")
      (assert-equal ((list-ref res 4) '->list) '(#f #f #t) "VM GE2 tensor")))

  ;; Scalar behavior for newly added operators
  (assert-equal (// -7 3) -3 "scalar // floor division")
  (assert-equal (% -7 3) 2 "scalar % Python modulo")
  (assert-equal (** 2 10) 1024 "scalar ** power")
  (assert-equal (!= 1 2 3) #t "scalar != true")
  (assert-equal (!= 1 2 2) #f "scalar != false")
  (assert-equal (& 6 3) 2 "scalar & int")
  (assert-equal (| 4 1) 5 "scalar | int")
  (assert-equal (^ 6 3) 5 "scalar ^ int")
  (assert-equal (~ 0) -1 "scalar ~ int")
  (assert-equal (~ #t) #f "scalar ~ bool")
  (assert-equal (<< 1 4) 16 "scalar <<")
  (assert-equal (>> 16 2) 4 "scalar >>")
  (assert-near (tanh 0.0) 0.0 1e-9 "scalar tanh")
  (assert-equal (trunc -3.9) -3 "scalar trunc"))

;; 14. Custom PyTorch autograd-function (Scheme closures, multi-input, multi-output, ctx save)
(let ((custom-mul-scale
       (autograd-function
         (lambda (ctx x y alpha)
           (autograd-save! ctx x y)
           (dict-set! ctx 'alpha alpha)
           (* alpha x y))
         (lambda (ctx go)
           (let* ((sv (autograd-saved ctx))
                  (x (car sv))
                  (y (cadr sv))
                  (alpha (dict-ref ctx 'alpha)))
             (list (* go alpha y) (* go alpha x) #f)))))
      (split-sum-diff
       (autograd-function
         (lambda (ctx a b)
           (list (+ a b) (- a b)))
         (lambda (ctx gs gd)
           (list (+ gs gd) (- gs gd))))))
  (let* ((x (tensor '(2.0 3.0) 'requires-grad #t))
         (y (tensor '(5.0 7.0) 'requires-grad #t))
         (z (custom-mul-scale x y 3.0)))
    (assert (tensor-allclose? z (tensor '(30.0 63.0))) "autograd-function multi-input forward")
    ((tensor-sum z) 'backward!)
    (assert (tensor-allclose? (x 'grad) (tensor '(15.0 21.0))) "autograd-function grad x")
    (assert (tensor-allclose? (y 'grad) (tensor '(6.0 9.0))) "autograd-function grad y"))
  (let* ((a (tensor '(4.0 5.0) 'requires-grad #t))
         (b (tensor '(1.0 2.0) 'requires-grad #t))
         (outs (split-sum-diff a b))
         (s (car outs))
         (d (cadr outs))
         (loss (tensor-sum (+ (* 2.0 s) (* 3.0 d)))))
    ;; loss = sum(2(a+b) + 3(a-b)) = sum(5a - b) => dL/da = 5, dL/db = -1
    (loss 'backward!)
    (assert (tensor-allclose? (a 'grad) (tensor '(5.0 5.0))) "autograd-function multi-output grad a")
    (assert (tensor-allclose? (b 'grad) (tensor '(-1.0 -1.0))) "autograd-function multi-output grad b")))

(println "PASS: test_tensor.scm")
