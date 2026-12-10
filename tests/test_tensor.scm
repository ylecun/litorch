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

(println "PASS: test_tensor.scm")
