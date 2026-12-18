;; Automated test suite for lib/shape_verify.scm (Z3 Symbolic Shape Verifier & Solver)

(import "nnlib")
(import "shape_verify")

(define *p* 0)
(define *f* 0)
(define (chk name c)
  (if c (setq *p* (+ *p* 1))
        (begin (setq *f* (+ *f* 1)) (println "  FAIL:" name))))

(println "=== Running test_shape_verify.scm ===")

;; 1. Prove valid CNN for ALL batch sizes B and ALL images H, W >= 16!
(define good-cnn
  (Sequential
    (Conv2d 3 16 3 1 1)
    (BatchNorm2d 16)
    (ReLU)
    (MaxPool2d 2 2)
    (Conv2d 16 32 3 1 1)
    (ReLU)
    (AdaptiveAvgPool2d '(1 1))
    (Flatten)
    (Linear 32 10)))

(define r1 (verify-model-shapes good-cnn '(B 3 H W) '((>= H 4) (>= W 4))))
(chk "good CNN universally verified for all B>0, H>=4, W>=4"
     (eq? (dict-ref r1 'status) 'verified))
(chk "good CNN symbolic output shape is (B 10)"
     (equal? (dict-ref r1 'output-shape) '(B 10)))

;; 2. Catch subtle bug when H, W can be tiny (H=1 fails MaxPool2d 2x2!) -> Z3 finds counterexample!
(define r2 (verify-model-shapes good-cnn '(B 3 H W)))
(chk "CNN without H>=2 assumption caught by Z3"
     (eq? (dict-ref r2 'status) 'error))
(chk "Z3 pinpoints failing layer MaxPool2d (index 3)"
     (and (= (dict-ref r2 'layer-index) 3)
          (eq? (dict-ref r2 'layer-type) 'MaxPool2d)))
(define ce2 (dict-ref r2 'counterexample))
(chk "Z3 synthesized concrete counterexample H=1"
     (= (dict-ref ce2 'H) 1))

;; 3. Catch channel mismatch in Sequential Conv -> BatchNorm
(define bad-bn-cnn
  (Sequential
    (Conv2d 3 16 3 1 1)
    (BatchNorm2d 32)   ;; BUG: 32 != 16!
    (ReLU)))
(define r3 (verify-model-shapes bad-bn-cnn '(B 3 H W)))
(chk "catches Conv2d(16) -> BatchNorm2d(32) channel mismatch"
     (and (eq? (dict-ref r3 'status) 'error)
          (eq? (dict-ref r3 'layer-type) 'BatchNorm2d)))

;; 4. Residual skip-connection shape verification (valid + buggy!)
(define good-res (Residual (Sequential (Conv2d 16 16 3 1 1) (ReLU))))
(define r4 (verify-model-shapes good-res '(B 16 H W) '((>= H 3) (>= W 3))))
(chk "Residual with same padding universally verified"
     (eq? (dict-ref r4 'status) 'verified))

(define bad-res (Residual (Sequential (Conv2d 16 16 3 1 0) (ReLU)))) ;; no padding shrinks H,W by 2!
(define r5 (verify-model-shapes bad-res '(B 16 H W) '((>= H 8) (>= W 8))))
(chk "Residual without padding caught as skip mismatch"
     (and (eq? (dict-ref r5 'status) 'error)
          (eq? (dict-ref r5 'layer-type) 'Residual)))

;; 5. BACKWARDS SHAPE SYNTHESIS (`solve-valid-input-shape`):
;;    Given a fixed LeNet-style CNN with Flatten -> Linear(256, 10),
;;    ask Z3: "What square input image size (H = W) makes this network valid?"
;;    Conv(3->8, k=3, p=0) -> MaxPool(2) -> Conv(8->16, k=3, p=0) -> MaxPool(2) -> Flatten -> Linear(256, 10)
;;    256 = 16 * 4 * 4  =>  after pool2: 4x4 => before pool2: 8x8 => before conv2: 10x10
;;                      => before pool1: 20x20 => before conv1: 22x22!
(define lenet
  (Sequential
    (Conv2d 3 8 3 1 0)
    (ReLU)
    (MaxPool2d 2 2)
    (Conv2d 8 16 3 1 0)
    (ReLU)
    (MaxPool2d 2 2)
    (Flatten)
    (Linear 256 10)))

(define solved (solve-valid-input-shape lenet '(B 3 H W) '((= B 4) (= H W) (<= H 64))))
(chk "Z3 solved valid square input shape backwards through Conv+Pool+Flatten+Linear"
     (eq? (dict-ref solved 'status) 'sat))
(define solved-in (dict-ref solved 'input-shape))
(println "  Z3 synthesized valid input shape for LeNet:" solved-in "-> output:" (dict-ref solved 'output-shape))
;; Verify the Z3-synthesized input shape ACTUALLY executes in PyTorch with zero errors!
(define real-out (lenet (tensor-randn solved-in)))
(chk "Z3-synthesized input shape runs in PyTorch and produces exact output shape [4, 10]"
     (equal? (real-out 'shape) '(4 10)))

;; 6. AST-Level Symbolic Shape Verification (`verify-expr-shapes`)
;; Attention score + value projection: (softmax ((Q @ K^T) / scale)) @ V
(define attn-env '((Q . (B H T D)) (K . (B H S D)) (V . (B H S Dv))))
(define r-attn
  (verify-expr-shapes
    '(tensor-matmul (nn-softmax (tensor-matmul Q (tensor-transpose K -2 -1)) -1) V)
    attn-env))
(chk "Transformer attention AST verified symbolically for all (B, H, T, S, D, Dv)"
     (eq? (dict-ref r-attn 'status) 'verified))
(chk "Attention symbolic output shape is (B H T Dv)"
     (equal? (dict-ref r-attn 'output-shape) '(B H T Dv)))

;; Buggy attention: forgot to transpose K! Q:[B,H,T,D] @ K:[B,H,S,D] fails when D != S!
(define r-bad-attn
  (verify-expr-shapes '(tensor-matmul Q K) attn-env))
(chk "Buggy un-transposed Q @ K caught by Z3"
     (eq? (dict-ref r-bad-attn 'status) 'error))
(define ce-attn (dict-ref r-bad-attn 'counterexample))
(chk "Z3 counterexample has D != S"
     (not (= (dict-ref ce-attn 'D) (dict-ref ce-attn 'S))))

;; Broadcasting + tensor-cat AST verification
(define bc-env '((X . (B M D)) (bias . (1 1 D)) (Y . (B M D2))))
(define r-cat
  (verify-expr-shapes '(tensor-cat (list (+ X bias) Y) -1) bc-env))
(chk "Broadcast + tensor-cat AST verified"
     (and (eq? (dict-ref r-cat 'status) 'verified)
          (equal? (dict-ref r-cat 'output-shape) '(B M (+ D D2)))))

(println (format "test_shape_verify.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_shape_verify.scm failed"))
