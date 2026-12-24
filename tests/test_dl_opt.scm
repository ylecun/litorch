;; Automated test suite for lib/dl_opt.scm (Homoiconic DL Graph Optimizer & Auto-Kernel Fuser)

(import "nnlib")
(import "dl_opt")

(define *p* 0)
(define *f* 0)
(define (chk name c)
  (if c (setq *p* (+ *p* 1))
        (begin (setq *f* (+ *f* 1)) (println "  FAIL:" name))))

(println "=== Running test_dl_opt.scm ===")
(torch-manual-seed! 42)

;; 1. Algebraic & Numerical Stability Rewrites
(chk "rewrite log(sum(exp(x))) -> tensor-logsumexp"
     (equal? (dl-rewrite '(log (tensor-sum (exp x) -1)))
             '(tensor-logsumexp x -1)))
(chk "rewrite log(softmax(x)) -> nn-log-softmax"
     (equal? (dl-rewrite '(log (nn-softmax x 1)))
             '(nn-log-softmax x 1)))
(chk "rewrite log(1 + exp(x)) -> nn-softplus"
     (equal? (dl-rewrite '(log (+ 1.0 (exp x))))
             '(nn-softplus x)))
(chk "rewrite x * sigmoid(x) -> nn-silu"
     (equal? (dl-rewrite '(* x (nn-sigmoid x)))
             '(nn-silu x)))
(chk "rewrite relu(relu(x)) -> relu(x)"
     (equal? (dl-rewrite '(nn-relu (nn-relu x)))
             '(nn-relu x)))
(chk "rewrite double transpose cancels"
     (eq? (dl-rewrite '((x 't) 't)) 'x))

;; 2. Optimal Matrix-Chain Parenthesization (DP)
;; A:[128, 64], B:[64, 4], C:[4, 64]
;; Left-to-right ((A@B)@C): 2*128*64*4 + 2*128*4*64 = 131,072 FLOPs
;; Right-to-left (A@(B@C)): 2*64*4*64  + 2*128*64*64 = 1,081,344 FLOPs (8.25x worse!)
(define sh (make-dict))
(dict-set! sh 'A '(128 64))
(dict-set! sh 'B '(64 4))
(dict-set! sh 'C '(4 64))
(define bad-chain '(tensor-matmul A (tensor-matmul B C)))
(define opt-chain (dl-opt-matmul bad-chain sh))
(define fl-before (dl-matmul-flops bad-chain sh))
(define fl-after  (dl-matmul-flops opt-chain sh))
(chk "matmul DP re-associated A@(B@C) -> (A@B)@C"
     (equal? opt-chain '(tensor-matmul (tensor-matmul A B) C)))
(chk "matmul DP cut FLOPs by > 8x" (> (/ (* 1.0 fl-before) fl-after) 8.0))

;; Verify numerical equivalence of re-associated matmul
(define mA (tensor-randn '(128 64)))
(define mB (tensor-randn '(64 4)))
(define mC (tensor-randn '(4 64)))
(define y-bad (tensor-matmul mA (tensor-matmul mB mC)))
(define y-opt (tensor-matmul (tensor-matmul mA mB) mC))
(chk "re-associated matmul matches numerically (< 1e-4)"
     (< (((tensor-abs (- y-bad y-opt)) 'max) 'item) 1e-4))

;; 3. Common Subexpression Elimination (CSE)
(define cse-out (dl-cse '(+ (nn-relu (tensor-matmul A B)) (* 2.0 (nn-relu (tensor-matmul A B))))))
(chk "CSE hoisted repeated (nn-relu (tensor-matmul A B)) into let*"
     (and (pair? cse-out) (eq? (car cse-out) 'let*)))

;; 4. Automatic Elementwise Subgraph Fusion -> Fused C++17 PyTorch Autograd Kernel!
(define-optimized (fused-gate x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 y)))

(define gx (tensor '(0.4 -0.8 1.2 0.1) 'requires-grad #t))
(define gy (tensor '(-0.3 0.6 -0.2 0.9) 'requires-grad #t))
(define gout (fused-gate gx gy))
((tensor-sum (* gout gout)) 'backward!)

;; Compare against unfused PyTorch forward + backward!
(define rx (tensor '(0.4 -0.8 1.2 0.1) 'requires-grad #t))
(define ry (tensor '(-0.3 0.6 -0.2 0.9) 'requires-grad #t))
(define rout (+ (* (nn-sigmoid (+ rx ry)) (tanh rx)) (* 0.5 ry)))
((tensor-sum (* rout rout)) 'backward!)

(chk "define-optimized fused C++17 forward matches PyTorch (< 1e-5)"
     (< (((tensor-abs (- gout rout)) 'max) 'item) 1e-5))
(chk "define-optimized fused C++17 backward dL/dx matches PyTorch (< 1e-5)"
     (< (((tensor-abs (- (gx 'grad) (rx 'grad))) 'max) 'item) 1e-5))
(chk "define-optimized fused C++17 backward dL/dy matches PyTorch (< 1e-5)"
     (< (((tensor-abs (- (gy 'grad) (ry 'grad))) 'max) 'item) 1e-5))

;; 5. Conv2d + BatchNorm2d Inference Folding (`optimize-sequential`)
(define raw-cnn (Sequential
                  (Conv2d 3 8 3 1 1)
                  (BatchNorm2d 8)
                  (ReLU)
                  (Dropout 0.5)
                  (Identity)
                  (Conv2d 8 4 3 1 1)
                  (BatchNorm2d 4)))
;; Populate running stats with a few training passes, then switch to eval!
(raw-cnn 'train!)
(for* (_i 0 4) (raw-cnn (tensor-randn '(4 3 12 12))))
(raw-cnn 'eval!)

(define opt-cnn (optimize-sequential raw-cnn))
(opt-cnn 'eval!)
(chk "optimize-sequential shrank 7 layers -> 3 fused layers (Conv, ReLU, Conv)"
     (= (length (field opt-cnn 'layers)) 3))

(define img-in (tensor-randn '(2 3 12 12)))
(define y-raw (no-grad (raw-cnn img-in)))
(define y-fcnn (no-grad (opt-cnn img-in)))
(chk "Conv2d+BatchNorm2d folded output matches original to < 1e-4"
     (< (((tensor-abs (- y-raw y-fcnn)) 'max) 'item) 1e-4))

;; 6. Triton GPU Backend Integration in `dl_opt` (`'backend 'triton` & `dl-gpu-source 'triton`)
(when (try (begin (import-module "triton") #t) (catch _ #f))
  (let ((tr-srcs (dl-gpu-source '(+ (* (nn-silu x) y) (nn-gelu x)) 'triton)))
    (chk "dl-gpu-source 'triton emits forward+backward @triton.jit kernels"
         (and (pair? tr-srcs)
              (string? (cdar tr-srcs))
              (> (string-length (cdar tr-srcs)) 100))))
  (let* ((opt-tr (dl-optimize '(+ (* (nn-silu x) y) (nn-gelu x)) 'backend 'triton)))
    (chk "dl-optimize 'backend 'triton selects triton fusion backend"
         (and (eq? (dict-ref opt-tr 'fusion-backend) 'triton)
              (= (length (dict-ref opt-tr 'kernels)) 1))))
  (define-optimized (dl-triton-block x y)
    (+ (* (nn-silu x) y) (nn-gelu x))
    'backend 'triton)
  (let* ((dev (let ((tm (import-module "triton")))
                (if ((module-ref tm 'triton-available?)) ((module-ref tm 'triton-backend)) 'cpu)))
         (tx  (tensor-randn '(256) 'dtype 'float32 'device dev 'requires-grad #t))
         (ty  (tensor-randn '(256) 'dtype 'float32 'device dev 'requires-grad #t))
         (tw  (tensor-randn '(256) 'dtype 'float32 'device dev))
         (out (dl-triton-block tx ty))
         (rx  (tensor-detach tx))
         (ry  (tensor-detach ty)))
    ((tensor-sum (* out tw)) 'backward!)
    (tensor-requires-grad! rx #t)
    (tensor-requires-grad! ry #t)
    (let ((ref (+ (* (nn-silu rx) ry) (nn-gelu rx))))
      ((tensor-sum (* ref tw)) 'backward!)
      (chk "define-optimized 'backend 'triton forward matches PyTorch (< 1e-5)"
           (< (((tensor-abs (- out ref)) 'max) 'item) 1e-5))
      (chk "define-optimized 'backend 'triton backward d/dx matches PyTorch (< 1e-4)"
           (< (((tensor-abs (- (tx 'grad) (rx 'grad))) 'max) 'item) 1e-4))
      (chk "define-optimized 'backend 'triton backward d/dy matches PyTorch (< 1e-4)"
           (< (((tensor-abs (- (ty 'grad) (ry 'grad))) 'max) 'item) 1e-4)))))

(println (format "  MatMul DP FLOPs: ~a -> ~a (~ax speedup)"
                 fl-before fl-after (/ (round (* (/ (* 1.0 fl-before) fl-after) 10)) 10.0)))
(println (format "test_dl_opt.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_dl_opt.scm failed"))
