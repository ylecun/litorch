;; Automated test suite for optional OpenVINO C++ extension (CPU / GPU / NPU)

(load "lib/openvino.scm")

(println "=== Running test_openvino.scm ===")
(assert (openvino-available?) "OpenVINO extension should be loaded")
(ov-info)

(define devs (ov-devices))
(assert (and (pair? devs) (ov-device-available? "CPU"))
        "OpenVINO should expose at least CPU device")

;; Build a small LeNet-like conv+pool+relu+flatten+linear network in PyTorch
;; and mirror it identically into OpenVINO to verify exact numerical equivalence!
(torch-manual-seed! 7)
(define w1 (tensor-randn '(6 1 5 5)))
(define b1 (tensor-randn '(6)))
(define w2 (tensor-randn '(10 1176))) ; 6 * 14 * 14 = 1176
(define b2 (tensor-randn '(10)))
(define x  (tensor-randn '(4 1 28 28)))

;; Reference PyTorch forward pass
(define pt-out
  (no-grad
    (let* ((h1 (nn-max-pool2d (nn-relu (nn-conv2d x w1 b1 1 2)) 2 2))
           (fl (h1 'flatten 1)))
      (nn-linear fl w2 b2))))

;; Build matching OpenVINO graph directly from PyTorch weights (static batch=4 for NPU compatibility!)
(define ov-in  (ov-param '(4 1 28 28) 'float32 "input"))
(define ov-h1  (ov-max-pool2d (ov-relu (ov-conv2d ov-in w1 b1 1 2)) 2 2))
(define ov-fl  (ov-flatten ov-h1 1))
(define ov-out (ov-linear ov-fl w2 b2))
(define ov-mod (ov-build-model ov-in ov-out "test_conv_net"))

;; Test on EVERY available OpenVINO device (CPU, and GPU/NPU if hardware drivers are present!)
(for-each
  (lambda (dev)
    (println (format "  Testing OpenVINO inference on ~a (~a)..." dev (ov-device-name dev)))
    (let* ((cm  (OVModel ov-mod dev))
           (res (cm x))
           (err (((res 'sub pt-out) 'abs) 'max)))
      (println (format "    -> output shape=~a  max|ov - torch| = ~a"
                       (res 'shape) (err 'item)))
      ;; NPU / GPU default to FP16 internally, so check relative error against output magnitude
      (let* ((scale (max 1.0 (((pt-out 'abs) 'max) 'item)))
             (rel-err (/ (err 'item) scale))
             (tol (if (equal? dev "CPU") 1e-4 1e-2)))
        (assert (< rel-err tol)
                (format "OpenVINO ~a relative error ~a should be < ~a" dev rel-err tol)))))
  devs)

;; Test saving & reloading OpenVINO IR (.xml / .bin)
(define xml-path "/tmp/litorch_test_ov_model.xml")
(ov-save-model ov-mod xml-path)
(assert (file-exists? xml-path) "ov-save-model should create .xml IR file")
(define cm-reloaded (OVModel xml-path "CPU"))
(define res2 (cm-reloaded x))
(assert (< ((((res2 'sub pt-out) 'abs) 'max) 'item) 1e-3)
        "Reloaded OpenVINO IR model should match PyTorch output")
(shell-exec "rm -f /tmp/litorch_test_ov_model.xml /tmp/litorch_test_ov_model.bin")

;; Test 1-line `ov-export-module` on Sequential CNN+BatchNorm, Residual/ResBlock2d, SwiGLUMLP, LeNet5, and custom ov-forward!
(import "nnlib")

;; 1. Sequential CNN with Conv2d + BatchNorm2d + ReLU + MaxPool2d + AdaptiveAvgPool2d + Flatten + Linear
(let* ((net (Sequential
              (Conv2d 3 8 3 1 1 'bias #f)
              (BatchNorm2d 8)
              (ReLU)
              (MaxPool2d 2 2)
              (Conv2d 8 12 3 1 1 'bias #t)
              (BatchNorm2d 12)
              (GELU)
              (AdaptiveAvgPool2d '(1 1))
              (Flatten 1)
              (Linear 12 5)))
       (inp (tensor-randn '(2 3 16 16))))
  ;; Populate non-trivial running stats via one train pass, then switch to eval!
  (net 'train!)
  (net inp)
  (net 'eval!)
  (let* ((pt-y (no-grad (net inp)))
         (ov-net (ov-export-module net inp 'device "CPU"))
         (ov-y (ov-net inp))
         (diff ((((ov-y 'sub pt-y) 'abs) 'max) 'item)))
    (println (format "  ov-export-module Sequential(Conv+BN+GELU+GAP+Linear): max|ov - torch| = ~a" diff))
    (assert (< diff 1e-4) (format "Sequential CNN+BN ov-export-module diff ~a >= 1e-4" diff))))

;; 2. ResBlock2d (Conv+BN+ReLU+Conv+BN + projection shortcut)
(let* ((blk (ResBlock2d 4 8 2))
       (inp (tensor-randn '(2 4 12 12))))
  (blk 'train!) (blk inp) (blk 'eval!)
  (let* ((pt-y (no-grad (blk inp)))
         (ov-blk (ov-export-module blk '(2 4 12 12) 'device "CPU"))
         (ov-y (ov-blk inp))
         (diff ((((ov-y 'sub pt-y) 'abs) 'max) 'item)))
    (println (format "  ov-export-module ResBlock2d (stride=2 projection): max|ov - torch| = ~a" diff))
    (assert (< diff 1e-4) (format "ResBlock2d ov-export-module diff ~a >= 1e-4" diff))))

;; 3. SwiGLUMLP (SiLU gating + mul + Linear)
(let* ((mlp (SwiGLUMLP 16 'hidden-dim 32))
       (inp (tensor-randn '(3 16))))
  (mlp 'eval!)
  (let* ((pt-y (no-grad (mlp inp)))
         (ov-mlp (ov-export-module mlp inp 'device "CPU"))
         (ov-y (ov-mlp inp))
         (diff ((((ov-y 'sub pt-y) 'abs) 'max) 'item)))
    (println (format "  ov-export-module SwiGLUMLP: max|ov - torch| = ~a" diff))
    (assert (< diff 1e-4) (format "SwiGLUMLP ov-export-module diff ~a >= 1e-4" diff))))

;; 4. LeNet5 via 1-line ov-export-module (delegates cleanly to export-openvino)
(let* ((ln (LeNet5))
       (inp (tensor-randn '(2 1 28 28))))
  (ln 'eval!)
  (let* ((pt-y (no-grad (ln inp)))
         (ov-ln (ov-export-module ln inp 'device "CPU"))
         (ov-y (ov-ln inp))
         (diff ((((ov-y 'sub pt-y) 'abs) 'max) 'item)))
    (println (format "  ov-export-module LeNet5: max|ov - torch| = ~a" diff))
    (assert (< diff 1e-4) (format "LeNet5 ov-export-module diff ~a >= 1e-4" diff))))

;; 5. Custom Module with `(ov-forward node)` hook + IR save option
(define-class CustomScaleNet (Module)
  (fields fc)
  (constructor () (setq fc (Linear 6 4)))
  (method (forward x) (nn-sigmoid (fc x)))
  (method (ov-forward node)
    (ov-sigmoid (ov-linear node (field fc 'weight) (field fc 'bias)))))

(let* ((cm (CustomScaleNet))
       (inp (tensor-randn '(2 6)))
       (pt-y (no-grad (cm inp)))
       (save-xml "/tmp/litorch_test_ov_export_mod.xml")
       (ov-cm (ov-export-module cm inp 'device "CPU" 'save save-xml))
       (ov-y (ov-cm inp))
       (diff ((((ov-y 'sub pt-y) 'abs) 'max) 'item)))
  (assert (file-exists? save-xml) "ov-export-module 'save should write .xml IR")
  (assert (< diff 1e-4) (format "CustomScaleNet ov-export-module diff ~a >= 1e-4" diff))
  (shell-exec "rm -f /tmp/litorch_test_ov_export_mod.xml /tmp/litorch_test_ov_export_mod.bin"))

(println "PASS: test_openvino.scm")
