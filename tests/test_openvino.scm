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

(println "PASS: test_openvino.scm")
