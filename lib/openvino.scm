;; LiTorch Optional OpenVINO Inference Library (CPU / Intel Arc GPU / Intel NPU)
;;
;; Gracefully loads build/liblitorch_ov.so if built (`make openvino`).
;; On systems without OpenVINO installed, loading this file succeeds cleanly
;; and sets `*openvino-available*` to `#f`.

(define *openvino-available* #f
  "True (#t) if the optional OpenVINO C++ extension (build/liblitorch_ov.so) is loaded.")

(try
  (begin
    (try ov-version
         (catch _
           (let ((so (resolve-load-path "build/liblitorch_ov.so")))
             (when so (ffi-load-extension so)))))
    (ov-version)
    (set! *openvino-available* #t))
  (catch _
    (set! *openvino-available* #f)))

(define (openvino-available?)
  "Return #t if the optional OpenVINO runtime extension is loaded and ready."
  *openvino-available*)

(define (ov-best-device)
  "Return the highest-priority available OpenVINO inference device (\"NPU\" -> \"GPU\" -> \"CPU\"), or #f if unavailable."
  (if (not *openvino-available*)
      #f
      (cond ((ov-device-available? "NPU") "NPU")
            ((ov-device-available? "GPU") "GPU")
            ((ov-device-available? "CPU") "CPU")
            (else
             (let ((devs (ov-devices)))
               (if (null? devs) #f (car devs)))))))

(define (ov-info)
  "Print a summary of OpenVINO version and all detected accelerator devices (CPU/GPU/NPU)."
  (if (not *openvino-available*)
      (println "OpenVINO extension not built/loaded (run `make openvino` to enable).")
      (begin
        (println (format "OpenVINO version: ~a" (ov-version)))
        (for-each (lambda (dev)
                    (println (format "  ~a : ~a" dev (ov-device-name dev))))
                  (ov-devices)))))

(define-class OVModel ()
  "Callable OpenVINO compiled inference model wrapping `ov::CompiledModel` + `ov::InferRequest`.
Create with `(OVModel model-or-path [device] [config-dict])` or `(ov-export-module mod input-shape ...)`
and call directly as `(ov-model input-tensor)`."
  (fields compiled-handle device-name)
  (constructor (model-or-path . rest)
    "Compile an OpenVINO `ov::Model` handle or `.onnx`/`.xml` file path onto `device` (default: best available)."
    (unless *openvino-available*
      (error "OVModel: OpenVINO extension not loaded (run `make openvino`)."))
    (let* ((dev (if (>= (length rest) 1) (car rest) (ov-best-device)))
           (cfg (if (>= (length rest) 2) (cadr rest) #f)))
      (setq device-name dev
            compiled-handle (if cfg
                                (ov-compile-model model-or-path dev cfg)
                                (ov-compile-model model-or-path dev)))))
  (method (device)
    "Return the OpenVINO device string this model is compiled for (e.g. \"NPU\", \"GPU\", \"CPU\")."
    device-name)
  (method (infer input)
    "Run inference on a PyTorch Tensor (or list of Tensors) and return output Tensor(s)."
    (ov-infer compiled-handle input))
  (method (call input)
    "Callable shorthand: `(ov-model x)` invokes `(ov-model 'infer x)`."
    (ov-infer compiled-handle input)))

;; ============================================================================
;; 1-Line `Module -> OpenVINO` Graph Lowering & Compilation (`ov-export-module`)
;; ============================================================================

(define (%ov-parse-kw-opts opts defaults)
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs opts))
      (when (pair? xs)
        (when (null? (cdr xs))
          (error "ov-export-module: option missing value:" (car xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

(define (%ov-class-has-method? cls mname)
  (not (not (memq mname (class-methods cls)))))

(define (%ov-fold-batch-norm mod node is-2d?)
  "Lower eval-mode BatchNorm2d / BatchNorm1d into exact affine `scale * x + shift` OpenVINO nodes."
  (let* ((w     (((field mod 'weight) 'detach) 'to 'cpu))
         (b     (((field mod 'bias) 'detach) 'to 'cpu))
         (rm    (((field mod 'running-mean) 'detach) 'to 'cpu))
         (rv    (((field mod 'running-var) 'detach) 'to 'cpu))
         (eps   (field mod 'eps))
         (c     (field mod 'num-features))
         (inv   (tensor-rsqrt (tensor-add rv eps)))
         (scale (tensor-mul w inv))
         (shift (tensor-sub b (tensor-mul rm scale)))
         (sh    (if is-2d? (list 1 c 1 1) (list 1 c)))
         (s-nd  (ov-const (scale 'reshape sh)))
         (b-nd  (ov-const (shift 'reshape sh))))
    (ov-add (ov-mul node s-nd) b-nd)))

(define (%ov-lower-module mod node)
  "Recursively lower an `nnlib` `Module` instance into an OpenVINO graph node."
  (unless (instance? mod)
    (error "ov-export-module: expected an nnlib Module instance, got" mod))
  (let* ((cls   (class-of mod))
         (cname (symbol->string (class-name cls))))
    (cond
      ;; User-defined custom OpenVINO hook: `(method (ov-forward x-node) ...)`
      ((%ov-class-has-method? cls 'ov-forward)
       (mod 'ov-forward node))

      ;; Containers & control flow
      ((string=? cname "Sequential")
       (fold-left (lambda (cur layer) (%ov-lower-module layer cur))
                  node
                  (field mod 'layers)))
      ((string=? cname "Residual")
       (let* ((inner    (field mod 'inner))
              (shortcut (field mod 'shortcut))
              (skip     (if shortcut (%ov-lower-module shortcut node) node)))
         (ov-add skip (%ov-lower-module inner node))))
      ((or (string=? cname "Identity") (string=? cname "Dropout"))
       node)
      ((string=? cname "Flatten")
       (ov-flatten node (field mod 'start-dim)))

      ;; Core parametric layers
      ((string=? cname "Linear")
       (if (field mod 'use-bias)
           (ov-linear node (field mod 'weight) (field mod 'bias))
           (ov-linear node (field mod 'weight))))
      ((string=? cname "Conv2d")
       (let ((dil (field mod 'dilation))
             (grp (field mod 'groups)))
         (unless (and (or (equal? dil 1) (equal? dil '(1 1)))
                      (= grp 1))
           (error "ov-export-module: Conv2d with dilation!=1 or groups!=1 is not yet supported by direct OpenVINO lowering"))
         (ov-conv2d node
                    (field mod 'weight)
                    (if (field mod 'use-bias) (field mod 'bias) #f)
                    (field mod 'stride)
                    (field mod 'padding))))

      ;; Normalization (folded into exact eval-mode affine transform)
      ((string=? cname "BatchNorm2d")
       (%ov-fold-batch-norm mod node #t))
      ((string=? cname "BatchNorm1d")
       (%ov-fold-batch-norm mod node #f))

      ;; Activations
      ((string=? cname "ReLU")    (ov-relu node))
      ((string=? cname "GELU")    (ov-gelu node))
      ((string=? cname "Tanh")    (ov-tanh node))
      ((string=? cname "Sigmoid") (ov-sigmoid node))
      ((string=? cname "SiLU")    (ov-silu node))
      ((string=? cname "Softmax") (ov-softmax node (field mod 'dim)))

      ;; Pooling
      ((string=? cname "MaxPool2d")
       (ov-max-pool2d node (field mod 'kernel-size) (field mod 'stride) (field mod 'padding)))
      ((string=? cname "AvgPool2d")
       (ov-avg-pool2d node (field mod 'kernel-size) (field mod 'stride) (field mod 'padding)))
      ((string=? cname "AdaptiveAvgPool2d")
       (let ((os (field mod 'output-size)))
         (if (or (equal? os 1) (equal? os '(1 1)))
             (ov-global-avg-pool2d node)
             (error "ov-export-module: AdaptiveAvgPool2d currently supports output-size 1 / (1 1), got" os))))

      ;; Standard composite nnlib blocks & backbones
      ((string=? cname "MLP")
       (let* ((h1 (%ov-lower-module (field mod 'c-fc) node))
              (h2 (%ov-lower-module (field mod 'act) h1)))
         (%ov-lower-module (field mod 'c-proj) h2)))
      ((string=? cname "SwiGLUMLP")
       (if (has-field? mod 'w-gate-up)
           (let* ((wt     (field (field mod 'w-gate-up) 'weight))
                  (chunks (wt 'chunk 2 0))
                  (g      (ov-silu (ov-linear node ((car chunks) 'contiguous))))
                  (u      (ov-linear node ((cadr chunks) 'contiguous))))
             (%ov-lower-module (field mod 'w-down) (ov-mul g u)))
           (let* ((g  (ov-silu (%ov-lower-module (field mod 'w-gate) node)))
                  (u  (%ov-lower-module (field mod 'w-up) node)))
             (%ov-lower-module (field mod 'w-down) (ov-mul g u)))))
      ((string=? cname "ResBlock2d")
       (let* ((h1 (ov-relu (%ov-lower-module (field mod 'bn1)
                                             (%ov-lower-module (field mod 'conv1) node))))
              (h2 (%ov-lower-module (field mod 'bn2)
                                    (%ov-lower-module (field mod 'conv2) h1)))
              (s  (%ov-lower-module (field mod 'shortcut) node)))
         (ov-relu (ov-add h2 s))))
      ((or (string=? cname "ResNet") (string=? cname "ResNet18") (string=? cname "ResNet34"))
       (let* ((h (%ov-lower-module (field mod 'stem) node))
              (h (%ov-lower-module (field mod 'layer1) h))
              (h (%ov-lower-module (field mod 'layer2) h))
              (h (%ov-lower-module (field mod 'layer3) h))
              (h (%ov-lower-module (field mod 'layer4) h))
              (h (%ov-lower-module (field mod 'avgpool) h))
              (h (ov-flatten h 1)))
         (%ov-lower-module (field mod 'fc) h)))
      ((or (string=? cname "VGG") (string=? cname "VGG11") (string=? cname "VGG16"))
       (let* ((h (%ov-lower-module (field mod 'features) node))
              (h (%ov-lower-module (field mod 'avgpool) h))
              (h (ov-flatten h 1)))
         (%ov-lower-module (field mod 'classifier) h)))

      (else
       (error (format "ov-export-module: unsupported module class '~a' (add an `(ov-forward x-node)` or `(export-openvino ...)` method to support custom modules)"
                      cname))))))

(define (ov-model-from-module mod input-shape-or-tensor . rest)
  "Build an uncompiled OpenVINO `ov::Model` graph directly from a trained `nnlib` `Module`.
`input-shape-or-tensor` may be either a shape list (e.g. `'(1 1 28 28)`) or an example Tensor.
Optional positional args: `[dtype='float32] [name=\"litorch_module\"]`."
  (unless *openvino-available*
    (error "ov-model-from-module: OpenVINO extension not loaded (run `make openvino`)."))
  (let* ((shape (if (tensor? input-shape-or-tensor)
                    (input-shape-or-tensor 'shape)
                    input-shape-or-tensor))
         (dtype (if (>= (length rest) 1)
                    (car rest)
                    (if (tensor? input-shape-or-tensor) (input-shape-or-tensor 'dtype) 'float32)))
         (name  (if (>= (length rest) 2)
                    (cadr rest)
                    (if (instance? mod) (symbol->string (class-name (class-of mod))) "litorch_module"))))
    (if (and (instance? mod)
             (%ov-class-has-method? (class-of mod) 'export-openvino)
             (pair? shape))
        (mod 'export-openvino (car shape))
        (let* ((param (ov-param shape dtype "input"))
               (out   (%ov-lower-module mod param)))
          (ov-build-model param out name)))))

(define (ov-export-module mod input-shape-or-tensor . opts)
  "1-line export & compilation of a trained `nnlib` `Module` to OpenVINO (Intel NPU / Arc GPU / CPU).
Usage:
  (define ov-net (ov-export-module model '(1 1 28 28)))
  (define ov-net (ov-export-module model sample-x 'device \"GPU\" 'save \"model.xml\"))
  (define ov-ir  (ov-export-module model '(4 3 32 32) 'compile? #f))

Options:
  'device   : target OpenVINO device (default: `(ov-best-device)` -> NPU / GPU / CPU)
  'dtype    : input dtype symbol (default: inferred from example tensor or `'float32`)
  'name     : OpenVINO graph name string (default: module class name)
  'compile? : if `#t` (default), returns callable `OVModel`; if `#f`, returns raw `ov::Model`
  'save     : optional `.xml` path to save OpenVINO IR (`ov-save-model`)
  'fp16?    : compress saved weights to FP16 when `'save` is set (default: `#f`)
  'config   : optional OpenVINO compile properties dict passed to `ov-compile-model`

Supports `Sequential`, `Residual`, `Linear`, `Conv2d`, `BatchNorm2d`/`BatchNorm1d`,
`ReLU`/`GELU`/`Tanh`/`Sigmoid`/`SiLU`/`Softmax`, `MaxPool2d`/`AvgPool2d`/`AdaptiveAvgPool2d(1)`,
`Flatten`, `Dropout`, `Identity`, `MLP`, `SwiGLUMLP`, `ResBlock2d`, `ResNet`/`ResNet18`/`ResNet34`,
`VGG`/`VGG11`/`VGG16`, `LeNet5`, and any custom `Module` implementing `(ov-forward node)` or `(export-openvino batch-size)`."
  (unless *openvino-available*
    (error "ov-export-module: OpenVINO extension not loaded (run `make openvino`)."))
  (let* ((default-dt (if (tensor? input-shape-or-tensor) (input-shape-or-tensor 'dtype) 'float32))
         (default-nm (if (instance? mod) (symbol->string (class-name (class-of mod))) "litorch_module"))
         (cfg        (%ov-parse-kw-opts opts
                       (list (cons 'device   (ov-best-device))
                             (cons 'dtype    default-dt)
                             (cons 'name     default-nm)
                             (cons 'compile? #t)
                             (cons 'save     #f)
                             (cons 'fp16?    #f)
                             (cons 'config   #f))))
         (ov-mod     (ov-model-from-module mod input-shape-or-tensor
                                           (dict-ref cfg 'dtype default-dt)
                                           (dict-ref cfg 'name default-nm)))
         (save-path  (dict-ref cfg 'save #f)))
    (when save-path
      (ov-save-model ov-mod save-path (dict-ref cfg 'fp16? #f)))
    (if (dict-ref cfg 'compile? #t)
        (let ((dev (dict-ref cfg 'device (ov-best-device)))
              (ocfg (dict-ref cfg 'config #f)))
          (if ocfg
              (OVModel ov-mod dev ocfg)
              (OVModel ov-mod dev)))
        ov-mod)))
