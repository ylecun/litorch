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
Create with `(OVModel model-or-path [device] [config-dict])` and call directly as `(ov-model input-tensor)`."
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
