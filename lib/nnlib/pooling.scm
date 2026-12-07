;; lib/nnlib/pooling.scm — 1D, 2D, and 3D Pooling Modules
;;
;; Provides: MaxPool1d, AvgPool1d, MaxPool2d, AvgPool2d, AdaptiveAvgPool2d, MaxPool3d, AvgPool3d

(define-class MaxPool1d (Module)
  "1D Max Pooling over [B, C, L]: `(MaxPool1d kernel-size [stride=kernel-size] [padding=0])`."
  (fields kernel-size stride (padding 0))
  (constructor (ks . rest)
    (setq kernel-size ks
          stride  (if (>= (length rest) 1) (car rest) ks)
          padding (if (>= (length rest) 2) (cadr rest) 0)))
  (method (forward x) (nn-max-pool1d x kernel-size stride padding)))

(define-class AvgPool1d (Module)
  "1D Average Pooling over [B, C, L]: `(AvgPool1d kernel-size [stride=kernel-size] [padding=0])`."
  (fields kernel-size stride (padding 0))
  (constructor (ks . rest)
    (setq kernel-size ks
          stride  (if (>= (length rest) 1) (car rest) ks)
          padding (if (>= (length rest) 2) (cadr rest) 0)))
  (method (forward x) (nn-avg-pool1d x kernel-size stride padding)))

(define-class MaxPool2d (Module)
  "2D Max Pooling over [B, C, H, W]: `(MaxPool2d kernel-size [stride=kernel-size] [padding=0])`."
  (fields kernel-size stride (padding 0))
  (constructor (ks . rest)
    (setq kernel-size ks
          stride  (if (>= (length rest) 1) (car rest) ks)
          padding (if (>= (length rest) 2) (cadr rest) 0)))
  (method (forward x) (nn-max-pool2d x kernel-size stride padding)))

(define-class AvgPool2d (Module)
  "2D Average Pooling over [B, C, H, W]: `(AvgPool2d kernel-size [stride=kernel-size] [padding=0])`."
  (fields kernel-size stride (padding 0))
  (constructor (ks . rest)
    (setq kernel-size ks
          stride  (if (>= (length rest) 1) (car rest) ks)
          padding (if (>= (length rest) 2) (cadr rest) 0)))
  (method (forward x) (nn-avg-pool2d x kernel-size stride padding)))

(define-class AdaptiveAvgPool2d (Module)
  "2D Adaptive Average Pooling to target spatial size `(AdaptiveAvgPool2d output-size)` (int or `(h w)`)."
  (fields output-size)
  (constructor (out-sz)
    (setq output-size out-sz))
  (method (forward x) (nn-adaptive-avg-pool2d x output-size)))

(define-class MaxPool3d (Module)
  "3D Max Pooling over [B, C, D, H, W]: `(MaxPool3d kernel-size [stride=kernel-size] [padding=0])`."
  (fields kernel-size stride (padding 0))
  (constructor (ks . rest)
    (setq kernel-size ks
          stride  (if (>= (length rest) 1) (car rest) ks)
          padding (if (>= (length rest) 2) (cadr rest) 0)))
  (method (forward x) (nn-max-pool3d x kernel-size stride padding)))

(define-class AvgPool3d (Module)
  "3D Average Pooling over [B, C, D, H, W]: `(AvgPool3d kernel-size [stride=kernel-size] [padding=0])`."
  (fields kernel-size stride (padding 0))
  (constructor (ks . rest)
    (setq kernel-size ks
          stride  (if (>= (length rest) 1) (car rest) ks)
          padding (if (>= (length rest) 2) (cadr rest) 0)))
  (method (forward x) (nn-avg-pool3d x kernel-size stride padding)))
