;; tests/test_imagenet.scm — Unit Tests for Streaming ImageNet-1k Parquet Loader
(println "=== Running test_imagenet.scm ===")

(import "nnlib")
(load "lib/nnlib/data_imagenet.scm")

(define (assert-true cond msg)
  (when (not cond) (error (string-append "ASSERT FAILED: " msg))))

;; 1. Class names from ~/Data/imagenet-1k/classes.py
(let ((names (load-imagenet-classes)))
  (assert-equal (vector-length names) 1000 "1000 ImageNet-1k classes")
  (assert-equal (imagenet-class-name 0) "tench, Tinca tinca" "class 0 = tench")
  (assert-equal (imagenet-class-name 1) "goldfish, Carassius auratus" "class 1 = goldfish")
  (assert-equal (imagenet-class-name 999)
                "toilet tissue, toilet paper, bathroom tissue" "class 999 = toilet tissue"))

;; 2. Validation split streaming (normalized float32 + unnormalize to [0, 1])
(let* ((loader (ImageNetLoader 'split 'val 'batch-size 8 'image-size 128
                               'max-samples 20 'shuffle #f 'normalize #t))
       (batches 0)
       (samples 0)
       (first-x #f)
       (first-y #f))
  (loader 'for-each
    (lambda (x y)
      (when (= batches 0) (setq first-x x first-y y))
      (setq batches (+ batches 1)
            samples (+ samples (car (x 'shape))))))
  (assert-equal batches 3 "20 samples at bs=8 -> 3 batches (8, 8, 4)")
  (assert-equal samples 20 "total streamed val samples")
  (assert-equal (first-x 'shape) '(8 3 128 128) "val batch image shape")
  (assert-equal (first-x 'dtype) 'float32 "val batch image dtype")
  (assert-equal (first-y 'shape) '(8) "val batch label shape")
  (assert-equal (first-y 'dtype) 'int64 "val batch label dtype")
  (let* ((unnorm (imagenet-unnormalize first-x))
         (lo ((unnorm 'min) 'item))
         (hi ((unnorm 'max) 'item)))
    (assert-true (and (>= lo -1e-5) (<= hi 1.0001)) "unnormalized image in [0, 1]")))

;; 3. Raw [0, 1] mode + one-shot take-batch (tests clean early pipe close!)
(let* ((b (imagenet-load-batch 'split 'val 'batch-size 4 'image-size 64 'normalize #f))
       (x (car b))
       (y (cadr b)))
  (assert-equal (x 'shape) '(4 3 64 64) "take-batch shape")
  (assert-true (and (>= ((x 'min) 'item) 0.0) (<= ((x 'max) 'item) 1.0)) "normalize=#f in [0,1]"))

;; 4. Train split with augmentation + num-classes subset filter + ResNet18 fwd/bwd
(let* ((loader (ImageNetLoader 'split 'train 'batch-size 8 'image-size 96
                               'augment #t 'shuffle #t 'num-classes 10
                               'max-samples 16 'workers 4))
       (b      (loader 'take-batch))
       (x      (car b))
       (y      (cadr b))
       (lbls   (y '->list))
       (model  (ResNet18 'num-classes 10))
       (logits (model x))
       (loss   (nn-cross-entropy logits y)))
  (assert-equal (x 'shape) '(8 3 96 96) "train augmented batch shape")
  (assert-true (every (lambda (l) (and (>= l 0) (< l 10))) lbls) "num-classes=10 filter respected")
  (assert-equal (logits 'shape) '(8 10) "ResNet18 logits shape")
  (loss 'backward!)
  (assert-true (> (loss 'item) 0.0) "finite positive cross-entropy loss"))

(println "PASS: test_imagenet.scm")
