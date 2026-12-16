;; tests/test_hub.scm — Unit Tests for Native Safetensors Reader & Hugging Face Hub Loader
(println "=== Running test_hub.scm ===")

(import "nnlib")

(define (assert-true cond msg)
  (when (not cond) (error (string-append "ASSERT FAILED: " msg))))

;; 1. Registry & preprocessing utilities
(let ((presets (hf-list-pretrained)))
  (assert-true (and (member 'resnet18 presets) #t) "resnet18 in registry")
  (assert-true (and (member 'convnext-tiny presets) #t) "convnext-tiny in registry")
  (assert-true (and (member 'vit-tiny presets) #t) "vit-tiny in registry")
  (assert-equal (hf-preproc-stats 'resnet18) '((0.485 0.456 0.406) (0.229 0.224 0.225)) "resnet18 preproc")
  (assert-equal (hf-preproc-stats 'vit-tiny) '((0.5 0.5 0.5) (0.5 0.5 0.5)) "vit-tiny preproc"))

;; Renormalize check: ImageNet-normalized [0,1] midpoint -> [-1, 1] for ViT
(let* ((x-in (tensor-zeros '(2 3 8 8))) ; corresponds to rgb = (0.485, 0.456, 0.406)
       (x-rn (hf-renormalize-from-imagenet x-in 'resnet18))
       (x-vt (hf-renormalize-from-imagenet x-in 'vit-tiny)))
  (assert-near (((x-rn 'abs) 'max) 'item) 0.0 1e-6 "resnet18 renormalize is identity")
  ;; Channel 0: (0.485 - 0.5) / 0.5 = -0.03
  (assert-near (((((x-vt 'select 0 0) 'select 0 0) 'select 0 0) 'select 0 0) 'item)
               -0.03 1e-4 "vit-tiny channel 0 renormalize"))

;; 2. Native C++17 safetensors reader & pretrained model loading (if cached)
(let ((cached-rn (%hub-find-cached "timm/resnet18.a1_in1k" "model.safetensors")))
  (when cached-rn
    (let ((keys (safetensors-keys cached-rn)))
      (assert-equal (length keys) 122 "resnet18 safetensors key count")
      (let ((c1 (safetensors-load-tensor cached-rn "conv1.weight")))
        (assert-equal (c1 'shape) '(64 3 7 7) "conv1.weight shape")
        (assert-equal (c1 'dtype) 'float32 "conv1.weight dtype")))
    ;; Full 1000-class load + transfer-learning 10-class load (strict=#f automatic)
    (let ((m1000 (hf-load-pretrained 'resnet18 'device 'cpu))
          (m10   (hf-load-pretrained 'resnet18 'num-classes 10 'device 'cpu)))
      (assert-equal ((m1000 (tensor-randn '(1 3 224 224))) 'shape) '(1 1000) "resnet18 1000-class fwd")
      (assert-equal ((m10   (tensor-randn '(1 3 224 224))) 'shape) '(1 10)   "resnet18 10-class transfer fwd"))))

;; 3. If ImageNet-1k validation shards & pretrained weights are present, verify real accuracy!
(let ((has-in? (file-exists? (string-append (or (getenv "HOME") "")
                                            "/Data/imagenet-1k/data/validation-00000-of-00014.parquet")))
      (has-rn? (%hub-find-cached "timm/resnet18.a1_in1k" "model.safetensors")))
  (when (and has-in? has-rn?)
    (load "lib/nnlib/data_imagenet.scm")
    (let* ((dev    (if (torch-xpu-available?) 'xpu 'cpu))
           (model  (hf-load-pretrained 'resnet18 'device dev))
           (b      (imagenet-load-batch 'split 'val 'batch-size 32 'image-size 224 'device dev))
           (logits (no-grad (model (car b))))
           (top1   (cadr (tensor-topk logits 1 -1 #t)))
           (acc    ((((tensor-eq top1 ((cadr b) 'unsqueeze 1)) 'any -1) 'to 'float32) 'mean)))
      (println (format "Pretrained ResNet-18 real ImageNet-1k batch Top-1 = ~a%"
                       (round (* 100.0 (acc 'item)))))
      (assert-true (> (acc 'item) 0.55) "pretrained ResNet-18 Top-1 > 55% on ImageNet-1k val"))))

(println "PASS: test_hub.scm")
