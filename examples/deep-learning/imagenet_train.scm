;; examples/deep-learning/imagenet_train.scm — ImageNet-1k Vision Training & Evaluation in LiTorch
;;
;; Streams real ImageNet-1k Parquet shards (or ImageFolder) from ~/Data/imagenet-1k via
;; `lib/nnlib/data_imagenet.scm` and trains/evaluates LiTorch's built-in vision models
;; (ResNet18/34/50, ResNeXt50, ConvNeXtTiny, ViTTiny, MobileNetV2, VGG11) with automatic
;; Intel Arc XPU / CUDA acceleration, cosine LR scheduling, and Top-1 / Top-5 metrics.
;;
;; Usage:
;;   ./litorch examples/deep-learning/imagenet_train.scm --smoke-test
;;   ./litorch examples/deep-learning/imagenet_train.scm --model convnext-tiny --pretrained --eval-only --max-val 1000
;;   ./litorch examples/deep-learning/imagenet_train.scm --model resnet18 --pretrained --num-classes 10 --epochs 3 --max-train 1000 --max-val 300
;;   ./litorch examples/deep-learning/imagenet_train.scm --model vit-tiny --pretrained --eval-only --max-val 500

(import "nnlib")
(load "lib/nnlib/data_imagenet.scm")

;; ==================== CLI Argument Parsing ====================

(define (cli-flag? flag)
  (and (member flag *args*) #t))

(define (cli-opt flag default)
  (let ((tail (member flag *args*)))
    (if (and tail (not (null? (cdr tail))))
        (cadr tail)
        default)))

(define (cli-num flag default)
  (let ((v (cli-opt flag #f)))
    (if v (string->number v) default)))

(define *smoke?*       (cli-flag? "--smoke-test"))
(define *eval-only?*   (cli-flag? "--eval-only"))
(define *pretrained?*  (cli-flag? "--pretrained"))
(define *force-cpu?*   (cli-flag? "--cpu"))
(define *root*         (cli-opt "--root" "~/Data/imagenet-1k"))
(define *model-name*   (cli-opt "--model" "resnet18"))
(define *opt-name*     (cli-opt "--opt" "adamw"))
(define *epochs*       (cli-num "--epochs" (if *smoke?* 1 5)))
(define *batch-size*   (cli-num "--batch-size" (if *smoke?* 16 32)))
(define *image-size*   (cli-num "--image-size" 224))
(define *num-classes*  (cli-num "--num-classes" (if *smoke?* 10 1000)))
(define *max-train*    (cli-num "--max-train" (if *smoke?* 96 0)))
(define *max-val*      (cli-num "--max-val" (if *smoke?* 48 0)))
(define *workers*      (cli-num "--workers" 6))
(define *lr*           (cli-num "--lr" (if (string=? *opt-name* "sgd") 0.05 0.001)))
(define *wd*           (cli-num "--weight-decay" 1e-4))
(define *log-every*    (cli-num "--log-every" (if *smoke?* 3 25)))
(define *save-dir*     (cli-opt "--save-weights" #f))
(define *load-dir*     (cli-opt "--load-weights" #f))
(define *seed*         (cli-num "--seed" 42))

(torch-manual-seed! *seed*)

(define *device*
  (cond
    (*force-cpu?* 'cpu)
    ((torch-cuda-available?) 'cuda)
    ((torch-xpu-available?) 'xpu)
    (else 'cpu)))

;; ==================== Model Factory ====================

(define (build-vision-model name num-classes img-size dev pretrained?)
  (if pretrained?
      (hf-load-pretrained (string->symbol name) 'num-classes num-classes 'device dev 'eval? #f)
      (cond
        ((string=? name "resnet18")      (ResNet18 'num-classes num-classes 'device dev))
        ((string=? name "resnet34")      (ResNet34 'num-classes num-classes 'device dev))
        ((string=? name "resnet50")      (ResNet50 'num-classes num-classes 'device dev))
        ((string=? name "resnext50")     (ResNeXt50 'num-classes num-classes 'device dev))
        ((string=? name "convnext-tiny") (ConvNeXtTiny 'num-classes num-classes 'device dev))
        ((string=? name "vit-tiny")      (ViTTiny 'img-size img-size 'num-classes num-classes 'device dev))
        ((string=? name "mobilenetv2")   (MobileNetV2 'num-classes num-classes 'device dev))
        ((string=? name "vgg11")         (VGG11 'num-classes num-classes 'device dev))
        (else (error "Unknown --model (expected resnet18|resnet34|resnet50|resnext50|convnext-tiny|vit-tiny|mobilenetv2|vgg11):" name)))))

(define (prep-input x)
  (if *pretrained?*
      (hf-renormalize-from-imagenet x *model-name*)
      x))

;; ==================== Top-1 / Top-5 Evaluation ====================

(define (fmt-f x dec)
  (let ((p (expt 10 dec)))
    (format "~a" (/ (round (* x p)) p))))

(define (count-topk-correct logits targets k)
  (let* ((kk   (min k (cadr (logits 'shape))))
         (topi (cadr (tensor-topk logits kk -1 #t)))     ; [B, kk] int64
         (tgt  (targets 'unsqueeze 1))                   ; [B, 1]  int64
         (hit  ((tensor-eq topi tgt) 'any -1)))          ; [B] bool
    (((hit 'to 'float32) 'sum) 'item)))

(define (evaluate-imagenet model val-loader)
  (model 'eval!)
  (let ((total 0) (loss-sum 0.0) (c1 0.0) (c5 0.0) (t0 (time-ms)))
    (no-grad
      (val-loader 'for-each
        (lambda (x y)
          (let* ((b      (car (x 'shape)))
                 (logits (model (prep-input x)))
                 (loss   ((nn-cross-entropy logits y) 'item)))
            (setq total    (+ total b)
                  loss-sum (+ loss-sum (* loss b))
                  c1       (+ c1 (count-topk-correct logits y 1))
                  c5       (+ c5 (count-topk-correct logits y 5)))))))
    (let* ((dt   (max (- (time-ms) t0) 1.0))
           (avg-l (/ loss-sum (max total 1)))
           (top1  (* 100.0 (/ c1 (max total 1))))
           (top5  (* 100.0 (/ c5 (max total 1))))
           (ips   (/ (* total 1000.0) dt)))
      (list avg-l top1 top5 ips total))))

;; ==================== Main Training & Evaluation Loop ====================

(println "=== LiTorch ImageNet-1k Trainer ===")
(println (format "Model: ~a~a | Device: ~a | Classes: ~a | Img: ~ax~a | Batch: ~a | Opt: ~a (lr=~a)"
                 *model-name* (if *pretrained?* " (HF pretrained)" "") *device* *num-classes* *image-size* *image-size*
                 *batch-size* *opt-name* *lr*))

(define model (build-vision-model *model-name* *num-classes* *image-size* *device* *pretrained?*))
(println (format "Parameters: ~a" (model 'num-parameters)))

(when *load-dir*
  (println (format "Loading weights from ~a ..." *load-dir*))
  (model 'load-weights! *load-dir*))

(define filter-classes (if (< *num-classes* 1000) *num-classes* 0))

(define train-loader
  (ImageNetLoader 'root *root* 'split 'train
                  'batch-size *batch-size* 'image-size *image-size*
                  'augment #t 'shuffle #t 'normalize #t
                  'num-classes filter-classes 'max-samples *max-train*
                  'workers *workers* 'prefetch 4 'seed *seed* 'device *device*))

(define val-loader
  (ImageNetLoader 'root *root* 'split 'val
                  'batch-size *batch-size* 'image-size *image-size*
                  'augment #f 'shuffle #f 'normalize #t
                  'num-classes filter-classes 'max-samples *max-val*
                  'workers *workers* 'prefetch 4 'seed *seed* 'device *device*))

(define optimizer
  (if (string=? *opt-name* "sgd")
      (optim-sgd (model 'parameters) *lr* 0.9 *wd*)
      (optim-adamw (model 'parameters) *lr* 0.9 0.999 1e-8 *wd*)))

(define sched (CosineLRScheduler *lr* (* *lr* 0.01) 0 (max *epochs* 1)))

(if *eval-only?*
    (let ((ev (evaluate-imagenet model val-loader)))
      (println (format "Val (~a imgs) | loss=~a | Top-1=~a% | Top-5=~a% | ~a img/s"
                       (list-ref ev 4) (fmt-f (car ev) 4)
                       (fmt-f (cadr ev) 2) (fmt-f (caddr ev) 2)
                       (fmt-f (cadddr ev) 1))))
    (for (ep 1 *epochs*)
      (model 'train!)
      (let ((t0 (time-ms)) (total 0) (loss-sum 0.0) (c1 0.0) (step 0))
        (train-loader 'for-each
          (lambda (x y)
            (setq step (+ step 1))
            (optimizer 'zero-grad!)
            (let* ((b      (car (x 'shape)))
                   (logits (model (prep-input x)))
                   (loss   (nn-cross-entropy logits y)))
              (loss 'backward!)
              (clip-grad-norm! (model 'parameters) 5.0)
              (optimizer 'step!)
              (let ((lv (loss 'item)))
                (setq total    (+ total b)
                      loss-sum (+ loss-sum (* lv b))
                      c1       (+ c1 (count-topk-correct (logits 'detach) y 1)))
                (when (= (modulo step *log-every*) 0)
                  (let ((ips (/ (* total 1000.0) (max (- (time-ms) t0) 1.0))))
                    (println (format "  [Ep ~a | step ~a] train_loss=~a | train_top1=~a% | ~a img/s"
                                     ep step (fmt-f (/ loss-sum total) 4)
                                     (fmt-f (* 100.0 (/ c1 total)) 2) (fmt-f ips 1)))))))))
        (let* ((dt     (max (- (time-ms) t0) 1.0))
               (tr-l   (/ loss-sum (max total 1)))
               (tr-acc (* 100.0 (/ c1 (max total 1))))
               (tr-ips (/ (* total 1000.0) dt))
               (ev     (evaluate-imagenet model val-loader)))
          (println (format "Epoch ~a/~a (lr=~a) | Train: loss=~a top1=~a% (~a img/s) | Val: loss=~a top1=~a% top5=~a% (~a img/s)"
                           ep *epochs* (fmt-f (optimizer 'lr) 5)
                           (fmt-f tr-l 4) (fmt-f tr-acc 2) (fmt-f tr-ips 1)
                           (fmt-f (car ev) 4) (fmt-f (cadr ev) 2) (fmt-f (caddr ev) 2)
                           (fmt-f (cadddr ev) 1)))
          (sched 'step! optimizer ep)))))

(when *save-dir*
  (println (format "Saving weights to ~a ..." *save-dir*))
  (model 'save-weights! *save-dir*))

(when *smoke?*
  (println "PASS: imagenet_train smoke-test"))
