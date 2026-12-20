;; ============================================================================
;; Minimalist LeNet-5 on MNIST (Terminal Only, Powered by `lib/nnlib`)
;; ============================================================================
;;
;; Trains LeNet-5 on MNIST using `lib/nnlib`'s `LeNet5`, `DataLoader`, and
;; generic `Trainer`, printing per-epoch training & test loss and error rates.
;; (For the interactive Qt 6 dashboard version, see `examples/deep-learning/lenet_mnist_gui.scm`.)
;;
;; Usage:
;;   ./litorch examples/deep-learning/lenet_mnist.scm
;;   ./litorch examples/deep-learning/lenet_mnist.scm --epochs 10 --lr 0.001 --opt AdamW --batch-size 64
;;   ./litorch examples/deep-learning/lenet_mnist.scm --cpu

(import "nnlib" as 'nn)
(import "data_mnist" as 'mnist)

(torch-manual-seed! 42)

;; ---- CLI Options ----
(define (arg-value flag default)
  (let ((hit (member flag *args*)))
    (if (and hit (pair? (cdr hit))) (cadr hit) default)))

(define epochs     (inexact->exact (string->number (arg-value "--epochs" "5"))))
(define batch-size (inexact->exact (string->number (arg-value "--batch-size" "64"))))
(define lr         (string->number (arg-value "--lr" "0.001")))
(define wd         (string->number (arg-value "--wd" "0.0001")))
(define opt-name   (arg-value "--opt" "AdamW"))
(define dev-arg    (arg-value "--device" #f))
(define device     (cond ((member "--cpu" *args*) 'cpu)
                         (dev-arg (string->symbol dev-arg))
                         (else (torch-default-device))))

(define (fmt x digits)
  (let* ((s  (expt 10.0 digits))
         (v  (inexact->exact (round (* (abs x) s))))
         (ip (quotient v (inexact->exact s)))
         (fp (remainder v (inexact->exact s)))
         (fs (let loop ((str (number->string fp)))
               (if (< (string-length str) digits)
                   (loop (string-append "0" str))
                   str))))
    (string-append (if (< x 0.0) "-" "") (number->string ip) "." fs)))

;; ---- Dataset, Model & Generic Trainer ----
(define data (mnist.load-mnist-dataset))
(define train-loader (nn.DataLoader (list-ref data 0) (list-ref data 1) 'batch-size batch-size 'shuffle #t))
(define test-loader  (nn.DataLoader (list-ref data 2) (list-ref data 3) 'batch-size 512 'shuffle #f))

(define model (nn.LeNet5 'device device))

(println (format "=== LeNet-5 on MNIST | params=~a | device=~a | opt=~a | lr=~a | bs=~a ==="
                 (model.num-parameters) device opt-name lr batch-size))
(println "Epoch | Train Loss | Train Err | Test Loss  | Test Err  | Elapsed")
(println "------+------------+-----------+------------+-----------+--------")

(define trainer
  (nn.Trainer model
    'loss-fn      nn.cross-entropy
    'metric-fn    nn.classification-error
    'optimizer    opt-name
    'lr           lr
    'weight-decay wd
    'device       device
    'log-every    #f
    'on-epoch
      (lambda (_ st)
        (println (format "  ~a/~a |   ~a   |   ~a%  |   ~a   |   ~a%  |  ~as"
                         (dict-ref st 'epoch 0)
                         epochs
                         (fmt (dict-ref st 'train-loss 0.0) 4)
                         (fmt (dict-ref st 'train-metric 0.0) 2)
                         (fmt (dict-ref st 'val-loss 0.0) 4)
                         (fmt (dict-ref st 'val-metric 0.0) 2)
                         (fmt (dict-ref st 'elapsed 0.0) 1))))))

;; Untrained baseline (epoch 0)
(let ((ev0 (trainer.evaluate! test-loader)))
  (println (format "  0/~a |     --     |     --    |   ~a   |   ~a%  |  0.0s"
                   epochs (fmt (car ev0) 4) (fmt (cadr ev0) 2))))

(trainer.fit! train-loader epochs test-loader)
