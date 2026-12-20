;; Neural Network (2-Layer MLP) learning XOR in LiTorch
;; Demonstrates Scheme lexical closures, PyTorch autograd + Adam optimizer,
;; OOP tensor method calls, and predictable reference-counted memory cleanup.

(torch-manual-seed! 42)

;; XOR dataset
(define X (tensor '((0.0 0.0)
                    (0.0 1.0)
                    (1.0 0.0)
                    (1.0 1.0))))
(define Y (tensor '((0.0)
                    (1.0)
                    (1.0)
                    (0.0))))

;; Lexical closure constructor for a Linear layer
(define (make-linear in-features out-features)
  (let ((w (tensor-requires-grad!
             (tensor-mul (tensor-randn (list out-features in-features))
                         (sqrt (/ 2.0 in-features)))
             #t))
        (b (tensor-zeros (list out-features) 'requires-grad #t)))
    (lambda (msg . args)
      (case msg
        ((forward) (nn-linear (car args) w b))
        ((params)  (list w b))
        (else (error "unknown layer method" msg))))))

(define fc1 (make-linear 2 8))
(define fc2 (make-linear 8 1))

(define (model x)
  (let ((h (nn-tanh (fc1 'forward x))))
    (nn-sigmoid (fc2 'forward h))))

(define params (append (fc1 'params) (fc2 'params)))
(define opt (optim-adam params 0.05))

(define start-ms (time-ms))
(define stats-before (gc-stats))

;; Training loop (tail-recursive named let!)
(let loop ((epoch 0))
  (when (<= epoch 400)
    (opt 'zero-grad!)
    (let* ((pred (model X))
           (loss (nn-mse-loss pred Y)))
      (loss 'backward!)
      (opt 'step!)
      (when (= (modulo epoch 100) 0)
        (println (format "epoch ~a | loss = ~a | live-objects = ~a"
                         epoch
                         (loss 'item)
                         (dict-ref (gc-stats) 'live-objects)))))
    (loop (+ epoch 1))))

(define elapsed (- (time-ms) start-ms))
(println (format "Training finished in ~a ms" elapsed))

(no-grad
  (let ((preds (model X)))
    (println "Final predictions:" (preds '->list))
    (assert (< ((nn-mse-loss preds Y) 'item) 0.01) "XOR MLP should converge")))

(println "GC stats:" (gc-stats))
