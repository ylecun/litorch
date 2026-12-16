;; PyTorch nn.Module-style Neural Network using LiTorch's `lib/nnlib`

(load "lib/nnlib/nnlib.scm")

(torch-manual-seed! 42)

;; Build a 2 -> 8 -> 1 MLP using composable `lib/nnlib` modules
(define net
  (Sequential
    (Linear 2 8)
    (Tanh)
    (Linear 8 1)
    (Sigmoid)))

(define X (tensor '((0.0 0.0) (0.0 1.0) (1.0 0.0) (1.0 1.0))))
(define Y (tensor '((0.0) (1.0) (1.0) (0.0))))

(define opt (optim-adam (net 'parameters) 0.05))

(let loop ((epoch 0))
  (when (<= epoch 400)
    (opt 'zero-grad!)
    (let* ((pred (net X))
           (loss (nn-mse-loss pred Y)))
      (loss 'backward!)
      (opt 'step!)
      (when (= (modulo epoch 100) 0)
        (println (format "epoch ~a | loss = ~a | live-objects = ~a"
                         epoch (loss 'item) (dict-ref (gc-stats) 'live-objects)))))
    (loop (+ epoch 1))))

(no-grad
  (let ((preds (net X)))
    (println "OOP Sequential MLP predictions:" (preds '->list))
    (assert (< ((nn-mse-loss preds Y) 'item) 0.01) "OOP MLP should converge")))
