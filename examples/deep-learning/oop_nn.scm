;; examples/deep-learning/oop_nn.scm — PyTorch nn.Module-style Neural Network using `lib/nnlib`
;;
;; Run:
;;   ./litorch examples/deep-learning/oop_nn.scm

(import "nnlib" as 'nn)

(torch-manual-seed! 42)

;; Build a 2 -> 8 -> 1 MLP using composable `lib/nnlib` modules
(define net
  (nn.Sequential
    (nn.Linear 2 8)
    (nn.Tanh)
    (nn.Linear 8 1)
    (nn.Sigmoid)))

(define X (tensor '((0.0 0.0) (0.0 1.0) (1.0 0.0) (1.0 1.0))))
(define Y (tensor '((0.0) (1.0) (1.0) (0.0))))

(define opt (optim-adam (net.parameters) 0.05))

(for (epoch 0 400)
  (opt.zero-grad!)
  (let* ((pred (net X))
         (loss (nn.mse-loss pred Y)))
    (loss.backward!)
    (opt.step!)
    (when (= (modulo epoch 100) 0)
      (println (format "epoch ~a | loss = ~a | live-objects = ~a"
                       epoch (loss.item) (dict-ref (gc-stats) 'live-objects))))))

(no-grad
  (let ((preds (net X)))
    (println "OOP Sequential MLP predictions:" (preds.->list))
    (assert (< ((nn.mse-loss preds Y) 'item) 0.01) "OOP MLP should converge")))
