;; ============================================================================
;; Remote LiTorch & Parallel WorkerPool Demo (Lush `RemoteLush` Style)
;; ============================================================================
;;
;; Demonstrates:
;;   1. Spawning a local child LiTorch worker via `(RemoteLiTorch)`
;;   2. Synchronous RPC (`eval`, `set!`, `get`, `call`) including embedding
;;      PyTorch Tensors directly inside quasiquoted S-expressions!
;;   3. Binary Tensor round-trip throughput benchmark
;;   4. Parallel `WorkerPool` computing gradients across multiple worker processes
;;      and averaging them on the coordinator (data-parallel SGD!)
;;
;; Run:
;;   ./litorch examples/remote/remote_demo.scm
;;
;; Remote SSH / TCP usage examples (uncomment for a remote machine):
;;   (define gpu (RemoteLiTorch 'host "user@gpu-box" 'cmd "/path/to/litorch"))
;;   (define srv (RemoteLiTorch 'connect "192.168.1.10" 9999))  ; to `litorch --serve 9999`

(import "remote")
(import "nnlib")

(println "=== 1. Single RemoteLiTorch Worker & Binary Tensor RPC ===")
(define r (RemoteLiTorch))
(println (format "Spawned worker: ~a | ping = ~a ms" (r 'label) (r 'ping)))

;; Remote eval with Scheme expression
(println "Remote (+ 10 20 30) =>" (r 'eval '(+ 10 20 30)))

;; Embed PyTorch Tensors DIRECTLY inside a quasiquoted expression sent in binary!
(define A (tensor '((1.0 2.0) (3.0 4.0))))
(define B (tensor '((5.0 6.0) (7.0 8.0))))
(define C (r 'eval `(tensor-matmul ,A ,B)))
(println "Remote A @ B =>" (C '->list))

;; Measure binary transfer bandwidth on a 4 MB float32 tensor (1024 x 1024)
(define big (tensor-randn '(1024 1024)))
(define t0 (time-ms))
(r 'set! 'big-t big)
(define big-back (r 'get 'big-t))
(define dt-ms (- (time-ms) t0))
(assert (tensor-equal? big big-back) "Binary Tensor round-trip must be bit-exact")
(println (format "Bit-exact 4 MB Tensor round-trip (8 MB total): ~a ms"
                 (/ (round (* dt-ms 10.0)) 10.0)))
(r 'close)

(println "\n=== 2. Parallel WorkerPool: Distributed Data-Parallel Gradients ===")
(define pool (WorkerPool 4))
(println (format "Spawned WorkerPool with ~a worker processes" (pool 'size)))

;; Broadcast a model & gradient-computation function to all 4 workers in parallel
(pool 'import "nnlib")
(pool 'broadcast
  '(begin
     (define (compute-grad w b bx by)
       (let* ((wl (tensor-requires-grad! (w 'clone) #t))
              (bl (tensor-requires-grad! (b 'clone) #t))
              (pred (nn-linear bx wl bl))
              (loss (nn-mse-loss pred by)))
         (loss 'backward!)
         (list (loss 'item) (wl 'grad) (bl 'grad))))))

;; Coordinator trains a linear regression y = 3*x0 - 2*x1 + 5 using 4 parallel workers
(torch-manual-seed! 7)
(define true-w (tensor '((3.0 -2.0))))
(define true-b (tensor '(5.0)))
(define w (tensor-zeros '(1 2)))
(define b (tensor-zeros '(1)))
(define lr 0.15)

(let loop ((step 0))
  (when (< step 25)
    ;; Generate 4 distinct mini-batches and scatter them across the 4 workers in parallel!
    (let* ((worker-args
            (map (lambda (_)
                   (let* ((bx (tensor-randn '(64 2)))
                          (by (nn-linear bx true-w true-b)))
                     (list w b bx by)))
                 (iota 4)))
           (results (pool 'scatter-call 'compute-grad worker-args))
           (avg-loss (/ (fold-left + 0.0 (map car results)) 4.0))
           (avg-gw   ((fold-left (lambda (acc r) (acc 'add (cadr r))) (tensor-zeros '(1 2)) results) 'div 4.0))
           (avg-gb   ((fold-left (lambda (acc r) (acc 'add (caddr r))) (tensor-zeros '(1)) results) 'div 4.0)))
      (set! w (w 'sub (avg-gw 'mul lr)))
      (set! b (b 'sub (avg-gb 'mul lr)))
      (when (or (= step 0) (= (modulo (+ step 1) 5) 0))
        (println (format "  step ~a | avg-loss = ~a | w = ~a | b = ~a"
                         (+ step 1)
                         (/ (round (* avg-loss 100000.0)) 100000.0)
                         (w '->list) (b '->list)))))
    (loop (+ step 1))))

(pool 'close)
(println "Done! Workers shut down cleanly.")
