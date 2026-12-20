;; ============================================================================
;; examples/system/remote_session_demo.scm — Remote GPU Training + Local Qt 6 UI
;; ============================================================================
;;
;; Demonstrates running neural network training on a REMOTE LiTorch session
;; (local worker by default, or pass `--host user@gpu-box` / `--tcp host:port`
;; to run on an actual remote GPU cluster!) while monitoring and controlling it
;; live with local Qt 6 graphics (live loss/accuracy curves, live 2D decision
;; boundary heatmap, live learning-rate & regularization sliders, and a live
;; Remote Eval REPL bar)!
;;
;; Usage:
;;   ./litorch examples/system/remote_session_demo.scm                     ; Local subprocess worker + Qt 6 UI
;;   ./litorch examples/system/remote_session_demo.scm --host user@gpu-box ; Run on remote SSH GPU box!
;;   ./litorch examples/system/remote_session_demo.scm --smoke-test        ; Headless UI screenshot verification

(import "remote_session" as 'rs)

(define *smoke-test?* (and (member "--smoke-test" *args*) #t))

(define (%find-arg flag)
  (let lp ((xs *args*))
    (cond ((or (null? xs) (null? (cdr xs))) #f)
          ((string=? (car xs) flag) (cadr xs))
          (else (lp (cdr xs))))))

(define *ssh-host* (%find-arg "--host"))
(define *workdir*  (or (%find-arg "--workdir") "."))
(define *cmd*      (or (%find-arg "--cmd") "./litorch"))

(display "=== LiTorch Remote Session Demo (Remote Neural Training + Local Qt 6 Monitor) ===\n")

;; 1. Launch remote session (SSH GPU node if `--host` given, else local child worker)
(define sess
  (if *ssh-host*
      (begin
        (display (format "Connecting via SSH to ~a...\n" *ssh-host*))
        (rs.connect 'host *ssh-host* 'workdir *workdir* 'cmd *cmd*))
      (begin
        (display "Launching local child LiTorch worker (pass --host user@gpu-box for remote SSH)...\n")
        (rs.connect 'local))))

(display (format "Connected! ~a\n" (sess 'status)))

;; 2. Install a 2D Spiral Classifier MLP training job on the remote machine!
;;    Streams `train_loss` & `accuracy` every step and a `[64, 64]` probability
;;    decision-boundary heatmap tensor every 4 steps!
(sess 'define-job!
  '(begin
     (import "nnlib")
     (define dev (cond ((torch-cuda-available?) 'cuda)
                       ((torch-xpu-available?)  'xpu)
                       ((torch-mps-available?)  'mps)
                       (else 'cpu)))
     ;; Generate 2-class interleaved spiral dataset [N, 2] -> [N, 1]
     (define (make-spiral n-per-class)
       (let* ((t   (tensor-linspace 0.15 1.0 n-per-class))
              (th0 (* 3.6 t))
              (th1 (+ (* 3.6 t) 3.14159265))
              (n0x (* 0.06 (tensor-randn (list n-per-class))))
              (n0y (* 0.06 (tensor-randn (list n-per-class))))
              (n1x (* 0.06 (tensor-randn (list n-per-class))))
              (n1y (* 0.06 (tensor-randn (list n-per-class))))
              (x0  (tensor-stack (list (+ (* t (tensor-cos th0)) n0x)
                                       (+ (* t (tensor-sin th0)) n0y)) 1))
              (x1  (tensor-stack (list (+ (* t (tensor-cos th1)) n1x)
                                       (+ (* t (tensor-sin th1)) n1y)) 1))
              (X   (tensor-to (tensor-cat (list x0 x1) 0) 'float32))
              (y   (tensor-to (tensor-cat (list (tensor-zeros (list n-per-class 1))
                                                (tensor-ones  (list n-per-class 1))) 0) 'float32)))
         (cons X y)))

     (define ds  (make-spiral 120))
     (define Xtr ((car ds) 'to dev))
     (define ytr ((cdr ds) 'to dev))

     ;; 64x64 evaluation mesh for live decision-boundary visualization
     (define G   64)
     (define g1  (tensor-linspace -1.25 1.25 G))
     (define gx  ((g1 'view (list 1 G)) 'expand (list G G)))
     (define gy  ((g1 'view (list G 1)) 'expand (list G G)))
     (define Xgrid ((tensor-to (tensor-stack (list (gx 'reshape (list (* G G)))
                                                   (gy 'reshape (list (* G G)))) 1) 'float32) 'to dev))

     (define net #f)
     (define opt #f)
     (define (init-model!)
       (setq net (Sequential (Linear 2 48) (Tanh) (Linear 48 48) (Tanh) (Linear 48 1)))
       (net 'to! dev)
       (setq opt (optim-adam (net 'parameters) (session-param 'lr 0.02))))
     (init-model!)
     (session-print! (format "Initialized Spiral MLP on remote device: ~a" dev)))

  ;; Cooperative step function executed on the remote machine
  '(lambda (step)
     (let ((lr (session-param 'lr 0.02))
           (wd (session-param 'weight-decay 0.0)))
       (opt 'set-lr! lr)
       (opt 'set-weight-decay! wd)
       (opt 'zero-grad!)
       (let* ((logits (net 'forward Xtr))
              (probs  (nn-sigmoid logits))
              (eps    1e-6)
              ;; Binary cross-entropy loss
              (loss   (- (tensor-mean (+ (* ytr (tensor-log (+ probs eps)))
                                         (* (- 1.0 ytr) (tensor-log (+ (- 1.0 probs) eps)))))))
              (preds  (tensor-where (> probs 0.5)
                                    (tensor-ones  (probs 'shape) 'dtype 'float32 'device dev)
                                    (tensor-zeros (probs 'shape) 'dtype 'float32 'device dev)))
              (acc    ((tensor-mean (tensor-where (= preds ytr)
                                                  (tensor-ones  (probs 'shape) 'dtype 'float32 'device dev)
                                                  (tensor-zeros (probs 'shape) 'dtype 'float32 'device dev))) 'item)))
         (loss 'backward!)
         (opt 'step!)
         (session-log! 'loss (loss 'item) 'accuracy acc)
         (when (or (= step 1) (= (modulo step 4) 0))
           (with-no-grad
             (lambda ()
               (let* ((pgrid ((nn-sigmoid (net 'forward Xgrid)) 'reshape (list G G))))
                 (session-frame! pgrid 'decision_boundary)))))
         (when (= (modulo step 25) 0)
           (session-print! (format "step ~a | loss=~a | acc=~a% | lr=~a"
                                   step (/ (round (* (loss 'item) 10000.0)) 10000.0)
                                   (/ (round (* acc 1000.0)) 10.0)
                                   (/ (round (* lr 100000.0)) 100000.0)))))))

  ;; Reset hook
  '(lambda ()
     (init-model!)
     (session-print! "Re-initialized remote MLP weights.")))

;; 3. Open Local Qt 6 Interactive Cluster Monitor!
(define mon (sess 'monitor 'title "LiTorch Remote GPU Training — Spiral MLP Monitor"
                           'cmap 'coolwarm 'log-y? #f 'block? #f))
(mon 'add-param-slider! 'lr "Learning Rate" 0.0005 0.08 0.02 'log? #t)
(mon 'add-param-slider! 'weight-decay "Weight Decay" 0.0 0.02 0.0)
(mon 'add-remote-button! "Halve Learning Rate"
  '(let ((nlr (* 0.5 (session-param 'lr 0.02))))
     (session-set-param! 'lr nlr)
     (session-print! (format "LR halved to ~a" nlr))))

(if *smoke-test?*
    (begin
      ;; Train 140 steps on the remote worker, update local UI, and save screenshot!
      (sess 'step! 140)
      (mon 'refresh! #t)
      ((Application) 'process-events)
      (mon 'save-screenshot! "/tmp/remote_session_demo.png")
      (display (format "[remote_session_demo] ~a | loss=~a | acc=~a\n"
                       (sess 'status)
                       (sess 'latest-metric 'loss)
                       (sess 'latest-metric 'accuracy)))
      (display "[remote_session_demo] Saved /tmp/remote_session_demo.png\n")
      (sess 'close))
    (begin
      (sess 'start! 'steps-per-tick 4 'interval-ms 30)
      (display "Monitor running! Control via Qt UI or press Ctrl+C / close window.\n")
      ((Application) 'run)
      (sess 'close)))
