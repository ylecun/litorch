;; ============================================================================
;; tests/test_remote_session.scm — Automated Test Suite for `packages/remote_session`
;; ============================================================================

(import "remote_session" as 'rs)

(define *tests-passed* 0)
(define *tests-failed* 0)

(define (assert-true msg cond)
  (if cond
      (setq *tests-passed* (+ *tests-passed* 1))
      (begin
        (setq *tests-failed* (+ *tests-failed* 1))
        (display (format "  FAIL: ~a\n" msg)))))

(define (assert-eq msg expected actual)
  (assert-true (format "~a (expected ~a, got ~a)" msg expected actual)
               (equal? expected actual)))

(define (string-contains? hay needle)
  (let ((nh (string-length hay)) (nn (string-length needle)))
    (if (> nn nh) #f
        (let lp ((i 0))
          (cond ((> (+ i nn) nh) #f)
                ((string=? (substring hay i (+ i nn)) needle) #t)
                (else (lp (+ i 1))))))))

(display "=== Testing packages/remote_session (Remote GPU Session + Local UI) ===\n")

;; ---- 1. SSH & Slurm Launch Command Builders ----
(display "[1/5] SSH, GPU env & Slurm HPC command builder...\n")
(let* ((cfg  (rs.%rs-parse-kw
               (list 'cmd "./litorch" 'workdir "/scratch/exp" 'gpu 1
                     'setup "module load cuda"
                     'env '(("OMP_NUM_THREADS" . "8"))
                     'slurm '((partition . "gpu") (gres . "gpu:1") (cpus . 8) (mem . "32G"))
                     'port 2222 'identity "~/.ssh/id_gpu" 'jump "user@bastion" 'keepalive 20)))
       (cmd  (rs.%rs-build-ssh-cmd cfg))
       (opts (rs.%rs-build-ssh-opts cfg)))
  (assert-true "ssh cmd has setup"         (string-contains? cmd "module load cuda"))
  (assert-true "ssh cmd has cd workdir"    (string-contains? cmd "cd '/scratch/exp'"))
  (assert-true "ssh cmd sets CUDA GPU"     (string-contains? cmd "CUDA_VISIBLE_DEVICES=1"))
  (assert-true "ssh cmd sets OMP env"      (string-contains? cmd "OMP_NUM_THREADS='8'"))
  (assert-true "ssh cmd wraps srun"        (string-contains? cmd "srun --unbuffered -p gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G ./litorch"))
  (assert-true "ssh opts has -p 2222"      (and (member "-p" opts) (member "2222" opts) #t))
  (assert-true "ssh opts has -J bastion"   (and (member "-J" opts) (member "user@bastion" opts) #t))
  (assert-true "ssh opts has -i key"       (and (member "-i" opts) (member "~/.ssh/id_gpu" opts) #t))
  (assert-true "ssh opts has keepalive"    (and (member "ServerAliveInterval=20" opts) #t)))

;; ---- 2. Live RemoteSession Connection, RPC, Tensor Push/Pull & File Transfer ----
(display "[2/5] RemoteSession connection, device probe, tensor push/pull & file transfer...\n")
(define sess (rs.connect 'local))
(assert-true "session is alive"            (sess 'alive?))
(assert-true "remote device probed"        (string? (sess 'device)))
(assert-true "ping returns finite ms >= 0" (>= (sess 'ping) 0.0))
(assert-eq   "remote eval arithmetic"      42 (sess 'eval '(+ 20 22)))

;; Binary Tensor push & pull round-trip
(let* ((T-in  (tensor '((1.5 -2.25) (3.0 4.75)) 'dtype 'float64))
       (_     (sess 'push! 'remote-mat T-in))
       (T-out (sess 'eval '(tensor-matmul remote-mat (tensor-eye 2 'dtype 'float64))))
       (diff  (((tensor-abs (- T-in T-out)) 'max) 'item)))
  (assert-true "binary tensor push/eval/pull exact" (< diff 1e-12)))

;; File upload, remote eval via load-local-file!, and download
(write-file "/tmp/test_rs_local_script.scm" "(define remote-loaded-val (* 7 9))\n")
(sess 'load-local-file! "/tmp/test_rs_local_script.scm")
(assert-eq "load-local-file! evaluated on remote" 63 (sess 'pull 'remote-loaded-val))
(sess 'upload-file! "/tmp/test_rs_local_script.scm" "/tmp/test_rs_remote_copy.scm")
(sess 'download-file! "/tmp/test_rs_remote_copy.scm" "/tmp/test_rs_downloaded.scm")
(assert-eq "upload + download file round-trip exact"
           (read-file "/tmp/test_rs_local_script.scm")
           (read-file "/tmp/test_rs_downloaded.scm"))

;; ---- 3. Cooperative Job Stepping, Live Params, Metrics & Tensor Frame Streaming ----
(display "[3/5] Cooperative remote job, live params, metric & 2D tensor frame streaming...\n")
(sess 'define-job!
  '(begin
     (define sim-phase 0.0)
     (define gx (tensor-linspace -3.0 3.0 24))
     (define Xg ((gx 'view '(1 24)) 'expand '(24 24)))
     (define Yg ((gx 'view '(24 1)) 'expand '(24 24)))
     (define R  (sqrt (+ (* Xg Xg) (* Yg Yg) 1e-6))))
  '(lambda (step)
     (let* ((speed (session-param 'speed 0.25))
            (decay (session-param 'decay 0.05))
            (_     (setq sim-phase (+ sim-phase speed)))
            (loss  (+ (* 2.0 (exp (* (- decay) step))) 0.01))
            (acc   (- 1.0 (* 0.45 (exp (* -0.08 step)))))
            (field (cos (- (* 2.0 R) sim-phase))))
       (session-log! 'loss loss 'acc acc)
       (session-frame! field 'wave)
       (when (= (modulo step 5) 0)
         (session-print! (format "step=~a loss=~a" step loss)))))
  '(lambda ()
     (setq sim-phase 0.0)))

(sess 'set-param! 'speed 0.4)
(assert-eq "live param synced on remote" 0.4 (sess 'get-param 'speed))

(sess 'step! 12)
(assert-eq   "step counter reached 12"   12 (sess 'step))
(assert-true "metric 'loss streamed"     (not (not (memq 'loss (sess 'metric-names)))))
(assert-true "metric 'acc streamed"      (not (not (memq 'acc  (sess 'metric-names)))))
(assert-eq   "12 loss points recorded"   12 (length (sess 'metric-history 'loss)))
(assert-true "loss decreased over steps" (< (sess 'latest-metric 'loss) (cdar (sess 'metric-history 'loss))))
(let ((wf (sess 'latest-frame 'wave)))
  (assert-true "2D frame tensor streamed" (tensor? wf))
  (assert-eq   "frame shape [24 24]"      '(24 24) (wf 'shape)))
(assert-true "remote console logs arrived" (> (length (sess 'logs)) 1))

;; ---- 4. Non-Blocking Background Streaming + Mid-Flight Local REPL Eval ----
(display "[4/5] Non-blocking background streaming + safe mid-flight REPL eval...\n")
(sess 'start! 'steps-per-tick 2 'interval-ms 15 'max-steps 30)
(assert-eq "state is running" 'running (sess 'state))
;; Calling `eval` while an async batch is in-flight must drain cleanly with zero protocol desync!
(assert-eq "mid-flight sync eval works cleanly" 100 (sess 'eval '(* 10 10)))
(sess 'pause!)
(assert-eq "state is paused" 'paused (sess 'state))
(sess 'reset!)
(assert-eq "reset restores step 0" 0 (sess 'step))

;; ---- 5. Local Qt 6 Interactive Monitor Dashboard ----
(display "[5/5] Local Qt 6 RemoteMonitor dashboard, live sliders & screenshot...\n")
(sess 'step! 15)
(let ((mon (sess 'monitor 'title "Remote Session Unit Test" 'cmap 'inferno 'log-y? #t 'block? #f)))
  (assert-true "monitor opened" (mon 'open?))
  (mon 'add-param-slider! 'speed "Wave Speed" 0.05 1.5 0.35)
  (mon 'add-param-checkbox! 'freeze "Freeze Field" #f)
  (mon 'add-remote-button! "Boost Speed" '(session-set-param! 'speed 0.9))
  (sess 'step! 5)
  (mon 'refresh! #t)
  ((Application) 'process-events)
  (mon 'save-screenshot! "/tmp/test_remote_session_mon.png")
  (let ((raw (read-file "/tmp/test_remote_session_mon.png")))
    (assert-true "monitor screenshot non-empty PNG" (> (string-length raw) 5000)))
  (mon 'close!)
  (assert-true "monitor closed cleanly" (not (mon 'open?))))

(sess 'close)
(assert-true "session closed cleanly" (not (sess 'alive?)))

(display (format "\n=== Remote Session Tests Complete: ~a passed, ~a failed ===\n" *tests-passed* *tests-failed*))
(when (> *tests-failed* 0)
  (error "test_remote_session: failures detected"))
