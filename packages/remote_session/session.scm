;; ============================================================================
;; packages/remote_session/session.scm — RemoteSession Launcher & Stream Runtime
;; ============================================================================
;;
;; Launches and bootstraps a remote LiTorch interpreter over:
;;   - SSH (`'host "user@gpu-box"`, with optional `'workdir`, `'cmd`, `'gpu`,
;;          `'env`, `'setup`, `'port`, `'identity`, `'jump`, `'keepalive`,
;;          and `'slurm` HPC allocation options!)
;;   - Direct TCP (`'tcp "host" port` connecting to `litorch --serve port`)
;;   - Local subprocess (`'local` or default — identical API for local testing!)
;;
;; Installs a cooperative step-streaming runtime on the remote worker so heavy
;; GPU training or physics simulations stream metrics, PyTorch tensor frames,
;; and logs back to the local REPL & local Qt 6 monitor WITHOUT ever blocking
;; the local REPL or losing interactive control!

(import "remote")

(define (%rs-parse-kw opts)
  (let ((d (make-dict)))
    (let lp ((xs opts))
      (when (and (pair? xs) (pair? (cdr xs)))
        (dict-set! d (car xs) (cadr xs))
        (lp (cddr xs))))
    d))

(define (%rs-shell-quote s)
  ;; Single-quote wrap safe for POSIX sh
  (let ((n (string-length s)))
    (let lp ((i 0) (acc (list "'")))
      (if (>= i n)
          (string-join (reverse (cons "'" acc)) "")
          (let ((ch (string-ref s i)))
            (lp (+ i 1)
                (cons (if (eq? ch #\') "'\"'\"'" (substring s i (+ i 1))) acc)))))))

(define (%rs-build-ssh-cmd cfg)
  "Construct the remote shell command prefix (`setup`, `cd workdir`, `env`/`gpu`, `slurm srun`, `cmd`) for `remote-spawn-ssh`."
  (let* ((cmd     (dict-ref cfg 'cmd "litorch"))
         (workdir (dict-ref cfg 'workdir #f))
         (setup   (dict-ref cfg 'setup #f))
         (gpu     (dict-ref cfg 'gpu #f))
         (envs    (dict-ref cfg 'env '()))
         (slurm   (dict-ref cfg 'slurm #f))
         (parts   '()))
    (when (and setup (string? setup) (> (string-length setup) 0))
      (setq parts (append parts (list setup))))
    (when (and workdir (string? workdir) (> (string-length workdir) 0))
      (setq parts (append parts (list (string-append "cd " (%rs-shell-quote workdir))))))
    ;; Build environment prefix (GPU selection + custom env vars)
    (let ((env-strs '()))
      (when (not (eq? gpu #f))
        (let ((gs (format "~a" gpu)))
          (setq env-strs (append env-strs
                                 (list (string-append "CUDA_VISIBLE_DEVICES=" gs)
                                       (string-append "ZE_AFFINITY_MASK=" gs))))))
      (for-each
        (lambda (kv)
          (setq env-strs (append env-strs
                                 (list (string-append (format "~a" (car kv)) "="
                                                      (%rs-shell-quote (format "~a" (cdr kv))))))))
        envs)
      ;; Optional Slurm `srun` wrapper for HPC GPU clusters!
      (let* ((srun-prefix
              (if (and slurm (pair? slurm))
                  (let ((sp (list "srun" "--unbuffered")))
                    (for-each
                      (lambda (kv)
                        (let ((k (car kv)) (v (format "~a" (cdr kv))))
                          (cond
                            ((eq? k 'partition) (setq sp (append sp (list "-p" v))))
                            ((eq? k 'gres)      (setq sp (append sp (list (string-append "--gres=" v)))))
                            ((eq? k 'gpus)      (setq sp (append sp (list (string-append "--gpus=" v)))))
                            ((eq? k 'cpus)      (setq sp (append sp (list (string-append "--cpus-per-task=" v)))))
                            ((eq? k 'mem)       (setq sp (append sp (list (string-append "--mem=" v)))))
                            ((eq? k 'time)      (setq sp (append sp (list (string-append "--time=" v)))))
                            ((eq? k 'account)   (setq sp (append sp (list "-A" v))))
                            ((eq? k 'nodelist)  (setq sp (append sp (list "-w" v))))
                            ((eq? k 'qos)       (setq sp (append sp (list (string-append "--qos=" v))))))))
                      slurm)
                    (string-append (string-join sp " ") " "))
                  ""))
             (env-prefix (if (pair? env-strs) (string-append (string-join env-strs " ") " ") ""))
             (launch     (string-append env-prefix srun-prefix cmd)))
        (setq parts (append parts (list launch)))
        (string-join parts " && ")))))

(define (%rs-build-ssh-opts cfg)
  "Build ssh CLI flags (`-p`, `-i`, `-J`, `-o ServerAliveInterval=...`, plus extra `'ssh-opts`)."
  (let ((opts '())
        (port (dict-ref cfg 'port #f))
        (id   (dict-ref cfg 'identity #f))
        (jump (dict-ref cfg 'jump #f))
        (ka   (dict-ref cfg 'keepalive 30))
        (ext  (dict-ref cfg 'ssh-opts '())))
    (when port (setq opts (append opts (list "-p" (format "~a" port)))))
    (when id   (setq opts (append opts (list "-i" id))))
    (when jump (setq opts (append opts (list "-J" jump))))
    (when (and ka (> ka 0))
      (setq opts (append opts (list "-o" (format "ServerAliveInterval=~a" ka)
                                    "-o" "ServerAliveCountMax=4"))))
    (append opts ext)))

;; ==================== Remote Bootstrap Code (Injected on Connect) ====================

(define %rs-remote-bootstrap-code
  '(begin
     (define *%rs-step*      0)
     (define *%rs-done?*     #f)
     (define *%rs-step-fn*   #f)
     (define *%rs-reset-fn*  #f)
     (define *%rs-params*    (make-dict))
     (define *%rs-metrics*   '())
     (define *%rs-frames*    '())
     (define *%rs-logs*      '())

     (define (session-param name . rest)
       "Read live session parameter `name` (with optional default value)."
       (let ((k (if (symbol? name) name (string->symbol (format "~a" name)))))
         (if (dict-has? *%rs-params* k)
             (dict-ref *%rs-params* k)
             (if (pair? rest)
                 (begin (dict-set! *%rs-params* k (car rest)) (car rest))
                 #f))))

     (define (session-set-param! name val)
       "Set live session parameter `name` to `val`."
       (let ((k (if (symbol? name) name (string->symbol (format "~a" name)))))
         (dict-set! *%rs-params* k val)
         val))

     (define (session-log! . kvs)
       "Emit scalar metrics for the current step: `(session-log! 'loss 0.25 'acc 0.91)`."
       (let lp ((xs kvs))
         (when (and (pair? xs) (pair? (cdr xs)))
           (let* ((k (if (symbol? (car xs)) (car xs) (string->symbol (format "~a" (car xs)))))
                  (v (cadr xs))
                  (num (if (tensor? v) ((v 'detach) 'item) (* 1.0 v))))
             (setq *%rs-metrics* (cons (list k *%rs-step* num) *%rs-metrics*)))
           (lp (cddr xs))))
       #t)

     (define (session-frame! t . rest)
       "Emit a 2D `[H, W]` or `[H, W, 3]` / `[3, H, W]` PyTorch Tensor frame for live local rendering!
Automatically detaches & moves to CPU float32 so GPU tensors stream cleanly over RPC."
       (let* ((label (if (pair? rest)
                         (if (symbol? (car rest)) (car rest) (string->symbol (format "~a" (car rest))))
                         'frame))
              (td    (tensor-to (tensor-to (t 'detach) 'cpu) 'float32)))
         (setq *%rs-frames* (cons (cons label td) *%rs-frames*))
         #t))

     (define (session-print! msg)
       "Append a console log line to stream back to the local monitor/REPL."
       (setq *%rs-logs* (cons (format "~a" msg) *%rs-logs*))
       #t)

     (define (session-done!)
       "Mark the current remote training/simulation job as completed."
       (setq *%rs-done?* #t)
       #t)

     (define (session-register-step! step-fn . rest)
       "Register a cooperative job `(step-fn step-index)` (and optional `reset-fn`) on the remote worker!"
       (setq *%rs-step-fn*  step-fn
             *%rs-reset-fn* (if (pair? rest) (car rest) #f)
             *%rs-step*     0
             *%rs-done?*    #f
             *%rs-metrics*  '()
             *%rs-frames*   '()
             *%rs-logs*     '())
       #t)

     (define (%rs-reset-job!)
       (setq *%rs-step* 0 *%rs-done?* #f *%rs-metrics* '() *%rs-frames* '() *%rs-logs* '())
       (when *%rs-reset-fn* (*%rs-reset-fn*))
       (list *%rs-step* *%rs-done?* (reverse *%rs-metrics*) (reverse *%rs-frames*) (reverse *%rs-logs*) 0.0))

     (define (%rs-run-steps n)
       "Execute up to `n` cooperative job steps on the remote machine and return compact telemetry packet."
       (setq *%rs-metrics* '() *%rs-frames* '() *%rs-logs* '())
       (let ((t0 (time-ms))
             (ran 0))
         (when *%rs-step-fn*
           (let lp ((i 0))
             (when (and (< i n) (not *%rs-done?*))
               (setq *%rs-step* (+ *%rs-step* 1)
                     ran        (+ ran 1))
               (*%rs-step-fn* *%rs-step*)
               (lp (+ i 1)))))
         (let ((dt (max 0.001 (- (time-ms) t0)))
               ;; Keep only latest frame per label in a batch so bandwidth stays lean!
               (latest-frames '())
               (seen-labels   '()))
           (for-each
             (lambda (lf)
               (unless (memq (car lf) seen-labels)
                 (setq seen-labels   (cons (car lf) seen-labels)
                       latest-frames (cons lf latest-frames))))
             *%rs-frames*)
           (list *%rs-step* *%rs-done?* (reverse *%rs-metrics*) latest-frames (reverse *%rs-logs*) dt ran))))

     (define (%rs-probe-info)
       (let* ((cu?  (try (torch-cuda-available?) (catch _ #f)))
              (xp?  (try (torch-xpu-available?)  (catch _ #f)))
              (mp?  (try (torch-mps-available?)  (catch _ #f)))
              (dev  (cond (cu? "cuda") (xp? "xpu") (mp? "mps") (else "cpu"))))
         (list (cons 'device dev)
               (cons 'cuda? cu?)
               (cons 'xpu?  xp?)
               (cons 'mps?  mp?)
               (cons 'step  *%rs-step*)
               (cons 'has-job? (not (not *%rs-step-fn*))))))
     'ok))

;; ==================== RemoteSession Class ====================

(define-class RemoteSession ()
  "Managed remote LiTorch GPU/compute session controlled from a local REPL with real-time
local interactive graphics, streaming metrics, tensor frames, and live parameter tuning!

Constructors:
  (RemoteSession)                                          ; local subprocess worker
  (RemoteSession 'local)                                   ; explicit local subprocess worker
  (RemoteSession 'host \"user@gpu-box\" ['workdir \"...\"] ['cmd \"./litorch\"]
                 ['gpu 0] ['setup \"...\"] ['slurm '((partition . \"gpu\") (gres . \"gpu:1\"))])
  (RemoteSession 'tcp \"192.168.1.10\" 9999)                ; connect to `litorch --serve 9999`

Key Methods:
  - Remote code & data: `eval`, `exec`, `push!`, `pull`, `load-local-file!`, `upload-file!`, `download-file!`
  - Live parameters:    `set-param!`, `get-param`, `params`
  - Cooperative jobs:   `define-job!`, `step!`, `start!`, `pause!`, `resume!`, `stop!`, `reset!`, `poll!`
  - Streamed history:   `metrics`, `metric-names`, `metric-history`, `frames`, `latest-frame`, `logs`
  - Interactive UI:     `monitor` (opens local Qt 6 dashboard), `repl` (interactive remote sub-REPL)
  - Diagnostics:        `info`, `ping`, `status`, `alive?`, `close`"
  (fields
    (client #f)
    (conn-label "")
    (remote-info '())
    (state 'idle)             ; 'idle | 'running | 'paused | 'done | 'closed
    (in-flight? #f)           ; #t while an async `%rs-run-steps` RPC response is pending
    (cur-step 0)
    (max-steps #f)
    (steps-per-tick 1)
    (last-sps 0.0)            ; steps per second
    (last-rtt-ms 0.0)
    (metric-store #f)         ; dict: metric-sym -> reversed list of `(step . val)`
    (frame-store #f)          ; dict: frame-sym  -> latest float32 CPU Tensor
    (param-cache #f)          ; dict: param-sym  -> latest value
    (log-lines '())           ; recent console strings (newest first)
    (listeners '())           ; list of `(lambda (event-dict) ...)` hooks (e.g. Qt monitor!)
    (qt-timer #f)
    (monitor-obj #f))

  (constructor args
    (setq metric-store (make-dict)
          frame-store  (make-dict)
          param-cache  (make-dict)
          log-lines    '()
          listeners    '())
    (cond
      ((or (null? args) (and (= (length args) 1) (eq? (car args) 'local)))
       (setq client (RemoteLiTorch)))
      ((and (>= (length args) 3) (eq? (car args) 'tcp))
       (setq client (RemoteLiTorch 'connect (cadr args) (caddr args))))
      ((and (>= (length args) 3) (eq? (car args) 'connect))
       (setq client (RemoteLiTorch 'connect (cadr args) (caddr args))))
      (else
       (let* ((cfg  (%rs-parse-kw args))
              (host (dict-ref cfg 'host #f))
              (tcp  (dict-ref cfg 'tcp #f))
              (cmd  (dict-ref cfg 'cmd #f)))
         (cond
           (host
            (let ((rcmd  (%rs-build-ssh-cmd cfg))
                  (sopts (%rs-build-ssh-opts cfg)))
              (setq client (RemoteLiTorch 'host host 'cmd rcmd 'ssh-opts sopts))))
           (tcp
            (setq client (RemoteLiTorch 'connect (car tcp) (cadr tcp))))
           (cmd
            (setq client (RemoteLiTorch 'cmd cmd)))
           (else
            (setq client (RemoteLiTorch)))))))
    (setq conn-label (client 'label))
    ;; Bootstrap remote streaming helpers & probe device info
    (client 'eval %rs-remote-bootstrap-code)
    (setq last-rtt-ms (client 'ping)
          remote-info (client 'call '%rs-probe-info))
    (self '%append-log! (format "Connected to ~a (device=~a, rtt=~a ms)"
                                conn-label (self 'device) (/ (round (* last-rtt-ms 100.0)) 100.0))))

  ;; ---- Internal Sync & Telemetry Ingestion ----

  (method (%append-log! msg)
    (setq log-lines (cons msg log-lines))
    ;; Cap log buffer at 250 lines
    (when (> (length log-lines) 250)
      (let lp ((xs log-lines) (i 0) (acc '()))
        (if (or (null? xs) (>= i 200))
            (setq log-lines (reverse acc))
            (lp (cdr xs) (+ i 1) (cons (car xs) acc))))))

  (method (%notify! kind payload)
    (for-each (lambda (fn) (try (fn kind payload) (catch _ #f))) listeners))

  (method (%ingest-packet! pkt)
    "Ingest a `(step done? metrics frames logs dt-ms ran)` packet returned by remote `%rs-run-steps`."
    (when (and (pair? pkt) (>= (length pkt) 6))
      (let* ((st   (list-ref pkt 0))
             (dn?  (list-ref pkt 1))
             (ms   (list-ref pkt 2))
             (fs   (list-ref pkt 3))
             (ls   (list-ref pkt 4))
             (dt   (list-ref pkt 5))
             (ran  (if (>= (length pkt) 7) (list-ref pkt 6) 1)))
        (setq cur-step st)
        (when (> ran 0)
          (setq last-sps (/ (* 1000.0 ran) (max 0.1 (* 1.0 dt)))))
        ;; Record scalar metrics
        (for-each
          (lambda (m)
            (let* ((k    (list-ref m 0))
                   (step (list-ref m 1))
                   (val  (list-ref m 2))
                   (prev (dict-ref metric-store k '())))
              (dict-set! metric-store k (cons (cons step val) prev))))
          ms)
        ;; Record latest tensor frames
        (for-each
          (lambda (lf)
            (dict-set! frame-store (car lf) (cdr lf)))
          fs)
        ;; Record remote log messages
        (for-each (lambda (s) (self '%append-log! (format "[remote] ~a" s))) ls)
        (when (or dn? (and max-steps (>= cur-step max-steps)))
          (setq state 'done)
          (when qt-timer (qt-timer 'stop!))
          (self '%append-log! (format "Job finished at step ~a." cur-step)))
        (self '%notify! 'update pkt))))

  (method (%drain-inflight!)
    "If an async remote step batch is currently in flight, wait for and ingest it before issuing a synchronous RPC."
    (when in-flight?
      (let ((pkt (client 'recv)))
        (setq in-flight? #f)
        (self '%ingest-packet! pkt))))

  ;; ---- Diagnostics & Inspection ----

  (method (alive?) (and client (client 'alive?)))
  (method (label) conn-label)
  (method (state) state)
  (method (step) cur-step)
  (method (steps-per-sec) last-sps)
  (method (steps-per-tick) steps-per-tick)
  (method (set-steps-per-tick! n) (setq steps-per-tick (max 1 (inexact->exact (round n)))) self)
  (method (info) remote-info)
  (method (device)
    (let ((hit (assoc 'device remote-info)))
      (if hit (cdr hit) "cpu")))
  (method (ping)
    (self '%drain-inflight!)
    (setq last-rtt-ms (client 'ping))
    last-rtt-ms)
  (method (rtt-ms) last-rtt-ms)
  (method (on-update fn) (setq listeners (cons fn listeners)) self)

  (method (status)
    "Return a human-readable status summary string."
    (format "RemoteSession[~a | dev=~a | state=~a | step=~a | ~a steps/s | rtt=~a ms]"
            conn-label (self 'device) state cur-step
            (/ (round (* last-sps 10.0)) 10.0)
            (/ (round (* last-rtt-ms 10.0)) 10.0)))

  ;; ---- Synchronous Remote Code & Data Control (Safe Even While Job Runs!) ----

  (method (eval expr-or-str)
    "Evaluate `expr-or-str` on the remote machine (safely syncing any in-flight step batch first)."
    (self '%drain-inflight!)
    (client 'eval expr-or-str))

  (method (exec expr-or-str)
    "Evaluate `expr-or-str` on the remote machine and discard the return value."
    (self '%drain-inflight!)
    (client 'exec expr-or-str))

  (method (call fn-sym . args)
    "Call remote function `fn-sym` with binary-serialized arguments (including PyTorch Tensors)."
    (self '%drain-inflight!)
    (apply client 'call fn-sym args))

  (method (push! sym val)
    "Send a value (scalar, list, or PyTorch Tensor) to global variable `sym` on the remote machine."
    (self '%drain-inflight!)
    (let ((v (if (tensor? val) (tensor-to (val 'detach) 'cpu) val)))
      (client 'set! sym v)))

  (method (pull sym)
    "Fetch global variable `sym` (auto-converting remote GPU tensors to CPU cleanly) from the remote machine."
    (self '%drain-inflight!)
    (client 'eval `(let ((v ,sym)) (if (tensor? v) (tensor-to (v 'detach) 'cpu) v))))

  (method (import-remote lib-name)
    "Import a LiTorch library/package on the remote machine."
    (self 'eval (list 'import lib-name)))

  (method (load-local-file! local-path)
    "Read a local `.scm` file and evaluate its contents directly on the remote machine (no scp required!)."
    (let ((src (read-file local-path)))
      (self 'eval (string-append "(begin\n" src "\n'loaded)"))))

  (method (upload-file! local-path remote-path)
    "Copy a local file directly to `remote-path` on the remote machine over the RPC stream."
    (let ((content (read-file local-path)))
      (self 'call 'write-file remote-path content)
      (self '%append-log! (format "Uploaded ~a -> ~a (~a bytes)" local-path remote-path (string-length content)))
      #t))

  (method (download-file! remote-path local-path)
    "Download `remote-path` from the remote machine to `local-path` over the RPC stream."
    (let ((content (self 'call 'read-file remote-path)))
      (write-file local-path content)
      (self '%append-log! (format "Downloaded ~a -> ~a (~a bytes)" remote-path local-path (string-length content)))
      #t))

  ;; ---- Live Hyperparameter / Simulation Parameter Control ----

  (method (set-param! name val)
    "Live-update remote session parameter `name` to `val` (immediately takes effect on the next step!)."
    (let ((k (if (symbol? name) name (string->symbol (format "~a" name)))))
      (dict-set! param-cache k val)
      (self 'call 'session-set-param! k val)
      (self '%notify! 'param (cons k val))
      val))

  (method (get-param name . rest)
    (let ((k (if (symbol? name) name (string->symbol (format "~a" name)))))
      (if (dict-has? param-cache k)
          (dict-ref param-cache k)
          (let ((v (apply self 'call 'session-param k rest)))
            (dict-set! param-cache k v)
            v))))

  ;; ---- Cooperative Job Registration & Non-Blocking Stepping ----

  (method (define-job! setup-expr step-lambda-expr . rest)
    "Install a remote training or simulation job in one call!
`setup-expr` is evaluated once on the remote machine (define model/state/optimizer).
`step-lambda-expr` is a quoted `(lambda (step) ...)` executed on each step (use `session-log!`, `session-frame!`, `session-param`).
Optional 3rd arg `reset-lambda-expr` is called when Reset is clicked."
    (self 'pause!)
    (self '%drain-inflight!)
    (setq metric-store (make-dict) frame-store (make-dict) cur-step 0 state 'idle)
    (when setup-expr (client 'eval setup-expr))
    (if (pair? rest)
        (client 'eval (list 'session-register-step! step-lambda-expr (car rest)))
        (client 'eval (list 'session-register-step! step-lambda-expr)))
    (self '%append-log! "Registered remote job.")
    (self '%notify! 'reset #t)
    self)

  (method (step! . rest)
    "Synchronously advance the remote job by `n` steps (default `steps-per-tick`) and ingest metrics/frames."
    (let ((n (if (pair? rest) (car rest) steps-per-tick)))
      (self '%drain-inflight!)
      (let ((pkt (client 'call '%rs-run-steps n)))
        (self '%ingest-packet! pkt)
        pkt)))

  (method (poll!)
    "Non-blocking pump: if an async step batch finished, ingest it; if running, dispatch the next batch!"
    (when (and in-flight? (client 'ready? 0))
      (let ((pkt (client 'recv)))
        (setq in-flight? #f)
        (self '%ingest-packet! pkt)))
    (when (and (eq? state 'running) (not in-flight?))
      (client 'send-call '%rs-run-steps steps-per-tick)
      (setq in-flight? #t))
    cur-step)

  (method (start! . opts)
    "Start non-blocking remote execution driven by a Qt 6 `Timer` (keeping the local REPL & GUI 100% live!).
Options: `'steps-per-tick 1`, `'interval-ms 25`, `'max-steps #f`."
    (let* ((cfg (if (pair? opts) (%rs-parse-kw opts) (make-dict)))
           (spt (dict-ref cfg 'steps-per-tick steps-per-tick))
           (ms  (dict-ref cfg 'interval-ms 25))
           (mx  (dict-ref cfg 'max-steps max-steps)))
      (setq steps-per-tick spt max-steps mx state 'running)
      ;; Ensure Qt Timer exists for non-blocking background pumping
      (unless qt-timer
        (try (begin (unless (try (class? Timer) (catch _ #f)) (import "gui"))
                    (setq qt-timer (Timer))
                    (qt-timer 'on-timeout (lambda () (self 'poll!))))
             (catch _ #f)))
      (when qt-timer (qt-timer 'start! ms))
      (self 'poll!)
      (self '%notify! 'state state)
      self))

  (method (pause!)
    "Pause background stepping (completing any in-flight batch cleanly)."
    (when (eq? state 'running)
      (setq state 'paused)
      (when qt-timer (qt-timer 'stop!))
      (self '%drain-inflight!)
      (self '%notify! 'state state))
    self)

  (method (resume!)
    "Resume a paused remote job."
    (when (or (eq? state 'paused) (eq? state 'idle))
      (self 'start!))
    self)

  (method (stop!)
    "Stop background stepping and mark idle."
    (when qt-timer (qt-timer 'stop!))
    (self '%drain-inflight!)
    (setq state 'idle)
    (self '%notify! 'state state)
    self)

  (method (reset!)
    "Reset remote job state and clear local metric/frame history."
    (self 'stop!)
    (setq metric-store (make-dict) frame-store (make-dict) cur-step 0 state 'idle)
    (let ((pkt (client 'call '%rs-reset-job!)))
      (self '%ingest-packet! pkt))
    (self '%append-log! "Remote job reset.")
    (self '%notify! 'reset #t)
    self)

  ;; ---- Streamed Metrics, Frames & Logs Accessors ----

  (method (metric-names)
    (map (lambda (k) (if (symbol? k) k (string->symbol k))) (dict-keys metric-store)))
  (method (metric-history name)
    "Return chronological list of `(step . val)` pairs for metric `name`."
    (let ((k (if (symbol? name) name (string->symbol (format "~a" name)))))
      (reverse (dict-ref metric-store k '()))))
  (method (latest-metric name)
    (let* ((k  (if (symbol? name) name (string->symbol (format "~a" name))))
           (xs (dict-ref metric-store k '())))
      (if (pair? xs) (cdar xs) #f)))
  (method (frame-names)
    (map (lambda (k) (if (symbol? k) k (string->symbol k))) (dict-keys frame-store)))
  (method (latest-frame . rest)
    (let ((k (if (pair? rest)
                 (if (symbol? (car rest)) (car rest) (string->symbol (format "~a" (car rest))))
                 (let ((ks (dict-keys frame-store))) (if (pair? ks) (car ks) 'frame)))))
      (dict-ref frame-store k #f)))
  (method (logs) (reverse log-lines))

  ;; ---- Interactive Local Qt 6 Monitor & Remote Sub-REPL ----

  (method (monitor . opts)
    "Open the local Qt 6 Interactive Cluster Monitor dashboard attached to this session!"
    (unless (and monitor-obj (monitor-obj 'open?))
      (setq monitor-obj (apply RemoteMonitor self opts)))
    monitor-obj)

  (method (repl)
    "Enter an interactive remote sub-REPL (`remote@host>`) right in your terminal!
Special commands: `:q` / `:local` (exit to local REPL), `:status`, `:step [n]`, `:ping`."
    (display (format "Entering remote REPL for ~a (type :q to return to local REPL)\n" conn-label))
    (let loop ()
      (display (format "remote[~a]> " (self 'device)))
      (let ((line (read-line)))
        (cond
          ((or (not (string? line)) (string=? line ":q") (string=? line ":local") (string=? line ":quit"))
           (display "Returned to local REPL.\n")
           #t)
          ((string=? line "") (loop))
          ((string=? line ":status")
           (display (self 'status)) (newline) (loop))
          ((string=? line ":ping")
           (display (format "RTT: ~a ms\n" (self 'ping))) (loop))
          ((string=? line ":step")
           (self 'step! 1)
           (display (self 'status)) (newline) (loop))
          (else
           (try
             (let ((res (self 'eval line)))
               (display "=> ") (display res) (newline))
             (catch e
               (display (format "Remote error: ~a\n" e))))
           (loop))))))

  (method (close)
    "Stop timers, close monitor window if open, and shut down remote worker gracefully."
    (when qt-timer (qt-timer 'stop!) (setq qt-timer #f))
    (when monitor-obj (try (monitor-obj 'close!) (catch _ #f)) (setq monitor-obj #f))
    (when (and client (client 'alive?))
      (try (self '%drain-inflight!) (catch _ #f))
      (client 'close))
    (setq state 'closed)
    #t))

;; ==================== Multi-Node Cluster Helper ====================

(define (connect-cluster hosts . opts)
  "Launch a list of `RemoteSession` objects across multiple SSH hosts in a cluster!"
  (map (lambda (h) (apply RemoteSession 'host h opts)) hosts))
