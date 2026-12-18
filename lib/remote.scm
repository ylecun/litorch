;; ============================================================================
;; LiTorch Remote Interpreter & Parallel RPC Library (`lib/remote.scm`)
;; ============================================================================
;;
;; Inspired by Lush's `RemoteLush` (`remote-lush`), upgraded with a binary wire
;; protocol that streams PyTorch `Tensor`s natively with exact bit fidelity.
;;
;; Load with:
;;   (import "remote")
;;
;; Quick start:
;;   (define r (RemoteLiTorch))                         ; local child process
;;   (r 'eval '(+ 1 2 3))                               ; => 6
;;   (r 'eval `(tensor-matmul ,(tensor-randn '(4 4)) ,(tensor-eye 4)))
;;   (r 'set! 'x (tensor-ones '(3 3)))
;;   (r 'get 'x)
;;   (r 'close)
;;
;; Over SSH (remote machine):
;;   (define gpu (RemoteLiTorch 'host "user@gpu-box" 'cmd "/path/to/litorch"))
;;
;; Over TCP (connecting to `litorch --serve 9999`):
;;   (define srv (RemoteLiTorch 'connect "192.168.1.10" 9999))
;;
;; Parallel worker pool:
;;   (define pool (WorkerPool 4))
;;   (pool 'broadcast '(define (sq x) (* x x)))
;;   (pool 'pmap 'sq '(1 2 3 4 5 6 7 8))                ; => (1 4 9 16 25 36 49 64)
;;   (pool 'close)

(define (%remote-parse-opts args defaults)
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs args))
      (when (not (null? xs))
        (when (null? (cdr xs))
          (error "RemoteLiTorch option missing value:" (car xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

;; ============================================================================
;; RemoteLiTorch — Lush-Style Remote Interpreter Client
;; ============================================================================

(define-class RemoteLiTorch ()
  "Lush-style remote LiTorch interpreter handle supporting binary RPC and PyTorch Tensor transfer.

Constructors:
  (RemoteLiTorch)                                      ; spawn local child `litorch --worker`
  (RemoteLiTorch 'cmd \"/path/to/litorch\")              ; local worker with custom executable
  (RemoteLiTorch 'host \"user@box\" ['cmd \"litorch\"] ['ssh-opts '(\"-p\" \"2222\")]) ; SSH worker
  (RemoteLiTorch 'connect \"host\" port)                 ; connect to TCP `litorch --serve port`

Methods:
  (r 'eval expr-or-str)           ; synchronous remote eval (supports embedded Tensors via quasiquote!)
  (r 'exec expr-or-str)           ; synchronous remote eval discarding return value
  (r 'set! 'sym val)              ; bind global variable on remote (including Tensors)
  (r 'get 'sym)                   ; fetch global variable from remote
  (r 'call 'fn arg1 ...)          ; call remote function with binary-serialized args
  (r 'load \"lib-or-file\")        ; load a library/file on the remote interpreter
  (r 'send-eval expr-or-str)      ; asynchronous non-blocking eval dispatch
  (r 'send-call 'fn arg1 ...)     ; asynchronous non-blocking call dispatch
  (r 'ready? [timeout-ms=0])      ; non-blocking poll check for pending response
  (r 'recv)                       ; receive next async response
  (r 'ping)                       ; measure round-trip latency in milliseconds
  (r 'alive?) / (r 'label) / (r 'close)"
  (fields conn)

  (constructor args
    (cond
      ((null? args)
       (setq conn (remote-spawn-local)))
      ((and (>= (length args) 3) (eq? (car args) 'connect))
       (setq conn (remote-connect (cadr args) (caddr args))))
      (else
       (let* ((cfg      (%remote-parse-opts args '((host . #f) (cmd . #f) (args . ()) (ssh-opts . ()))))
              (host     (dict-ref cfg 'host #f))
              (cmd      (dict-ref cfg 'cmd #f))
              (xargs    (dict-ref cfg 'args '()))
              (ssh-opts (dict-ref cfg 'ssh-opts '())))
         (if host
             (setq conn (remote-spawn-ssh host (if cmd cmd "litorch") ssh-opts))
             (setq conn (if cmd
                            (remote-spawn-local cmd xargs)
                            (remote-spawn-local))))))))

  (method (alive?)
    "Return #t if the remote connection is open."
    (remote-alive? conn))

  (method (label)
    "Return a human-readable connection label (e.g. \"local:...\", \"ssh:host\", \"127.0.0.1:9999\")."
    (remote-label conn))

  (method (close)
    "Gracefully shut down the remote worker/connection and reap local child process."
    (remote-close! conn)
    #t)

  ;; ---- Asynchronous Dispatch & Receive ----
  (method (send-eval expr-or-str)
    "Send an eval request asynchronously without waiting for the response."
    (remote-send-eval! conn expr-or-str)
    self)

  (method (send-set! sym val)
    "Send a global variable binding asynchronously."
    (remote-send-set! conn sym val)
    self)

  (method (send-get! sym)
    "Send a global variable fetch asynchronously."
    (remote-send-get! conn sym)
    self)

  (method (send-call fn-sym . args)
    "Send a remote function call asynchronously."
    (remote-send-call! conn fn-sym args)
    self)

  (method (ready? . rest)
    "Return #t if an async response is ready to read (optional timeout-ms, default 0)."
    (if (null? rest)
        (remote-ready? conn 0)
        (remote-ready? conn (car rest))))

  (method (recv)
    "Block until the next async response arrives and return its decoded value."
    (remote-recv! conn))

  ;; ---- Synchronous RPC ----
  (method (eval expr-or-str)
    "Evaluate `expr-or-str` synchronously on the remote interpreter and return the result."
    (remote-send-eval! conn expr-or-str)
    (remote-recv! conn))

  (method (exec expr-or-str)
    "Evaluate `expr-or-str` synchronously on the remote interpreter, returning `#<void>` (Lush-style)."
    (remote-send-eval! conn expr-or-str)
    (remote-recv! conn)
    (when #f #f))

  (method (set! sym val)
    "Bind global symbol `sym` to `val` (including PyTorch Tensors) on the remote interpreter."
    (remote-send-set! conn sym val)
    (remote-recv! conn))

  (method (get sym)
    "Fetch global symbol `sym` from the remote interpreter."
    (remote-send-get! conn sym)
    (remote-recv! conn))

  (method (call fn-sym . args)
    "Call remote function `fn-sym` with binary-serialized arguments and return the result."
    (remote-send-call! conn fn-sym args)
    (remote-recv! conn))

  (method (load path)
    "Load Scheme file or library `path` on the remote interpreter using its `*load-path*`."
    (self 'eval (list 'load path)))

  (method (import path)
    "Load-once (`import`/`libload`) library `path` on the remote interpreter."
    (self 'eval (list 'import path)))

  (method (ping)
    "Measure RPC round-trip latency in milliseconds."
    (let ((t0 (time-ms)))
      (remote-send-ping! conn)
      (let ((pong (remote-recv! conn)))
        (unless (eq? pong 'pong)
          (error "RemoteLiTorch.ping: unexpected reply" pong))
        (- (time-ms) t0)))))

;; Alias matching Lush naming convention (`remote-lush` -> `remote-litorch`)
(define remote-litorch RemoteLiTorch
  "Lush-style constructor alias for `RemoteLiTorch`.")

;; ============================================================================
;; WorkerPool — Parallel Multi-Process / Multi-Machine Worker Pool
;; ============================================================================

(define-class WorkerPool ()
  "Parallel pool of `RemoteLiTorch` workers (local processes, SSH hosts, or TCP endpoints).

Usage:
  (define pool (WorkerPool 4))                             ; 4 local worker processes
  (define pool (WorkerPool 'hosts '(\"gpu1\" \"gpu2\")))     ; remote SSH cluster
  (define pool (WorkerPool 'workers (list r1 r2)))         ; wrap existing RemoteLiTorch handles

Methods:
  (pool 'size)                          ; number of workers
  (pool 'worker i)                      ; get worker handle i
  (pool 'broadcast expr-or-str)         ; evaluate expr on all workers in parallel, return list of results
  (pool 'import \"nnlib\")               ; import a library on all workers in parallel
  (pool 'scatter-call 'fn args-list)    ; call fn on worker i with (list-ref args-list i) in parallel
  (pool 'pmap 'fn items)                ; parallel map over arbitrary-length item list
  (pool 'close)                         ; shut down all workers cleanly"
  (fields (workers '()))

  (constructor args
    (cond
      ((and (= (length args) 1) (integer? (car args)))
       (let ((n (car args)))
         (setq workers
               (let loop ((i 0) (acc '()))
                 (if (>= i n)
                     (reverse acc)
                     (loop (+ i 1) (cons (RemoteLiTorch) acc)))))))
      ((and (>= (length args) 2) (eq? (car args) 'workers))
       (setq workers (cadr args)))
      ((and (>= (length args) 2) (eq? (car args) 'hosts))
       (let* ((hosts    (cadr args))
              (cfg      (%remote-parse-opts (cddr args) '((cmd . "litorch") (ssh-opts . ()))))
              (cmd      (dict-ref cfg 'cmd "litorch"))
              (ssh-opts (dict-ref cfg 'ssh-opts '())))
         (setq workers
               (map (lambda (h) (RemoteLiTorch 'host h 'cmd cmd 'ssh-opts ssh-opts)) hosts))))
      (else
       (error "WorkerPool: expected (WorkerPool n), (WorkerPool 'hosts '(...)), or (WorkerPool 'workers '(...))"))))

  (method (size) (length workers))
  (method (worker i) (list-ref workers i))
  (method (all-workers) workers)

  (method (broadcast expr-or-str)
    "Send `expr-or-str` to every worker in parallel and return the list of results."
    (for-each (lambda (w) (w 'send-eval expr-or-str)) workers)
    (map (lambda (w) (w 'recv)) workers))

  (method (import path)
    "Import library `path` on all workers in parallel."
    (self 'broadcast (list 'import path)))

  (method (scatter-call fn-sym per-worker-args)
    "Invoke `fn-sym` in parallel across workers where worker i receives `(list-ref per-worker-args i)` as its argument list."
    (let loop ((ws workers) (as per-worker-args))
      (when (and (pair? ws) (pair? as))
        (remote-send-call! (field (car ws) 'conn) fn-sym (car as))
        (loop (cdr ws) (cdr as))))
    (let loop ((ws workers) (as per-worker-args) (acc '()))
      (if (or (null? ws) (null? as))
          (reverse acc)
          (loop (cdr ws) (cdr as) (cons ((car ws) 'recv) acc)))))

  (method (pmap fn-sym items)
    "Parallel map: distribute `items` across all workers in chunks and collect results in original order."
    (let ((nw (length workers)))
      (when (= nw 0) (error "WorkerPool.pmap: pool has 0 workers"))
      (let loop ((rest items) (acc '()))
        (if (null? rest)
            (reverse acc)
            ;; Dispatch up to nw items in parallel
            (let dispatch ((ws workers) (xs rest) (active '()))
              (if (or (null? ws) (null? xs))
                  (let ((batch-res (map (lambda (w) (w 'recv)) (reverse active))))
                    (loop xs (append (reverse batch-res) acc)))
                  (begin
                    ((car ws) 'send-call fn-sym (car xs))
                    (dispatch (cdr ws) (cdr xs) (cons (car ws) active)))))))))

  (method (set-all! sym val)
    "Broadcast binding `sym = val` (including PyTorch Tensors) to every worker in parallel."
    (for-each (lambda (w) (remote-send-set! (field w 'conn) sym val)) workers)
    (for-each (lambda (w) (w 'recv)) workers)
    #t)

  (method (all-gather sym)
    "Gather global symbol `sym` from every worker in parallel, returning a list of values."
    (for-each (lambda (w) (remote-send-get! (field w 'conn) sym)) workers)
    (map (lambda (w) (w 'recv)) workers))

  (method (all-reduce-tensors tensors . rest)
    "Reduce a list of per-worker Tensors (or lists of Tensors) via `'mean` (default) or `'sum`."
    (let* ((op (if (pair? rest) (car rest) 'mean))
           (nw (length tensors)))
      (when (= nw 0) (error "WorkerPool.all-reduce-tensors: empty list"))
      (let ((reduce-one
              (lambda (ts)
                (let loop ((xs (cdr ts)) (acc ((car ts) 'clone)))
                  (if (null? xs)
                      (if (eq? op 'mean) (/ acc (* 1.0 nw)) acc)
                      (loop (cdr xs) (+ acc (car xs))))))))
        (if (pair? (car tensors))
            (let ((nparams (length (car tensors))))
              (let loop ((i 0) (acc '()))
                (if (>= i nparams)
                    (reverse acc)
                    (loop (+ i 1)
                          (cons (reduce-one (map (lambda (lst) (list-ref lst i)) tensors)) acc)))))
            (reduce-one tensors)))))

  (method (all-reduce! sym . rest)
    "Collective all-reduce: gather Tensor (or list of Tensors) bound to `sym` across all workers,
reduce via `'mean` (default) or `'sum`, and broadcast the reduced result back to `sym` on every worker."
    (let* ((op      (if (pair? rest) (car rest) 'mean))
           (vals    (self 'all-gather sym))
           (reduced (self 'all-reduce-tensors vals op)))
      (self 'set-all! sym reduced)
      reduced))

  (method (close)
    "Gracefully close all workers in the pool."
    (for-each (lambda (w) (w 'close)) workers)
    #t))
