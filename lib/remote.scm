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
;; Non-blocking futures:
;;   (define f1 (r 'async-eval '(+ 10 20)))             ; or (async-eval r '(+ 10 20))
;;   (define f2 (r 'async-call 'sq 7))                  ; pipelined on same connection
;;   (f1 'done?)                                        ; non-blocking poll
;;   (await (list f1 f2))                               ; => (30 49)
;;
;; Over SSH (remote machine):
;;   (define gpu (RemoteLiTorch 'host "user@gpu-box" 'cmd "/path/to/litorch"))
;;
;; Over TCP (connecting to `litorch --serve 9999`):
;;   (define srv (RemoteLiTorch 'connect "192.168.1.10" 9999))
;;
;; Parallel worker pool (dynamic ready-polling load balancing):
;;   (define pool (WorkerPool 4))
;;   (pool 'broadcast '(define (sq x) (* x x)))
;;   (pool 'pmap 'sq '(1 2 3 4 5 6 7 8))                ; => (1 4 9 16 25 36 49 64)
;;   (define pf (pool 'pmap-async 'sq '(1 2 3 4)))      ; non-blocking PoolFuture
;;   (await pf)                                         ; => (1 4 9 16)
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
;; RemoteFuture — Non-Blocking Async RPC Future (FIFO-Safe Pipelining)
;; ============================================================================

(define-class RemoteFuture ()
  "First-class non-blocking future returned by `(r 'async-eval ...)`, `(r 'async-call ...)`,
`(pool 'submit-eval ...)`, or `(pool 'submit-call ...)`.
Supports pipelined requests on the same connection in FIFO order without corrupting the wire stream.

Methods:
  (f 'done?)              ; non-blocking check (pumps ready frames eagerly)
  (f 'wait [timeout-ms])  ; wait up to timeout-ms (default: block until done), returns #t/#f
  (f 'result) / (f 'await); block until resolved and return value (re-throws remote error if failed)
  (f 'error?)             ; #t if resolved with a remote error"
  (fields remote (resolved? #f) (failed? #f) (val #f))

  (constructor (rem)
    (setq remote rem))

  (method (complete! v)
    (setq resolved? #t failed? #f val v)
    self)

  (method (fail! err)
    (setq resolved? #t failed? #t val err)
    self)

  (method (done?)
    "Return #t if this future has completed (performs a 0ms non-blocking poll on its connection)."
    (unless resolved?
      (remote 'poll-pending! 0))
    resolved?)

  (method (wait . rest)
    "Wait until this future completes (optional timeout-ms; omits/negative waits indefinitely).
Returns `#t` if completed, `#f` on timeout."
    (let ((timeout-ms (if (pair? rest) (car rest) -1)))
      (cond
        (resolved? #t)
        ((< timeout-ms 0)
         (remote 'resolve-until! self)
         #t)
        (else
         (let ((deadline (+ (time-ms) timeout-ms)))
           (let loop ()
             (remote 'poll-pending! 0)
             (cond
               (resolved? #t)
               ((>= (time-ms) deadline) #f)
               (else
                (let ((rem-ms (max 1 (min 5 (inexact->exact (floor (- deadline (time-ms))))))))
                  (remote 'poll-pending! rem-ms)
                  (if resolved? #t (loop)))))))))))

  (method (error?)
    "Return `#t` if this future resolved with an error."
    (unless resolved? (remote 'poll-pending! 0))
    failed?)

  (method (result)
    "Block until this future resolves and return its value (or re-throw its remote error)."
    (unless resolved?
      (remote 'resolve-until! self))
    (if failed?
        (error val)
        val))

  (method (await)
    "Alias for `(f 'result)`."
    (self 'result)))

;; ============================================================================
;; RemoteLiTorch — Lush-Style Remote Interpreter Client
;; ============================================================================

(define-class RemoteLiTorch ()
  "Lush-style remote LiTorch interpreter handle supporting binary RPC, PyTorch Tensor transfer,
and non-blocking `RemoteFuture` pipelining.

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
  (r 'import \"lib\")              ; load-once import on the remote interpreter
  (r 'async-eval expr-or-str)     ; non-blocking eval -> returns `RemoteFuture`
  (r 'async-call 'fn arg1 ...)    ; non-blocking call -> returns `RemoteFuture`
  (r 'async-get 'sym)             ; non-blocking get  -> returns `RemoteFuture`
  (r 'async-set! 'sym val)        ; non-blocking set! -> returns `RemoteFuture`
  (r 'send-eval expr-or-str)      ; low-level async eval dispatch
  (r 'send-call 'fn arg1 ...)     ; low-level async call dispatch
  (r 'ready? [timeout-ms=0])      ; non-blocking poll check for pending response
  (r 'recv)                       ; receive next raw async response
  (r 'pending-count)              ; number of unresolved `RemoteFuture` requests in flight
  (r 'ping)                       ; measure round-trip latency in milliseconds
  (r 'alive?) / (r 'label) / (r 'close)"
  (fields conn (pending '()))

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

  (method (pending-count)
    "Return number of in-flight `RemoteFuture` requests queued on this connection."
    (length pending))

  (method (enqueue-future!)
    (let ((f (RemoteFuture self)))
      (setq pending (append pending (list f)))
      f))

  (method (recv-one-pending!)
    (when (pair? pending)
      (let ((head (car pending)))
        (setq pending (cdr pending))
        (try
          (head 'complete! (remote-recv! conn))
          (catch err
            (head 'fail! err))))))

  (method (poll-pending! . rest)
    "Non-blockingly drain any ready responses into queued `RemoteFuture` objects."
    (let ((first-timeout (if (pair? rest) (car rest) 0)))
      (when (and (pair? pending) (remote-ready? conn first-timeout))
        (self 'recv-one-pending!)
        (let drain ()
          (when (and (pair? pending) (remote-ready? conn 0))
            (self 'recv-one-pending!)
            (drain)))))
    (length pending))

  (method (resolve-until! target-future)
    "Blockingly drain queued FIFO futures on this connection until `target-future` is resolved."
    (let loop ()
      (when (and (not (field target-future 'resolved?)) (pair? pending))
        (self 'recv-one-pending!)
        (loop))))

  (method (drain-pending!)
    "Resolve all queued `RemoteFuture` objects before issuing a synchronous RPC."
    (let loop ()
      (when (pair? pending)
        (self 'recv-one-pending!)
        (loop))))

  (method (close)
    "Gracefully shut down the remote worker/connection and reap local child process."
    (for-each (lambda (f) (f 'fail! "RemoteLiTorch: connection closed before future completed")) pending)
    (setq pending '())
    (remote-close! conn)
    #t)

  ;; ---- First-Class Non-Blocking Futures ----
  (method (async-eval expr-or-str)
    "Send an eval request asynchronously and return a `RemoteFuture`."
    (remote-send-eval! conn expr-or-str)
    (self 'enqueue-future!))

  (method (async-call fn-sym . args)
    "Send a remote function call asynchronously and return a `RemoteFuture`."
    (remote-send-call! conn fn-sym args)
    (self 'enqueue-future!))

  (method (async-get sym)
    "Send a remote global fetch asynchronously and return a `RemoteFuture`."
    (remote-send-get! conn sym)
    (self 'enqueue-future!))

  (method (async-set! sym val)
    "Send a remote global binding asynchronously and return a `RemoteFuture`."
    (remote-send-set! conn sym val)
    (self 'enqueue-future!))

  ;; ---- Low-Level Asynchronous Dispatch & Receive ----
  (method (send-eval expr-or-str)
    "Send an eval request asynchronously without waiting for the response."
    (self 'drain-pending!)
    (remote-send-eval! conn expr-or-str)
    self)

  (method (send-set! sym val)
    "Send a global variable binding asynchronously."
    (self 'drain-pending!)
    (remote-send-set! conn sym val)
    self)

  (method (send-get! sym)
    "Send a global variable fetch asynchronously."
    (self 'drain-pending!)
    (remote-send-get! conn sym)
    self)

  (method (send-call fn-sym . args)
    "Send a remote function call asynchronously."
    (self 'drain-pending!)
    (remote-send-call! conn fn-sym args)
    self)

  (method (ready? . rest)
    "Return #t if an async response is ready to read (optional timeout-ms, default 0)."
    (if (null? rest)
        (remote-ready? conn 0)
        (remote-ready? conn (car rest))))

  (method (recv)
    "Block until the next async response arrives and return its decoded value."
    (self 'drain-pending!)
    (remote-recv! conn))

  ;; ---- Synchronous RPC ----
  (method (eval expr-or-str)
    "Evaluate `expr-or-str` synchronously on the remote interpreter and return the result."
    (self 'drain-pending!)
    (remote-send-eval! conn expr-or-str)
    (remote-recv! conn))

  (method (exec expr-or-str)
    "Evaluate `expr-or-str` synchronously on the remote interpreter, returning `#<void>` (Lush-style)."
    (self 'drain-pending!)
    (remote-send-eval! conn expr-or-str)
    (remote-recv! conn)
    (when #f #f))

  (method (set! sym val)
    "Bind global symbol `sym` to `val` (including PyTorch Tensors) on the remote interpreter."
    (self 'drain-pending!)
    (remote-send-set! conn sym val)
    (remote-recv! conn))

  (method (get sym)
    "Fetch global symbol `sym` from the remote interpreter."
    (self 'drain-pending!)
    (remote-send-get! conn sym)
    (remote-recv! conn))

  (method (call fn-sym . args)
    "Call remote function `fn-sym` with binary-serialized arguments and return the result."
    (self 'drain-pending!)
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
    (self 'drain-pending!)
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
;; PoolFuture — Non-Blocking Dynamic Work-Stealing Batch Handle
;; ============================================================================

(define-class PoolFuture ()
  "Non-blocking handle for `(pool 'pmap-async 'fn items)` using dynamic ready-polling load balancing.
Calling `(pf 'done?)`, `(pf 'wait [timeout-ms])`, or `(pf 'result)` pumps completed workers and
immediately dispatches queued items to whichever worker finishes first while preserving output order."
  (fields workers fn-sym total-count
          (results #f)
          (next-items '())
          (next-idx 0)
          (completed 0)
          (in-flight #f)
          (failed? #f)
          (first-err #f))

  (constructor (ws fn items)
    (let* ((n  (length items))
           (nw (length ws)))
      (setq workers ws
            fn-sym fn
            total-count n
            results (make-vector n #f)
            next-items items
            next-idx 0
            completed 0
            in-flight (make-vector nw #f))
      ;; Drain any pre-existing futures on workers and launch initial wave
      (for-each (lambda (w) (w 'drain-pending!)) ws)
      (self 'dispatch-idle!)))

  (method (dispatch-idle!)
    (unless failed?
      (let ((nw (length workers)))
        (let loop ((wi 0))
          (when (and (< wi nw) (pair? next-items))
            (when (not (vector-ref in-flight wi))
              (let ((w    (list-ref workers wi))
                    (item (car next-items))
                    (idx  next-idx))
                (setq next-items (cdr next-items)
                      next-idx   (+ next-idx 1))
                (vector-set! in-flight wi (cons idx (w 'async-call fn-sym item)))))
            (loop (+ wi 1)))))))

  (method (pump! . rest)
    "Poll all active workers once (optional timeout-ms for first idle poll), collect finished slots,
and immediately dispatch remaining items to newly freed workers."
    (let ((wait-ms (if (pair? rest) (car rest) 0))
          (nw (length workers))
          (progressed? #f))
      (let loop ((wi 0))
        (when (< wi nw)
          (let ((slot (vector-ref in-flight wi)))
            (when slot
              (let ((idx (car slot))
                    (fut (cdr slot)))
                (when (fut 'done?)
                  (vector-set! in-flight wi #f)
                  (setq completed (+ completed 1)
                        progressed? #t)
                  (if (fut 'error?)
                      (unless failed?
                        (setq failed? #t first-err (field fut 'val)))
                      (vector-set! results idx (fut 'result)))))))
          (loop (+ wi 1))))
      (self 'dispatch-idle!)
      ;; If nothing finished and caller asked to wait briefly, sleep-poll the first active worker
      (when (and (not progressed?) (> wait-ms 0) (< completed total-count))
        (let find-busy ((wi 0))
          (when (< wi nw)
            (let ((slot (vector-ref in-flight wi)))
              (if slot
                  (begin
                    ((list-ref workers wi) 'poll-pending! wait-ms)
                    (self 'pump! 0))
                  (find-busy (+ wi 1)))))))
      (= completed total-count)))

  (method (done?)
    "Return `#t` if all items have completed (pumps ready workers non-blockingly)."
    (self 'pump! 0))

  (method (progress)
    "Return `(completed . total)` pair after pumping ready workers."
    (self 'pump! 0)
    (cons completed total-count))

  (method (wait . rest)
    "Wait up to optional `timeout-ms` (default: block until all done). Returns `#t` if done, `#f` on timeout."
    (let ((timeout-ms (if (pair? rest) (car rest) -1)))
      (if (< timeout-ms 0)
          (let loop ()
            (if (self 'pump! 0)
                #t
                (begin (self 'pump! 2) (loop))))
          (let ((deadline (+ (time-ms) timeout-ms)))
            (let loop ()
              (cond
                ((self 'pump! 0) #t)
                ((>= (time-ms) deadline) #f)
                (else
                 (let ((rem (max 1 (min 5 (inexact->exact (floor (- deadline (time-ms))))))))
                   (self 'pump! rem)
                   (if (= completed total-count) #t (loop))))))))))

  (method (result)
    "Block until all items finish (pumping dynamically) and return the ordered result list."
    (self 'wait)
    (if failed?
        (error first-err)
        (vector->list results)))

  (method (await)
    "Alias for `(pf 'result)`."
    (self 'result)))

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
  (pool 'submit-eval expr-or-str)       ; non-blocking eval on least-busy worker -> `RemoteFuture`
  (pool 'submit-call 'fn arg1 ...)      ; non-blocking call on least-busy worker -> `RemoteFuture`
  (pool 'scatter-call 'fn args-list)    ; call fn on worker i with (list-ref args-list i) in parallel
  (pool 'pmap 'fn items)                ; dynamic ready-polling parallel map (exact input order)
  (pool 'pmap-async 'fn items)          ; non-blocking parallel map -> `PoolFuture`
  (pool 'close)                         ; shut down all workers cleanly"
  (fields (workers '()) (rr-cursor 0))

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

  (method (pick-worker!)
    "Select the worker with the fewest pending futures (ties broken round-robin)."
    (let ((nw (length workers)))
      (when (= nw 0) (error "WorkerPool: pool has 0 workers"))
      (for-each (lambda (w) (w 'poll-pending! 0)) workers)
      (let loop ((k 0) (best-idx rr-cursor) (best-load 999999999))
        (if (>= k nw)
            (begin
              (setq rr-cursor (modulo (+ best-idx 1) nw))
              (list-ref workers best-idx))
            (let* ((idx  (modulo (+ rr-cursor k) nw))
                   (load ((list-ref workers idx) 'pending-count)))
              (if (< load best-load)
                  (loop (+ k 1) idx load)
                  (loop (+ k 1) best-idx best-load)))))))

  (method (submit-eval expr-or-str)
    "Submit `expr-or-str` asynchronously to the least-busy worker, returning a `RemoteFuture`."
    ((self 'pick-worker!) 'async-eval expr-or-str))

  (method (submit-call fn-sym . args)
    "Submit `(fn-sym args...)` asynchronously to the least-busy worker, returning a `RemoteFuture`."
    (apply send (self 'pick-worker!) 'async-call fn-sym args))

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
        ((car ws) 'drain-pending!)
        (remote-send-call! (field (car ws) 'conn) fn-sym (car as))
        (loop (cdr ws) (cdr as))))
    (let loop ((ws workers) (as per-worker-args) (acc '()))
      (if (or (null? ws) (null? as))
          (reverse acc)
          (loop (cdr ws) (cdr as) (cons ((car ws) 'recv) acc)))))

  (method (pmap-async fn-sym items)
    "Non-blocking parallel map: dynamically schedules `items` across workers as each finishes.
Returns a `PoolFuture` whose `(pf 'result)` / `(await pf)` yields results in exact input order."
    (when (null? workers) (error "WorkerPool.pmap-async: pool has 0 workers"))
    (PoolFuture workers fn-sym items))

  (method (pmap fn-sym items)
    "Dynamic work-stealing parallel map: keeps all workers saturated and returns results in original order."
    (when (null? workers) (error "WorkerPool.pmap: pool has 0 workers"))
    ((self 'pmap-async fn-sym items) 'result))

  (method (set-all! sym val)
    "Broadcast binding `sym = val` (including PyTorch Tensors) to every worker in parallel."
    (for-each (lambda (w)
                (w 'drain-pending!)
                (remote-send-set! (field w 'conn) sym val))
              workers)
    (for-each (lambda (w) (w 'recv)) workers)
    #t)

  (method (all-gather sym)
    "Gather global symbol `sym` from every worker in parallel, returning a list of values."
    (for-each (lambda (w)
                (w 'drain-pending!)
                (remote-send-get! (field w 'conn) sym))
              workers)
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
    "Shut down all workers in the pool."
    (for-each (lambda (w) (when (w 'alive?) (w 'close))) workers)
    #t))

;; ============================================================================
;; Functional Async Helpers (`async-eval`, `async-call`, `await`)
;; ============================================================================

(define (async-eval target expr-or-str)
  "Non-blocking remote eval on a `RemoteLiTorch` handle or `WorkerPool`. Returns a `RemoteFuture`."
  (if (is-a? target WorkerPool)
      (target 'submit-eval expr-or-str)
      (target 'async-eval expr-or-str)))

(define (async-call target fn-sym . args)
  "Non-blocking remote call on a `RemoteLiTorch` handle or `WorkerPool`. Returns a `RemoteFuture`."
  (if (is-a? target WorkerPool)
      (apply send target 'submit-call fn-sym args)
      (apply send target 'async-call fn-sym args)))

(define (await fut-or-list)
  "Wait for a `RemoteFuture`, `PoolFuture`, or list of futures and return the resolved value(s)."
  (cond
    ((list? fut-or-list)
     (map (lambda (f) (f 'result)) fut-or-list))
    ((instance? fut-or-list)
     (fut-or-list 'result))
    (else fut-or-list)))
