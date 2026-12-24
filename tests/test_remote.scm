;; Automated test suite for `lib/remote.scm` (Lush-style RemoteLiTorch & WorkerPool)

(import "remote")

(println "=== Running test_remote.scm ===")

;; 1. Spawn local worker & basic RPC (ping, eval string, eval expr, exec, set!, get, call)
(define r (RemoteLiTorch))
(assert (r 'alive?) "worker should be alive")
(define rtt (r 'ping))
(assert (and (number? rtt) (>= rtt 0.0)) "ping returns latency in ms")

(assert-equal (r 'eval "(+ 1 2 3 4)") 10 "eval string")
(assert-equal (r 'eval '(map (lambda (x) (* x x)) '(1 2 3 4))) '(1 4 9 16) "eval expr")

(r 'exec '(define (adder a b) (+ a b)))
(assert-equal (r 'call 'adder 17 25) 42 "remote call")

;; 2. Full Lisp type round-trip (nil, bool, int, float, char, symbol, string, list, dotted pair, vector, dict)
(define complex-val
  (list '() #t #f -42 3.14159 #\Z 'hello "world" '(1 2 . 3) #(10 20 30)
        (make-dict 'k1 "v1" 'k2 99)))
(r 'set! 'test-obj complex-val)
(assert-equal (r 'get 'test-obj) complex-val "full Lisp type serialization round-trip")

;; 3. Exact binary PyTorch Tensor serialization across dtypes & embedded-in-AST quasiquote RPC!
(let* ((t-f32 (tensor-randn '(8 16) 'dtype 'float32))
       (t-f64 (tensor-randn '(4 4) 'dtype 'float64))
       (t-i64 (tensor-arange 0 12 'dtype 'int64))
       (t-bool (tensor '(#t #f #t #t) 'dtype 'bool)))
  (r 'set! 'tf32 t-f32)
  (r 'set! 'tf64 t-f64)
  (r 'set! 'ti64 t-i64)
  (r 'set! 'tbool t-bool)
  (assert (tensor-equal? (r 'get 'tf32) t-f32) "float32 tensor bit-exact round-trip")
  (assert (tensor-equal? (r 'get 'tf64) t-f64) "float64 tensor bit-exact round-trip")
  (assert (tensor-equal? (r 'get 'ti64) t-i64) "int64 tensor bit-exact round-trip")
  (assert (tensor-equal? (r 'get 'tbool) t-bool) "bool tensor bit-exact round-trip")
  ;; Embed tensors directly in quasiquoted expression evaluated remotely!
  (let* ((a (tensor '((1.0 2.0) (3.0 4.0))))
         (b (tensor '((2.0 0.0) (0.0 2.0))))
         (c (r 'eval `(tensor-matmul ,a ,b))))
    (assert (tensor-equal? c (tensor '((2.0 4.0) (6.0 8.0)))) "quasiquote embedded-tensor RPC")))

;; 4. Worker stdout isolation: remote (println ...) must NOT corrupt binary RPC framing!
(r 'eval '(begin (println "[remote worker stdout test — redirected to stderr]") 123))
(assert-equal (r 'eval '(+ 100 23)) 123 "worker RPC stays clean after remote println")

;; 5. Remote error propagation (remote errors throw locally and keep worker alive!)
(let ((caught
       (try (begin (r 'eval '(/ 1 0)) #f)
            (catch err (string? err)))))
  (assert caught "remote error propagates as catchable LispError"))
(assert-equal (r 'eval '(+ 2 2)) 4 "worker remains healthy after remote error")

;; 6. Asynchronous non-blocking send/ready?/recv AND first-class RemoteFuture pipelining
(r 'send-eval '(+ 10 20))
(r 'send-eval '(* 6 7))
(assert (r 'ready? 2000) "ready? detects queued async response")
(assert-equal (r 'recv) 30 "first async response")
(assert-equal (r 'recv) 42 "second async response")

;; Pipelined RemoteFutures: resolve f2 BEFORE f1 and verify FIFO stream integrity + cached results!
(let* ((f1 (async-eval r '(+ 100 1)))
       (f2 (async-call r 'adder 20 22))
       (f3 (r 'async-eval '(/ 1 0)))
       (f4 (r 'async-eval '(* 3 11))))
  ;; Resolve f2 first -> drains f1 into f1's cache without corrupting f2!
  (assert-equal (await f2) 42 "pipelined async-call f2 resolves cleanly out-of-order")
  (assert (f1 'done?) "f1 was resolved and cached when f2 drained ahead of it")
  (assert-equal (f1 'result) 101 "f1 cached value matches")
  (assert-equal (f1 'result) 101 "calling f1 'result twice returns cached value")
  ;; Error inside f3 is captured per-future and does not break f4!
  (assert (try (begin (f3 'result) #f) (catch _ #t)) "f3 re-throws remote error on await")
  (assert (f3 'error?) "f3 reports error?=#t")
  (assert-equal (await f4) 33 "f4 after errored future succeeds cleanly"))

;; 7. Remote library import via search path
(r 'import "nnlib")
(assert-equal (r 'eval '((LeNet5) 'num-parameters)) 61706 "remote import of nnlib works")

(r 'close)
(assert (not (r 'alive?)) "closed worker reports alive?=#f")

;; 8. WorkerPool parallel broadcast, dynamic pmap, pmap-async, submit-eval/call, and scatter-call
(define pool (WorkerPool 3))
(assert-equal (pool 'size) 3 "pool size")
(pool 'broadcast '(define (cube x) (* x x x)))
(assert-equal (pool 'pmap 'cube '(1 2 3 4 5 6 7))
              '(1 8 27 64 125 216 343)
              "WorkerPool dynamic pmap preserves order")
(assert-equal (pool 'pmap 'cube '()) '() "WorkerPool pmap handles empty list")

;; Non-blocking pmap-async + submit-eval + await-list
(let* ((pf (pool 'pmap-async 'cube '(2 3 4 5 6)))
       (res (await pf)))
  (assert (pf 'done?) "PoolFuture reports done?=#t after await")
  (assert-equal (pf 'progress) '(5 . 5) "PoolFuture progress reaches (5 . 5)")
  (assert-equal res '(8 27 64 125 216) "pmap-async preserves exact input order"))

(let ((futs (list (async-eval pool '(+ 1 1))
                  (async-call pool 'cube 4)
                  (pool 'submit-eval '(* 7 8))
                  (pool 'submit-call 'cube 5))))
  (assert-equal (await futs) '(2 64 56 125) "WorkerPool submit-eval/submit-call + await list"))
(pool 'broadcast '(define (scale-t t k) (tensor-mul t k)))
(let* ((t (tensor '(1.0 2.0 3.0)))
       (outs (pool 'scatter-call 'scale-t (list (list t 2.0) (list t 3.0) (list t 4.0)))))
  (assert (tensor-equal? (list-ref outs 0) (tensor '(2.0 4.0 6.0))) "scatter-call worker 0")
  (assert (tensor-equal? (list-ref outs 1) (tensor '(3.0 6.0 9.0))) "scatter-call worker 1")
  (assert (tensor-equal? (list-ref outs 2) (tensor '(4.0 8.0 12.0))) "scatter-call worker 2"))
(pool 'close)

;; 9. TCP --serve-once loopback server + client connection test
(let* ((port 19847)
       ;; Launch a 1-client TCP server in background using a short shell command
       (_ (shell-exec (format "./litorch --serve-once 127.0.0.1:~a </dev/null >/tmp/litorch_srv_test.log 2>&1 &" port)))
       ;; Retry connect briefly while server binds
       (cli (let retry ((tries 0))
              (try (RemoteLiTorch 'connect "127.0.0.1" port)
                   (catch err
                     (if (< tries 30)
                         (begin (shell-exec "sleep 0.05") (retry (+ tries 1)))
                         (error "TCP connect failed:" err)))))))
  (assert-equal (cli 'eval '(* 9 9)) 81 "TCP remote eval")
  (let* ((v (tensor '(1.5 2.5 3.5)))
         (res (cli 'eval `(tensor-add ,v 10.0))))
    (assert (tensor-equal? res (tensor '(11.5 12.5 13.5))) "TCP binary Tensor RPC"))
  (cli 'close)
  (shell-exec "rm -f /tmp/litorch_srv_test.log"))

(println "PASS: test_remote.scm")
