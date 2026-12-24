;; ============================================================================
;; tests/test_hardening.scm — Runtime Security, Bounds & Robustness Tests
;; ============================================================================
;; Runs cleanly on core-only builds (no LibTorch required, including Windows MSVC)
;; and under ASan + UBSan (`SANITIZE=1`).

(define pass-count 0)
(define fail-count 0)

(define (assert-true msg cond)
  (if cond
      (set! pass-count (+ pass-count 1))
      (begin
        (set! fail-count (+ fail-count 1))
        (println "FAIL:" msg))))

(define (assert-throws msg thunk)
  (let ((threw #f))
    (try
      (thunk)
      (catch _ (set! threw #t)))
    (assert-true msg threw)))

(define (repeat-str s n)
  (let loop ((i 0) (acc '()))
    (if (>= i n)
        (string-join acc "")
        (loop (+ i 1) (cons s acc)))))

;; ==================== 1. Reader Nesting Depth & Numeric Hardening ====================

;; Moderate nesting (100 deep) succeeds
(let* ((src (string-append (repeat-str "(" 100) "42" (repeat-str ")" 100)))
       (v   (read-string src)))
  (assert-true "reader accepts 100-level nested list" (pair? v)))

;; Excessive nesting (600 deep) cleanly throws catchable LispError (no C++ stack overflow)
(let ((deep-parens (string-append (repeat-str "(" 600) "1" (repeat-str ")" 600)))
      (deep-quotes (string-append (repeat-str "'" 600) "x")))
  (assert-throws "reader rejects 600-level nested parens cleanly"
                 (lambda () (read-string deep-parens)))
  (assert-throws "reader rejects 600-level nested quotes cleanly"
                 (lambda () (read-string deep-quotes))))

;; UBSan-safe inf/nan parsing and int64 literal overflow -> float64 promotion
(let ((pinf (read-string "+inf.0"))
      (ninf (read-string "-inf.0"))
      (qnan (read-string "+nan.0"))
      (huge (read-string "999999999999999999999999999999")))
  (assert-true "+inf.0 parses to positive infinity" (> pinf 1e300))
  (assert-true "-inf.0 parses to negative infinity" (< ninf -1e300))
  (assert-true "+nan.0 parses to NaN (nan != nan)" (not (= qnan qnan)))
  (assert-true "int64-overflowing literal promotes to float64 instead of clamping"
               (and (number? huge) (> huge 1e29))))

;; ==================== 2. VM Call Stack Overflow Guard vs Unbounded TCO ====================

(define (non-tail-boom n)
  (+ 1 (non-tail-boom (+ n 1))))

(assert-throws "VM catches runaway non-tail recursion without OOM"
               (lambda () (non-tail-boom 0)))

;; Verify interpreter and VM recover cleanly and TCO still handles 50,000+ iterations
(define (tail-sum n acc)
  (if (= n 0) acc (tail-sum (- n 1) (+ acc 1))))

(assert-true "VM recovers after stack overflow and TCO runs 50,000 iterations"
             (= (tail-sum 50000 0) 50000))

;; ==================== 3. Shell-Free Process Execution & Portable Temp Paths ====================

(let* ((td   (system-temp-dir))
       (dir  (format "~a/litorch_hardening_~a" td (inexact->exact (floor (* 1000.0 (time-ms))))))
       (f1   (format "~a/file with spaces.txt" dir)))
  (assert-true "system-temp-dir returns non-empty directory"
               (and (string? td) (> (string-length td) 0) (directory? td)))
  (mkdir-p dir)
  (write-file f1 "hello hardening")
  (assert-true "write/read file with spaces works"
               (string=? (read-file f1) "hello hardening"))
  (remove-path! dir)
  (assert-true "remove-path! recursively removes temp directory"
               (not (file-exists? dir))))

;; Verify exec-argv never interprets shell metacharacters (Linux/macOS)
(unless (eq? (os-platform) 'windows)
  (let* ((canary (format "~a/lt_inj_canary_~a" (system-temp-dir) (inexact->exact (floor (* 1000.0 (time-ms))))))
         (payload (format "safe; touch ~a; $(echo INJECTED)" canary))
         (res (exec-argv (list "printf" "%s" payload))))
    (assert-true "exec-argv returns exit 0 for printf" (= (car res) 0))
    (assert-true "exec-argv passes shell metacharacters verbatim" (string=? (cadr res) payload))
    (assert-true "exec-argv did not execute injected touch command" (not (file-exists? canary)))))

;; ==================== 4. Remote RPC Depth & Malformed Wire Frame Hardening ====================

(import "remote")

;; Build a >520-deep nested list and verify remote serialization rejects it cleanly
(let* ((r (RemoteLiTorch))
       (deep-list (let loop ((i 0) (acc '()))
                    (if (>= i 530) acc (loop (+ i 1) (list acc))))))
  (assert-true "RemoteLiTorch basic RPC works" (= (r 'eval '(+ 20 22)) 42))
  (assert-throws "remote RPC rejects >512 nested serialization cleanly"
                 (lambda () (r 'set! 'deep deep-list)))
  (assert-true "remote connection stays usable after rejected send"
               (= (r 'eval '(* 6 7)) 42))
  (r 'close))

;; Verify oversized RPC frame header (10 GB) and malformed TAG_LIST count are rejected without OOM (POSIX)
(when (and (not (eq? (os-platform) 'windows))
           (file-exists? "./litorch"))
  (let ((py-check (try (exec-argv (list "python3" "-c"
                                        (string-append
                                          "import socket, struct, subprocess, sys, time\n"
                                          "def probe(payload_bytes, expected_sub):\n"
                                          "  s = socket.socket(); s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]; s.close()\n"
                                          "  p = subprocess.Popen([sys.argv[1], '--serve-once', f'127.0.0.1:{port}'],\n"
                                          "                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)\n"
                                          "  try:\n"
                                          "    c = None\n"
                                          "    for _ in range(80):\n"
                                          "      try:\n"
                                          "        c = socket.create_connection(('127.0.0.1', port), timeout=1.0)\n"
                                          "        break\n"
                                          "      except OSError:\n"
                                          "        time.sleep(0.05)\n"
                                          "    assert c is not None, 'failed to connect to --serve-once'\n"
                                          "    c.sendall(payload_bytes)\n"
                                          "    resp = b''\n"
                                          "    try:\n"
                                          "      c.settimeout(0.5)\n"
                                          "      while True:\n"
                                          "        chunk = c.recv(4096)\n"
                                          "        if not chunk: break\n"
                                          "        resp += chunk\n"
                                          "    except Exception:\n"
                                          "      pass\n"
                                          "    c.close()\n"
                                          "    p.wait(timeout=5)\n"
                                          "    err = p.stderr.read().decode('utf-8', 'replace')\n"
                                          "    combined = err + resp.decode('latin-1', 'replace')\n"
                                          "    assert expected_sub in combined, f'expected {expected_sub!r}, got err={err!r} resp={resp!r}'\n"
                                          "  finally:\n"
                                          "    if p.poll() is None: p.kill()\n"
                                          "# 1. Oversized 10 GiB frame header (magic LTRP = 0x5052544C)\n"
                                          "probe(struct.pack('<IBQ', 0x5052544C, 1, 10 * 1024 * 1024 * 1024), 'exceeds maximum allowed')\n"
                                          "# 2. Valid small REQ_EVAL_EXPR (type=2) frame with bogus TAG_LIST (tag=8) count = 0xFFFFFFFF\n"
                                          "bad_body = struct.pack('<BI', 8, 0xFFFFFFFF)\n"
                                          "probe(struct.pack('<IBQ', 0x5052544C, 2, len(bad_body)) + bad_body, 'exceeds remaining RPC payload')\n"
                                          "print('OK')\n")
                                        "./litorch"))
                       (catch _ (list 1 "skip")))))
    (unless (= (car py-check) 0)
      (println "remote-serve probe output:" (cadr py-check)))
    (assert-true "remote-serve rejects 10 GiB frame header and bogus TAG_LIST count without OOM"
                 (= (car py-check) 0))))

;; ==================== 5. Hub Path Traversal Hardening (when nnlib available) ====================

(when (try (begin (import "nnlib/hub") #t) (catch _ #f))
  (assert-throws "hf-download rejects '..' path traversal in repo-id"
                 (lambda () (hf-download "../evil/repo" "model.safetensors")))
  (assert-throws "hf-download rejects absolute filename"
                 (lambda () (hf-download "org/model" "/etc/passwd")))
  (assert-throws "hf-download rejects '..' in filename"
                 (lambda () (hf-download "org/model" "../../secret.bin"))))

;; ==================== 6. Source Locations & Error Stack Traces ====================

;; Caught errors inside Scheme try/catch still receive the exact bare message string
(let ((caught (try (error "bare-error-msg") (catch e e))))
  (assert-true "try/catch receives bare error string without trace"
               (string=? caught "bare-error-msg")))

(define (str-has? hay needle)
  (let ((hlen (string-length hay)) (nlen (string-length needle)))
    (let loop ((i 0))
      (cond ((> (+ i nlen) hlen) #f)
            ((string=? (substring hay i (+ i nlen)) needle) #t)
            (else (loop (+ i 1)))))))

;; Uncaught errors in a script report a multi-frame stack trace with file:line
(when (file-exists? "./litorch")
  (let* ((tmp-script (%path-join (system-temp-dir) "litorch_stack_trace_test.scm"))
         (_ (write-file tmp-script
                        (string-append
                          "(define (inner-boom x)\n"
                          "  (error (format \"boom:~a\" x)))\n"
                          "(define (outer-caller y)\n"
                          "  (+ 1 (inner-boom (+ y 1))))\n"
                          "(outer-caller 41)\n")))
         (res (exec-argv (list "./litorch" tmp-script)))
         (code (car res))
         (out  (cadr res)))
    (remove-path! tmp-script)
    (assert-true "uncaught script error exits non-zero" (not (= code 0)))
    (assert-true "uncaught error prints stack trace header"
                 (str-has? out "Stack trace (most recent call first):"))
    (assert-true "stack trace includes inner-boom with exact line :2"
                 (and (str-has? out "inner-boom")
                      (str-has? out "litorch_stack_trace_test.scm:2")))
    (assert-true "stack trace includes outer-caller with exact line :4"
                 (and (str-has? out "outer-caller")
                      (str-has? out "litorch_stack_trace_test.scm:4")))))

;; ==================== 7. Typed DictObj Keys & RPC Round-Trip ====================

(let ((d (make-dict 'foo 'sym-val "foo" 'str-val 42 'int-val #t 'bool-val)))
  (assert-true "dict distinguishes 'foo, \"foo\", 42, #t" (= (dict-length d) 4))
  (assert-true "dict-ref 'foo returns symbol entry" (eq? (dict-ref d 'foo) 'sym-val))
  (assert-true "dict-ref \"foo\" returns string entry" (eq? (dict-ref d "foo") 'str-val))
  (assert-true "dict-ref 42 returns integer entry" (eq? (dict-ref d 42) 'int-val))
  (assert-true "dict-ref #t returns boolean entry" (eq? (dict-ref d #t) 'bool-val))
  (assert-true "dict-has? rejects string \"42\" when only int 42 is present"
               (and (dict-has? d 42) (not (dict-has? d "42"))))
  (assert-true "dot notation prefers symbol key when both symbol and string exist"
               (eq? d.foo 'sym-val))
  (dict-delete! d 'foo)
  (assert-true "dict-delete! 'foo preserves \"foo\""
               (and (not (dict-has? d 'foo)) (dict-has? d "foo") (= (dict-length d) 3)))
  (assert-true "dot notation falls back to string key when symbol key is absent"
               (eq? d.foo 'str-val))
  (let ((ks (dict-keys d)))
    (assert-true "dict-keys preserves original key types"
                 (and (any string? ks) (any integer? ks) (any boolean? ks)))))

;; RemoteLiTorch RPC round-trips typed dict keys cleanly
(let* ((r (RemoteLiTorch))
       (d (make-dict 'sym 1 "sym" 2 99 3 #f 4)))
  (r 'set! 'typed-d d)
  (let ((rt (r 'eval 'typed-d)))
    (assert-true "RPC round-trips typed dict length" (= (dict-length rt) 4))
    (assert-true "RPC preserves symbol vs string vs int vs bool dict keys"
                 (and (= (dict-ref rt 'sym) 1)
                      (= (dict-ref rt "sym") 2)
                      (= (dict-ref rt 99) 3)
                      (= (dict-ref rt #f) 4))))
  (r 'close))

;; ==================== 8. Unified Bytecode VM (No Tree-Walking ClosureObj) ====================

;; Internal mutually recursive defines + mutable outer local capture compile to vm-closure
(define (vm-internal-def-test n)
  (let ((calls 0))
    (define (my-even? k)
      (set! calls (+ calls 1))
      (if (= k 0) #t (my-odd? (- k 1))))
    (define (my-odd? k)
      (set! calls (+ calls 1))
      (if (= k 0) #f (my-even? (- k 1))))
    (define res (my-even? n))
    (list res calls)))

(assert-true "internal mutually recursive defines work in bytecode VM"
             (equal? (vm-internal-def-test 6) '(#t 7)))
(assert-true "function with internal defines compiles to vm-closure"
             (let ((info (object-info vm-internal-def-test)))
               (and (eq? (dict-ref info 'kind) 'vm-closure)
                    (> (dict-ref info 'bytecode-len) 0))))

;; Local define-class inside a function captures enclosing locals and compiles to vm-closure
(define (make-local-adder k)
  (define-class LocalAdder ()
    (method (add x) (+ x k)))
  (LocalAdder))

(assert-true "local define-class captures outer local in bytecode VM"
             (= ((make-local-adder 30) 'add 12) 42))
(assert-true "function containing define-class compiles to vm-closure"
             (eq? (dict-ref (object-info make-local-adder) 'kind) 'vm-closure))
(assert-true "function containing eval/doc compiles to vm-closure"
             (let ((f (lambda (x) (list (eval x) (doc '+)))))
               (and (eq? (dict-ref (object-info f) 'kind) 'vm-closure)
                    (= (car (f '(+ 1 2))) 3))))

;; Top-level begin with define-macro + immediate macro invocation works sequentially
(assert-true "top-level begin with define-macro executes sequentially"
             (= (eval '(begin
                         (define-macro (%vm-test-double x) `(+ ,x ,x))
                         (%vm-test-double 21)))
                42))

;; ---- 15. Runtime Binary ABI Fingerprint & Extension Load Guard ----
(let ((fp (litorch-abi-fingerprint))
      (info (litorch-abi-info)))
  (assert-true "litorch-abi-fingerprint returns non-empty v3 string"
               (and (string? fp) (> (string-length fp) 10)
                    (equal? (substring fp 0 3) "v3-")))
  (assert-true "litorch-abi-info returns structured dict with matching fingerprint"
               (and (dict? info)
                    (= (dict-ref info 'version) 3)
                    (string? (dict-ref info 'backend))
                    (equal? (dict-ref info 'fingerprint) fp))))

;; Compile a tiny temporary .so with a deliberately mismatched ABI version and verify
;; ffi-load-extension rejects it cleanly with "ABI mismatch" instead of crashing.
(let* ((plat (try (os-platform) (catch _ 'linux)))
       (tmp-dir (system-temp-dir))
       (bad-cpp (%path-join tmp-dir "lt_bad_abi_test.cpp"))
       (bad-so  (%path-join tmp-dir (if (eq? plat 'macos) "lt_bad_abi_test.dylib" "lt_bad_abi_test.so"))))
  (when (or (eq? plat 'linux) (eq? plat 'macos))
    (write-file bad-cpp
      "#include <cstdint>\nextern \"C\" {\nstruct BadAbi { uint32_t v, a, b, c, d, e, f, g, h; const char* be; const char* pfx; };\nstatic const BadAbi kBad = { 999u, 0, 0, 0, 0, 0, 0, 0, 1u, \"core\", \"\" };\nconst BadAbi* litorch_abi_info() { return &kBad; }\nvoid litorch_init(void*) {}\n}\n")
    (let* ((cmd (if (eq? plat 'macos)
                    (list "clang++" "-std=c++17" "-fPIC" "-shared" "-undefined" "dynamic_lookup" bad-cpp "-o" bad-so)
                    (list "g++" "-std=c++17" "-fPIC" "-shared" bad-cpp "-o" bad-so)))
           (res (exec-argv cmd)))
      (when (= (car res) 0)
        (let ((err-msg (try
                         (begin (ffi-load-extension bad-so) "")
                         (catch e (if (string? e) e (format "~a" e))))))
          (assert-true "ffi-load-extension rejects mismatched litorch_abi_info cleanly"
                       (and (> (string-length err-msg) 0)
                            (str-has? err-msg "ABI mismatch")))))
      (remove-path! bad-cpp)
      (remove-path! bad-so))))

(println (format "Hardening tests: ~a passed, ~a failed" pass-count fail-count))
(unless (= fail-count 0) (error "Hardening tests failed"))
