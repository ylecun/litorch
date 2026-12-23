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
                                          "      c.settimeout(1.0)\n"
                                          "      resp = c.recv(4096)\n"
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

(println (format "Hardening tests: ~a passed, ~a failed" pass-count fail-count))
(unless (= fail-count 0) (error "Hardening tests failed"))
