;; Automated test suite for `(break)` interactive debugger REPL & Ctrl-C (SIGINT)

(println "=== Running test_break.scm ===")

(define (string-contains? hay needle)
  (let ((hlen (string-length hay))
        (nlen (string-length needle)))
    (let loop ((i 0))
      (cond ((> (+ i nlen) hlen) #f)
            ((equal? (substring hay i (+ i nlen)) needle) #t)
            (else (loop (+ i 1)))))))

(define (run-with-stdin scheme-expr stdin-lines)
  (let* ((cmd (format "cat <<'__LITORCH_CODE__' > /tmp/litorch_break_test.scm\n~a\n__LITORCH_CODE__\nprintf '%b' \"~a\" | ./litorch /tmp/litorch_break_test.scm; rm -f /tmp/litorch_break_test.scm"
                      scheme-expr stdin-lines)))
    (cadr (shell-exec cmd))))

;; 1. (break) inside a VM-compiled function: inspect params, let locals, upvalues, mutate local, (continue val)
(let* ((code
        "(define (make-fn u)
           (lambda (a b)
             (let ((c (+ a b u)))
               (let ((ret (break \"at-checkpoint\")))
                 (list ret c u)))))
         (define f (make-fn 10))
         (println (format \"OUT=~a\" (f 3 4)))")
       (input "a\nb\nc\nu\n:locals\n(set! c 100)\n(continue 777)\n")
       (out (run-with-stdin code input)))
  (assert (string-contains? out "[BREAK 1] at-checkpoint") "break banner shown")
  (assert (string-contains? out "=> 3") "param a visible")
  (assert (string-contains? out "=> 4") "param b visible")
  (assert (string-contains? out "=> 17") "let local c visible")
  (assert (string-contains? out "=> 10") "captured upvalue u visible")
  (assert (string-contains? out "OUT=(777 100 10)") "continue return value and mutated local c written back to VM!"))

;; 2. Multi-frame call stack inspection (:bt, :up, :down, :frame)
;; (non-tail calls keep all 3 frames live on the VM call stack!)
(let* ((code
        "(define (inner z) (break \"deep\") (+ z 1))
         (define (middle y) (let ((m (* y 10))) (+ 0 (inner (+ m 2)))))
         (define (outer x) (let ((o (+ x 5))) (+ 0 (middle o))))
         (println (format \"RES=~a\" (outer 3)))")
       (input ":bt\nz\n:up\nm\n:up\no\n:down\n(set! m 999)\n:frame 0\n(set! z 41)\n:c\n")
       (out (run-with-stdin code input)))
  (assert (string-contains? out "#0  inner") "backtrace shows innermost frame #0 inner")
  (assert (string-contains? out "#1  middle") "backtrace shows caller frame #1 middle")
  (assert (string-contains? out "#2  outer") "backtrace shows caller frame #2 outer")
  (assert (string-contains? out "=> 82") "inner param z=82")
  (assert (string-contains? out "=> 80") "middle local m=80 after :up")
  (assert (string-contains? out "=> 8") "outer local o=8 after second :up")
  (assert (string-contains? out "RES=42") "mutated z=41 resumed to return 42"))

;; 3. (break) inside an OOP class method: direct field access & setq mutation on self
(let* ((code
        "(define-class Box ()
           (fields (val 10))
           (method (bump dx)
             (let ((next (+ val dx)))
               (break \"in-method\")
               (setq val (+ val dx))
               val)))
         (define b (Box))
         (println (format \"BUMP=~a VAL=~a\" (b 'bump 5) (b 'val)))")
       (input "val\nnext\n:locals\n(setq val 100)\n:c\n")
       (out (run-with-stdin code input)))
  (assert (string-contains? out "=> 10") "self field val visible directly")
  (assert (string-contains? out "=> 15") "method local next visible")
  (assert (string-contains? out "BUMP=105 VAL=105") "setq on self field inside break persists!"))

;; 4. :abort unwinds past (try ... (catch ...)) cleanly without being swallowed
(let* ((res (shell-exec "printf ':abort\\n' | ./litorch -e '(try (begin (break) (println \"BAD\")) (catch e (println \"SWALLOWED=\" e)))'"))
       (code (car res))
       (out  (cadr res)))
  (assert (not (string-contains? out "BAD")) "code after aborted break did not run")
  (assert (not (string-contains? out "SWALLOWED=")) "try/catch did NOT swallow :abort")
  (assert-equal code 130 "aborted script exits cleanly with status 130"))

;; 5. Real SIGINT (Ctrl-C / kill -INT) interrupts a tight compiled VM loop,
;;    enters break REPL with live loop counter `i`, mutates `i`, and resumes!
(let* ((py-cmd
        "python3 -c '
import os, signal, subprocess, time
p = subprocess.Popen(
    [\"./litorch\", \"-e\", \"(define (spin n) (let loop ((i 0)) (if (< i n) (loop (+ i 1)) i))) (println \\\"READY\\\") (println (format \\\"SPIN=~a\\\" (spin 200000000)))\"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
)
line = p.stdout.readline()
time.sleep(0.05)
p.send_signal(signal.SIGINT)
out, _ = p.communicate(\"i\\n(set! i 199999998)\\n:c\\n\", timeout=10)
print(line + out, end=\"\")
'"))
  (let ((out (cadr (shell-exec py-cmd))))
    (assert (string-contains? out "[BREAK 1] Interrupted (Ctrl-C) in spin")
            "real SIGINT interrupts compiled VM loop into break REPL")
    (assert (string-contains? out "SPIN=200000000")
            "loop resumed after mutating loop counter i via break REPL!")))

(println "PASS: test_break.scm")
