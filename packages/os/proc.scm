;; ============================================================================
;; packages/os/proc.scm — Safe `argv` Subprocesses, `Process`, `CmdResult` & Kernel Pipelines
;; ============================================================================

;; ==================== POSIX Shell Quoting & `shlex`-Style Splitting ====================

(define (shell-quote s)
  "Safely single-quote string `s` for POSIX `/bin/sh`."
  (let ((str (%os-to-str s)))
    (if (and (> (string-length str) 0)
             (regex-match? "^[A-Za-z0-9_@%+=:,./-]+$" str))
        str
        (string-append "'" (os-str-replace str "'" "'\"'\"'") "'"))))

(define (shell-join argv)
  "Join argument list `argv` into a safely POSIX-shell-quoted command string."
  (string-join (map shell-quote argv) " "))

(define (shell-split cmd)
  "Split command string `cmd` into an argv list honoring single quotes, double quotes, and backslash escapes (like Python `shlex.split`)."
  (let* ((s (%os-to-str cmd))
         (n (string-length s)))
    (let loop ((i 0) (cur '()) (has-tok? #f) (state 'normal) (tokens '()))
      (if (>= i n)
          (cond ((not (eq? state 'normal))
                 (error "shell-split: unclosed quote in command string:" s))
                (has-tok?
                 (reverse (cons (string-join (reverse cur) "") tokens)))
                (else (reverse tokens)))
          (let ((c (string-ref s i)))
            (cond
              ((eq? state 'normal)
               (cond
                 ((or (eq? c #\space) (eq? c #\tab) (eq? c #\newline) (eq? c #\return))
                  (if has-tok?
                      (loop (+ i 1) '() #f 'normal
                            (cons (string-join (reverse cur) "") tokens))
                      (loop (+ i 1) '() #f 'normal tokens)))
                 ((eq? c #\')
                  (loop (+ i 1) cur #t 'single tokens))
                 ((eq? c #\")
                  (loop (+ i 1) cur #t 'double tokens))
                 ((eq? c #\\)
                  (if (< (+ i 1) n)
                      (loop (+ i 2) (cons (substring s (+ i 1) (+ i 2)) cur) #t 'normal tokens)
                      (loop (+ i 1) (cons "\\" cur) #t 'normal tokens)))
                 (else
                  (loop (+ i 1) (cons (substring s i (+ i 1)) cur) #t 'normal tokens))))
              ((eq? state 'single)
               (if (eq? c #\')
                   (loop (+ i 1) cur #t 'normal tokens)
                   (loop (+ i 1) (cons (substring s i (+ i 1)) cur) #t 'single tokens)))
              ((eq? state 'double)
               (cond
                 ((eq? c #\")
                  (loop (+ i 1) cur #t 'normal tokens))
                 ((eq? c #\\)
                  (if (< (+ i 1) n)
                      (let ((nx (string-ref s (+ i 1))))
                        (if (or (eq? nx #\") (eq? nx #\\) (eq? nx #\$) (eq? nx #\`) (eq? nx #\newline))
                            (loop (+ i 2) (cons (substring s (+ i 1) (+ i 2)) cur) #t 'double tokens)
                            (loop (+ i 2) (cons (substring s i (+ i 2)) cur) #t 'double tokens)))
                      (loop (+ i 1) (cons "\\" cur) #t 'double tokens)))
                 (else
                  (loop (+ i 1) (cons (substring s i (+ i 1)) cur) #t 'double tokens))))))))))

;; ==================== `CmdResult` & `Process` Classes ====================

(define-class CmdResult ()
  "Result of a completed subprocess or kernel pipeline."
  (fields argv status statuses stdout stderr timed-out? signal pid)

  (constructor (av st out err . rest)
    (let ((cfg (%os-parse-opts rest '((statuses . ()) (timed-out? . #f) (signal . 0) (pid . -1)))))
      (setq argv av
            status st
            stdout out
            stderr err
            statuses (let ((ss (dict-ref cfg 'statuses)))
                       (if (null? ss) (list st) ss))
            timed-out? (dict-ref cfg 'timed-out?)
            signal (dict-ref cfg 'signal)
            pid (dict-ref cfg 'pid))))

  (method (ok?) "Return `#t` if exit status is 0 and did not time out." (and (= status 0) (not timed-out?)))
  (method (text) "Return `stdout` with trailing whitespace stripped." (os-str-trim stdout " \t\r\n"))
  (method (lines) "Return `stdout` split into lines." (os-str-lines stdout))
  (method (err-lines) "Return `stderr` split into lines." (os-str-lines stderr))
  (method (check!)
    "Raise an error if the command failed or timed out; otherwise return `self`."
    (when timed-out?
      (error (format "Command timed out: ~s" argv)))
    (unless (= status 0)
      (error (format "Command failed (status ~a): ~s~a"
                     status argv
                     (if (> (string-length stderr) 0)
                         (string-append "\nstderr: " (os-str-trim stderr))
                         ""))))
    self))

(define-class Process ()
  "Live handle to a running POSIX child process with streaming stdin/stdout/stderr pipes.
Example:
  (define p (spawn '(\"cat\")))
  (p 'write! \"hello\\n\")
  (p 'close-stdin!)
  (define out (p 'read-stdout))
  (p 'wait)"
  (fields handle argv)

  (constructor (av . rest)
    (let* ((cfg (%os-parse-opts rest
                  '((cwd . #f) (env . #f) (stdin . #t) (stdout . #t)
                    (stderr . #t) (merge-stderr? . #f))))
           (av-list (if (string? av) (shell-split av) (map %os-to-str av))))
      (setq argv av-list
            handle (os-proc-spawn
                     av-list
                     (dict-ref cfg 'cwd)
                     (dict-ref cfg 'env)
                     (dict-ref cfg 'stdin)
                     (dict-ref cfg 'stdout)
                     (dict-ref cfg 'stderr)
                     (dict-ref cfg 'merge-stderr?)))))

  (method (pid) "Return OS process ID (integer)." (os-proc-pid handle))
  (method (alive?) "Return `#t` if process has not yet exited." (os-proc-alive? handle))
  (method (poll) "Non-blocking status check: returns exit code integer or `#f` if still running." (os-proc-poll handle))
  (method (wait . rest)
    "Wait for process exit (optional timeout in seconds; returns exit code or `#f` on timeout)."
    (if (null? rest)
        (os-proc-wait handle)
        (os-proc-wait handle (* 1000.0 (car rest)))))
  (method (kill! . rest)
    "Send signal (default `'SIGTERM`, or `'SIGKILL`, etc.) to this process."
    (if (null? rest)
        (os-proc-kill handle 'SIGTERM)
        (os-proc-kill handle (car rest)))
    self)
  (method (terminate!) "Send `SIGTERM` to this process." (os-proc-kill handle 'SIGTERM) self)
  (method (write! data) "Write string `data` to child stdin." (os-proc-write handle data))
  (method (close-stdin!) "Close child stdin (sending EOF)." (os-proc-close-stdin handle) self)
  (method (read-stdout . rest) "Read from child stdout (optional `max-bytes`; default reads to EOF)."
    (apply os-proc-read-stdout handle rest))
  (method (read-stderr . rest) "Read from child stderr." (apply os-proc-read-stderr handle rest))
  (method (communicate . rest)
    "Simultaneously feed optional `input` string, drain stdout & stderr without deadlock, and wait.
Options: `'input #f`, `'timeout #f` (seconds). Returns a `CmdResult`."
    (let* ((cfg (%os-parse-opts rest '((input . #f) (timeout . #f))))
           (inp (dict-ref cfg 'input))
           (to  (dict-ref cfg 'timeout))
           (res (os-proc-communicate handle inp (if to (* 1000.0 to) -1.0))))
      (CmdResult argv
                 (dict-ref res 'status)
                 (dict-ref res 'stdout)
                 (dict-ref res 'stderr)
                 'timed-out? (dict-ref res 'timed-out?)
                 'signal (dict-ref res 'signal)
                 'pid (dict-ref res 'pid)))))

;; ==================== High-Level Subprocess Runners ====================

(define (spawn argv . rest)
  "Spawn a background child `Process` without invoking a shell.
`argv` is a list of strings/symbols (or a command string parsed via `shell-split`).
Options: `'cwd`, `'env` (dict), `'stdin` (#t/#f), `'stdout` (#t/#f), `'stderr` (#t/#f), `'merge-stderr?` (#f)."
  (apply Process argv rest))

(define (run argv . rest)
  "Execute `argv` safely via `fork`/`execvp` (no shell injection!) and return a `CmdResult`.
Options: `'cwd #f`, `'env #f`, `'input #f`, `'timeout #f` (seconds), `'check? #f`, `'merge-stderr? #f`."
  (let* ((cfg (%os-parse-opts rest
                '((cwd . #f) (env . #f) (input . #f) (timeout . #f)
                  (check? . #f) (merge-stderr? . #f))))
         (p (Process argv
                     'cwd (dict-ref cfg 'cwd)
                     'env (dict-ref cfg 'env)
                     'stdin #t 'stdout #t 'stderr #t
                     'merge-stderr? (dict-ref cfg 'merge-stderr?)))
         (res (p 'communicate 'input (dict-ref cfg 'input) 'timeout (dict-ref cfg 'timeout))))
    (when (dict-ref cfg 'check?) (res 'check!))
    res))

(define (capture argv . rest)
  "Run `argv`, assert status 0, and return trimmed stdout string."
  (let ((res (apply run argv (append rest '(check? #t)))))
    (res 'text)))

(define (capture-lines argv . rest)
  "Run `argv`, assert status 0, and return list of stdout lines."
  (let ((res (apply run argv (append rest '(check? #t)))))
    (res 'lines)))

(define (shell cmd . rest)
  "Run command string `cmd` via `/bin/sh -c` and return a `CmdResult`.
Accepts the same options as `run` (`'cwd`, `'env`, `'input`, `'timeout`, `'check?`, `'merge-stderr?`)."
  (apply run (list "/bin/sh" "-c" (%os-to-str cmd)) rest))

(define (pipeline cmds . rest)
  "Run a list of `argv` commands connected by real POSIX OS kernel `pipe()`s (`cmd1 | cmd2 | ...`).
Options: `'cwd #f`, `'env #f`, `'input #f`, `'timeout #f` (seconds), `'check? #f`.
Returns a `CmdResult` with `'statuses` containing the exit code of every stage."
  (let* ((cfg (%os-parse-opts rest
                '((cwd . #f) (env . #f) (input . #f) (timeout . #f) (check? . #f))))
         (stages (map (lambda (c) (if (string? c) (shell-split c) (map %os-to-str c))) cmds))
         (to (dict-ref cfg 'timeout))
         (res (os-proc-pipeline stages
                                (dict-ref cfg 'cwd)
                                (dict-ref cfg 'env)
                                (dict-ref cfg 'input)
                                (if to (* 1000.0 to) -1.0)))
         (cr (CmdResult stages
                        (dict-ref res 'status)
                        (dict-ref res 'stdout)
                        (dict-ref res 'stderr)
                        'statuses (dict-ref res 'statuses)
                        'timed-out? (dict-ref res 'timed-out?))))
    (when (dict-ref cfg 'check?) (cr 'check!))
    cr))
