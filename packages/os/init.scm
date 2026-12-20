;; ============================================================================
;; packages/os/init.scm — System, POSIX & Lisp Shell Library (`os`)
;; ============================================================================
;;
;; Usage:
;;   (import "os" as 'os)       ; namespaced: os.ls, os.Path, os.run, os.http-get, ...
;;   (import "os")              ; global REPL shell mode: (ls), (cd "src"), (grep ...), ...
;;   (from-import "os" ls cd pwd grep find Path run pipeline)
;;
;; Native backend: `build/liblitorch_os.so` (built automatically by `make` or `make os`).

(define __doc__ "Comprehensive POSIX & OS interaction library with Lisp versions of common shell commands: low-level POSIX syscalls (FDs, pipes, poll, flock, stat, signals, uname, users/groups), Pythonic `Path` OOP class, filesystem & `shutil`-style operations, recursive `**` globbing & tempfiles, safe `argv`-based `Process` / `run` / real kernel `pipeline`, Lisp shell commands (`ls`, `ll`, `cd`, `pwd`, `find`, `grep`, `sed`, `tr`, `cut`, `wc`, `head`, `tail`, `sort-lines`, `uniq`, `diff-lines`, `tree`, `ps`, `df`, `du`, `free-mem`, `tar-*`, `gzip-*`, `zip-*`) with composable `|>` and `sh-pipe` macros, TCP/UDP sockets & HTTP client, time/dates, regex, SHA-256/MD5/CRC32/Base64, and JSON/CSV/INI/TOML I/O.")

;; Load native C++17 POSIX extension
(unless (try (begin posix-getpid #t) (catch _ #f))
  (let* ((exe-dir (executable-dir))
         (so (or (resolve-load-path "build/liblitorch_os.so")
                 (and (file-exists? "build/liblitorch_os.so") "build/liblitorch_os.so")
                 (and exe-dir (file-exists? (string-append exe-dir "/build/liblitorch_os.so"))
                      (string-append exe-dir "/build/liblitorch_os.so"))
                 (error "packages/os: build/liblitorch_os.so not found — run `make os`"))))
    (ffi-load-extension so)))

;; ==================== Shared Internal Helpers ====================

(define (%os-parse-opts opts defaults)
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs opts))
      (when (pair? xs)
        (when (null? (cdr xs))
          (error "os: missing value for keyword option" (car xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

(define (%os-split-pos-and-opts args valid-keys)
  ;; Splits `args` into `(cons positional-list opts-plist)` where the first symbol
  ;; belonging to `valid-keys` begins the keyword-option tail.
  (let loop ((xs args) (pos '()))
    (cond ((null? xs) (cons (reverse pos) '()))
          ((and (symbol? (car xs)) (memq (car xs) valid-keys))
           (cons (reverse pos) xs))
          (else (loop (cdr xs) (cons (car xs) pos))))))

(define (%os-merge-sort lst less?)
  (letrec ((merge
            (lambda (a b)
              (let loop ((a a) (b b) (acc '()))
                (cond ((null? a) (append (reverse acc) b))
                      ((null? b) (append (reverse acc) a))
                      ((less? (car b) (car a))
                       (loop a (cdr b) (cons (car b) acc)))
                      (else
                       (loop (cdr a) b (cons (car a) acc)))))))
           (split
            (lambda (xs)
              (let loop ((slow xs) (fast xs) (left '()))
                (if (or (null? fast) (null? (cdr fast)))
                    (cons (reverse left) slow)
                    (loop (cdr slow) (cddr fast) (cons (car slow) left))))))
           (msort
            (lambda (xs)
              (if (or (null? xs) (null? (cdr xs)))
                  xs
                  (let ((halves (split xs)))
                    (merge (msort (car halves)) (msort (cdr halves))))))))
    (msort lst)))

(define (%os-take lst n)
  (let loop ((xs lst) (k n) (acc '()))
    (if (or (<= k 0) (null? xs))
        (reverse acc)
        (loop (cdr xs) (- k 1) (cons (car xs) acc)))))

(define (%os-drop lst n)
  (let loop ((xs lst) (k n))
    (if (or (<= k 0) (null? xs))
        xs
        (loop (cdr xs) (- k 1)))))

(define (%os-to-str x)
  (cond ((string? x) x)
        ((symbol? x) (symbol->string x))
        ((number? x) (number->string x))
        ((and (instance? x) (responds-to? x 'str)) (x 'str))
        (else (format "~a" x))))

(define (%os-pad-left s width ch)
  (let ((n (string-length s)))
    (if (>= n width)
        s
        (let loop ((k (- width n)) (acc '()))
          (if (<= k 0)
              (string-append (string-join acc "") s)
              (loop (- k 1) (cons ch acc)))))))

(define (%os-pad-right s width ch)
  (let ((n (string-length s)))
    (if (>= n width)
        s
        (let loop ((k (- width n)) (acc '()))
          (if (<= k 0)
              (string-append s (string-join acc ""))
              (loop (- k 1) (cons ch acc)))))))

(define (%os-fmt-fixed x decimals)
  (let* ((scale (expt 10 decimals))
         (neg? (< x 0))
         (ax (abs x))
         (scaled (round (* ax scale)))
         (whole (quotient scaled scale))
         (frac (remainder scaled scale))
         (frac-str (%os-pad-left (number->string frac) decimals "0")))
    (if (= decimals 0)
        (string-append (if neg? "-" "") (number->string whole))
        (string-append (if neg? "-" "") (number->string whole) "." frac-str))))

(define (%os-parse-number s)
  (let ((t (os-str-trim (%os-to-str s))))
    (if (regex-match? "^[+-]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)([eE][+-]?[0-9]+)?$" t)
        (try (string->number t) (catch _ #f))
        #f)))

;; Load submodules in dependency order
(load "path.scm")
(load "fs.scm")
(load "proc.scm")
(load "shell.scm")
(load "net.scm")
(load "data_formats.scm")
