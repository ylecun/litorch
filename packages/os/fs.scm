;; ============================================================================
;; packages/os/fs.scm — Filesystem, `shutil`-Style Ops, Globbing, Walk & Scoped Helpers
;; ============================================================================

(define (human-bytes n)
  "Format byte count `n` into a human-readable string (e.g. `1.5 KiB`, `42.3 MiB`)."
  (let loop ((val (* 1.0 n)) (units '("B" "KiB" "MiB" "GiB" "TiB" "PiB")))
    (if (or (< (abs val) 1024.0) (null? (cdr units)))
        (if (string=? (car units) "B")
            (format "~a B" (round val))
            (format "~a ~a" (%os-fmt-fixed val 1) (car units)))
        (loop (/ val 1024.0) (cdr units)))))

(define (read-lines path)
  "Read file `path` and return a list of lines (with `\\r?\\n` stripped)."
  (os-str-lines (read-file (%os-to-str path))))

(define (write-lines path lines)
  "Write list of strings `lines` to `path`, each terminated by `\\n`."
  (write-file (%os-to-str path)
              (if (null? lines) "" (string-append (string-join lines "\n") "\n"))))

(define (append-file path text)
  "Append string `text` to file `path`."
  (os-append-file (%os-to-str path) text))

(define (file-size path)
  "Return size in bytes of `path`."
  (dict-ref (posix-stat (%os-to-str path)) 'size))

(define (file-mtime path)
  "Return modification time (Unix epoch float) of `path`."
  (dict-ref (posix-stat (%os-to-str path)) 'mtime))

(define (file-mode path)
  "Return permission mode bits (integer) of `path`."
  (dict-ref (posix-stat (%os-to-str path)) 'mode))

(define (file-type path)
  "Return symbolic file type of `path` (`'file`, `'dir`, `'symlink`, `'fifo`, `'socket`, etc.)."
  (dict-ref (posix-lstat (%os-to-str path)) 'type))

(define (glob pattern)
  "Expand POSIX wildcard `pattern` (including recursive `**` globbing) into a sorted list of paths."
  (posix-glob (%os-to-str pattern)))

(define (rglob root pattern)
  "Recursively find paths matching wildcard `pattern` under `root`."
  (posix-glob (path-join (%os-to-str root) "**" pattern)))

(define (walk root . rest)
  "Recursively traverse directory `root` like Python `os.walk`.
Returns a list of `(list dirpath subdirs files)` triples.
Options: `'follow-links? #f`, `'include-hidden? #t`, `'max-depth #f`."
  (let* ((cfg (%os-parse-opts rest '((follow-links? . #f) (include-hidden? . #t) (max-depth . #f))))
         (follow? (dict-ref cfg 'follow-links?))
         (hidden? (dict-ref cfg 'include-hidden?))
         (max-d   (dict-ref cfg 'max-depth))
         (acc '()))
    (let rec ((dir (%os-to-str root)) (depth 0))
      (let* ((entries (try (posix-listdir dir) (catch _ '())))
             (entries (if hidden?
                          entries
                          (filter (lambda (nm) (not (os-str-starts-with? nm "."))) entries)))
             (subdirs '())
             (files '()))
        (for-each
          (lambda (nm)
            (let* ((full (path-join dir nm))
                   (st (try (if follow? (posix-stat full) (posix-lstat full)) (catch _ #f)))
                   (tp (and st (dict-ref st 'type))))
              (if (eq? tp 'dir)
                  (set! subdirs (cons nm subdirs))
                  (set! files (cons nm files)))))
          entries)
        (set! subdirs (reverse subdirs))
        (set! files (reverse files))
        (set! acc (cons (list dir subdirs files) acc))
        (when (or (not max-d) (< depth max-d))
          (for-each (lambda (sd) (rec (path-join dir sd) (+ depth 1))) subdirs))))
    (reverse acc)))

(define (copy-file src dst . rest)
  "Copy regular file `src` to `dst` (or into directory `dst`), preserving permissions."
  (let* ((s (%os-to-str src))
         (d0 (%os-to-str dst))
         (d (if (directory? d0) (path-join d0 (path-basename s)) d0))
         (overwrite? (if (pair? rest) (car rest) #t)))
    (os-copy-file s d overwrite?)
    (try (posix-chmod d (dict-ref (posix-stat s) 'mode)) (catch _ #f))
    d))

(define (copy-tree src dst)
  "Recursively copy directory tree `src` to `dst`."
  (let ((s (%os-to-str src))
        (d (%os-to-str dst)))
    (mkdir-p d)
    (for-each
      (lambda (triple)
        (let* ((cur (car triple))
               (subdirs (cadr triple))
               (files (caddr triple))
               (rel (if (string=? cur s) "" (path-rel cur s)))
               (target-dir (if (string=? rel "") d (path-join d rel))))
          (mkdir-p target-dir)
          (for-each (lambda (sd) (mkdir-p (path-join target-dir sd))) subdirs)
          (for-each (lambda (f)
                      (let ((sf (path-join cur f))
                            (df (path-join target-dir f)))
                        (if (os-symlink? sf)
                            (begin
                              (when (or (file-exists? df) (os-symlink? df)) (posix-unlink df))
                              (posix-symlink (posix-readlink sf) df))
                            (copy-file sf df #t))))
                    files)))
      (walk s))
    d))

(define (move src dst)
  "Move/rename file or directory `src` to `dst` (handles cross-device fallback)."
  (let* ((s (%os-to-str src))
         (d0 (%os-to-str dst))
         (d (if (directory? d0) (path-join d0 (path-basename s)) d0)))
    (try (begin (posix-rename s d) d)
         (catch _
           (if (directory? s)
               (begin (copy-tree s d) (os-remove-tree s) d)
               (begin (copy-file s d #t) (posix-unlink s) d))))))

(define (remove path . rest)
  "Remove file or symlink `path` (pass `'force? #t` to ignore missing files)."
  (let* ((p (%os-to-str path))
         (cfg (%os-parse-opts rest '((force? . #f)))))
    (if (or (file-exists? p) (os-symlink? p))
        (if (and (directory? p) (not (os-symlink? p)))
            (posix-rmdir p)
            (posix-unlink p))
        (unless (dict-ref cfg 'force?)
          (error "remove: no such file or directory:" p)))
    #t))

(define (remove-tree path . rest)
  "Recursively remove file or directory tree `path`. Returns count of removed entries."
  (let* ((p (%os-to-str path))
         (cfg (%os-parse-opts rest '((force? . #f)))))
    (if (or (file-exists? p) (os-symlink? p))
        (os-remove-tree p)
        (if (dict-ref cfg 'force?)
            0
            (error "remove-tree: no such file or directory:" p)))))

(define (disk-usage . rest)
  "Return filesystem space dict (`total`, `used`, `free`, `available`, `percent`) for `path` (default `.`)."
  (os-disk-usage (if (null? rest) "." (%os-to-str (car rest)))))

;; ==================== Temporary Files & Scoped Context Helpers ====================

(define (temp-dir . rest)
  "Create a secure unique temporary directory and return its path string."
  (if (null? rest)
      (os-mkdtemp)
      (os-mkdtemp (path-join (os-tmpdir) (string-append (%os-to-str (car rest)) "_XXXXXX")))))

(define (temp-file . rest)
  "Create a secure unique temporary file (closing its FD) and return its path string."
  (let ((pair (if (null? rest)
                  (os-mkstemp)
                  (os-mkstemp (path-join (os-tmpdir) (string-append (%os-to-str (car rest)) "_XXXXXX"))))))
    (posix-close (car pair))
    (cadr pair)))

(define (call-with-temp-dir fn . rest)
  "Create a temporary directory, call `(fn dir-path)`, and recursively clean it up on exit."
  (let ((d (apply temp-dir rest)))
    (try (let ((res (fn d)))
           (try (os-remove-tree d) (catch _ #f))
           res)
         (catch err
           (try (os-remove-tree d) (catch _ #f))
           (error err)))))

(define (call-with-temp-file fn . rest)
  "Create a temporary file, call `(fn file-path)`, and remove it on exit."
  (let ((f (apply temp-file rest)))
    (try (let ((res (fn f)))
           (try (posix-unlink f) (catch _ #f))
           res)
         (catch err
           (try (posix-unlink f) (catch _ #f))
           (error err)))))

(define-macro (with-temp-dir var . body)
  "Evaluate `body...` with `var` bound to a fresh temporary directory that is automatically deleted afterward."
  `(,call-with-temp-dir (lambda (,var) ,@body)))

(define-macro (with-temp-file var . body)
  "Evaluate `body...` with `var` bound to a fresh temporary file path that is automatically deleted afterward."
  `(,call-with-temp-file (lambda (,var) ,@body)))

(define (call-with-cwd dir fn)
  "Temporarily change working directory to `dir`, invoke `(fn)`, and restore previous cwd."
  (let ((old (posix-getcwd)))
    (posix-chdir (%os-to-str dir))
    (try (let ((res (fn)))
           (posix-chdir old)
           res)
         (catch err
           (try (posix-chdir old) (catch _ #f))
           (error err)))))

(define-macro (with-cwd dir . body)
  "Evaluate `body...` with working directory temporarily set to `dir`, restoring cwd even on error."
  `(,call-with-cwd ,dir (lambda () ,@body)))

(define (call-with-env bindings fn)
  "Temporarily apply environment alist `((KEY . VAL) ...)` (value `#f` unsets), invoke `(fn)`, and restore."
  (let ((saved (map (lambda (kv)
                      (let ((k (%os-to-str (car kv))))
                        (cons k (posix-getenv k))))
                    bindings)))
    (for-each (lambda (kv)
                (let ((k (%os-to-str (car kv)))
                      (v (cdr kv)))
                  (if v (posix-setenv k (%os-to-str v) #t) (posix-unsetenv k))))
              bindings)
    (let ((restore (lambda ()
                     (for-each (lambda (kv)
                                 (if (cdr kv)
                                     (posix-setenv (car kv) (cdr kv) #t)
                                     (posix-unsetenv (car kv))))
                               saved))))
      (try (let ((res (fn))) (restore) res)
           (catch err (restore) (error err))))))

(define-macro (with-env bindings . body)
  "Evaluate `body...` with temporary environment variable bindings `((KEY . VAL) ...)`."
  `(,call-with-env ,bindings (lambda () ,@body)))
