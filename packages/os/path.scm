;; ============================================================================
;; packages/os/path.scm — POSIX Path Manipulation, `which`, and `Path` OOP Class
;; ============================================================================

(define (path-absolute? p)
  "Return `#t` if path `p` starts with `/`."
  (let ((s (%os-to-str p)))
    (and (> (string-length s) 0) (eq? (string-ref s 0) #\/))))

(define (path-join . parts)
  "Join path segments cleanly with `/`. Any absolute segment resets the prefix."
  (let loop ((xs parts) (acc ""))
    (if (null? xs)
        (if (string=? acc "") "." acc)
        (let ((seg (%os-to-str (car xs))))
          (cond ((string=? seg "") (loop (cdr xs) acc))
                ((path-absolute? seg) (loop (cdr xs) seg))
                ((string=? acc "") (loop (cdr xs) seg))
                ((os-str-ends-with? acc "/") (loop (cdr xs) (string-append acc seg)))
                (else (loop (cdr xs) (string-append acc "/" seg))))))))

(define (path-norm p)
  "Lexically normalize a POSIX path (collapsing `//`, `.`, and `..` segments)."
  (let* ((s (%os-to-str p))
         (abs? (path-absolute? s))
         (raw-parts (os-str-split s "/")))
    (let loop ((xs raw-parts) (stack '()))
      (if (null? xs)
          (let ((segs (reverse stack)))
            (cond (abs? (string-append "/" (string-join segs "/")))
                  ((null? segs) ".")
                  (else (string-join segs "/"))))
          (let ((seg (car xs)))
            (cond ((or (string=? seg "") (string=? seg "."))
                   (loop (cdr xs) stack))
                  ((string=? seg "..")
                   (cond ((and (pair? stack) (not (string=? (car stack) "..")))
                          (loop (cdr xs) (cdr stack)))
                         (abs? (loop (cdr xs) stack))
                         (else (loop (cdr xs) (cons ".." stack)))))
                  (else (loop (cdr xs) (cons seg stack)))))))))

(define (path-strip-trailing-slash p)
  (let ((s (%os-to-str p)))
    (let loop ((k (string-length s)))
      (if (and (> k 1) (eq? (string-ref s (- k 1)) #\/))
          (loop (- k 1))
          (substring s 0 k)))))

(define (path-dirname p)
  "Return the parent directory portion of POSIX path `p`."
  (let* ((s (path-strip-trailing-slash p))
         (idx (os-str-rfind s "/")))
    (cond ((not idx) ".")
          ((= idx 0) "/")
          (else (substring s 0 idx)))))

(define (path-basename p)
  "Return the final path component of POSIX path `p`."
  (let* ((s (path-strip-trailing-slash p))
         (idx (os-str-rfind s "/")))
    (cond ((string=? s "/") "/")
          ((not idx) s)
          (else (substring s (+ idx 1) (string-length s))))))

(define (path-split p)
  "Split `p` into `(list dirname basename)`."
  (list (path-dirname p) (path-basename p)))

(define (path-split-ext p)
  "Split `p` into `(list root ext)` where `ext` includes the leading `.` (or `\"\"`)."
  (let* ((s (%os-to-str p))
         (base (path-basename s))
         (dot (os-str-rfind base ".")))
    (if (or (not dot) (= dot 0))
        (list s "")
        (let ((cut (- (string-length s) (- (string-length base) dot))))
          (list (substring s 0 cut) (substring s cut (string-length s)))))))

(define (path-ext p)
  "Return the file extension of `p` including the leading `.` (or `\"\"` if none)."
  (cadr (path-split-ext p)))

(define (path-stem p)
  "Return the basename of `p` without its final extension."
  (let* ((base (path-basename p))
         (dot (os-str-rfind base ".")))
    (if (or (not dot) (= dot 0))
        base
        (substring base 0 dot))))

(define (path-expand-user p)
  "Expand leading `~` or `~user` to the corresponding home directory."
  (let ((s (%os-to-str p)))
    (cond ((string=? s "~") (posix-home-dir))
          ((os-str-starts-with? s "~/")
           (path-join (posix-home-dir) (substring s 2 (string-length s))))
          ((os-str-starts-with? s "~")
           (let* ((slash (os-str-find s "/"))
                  (user (if slash (substring s 1 slash) (substring s 1 (string-length s))))
                  (rest (if slash (substring s (+ slash 1) (string-length s)) ""))
                  (home (posix-home-dir user)))
             (if home
                 (if (string=? rest "") home (path-join home rest))
                 s)))
          (else s))))

(define (path-expand-vars p)
  "Expand `$VAR` and `${VAR}` environment variable references in path `p`."
  (let* ((s (%os-to-str p))
         (s1 (let loop ((cur s))
               (let ((m (regex-search "\\$\\{([A-Za-z_][A-Za-z0-9_]*)\\}" cur)))
                 (if (not m)
                     cur
                     (let* ((var (cadr (dict-ref m 'groups)))
                            (val (or (posix-getenv var) ""))
                            (st  (dict-ref m 'start))
                            (en  (dict-ref m 'end)))
                       (loop (string-append (substring cur 0 st) val
                                            (substring cur en (string-length cur))))))))))
    (let loop ((cur s1))
      (let ((m (regex-search "\\$([A-Za-z_][A-Za-z0-9_]*)" cur)))
        (if (not m)
            cur
            (let* ((var (cadr (dict-ref m 'groups)))
                   (val (or (posix-getenv var) ""))
                   (st  (dict-ref m 'start))
                   (en  (dict-ref m 'end)))
              (loop (string-append (substring cur 0 st) val
                                   (substring cur en (string-length cur))))))))))

(define (path-abs p)
  "Return normalized absolute path of `p` (expanding `~` and prepending `cwd` if relative)."
  (let ((s (path-expand-user p)))
    (path-norm (if (path-absolute? s) s (path-join (posix-getcwd) s)))))

(define (path-rel p . rest)
  "Return relative path to `p` from `base` (defaults to current working directory)."
  (let* ((base (if (null? rest) (posix-getcwd) (car rest)))
         (ap (os-str-split (path-abs p) "/"))
         (ab (os-str-split (path-abs base) "/"))
         (clean (lambda (xs) (filter (lambda (x) (not (string=? x ""))) xs)))
         (sp (clean ap))
         (sb (clean ab)))
    (let loop ((a sp) (b sb))
      (if (and (pair? a) (pair? b) (string=? (car a) (car b)))
          (loop (cdr a) (cdr b))
          (let* ((ups (map (lambda (_) "..") b))
                 (segs (append ups a)))
            (if (null? segs) "." (string-join segs "/")))))))

(define (path-match? pattern path)
  "Match `path` (or its basename) against POSIX shell wildcard `pattern`."
  (let ((s (%os-to-str path)))
    (or (posix-fnmatch pattern s)
        (posix-fnmatch pattern (path-basename s)))))

(define (which cmd . rest)
  "Locate executable `cmd` in `$PATH` (or custom search path list). Returns full path string or `#f`."
  (let ((name (%os-to-str cmd)))
    (if (os-str-find name "/")
        (if (and (regular-file? name) (posix-access name 'x)) name #f)
        (let* ((dirs (if (pair? rest)
                         (car rest)
                         (os-str-split (or (posix-getenv "PATH") "/usr/local/bin:/usr/bin:/bin") ":"))))
          (let loop ((ds dirs))
            (if (null? ds)
                #f
                (let ((cand (path-join (car ds) name)))
                  (if (and (regular-file? cand) (posix-access cand 'x))
                      cand
                      (loop (cdr ds))))))))))

;; ==================== Python `pathlib`-Style `Path` Class ====================

(define-class Path ()
  "Object-oriented POSIX path handle inspired by Python's `pathlib.Path`.
Example:
  (define p ((Path \"/tmp\") 'join \"demo\" \"hello.txt\"))
  ((p 'parent) 'mkdir! #t)
  (p 'write-text! \"hello\\n\")
  (p 'read-text)"
  (fields raw)

  (constructor parts
    "Construct a `Path` from one or more path segments (defaults to `.`)."
    (setq raw (if (null? parts)
                  "."
                  (path-norm (apply path-join (map %os-to-str parts))))))

  (method (str) "Return the underlying path string." raw)
  (method (name) "Return final path component (basename)." (path-basename raw))
  (method (stem) "Return basename without final suffix." (path-stem raw))
  (method (suffix) "Return final file extension including `.`." (path-ext raw))
  (method (parent) "Return parent directory as a `Path`." (Path (path-dirname raw)))
  (method (join . parts) "Join sub-paths and return a new `Path`." (Path (apply path-join raw parts)))
  (method (with-name nm) "Return a new `Path` with the basename replaced by `nm`." (Path (path-join (path-dirname raw) nm)))
  (method (with-suffix ext)
    "Return a new `Path` with the file extension replaced by `ext`."
    (let ((root (car (path-split-ext raw))))
      (Path (string-append root ext))))
  (method (expand-user) "Return a `Path` with leading `~` expanded." (Path (path-expand-user raw)))
  (method (abs) "Return normalized absolute `Path`." (Path (path-abs raw)))
  (method (resolve) "Resolve symlinks and return canonical `Path`." (Path (canonical-path raw)))
  (method (relative-to base) "Return `Path` relative to `base`." (Path (path-rel raw base)))
  (method (absolute?) "Return `#t` if path is absolute." (path-absolute? raw))

  ;; Existence & metadata
  (method (exists?) "Return `#t` if path exists." (file-exists? raw))
  (method (file?) "Return `#t` if path is a regular file." (regular-file? raw))
  (method (dir?) "Return `#t` if path is a directory." (directory? raw))
  (method (symlink?) "Return `#t` if path is a symbolic link." (os-symlink? raw))
  (method (stat) "Return `posix-stat` metadata dictionary." (posix-stat raw))
  (method (lstat) "Return `posix-lstat` metadata dictionary (does not follow symlinks)." (posix-lstat raw))
  (method (size) "Return file size in bytes." (dict-ref (posix-stat raw) 'size))
  (method (mtime) "Return modification timestamp (Unix epoch float)." (dict-ref (posix-stat raw) 'mtime))

  ;; I/O
  (method (read-text) "Read entire file contents as a string." (read-file raw))
  (method (write-text! s) "Write string `s` to file, replacing contents." (write-file raw s) self)
  (method (append-text! s) "Append string `s` to file." (os-append-file raw s) self)
  (method (read-lines) "Read file as a list of lines (newlines stripped)." (os-str-lines (read-file raw)))
  (method (write-lines! lines)
    "Write list of lines joined by newlines to file."
    (write-file raw (if (null? lines) "" (string-append (string-join lines "\n") "\n")))
    self)
  (method (read-bytes) "Read file contents as a byte vector (integers 0..255)." (os-read-bytes raw))
  (method (write-bytes! data) "Write string or byte vector/list to file." (os-write-bytes raw data) self)

  ;; Directory & filesystem mutations
  (method (list)
    "Return sorted list of child `Path` objects inside this directory."
    (map (lambda (nm) (Path (path-join raw nm))) (posix-listdir raw)))
  (method (glob pattern)
    "Return matching `Path` objects relative to this directory."
    (map Path (posix-glob (path-join raw pattern))))
  (method (rglob pattern)
    "Recursively match `pattern` under this directory, returning `Path` objects."
    (map Path (posix-glob (path-join raw "**" pattern))))
  (method (mkdir! . rest)
    "Create directory. Pass `#t` (or `'parents`) to create parents and ignore existing."
    (let ((parents? (and (pair? rest) (car rest))))
      (if parents?
          (mkdir-p raw)
          (posix-mkdir raw))
      self))
  (method (touch!)
    "Create empty file if missing, or update its mtime."
    (if (file-exists? raw)
        (posix-utimes raw)
        (write-file raw ""))
    self)
  (method (chmod! mode) "Change POSIX file permissions (integer mode, e.g. #o755 or 493)." (posix-chmod raw mode) self)
  (method (unlink! . rest)
    "Remove file or symlink. Pass `#t` for missing-ok."
    (let ((missing-ok? (and (pair? rest) (car rest))))
      (when (or (not missing-ok?) (file-exists? raw) (os-symlink? raw))
        (posix-unlink raw))
      self))
  (method (rmdir!) "Remove empty directory." (posix-rmdir raw) self)
  (method (rmtree!) "Recursively remove directory tree or file." (os-remove-tree raw) self)
  (method (copy-to! dst)
    "Copy file to `dst`, returning destination `Path`."
    (let ((d (%os-to-str dst)))
      (os-copy-file raw d #t)
      (Path d)))
  (method (move-to! dst)
    "Move/rename path to `dst`, returning destination `Path`."
    (let ((d (%os-to-str dst)))
      (posix-rename raw d)
      (Path d)))
  (method (symlink-to! target)
    "Create a symlink at this path pointing to `target`."
    (posix-symlink (%os-to-str target) raw)
    self)
  (method (readlink) "Read target of symlink as a `Path`." (Path (posix-readlink raw)))
  (method (sha256) "Compute SHA-256 hex digest of this file." (hash-sha256-file raw))
  (method (md5) "Compute MD5 hex digest of this file." (hash-md5-file raw)))
