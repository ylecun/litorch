;; ============================================================================
;; packages/os/shell.scm — Lisp Versions of Common POSIX Shell Commands & Pipelines
;; ============================================================================
;;
;; All commands return structured Lisp values (strings, lists, dicts) so they
;; compose naturally with `map`, `filter`, `fold-left`, and the `|>` pipeline macro!

;; ==================== Directory Navigation (`pwd`, `cd`, `pushd`, `popd`, `dirs`) ====================

(define *os-oldpwd* (posix-getcwd))
(define *os-dirstack* '())

(define (pwd)
  "Return the current working directory path string (POSIX `pwd`)."
  (posix-getcwd))

(define (cd . rest)
  "Change working directory (POSIX `cd`).
`(cd)` jumps to `$HOME`; `(cd \"-\")` switches to previous directory; supports `~` expansion.
Returns the new working directory string."
  (let* ((cur (posix-getcwd))
         (raw (if (null? rest) "~" (%os-to-str (car rest))))
         (target (if (string=? raw "-") *os-oldpwd* (path-expand-user raw))))
    (posix-chdir target)
    (set! *os-oldpwd* cur)
    (posix-setenv "OLDPWD" cur #t)
    (let ((now (posix-getcwd)))
      (posix-setenv "PWD" now #t)
      now)))

(define (pushd dir)
  "Push current directory onto `*os-dirstack*`, `cd` to `dir`, and return the directory stack."
  (let ((cur (posix-getcwd)))
    (cd dir)
    (set! *os-dirstack* (cons cur *os-dirstack*))
    (cons (posix-getcwd) *os-dirstack*)))

(define (popd)
  "Pop top directory from `*os-dirstack*`, `cd` to it, and return the new working directory."
  (when (null? *os-dirstack*)
    (error "popd: directory stack empty"))
  (let ((top (car *os-dirstack*)))
    (set! *os-dirstack* (cdr *os-dirstack*))
    (cd top)))

(define (dirs)
  "Return list `(current-dir . *os-dirstack*)`."
  (cons (posix-getcwd) *os-dirstack*))

;; ==================== Listing & Inspection (`ls`, `ll`, `tree`, `stat`, `du`, `df`) ====================

(define (stat path)
  "Return metadata dictionary for `path` (following symlinks; POSIX `stat`)."
  (posix-stat (%os-to-str path)))

(define (lstat path)
  "Return metadata dictionary for `path` without following symlinks (POSIX `lstat`)."
  (posix-lstat (%os-to-str path)))

(define (ls . args)
  "Lisp version of POSIX `ls`.
Usage: `(ls [path] ['all? #f] ['long? #f] ['sort 'name|'size|'mtime] ['reverse? #f] ['full-path? #f])`.
Without `'long? #t`, returns a list of filename strings.
With `'long? #t`, returns a list of metadata dicts (with `'name`, `'path`, `'perms`, `'size`, `'mtime`, `'user`, `'group`, `'type`, `'target`)."
  (let* ((split (%os-split-pos-and-opts args '(all? long? sort reverse? full-path?)))
         (pos (car split))
         (cfg (%os-parse-opts (cdr split)
                '((all? . #f) (long? . #f) (sort . name) (reverse? . #f) (full-path? . #f))))
         (target (if (null? pos) "." (%os-to-str (car pos))))
         (all? (dict-ref cfg 'all?))
         (long? (dict-ref cfg 'long?))
         (sort-by (dict-ref cfg 'sort))
         (rev? (dict-ref cfg 'reverse?))
         (full? (dict-ref cfg 'full-path?)))
    (if (and (not (directory? target)) (file-exists? target))
        (if long?
            (let ((d (posix-lstat target)))
              (dict-set! d 'name (path-basename target))
              (dict-set! d 'path target)
              (list d))
            (list target))
        (let* ((raw (posix-listdir target #f))
               (filtered (if all?
                             raw
                             (filter (lambda (nm) (not (os-str-starts-with? nm "."))) raw)))
               (records
                (map (lambda (nm)
                       (let* ((p (if (string=? target ".") nm (path-join target nm)))
                              (need-st? (or long? (not (eq? sort-by 'name))))
                              (d (if need-st?
                                     (try (posix-lstat p) (catch _ (make-dict 'size 0 'mtime 0.0 'type 'other 'perms "??????????")))
                                     (make-dict))))
                         (dict-set! d 'name nm)
                         (dict-set! d 'path p)
                         (when (and long? (eq? (dict-ref d 'type #f) 'symlink))
                           (dict-set! d 'target (try (posix-readlink p) (catch _ ""))))
                         d))
                     filtered))
               (cmp (cond ((eq? sort-by 'size)
                           (lambda (a b) (> (dict-ref a 'size 0) (dict-ref b 'size 0))))
                          ((eq? sort-by 'mtime)
                           (lambda (a b) (> (dict-ref a 'mtime 0.0) (dict-ref b 'mtime 0.0))))
                          (else
                           (lambda (a b) (string<? (dict-ref a 'name) (dict-ref b 'name))))))
               (sorted (%os-merge-sort records cmp))
               (ordered (if rev? (reverse sorted) sorted)))
          (if long?
              ordered
              (map (lambda (d) (dict-ref d (if full? 'path 'name))) ordered))))))

(define (ll . args)
  "Long directory listing (`ls` with `'long? #t`); prints formatted table when `'print? #t` is passed, and returns the list of metadata dicts."
  (let* ((split (%os-split-pos-and-opts args '(all? sort reverse? print?)))
         (pos (car split))
         (cfg (%os-parse-opts (cdr split) '((all? . #f) (sort . name) (reverse? . #f) (print? . #f))))
         (target (if (null? pos) "." (car pos)))
         (entries (ls target 'all? (dict-ref cfg 'all?) 'long? #t
                      'sort (dict-ref cfg 'sort) 'reverse? (dict-ref cfg 'reverse?))))
    (when (dict-ref cfg 'print?)
      (for-each
        (lambda (e)
          (let* ((nm (dict-ref e 'name))
                 (tgt (dict-ref e 'target #f))
                 (disp (if tgt (string-append nm " -> " tgt) nm)))
            (println (format "~a ~a ~a ~a ~a ~a"
                             (dict-ref e 'perms "----------")
                             (%os-pad-left (number->string (dict-ref e 'nlink 1)) 3 " ")
                             (%os-pad-right (dict-ref e 'user "") 8 " ")
                             (%os-pad-left (human-bytes (dict-ref e 'size 0)) 9 " ")
                             (time-format "%Y-%m-%d %H:%M" (dict-ref e 'mtime 0.0))
                             disp))))
        entries))
    entries))

(define (tree . args)
  "Render an ASCII directory tree string for `path` (default `.`).
Options: `'max-depth #f`, `'all? #f`, `'dirs-only? #f`."
  (let* ((split (%os-split-pos-and-opts args '(max-depth all? dirs-only?)))
         (pos (car split))
         (cfg (%os-parse-opts (cdr split) '((max-depth . #f) (all? . #f) (dirs-only? . #f))))
         (root (if (null? pos) "." (%os-to-str (car pos))))
         (max-d (dict-ref cfg 'max-depth))
         (all? (dict-ref cfg 'all?))
         (dirs-only? (dict-ref cfg 'dirs-only?))
         (lines (list root)))
    (let rec ((dir root) (prefix "") (depth 0))
      (when (or (not max-d) (< depth max-d))
        (let* ((raw (try (posix-listdir dir) (catch _ '())))
               (raw (if all? raw (filter (lambda (nm) (not (os-str-starts-with? nm "."))) raw)))
               (raw (if dirs-only?
                        (filter (lambda (nm) (directory? (path-join dir nm))) raw)
                        raw))
               (n (length raw)))
          (let loop ((xs raw) (i 0))
            (when (pair? xs)
              (let* ((nm (car xs))
                     (last? (= (+ i 1) n))
                     (conn (if last? "└── " "├── "))
                     (full (path-join dir nm))
                     (is-dir? (and (directory? full) (not (os-symlink? full)))))
                (set! lines (cons (string-append prefix conn nm (if is-dir? "/" "")) lines))
                (when is-dir?
                  (rec full (string-append prefix (if last? "    " "│   ")) (+ depth 1)))
                (loop (cdr xs) (+ i 1))))))))
    (string-join (reverse lines) "\n")))

(define (du . args)
  "Compute total disk size in bytes for `path` (default `.`). Pass `'human? #t` for formatted string."
  (let* ((split (%os-split-pos-and-opts args '(human?)))
         (pos (car split))
         (cfg (%os-parse-opts (cdr split) '((human? . #f))))
         (root (if (null? pos) "." (%os-to-str (car pos))))
         (total
          (if (not (directory? root))
              (dict-ref (posix-lstat root) 'size)
              (fold-left
                (lambda (acc triple)
                  (let ((d (car triple))
                        (fs (caddr triple)))
                    (+ acc
                       (fold-left
                         (lambda (s f)
                           (+ s (try (dict-ref (posix-lstat (path-join d f)) 'size) (catch _ 0))))
                         0 fs))))
                0 (walk root)))))
    (if (dict-ref cfg 'human?) (human-bytes total) total)))

(define (df . rest)
  "Return disk usage dict for filesystem containing `path` (default `.`) (POSIX `df`)."
  (let ((d (apply disk-usage rest)))
    (dict-set! d 'total-human (human-bytes (dict-ref d 'total)))
    (dict-set! d 'used-human (human-bytes (dict-ref d 'used)))
    (dict-set! d 'available-human (human-bytes (dict-ref d 'available)))
    d))

;; ==================== File Manipulation (`touch`, `mkdir`, `rmdir`, `cp`, `mv`, `rm`, `ln`, `chmod`, `chown`) ====================

(define (touch . paths)
  "Create empty file(s) if missing or update their modification timestamps (POSIX `touch`)."
  (for-each (lambda (p)
              (let ((s (%os-to-str p)))
                (if (file-exists? s)
                    (posix-utimes s)
                    (write-file s ""))))
            paths)
  (if (= (length paths) 1) (%os-to-str (car paths)) (map %os-to-str paths)))

(define (mkdir path . rest)
  "Create directory `path`. Options: `'parents? #t` (like `mkdir -p`), `'mode #o755`."
  (let* ((p (%os-to-str path))
         (cfg (%os-parse-opts rest '((parents? . #t) (mode . 493)))))
    (if (dict-ref cfg 'parents?)
        (mkdir-p p)
        (posix-mkdir p (dict-ref cfg 'mode)))
    p))

(define (rmdir path)
  "Remove empty directory `path` (POSIX `rmdir`)."
  (posix-rmdir (%os-to-str path)))

(define (cp src dst . rest)
  "Copy file or directory `src` to `dst` (POSIX `cp`). Pass `'recursive? #t` for directories."
  (let* ((s (%os-to-str src))
         (d (%os-to-str dst))
         (cfg (%os-parse-opts rest '((recursive? . #f)))))
    (if (directory? s)
        (if (dict-ref cfg 'recursive?)
            (copy-tree s d)
            (error "cp: source is a directory (pass 'recursive? #t):" s))
        (copy-file s d #t))))

(define (mv src dst)
  "Move or rename `src` to `dst` (POSIX `mv`)."
  (move src dst))

(define (rm path . rest)
  "Remove file, symlink, or directory (POSIX `rm`). Options: `'recursive? #f`, `'force? #f`."
  (let* ((p (%os-to-str path))
         (cfg (%os-parse-opts rest '((recursive? . #f) (force? . #f)))))
    (if (dict-ref cfg 'recursive?)
        (remove-tree p 'force? (dict-ref cfg 'force?))
        (remove p 'force? (dict-ref cfg 'force?)))))

(define (ln target link-name . rest)
  "Create a hard link or symbolic link (POSIX `ln`). Options: `'symbolic? #t`, `'force? #f`."
  (let* ((t (%os-to-str target))
         (l (%os-to-str link-name))
         (cfg (%os-parse-opts rest '((symbolic? . #t) (force? . #f)))))
    (when (and (dict-ref cfg 'force?) (or (file-exists? l) (os-symlink? l)))
      (posix-unlink l))
    (if (dict-ref cfg 'symbolic?)
        (posix-symlink t l)
        (posix-link t l))
    l))

(define (chmod mode path)
  "Change file permissions on `path`. `mode` may be an integer (e.g. 493 = 0755) or octal string (e.g. `\"755\"`)."
  (let ((m (if (string? mode)
               (fold-left (lambda (acc i)
                            (+ (* acc 8) (- (os-byte-at mode i) 48)))
                          0 (iota (string-length mode)))
               mode)))
    (posix-chmod (%os-to-str path) m)))

(define (chown uid gid path)
  "Change file owner/group (integer `uid` and `gid`, or `-1` to leave unchanged)."
  (posix-chown (%os-to-str path) uid gid))

(define (mktemp . rest)
  "Create a unique temporary file (or directory when `'dir? #t`) and return its path."
  (let* ((split (%os-split-pos-and-opts rest '(dir?)))
         (pos (car split))
         (cfg (%os-parse-opts (cdr split) '((dir? . #f)))))
    (if (dict-ref cfg 'dir?)
        (apply temp-dir pos)
        (apply temp-file pos))))

(define (realpath p) "Return canonical resolved path (POSIX `realpath`)." (posix-realpath (%os-to-str p)))
(define (readlink p) "Return symlink target path (POSIX `readlink`)." (posix-readlink (%os-to-str p)))
(define (basename p) "Return final path component (POSIX `basename`)." (path-basename p))
(define (dirname p) "Return parent directory path (POSIX `dirname`)." (path-dirname p))

;; ==================== Text Input Normalization Helper ====================
;; Many Lisp shell text filters (`head`, `tail`, `wc`, `grep`, `sed`, `tr`, `cut`, `sort-lines`, `uniq`, `nl`, `rev`)
;; accept EITHER a list of lines, a `Path` object, a filename (if it exists), OR raw text!

(define (%os-input->lines src)
  (cond ((list? src) (map %os-to-str src))
        ((and (instance? src) (is-a? src Path)) (src 'read-lines))
        ((and (string? src) (not (os-str-find src "\n")) (regular-file? src))
         (read-lines src))
        ((string? src) (os-str-lines src))
        (else (os-str-lines (%os-to-str src)))))

(define (%os-input->text src)
  (cond ((list? src) (if (null? src) "" (string-append (string-join (map %os-to-str src) "\n") "\n")))
        ((and (instance? src) (is-a? src Path)) (src 'read-text))
        ((and (string? src) (not (os-str-find src "\n")) (regular-file? src))
         (read-file src))
        ((string? src) src)
        (else (%os-to-str src))))

;; ==================== Text Commands (`cat`, `tac`, `head`, `tail`, `wc`, `grep`, `sed`, `tr`, `cut`, `sort-lines`, `uniq`, `nl`, `rev`, `paste-lines`, `diff-lines`, `tee`, `echo`) ====================

(define (cat . paths)
  "Concatenate and return contents of one or more file paths (POSIX `cat`)."
  (string-join (map (lambda (p) (read-file (%os-to-str p))) paths) ""))

(define (tac src)
  "Return lines of `src` (file path, string, or line list) in reverse order (POSIX `tac`)."
  (reverse (%os-input->lines src)))

(define (head src . rest)
  "Return the first `n` (default 10) lines of `src` (file path, `Path`, string, or line list)."
  (let ((n (if (null? rest) 10 (car rest))))
    (%os-take (%os-input->lines src) n)))

(define (tail src . rest)
  "Return the last `n` (default 10) lines of `src` (file path, `Path`, string, or line list)."
  (let* ((n (if (null? rest) 10 (car rest)))
         (lines (%os-input->lines src))
         (len (length lines)))
    (%os-drop lines (max 0 (- len n)))))

(define (wc src)
  "Count lines, words, and bytes of `src` (file path, `Path`, string, or line list).
Returns dict `{lines, words, bytes}`."
  (let* ((text (%os-input->text src))
         (lines (os-str-lines text))
         (words (os-str-split text #f)))
    (make-dict 'lines (length lines) 'words (length words) 'bytes (string-length text))))

(define (grep pattern target . rest)
  "Lisp version of POSIX `grep` (ECMAScript regex).
`target` can be a file path, directory (with `'recursive? #t`), list of file paths, list of lines, or text string.
Options: `'icase? #f`, `'invert? #f`, `'line-numbers? #f`, `'count? #f`, `'recursive? #f`, `'files-only? #f`."
  (let* ((cfg (%os-parse-opts rest
                '((icase? . #f) (invert? . #f) (line-numbers? . #f)
                  (count? . #f) (recursive? . #f) (files-only? . #f)
                  (follow-links? . #f))))
         (icase? (dict-ref cfg 'icase?))
         (invert? (dict-ref cfg 'invert?))
         (lnum? (dict-ref cfg 'line-numbers?))
         (count? (dict-ref cfg 'count?))
         (rec? (dict-ref cfg 'recursive?))
         (files-only? (dict-ref cfg 'files-only?))
         (follow? (dict-ref cfg 'follow-links?))
         (match-line?
          (lambda (line)
            (let ((hit (not (not (regex-search pattern line icase?)))))
              (if invert? (not hit) hit))))
         (grep-lines
          (lambda (lines file-label)
            (let loop ((xs lines) (ln 1) (acc '()))
              (if (null? xs)
                  (reverse acc)
                  (let ((line (car xs)))
                    (if (match-line? line)
                        (loop (cdr xs) (+ ln 1)
                              (cons (cond ((and file-label lnum?) (make-dict 'file file-label 'line ln 'text line))
                                          (file-label (make-dict 'file file-label 'text line))
                                          (lnum? (cons ln line))
                                          (else line))
                                    acc))
                        (loop (cdr xs) (+ ln 1) acc))))))))
    (cond
      ;; Recursive directory search
      ((and (string? target) (directory? target))
       (unless rec? (error "grep: target is a directory (pass 'recursive? #t):" target))
       (let ((all-hits '())
             (hit-files '()))
         (for-each
           (lambda (triple)
             (let ((d (car triple)) (fs (caddr triple)))
               (for-each
                 (lambda (f)
                   (let ((fp (path-join d f)))
                     (when (or follow? (not (os-symlink? fp)))
                       (let* ((ls (try (read-lines fp) (catch _ '())))
                              (ms (grep-lines ls fp)))
                         (when (pair? ms)
                           (set! hit-files (cons fp hit-files))
                           (set! all-hits (append all-hits ms)))))))
                 fs)))
           (walk target 'follow-links? follow?))
         (cond (files-only? (reverse hit-files))
               (count? (length all-hits))
               (else all-hits))))
      ;; List of existing files (multi-file grep)
      ((and (list? target) (pair? target) (string? (car target))
            (every (lambda (x) (and (string? x) (not (os-str-find x "\n")) (regular-file? x))) target))
       (let ((all-hits '()) (hit-files '()))
         (for-each
           (lambda (fp)
             (let ((ms (grep-lines (read-lines fp) fp)))
               (when (pair? ms)
                 (set! hit-files (cons fp hit-files))
                 (set! all-hits (append all-hits ms)))))
           target)
         (cond (files-only? (reverse hit-files))
               (count? (length all-hits))
               (else all-hits))))
      ;; Single file, line list, or string
      (else
       (let ((ms (grep-lines (%os-input->lines target) #f)))
         (if count? (length ms) ms))))))

(define egrep grep "Alias for `grep` (uses full ECMAScript extended regular expressions).")

(define (sed pattern replacement src . rest)
  "Regex search-and-replace across `src` (file path, line list, or string).
Returns a list of lines if `src` is a list of lines, or a string otherwise. Options: `'icase? #f`."
  (let* ((cfg (%os-parse-opts rest '((icase? . #f))))
         (icase? (dict-ref cfg 'icase?)))
    (if (list? src)
        (map (lambda (line) (regex-replace pattern replacement line icase?)) src)
        (regex-replace pattern replacement (%os-input->text src) icase?))))

(define (tr from-chars to-chars src . rest)
  "Character translation or deletion on string/list/`Path` `src` (POSIX `tr`).
Options: `'delete? #f`. Translates each char in `from-chars` to the matching char in `to-chars`."
  (let* ((cfg (%os-parse-opts rest '((delete? . #f))))
         (del? (dict-ref cfg 'delete?))
         (text (cond ((string? src) src)
                     ((and (instance? src) (is-a? src Path)) (src 'read-text))
                     ((list? src) (string-join (map %os-to-str src) "\n"))
                     (else (%os-to-str src))))
         (nf (string-length from-chars))
         (nt (string-length to-chars))
         (n (string-length text))
         (tbl (make-dict)))
    (for* (i 0 nf)
      (let ((fc (substring from-chars i (+ i 1))))
        (if del?
            (dict-set! tbl fc "")
            (let ((ti (min i (- nt 1))))
              (dict-set! tbl fc (if (>= ti 0) (substring to-chars ti (+ ti 1)) ""))))))
    (let loop ((i 0) (acc '()))
      (if (>= i n)
          (string-join (reverse acc) "")
          (let ((ch (substring text i (+ i 1))))
            (loop (+ i 1) (cons (dict-ref tbl ch ch) acc)))))))

(define (cut src . rest)
  "Extract delimited fields from each line of `src` (POSIX `cut`).
Options: `'delim \"\\t\"`, `'fields '(1)` (1-based field indices, or a single integer)."
  (let* ((cfg (%os-parse-opts rest '((delim . "\t") (fields . (1)))))
         (delim (dict-ref cfg 'delim))
         (fspec (dict-ref cfg 'fields))
         (fidxs (if (list? fspec) fspec (list fspec)))
         (lines (%os-input->lines src)))
    (map (lambda (line)
           (let* ((cols (os-str-split line delim))
                  (nc (length cols))
                  (picked
                   (filter (lambda (x) x)
                           (map (lambda (idx)
                                  (let ((k (- idx 1)))
                                    (if (and (>= k 0) (< k nc))
                                        (list-ref cols k)
                                        #f)))
                                fidxs))))
             (if (= (length fidxs) 1)
                 (if (null? picked) "" (car picked))
                 (string-join picked delim))))
         lines)))

(define (sort-lines src . rest)
  "Sort lines from `src` (POSIX `sort`).
Options: `'numeric? #f`, `'reverse? #f`, `'unique? #f`, `'icase? #f`, `'key #f`."
  (let* ((cfg (%os-parse-opts rest
                '((numeric? . #f) (reverse? . #f) (unique? . #f) (icase? . #f) (key . #f))))
         (num? (dict-ref cfg 'numeric?))
         (rev? (dict-ref cfg 'reverse?))
         (uniq? (dict-ref cfg 'unique?))
         (icase? (dict-ref cfg 'icase?))
         (keyfn (dict-ref cfg 'key))
         (lines (%os-input->lines src))
         (extract (lambda (s)
                    (let ((v (if keyfn (keyfn s) s)))
                      (cond (num? (or (%os-parse-number v) 0))
                            (icase? (os-str-lower (%os-to-str v)))
                            (else (%os-to-str v))))))
         (cmp (if num?
                  (lambda (a b) (< (extract a) (extract b)))
                  (lambda (a b) (string<? (extract a) (extract b)))))
         (sorted (%os-merge-sort lines cmp))
         (ordered (if rev? (reverse sorted) sorted)))
    (if uniq? (uniq ordered) ordered)))

(define (uniq src . rest)
  "Collapse adjacent duplicate lines (POSIX `uniq`). Pass `'count? #t` to return `(count . line)` pairs."
  (let* ((cfg (%os-parse-opts rest '((count? . #f))))
         (cnt? (dict-ref cfg 'count?))
         (lines (%os-input->lines src)))
    (if (null? lines)
        '()
        (let loop ((xs (cdr lines)) (cur (car lines)) (n 1) (acc '()))
          (cond ((null? xs)
                 (reverse (cons (if cnt? (cons n cur) cur) acc)))
                ((string=? (car xs) cur)
                 (loop (cdr xs) cur (+ n 1) acc))
                (else
                 (loop (cdr xs) (car xs) 1
                       (cons (if cnt? (cons n cur) cur) acc))))))))

(define (nl src . rest)
  "Number lines of `src` starting at `start` (default 1) (POSIX `nl`)."
  (let* ((start (if (null? rest) 1 (car rest)))
         (lines (%os-input->lines src)))
    (let loop ((xs lines) (k start) (acc '()))
      (if (null? xs)
          (reverse acc)
          (loop (cdr xs) (+ k 1)
                (cons (string-append (%os-pad-left (number->string k) 6 " ") "\t" (car xs)) acc))))))

(define (rev src)
  "Reverse characters on each line of `src` (POSIX `rev`)."
  (let ((rev-str (lambda (s)
                   (let ((n (string-length s)))
                     (let loop ((i (- n 1)) (acc '()))
                       (if (< i 0)
                           (string-join (reverse acc) "")
                           (loop (- i 1) (cons (substring s i (+ i 1)) acc))))))))
    (if (list? src)
        (map rev-str src)
        (map rev-str (%os-input->lines src)))))

(define (paste-lines src1 src2 . rest)
  "Merge corresponding lines of `src1` and `src2` separated by `delim` (default `\"\\t\"`) (POSIX `paste`)."
  (let* ((delim (if (null? rest) "\t" (car rest)))
         (a (%os-input->lines src1))
         (b (%os-input->lines src2)))
    (let loop ((xs a) (ys b) (acc '()))
      (if (and (null? xs) (null? ys))
          (reverse acc)
          (loop (if (null? xs) '() (cdr xs))
                (if (null? ys) '() (cdr ys))
                (cons (string-append (if (null? xs) "" (car xs))
                                     delim
                                     (if (null? ys) "" (car ys)))
                      acc))))))

(define (diff-lines src1 src2)
  "Compute a minimal LCS line diff between `src1` and `src2` (like POSIX `diff -u`).
Returns a list of tagged entries `('= line)`, `('- line)`, or `('+ line)`."
  (let* ((a (list->vector (%os-input->lines src1)))
         (b (list->vector (%os-input->lines src2)))
         (m (vector-length a))
         (n (vector-length b))
         (dp (make-vector (* (+ m 1) (+ n 1)) 0))
         (idx (lambda (i j) (+ (* i (+ n 1)) j))))
    (for (i (- m 1) 0 -1)
      (for (j (- n 1) 0 -1)
        (if (string=? (vector-ref a i) (vector-ref b j))
            (vector-set! dp (idx i j) (+ 1 (vector-ref dp (idx (+ i 1) (+ j 1)))))
            (vector-set! dp (idx i j)
                         (max (vector-ref dp (idx (+ i 1) j))
                              (vector-ref dp (idx i (+ j 1))))))))
    (let loop ((i 0) (j 0) (acc '()))
      (cond ((and (>= i m) (>= j n)) (reverse acc))
            ((and (< i m) (< j n) (string=? (vector-ref a i) (vector-ref b j)))
             (loop (+ i 1) (+ j 1) (cons (list '= (vector-ref a i)) acc)))
            ((and (< i m) (or (>= j n) (>= (vector-ref dp (idx (+ i 1) j))
                                           (vector-ref dp (idx i (+ j 1))))))
             (loop (+ i 1) j (cons (list '- (vector-ref a i)) acc)))
            (else
             (loop i (+ j 1) (cons (list '+ (vector-ref b j)) acc)))))))

(define (tee data path . rest)
  "Write `data` (string or list of lines) to `path` (optionally `'append? #t`) and return `data` unchanged (POSIX `tee`)."
  (let* ((cfg (%os-parse-opts rest '((append? . #f))))
         (text (if (list? data)
                   (if (null? data) "" (string-append (string-join (map %os-to-str data) "\n") "\n"))
                   (%os-to-str data))))
    (if (dict-ref cfg 'append?)
        (os-append-file (%os-to-str path) text)
        (write-file (%os-to-str path) text))
    data))

(define (echo . args)
  "Print `args` space-separated followed by a newline and return the printed string."
  (let ((s (string-join (map %os-to-str args) " ")))
    (println s)
    s))

;; ==================== Discovery (`find`) ====================

(define (find . args)
  "Lisp version of POSIX `find`.
Usage: `(find [root] ['name \"*.scm\"] ['iname \"*.md\"] ['type 'file|'dir|'symlink] ['max-depth N] ['min-depth N] ['min-size B] ['max-size B] ['pred (lambda (path st) ...)])`.
Returns a sorted list of matching path strings."
  (let* ((split (%os-split-pos-and-opts args
                  '(name iname type max-depth min-depth min-size max-size pred include-hidden?)))
         (pos (car split))
         (cfg (%os-parse-opts (cdr split)
                '((name . #f) (iname . #f) (type . #f) (max-depth . #f)
                  (min-depth . 0) (min-size . #f) (max-size . #f)
                  (pred . #f) (include-hidden? . #t))))
         (root (if (null? pos) "." (%os-to-str (car pos))))
         (name-pat (dict-ref cfg 'name))
         (iname-pat (dict-ref cfg 'iname))
         (want-type (dict-ref cfg 'type))
         (max-d (dict-ref cfg 'max-depth))
         (min-d (dict-ref cfg 'min-depth))
         (min-sz (dict-ref cfg 'min-size))
         (max-sz (dict-ref cfg 'max-size))
         (pred (dict-ref cfg 'pred))
         (hidden? (dict-ref cfg 'include-hidden?))
         (matches '()))
    (let rec ((p root) (depth 0))
      (let* ((st (try (posix-lstat p) (catch _ #f)))
             (tp (and st (dict-ref st 'type)))
             (base (path-basename p)))
        (when (and st (>= depth min-d))
          (let ((ok (and (or (not name-pat) (posix-fnmatch name-pat base))
                         (or (not iname-pat) (posix-fnmatch (os-str-lower iname-pat) (os-str-lower base)))
                         (or (not want-type) (eq? tp want-type))
                         (or (not min-sz) (>= (dict-ref st 'size 0) min-sz))
                         (or (not max-sz) (<= (dict-ref st 'size 0) max-sz))
                         (or (not pred) (pred p st)))))
            (when ok (set! matches (cons p matches)))))
        (when (and (eq? tp 'dir) (or (not max-d) (< depth max-d)))
          (let* ((entries (try (posix-listdir p) (catch _ '())))
                 (entries (if hidden?
                              entries
                              (filter (lambda (nm) (not (os-str-starts-with? nm "."))) entries))))
            (for-each (lambda (nm) (rec (path-join p nm) (+ depth 1))) entries)))))
    (reverse matches)))

;; ==================== Process & System Inspection (`ps`, `pgrep`, `kill-proc`, `env`, `whoami`, `id`, `hostname`, `uname`, `uptime`, `free-mem`, `nproc`, `date`, `sleep`) ====================

(define (ps . rest)
  "Return list of running process dicts (`pid`, `ppid`, `user`, `name`, `state`, `rss-kb`, `cmd`).
Options: `'user #f`, `'match #f` (regex on cmd/name)."
  (let* ((cfg (%os-parse-opts rest '((user . #f) (match . #f))))
         (u (dict-ref cfg 'user))
         (pat (dict-ref cfg 'match))
         (all (os-list-processes)))
    (filter (lambda (p)
              (and (or (not u) (string=? (dict-ref p 'user "") u))
                   (or (not pat)
                       (regex-search pat (dict-ref p 'cmd "") #t)
                       (regex-search pat (dict-ref p 'name "") #t))))
            all)))

(define (pgrep pattern . rest)
  "Return list of PIDs matching regex `pattern` (POSIX `pgrep`). Pass `'full? #t` to return full process dicts."
  (let* ((cfg (%os-parse-opts rest '((full? . #f))))
         (hits (ps 'match pattern)))
    (if (dict-ref cfg 'full?) hits (map (lambda (p) (dict-ref p 'pid)) hits))))

(define (kill-proc pid . rest)
  "Send signal (default `'SIGTERM`) to process `pid` (POSIX `kill`)."
  (if (null? rest)
      (posix-kill pid 'SIGTERM)
      (posix-kill pid (car rest))))

(define (env . rest)
  "Inspect environment variables: `(env)` returns full dict, `(env \"HOME\")` returns value or `#f`, `(env \"FOO\" \"default\")` returns value or default."
  (cond ((null? rest) (posix-environ))
        ((= (length rest) 1) (posix-getenv (%os-to-str (car rest))))
        (else (posix-getenv (%os-to-str (car rest)) (cadr rest)))))

(define (export-env! key val)
  "Set environment variable `key` to `val` (POSIX `export KEY=VAL`)."
  (posix-setenv (%os-to-str key) (%os-to-str val) #t))

(define (unset-env! key)
  "Unset environment variable `key` (POSIX `unset KEY`)."
  (posix-unsetenv (%os-to-str key)))

(define (whoami) "Return effective username string (POSIX `whoami`)." (posix-username))
(define (id)
  "Return dict with current `uid`, `euid`, `gid`, `egid`, `user`, `group` (POSIX `id`)."
  (let ((u (posix-user-info (posix-getuid)))
        (g (posix-group-info (posix-getgid))))
    (make-dict 'uid (posix-getuid) 'euid (posix-geteuid)
               'gid (posix-getgid) 'egid (posix-getegid)
               'user (if u (dict-ref u 'name) "")
               'group (if g (dict-ref g 'name) ""))))
(define (hostname) "Return host machine name (POSIX `hostname`)." (posix-hostname))
(define (uname) "Return POSIX `uname` dict (`sysname`, `nodename`, `release`, `version`, `machine`)." (posix-uname))
(define (uptime) "Return system uptime in seconds (float)." (os-uptime))
(define (nproc) "Return number of online logical CPU cores (POSIX `nproc`)." (os-cpu-count))
(define (free-mem)
  "Return system memory usage dict (bytes + human-readable fields) like POSIX `free`."
  (let ((m (os-memory-info)))
    (dict-set! m 'total-human (human-bytes (dict-ref m 'total 0)))
    (dict-set! m 'used-human (human-bytes (dict-ref m 'used 0)))
    (dict-set! m 'available-human (human-bytes (dict-ref m 'available 0)))
    m))
(define (date . rest)
  "Return formatted current date/time string (default ISO-8601 `%Y-%m-%dT%H:%M:%S%z`)."
  (if (null? rest)
      (time-format "%Y-%m-%dT%H:%M:%S%z")
      (apply time-format rest)))
(define (sleep seconds) "Sleep for `seconds` (float or integer)." (time-sleep seconds))

;; ==================== Checksums & Archives (`sha256sum`, `md5sum`, `tar-*`, `gzip-*`, `zip-*`) ====================

(define (sha256sum path)
  "Compute SHA-256 hex digest of file `path` (POSIX `sha256sum`)."
  (hash-sha256-file (%os-to-str path)))

(define (md5sum path)
  "Compute MD5 hex digest of file `path` (POSIX `md5sum`)."
  (hash-md5-file (%os-to-str path)))

(define (tar-create archive sources . rest)
  "Create a `.tar` or `.tar.gz`/`.tgz` archive from `sources` (string or list of paths).
Options: `'gzip?` (auto-detected from `.gz`/`.tgz` extension), `'cwd #f`."
  (let* ((arc (%os-to-str archive))
         (srcs (if (list? sources) (map %os-to-str sources) (list (%os-to-str sources))))
         (auto-gz? (or (os-str-ends-with? arc ".gz") (os-str-ends-with? arc ".tgz")))
         (cfg (%os-parse-opts rest `((gzip? . ,auto-gz?) (cwd . #f))))
         (flags (if (dict-ref cfg 'gzip?) "-czf" "-cf"))
         (argv (append (list "tar" flags arc) srcs)))
    (run argv 'cwd (dict-ref cfg 'cwd) 'check? #t)
    arc))

(define (tar-extract archive . rest)
  "Extract tar archive `archive` into destination directory (default `.`)."
  (let* ((arc (%os-to-str archive))
         (dest (if (null? rest) "." (%os-to-str (car rest)))))
    (mkdir-p dest)
    (run (list "tar" "-xf" arc "-C" dest) 'check? #t)
    dest))

(define (tar-list archive)
  "List entry paths inside tar archive `archive`."
  (capture-lines (list "tar" "-tf" (%os-to-str archive))))

(define (gzip-file src . rest)
  "Compress `src` to `dst` (default `<src>.gz`), keeping the original file."
  (let* ((s (%os-to-str src))
         (dst (if (null? rest) (string-append s ".gz") (%os-to-str (car rest))))
         (res (run (list "gzip" "-c" s) 'check? #t)))
    (os-write-bytes dst (res 'stdout))
    dst))

(define (gunzip-file src . rest)
  "Decompress `.gz` file `src` to `dst` (default strips `.gz`), keeping the original file."
  (let* ((s (%os-to-str src))
         (dst (if (null? rest)
                  (if (os-str-ends-with? s ".gz")
                      (substring s 0 (- (string-length s) 3))
                      (string-append s ".out"))
                  (%os-to-str (car rest))))
         (res (run (list "gzip" "-dc" s) 'check? #t)))
    (os-write-bytes dst (res 'stdout))
    dst))

(define (zip-create archive sources)
  "Create a `.zip` archive from `sources` (string or list of paths)."
  (let* ((arc (%os-to-str archive))
         (srcs (if (list? sources) (map %os-to-str sources) (list (%os-to-str sources)))))
    (run (append (list "zip" "-qr" arc) srcs) 'check? #t)
    arc))

(define (unzip-file archive . rest)
  "Extract `.zip` archive into destination directory (default `.`)."
  (let* ((arc (%os-to-str archive))
         (dest (if (null? rest) "." (%os-to-str (car rest)))))
    (mkdir-p dest)
    (run (list "unzip" "-oq" arc "-d" dest) 'check? #t)
    dest))

;; ==================== Composable Lisp Pipeline & Shell Macros ====================

(define-macro (|> init . steps)
  "Functional pipeline threading macro for composing Lisp shell commands and Scheme transforms.
Threads the result of each step into the next:
- If a step contains `_`, replaces `_` with the piped value: `(|> \"file.txt\" (grep \"err\" _) (head _ 5))`
- If a step is a symbol/procedure, calls `(step val)`: `(|> \"file.txt\" cat wc)`
- Otherwise inserts `val` as the FIRST argument: `(|> \"file.txt\" (head 5) (sort-lines 'reverse? #t))`."
  (letrec ((has-placeholder?
            (lambda (form)
              (cond ((eq? form '_) #t)
                    ((pair? form) (or (has-placeholder? (car form)) (has-placeholder? (cdr form))))
                    (else #f))))
           (subst-placeholder
            (lambda (form val)
              (cond ((eq? form '_) val)
                    ((pair? form) (cons (subst-placeholder (car form) val)
                                        (subst-placeholder (cdr form) val)))
                    (else form)))))
    (fold-left
      (lambda (acc step)
        (cond ((not (pair? step)) (list step acc))
              ((has-placeholder? step) (subst-placeholder step acc))
              (else (cons (car step) (cons acc (cdr step))))))
      init steps)))

(define-macro (sh-pipe . stages)
  "Build and run a real POSIX OS kernel pipeline connecting commands via `pipe()`/`fork()`/`execvp()`.
Example:
  (sh-pipe (\"printf\" \"b\\na\\nc\\na\\n\") (\"sort\") (\"uniq\" \"-c\"))"
  `(,pipeline (list ,@(map (lambda (st) `(list ,@st)) stages))))

(define-macro ($ . tokens)
  "Concise Lisp shell runner: `($ echo \"hello\" \"world\")` runs safely via `argv` and returns a `CmdResult`.
Symbols are auto-converted to command strings unless quoted/evaluated; use `($ ...)` for clean scripting."
  `(,run (list ,@(map (lambda (t)
                        (if (symbol? t)
                            (symbol->string t)
                            t))
                      tokens))))
