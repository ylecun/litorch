;; LiTorch Standard Scheme Prelude

(define (caar x) "Return (car (car x))." (car (car x)))
(define (cadr x) "Return (car (cdr x))." (car (cdr x)))
(define (cdar x) "Return (cdr (car x))." (cdr (car x)))
(define (cddr x) "Return (cdr (cdr x))." (cdr (cdr x)))
(define (caaar x) "Return (car (car (car x)))." (car (car (car x))))
(define (caadr x) "Return (car (car (cdr x)))." (car (car (cdr x))))
(define (cadar x) "Return (car (cdr (car x)))." (car (cdr (car x))))
(define (caddr x) "Return (car (cdr (cdr x)))." (car (cdr (cdr x))))
(define (cdaar x) "Return (cdr (car (car x)))." (cdr (car (car x))))
(define (cdadr x) "Return (cdr (car (cdr x)))." (cdr (car (cdr x))))
(define (cddar x) "Return (cdr (cdr (car x)))." (cdr (cdr (car x))))
(define (cdddr x) "Return (cdr (cdr (cdr x)))." (cdr (cdr (cdr x))))
(define (cadddr x) "Return (car (cdr (cdr (cdr x))))." (car (cdr (cdr (cdr x)))))

(define first car "Return the first element of a pair/list (alias for car).")
(define second cadr "Return the second element of a list (alias for cadr).")
(define third caddr "Return the third element of a list (alias for caddr).")
(define fourth cadddr "Return the fourth element of a list (alias for cadddr).")
(define rest cdr "Return the tail of a pair/list (alias for cdr).")

(define (identity x)
  "Return x unchanged."
  x)

(define (constantly x)
  "Return a variadic procedure that ignores its arguments and always returns x."
  (lambda _ x))

(define (compose f g)
  "Return the function composition (lambda args (f (apply g args)))."
  (lambda args (f (apply g args))))

(define (flip f)
  "Return a 2-argument procedure that calls (f b a)."
  (lambda (a b) (f b a)))

(define foldl fold-left "Left fold (alias for fold-left).")
(define foldr fold-right "Right fold (alias for fold-right).")

(define (memq x lst)
  "Find the first sublist of lst whose car is eq? to x, or #f if not found."
  (cond ((null? lst) #f)
        ((eq? x (car lst)) lst)
        (else (memq x (cdr lst)))))

(define (member x lst)
  "Find the first sublist of lst whose car is equal? to x, or #f if not found."
  (cond ((null? lst) #f)
        ((equal? x (car lst)) lst)
        (else (member x (cdr lst)))))

(define (assq key alist)
  "Find the first pair in alist whose car is eq? to key, or #f."
  (cond ((null? alist) #f)
        ((eq? key (caar alist)) (car alist))
        (else (assq key (cdr alist)))))

(define (assoc key alist)
  "Find the first pair in alist whose car is equal? to key, or #f."
  (cond ((null? alist) #f)
        ((equal? key (caar alist)) (car alist))
        (else (assoc key (cdr alist)))))

(define (iota n . rest)
  "Return a list of n numbers starting at start (default 0) increasing by step (default 1)."
  (let ((start (if (null? rest) 0 (car rest)))
        (step  (if (or (null? rest) (null? (cdr rest))) 1 (cadr rest))))
    (let loop ((i 0) (acc '()))
      (if (>= i n)
          (reverse acc)
          (loop (+ i 1) (cons (+ start (* i step)) acc))))))

(define (any pred lst)
  "Return #t if pred holds for at least one element of lst, else #f."
  (cond ((null? lst) #f)
        ((pred (car lst)) #t)
        (else (any pred (cdr lst)))))

(define (every pred lst)
  "Return #t if pred holds for every element of lst, else #f."
  (cond ((null? lst) #t)
        ((not (pred (car lst))) #f)
        (else (every pred (cdr lst)))))

(define (zip . lists)
  "Transpose lists into a list of tuples: (zip '(1 2) '(a b)) => ((1 a) (2 b))."
  (apply map list lists))

(define (flatten lst)
  "Recursively flatten nested lists into a single flat list."
  (cond ((null? lst) '())
        ((pair? (car lst)) (append (flatten (car lst)) (flatten (cdr lst))))
        (else (cons (car lst) (flatten (cdr lst))))))

;; PyTorch autograd convenience macro: (no-grad body...)
(define-macro (no-grad . body)
  "Evaluate body... inside a PyTorch NoGradGuard (disabling autograd tracking)."
  `(with-no-grad (lambda () ,@body)))

;; Simple assertion helpers
(define (assert-equal actual expected . msg)
  "Assert that actual is equal? to expected, raising an error with optional msg otherwise."
  (unless (equal? actual expected)
    (error (format "assert-equal failed~a: expected ~s, got ~s"
                   (if (null? msg) "" (string-append " (" (car msg) ")"))
                   expected actual)))
  #t)

(define (assert-near actual expected tol . msg)
  "Assert that (abs (- actual expected)) < tol, raising an error with optional msg otherwise."
  (unless (< (abs (- actual expected)) tol)
    (error (format "assert-near failed~a: expected ~a (+/- ~a), got ~a"
                   (if (null? msg) "" (string-append " (" (car msg) ")"))
                   expected tol actual)))
  #t)

;; ==================== Library Search Path & Redefined `load` ====================

(define %raw-load load)

(define (%path-ends-with? s suffix)
  (let ((ns (string-length s))
        (nf (string-length suffix)))
    (and (>= ns nf)
         (equal? (substring s (- ns nf) ns) suffix))))

(define (%path-dirname path)
  (let ((n (string-length path)))
    (let loop ((i (- n 1)))
      (cond ((< i 0) "")
            ((eq? (string-ref path i) #\/)
             (if (= i 0) "/" (substring path 0 i)))
            (else (loop (- i 1)))))))

(define (%path-join dir file)
  (cond ((or (equal? dir "") (equal? dir ".")) file)
        ((%path-ends-with? dir "/") (string-append dir file))
        (else (string-append dir "/" file))))

(define (%split-colon s)
  (let ((n (string-length s)))
    (let loop ((i 0) (start 0) (acc '()))
      (cond ((>= i n)
             (reverse (if (> i start) (cons (substring s start i) acc) acc)))
            ((eq? (string-ref s i) #\:)
             (loop (+ i 1) (+ i 1)
                   (if (> i start) (cons (substring s start i) acc) acc)))
            (else (loop (+ i 1) start acc))))))

(define (%dedup-strings lst)
  (let loop ((xs lst) (seen '()) (acc '()))
    (cond ((null? xs) (reverse acc))
          ((member (car xs) seen) (loop (cdr xs) seen acc))
          (else (loop (cdr xs) (cons (car xs) seen) (cons (car xs) acc))))))

(define (%build-default-load-path)
  (let ((dirs '())
        (env-path (getenv "LITORCH_PATH"))
        (exe-dir  (executable-dir)))
    (when env-path
      (set! dirs (append dirs (%split-colon env-path))))
    (when (directory? "lib")
      (set! dirs (append dirs (cons "lib" (list-subdirs "lib")))))
    (when exe-dir
      (let ((exe-lib (%path-join exe-dir "lib")))
        (when (directory? exe-lib)
          (set! dirs (append dirs (cons exe-lib (list-subdirs exe-lib)))))
        (set! dirs (append dirs (list exe-dir)))))
    (%dedup-strings dirs)))

(define *load-path* (%build-default-load-path)
  "List of library directories searched by `load` (includes `lib` and its subdirectories, plus `LITORCH_PATH`).")

(define *loaded-files* (make-dict)
  "Dictionary of resolved file paths already loaded via `libload`.")

(define (add-load-path! dir . rest)
  "Add directory `dir` (and optionally its subdirectories if `'recursive` is passed) to `*load-path*`."
  (let* ((rec? (and (pair? rest) (or (eq? (car rest) #t) (eq? (car rest) 'recursive))))
         (new-dirs (if rec? (cons dir (list-subdirs dir)) (list dir))))
    (set! *load-path* (%dedup-strings (append new-dirs *load-path*)))
    *load-path*))

(define addpath add-load-path!
  "Lush-style alias for `add-load-path!`.")

(define (resolve-load-path name)
  "Resolve library/file `name` using search order:
  1. Current working directory (.)
  2. Directory of the file currently being loaded
  3. Each directory in `*load-path*` (including `lib` and its subdirectories)
Automatically tries appending `.scm` if omitted. Returns resolved path string or `#f`."
  (let* ((variants (if (%path-ends-with? name ".scm")
                       (list name)
                       (list name (string-append name ".scm"))))
         (try-variants
          (lambda (dir)
            (let loop ((vs variants))
              (if (null? vs)
                  #f
                  (let ((cand (if dir (%path-join dir (car vs)) (car vs))))
                    (if (regular-file? cand)
                        cand
                        (loop (cdr vs)))))))))
    (if (and (> (string-length name) 0) (eq? (string-ref name 0) #\/))
        (try-variants #f)
        (let* ((cur-file (current-load-file))
               (cur-dir  (if cur-file (%path-dirname cur-file) ""))
               (search-dirs
                (%dedup-strings
                  (append (list ".")
                          (if (> (string-length cur-dir) 0) (list cur-dir) '())
                          *load-path*))))
          (let loop ((ds search-dirs))
            (if (null? ds)
                #f
                (let ((hit (try-variants (car ds))))
                  (if hit hit (loop (cdr ds))))))))))

(define (load path)
  "Load and evaluate Scheme source file `path`.
Searches in order:
  1. Current working directory
  2. Directory of the file currently being loaded
  3. Directories in `*load-path*` (defaults to `lib`, its subdirectories such as `lib/nnlib`, and `LITORCH_PATH`)
Automatically appends `.scm` if omitted."
  (let ((resolved (resolve-load-path path)))
    (unless resolved
      (error (format "load: cannot find ~s (searched cwd, current file dir, and *load-path* = ~s)"
                     path *load-path*)))
    (%raw-load resolved)))

(define (libload path)
  "Lush-style load-once: resolve and load `path` via `*load-path*` only if not already loaded."
  (let ((resolved (resolve-load-path path)))
    (unless resolved
      (error (format "libload: cannot find ~s (searched cwd, current file dir, and *load-path* = ~s)"
                     path *load-path*)))
    (if (dict-has? *loaded-files* resolved)
        #f
        (begin
          (dict-set! *loaded-files* resolved #t)
          (%raw-load resolved)
          #t))))

(define import libload
  "Alias for `libload`: resolve and load a library file once via `*load-path*`.")
