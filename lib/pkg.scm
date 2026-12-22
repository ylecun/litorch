;; ============================================================================
;; lib/pkg.scm — Python-Style Module Namespaces & Package Manager for LiTorch
;; ============================================================================
;;
;; 1. Namespaced Module Imports (Python-style, 100% backwards-compatible!):
;;      (import "nnlib" as 'nn)             ; binds `nn` -> module object (nn.Linear, nn.linear, nn.relu, ...)
;;      (import "nnlib" as nn)              ; unquoted alias also supported
;;      (import nnlib as nn)                ; symbol package name also supported
;;      (import nnlib)                      ; bare symbol binds `nnlib` as module
;;      (import "nnlib")                    ; legacy string-only form still loads globally (libload)
;;      (from-import "nnlib" Linear ReLU)   ; selective import into current scope
;;      (from-import "nnlib" (Linear as Dense) ReLU)
;;      (from-import "nnlib" *)             ; import all public exports
;;      (define m (import-module "optim"))  ; programmatic module import
;;      (reload-module! nn)                 ; live reload in place (like importlib.reload)
;;      (module-dir nn)                     ; sorted list of exported symbols (like dir(nn))
;;      (export foo bar)                    ; optional explicit export list inside a module
;;
;; 2. Package Manager (callable inside LiTorch AND via standalone `./lipip` CLI):
;;      (install-package "vecmath")
;;      (install-package "gh:user/repo" 'upgrade? #t)
;;      (install-package "./my-local-pkg" 'editable? #t)
;;      (uninstall-package "vecmath")
;;      (list-packages)
;;      (package-info "nnlib")
;;      (search-packages "vision")
;;      (create-package! "my-pkg")

;; ==================== Package Paths & State ====================

(define (%pkg-home)
  (or (getenv "HOME") "."))

(define *package-root*
  (or (getenv "LITORCH_HOME") (%path-join (%pkg-home) ".litorch"))
  "Root directory for user-installed LiTorch packages and metadata (default `~/.litorch`).")

(define *package-dir*
  (or (getenv "LITORCH_PACKAGES") (%path-join *package-root* "packages"))
  "Directory where `install-package` / `lipip` installs user packages (default `~/.litorch/packages`).")

(define *package-db-file*
  (%path-join *package-root* "installed.scm")
  "S-expression database of user-installed packages.")

(define *package-registries*
  (let ((env-reg (getenv "LITORCH_REGISTRY")))
    (if (and env-reg (> (string-length env-reg) 0))
        (list env-reg)
        '()))
  "Optional list of remote registry URLs or local `.scm` registry files searched by `install-package`.")

(define *loaded-modules* (make-dict)
  "Module cache mapping canonical file path -> live Module object (like Python `sys.modules`).")

;; ==================== String & Path Helpers ====================

(define (%pkg-str-has-prefix? s pfx)
  (let ((ns (string-length s)) (np (string-length pfx)))
    (and (>= ns np) (string=? (substring s 0 np) pfx))))

(define (%pkg-str-contains? haystack needle)
  (let ((nh (string-length haystack)) (nn (string-length needle)))
    (cond ((= nn 0) #t)
          ((> nn nh) #f)
          (else
           (let loop ((i 0))
             (cond ((> (+ i nn) nh) #f)
                   ((string=? (substring haystack i (+ i nn)) needle) #t)
                   (else (loop (+ i 1)))))))))

(define (%pkg-tolower s)
  (let ((n (string-length s))
        (upper "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        (lower "abcdefghijklmnopqrstuvwxyz"))
    (let loop ((i 0) (acc '()))
      (if (>= i n)
          (string-join (reverse acc) "")
          (let* ((c (string-ref s i))
                 (hit (let find ((k 0))
                        (cond ((>= k 26) #f)
                              ((eq? (string-ref upper k) c) (substring lower k (+ k 1)))
                              (else (find (+ k 1)))))))
            (loop (+ i 1) (cons (or hit (substring s i (+ i 1))) acc)))))))

(define (%pkg-replace-char s old-ch new-str)
  (let ((n (string-length s)))
    (let loop ((i 0) (acc '()))
      (if (>= i n)
          (string-join (reverse acc) "")
          (let ((c (string-ref s i)))
            (loop (+ i 1) (cons (if (eq? c old-ch) new-str (substring s i (+ i 1))) acc)))))))

(define (%pkg-basename path)
  (let* ((p (let strip ((s path))
              (if (and (> (string-length s) 1) (%path-ends-with? s "/"))
                  (strip (substring s 0 (- (string-length s) 1)))
                  s)))
         (n (string-length p)))
    (let loop ((i (- n 1)))
      (cond ((< i 0) p)
            ((eq? (string-ref p i) #\/) (substring p (+ i 1) n))
            (else (loop (- i 1)))))))

(define (%pkg-strip-ext name)
  (cond
    ((%path-ends-with? name ".tar.gz") (substring name 0 (- (string-length name) 7)))
    ((%path-ends-with? name ".tgz")    (substring name 0 (- (string-length name) 4)))
    ((%path-ends-with? name ".zip")    (substring name 0 (- (string-length name) 4)))
    ((%path-ends-with? name ".git")    (substring name 0 (- (string-length name) 4)))
    ((%path-ends-with? name ".scm")    (substring name 0 (- (string-length name) 4)))
    (else name)))

(define (%pkg-shell-quote s)
  ;; Wrap in single quotes, escaping embedded single quotes safely
  (let ((n (string-length s)))
    (let loop ((i 0) (acc (list "'")))
      (if (>= i n)
          (string-join (reverse (cons "'" acc)) "")
          (let ((c (string-ref s i)))
            (if (eq? c #\')
                (loop (+ i 1) (cons "'\\''" acc))
                (loop (+ i 1) (cons (substring s i (+ i 1)) acc))))))))

(define (%pkg-parse-opts args defaults)
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs args))
      (when (not (null? xs))
        (when (null? (cdr xs)) (error "pkg: option missing value:" (car xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

(define (%pkg-alist-ref alist key default)
  (let ((p (assq key alist)))
    (if p (cdr p) default)))

(define (%pkg-read-manifest dir)
  "Read `<dir>/package.scm` alist manifest if present, else `#f`."
  (let ((mf (%path-join dir "package.scm")))
    (if (regular-file? mf)
        (let ((forms (%read-file-forms mf)))
          (if (and (pair? forms) (list? (car forms)))
              (car forms)
              #f))
        #f)))

;; ==================== Package & Module Resolution ====================

(define (%pkg-search-roots)
  (let* ((cur-file (current-load-file))
         (cur-dir  (if cur-file (%path-dirname cur-file) ""))
         (local-pk ".litorch/packages")
         (exe-dir  (executable-dir))
         (exe-pkgs (if exe-dir (%path-join exe-dir "packages") #f)))
    (%dedup-strings
      (append (list ".")
              (if (> (string-length cur-dir) 0) (list cur-dir) '())
              (if (directory? local-pk) (list local-pk) '())
              (if (directory? *package-dir*) (list *package-dir*) '())
              (if (directory? "packages") (list "packages") '())
              (if (and exe-pkgs (directory? exe-pkgs)) (list exe-pkgs) '())
              *load-path*))))

(define (resolve-package-path name)
  "Resolve a package or module name (`\"nnlib\"`, `\"my_pkg\"`, `\"pkg.submod\"`, or a path)
to its entry `.scm` file. Searches cwd, current file dir, `.litorch/packages`,
`*package-dir*` (`~/.litorch/packages`), and `*load-path*` (`lib/`, etc.).
Checks `<dir>/<pkg>/package.scm` (`entry`), `<dir>/<pkg>/init.scm`,
`<dir>/<pkg>/<base>.scm`, and `<dir>/<pkg>.scm`."
  (let* ((raw  (if (symbol? name) (symbol->string name) name))
         (rel  (if (or (%path-ends-with? raw ".scm")
                       (%pkg-str-has-prefix? raw "/")
                       (%pkg-str-has-prefix? raw "./")
                       (%pkg-str-has-prefix? raw "../"))
                   raw
                   (%pkg-replace-char raw #\. "/")))
         (base (%pkg-basename (%pkg-strip-ext rel))))
    (define (check-dir-entry dir)
      (let ((pkg-dir (if dir (%path-join dir rel) rel)))
        (cond
          ;; 1. Exact file (if raw already ended with .scm or exists directly)
          ((regular-file? pkg-dir) pkg-dir)
          ;; 2. `<dir>/<rel>.scm`
          ((and (not (%path-ends-with? pkg-dir ".scm"))
                (regular-file? (string-append pkg-dir ".scm")))
           (string-append pkg-dir ".scm"))
          ;; 3. Package directory with `package.scm`, `init.scm`, or `<base>.scm`
          ((directory? pkg-dir)
           (let* ((mf    (%pkg-read-manifest pkg-dir))
                  (entry (and mf (%pkg-alist-ref mf 'entry #f)))
                  (cands (append
                           (if (string? entry) (list (%path-join pkg-dir entry)) '())
                           (list (%path-join pkg-dir "init.scm")
                                 (%path-join pkg-dir (string-append base ".scm"))))))
             (let loop ((cs cands))
               (cond ((null? cs) #f)
                     ((regular-file? (car cs)) (car cs))
                     (else (loop (cdr cs)))))))
          (else #f))))
    (if (or (%pkg-str-has-prefix? rel "/")
            (%pkg-str-has-prefix? rel "./")
            (%pkg-str-has-prefix? rel "../"))
        (check-dir-entry #f)
        (let loop ((roots (%pkg-search-roots)))
          (if (null? roots)
              #f
              (let ((hit (check-dir-entry (car roots))))
                (if hit hit (loop (cdr roots)))))))))

;; Upgrade `resolve-load-path` so legacy `(load "my_pkg")` / `(libload "my_pkg")` also
;; automatically find user-installed packages in `~/.litorch/packages`!
(define %prelude-resolve-load-path resolve-load-path)
(define (resolve-load-path name)
  "Resolve library/package/file `name` across cwd, current file dir, installed packages, and `*load-path*`."
  (or (%prelude-resolve-load-path name)
      (resolve-package-path name)))

;; ==================== Module Namespace Runtime ====================

(define (export . syms)
  "Declare explicit public export symbols for the current module (optional; like Python `__all__`).
Example: `(export Linear Conv2d relu)`."
  (let ((mod (current-module)))
    (when mod
      (let* ((norm (map (lambda (s) (if (string? s) (string->symbol s) s)) syms))
             (prev (if (module-has? mod '__exports__) (module-ref mod '__exports__) '()))
             (merged (append prev norm)))
        (module-set! mod '__exports__ merged)))
    (when #f #f)))

(define (module-exports mod)
  "Return the list of public exported symbols of `mod`.
Uses explicit `(export ...)` list if declared, otherwise all non-private bindings (not starting with `%` or `__`)."
  (unless (module? mod) (error "module-exports: expected module, got" mod))
  (if (module-has? mod '__exports__)
      (module-ref mod '__exports__)
      (let loop ((bs (module-bindings mod)) (acc '()))
        (if (null? bs)
            (reverse acc)
            (let* ((s  (car bs))
                   (nm (symbol->string s)))
              (if (or (= (string-length nm) 0)
                      (eq? (string-ref nm 0) #\%)
                      (%pkg-str-has-prefix? nm "__"))
                  (loop (cdr bs) acc)
                  (loop (cdr bs) (cons s acc))))))))

(define (module-dir mod)
  "Return a sorted list of public attribute symbols in `mod` (like Python `dir(mod)`)."
  (module-exports mod))

(define (import-module name . opts)
  "Load package or module `name` into an isolated live module namespace and return the Module object.
Caches loaded modules in `*loaded-modules*` (like Python `sys.modules`).
Options: `'reload? #t` forces re-evaluation in place."
  (let* ((cfg      (%pkg-parse-opts opts '((reload? . #f))))
         (reload?  (dict-ref cfg 'reload? #f))
         (pkg-str  (if (symbol? name) (symbol->string name) name))
         (resolved (resolve-package-path pkg-str)))
    (unless resolved
      (error (format "import-module: cannot find package or module ~s.\n  Try `(install-package ~s)` or check `*package-dir*` (~a) and `*load-path*`."
                     pkg-str pkg-str *package-dir*)))
    (let* ((canon (canonical-path resolved))
           (cached (dict-ref *loaded-modules* canon #f)))
      (cond
        ((and cached (not reload?)) cached)
        (cached
         (%load-in-module canon cached)
         cached)
        (else
         (let ((mod (%make-module pkg-str canon)))
           (dict-set! *loaded-modules* canon mod)
           (try
             (%load-in-module canon mod)
             (catch err
               ;; Roll back half-initialized module from cache on load failure
               (dict-delete! *loaded-modules* canon)
               (error err)))
           mod))))))

(define (reload-module! mod)
  "Reload an already-imported module `mod` from disk in place (like Python `importlib.reload`)."
  (unless (module? mod) (error "reload-module!: expected module, got" mod))
  (let ((f (module-file mod)))
    (when (= (string-length f) 0)
      (error "reload-module!: module has no backing source file:" (module-name mod)))
    (%load-in-module f mod)
    mod))

;; ==================== Python-Style `import` & `from-import` Macros ====================

(define (%pkg-unwrap-alias expr)
  ;; Accept both `'nn` (quoted symbol, `(quote nn)`) and bare `nn`!
  (cond
    ((symbol? expr) expr)
    ((and (pair? expr) (eq? (car expr) 'quote) (pair? (cdr expr)) (symbol? (cadr expr)))
     (cadr expr))
    (else
     (error "import: alias must be a symbol (e.g. `nn` or `'nn`), got" expr))))

(define (%pkg-default-alias name-expr)
  ;; Derive default binding symbol from `"foo.bar"` -> `bar` or `nnlib` -> `nnlib`
  (let* ((s (if (symbol? name-expr) (symbol->string name-expr) name-expr))
         (clean (%pkg-strip-ext (%pkg-basename (%pkg-replace-char s #\. "/")))))
    (string->symbol clean)))

(define-macro (import pkg . rest)
  "Python-style module & package import (100% backwards-compatible with legacy `(import \"lib\")`!):

Forms:
  (import \"nnlib\" as 'nn)        ; load `nnlib` in isolated namespace, bind `nn` (nn.Linear, nn.linear, ...)
  (import \"nnlib\" as nn)         ; unquoted alias also works
  (import nnlib as nn)             ; symbol package name also works
  (import nnlib)                   ; bare symbol loads into namespace bound to `nnlib`
  (import \"nnlib\")               ; legacy form: loads globally once via `libload` (backwards-compatible)"
  (cond
    ;; Legacy single string argument: `(import "nnlib")` -> `(libload "nnlib")`
    ((and (null? rest) (string? pkg))
     `(libload ,pkg))
    ;; Bare symbol: `(import nnlib)` -> `(define nnlib (import-module "nnlib"))`
    ((and (null? rest) (symbol? pkg))
     (let ((alias (%pkg-default-alias pkg))
           (pstr  (symbol->string pkg)))
       `(define ,alias (import-module ,pstr))))
    ;; `(import pkg as alias)` or `(import pkg 'as 'alias)`
    ((and (= (length rest) 2)
          (or (eq? (car rest) 'as)
              (equal? (car rest) '(quote as))))
     (let ((alias (%pkg-unwrap-alias (cadr rest)))
           (pexpr (if (symbol? pkg) (symbol->string pkg) pkg)))
       `(define ,alias (import-module ,pexpr))))
    ;; `(import pkg 'reload? #t ...)` or expression returning string -> fall back to libload if 0 rest
    ((null? rest)
     `(libload ,pkg))
    (else
     (error "import: expected (import \"pkg\"), (import pkg), or (import \"pkg\" as 'alias)"))))

(define-macro (from-import pkg . items)
  "Python-style selective import from a module into the current scope:
  (from-import \"nnlib\" Linear ReLU Sequential)
  (from-import \"nnlib\" (Linear as Dense) (linear as f-linear))
  (from-import \"nnlib\" *)           ; import all public exports"
  (when (null? items)
    (error "from-import: expected at least one symbol or `*`"))
  (let ((pexpr (if (symbol? pkg) (symbol->string pkg) pkg))
        (msym  (gensym "mod")))
    (if (and (= (length items) 1) (eq? (car items) '*))
        `(let ((,msym (import-module ,pexpr)))
           (%import-all-into-env! ,msym (module-exports ,msym)))
        (let ((defs
               (map (lambda (it)
                      (cond
                        ((symbol? it)
                         `(define ,it (module-ref ,msym ',it)))
                        ((and (list? it) (= (length it) 3)
                              (symbol? (car it))
                              (or (eq? (cadr it) 'as) (equal? (cadr it) '(quote as))))
                         (let ((orig  (car it))
                               (alias (%pkg-unwrap-alias (caddr it))))
                           `(define ,alias (module-ref ,msym ',orig))))
                        (else
                         (error "from-import: invalid import item:" it))))
                    items)))
          `(begin
             (define ,msym (import-module ,pexpr))
             ,@defs)))))

;; ==================== Package Registry & Installed DB ====================

(define (%pkg-repo-root)
  (let ((exe (executable-dir)))
    (cond ((regular-file? "packages/registry.scm") ".")
          ((and exe (regular-file? (%path-join exe "packages/registry.scm"))) exe)
          (else "."))))

(define (%pkg-read-registry-file path)
  (if (regular-file? path)
      (try
        (let ((forms (%read-file-forms path)))
          (if (and (pair? forms) (list? (car forms))) (car forms) '()))
        (catch _ '()))
      '()))

(define (%pkg-load-registry)
  "Load merged package registry from local `packages/registry.scm` and `*package-registries*`."
  (let* ((local-reg (%path-join (%pkg-repo-root) "packages/registry.scm"))
         (entries   (%pkg-read-registry-file local-reg)))
    (for-each
      (lambda (src)
        (let ((extra
               (cond
                 ((or (%pkg-str-has-prefix? src "http://")
                      (%pkg-str-has-prefix? src "https://"))
                  (let* ((cache-dir (%path-join *package-root* "cache"))
                         (cache-f   (%path-join cache-dir (string-append "reg_" (hash-string src) ".scm"))))
                    (unless (regular-file? cache-f)
                      (mkdir-p cache-dir)
                      (exec-argv (list "curl" "-fsSL" src "-o" cache-f)))
                    (%pkg-read-registry-file cache-f)))
                 (else
                  (%pkg-read-registry-file src)))))
          (set! entries (append extra entries))))
      *package-registries*)
    entries))

(define (update-registry!)
  "Refresh cached remote package registries listed in `*package-registries*`."
  (let ((cache-dir (%path-join *package-root* "cache")))
    (mkdir-p cache-dir)
    (for-each
      (lambda (src)
        (when (or (%pkg-str-has-prefix? src "http://")
                  (%pkg-str-has-prefix? src "https://"))
          (let ((cache-f (%path-join cache-dir (string-append "reg_" (hash-string src) ".scm"))))
            (println (format "[lipip] Fetching registry ~a ..." src))
            (let ((r (exec-argv (list "curl" "-fsSL" src "-o" cache-f))))
              (unless (= (car r) 0)
                (error (format "update-registry!: failed to fetch ~a: ~a" src (cadr r))))))))
      *package-registries*)
    (println "[lipip] Registry cache updated.")
    #t))

(define (%pkg-registry-find name)
  (let loop ((xs (%pkg-load-registry)))
    (cond ((null? xs) #f)
          ((equal? (%pkg-alist-ref (car xs) 'name "") name) (car xs))
          (else (loop (cdr xs))))))

(define (%pkg-db-read)
  (if (regular-file? *package-db-file*)
      (try
        (let ((forms (%read-file-forms *package-db-file*)))
          (if (and (pair? forms) (list? (car forms))) (car forms) '()))
        (catch _ '()))
      '()))

(define (%pkg-db-write! entries)
  (mkdir-p *package-root*)
  (let ((lines (map (lambda (e) (format "  ~s" e)) entries)))
    (write-file *package-db-file*
      (string-append ";; LiTorch installed packages database (managed by lib/pkg.scm & lipip)\n(\n"
                     (string-join lines "\n")
                     "\n)\n"))))

(define (%pkg-db-put! entry)
  (let* ((nm  (%pkg-alist-ref entry 'name ""))
         (old (%pkg-db-read))
         (flt (filter (lambda (e) (not (equal? (%pkg-alist-ref e 'name "") nm))) old)))
    (%pkg-db-write! (append flt (list entry)))))

(define (%pkg-db-remove! name)
  (let* ((old (%pkg-db-read))
         (flt (filter (lambda (e) (not (equal? (%pkg-alist-ref e 'name "") name))) old)))
    (%pkg-db-write! flt)))

(define (%pkg-db-find name)
  (let loop ((xs (%pkg-db-read)))
    (cond ((null? xs) #f)
          ((equal? (%pkg-alist-ref (car xs) 'name "") name) (car xs))
          (else (loop (cdr xs))))))

(define (package-dir name)
  "Return the resolved root directory for installed or bundled package `name` (or `#f` if not found).
Useful for out-of-tree packages locating their own compiled native extensions (e.g. `build/libfoo.so`)."
  (let* ((s   (if (symbol? name) (symbol->string name) name))
         (rec (%pkg-db-find s)))
    (cond
      ((and rec (directory? (%pkg-alist-ref rec 'path "")))
       (%pkg-alist-ref rec 'path ""))
      (else
       (let ((entry (resolve-package-path s)))
         (if entry (%path-dirname entry) #f))))))

;; ==================== Package Installer (`install-package`) ====================

(define (%pkg-split-at-hash s)
  ;; Split `"url#packages/foo"` -> `(cons "url" "packages/foo")` or `(cons s #f)`
  (let ((n (string-length s)))
    (let loop ((i 0))
      (cond ((>= i n) (cons s #f))
            ((eq? (string-ref s i) #\#)
             (let ((frag (substring s (+ i 1) n)))
               (cons (substring s 0 i)
                     (if (> (string-length frag) 0) frag #f))))
            (else (loop (+ i 1)))))))

(define (%pkg-split-at-ref s)
  ;; Split `"gh:owner/repo@v1.0"` or `"file:///repo@main"` -> `(cons base "v1.0")` or `(cons s #f)`
  (let ((n (string-length s)))
    (let loop ((i (- n 1)))
      (cond ((< i 0) (cons s #f))
            ((eq? (string-ref s i) #\/) (cons s #f))
            ((eq? (string-ref s i) #\:) (cons s #f))
            ((eq? (string-ref s i) #\@)
             (cons (substring s 0 i) (substring s (+ i 1) n)))
            (else (loop (- i 1)))))))

(define (%pkg-split-url-parts s)
  ;; Parse `"gh:owner/repo@v1.0#packages/foo"` -> `(list norm-url ref subdir)`
  (let* ((hpair    (%pkg-split-at-hash s))
         (no-frag  (car hpair))
         (subdir   (cdr hpair))
         (rpair    (if (or (%pkg-str-has-prefix? no-frag "gh:")
                           (%pkg-str-has-prefix? no-frag "git+")
                           (%pkg-str-has-prefix? no-frag "file://")
                           (%pkg-str-has-prefix? no-frag "https://")
                           (%pkg-str-has-prefix? no-frag "http://"))
                       (%pkg-split-at-ref no-frag)
                       (cons no-frag #f)))
         (base-url (car rpair))
         (ref      (cdr rpair))
         (norm-url (cond
                     ((%pkg-str-has-prefix? base-url "gh:")
                      (string-append "https://github.com/"
                                     (substring base-url 3 (string-length base-url)) ".git"))
                     ((%pkg-str-has-prefix? base-url "git+")
                      (substring base-url 4 (string-length base-url)))
                     (else base-url))))
    (list norm-url ref subdir)))

(define (%pkg-is-url? s)
  (or (%pkg-str-has-prefix? s "http://")
      (%pkg-str-has-prefix? s "https://")
      (%pkg-str-has-prefix? s "git@")
      (%pkg-str-has-prefix? s "git+")
      (%pkg-str-has-prefix? s "file://")
      (%pkg-str-has-prefix? s "gh:")))

(define (%pkg-is-local-path? s)
  (or (%pkg-str-has-prefix? s "/")
      (%pkg-str-has-prefix? s "./")
      (%pkg-str-has-prefix? s "../")
      (directory? s)
      (regular-file? s)))

(define (%pkg-is-archive? s)
  (or (%path-ends-with? s ".tar.gz")
      (%path-ends-with? s ".tgz")
      (%path-ends-with? s ".zip")))

(define (%pkg-exec-argv-checked! argv ctx . rest)
  (let* ((opts (if (pair? rest) (car rest) #f))
         (r    (if opts (exec-argv argv opts) (exec-argv argv))))
    (unless (= (car r) 0)
      (error (format "~a failed (exit ~a):\n~a" ctx (car r) (cadr r))))
    (cadr r)))

(define (%pkg-build-env)
  "Environment variables exported to out-of-tree package `build` hooks so native C++ extensions
can compile cleanly against the active LiTorch headers and LibTorch installation."
  (let* ((root (canonical-path (%pkg-repo-root)))
         (envd (make-dict)))
    (dict-set! envd "LITORCH_ROOT"         root)
    (dict-set! envd "LITORCH_SRC_DIR"      (%path-join root "src"))
    (dict-set! envd "LITORCH_INCLUDE_DIR"  (%path-join root "include"))
    (dict-set! envd "LITORCH_TORCH_PREFIX" (torch-prefix))
    (dict-set! envd "LITORCH_CXX_STD"      (try (torch-cxx-std) (catch _ "c++17")))
    (dict-set! envd "LITORCH_CXX11_ABI"    (format "~a" (try (torch-cxx11-abi) (catch _ 1))))
    envd))

(define (%pkg-run-build-step! dst build ctx)
  (let* ((plat (try (os-platform) (catch _ 'linux)))
         (win? (eq? plat 'windows))
         (opts (make-dict))
         (argv (cond
                 ((list? build)   build)
                 ((string? build) (if win? (list "cmd" "/c" build) (list "/bin/sh" "-c" build)))
                 (else (error "install-package: build field must be a command string or argv list:" build)))))
    (dict-set! opts 'cwd dst)
    (dict-set! opts 'env (%pkg-build-env))
    (%pkg-exec-argv-checked! argv ctx opts)))

(define (%pkg-write-default-manifest! dir name source)
  (let ((mf (%path-join dir "package.scm")))
    (unless (regular-file? mf)
      (write-file mf
        (format "((name . ~s)\n (version . \"0.1.0\")\n (description . \"Installed LiTorch package\")\n (entry . \"init.scm\")\n (source . ~s)\n (dependencies . ()))\n"
                name source)))))

(define (%pkg-extract-archive! archive-path stage-dir)
  (mkdir-p stage-dir)
  (if (%path-ends-with? archive-path ".zip")
      (%pkg-exec-argv-checked! (list "unzip" "-q" "-o" archive-path "-d" stage-dir)
                               "install-package (unzip)")
      (%pkg-exec-argv-checked! (list "tar" "-xzf" archive-path "-C" stage-dir)
                               "install-package (tar)"))
  ;; If archive unpacked into a single top-level directory, unwrap it!
  (let* ((r (exec-argv (list "ls" "-A" stage-dir)))
         (lines (filter (lambda (x) (> (string-length x) 0))
                        (let split ((s (cadr r)) (i 0) (st 0) (acc '()))
                          (cond ((>= i (string-length s))
                                 (reverse (if (< st i) (cons (substring s st i) acc) acc)))
                                ((eq? (string-ref s i) #\newline)
                                 (split s (+ i 1) (+ i 1) (cons (substring s st i) acc)))
                                (else (split s (+ i 1) st acc)))))))
    (if (and (= (length lines) 1) (directory? (%path-join stage-dir (car lines))))
        (%path-join stage-dir (car lines))
        stage-dir)))

(define (%pkg-finalize-dir! src-dir pkg-name source-str dest-root editable? upgrade? no-deps? visited)
  (mkdir-p dest-root)
  (let* ((mf       (%pkg-read-manifest src-dir))
         (bundle   (and mf (%pkg-alist-ref mf 'packages #f))))
    ;; Multi-package bundle repository (e.g. sibling repo with `(packages . ("packages/a" "packages/b"))`)
    (if (and (list? bundle) (not (null? bundle)))
        (let ((installed '()))
          (for-each
            (lambda (sub-rel)
              (let* ((sub-str (if (symbol? sub-rel) (symbol->string sub-rel) sub-rel))
                     (sub-dir (%path-join src-dir sub-str))
                     (sub-nm  (%pkg-strip-ext (%pkg-basename sub-dir))))
                (unless (directory? sub-dir)
                  (error (format "install-package: bundle subpackage '~a' not found in ~a" sub-str src-dir)))
                (set! installed
                  (cons (%pkg-finalize-dir! sub-dir sub-nm
                                            (string-append source-str "#" sub-str)
                                            dest-root editable? upgrade? no-deps? visited)
                        installed))))
            bundle)
          (reverse installed))
        (let* ((final-nm (or (and mf (%pkg-alist-ref mf 'name #f)) pkg-name))
               (ver      (or (and mf (%pkg-alist-ref mf 'version #f)) "0.1.0"))
               (desc     (or (and mf (%pkg-alist-ref mf 'description #f)) ""))
               (entry    (or (and mf (%pkg-alist-ref mf 'entry #f)) "init.scm"))
               (deps     (or (and mf (%pkg-alist-ref mf 'dependencies #f)) '()))
               (build    (and mf (%pkg-alist-ref mf 'build #f)))
               (dst      (%path-join dest-root final-nm)))
          (when (or (directory? dst) (file-exists? dst))
            (if upgrade?
                (remove-path! dst)
                (begin
                  (println (format "[lipip] Package '~a' (~a) is already installed at ~a (pass 'upgrade? #t to reinstall)."
                                   final-nm ver dst))
                  (set! dst #f))))
          (when dst
            (if editable?
                (let ((abs-src (canonical-path src-dir)))
                  (%pkg-exec-argv-checked! (list "ln" "-s" abs-src dst)
                                           "install-package (editable symlink)"))
                (begin
                  (%pkg-exec-argv-checked! (list "cp" "-r" src-dir dst)
                                           "install-package (copy)")
                  (%pkg-write-default-manifest! dst final-nm source-str)))
            (when (and build (or (and (string? build) (> (string-length build) 0))
                                 (and (list? build) (not (null? build)))))
              (println (format "[lipip] Running build step for '~a': ~a" final-nm build))
              (%pkg-run-build-step! dst build (format "install-package build (~a)" final-nm)))
            (%pkg-db-put! (list (cons 'name final-nm)
                                (cons 'version ver)
                                (cons 'description desc)
                                (cons 'entry entry)
                                (cons 'path dst)
                                (cons 'source source-str)
                                (cons 'editable editable?)))
            (println (format "[lipip] Installed '~a' (~a) -> ~a~a"
                             final-nm ver dst (if editable? " [editable]" "")))
            ;; Install dependencies recursively
            (unless no-deps?
              (for-each
                (lambda (dep)
                  (let* ((dep-str (if (symbol? dep) (symbol->string dep) dep))
                         (dep-dst (%path-join dest-root dep-str)))
                    (unless (or (member dep-str visited)
                                (and (not (%pkg-is-url? dep-str))
                                     (not (%pkg-is-local-path? dep-str))
                                     (directory? dep-dst)))
                      (println (format "[lipip] Resolving dependency '~a' for '~a' ..." dep-str final-nm))
                      (%pkg-install-impl dep-str dest-root #f #f #f (cons final-nm visited)))))
                deps)))
          final-nm))))

(define (%pkg-select-subdir root-dir subdir source-desc)
  (if (and subdir (> (string-length subdir) 0))
      (let ((sub (%path-join root-dir subdir)))
        (unless (directory? sub)
          (error (format "install-package: subdirectory '~a' not found in ~a" subdir source-desc)))
        sub)
      root-dir))

(define (%pkg-install-impl spec dest-root upgrade? editable? no-deps? visited)
  (let ((s (if (symbol? spec) (symbol->string spec) spec)))
    (cond
      ;; 1. Local file, archive, or directory
      ((%pkg-is-local-path? s)
       (cond
         ((directory? s)
          (let ((nm (%pkg-strip-ext (%pkg-basename (canonical-path s)))))
            (%pkg-finalize-dir! s nm s dest-root editable? upgrade? no-deps? visited)))
         ((%pkg-is-archive? s)
          (let* ((stage (%path-join (system-temp-dir) (format "lipip_stage_~a" (hash-string (format "~a_~a" s (time-ms))))))
                 (unpacked (%pkg-extract-archive! s stage))
                 (nm (%pkg-strip-ext (%pkg-basename s)))
                 (res (%pkg-finalize-dir! unpacked nm s dest-root #f upgrade? no-deps? visited)))
            (remove-path! stage)
            res))
         ((%path-ends-with? s ".scm")
          (let* ((nm (%pkg-strip-ext (%pkg-basename s)))
                 (stage (%path-join (system-temp-dir) (format "lipip_scm_~a" (hash-string (format "~a_~a" s (time-ms)))))))
            (mkdir-p stage)
            (%pkg-exec-argv-checked! (list "cp" s (%path-join stage "init.scm"))
                                     "install-package (copy .scm)")
            (%pkg-write-default-manifest! stage nm s)
            (let ((res (%pkg-finalize-dir! stage nm s dest-root #f upgrade? no-deps? visited)))
              (remove-path! stage)
              res)))
         (else
          (error "install-package: unsupported local path:" s))))

      ;; 2. Remote URL or Git / GitHub shorthand (supports `@ref` and `#subdir`!)
      ((%pkg-is-url? s)
       (let* ((parts    (%pkg-split-url-parts s))
              (norm-url (car parts))
              (ref      (cadr parts))
              (subdir   (caddr parts))
              (stage    (%path-join (system-temp-dir) (format "lipip_dl_~a" (hash-string (format "~a_~a" s (time-ms)))))))
         (mkdir-p stage)
         (let ((res
                (try
                  (cond
                    ;; Remote archive (.tar.gz / .tgz / .zip)
                    ((%pkg-is-archive? norm-url)
                     (let* ((arch (%path-join stage (%pkg-basename norm-url)))
                            (nm   (%pkg-strip-ext (%pkg-basename (or subdir norm-url)))))
                       (println (format "[lipip] Downloading ~a ..." norm-url))
                       (%pkg-exec-argv-checked! (list "curl" "-fSL" "--retry" "3" norm-url "-o" arch)
                                                "install-package (curl)")
                       (let* ((unpacked (%pkg-extract-archive! arch (%path-join stage "out")))
                              (target   (%pkg-select-subdir unpacked subdir norm-url)))
                         (%pkg-finalize-dir! target nm s dest-root #f upgrade? no-deps? visited))))
                    ;; Single remote `.scm` file
                    ((%path-ends-with? norm-url ".scm")
                     (let* ((nm (%pkg-strip-ext (%pkg-basename norm-url)))
                            (pkg-s (%path-join stage "pkg")))
                       (mkdir-p pkg-s)
                       (println (format "[lipip] Downloading ~a ..." norm-url))
                       (%pkg-exec-argv-checked! (list "curl" "-fSL" "--retry" "3" norm-url "-o" (%path-join pkg-s "init.scm"))
                                                "install-package (curl)")
                       (%pkg-write-default-manifest! pkg-s nm s)
                       (%pkg-finalize-dir! pkg-s nm s dest-root #f upgrade? no-deps? visited)))
                    ;; Git repository clone (GitHub / GitLab / file://), with optional `@ref` and `#subdir`
                    (else
                     (let* ((nm   (%pkg-strip-ext (%pkg-basename (or subdir norm-url))))
                            (repo (%path-join stage "repo"))
                            (argv (append (list "git" "clone" "--depth" "1")
                                          (if ref (list "--branch" ref) '())
                                          (list norm-url repo))))
                       (println (format "[lipip] Cloning ~a~a~a ..."
                                        norm-url
                                        (if ref (format " (@~a)" ref) "")
                                        (if subdir (format " [#~a]" subdir) "")))
                       (%pkg-exec-argv-checked! argv "install-package (git clone)")
                       (let ((target (%pkg-select-subdir repo subdir norm-url)))
                         (%pkg-finalize-dir! target nm s dest-root #f upgrade? no-deps? visited)))))
                  (catch err
                    (remove-path! stage)
                    (error err)))))
           (remove-path! stage)
           res)))

      ;; 3. Registry lookup by package name
      (else
       (let ((reg (%pkg-registry-find s)))
         (unless reg
           (error (format "install-package: unknown package ~s.
  Run `(search-packages \"\")` to see registry packages, or pass a Git URL (`\"gh:user/repo\"` or `\"gh:user/repo#subdir\"`),
  archive URL (`\"https://.../pkg.tar.gz\"`), or local directory (`\"./my-pkg\"`)." s)))
         (let ((kind (%pkg-alist-ref reg 'kind 'builtin)))
           (cond
             ((eq? kind 'builtin)
              (let* ((ver    (%pkg-alist-ref reg 'version "1.0.0"))
                     (so-rel (%pkg-alist-ref reg 'native-so #f))
                     (setup  (%pkg-alist-ref reg 'setup-script #f))
                     (repo   (%pkg-repo-root))
                     (so-p   (and so-rel (%path-join repo so-rel))))
                (cond
                  ((and so-p (not (regular-file? so-p)) setup)
                   (println (format "[lipip] Installing native backend for built-in package '~a' via ~a ..." s setup))
                   (%pkg-run-build-step! repo (list "bash" setup) (format "install-package (~a)" s))
                   (println (format "[lipip] Built-in package '~a' (~a) is ready!" s ver)))
                  ((and upgrade? setup)
                   (println (format "[lipip] Rebuilding built-in package '~a' via ~a ..." s setup))
                   (%pkg-run-build-step! repo (list "bash" setup) (format "install-package (~a)" s))
                   (println (format "[lipip] Built-in package '~a' (~a) updated!" s ver)))
                  (else
                   (println (format "[lipip] Built-in package '~a' (~a) is already installed and ready: (import ~s as '~a)"
                                    s ver s (%pkg-alist-ref reg 'alias s)))))
                s))
             ((eq? kind 'local)
              (let* ((repo   (%pkg-repo-root))
                     (so-rel (%pkg-alist-ref reg 'native-so #f))
                     (setup  (%pkg-alist-ref reg 'setup-script #f))
                     (so-p   (and so-rel (%path-join repo so-rel)))
                     (src    (%path-join repo (%pkg-alist-ref reg 'path ""))))
                (when (and setup (or (and so-p (not (regular-file? so-p))) upgrade?))
                  (println (format "[lipip] Running native setup for package '~a' via ~a ..." s setup))
                  (%pkg-run-build-step! repo (list "bash" setup) (format "install-package (~a)" s)))
                (%pkg-install-impl src dest-root upgrade? editable? no-deps? visited)))
             ((or (eq? kind 'git) (eq? kind 'url))
              (let* ((base-url (%pkg-alist-ref reg 'url ""))
                     (ref      (%pkg-alist-ref reg 'ref #f))
                     (subdir   (%pkg-alist-ref reg 'subdir #f))
                     (spec-url (string-append
                                 base-url
                                 (if (and ref (> (string-length ref) 0)) (string-append "@" ref) "")
                                 (if (and subdir (> (string-length subdir) 0)) (string-append "#" subdir) ""))))
                (%pkg-install-impl spec-url dest-root upgrade? #f no-deps? visited)))
             (else
              (error "install-package: unsupported registry kind:" kind)))))))))

(define (install-package spec . opts)
  "Download and install a LiTorch package into `*package-dir*` (`~/.litorch/packages`).
`spec` may be:
  - A package name in the registry (e.g. `\"nnlib\"`, `\"cgal\"`, `\"vecmath\"`)
  - A GitHub shorthand (`\"gh:user/repo\"`, `\"gh:user/repo@v1.0\"`, or `\"gh:user/repo@v1.0#packages/subpkg\"`)
  - A Git URL (`\"https://github.com/user/repo.git\"`, `\"file:///path/to/repo#subdir\"`)
  - A remote or local `.tar.gz`/`.zip` archive or `.scm` file
  - A local package directory (`\"./my-pkg\"`)
Options: `'upgrade? #f`, `'editable? #f`, `'dest *package-dir*`, `'no-deps? #f`."
  (let* ((cfg       (%pkg-parse-opts opts (list (cons 'upgrade? #f)
                                                (cons 'editable? #f)
                                                (cons 'dest *package-dir*)
                                                (cons 'no-deps? #f))))
         (dest      (dict-ref cfg 'dest *package-dir*))
         (upgrade?  (dict-ref cfg 'upgrade? #f))
         (editable? (dict-ref cfg 'editable? #f))
         (no-deps?  (dict-ref cfg 'no-deps? #f)))
    (%pkg-install-impl spec dest upgrade? editable? no-deps? '())))

(define (uninstall-package name)
  "Remove a user-installed package from `*package-dir*` (`~/.litorch/packages`)."
  (let* ((s   (if (symbol? name) (symbol->string name) name))
         (rec (%pkg-db-find s))
         (dst (if rec (%pkg-alist-ref rec 'path (%path-join *package-dir* s))
                      (%path-join *package-dir* s))))
    (cond
      ((or rec (directory? dst) (file-exists? dst))
       (when (or (directory? dst) (file-exists? dst))
         (remove-path! dst))
       (%pkg-db-remove! s)
       ;; Purge any cached modules under dst
       (println (format "[lipip] Uninstalled '~a' (removed ~a)." s dst))
       #t)
      ((%pkg-registry-find s)
       (println (format "[lipip] '~a' is a built-in LiTorch package and cannot be uninstalled." s))
       #f)
      (else
       (error (format "uninstall-package: package '~a' is not installed." s))))))

(define (list-packages . opts)
  "List user-installed, remote registry, bundled (`packages/`), and core (`lib/`) LiTorch packages. Pass `'quiet? #t` to return data without printing."
  (let* ((cfg      (%pkg-parse-opts opts '((quiet? . #f))))
         (quiet?   (dict-ref cfg 'quiet? #f))
         (user     (%pkg-db-read))
         (reg      (%pkg-load-registry))
         (builtins (filter (lambda (e) (eq? (%pkg-alist-ref e 'kind 'builtin) 'builtin)) reg))
         (bundled  (filter (lambda (e) (eq? (%pkg-alist-ref e 'kind 'builtin) 'local)) reg))
         (remote   (filter (lambda (e)
                             (let ((k (%pkg-alist-ref e 'kind 'builtin)))
                               (or (eq? k 'git) (eq? k 'url))))
                           reg)))
    (unless quiet?
      (println (format "User-installed packages (~a):" *package-dir*))
      (if (null? user)
          (println "  (none — try `(install-package \"gui\")` or `./lipip install <pkg>`)")
          (for-each
            (lambda (e)
              (println (format "  ~a (~a)~a  — ~a"
                               (%pkg-alist-ref e 'name "")
                               (%pkg-alist-ref e 'version "?")
                               (if (%pkg-alist-ref e 'editable #f) " [editable]" "")
                               (%pkg-alist-ref e 'description ""))))
            user))
      (println "\nCore LiTorch libraries (lib/):")
      (for-each
        (lambda (e)
          (let* ((so-rel (%pkg-alist-ref e 'native-so #f))
                 (status (if so-rel
                             (if (regular-file? (%path-join (%pkg-repo-root) so-rel))
                                 "ready" "needs setup")
                             "ready")))
            (println (format "  ~a (~a) [~a]  — ~a"
                             (%pkg-alist-ref e 'name "")
                             (%pkg-alist-ref e 'version "1.0.0")
                             status
                             (%pkg-alist-ref e 'description "")))))
        builtins)
      (println "\nBundled LiTorch packages (packages/):")
      (for-each
        (lambda (e)
          (let* ((so-rel (%pkg-alist-ref e 'native-so #f))
                 (status (if so-rel
                             (if (regular-file? (%path-join (%pkg-repo-root) so-rel))
                                 "ready" "needs setup")
                             "ready")))
            (println (format "  ~a (~a) [~a]  — ~a"
                             (%pkg-alist-ref e 'name "")
                             (%pkg-alist-ref e 'version "1.0.0")
                             status
                             (%pkg-alist-ref e 'description "")))))
        bundled)
      (unless (null? remote)
        (println "\nRemote registry packages (install via `./lipip install <name>`):")
        (for-each
          (lambda (e)
            (let* ((nm     (%pkg-alist-ref e 'name ""))
                   (status (if (%pkg-db-find nm) "installed" "available")))
              (println (format "  ~a (~a) [~a]  — ~a"
                               nm
                               (%pkg-alist-ref e 'version "1.0.0")
                               status
                               (%pkg-alist-ref e 'description "")))))
          remote)))
    (list (cons 'installed user) (cons 'bundled bundled) (cons 'remote remote) (cons 'builtin builtins))))

(define (search-packages query . opts)
  "Search the LiTorch package registry for packages matching `query` (case-insensitive)."
  (let* ((cfg    (%pkg-parse-opts opts '((quiet? . #f))))
         (quiet? (dict-ref cfg 'quiet? #f))
         (q      (%pkg-tolower (if (symbol? query) (symbol->string query) query)))
         (hits   (filter (lambda (e)
                           (or (= (string-length q) 0)
                               (%pkg-str-contains? (%pkg-tolower (%pkg-alist-ref e 'name "")) q)
                               (%pkg-str-contains? (%pkg-tolower (%pkg-alist-ref e 'description "")) q)))
                         (%pkg-load-registry))))
    (unless quiet?
      (if (null? hits)
          (println (format "No packages matching ~s." query))
          (for-each
            (lambda (e)
              (println (format "  ~a (~a) [~a]  — ~a"
                               (%pkg-alist-ref e 'name "")
                               (%pkg-alist-ref e 'version "?")
                               (%pkg-alist-ref e 'kind 'builtin)
                               (%pkg-alist-ref e 'description ""))))
            hits)))
    hits))

(define (package-info name)
  "Display detailed metadata and entry point for an installed or registry package `name`."
  (let* ((s   (if (symbol? name) (symbol->string name) name))
         (rec (%pkg-db-find s))
         (reg (%pkg-registry-find s))
         (res (resolve-package-path s))
         (info (or rec reg)))
    (unless (or info res)
      (error (format "package-info: package '~a' not found." s)))
    (println (format "Package:     ~a" s))
    (when info
      (println (format "Version:     ~a" (%pkg-alist-ref info 'version "1.0.0")))
      (println (format "Description: ~a" (%pkg-alist-ref info 'description "")))
      (when (%pkg-alist-ref info 'source #f)
        (println (format "Source:      ~a" (%pkg-alist-ref info 'source ""))))
      (when (%pkg-alist-ref info 'url #f)
        (println (format "URL:         ~a" (%pkg-alist-ref info 'url ""))))
      (when (%pkg-alist-ref info 'subdir #f)
        (println (format "Subdir:      ~a" (%pkg-alist-ref info 'subdir ""))))
      (when (%pkg-alist-ref info 'path #f)
        (println (format "Location:    ~a" (%pkg-alist-ref info 'path "")))))
    (when res
      (println (format "Entry file:  ~a" res)))
    (or info res)))

(define (create-package! name . opts)
  "Scaffold a new LiTorch package directory `<dir>/<name>` with `package.scm`, `init.scm`, and a test script."
  (let* ((s    (if (symbol? name) (symbol->string name) name))
         (cfg  (%pkg-parse-opts opts '((dir . ".") (description . "A LiTorch package"))))
         (root (%path-join (dict-ref cfg 'dir ".") s))
         (desc (dict-ref cfg 'description "A LiTorch package")))
    (when (directory? root)
      (error (format "create-package!: directory '~a' already exists." root)))
    (mkdir-p root)
    (write-file (%path-join root "package.scm")
      (format "((name . ~s)\n (version . \"0.1.0\")\n (description . ~s)\n (entry . \"init.scm\")\n (dependencies . ()))\n"
              s desc))
    (write-file (%path-join root "init.scm")
      (format ";; ~a — ~a\n\n(define __doc__ ~s)\n\n(define (hello who)\n  \"Return a greeting string.\"\n  (format \"Hello, ~a from ~a!\" who ~s))\n\n(export hello)\n"
              s desc desc "~a" "~a" s))
    (println (format "[lipip] Created package scaffold at ~a/" root))
    (println (format "  Install locally with: ./lipip install -e ~a" root))
    root))

;; Record all core startup libraries in `*loaded-files*` so `(import "compiler")`,
;; `(libload "match")`, etc. are O(1) no-ops instead of re-evaluating protected startup definitions.
(for-each (lambda (lib)
            (let ((p (resolve-load-path lib)))
              (when p (dict-set! *loaded-files* p #t))))
          '("prelude" "docs" "compiler" "pretty" "infix" "match" "pkg"))
