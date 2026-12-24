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

(define (%pkg-user-root)
  (%path-join (%pkg-home) ".litorch"))

(define (%pkg-repo-root)
  (let ((exe (executable-dir)))
    (cond ((regular-file? "packages/registry.scm") ".")
          ((and exe (regular-file? (%path-join exe "packages/registry.scm"))) exe)
          (else "."))))

(define (%pkg-default-root)
  ;; Prefer `<litorch-root>/local` (Lush-style visible local directory, gitignored)
  ;; when running from a writable LiTorch checkout; fall back to `~/.litorch`
  ;; if installed system-wide (e.g. under `/usr/` or `/opt/`) or when `LITORCH_HOME` is set.
  (let ((env-home (getenv "LITORCH_HOME")))
    (if (and env-home (> (string-length env-home) 0))
        env-home
        (let* ((repo  (%pkg-repo-root))
               (canon (try (canonical-path repo) (catch _ repo)))
               (n     (string-length canon)))
          (if (and (regular-file? (%path-join repo "packages/registry.scm"))
                   (not (and (>= n 5) (string=? (substring canon 0 5) "/usr/")))
                   (not (and (>= n 5) (string=? (substring canon 0 5) "/opt/"))))
              (%path-join canon "local")
              (%pkg-user-root))))))

(define *package-root*
  (%pkg-default-root)
  "Root directory for locally-installed LiTorch packages, examples, docs, and metadata (default `<litorch-root>/local`, or `~/.litorch` via `--user` / `LITORCH_HOME`).")

(define *package-dir*
  (let ((env-pkgs (getenv "LITORCH_PACKAGES")))
    (if (and env-pkgs (> (string-length env-pkgs) 0))
        env-pkgs
        (%path-join *package-root* "packages")))
  "Directory where `install-package` / `lipip` installs packages (default `<litorch-root>/local/packages`).")

(define *package-db-file*
  (%path-join *package-root* "installed.scm")
  "S-expression database of locally-installed packages.")

(define (use-user-package-root!)
  "Switch `*package-root*`, `*package-dir*`, and `*package-db-file*` to user-global `~/.litorch`."
  (let ((u (%pkg-user-root)))
    (set! *package-root* u)
    (set! *package-dir* (%path-join u "packages"))
    (set! *package-db-file* (%path-join u "installed.scm"))
    u))

(define *package-registries*
  (let ((env-reg (getenv "LITORCH_REGISTRY")))
    (if (and env-reg (> (string-length env-reg) 0))
        (list env-reg)
        '()))
  "Optional list of remote registry URLs or local `.scm` registry files searched by `install-package`.")

(define *lipip-sys-pkg-manager* #f
  "Optional override for the host system package manager used by `install-system-deps!` (`'apt`, `'brew`, `'dnf`, `'pacman`, `'vcpkg`, `'pip`, or `#f` for auto-detect).")

(define *lipip-auto-install-sys-deps* #f
  "When `#t`, `install-package` automatically installs missing `system-deps` without requiring `'sys-deps 'install` / `--sys-deps`.")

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

(define (%pkg-split-env-path s)
  (let* ((sep (if (eq? (try (os-platform) (catch _ 'linux)) 'windows) #\; #\:))
         (n   (string-length s)))
    (let loop ((i 0) (st 0) (acc '()))
      (cond ((>= i n)
             (reverse (if (> i st) (cons (substring s st i) acc) acc)))
            ((eq? (string-ref s i) sep)
             (loop (+ i 1) (+ i 1)
                   (if (> i st) (cons (substring s st i) acc) acc)))
            (else (loop (+ i 1) st acc))))))

(define (%pkg-search-roots)
  (let* ((cur-file  (current-load-file))
         (cur-dir   (if cur-file (%path-dirname cur-file) ""))
         (env-pkgs  (let ((e (getenv "LITORCH_PACKAGE_PATH")))
                      (if (and e (> (string-length e) 0)) (%pkg-split-env-path e) '())))
         (local-dir "local/packages")
         (exe-dir   (executable-dir))
         (exe-local (if exe-dir (%path-join exe-dir "local/packages") #f))
         (dot-local ".litorch/packages")
         (user-pkgs (%path-join (%pkg-user-root) "packages"))
         (exe-pkgs  (if exe-dir (%path-join exe-dir "packages") #f)))
    (%dedup-strings
      (append (list ".")
              (if (> (string-length cur-dir) 0) (list cur-dir) '())
              env-pkgs
              (if (directory? local-dir) (list local-dir) '())
              (if (and exe-local (directory? exe-local)) (list exe-local) '())
              (if (directory? dot-local) (list dot-local) '())
              (if (directory? *package-dir*) (list *package-dir*) '())
              (if (directory? user-pkgs) (list user-pkgs) '())
              (if (directory? "packages") (list "packages") '())
              (if (and exe-pkgs (directory? exe-pkgs)) (list exe-pkgs) '())
              *load-path*))))

(define (package-search-roots)
  "Return the full ordered list of directories searched by `import`, `libload`, and `resolve-package-path`
(cwd, current file dir, `LITORCH_PACKAGE_PATH`, `local/packages`, `.litorch/packages`, `*package-dir*`, `~/.litorch/packages`, `packages/`, and `*load-path*`)."
  (%pkg-search-roots))

(define (resolve-package-path name)
  "Resolve a package or module name (`\"nnlib\"`, `\"my_pkg\"`, `\"pkg.submod\"`, or a path)
to its entry `.scm` file. Searches cwd, current file dir, `LITORCH_PACKAGE_PATH`, `local/packages`,
`.litorch/packages`, `*package-dir*`, `~/.litorch/packages`, `packages/`, and `*load-path*` (`lib/`, etc.).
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

;; Upgrade `resolve-load-path` and `libload` so legacy `(load "my_pkg")` / `(libload "my_pkg")`
;; also automatically find installed packages in `~/.litorch/packages` and report helpful registry hints!
(define %prelude-resolve-load-path resolve-load-path)
(define (resolve-load-path name)
  "Resolve library/package/file `name` across cwd, current file dir, installed packages, and `*load-path*`."
  (or (%prelude-resolve-load-path name)
      (resolve-package-path name)))

(define (%pkg-not-found-msg ctx name)
  (let* ((s    (if (symbol? name) (symbol->string name) name))
         (reg  (try (%pkg-registry-find s) (catch _ #f)))
         (hint (if reg
                   (let ((src (or (%pkg-alist-ref reg 'url #f) (%pkg-alist-ref reg 'source #f))))
                     (format "\n  Hint: ~s is an external package in the LiTorch registry~a.\n  Install it with: ./lipip install ~a  (or `(install-package ~s)`)"
                             s (if (string? src) (format " (~a)" src) "") s s))
                   "")))
    (format "~a: cannot find ~s (searched ~s)~a" ctx s (%pkg-search-roots) hint)))

(define (libload path)
  "Lush-style load-once: resolve and load `path` across `*load-path*` and `*package-dir*` only if not already loaded."
  (let ((resolved (resolve-load-path path)))
    (unless resolved
      (error (%pkg-not-found-msg "libload" path)))
    (if (dict-has? *loaded-files* resolved)
        #f
        (begin
          (dict-set! *loaded-files* resolved #t)
          (try
            (%raw-load resolved)
            (catch err
              (dict-delete! *loaded-files* resolved)
              (error err)))
          #t))))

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
      (error (%pkg-not-found-msg "import-module" pkg-str)))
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

(define (%pkg-display-path p)
  ;; Shorten paths inside current working directory for readable CLI output (e.g. `local/examples/llm/...`).
  (let* ((cwd   (try (canonical-path ".") (catch _ ".")))
         (pfx   (if (%path-ends-with? cwd "/") cwd (string-append cwd "/")))
         (canon (try (canonical-path p) (catch _ p))))
    (if (%pkg-str-has-prefix? canon pfx)
        (substring canon (string-length pfx) (string-length canon))
        p)))

(define (%pkg-root-for-dest dest-root)
  (cond
    ((equal? dest-root *package-dir*) *package-root*)
    ((string=? (%pkg-basename dest-root) "packages") (%path-dirname dest-root))
    (else dest-root)))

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

;; ==================== System Dependencies (pkg-config / headers / OS pkg manager) ====================

(define (%pkg-split-char s ch)
  (let ((n (string-length s)))
    (let loop ((i 0) (st 0) (acc '()))
      (cond ((>= i n)
             (reverse (if (< st i) (cons (substring s st i) acc) acc)))
            ((eq? (string-ref s i) ch)
             (loop (+ i 1) (+ i 1) (if (< st i) (cons (substring s st i) acc) acc)))
            (else (loop (+ i 1) st acc))))))

(define (%pkg-trim s)
  (let* ((n (string-length s))
         (ws? (lambda (c) (or (eq? c #\space) (eq? c #\tab) (eq? c #\newline) (eq? c #\return))))
         (i (let loop ((k 0))
              (if (and (< k n) (ws? (string-ref s k))) (loop (+ k 1)) k)))
         (j (let loop ((k n))
              (if (and (> k i) (ws? (string-ref s (- k 1)))) (loop (- k 1)) k))))
    (substring s i j)))

(define (%pkg-find-exe name)
  "Search PATH for executable `name` (without invoking a shell); returns full path or `#f`."
  (let* ((plat (try (os-platform) (catch _ 'linux)))
         (win? (eq? plat 'windows))
         (sep  (if win? #\; #\:))
         (path-env (or (getenv "PATH") "")))
    (let loop ((dirs (%pkg-split-char path-env sep)))
      (if (null? dirs)
          #f
          (let* ((d (car dirs))
                 (p (%path-join d name))
                 (p-exe (if win? (string-append p ".exe") #f)))
            (cond ((regular-file? p) p)
                  ((and p-exe (regular-file? p-exe)) p-exe)
                  (else (loop (cdr dirs)))))))))

(define (%pkg-is-root?)
  (let ((plat (try (os-platform) (catch _ 'linux))))
    (if (eq? plat 'windows)
        #f
        (try
          (let ((r (exec-argv (list "id" "-u"))))
            (and (= (car r) 0) (string=? (%pkg-trim (cadr r)) "0")))
          (catch _ #f)))))

(define (%pkg-manager-available? mgr)
  (cond
    ((eq? mgr 'apt)    (and (%pkg-find-exe "apt-get") #t))
    ((eq? mgr 'brew)   (and (%pkg-find-exe "brew") #t))
    ((eq? mgr 'dnf)    (and (%pkg-find-exe "dnf") #t))
    ((eq? mgr 'pacman) (and (%pkg-find-exe "pacman") #t))
    ((eq? mgr 'vcpkg)  (and (%pkg-find-exe "vcpkg") #t))
    ((eq? mgr 'pip)    (and (or (%pkg-find-exe "python3") (%pkg-find-exe "pip3") (%pkg-find-exe "pip")) #t))
    (else #f)))

(define (%pkg-available-sys-managers . rest)
  (let* ((pref (if (and (pair? rest) (car rest)) (car rest) *lipip-sys-pkg-manager*))
         (plat (try (os-platform) (catch _ 'linux)))
         (base (cond
                 ((eq? plat 'macos)   '(brew pip))
                 ((eq? plat 'windows) '(vcpkg pip))
                 (else                '(apt dnf pacman brew pip))))
         (avail (filter %pkg-manager-available? base)))
    (if pref
        (cons pref (filter (lambda (m) (not (eq? m pref))) avail))
        avail)))

(define (%pkg-detect-sys-manager . rest)
  (let ((ms (apply %pkg-available-sys-managers rest)))
    (if (null? ms) #f (car ms))))

(define (%pkg-as-str-list v)
  (cond
    ((not v) '())
    ((string? v) (if (> (string-length v) 0) (list v) '()))
    ((symbol? v) (list (symbol->string v)))
    ((list? v)
     (filter (lambda (x) (> (string-length x) 0))
             (map (lambda (x) (if (symbol? x) (symbol->string x) (if (string? x) x ""))) v)))
    (else '())))

(define (%pkg-include-search-dirs)
  (let* ((repo   (%pkg-repo-root))
         (sys-p  (or (getenv "LITORCH_SYS_PREFIX") (getenv "SYS_PREFIX")))
         (opt-subs '("cgal" "faiss" "ffmpeg" "mujoco" "raylib" "opencsg" "openvino"))
         (opt-dirs (append
                     (map (lambda (sub) (%path-join (%path-join (%path-join repo ".opt") sub) "include")) opt-subs)
                     (list (%path-join repo ".opt/openvino/runtime/include")))))
    (%dedup-strings
      (append
        (if (and sys-p (> (string-length sys-p) 0))
            (list (%path-join sys-p "include") (%path-join sys-p "include/qt6"))
            '())
        opt-dirs
        (list "/opt/homebrew/include"
              "/opt/homebrew/opt/qt@6/include"
              "/usr/local/opt/qt@6/include"
              "/usr/local/include"
              "/usr/include"
              "/usr/include/x86_64-linux-gnu"
              "/usr/include/aarch64-linux-gnu"
              "/usr/include/qt6"
              "/usr/include/x86_64-linux-gnu/qt6"
              "/usr/include/aarch64-linux-gnu/qt6")))))

(define (%pkg-sysdep-applies? dep)
  (let ((os-spec (%pkg-alist-ref dep 'os #f)))
    (if (not os-spec)
        #t
        (let* ((plat (try (os-platform) (catch _ 'linux)))
               (allowed (if (list? os-spec) os-spec (list os-spec))))
          (and (memq plat allowed) #t)))))

(define (%pkg-all? pred xs)
  (let loop ((ls xs))
    (cond ((null? ls) #t)
          ((pred (car ls)) (loop (cdr ls)))
          (else #f))))

(define (%pkg-any? pred xs)
  (let loop ((ls xs))
    (cond ((null? ls) #f)
          ((pred (car ls)) #t)
          (else (loop (cdr ls))))))

(define (%pkg-pkg-config-ok? names)
  (and (not (null? names))
       (%pkg-find-exe "pkg-config")
       (%pkg-all?
         (lambda (pc)
           (try (= (car (exec-argv (list "pkg-config" "--exists" pc))) 0)
                (catch _ #f)))
         names)))

(define (%pkg-headers-ok? headers)
  (and (not (null? headers))
       (let ((dirs (%pkg-include-search-dirs)))
         (%pkg-all?
           (lambda (hdr)
             (or (regular-file? hdr)
                 (%pkg-any? (lambda (d) (regular-file? (%path-join d hdr))) dirs)))
           headers))))

(define (%pkg-cmds-ok? cmds)
  (and (not (null? cmds))
       (%pkg-all? (lambda (c) (and (%pkg-find-exe c) #t)) cmds)))

(define (%pkg-files-ok? files)
  (and (not (null? files))
       (let ((repo (%pkg-repo-root)))
         (%pkg-all?
           (lambda (f)
             (or (regular-file? f)
                 (regular-file? (%path-join repo f))))
           files))))

(define (%pkg-sysdep-satisfied? dep)
  "Return `#t` if system dependency entry `dep` is satisfied on this host."
  (let* ((pcs   (%pkg-as-str-list (%pkg-alist-ref dep 'pkg-config #f)))
         (hdrs  (%pkg-as-str-list (%pkg-alist-ref dep 'header #f)))
         (cmds  (%pkg-as-str-list (or (%pkg-alist-ref dep 'cmd #f) (%pkg-alist-ref dep 'command #f))))
         (files (%pkg-as-str-list (or (%pkg-alist-ref dep 'file #f) (%pkg-alist-ref dep 'path #f)))))
    (or (%pkg-pkg-config-ok? pcs)
        (%pkg-headers-ok? hdrs)
        (%pkg-cmds-ok? cmds)
        (%pkg-files-ok? files))))

(define (%pkg-format-sys-install-argv mgr pkgs)
  (let* ((clean (%dedup-strings pkgs))
         (sudo? (and (not (%pkg-is-root?)) (%pkg-find-exe "sudo") #t))
         (with-sudo (lambda (argv) (if sudo? (cons "sudo" argv) argv))))
    (cond
      ((null? clean) #f)
      ((eq? mgr 'apt)    (with-sudo (append (list "apt-get" "install" "-y") clean)))
      ((eq? mgr 'brew)   (append (list "brew" "install") clean))
      ((eq? mgr 'dnf)    (with-sudo (append (list "dnf" "install" "-y") clean)))
      ((eq? mgr 'pacman) (with-sudo (append (list "pacman" "-S" "--noconfirm" "--needed") clean)))
      ((eq? mgr 'vcpkg)  (append (list "vcpkg" "install") clean))
      ((eq? mgr 'pip)    (append (list "python3" "-m" "pip" "install") clean))
      (else #f))))

(define (%pkg-format-argv argv)
  (string-join
    (map (lambda (a)
           (if (or (%pkg-str-contains? a " ") (%pkg-str-contains? a "\""))
               (format "~s" a)
               a))
         argv)
    " "))

(define (%pkg-plan-sys-installs missing . rest)
  "Group `missing` system-deps into `((mgr . argv) ...)` commands plus any `unmapped` entries."
  (let* ((pref   (if (pair? rest) (car rest) #f))
         (mgrs   (%pkg-available-sys-managers pref))
         (groups (make-dict))
         (order  '())
         (unmapped '()))
    (for-each
      (lambda (dep)
        (let loop ((ms mgrs))
          (if (null? ms)
              (set! unmapped (cons dep unmapped))
              (let* ((m    (car ms))
                     (pkgs (%pkg-as-str-list (%pkg-alist-ref dep m #f))))
                (if (not (null? pkgs))
                    (let ((prev (dict-ref groups m '())))
                      (when (null? prev)
                        (set! order (cons m order)))
                      (dict-set! groups m (append prev pkgs)))
                    (loop (cdr ms)))))))
      missing)
    (let ((cmds '()))
      (for-each
        (lambda (m)
          (let ((argv (%pkg-format-sys-install-argv m (dict-ref groups m '()))))
            (when argv
              (set! cmds (cons (cons m argv) cmds)))))
        (reverse order))
      (list (cons 'install-cmds (reverse cmds))
            (cons 'unmapped (reverse unmapped))))))

(define (%pkg-merge-sysdeps a b)
  (let ((seen '()) (out '()))
    (for-each
      (lambda (dep)
        (when (list? dep)
          (let ((nm (%pkg-alist-ref dep 'name (format "~a" dep))))
            (unless (member nm seen)
              (set! seen (cons nm seen))
              (set! out (cons dep out))))))
      (append (or a '()) (or b '())))
    (reverse out)))

(define (%pkg-resolve-sysdeps-target target)
  "Resolve `target` (manifest alist, directory, or package name/symbol) into `(cons label sysdeps-list)`."
  (cond
    ;; Direct manifest alist: ((name . "foo") (system-deps . (...)))
    ((and (list? target) (not (null? target)) (pair? (car target)))
     (cons (%pkg-alist-ref target 'name "<package>")
           (or (%pkg-alist-ref target 'system-deps #f) '())))
    ;; String or symbol: directory path or package name
    ((or (string? target) (symbol? target))
     (let ((s (if (symbol? target) (symbol->string target) target)))
       (if (directory? s)
           (let ((mf (%pkg-read-manifest s)))
             (cons (or (and mf (%pkg-alist-ref mf 'name #f)) (%pkg-basename s))
                   (or (and mf (%pkg-alist-ref mf 'system-deps #f)) '())))
           (let* ((reg     (%pkg-registry-find s))
                  (reg-sd  (and reg (%pkg-alist-ref reg 'system-deps #f)))
                  (pdir    (or (package-dir s)
                               (and reg (%pkg-alist-ref reg 'path #f)
                                    (%path-join (%pkg-repo-root) (%pkg-alist-ref reg 'path "")))))
                  (mf      (and pdir (directory? pdir) (%pkg-read-manifest pdir)))
                  (mf-sd   (and mf (%pkg-alist-ref mf 'system-deps #f))))
             (unless (or reg mf)
               (error (format "check-system-deps: unknown package or directory ~s" s)))
             (cons s (%pkg-merge-sysdeps reg-sd mf-sd))))))
    (else
     (error "check-system-deps: expected package name, directory, or manifest alist:" target))))

(define (%pkg-native-so-exists? repo so-rel)
  (and so-rel
       (let ((p (%path-join repo so-rel))
             (plat (try (os-platform) (catch _ 'linux))))
         (or (regular-file? p)
             (and (eq? plat 'macos) (%path-ends-with? p ".so")
                  (let ((base (substring p 0 (- (string-length p) 3))))
                    (or (regular-file? (string-append base ".dylib"))
                        (regular-file? (string-append base "_macos.so")))))))))

(define (check-system-deps target . opts)
  "Check external C/C++/system library prerequisites (`system-deps`) for `target`
(a package name, directory path, or `package.scm` manifest alist).
Options: `'quiet? #f`, `'manager #f` (e.g. `'apt`, `'brew`, `'dnf`, `'pacman`, `'vcpkg`, `'pip`).
Returns an alist with `'name`, `'present`, `'missing`, `'manager`, `'install-cmd`, `'install-cmds`, `'unmapped`, and `'ok?`."
  (let* ((cfg     (%pkg-parse-opts opts '((quiet? . #f) (manager . #f))))
         (quiet?  (dict-ref cfg 'quiet? #f))
         (pref    (dict-ref cfg 'manager #f))
         (res-tgt (%pkg-resolve-sysdeps-target target))
         (label   (car res-tgt))
         (all-sd  (filter %pkg-sysdep-applies? (cdr res-tgt)))
         (present '())
         (missing '()))
    (for-each
      (lambda (dep)
        (if (%pkg-sysdep-satisfied? dep)
            (set! present (cons dep present))
            (set! missing (cons dep missing))))
      all-sd)
    (set! present (reverse present))
    (set! missing (reverse missing))
    (let* ((plan     (%pkg-plan-sys-installs missing pref))
           (cmds     (%pkg-alist-ref plan 'install-cmds '()))
           (unmapped (%pkg-alist-ref plan 'unmapped '()))
           (primary  (if (pair? cmds) (cdar cmds) #f))
           (mgr      (if (pair? cmds) (caar cmds) (%pkg-detect-sys-manager pref)))
           (ok?      (null? missing)))
      (unless quiet?
        (if (null? all-sd)
            (println (format "[lipip] '~a' declares no external system dependencies." label))
            (begin
              (println (format "[lipip] System dependencies for '~a':" label))
              (for-each
                (lambda (d)
                  (println (format "  [ok]      ~a" (%pkg-alist-ref d 'name "<unnamed>"))))
                present)
              (for-each
                (lambda (d)
                  (println (format "  [missing] ~a" (%pkg-alist-ref d 'name "<unnamed>"))))
                missing)
              (unless ok?
                (when (pair? cmds)
                  (println "  Suggested install command(s):")
                  (for-each
                    (lambda (mc)
                      (println (format "    ~a" (%pkg-format-argv (cdr mc)))))
                    cmds))
                (for-each
                  (lambda (d)
                    (let ((note (%pkg-alist-ref d 'notes #f)))
                      (println (format "  Manual install needed for '~a'~a"
                                       (%pkg-alist-ref d 'name "<unnamed>")
                                       (if note (string-append ": " note) "")))))
                  unmapped)))))
      (list (cons 'name label)
            (cons 'present present)
            (cons 'missing missing)
            (cons 'manager mgr)
            (cons 'install-cmd primary)
            (cons 'install-cmds cmds)
            (cons 'unmapped unmapped)
            (cons 'ok? ok?)))))

(define (install-system-deps! target . opts)
  "Check and (with opt-in or confirmation) install missing external system dependencies for `target`
using the host package manager (`apt-get`, `brew`, `dnf`, `pacman`, `vcpkg`, or `pip`).
Options: `'yes? #f`, `'dry-run? #f`, `'manager #f`, `'quiet? #f`."
  (let* ((cfg      (%pkg-parse-opts opts '((yes? . #f) (dry-run? . #f) (manager . #f) (quiet? . #f))))
         (yes?     (or (dict-ref cfg 'yes? #f) *lipip-auto-install-sys-deps*))
         (dry-run? (dict-ref cfg 'dry-run? #f))
         (pref     (dict-ref cfg 'manager #f))
         (quiet?   (dict-ref cfg 'quiet? #f))
         (report   (check-system-deps target 'quiet? quiet? 'manager pref))
         (label    (%pkg-alist-ref report 'name "<package>"))
         (missing  (%pkg-alist-ref report 'missing '()))
         (cmds     (%pkg-alist-ref report 'install-cmds '()))
         (unmapped (%pkg-alist-ref report 'unmapped '())))
    (cond
      ((null? missing)
       (unless quiet?
         (println (format "[lipip] All system dependencies for '~a' are already satisfied." label)))
       #t)
      (dry-run?
       (map cdr cmds))
      ((null? cmds)
       (error (format "install-system-deps!: cannot auto-install missing system dependencies for '~a' (no supported package manager mapping found on this host)." label)))
      (else
       (let ((proceed?
              (if yes?
                  #t
                  (let ((ans (read-line (format "[lipip] Install missing system dependencies for '~a' now? [y/N] " label))))
                    (and (string? ans)
                         (let ((lo (%pkg-tolower (%pkg-trim ans))))
                           (or (string=? lo "y") (string=? lo "yes"))))))))
         (if (not proceed?)
             (begin
               (println "[lipip] Skipping system dependency installation. Install them manually with the command(s) above.")
               #f)
             (begin
               (for-each
                 (lambda (mc)
                   (let ((argv (cdr mc)))
                     (println (format "[lipip] Running: ~a" (%pkg-format-argv argv)))
                     (%pkg-exec-argv-checked! argv (format "install-system-deps! (~a)" label))))
                 cmds)
               (unless (null? unmapped)
                 (println (format "[lipip] Warning: some dependencies for '~a' require manual installation." label)))
               (let ((after (check-system-deps target 'quiet? #t 'manager pref)))
                 (%pkg-alist-ref after 'ok? #f)))))))))

(define (%pkg-normalize-sysdeps-mode v)
  (cond
    ((or (eq? v 'install) (eq? v #t)) 'install)
    ((or (eq? v 'skip) (eq? v #f))    'skip)
    (else                             'check)))

(define (%pkg-ensure-sysdeps! label target sys-deps-mode yes? required?)
  "Check or install `system-deps` for `target` according to `sys-deps-mode` (`'check`, `'install`, `'skip`)."
  (let ((mode (if (and (eq? sys-deps-mode 'check) *lipip-auto-install-sys-deps*)
                  'install
                  sys-deps-mode)))
    (unless (eq? mode 'skip)
      (let* ((rep     (check-system-deps target 'quiet? #t))
             (missing (%pkg-alist-ref rep 'missing '())))
        (unless (null? missing)
          (cond
            ((eq? mode 'install)
             (let ((ok? (install-system-deps! target 'yes? yes?)))
               (when (and required? (not ok?))
                 (error (format "install-package: missing required system dependencies for '~a'." label)))))
            (else
             (check-system-deps target 'quiet? #f)
             (println (format "  Tip: re-run with `./lipip install ~a --sys-deps` (or `(install-package ~s 'sys-deps 'install)`) to install automatically." label label))
             (when required?
               (error (format "install-package: missing required system dependencies for '~a' (pass --sys-deps to install automatically, or --no-sys-deps to bypass)." label))))))))))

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

(define (%pkg-list-files-recursive dir)
  ;; Return sorted list of regular files under `dir`, or `'()` if `dir` does not exist.
  (if (not (directory? dir))
      '()
      (let* ((r (try (exec-argv (list "find" dir "-type" "f")) (catch _ (list 1 ""))))
             (out (if (= (car r) 0) (cadr r) "")))
        (filter (lambda (x) (> (string-length x) 0))
                (%pkg-split-char out #\newline)))))

(define (%pkg-resolve-extra-paths base-dirs rel-list)
  ;; Resolve each relative path in `rel-list` against candidate `base-dirs`, returning existing paths.
  (let ((found '()))
    (for-each
      (lambda (rel)
        (let ((rel-s (if (symbol? rel) (symbol->string rel) rel)))
          (let loop ((bs base-dirs))
            (when (pair? bs)
              (let ((cand (%path-join (car bs) rel-s)))
                (if (or (regular-file? cand) (directory? cand))
                    (set! found (cons cand found))
                    (loop (cdr bs))))))))
      rel-list)
    (%dedup-strings (reverse found))))

(define (%pkg-copy-dir-contents! src-dir dst-dir)
  ;; Copy all regular files/entries from `src-dir` into `dst-dir` (merging safely).
  (when (directory? src-dir)
    (mkdir-p dst-dir)
    (let* ((r (exec-argv (list "ls" "-A" src-dir)))
           (items (if (= (car r) 0)
                      (filter (lambda (x) (> (string-length x) 0))
                              (%pkg-split-char (cadr r) #\newline))
                      '())))
      (for-each
        (lambda (item)
          (%pkg-exec-argv-checked!
            (list "cp" "-r" (%path-join src-dir item) (%path-join dst-dir item))
            "install-package (copy assets)"))
        items))))

(define (%pkg-install-extras! src-dir repo-root final-nm mf reg-entry dest-root)
  ;; Install package examples into `<pkg-root>/examples/<pkg>/`, shared assets into
  ;; `<pkg-root>/examples/assets/`, and docs into `<pkg-root>/docs/`.
  ;; Returns `(list installed-examples installed-docs ex-dst-dir)`.
  (let* ((pkg-root   (%pkg-root-for-dest dest-root))
         (ex-dst-dir (%path-join (%path-join pkg-root "examples") final-nm))
         (assets-dst (%path-join (%path-join pkg-root "examples") "assets"))
         (docs-dst   (%path-join pkg-root "docs"))
         (base-dirs  (%dedup-strings
                       (append (if (and repo-root (directory? repo-root)) (list repo-root) '())
                               (list src-dir))))
         ;; 1. Explicit examples / docs / assets from package.scm or registry entry
         (exp-ex     (append (or (and mf (%pkg-alist-ref mf 'examples #f)) '())
                             (or (and reg-entry (%pkg-alist-ref reg-entry 'examples #f)) '())))
         (exp-docs   (append (or (and mf (%pkg-alist-ref mf 'docs #f)) '())
                             (or (and reg-entry (%pkg-alist-ref reg-entry 'docs #f)) '())))
         (exp-assets (append (or (and mf (%pkg-alist-ref mf 'assets #f)) '())
                             (or (and reg-entry (%pkg-alist-ref reg-entry 'assets #f)) '())))
         ;; 2. Resolve explicit paths, or auto-discover from `<src-dir>/examples/` and `<repo-root>/examples/`
         (ex-sources
           (if (pair? exp-ex)
               (%pkg-resolve-extra-paths base-dirs exp-ex)
               (let ((pkg-ex (%path-join src-dir "examples")))
                 (cond
                   ((directory? pkg-ex)
                    (filter (lambda (f) (%path-ends-with? f ".scm"))
                            (%pkg-list-files-recursive pkg-ex)))
                   ((and repo-root (not (equal? repo-root src-dir))
                         (directory? (%path-join repo-root "examples")))
                    ;; Heuristic match for `#subdir` repos: `<repo>/examples/**/<pkg>*.scm`
                    (let ((pfx (string-append final-nm "_"))
                          (exact (string-append final-nm ".scm")))
                      (filter (lambda (f)
                                (let ((bn (%pkg-basename f)))
                                  (and (%path-ends-with? bn ".scm")
                                       (or (string=? bn exact)
                                           (%pkg-str-has-prefix? bn pfx)))))
                              (%pkg-list-files-recursive (%path-join repo-root "examples")))))
                   (else '())))))
         (doc-sources
           (if (pair? exp-docs)
               (%pkg-resolve-extra-paths base-dirs exp-docs)
               (let ((pkg-docs (%path-join src-dir "docs"))
                     (repo-doc (and repo-root (%path-join repo-root (string-append "docs/" final-nm ".md")))))
                 (cond
                   ((directory? pkg-docs)
                    (filter (lambda (f) (%path-ends-with? f ".md"))
                            (%pkg-list-files-recursive pkg-docs)))
                   ((and repo-doc (regular-file? repo-doc))
                    (list repo-doc))
                   (else '())))))
         (asset-sources
           (if (pair? exp-assets)
               (%pkg-resolve-extra-paths base-dirs exp-assets)
               (let ((repo-assets (and repo-root (%path-join repo-root "examples/assets"))))
                 (if (and repo-assets (directory? repo-assets)
                          (any (lambda (f)
                                 (try (%pkg-str-contains? (read-file f) "assets/") (catch _ #f)))
                               ex-sources))
                     (list repo-assets)
                     '()))))
         (installed-ex '())
         (installed-docs '()))
    ;; Copy examples into `<pkg-root>/examples/<pkg>/`
    (when (pair? ex-sources)
      (mkdir-p ex-dst-dir)
      (for-each
        (lambda (src-f)
          (cond
            ((regular-file? src-f)
             (let ((dst-f (%path-join ex-dst-dir (%pkg-basename src-f))))
               (%pkg-exec-argv-checked! (list "cp" src-f dst-f) "install-package (copy example)")
               (set! installed-ex (cons dst-f installed-ex))))
            ((directory? src-f)
             (%pkg-copy-dir-contents! src-f ex-dst-dir))))
        ex-sources))
    ;; Copy shared assets into `<pkg-root>/examples/assets/` (so `../assets/<name>` resolves directly!)
    (when (pair? asset-sources)
      (for-each
        (lambda (asrc)
          (cond
            ((directory? asrc) (%pkg-copy-dir-contents! asrc assets-dst))
            ((regular-file? asrc)
             (mkdir-p assets-dst)
             (%pkg-exec-argv-checked! (list "cp" asrc (%path-join assets-dst (%pkg-basename asrc)))
                                      "install-package (copy asset)"))))
        asset-sources))
    ;; Copy docs into `<pkg-root>/docs/`
    (when (pair? doc-sources)
      (mkdir-p docs-dst)
      (for-each
        (lambda (dsrc)
          (when (regular-file? dsrc)
            (let ((dst-d (%path-join docs-dst (%pkg-basename dsrc))))
              (%pkg-exec-argv-checked! (list "cp" dsrc dst-d) "install-package (copy doc)")
              (set! installed-docs (cons dst-d installed-docs)))))
        doc-sources))
    (list (reverse installed-ex) (reverse installed-docs)
          (if (pair? installed-ex) ex-dst-dir #f))))

(define (%pkg-finalize-dir! src-dir pkg-name source-str dest-root editable? upgrade? no-deps? visited sys-deps-mode yes? . extra)
  (let* ((repo-root (if (and (pair? extra) (car extra)) (car extra) src-dir))
         (reg-entry (if (and (pair? extra) (pair? (cdr extra))) (cadr extra) #f)))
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
                       (sub-nm  (%pkg-strip-ext (%pkg-basename sub-dir)))
                       (sub-reg (%pkg-registry-find sub-nm)))
                  (unless (directory? sub-dir)
                    (error (format "install-package: bundle subpackage '~a' not found in ~a" sub-str src-dir)))
                  (set! installed
                    (cons (%pkg-finalize-dir! sub-dir sub-nm
                                              (string-append source-str "#" sub-str)
                                              dest-root editable? upgrade? no-deps? visited sys-deps-mode yes?
                                              src-dir sub-reg)
                          installed))))
              bundle)
            (reverse installed))
          (let* ((final-nm (or (and mf (%pkg-alist-ref mf 'name #f)) pkg-name))
                 (eff-reg  (or reg-entry (%pkg-registry-find final-nm)))
                 (ver      (or (and mf (%pkg-alist-ref mf 'version #f)) "0.1.0"))
                 (desc     (or (and mf (%pkg-alist-ref mf 'description #f)) ""))
                 (entry    (or (and mf (%pkg-alist-ref mf 'entry #f)) "init.scm"))
                 (deps     (or (and mf (%pkg-alist-ref mf 'dependencies #f)) '()))
                 (sys-deps (and mf (%pkg-alist-ref mf 'system-deps #f)))
                 (build    (and mf (%pkg-alist-ref mf 'build #f)))
                 (has-build? (and build (or (and (string? build) (> (string-length build) 0))
                                            (and (list? build) (not (null? build))))))
                 (dst      (%path-join dest-root final-nm)))
            (when (or (directory? dst) (file-exists? dst))
              (if upgrade?
                  (remove-path! dst)
                  (begin
                    (println (format "[lipip] Package '~a' (~a) is already installed at ~a (pass 'upgrade? #t / -U to reinstall)."
                                     final-nm ver (%pkg-display-path dst)))
                    (set! dst #f))))
            (when dst
              (when (and sys-deps (not (null? sys-deps)))
                (%pkg-ensure-sysdeps! final-nm mf sys-deps-mode yes? has-build?))
              (if editable?
                  (let ((abs-src (canonical-path src-dir)))
                    (%pkg-exec-argv-checked! (list "ln" "-s" abs-src dst)
                                             "install-package (editable symlink)"))
                  (begin
                    (%pkg-exec-argv-checked! (list "cp" "-r" src-dir dst)
                                             "install-package (copy)")
                    (%pkg-write-default-manifest! dst final-nm source-str)))
              (when has-build?
                (println (format "[lipip] Running build step for '~a': ~a" final-nm build))
                (%pkg-run-build-step! dst build (format "install-package build (~a)" final-nm)))
              (let* ((extras     (%pkg-install-extras! src-dir repo-root final-nm mf eff-reg dest-root))
                     (inst-ex    (car extras))
                     (inst-docs  (cadr extras))
                     (ex-dir     (caddr extras)))
                (%pkg-db-put! (append
                                (list (cons 'name final-nm)
                                      (cons 'version ver)
                                      (cons 'description desc)
                                      (cons 'entry entry)
                                      (cons 'path dst)
                                      (cons 'source source-str)
                                      (cons 'editable editable?))
                                (if (pair? inst-ex)
                                    (list (cons 'examples inst-ex)
                                          (cons 'examples-dir ex-dir))
                                    '())
                                (if (pair? inst-docs)
                                    (list (cons 'docs inst-docs))
                                    '())))
                (println (format "[lipip] Installed '~a' (~a) -> ~a~a"
                                 final-nm ver (%pkg-display-path dst) (if editable? " [editable]" "")))
                (when (pair? inst-ex)
                  (println (format "[lipip] Examples (~a):" (%pkg-display-path ex-dir)))
                  (for-each (lambda (f)
                              (println (format "  ./litorch ~a" (%pkg-display-path f))))
                            inst-ex))
                (when (pair? inst-docs)
                  (println "[lipip] Docs:")
                  (for-each (lambda (d)
                              (println (format "  ~a" (%pkg-display-path d))))
                            inst-docs)))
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
                        (%pkg-install-impl dep-str dest-root #f #f #f (cons final-nm visited) sys-deps-mode yes?))))
                  deps)))
            final-nm)))))

(define (%pkg-select-subdir root-dir subdir source-desc)
  (if (and subdir (> (string-length subdir) 0))
      (let ((sub (%path-join root-dir subdir)))
        (unless (directory? sub)
          (error (format "install-package: subdirectory '~a' not found in ~a" subdir source-desc)))
        sub)
      root-dir))

(define (%pkg-install-impl spec dest-root upgrade? editable? no-deps? visited sys-deps-mode yes? . extra)
  (let ((s (if (symbol? spec) (symbol->string spec) spec))
        (reg-hint (if (pair? extra) (car extra) #f)))
    (cond
      ;; 1. Local file, archive, or directory
      ((%pkg-is-local-path? s)
       (cond
         ((directory? s)
          (let ((nm (%pkg-strip-ext (%pkg-basename (canonical-path s)))))
            (%pkg-finalize-dir! s nm s dest-root editable? upgrade? no-deps? visited sys-deps-mode yes? s reg-hint)))
         ((%pkg-is-archive? s)
          (let* ((stage (%path-join (system-temp-dir) (format "lipip_stage_~a" (hash-string (format "~a_~a" s (time-ms))))))
                 (unpacked (%pkg-extract-archive! s stage))
                 (nm (%pkg-strip-ext (%pkg-basename s)))
                 (res (%pkg-finalize-dir! unpacked nm s dest-root #f upgrade? no-deps? visited sys-deps-mode yes? unpacked reg-hint)))
            (remove-path! stage)
            res))
         ((%path-ends-with? s ".scm")
          (let* ((nm (%pkg-strip-ext (%pkg-basename s)))
                 (stage (%path-join (system-temp-dir) (format "lipip_scm_~a" (hash-string (format "~a_~a" s (time-ms)))))))
            (mkdir-p stage)
            (%pkg-exec-argv-checked! (list "cp" s (%path-join stage "init.scm"))
                                     "install-package (copy .scm)")
            (%pkg-write-default-manifest! stage nm s)
            (let ((res (%pkg-finalize-dir! stage nm s dest-root #f upgrade? no-deps? visited sys-deps-mode yes? stage reg-hint)))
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
                         (%pkg-finalize-dir! target nm s dest-root #f upgrade? no-deps? visited sys-deps-mode yes? unpacked reg-hint))))
                    ;; Single remote `.scm` file
                    ((%path-ends-with? norm-url ".scm")
                     (let* ((nm (%pkg-strip-ext (%pkg-basename norm-url)))
                            (pkg-s (%path-join stage "pkg")))
                       (mkdir-p pkg-s)
                       (println (format "[lipip] Downloading ~a ..." norm-url))
                       (%pkg-exec-argv-checked! (list "curl" "-fSL" "--retry" "3" norm-url "-o" (%path-join pkg-s "init.scm"))
                                                "install-package (curl)")
                       (%pkg-write-default-manifest! pkg-s nm s)
                       (%pkg-finalize-dir! pkg-s nm s dest-root #f upgrade? no-deps? visited sys-deps-mode yes? pkg-s reg-hint)))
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
                         (%pkg-finalize-dir! target nm s dest-root #f upgrade? no-deps? visited sys-deps-mode yes? repo reg-hint)))))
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
                     (mk-tgt (%pkg-alist-ref reg 'make-target #f))
                     (repo   (%pkg-repo-root))
                     (has-so? (%pkg-native-so-exists? repo so-rel))
                     (needs-build? (and (or setup mk-tgt)
                                        (or (and so-rel (not has-so?)) upgrade?))))
                (if needs-build?
                    (begin
                      ;; When no self-contained setup-script exists, missing system-deps are required before `make`
                      (%pkg-ensure-sysdeps! s reg sys-deps-mode yes? (not setup))
                      (if setup
                          (begin
                            (println (format "[lipip] ~a native backend for built-in package '~a' via ~a ..."
                                             (if upgrade? "Rebuilding" "Installing") s setup))
                            (%pkg-run-build-step! repo (list "bash" setup) (format "install-package (~a)" s)))
                          (begin
                            (println (format "[lipip] Building native backend for built-in package '~a' via `make ~a` ..." s mk-tgt))
                            (%pkg-run-build-step! repo (list "make" mk-tgt) (format "install-package (~a)" s))))
                      (println (format "[lipip] Built-in package '~a' (~a) is ready!" s ver)))
                    (println (format "[lipip] Built-in package '~a' (~a) is already installed and ready: (import ~s as '~a)"
                                     s ver s (%pkg-alist-ref reg 'alias s))))
                s))
             ((eq? kind 'local)
              (let* ((repo   (%pkg-repo-root))
                     (so-rel (%pkg-alist-ref reg 'native-so #f))
                     (setup  (%pkg-alist-ref reg 'setup-script #f))
                     (mk-tgt (%pkg-alist-ref reg 'make-target #f))
                     (has-so? (%pkg-native-so-exists? repo so-rel))
                     (src    (%path-join repo (%pkg-alist-ref reg 'path "")))
                     (needs-build? (and (or setup mk-tgt)
                                        (or (and so-rel (not has-so?)) upgrade?))))
                (when needs-build?
                  (%pkg-ensure-sysdeps! s s sys-deps-mode yes? (not setup))
                  (if setup
                      (begin
                        (println (format "[lipip] Running native setup for package '~a' via ~a ..." s setup))
                        (%pkg-run-build-step! repo (list "bash" setup) (format "install-package (~a)" s)))
                      (begin
                        (println (format "[lipip] Building native backend for package '~a' via `make ~a` ..." s mk-tgt))
                        (%pkg-run-build-step! repo (list "make" mk-tgt) (format "install-package (~a)" s)))))
                (%pkg-install-impl src dest-root upgrade? editable? no-deps? visited
                                   (if needs-build? 'skip sys-deps-mode) yes?)))
             ((or (eq? kind 'git) (eq? kind 'url))
              (let* ((base-url (%pkg-alist-ref reg 'url ""))
                     (ref      (%pkg-alist-ref reg 'ref #f))
                     (subdir   (%pkg-alist-ref reg 'subdir #f))
                     (reg-sd   (%pkg-alist-ref reg 'system-deps #f))
                     (has-nat? (and (%pkg-alist-ref reg 'native-so #f) #t))
                     (spec-url (string-append
                                 base-url
                                 (if (and ref (> (string-length ref) 0)) (string-append "@" ref) "")
                                 (if (and subdir (> (string-length subdir) 0)) (string-append "#" subdir) ""))))
                (when (and reg-sd (not (null? reg-sd)))
                  (%pkg-ensure-sysdeps! s reg sys-deps-mode yes? has-nat?))
                (%pkg-install-impl spec-url dest-root upgrade? #f no-deps? visited
                                   (if (and reg-sd (not (null? reg-sd))) 'skip sys-deps-mode) yes? reg)))
             (else
              (error "install-package: unsupported registry kind:" kind)))))))))

(define (install-package spec . opts)
  "Download and install a LiTorch package into `*package-dir*` (default `<litorch-root>/local/packages`,
with examples in `local/examples/<pkg>/` and docs in `local/docs/`).
`spec` may be:
  - A package name in the registry (e.g. `\"nnlib\"`, `\"gui\"`, `\"cgal\"`, `\"llm\"`, `\"vecmath\"`)
  - A GitHub shorthand (`\"gh:user/repo\"`, `\"gh:user/repo@v1.0\"`, or `\"gh:user/repo@v1.0#packages/subpkg\"`)
  - A Git URL (`\"https://github.com/user/repo.git\"`, `\"file:///path/to/repo#subdir\"`)
  - A remote or local `.tar.gz`/`.zip` archive or `.scm` file
  - A local package directory (`\"./my-pkg\"`)
Options: `'upgrade? #f`, `'editable? #f`, `'dest *package-dir*`, `'no-deps? #f`,
`'sys-deps 'check` (`'check`, `'install`, or `'skip`), `'yes? #f`."
  (let* ((cfg       (%pkg-parse-opts opts (list (cons 'upgrade? #f)
                                                (cons 'editable? #f)
                                                (cons 'dest *package-dir*)
                                                (cons 'no-deps? #f)
                                                (cons 'sys-deps 'check)
                                                (cons 'yes? #f))))
         (dest      (dict-ref cfg 'dest *package-dir*))
         (upgrade?  (dict-ref cfg 'upgrade? #f))
         (editable? (dict-ref cfg 'editable? #f))
         (no-deps?  (dict-ref cfg 'no-deps? #f))
         (sys-mode  (%pkg-normalize-sysdeps-mode (dict-ref cfg 'sys-deps 'check)))
         (yes?      (dict-ref cfg 'yes? #f)))
    (%pkg-install-impl spec dest upgrade? editable? no-deps? '() sys-mode yes?)))

(define (uninstall-package name)
  "Remove a locally-installed package (and its installed examples/unshared docs) from `*package-root*`."
  (let* ((s      (if (symbol? name) (symbol->string name) name))
         (rec    (%pkg-db-find s))
         (dst    (if rec (%pkg-alist-ref rec 'path (%path-join *package-dir* s))
                         (%path-join *package-dir* s)))
         (ex-dir (or (and rec (%pkg-alist-ref rec 'examples-dir #f))
                     (%path-join (%path-join (%pkg-root-for-dest *package-dir*) "examples") s)))
         (docs   (or (and rec (%pkg-alist-ref rec 'docs #f)) '())))
    (cond
      ((or rec (directory? dst) (file-exists? dst))
       (when (or (directory? dst) (file-exists? dst))
         (remove-path! dst))
       (when (and ex-dir (directory? ex-dir))
         (remove-path! ex-dir))
       (%pkg-db-remove! s)
       ;; Remove installed doc files only if no other installed package still references them
       (let ((remaining (%pkg-db-read)))
         (for-each
           (lambda (doc-f)
             (let ((shared? (any (lambda (e)
                                   (and (member doc-f (or (%pkg-alist-ref e 'docs #f) '())) #t))
                                 remaining)))
               (when (and (not shared?) (regular-file? doc-f))
                 (remove-path! doc-f))))
           docs))
       (println (format "[lipip] Uninstalled '~a' (removed ~a)." s (%pkg-display-path dst)))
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
      (println (format "Locally-installed packages (~a):" (%pkg-display-path *package-dir*)))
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
                             (if (%pkg-native-so-exists? (%pkg-repo-root) so-rel)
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
                             (if (%pkg-native-so-exists? (%pkg-repo-root) so-rel)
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
  "Display detailed metadata, native build status, and system dependencies for `name`."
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
        (println (format "Location:    ~a" (%pkg-display-path (%pkg-alist-ref info 'path "")))))
      (let* ((inst-ex   (and rec (%pkg-alist-ref rec 'examples #f)))
             (reg-ex    (and reg (%pkg-alist-ref reg 'examples #f)))
             (inst-docs (and rec (%pkg-alist-ref rec 'docs #f)))
             (reg-docs  (and reg (%pkg-alist-ref reg 'docs #f))))
        (cond
          ((pair? inst-ex)
           (println "Examples:")
           (for-each (lambda (f) (println (format "  ./litorch ~a" (%pkg-display-path f)))) inst-ex))
          ((pair? reg-ex)
           (println "Examples (installed on `./lipip install`):")
           (for-each (lambda (f) (println (format "  ~a" f))) reg-ex)))
        (cond
          ((pair? inst-docs)
           (println "Docs:")
           (for-each (lambda (d) (println (format "  ~a" (%pkg-display-path d)))) inst-docs))
          ((pair? reg-docs)
           (println "Docs (installed on `./lipip install`):")
           (for-each (lambda (d) (println (format "  ~a" d))) reg-docs))))
      (let* ((so-rel (or (%pkg-alist-ref info 'native-so #f)
                         (and reg (%pkg-alist-ref reg 'native-so #f))))
             (setup  (or (%pkg-alist-ref info 'setup-script #f)
                         (and reg (%pkg-alist-ref reg 'setup-script #f))))
             (mk-tgt (or (%pkg-alist-ref info 'make-target #f)
                         (and reg (%pkg-alist-ref reg 'make-target #f)))))
        (when so-rel
          (println (format "Native lib:  ~a (~a)"
                           so-rel
                           (if (%pkg-native-so-exists? (%pkg-repo-root) so-rel) "ready" "not built"))))
        (when setup
          (println (format "Setup:       ~a" setup)))
        (when mk-tgt
          (println (format "Make target: make ~a" mk-tgt)))))
    (when res
      (println (format "Entry file:  ~a" res)))
    (let* ((rep (try (check-system-deps s 'quiet? #t) (catch _ #f)))
           (pres (if rep (%pkg-alist-ref rep 'present '()) '()))
           (miss (if rep (%pkg-alist-ref rep 'missing '()) '())))
      (when (or (pair? pres) (pair? miss))
        (println "System deps:")
        (for-each (lambda (d) (println (format "  [ok]      ~a" (%pkg-alist-ref d 'name "")))) pres)
        (for-each (lambda (d) (println (format "  [missing] ~a" (%pkg-alist-ref d 'name "")))) miss)
        (when (and rep (pair? miss) (%pkg-alist-ref rep 'install-cmd #f))
          (println (format "  Install:  ~a" (%pkg-format-argv (%pkg-alist-ref rep 'install-cmd #f)))))))
    (or info res)))

(define (package-examples . opts)
  "List runnable example scripts installed in `*package-root*/examples/` (optionally filtered by package name).
Usage:
  (package-examples)          ; list all locally-installed package examples
  (package-examples \"llm\")    ; list examples for a specific package"
  (let* ((pkg-name (if (and (pair? opts)
                            (not (and (symbol? (car opts)) (eq? (car opts) 'quiet?))))
                       (let ((x (car opts))) (if (symbol? x) (symbol->string x) x))
                       #f))
         (rest-opts (if pkg-name (cdr opts) opts))
         (cfg       (%pkg-parse-opts rest-opts '((quiet? . #f))))
         (quiet?    (dict-ref cfg 'quiet? #f))
         (entries   (%pkg-db-read))
         (filtered  (if pkg-name
                        (filter (lambda (e) (equal? (%pkg-alist-ref e 'name "") pkg-name)) entries)
                        entries))
         (results   '()))
    (for-each
      (lambda (e)
        (let ((nm  (%pkg-alist-ref e 'name ""))
              (exs (or (%pkg-alist-ref e 'examples #f) '())))
          (when (pair? exs)
            (set! results (cons (cons nm exs) results)))))
      filtered)
    (set! results (reverse results))
    (unless quiet?
      (if (null? results)
          (if pkg-name
              (let ((reg (%pkg-registry-find pkg-name)))
                (cond
                  ((and reg (memq (%pkg-alist-ref reg 'kind 'builtin) '(builtin local)))
                   (println (format "Package '~a' is a core package — see core demos in examples/ (examples/README.md)." pkg-name)))
                  ((and reg (pair? (%pkg-alist-ref reg 'examples #f)))
                   (println (format "Package '~a' is not installed locally yet. Install with:\n  ./lipip install ~a" pkg-name pkg-name)))
                  (else
                   (println (format "No locally-installed examples found for '~a' under ~a."
                                    pkg-name (%pkg-display-path (%path-join *package-root* "examples")))))))
              (println (format "No locally-installed package examples yet under ~a.\nCore demos are in examples/ (see examples/README.md); install sibling packages with `./lipip install <pkg>`."
                               (%pkg-display-path (%path-join *package-root* "examples")))))
          (begin
            (println (format "Locally-installed package examples (~a):"
                             (%pkg-display-path (%path-join *package-root* "examples"))))
            (for-each
              (lambda (pair)
                (println (format "\n  [~a]" (car pair)))
                (for-each (lambda (f)
                            (println (format "    ./litorch ~a" (%pkg-display-path f))))
                          (cdr pair)))
              results))))
    results))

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
