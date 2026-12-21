;; tests/test_pkg.scm — Automated test suite for LiTorch Python-style Module & Package System

(define (assert-true cond msg)
  (unless cond
    (error (string-append "ASSERT FAILED: " msg))))

(unprotect! 'assert-near)
(define (assert-near a b tol msg)
  (unless (<= (abs (- a b)) tol)
    (error (format "ASSERT-NEAR FAILED (~a): got ~a, expected ~a (tol ~a)" msg a b tol))))

(println "=== Running test_pkg.scm ===")

;; 1. Exact Python-style `(import "nnlib" as 'nn)` (user's requested syntax!)
(import "nnlib" as 'nn)
(assert-true (module? nn) "nn is a first-class module object")
(assert-true (equal? (module-name nn) "nnlib") "module-name is nnlib")

;; Verify NO global namespace pollution: `Linear` and `Sequential` were NOT leaked globally!
(assert-true (try (begin Linear #f) (catch _ #t))
             "isolated module import does NOT leak Linear into global scope")
(assert-true (try (begin Sequential #f) (catch _ #t))
             "isolated module import does NOT leak Sequential into global scope")

;; Use BOTH unprefixed functional ops (`nn.linear`, `nn.relu`, `nn.mse-loss`)
;; AND OOP classes (`nn.Linear`, `nn.ReLU`, `nn.Sequential`) via `nn.<name>`!
(define x (tensor '((1.0 -2.0 3.0 0.5)) 'dtype 'float32))
(define w (tensor-eye 4 'dtype 'float32))
(define b (tensor '(0.5 0.5 0.5 0.5) 'dtype 'float32))
(define y-lin (nn.linear x w b))
(assert-true (equal? y-lin.shape '(1 4)) "(nn.linear x w b) works without nn- prefix")
(assert-near (((nn.relu (tensor '(-3.0 2.5) 'dtype 'float32)) 'sum) 'item) 2.5 1e-5
             "(nn.relu ...) works cleanly")
(assert-near ((nn.mse-loss (tensor '(1.0 2.0)) (tensor '(1.0 4.0))) 'item) 2.0 1e-5
             "(nn.mse-loss ...) works cleanly")

(define net (nn.Sequential (nn.Linear 4 8) (nn.ReLU) (nn.Linear 8 2)))
(define out (net x))
(assert-true (equal? out.shape '(1 2)) "(nn.Sequential (nn.Linear ...) (nn.ReLU) ...) works")

;; 2. Unquoted alias & symbol package name & module cache (`sys.modules` semantics)
(import "nnlib" as nn2)
(assert-true (eq? nn nn2) "importing same module twice returns identical cached module object")
(import nnlib as nn3)
(assert-true (eq? nn nn3) "symbol package name `(import nnlib as nn3)` works and hits cache")

;; 3. Selective & aliased `from-import`
(from-import "nnlib" (Linear as Dense) relu)
(define d-layer (Dense 4 3))
(assert-true (equal? ((d-layer x) 'shape) '(1 3)) "(from-import \"nnlib\" (Linear as Dense) relu) works")
(assert-near (((relu (tensor '(-1.0 4.0) 'dtype 'float32)) 'sum) 'item) 4.0 1e-5 "selective `relu` works")

;; 4. Module reflection (`module-dir`, `help`, `pretty-string`)
(define nn-attrs (module-dir nn))
(assert-true (and (member 'Linear nn-attrs) #t) "module-dir lists Linear")
(assert-true (and (member 'linear nn-attrs) #t) "module-dir lists unprefixed linear")
(assert-true (not (member '%nn-parse-opts nn-attrs)) "module-dir hides private % helpers")
(assert-true (string? (pretty-string nn)) "pretty-string formats module cleanly")

;; 5. Package Manager (`install-package`, `uninstall-package`, `list-packages`, `search-packages`, `create-package!`)
;; Use an isolated temporary package home so tests never modify user's ~/.litorch!
(define tmp-root "/tmp/litorch_pkg_test_home")
(shell-exec (format "rm -rf ~a" tmp-root))
(set! *package-root* tmp-root)
(set! *package-dir* (%path-join tmp-root "packages"))
(set! *package-db-file* (%path-join tmp-root "installed.scm"))

;; 5a. Registry search & built-in package check (`(install-package "nnlib")`)
(define hits (search-packages "vector" 'quiet? #t))
(assert-true (> (length hits) 0) "search-packages finds vector packages")
(assert-true (equal? (install-package "nnlib") "nnlib") "(install-package \"nnlib\") succeeds")

;; 5b. Install bundled registry package `vecmath` -> import cleanly as `vm`!
(assert-true (equal? (install-package "vecmath") "vecmath") "install-package vecmath succeeds")
(assert-true (directory? (%path-join *package-dir* "vecmath")) "vecmath installed into *package-dir*")

(import "vecmath" as 'vm)
(assert-true (equal? (vm.dot '(1 2 3) '(4 5 6)) 32) "vm.dot works")
(assert-true (equal? (vm.cross '(1 0 0) '(0 1 0)) '(0 0 1)) "vm.cross works")
(assert-near (vm.norm '(3 4 0)) 5.0 1e-6 "vm.norm works")
(assert-near vm.pi 3.14159265 1e-6 "vm.pi constant works")
(define p (vm.Vec3 3 4 0))
(assert-near (p.length) 5.0 1e-6 "vm.Vec3 class works")
(assert-true (not (member '%sq (module-dir vm))) "private %sq hidden by explicit (export ...)")

;; Live module variable mutation (`set! vm.scale`) + reload (`reload-module!`)
(set! vm.scale 10.0)
(assert-near (vm.scaled-norm '(3 4 0)) 50.0 1e-6 "set! vm.scale updates live module binding")
(reload-module! vm)
(assert-near vm.scale 1.0 1e-6 "reload-module! resets module from disk")

;; 5c. Scaffold a brand-new package with `create-package!`, install editable (`'editable? #t`), import & verify!
(define dev-dir "/tmp/litorch_pkg_test_dev")
(shell-exec (format "rm -rf ~a" dev-dir))
(mkdir-p dev-dir)
(create-package! "greeter" 'dir dev-dir 'description "Test greeting package")
(install-package (%path-join dev-dir "greeter") 'editable? #t)
(import "greeter" as 'gr)
(assert-true (equal? (gr.hello "Yann") "Hello, Yann from greeter!") "scaffolded editable package works")

;; 5d. Install from a `.tar.gz` archive!
(define tar-file "/tmp/litorch_pkg_test_greeter.tar.gz")
(shell-exec (format "tar -czf ~a -C ~a greeter" tar-file dev-dir))
(uninstall-package "greeter")
(assert-true (not (directory? (%path-join *package-dir* "greeter"))) "uninstall-package removed greeter")
(install-package tar-file)
(assert-true (directory? (%path-join *package-dir* "greeter")) "installed package from .tar.gz archive")

;; 5e. Install from a single `.scm` file!
(define single-scm "/tmp/litorch_pkg_test_calc.scm")
(write-file single-scm "(define (triple x) (* 3 x))\n(export triple)\n")
(install-package single-scm)
(import "litorch_pkg_test_calc" as 'calc)
(assert-true (= (calc.triple 14) 42) "installed single .scm file works as namespaced module")

;; 5f. Install from a local Git repository (`file://...`) with a dependency on `vecmath`!
(define git-pkg "/tmp/litorch_pkg_test_gitrepo")
(shell-exec (format "rm -rf ~a" git-pkg))
(mkdir-p git-pkg)
(write-file (%path-join git-pkg "package.scm")
  "((name . \"geomkit\")\n (version . \"0.2.0\")\n (description . \"Git test pkg depending on vecmath\")\n (entry . \"init.scm\")\n (dependencies . (\"vecmath\")))\n")
(write-file (%path-join git-pkg "init.scm")
  "(import \"vecmath\" as 'vm)\n(define (area-tri a b) (* 0.5 (vm.norm (vm.cross a b))))\n(export area-tri)\n")
(shell-exec (format "cd ~a && git init -q && git config user.email test@litorch && git config user.name test && git add . && git commit -q -m init" git-pkg))
(uninstall-package "vecmath")
(install-package (string-append "file://" git-pkg))
(assert-true (directory? (%path-join *package-dir* "geomkit")) "installed geomkit from Git repo")
(assert-true (directory? (%path-join *package-dir* "vecmath")) "automatically installed dependency vecmath")
(import "geomkit" as 'gk)
(assert-near (gk.area-tri '(2 0 0) '(0 3 0)) 3.0 1e-6 "Git package importing dependency works")

;; 5g. Test `list-packages`, migrated bundled packages & `uninstall-package`
(define lp (list-packages 'quiet? #t))
(assert-true (>= (length (cdr (assq 'installed lp))) 3) "list-packages tracks installed packages")
(assert-true (>= (length (cdr (assq 'bundled lp))) 25) "list-packages lists migrated bundled packages")
(assert-true (string? (resolve-package-path "gui")) "resolves migrated package gui")
(assert-true (string? (resolve-package-path "sym")) "resolves migrated package sym")
(assert-true (string? (resolve-package-path "modular")) "resolves migrated package modular")
(assert-true (string? (resolve-package-path "dl_opt")) "resolves migrated package dl_opt")
(assert-true (string? (resolve-package-path "dwim")) "resolves migrated package dwim")
(assert-true (string? (resolve-package-path "ide")) "resolves migrated package ide")
(import "sym" as 'S)
(assert-true (equal? (S.sym-diff '(+ (* x x) (* 3 x)) 'x) '(+ (* 2 x) 3)) "namespaced import of migrated package sym works")
(uninstall-package "geomkit")
(uninstall-package "vecmath")
(uninstall-package "greeter")
(uninstall-package "litorch_pkg_test_calc")
(shell-exec (format "rm -rf ~a ~a ~a ~a ~a" tmp-root dev-dir tar-file single-scm git-pkg))

;; 6. Verify legacy global `(import "nnlib")` still works 100% backwards-compatibly!
(import "nnlib")
(assert-true (class? Linear) "legacy `(import \"nnlib\")` still exposes Linear globally")

(println "PASS: test_pkg.scm")
