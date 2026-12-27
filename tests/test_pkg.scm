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
;; Verify default install root points to `<repo>/local` when running from the repository checkout
(assert-true (%path-ends-with? *package-root* "/local")
             "default *package-root* uses local/ directory in repo checkout")
(assert-true (%path-ends-with? *package-dir* "/local/packages")
             "default *package-dir* uses local/packages")

;; Use an isolated temporary package home so tests never modify repo's local/ or user's ~/.litorch!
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

;; 5g. Multi-package Git repository (`#subdir`, bundle manifest `(packages . (...))`,
;;     remote registry `subdir`/`ref`, `list-packages` `'remote`, and out-of-tree C++ native build!)
(define mono-repo (%path-join (system-temp-dir) "litorch_pkg_test_monorepo"))
(remove-path! mono-repo)
(mkdir-p (%path-join mono-repo "packages/alpha"))
(mkdir-p (%path-join mono-repo "packages/beta"))
(mkdir-p (%path-join mono-repo "packages/natpkg"))
(mkdir-p (%path-join mono-repo "examples/demos"))
(mkdir-p (%path-join mono-repo "examples/assets"))
(mkdir-p (%path-join mono-repo "docs"))

(write-file (%path-join mono-repo "examples/demos/alpha_demo.scm")
  "(import \"alpha\" as 'al)\n;; references assets/icon.txt\n(println \"alpha demo:\" (al.alpha-val))\n")
(write-file (%path-join mono-repo "examples/demos/beta_demo.scm")
  "(import \"beta\" as 'bt)\n(println \"beta demo:\" (bt.beta-val))\n")
(write-file (%path-join mono-repo "examples/assets/icon.txt") "sprite-data\n")
(write-file (%path-join mono-repo "docs/alpha.md") "# Alpha Docs\n")
(write-file (%path-join mono-repo "docs/shared.md") "# Shared Docs\n")

(write-file (%path-join mono-repo "package.scm")
  "((name . \"test-bundle\")\n (version . \"0.1.0\")\n (description . \"Multi-package bundle\")\n (packages . (\"packages/alpha\" \"packages/beta\")))\n")
(write-file (%path-join mono-repo "packages/alpha/package.scm")
  "((name . \"alpha\")\n (version . \"0.1.0\")\n (description . \"Alpha subpackage\")\n (entry . \"init.scm\"))\n")
(write-file (%path-join mono-repo "packages/alpha/init.scm")
  "(define (alpha-val) 17)\n(export alpha-val)\n")
(write-file (%path-join mono-repo "packages/beta/package.scm")
  "((name . \"beta\")\n (version . \"0.1.0\")\n (description . \"Beta subpackage depending on alpha\")\n (entry . \"init.scm\")\n (dependencies . (\"alpha\")))\n")
(write-file (%path-join mono-repo "packages/beta/init.scm")
  "(import \"alpha\" as 'al)\n(define (beta-val) (+ (al.alpha-val) 25))\n(export beta-val)\n")

;; Out-of-tree native C++ extension built via LITORCH_* build env vars and loaded via (package-dir "natpkg")
(define nat-ext (if (eq? (try (os-platform) (catch _ 'linux)) 'macos) ".dylib" ".so"))
(define nat-link-flag (if (eq? (try (os-platform) (catch _ 'linux)) 'macos) "-dynamiclib -undefined dynamic_lookup" "-shared"))
(write-file (%path-join mono-repo "packages/natpkg/package.scm")
  (format
    "((name . \"natpkg\")\n (version . \"0.1.0\")\n (description . \"Out-of-tree C++ native extension test\")\n (entry . \"init.scm\")\n (build . \"test -n \\\"$LITORCH_ROOT\\\" && test -d \\\"$LITORCH_INCLUDE_DIR\\\" && test -d \\\"$LITORCH_SRC_DIR\\\" && test -n \\\"$LITORCH_CXX_STD\\\" && mkdir -p build && c++ -std=$LITORCH_CXX_STD -O2 -fPIC ~a -I\\\"$LITORCH_INCLUDE_DIR\\\" -I\\\"$LITORCH_SRC_DIR\\\" natpkg.cpp -o build/libnatpkg~a\"))\n"
    nat-link-flag nat-ext))
(write-file (%path-join mono-repo "packages/natpkg/natpkg.cpp")
  "#include \"litorch_ffi_core.hpp\"\nLITORCH_INIT_FN {\n    litorch::ffi::register_fn(env, \"nat-mul-add\", [](int64_t a, int64_t b, int64_t c) -> int64_t {\n        return a * b + c;\n    });\n}\n")
(write-file (%path-join mono-repo "packages/natpkg/init.scm")
  (format
    "(define %natpkg-so (%path-join (package-dir \"natpkg\") \"build/libnatpkg~a\"))\n(ffi-load-extension %natpkg-so)\n(export nat-mul-add)\n"
    nat-ext))

(exec-argv (list "git" "init" "-q") (let ((d (make-dict))) (dict-set! d 'cwd mono-repo) d))
(exec-argv (list "git" "config" "user.email" "test@litorch") (let ((d (make-dict))) (dict-set! d 'cwd mono-repo) d))
(exec-argv (list "git" "config" "user.name" "test") (let ((d (make-dict))) (dict-set! d 'cwd mono-repo) d))
(exec-argv (list "git" "add" ".") (let ((d (make-dict))) (dict-set! d 'cwd mono-repo) d))
(exec-argv (list "git" "commit" "-q" "-m" "init") (let ((d (make-dict))) (dict-set! d 'cwd mono-repo) d))

;; Install single subpackage via `#subdir` (auto-discovers examples/demos/alpha_demo.scm, assets/, and docs/alpha.md!)
(assert-true (equal? (install-package (string-append "file://" mono-repo "#packages/alpha")) "alpha")
             "install-package with #subdir installs alpha")
(assert-true (directory? (%path-join *package-dir* "alpha")) "alpha installed from #subdir")
(assert-true (regular-file? (%path-join tmp-root "examples/alpha/alpha_demo.scm"))
             "install-package copies matching sibling example into <root>/examples/alpha/")
(assert-true (regular-file? (%path-join tmp-root "examples/assets/icon.txt"))
             "install-package copies shared examples/assets/ when example references assets/")
(assert-true (regular-file? (%path-join tmp-root "docs/alpha.md"))
             "install-package copies matching sibling doc into <root>/docs/")
(let ((exs (package-examples "alpha" 'quiet? #t)))
  (assert-true (and (= (length exs) 1)
                    (equal? (caar exs) "alpha")
                    (= (length (cdar exs)) 1))
               "(package-examples \"alpha\") reports installed demo script"))
(assert-true (equal? (canonical-path (package-dir "alpha"))
                     (canonical-path (%path-join *package-dir* "alpha")))
             "(package-dir \"alpha\") resolves installed package directory")

;; Install via remote registry entry with `subdir`, explicit `examples`, and `docs`
(define saved-registries *package-registries*)
(define custom-reg-file (%path-join (system-temp-dir) "litorch_pkg_test_registry.scm"))
(write-file custom-reg-file
  (format "(((name . \"beta\")\n  (kind . git)\n  (url . ~s)\n  (subdir . \"packages/beta\")\n  (examples . (\"examples/demos/beta_demo.scm\"))\n  (docs . (\"docs/shared.md\"))\n  (version . \"0.1.0\")\n  (description . \"Remote git registry test package\")))\n"
          (string-append "file://" mono-repo)))
(try
  (begin
    (set! *package-registries* (cons custom-reg-file *package-registries*))
    (let* ((lp-rem (list-packages 'quiet? #t))
           (rems   (cdr (assq 'remote lp-rem))))
      (assert-true (and (assoc "beta" (map (lambda (e) (cons (cdr (assq 'name e)) e)) rems)) #t)
                   "list-packages reports remote git registry entries under 'remote"))
    (assert-true (equal? (install-package "beta") "beta")
                 "install-package installs remote registry entry with subdir")
    (assert-true (regular-file? (%path-join tmp-root "examples/beta/beta_demo.scm"))
                 "registry explicit examples installed into <root>/examples/beta/")
    (assert-true (regular-file? (%path-join tmp-root "docs/shared.md"))
                 "registry explicit docs installed into <root>/docs/")
    (import "beta" as 'bt)
    (assert-true (= (bt.beta-val) 42) "remote subdir package beta imports alpha and computes 42")

    ;; Bundle install via root `package.scm` `(packages . ("packages/alpha" "packages/beta"))`
    (let ((bundle-res (install-package (string-append "file://" mono-repo) 'upgrade? #t)))
      (assert-true (equal? bundle-res '("alpha" "beta"))
                   "bundle repository installs all declared subpackages"))

    ;; Out-of-tree C++ native extension build & load via `#subdir`
    (assert-true (equal? (install-package (string-append "file://" mono-repo "#packages/natpkg")) "natpkg")
                 "out-of-tree native C++ package builds and installs via #subdir")
    (import "natpkg" as 'np)
    (assert-true (= (np.nat-mul-add 6 7 3) 45)
                 "out-of-tree C++ native extension executes compiled C++ function"))
  (catch err
    (set! *package-registries* saved-registries)
    (remove-path! custom-reg-file)
    (remove-path! mono-repo)
    (error err)))
(set! *package-registries* saved-registries)
(remove-path! custom-reg-file)

;; 5h. System Dependencies (`check-system-deps`, `install-system-deps!`, `'sys-deps` gating, and `lipip sysdeps`)
(let* ((test-mf
         '((name . "sysdep_demo")
           (version . "0.1.0")
           (system-deps . (
             ((name . "POSIX sh")
              (cmd . "sh"))
             ((name . "Windows-only dep")
              (os . (windows))
              (cmd . "nonexistent_win_tool_xyz"))
             ((name . "Fake Native Lib")
              (pkg-config . "litorch_nonexistent_pkg_xyz")
              (header . "litorch_nonexistent_xyz/missing.h")
              (apt . ("liblitorch-fake-dev"))
              (brew . ("litorch-fake"))
              (dnf . ("litorch-fake-devel"))
              (pacman . ("litorch-fake"))
              (vcpkg . ("litorch-fake")))))))
       (rep-apt   (check-system-deps test-mf 'quiet? #t 'manager 'apt))
       (rep-brew  (check-system-deps test-mf 'quiet? #t 'manager 'brew))
       (rep-vcpkg (check-system-deps test-mf 'quiet? #t 'manager 'vcpkg)))
  (assert-true (not (cdr (assq 'ok? rep-apt))) "check-system-deps reports ok?=#f when a dep is missing")
  (assert-true (= (length (cdr (assq 'present rep-apt))) 1) "present dep (sh) detected")
  (assert-true (= (length (cdr (assq 'missing rep-apt))) 1) "only missing dep reported (non-matching OS filtered)")
  (assert-true (and (member "liblitorch-fake-dev" (cdr (assq 'install-cmd rep-apt))) #t)
               "apt install-cmd includes liblitorch-fake-dev")
  (assert-true (equal? (cdr (assq 'install-cmd rep-brew)) '("brew" "install" "litorch-fake"))
               "brew install-cmd formats brew install argv cleanly")
  (assert-true (equal? (cdr (assq 'install-cmd rep-vcpkg)) '("vcpkg" "install" "litorch-fake"))
               "vcpkg install-cmd formats vcpkg install argv cleanly")
  (assert-true (equal? (install-system-deps! test-mf 'dry-run? #t 'manager 'brew 'quiet? #t)
                       '(("brew" "install" "litorch-fake")))
               "install-system-deps! 'dry-run? #t returns planned argv without executing"))

;; Local package with missing system-deps + build hook fails BEFORE running build, and succeeds with 'sys-deps 'skip
(define sysdep-pkg (%path-join (system-temp-dir) "litorch_pkg_test_sysdep_pkg"))
(remove-path! sysdep-pkg)
(mkdir-p sysdep-pkg)
(define sysdep-sentinel (%path-join sysdep-pkg "build_ran.txt"))
(write-file (%path-join sysdep-pkg "package.scm")
  (format
    "((name . \"sysdep_pkg\")\n (version . \"0.1.0\")\n (entry . \"init.scm\")\n (build . \"touch ~a\")\n (system-deps . (((name . \"Missing Fake Lib\") (header . \"litorch_nonexistent_xyz/missing.h\") (apt . (\"libfake-dev\")) (brew . (\"fake\"))))))\n"
    sysdep-sentinel))
(write-file (%path-join sysdep-pkg "init.scm") "(define (sd-ok) 99)\n(export sd-ok)\n")
(assert-true (try (begin (install-package sysdep-pkg) #f) (catch _ #t))
             "install-package refuses to run build when required system-deps are missing")
(assert-true (not (file-exists? sysdep-sentinel))
             "build hook did NOT execute when system-deps check failed")
(assert-true (equal? (install-package sysdep-pkg 'sys-deps 'skip) "sysdep_pkg")
             "install-package with 'sys-deps 'skip bypasses system-deps gate")
(assert-true (regular-file? sysdep-sentinel) "build hook ran when 'sys-deps 'skip was passed")
(uninstall-package "sysdep_pkg")
(remove-path! sysdep-pkg)

;; Verify registry system-deps integration & `./lipip sysdeps` CLI
(assert-true (cdr (assq 'ok? (check-system-deps "os" 'quiet? #t))) "os package has no missing system-deps")
(let ((gui-rep  (check-system-deps "gui" 'quiet? #t))
      (cgal-rep (check-system-deps "cgal" 'quiet? #t))
      (ov-reg   (%pkg-registry-find "openvino")))
  (assert-true (equal? (cdr (assq 'name gui-rep)) "gui") "check-system-deps resolves registry package gui")
  (assert-true (equal? (cdr (assq 'name cgal-rep)) "cgal") "check-system-deps resolves registry package cgal")
  (assert-true (equal? (cdr (assq 'native-so ov-reg)) "build/liblitorch_ov.so")
               "openvino registry entry uses accurate build/liblitorch_ov.so path"))
(let ((cli-res (exec-argv (list "./lipip" "sysdeps" "gui" "--dry-run"))))
  (assert-true (= (car cli-res) 0) "./lipip sysdeps gui --dry-run exits 0"))

;; 5i. Test `list-packages`, core bundled packages, remote sibling-repo registry & `uninstall-package`
(define lp (list-packages 'quiet? #t))
(assert-true (>= (length (cdr (assq 'installed lp))) 6) "list-packages tracks installed packages")
(assert-true (>= (length (cdr (assq 'bundled lp))) 18) "list-packages lists 18 core bundled packages")
(assert-true (>= (length (cdr (assq 'remote lp))) 27) "list-packages lists sibling-repository remote packages")
(assert-true (string? (resolve-package-path "gui")) "resolves core package gui")
(assert-true (string? (resolve-package-path "plot")) "resolves core package plot")
(assert-true (string? (resolve-package-path "ide")) "resolves core package ide")
(assert-true (string? (resolve-package-path "remote_session")) "resolves core package remote_session")
(assert-true (string? (resolve-package-path "sym")) "resolves core package sym")
(assert-true (string? (resolve-package-path "dl_opt")) "resolves core package dl_opt")
(assert-true (string? (resolve-package-path "dwim")) "resolves core package dwim")
(assert-true (string? (resolve-package-path "os")) "resolves core package os")
(assert-true (string? (resolve-package-path "jepa")) "resolves core package jepa")
(assert-true (string? (resolve-package-path "translate")) "resolves core package translate")
(import "sym" as 'S)
(assert-true (equal? (S.sym-diff '(+ (* x x) (* 3 x)) 'x) '(+ (* 2 x) 3)) "namespaced import of migrated package sym works")
(uninstall-package "natpkg")
(uninstall-package "beta")
(assert-true (not (directory? (%path-join tmp-root "examples/beta")))
             "uninstall-package removes installed examples/beta/")
(assert-true (not (regular-file? (%path-join tmp-root "docs/shared.md")))
             "uninstall-package removes unshared installed doc docs/shared.md")
(uninstall-package "alpha")
(assert-true (not (directory? (%path-join tmp-root "examples/alpha")))
             "uninstall-package removes installed examples/alpha/")
(uninstall-package "geomkit")
(uninstall-package "vecmath")
(uninstall-package "greeter")
(uninstall-package "litorch_pkg_test_calc")
(remove-path! tmp-root)
(remove-path! dev-dir)
(remove-path! tar-file)
(remove-path! single-scm)
(remove-path! git-pkg)
(remove-path! mono-repo)

;; 6. Verify legacy global `(import "nnlib")` still works 100% backwards-compatibly!
(import "nnlib")
(assert-true (class? Linear) "legacy `(import \"nnlib\")` still exposes Linear globally")

;; 7. Verify `package-search-roots`, `LITORCH_PACKAGE_PATH`, and registry install hints
(assert-true (list? (package-search-roots)) "package-search-roots returns a list")
(assert-true (member "packages" (package-search-roots)) "package-search-roots includes bundled packages/")
(let ((err-msg ""))
  (try
    (libload "raylib")
    (catch e (set! err-msg (format "~a" e))))
  (assert-true (and (%pkg-str-contains? err-msg "./lipip install raylib")
                    (%pkg-str-contains? err-msg "litorch-sim"))
               "libload prints actionable lipip registry hint when external package is missing"))

;; Test LITORCH_PACKAGE_PATH resolution via subprocess
(let* ((env-pkg-dir (format "~a/litorch_env_pkg_test_~a" (system-temp-dir) (inexact->exact (floor (* 1000.0 (time-ms))))))
       (mod-dir     (%path-join env-pkg-dir "envdemo")))
  (mkdir-p mod-dir)
  (write-file (%path-join mod-dir "init.scm") "(define envdemo-val 12345)\n")
  (let* ((opts (make-dict))
         (env  (make-dict)))
    (dict-set! env "LITORCH_PACKAGE_PATH" env-pkg-dir)
    (dict-set! opts 'env env)
    (let ((res (exec-argv (list "./litorch" "-e" "(begin (import \"envdemo\") envdemo-val)") opts)))
      (remove-path! env-pkg-dir)
      (assert-true (and (= (car res) 0) (%pkg-str-contains? (cadr res) "12345"))
                   "LITORCH_PACKAGE_PATH resolves external package directories"))))

(println "PASS: test_pkg.scm")

