;; examples/system/os_shell_demo.scm — System, POSIX & Lisp Shell Showcase (`packages/os`)
;;
;; Run: `./litorch examples/system/os_shell_demo.scm`

(import "os")

(println "======================================================================")
(println "  LiTorch System, POSIX & Lisp Shell Showcase (`packages/os`)")
(println "======================================================================\n")

;; 1. Host & POSIX System Introspection
(let ((u (uname))
      (m (free-mem))
      (d (df ".")))
  (println "1. System Introspection:")
  (println (format "   OS       : ~a ~a (~a)" (dict-ref u 'sysname) (dict-ref u 'release) (dict-ref u 'machine)))
  (println (format "   Host/User: ~a@~a (pid=~a, uid=~a)" (whoami) (hostname) (posix-getpid) (posix-getuid)))
  (println (format "   CPUs     : ~a logical cores | Load avg: ~a" (nproc) (os-loadavg)))
  (println (format "   Memory   : ~a used / ~a total (~a available)"
                   (dict-ref m 'used-human) (dict-ref m 'total-human) (dict-ref m 'available-human)))
  (println (format "   Disk (.) : ~a used / ~a total (~a free)"
                   (dict-ref d 'used-human) (dict-ref d 'total-human) (dict-ref d 'available-human)))
  (println (format "   Time     : ~a\n" (iso-now))))

;; 2. Lisp Shell Commands + Composable `|>` Pipelines on this repo
(println "2. Composable Lisp Shell Commands (`find`, `grep`, `wc`, `|>`):")
(let* ((pkg-scms (find "packages/os" 'name "*.scm" 'type 'file))
       (total-lines (fold-left (lambda (acc f) (+ acc (dict-ref (wc f) 'lines))) 0 pkg-scms))
       (top-defs (|> (path-join "packages/os" "shell.scm")
                     (grep "^\\(define \\(" _)
                     (head 8))))
  (println (format "   packages/os has ~a Scheme modules totaling ~a lines (~a)"
                   (length pkg-scms) total-lines (du "packages/os" 'human? #t)))
  (println "   First 8 command definitions in packages/os/shell.scm:")
  (for-each (lambda (ln) (println (string-append "     " ln))) top-defs)
  (newline))

;; 3. Directory Tree, `Path` OOP Class, Diff & Archives inside a Scoped Temp Dir
(println "3. `Path` OOP Class, `tree`, `diff-lines` & `.tar.gz` Archive:")
(with-temp-dir tmp
  (let* ((root (Path tmp))
         (cfg-dir (root 'join "project" "config"))
         (v1 (cfg-dir 'join "app.toml"))
         (v2 (cfg-dir 'join "app_v2.toml")))
    (cfg-dir 'mkdir! #t)
    (v1 'write-text! "name = \"litorch\"\n[runtime]\nworkers = 4\ndebug = false\n")
    (v2 'write-text! "name = \"litorch\"\n[runtime]\nworkers = 8\ndebug = true\n")
    (println (tree (path-join tmp "project")))
    (println "\n   Line diff (`app.toml` vs `app_v2.toml`):")
    (for-each (lambda (e) (println (format "     ~a ~a" (car e) (cadr e))))
              (diff-lines v1 v2))
    (let* ((parsed (toml-read-file v2))
           (json-out (json-stringify parsed 'indent 2))
           (arc (tar-create (path-join tmp "project.tar.gz") "project" 'cwd tmp)))
      (println "\n   TOML -> JSON conversion:")
      (println json-out)
      (println (format "\n   Created archive: ~a (~a, sha256=~a...)"
                       (basename arc) (human-bytes (file-size arc))
                       (substring (sha256sum arc) 0 16))))))

;; 4. Real POSIX Kernel Pipeline (`sh-pipe`)
(println "\n4. Real POSIX Kernel Pipeline (`sh-pipe` via fork/pipe/execvp):")
(let ((res (sh-pipe ("printf" "scheme\nposix\npytorch\nscheme\ncpp17\nposix\nscheme\n")
                    ("sort")
                    ("uniq" "-c")
                    ("sort" "-rn"))))
  (for-each (lambda (ln) (println (string-append "   " ln))) (res 'lines)))

(println "\nDone!")
