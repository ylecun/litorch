;; scripts/litorch2torch_cli.scm — CLI entrypoint for LiTorch -> PyTorch translator

(import "translate")

(define (usage)
  (println "Usage: litorch2torch <input.scm> [-o <output.py>]")
  (println "       litorch2torch -e \"<litorch expr>\""))

(let ((in-file #f) (out-file #f) (expr #f))
  (let loop ((xs *args*))
    (when (pair? xs)
      (cond
        ((or (string=? (car xs) "-h") (string=? (car xs) "--help"))
         (usage) (exit 0))
        ((and (string=? (car xs) "-o") (pair? (cdr xs)))
         (setq out-file (cadr xs)) (loop (cddr xs)))
        ((and (string=? (car xs) "-e") (pair? (cdr xs)))
         (setq expr (cadr xs)) (loop (cddr xs)))
        (else
         (setq in-file (car xs)) (loop (cdr xs))))))
  (let* ((src (cond (expr expr)
                    (in-file (read-file in-file))
                    (else (usage) (exit 1))))
         (py  (litorch->torch src)))
    (if out-file
        (write-file out-file py)
        (display py))))
