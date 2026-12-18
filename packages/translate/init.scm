;; ============================================================================
;; lib/translate.scm — Unified Bidirectional PyTorch <-> LiTorch Translator API
;; ============================================================================
;;
;; Load via: (import "translate")
;;
;; Provides both translation directions directly from the LiTorch REPL or scripts:
;;   (litorch->torch code)                      ; LiTorch string -> PyTorch Python string
;;   (litorch-file->torch in.scm [out.py])      ; LiTorch file   -> PyTorch Python file
;;   (torch->litorch py-code)                   ; PyTorch string -> LiTorch Scheme string
;;   (torch-file->litorch in.py [out.scm])      ; PyTorch file   -> LiTorch Scheme file
;;   (eval-pytorch py-code)                     ; Translate & execute PyTorch snippet directly in LiTorch!

(load "litorch2torch.scm")

(define (%translate-find-script rel)
  (or (resolve-load-path rel)
      (and (file-exists? rel) rel)
      (error "translate: script not found:" rel)))

(define (torch->litorch py-code)
  "Translate a PyTorch (Python) source string into LiTorch (Scheme) code."
  (let* ((script (%translate-find-script "scripts/torch2litorch.py"))
         (tag    (inexact->exact (floor (* 1000.0 (time-ms)))))
         (tmp-in (format "/tmp/lt_t2lt_in_~a.py" tag))
         (tmp-out (format "/tmp/lt_t2lt_out_~a.scm" tag)))
    (write-file tmp-in py-code)
    (let ((res (shell-exec (format "python3 ~s ~s -o ~s" script tmp-in tmp-out))))
      (unless (and (= (car res) 0) (file-exists? tmp-out))
        (error "torch->litorch failed:" (cadr res)))
      (read-file tmp-out))))

(define (torch-file->litorch in-path . rest)
  "Translate a PyTorch Python file `in-path` into LiTorch Scheme code (optionally writing to `out-path`)."
  (let* ((script (%translate-find-script "scripts/torch2litorch.py"))
         (tmp-out (if (pair? rest)
                      (car rest)
                      (format "/tmp/lt_t2lt_file_~a.scm" (inexact->exact (floor (* 1000.0 (time-ms))))))))
    (let ((res (shell-exec (format "python3 ~s ~s -o ~s" script in-path tmp-out))))
      (unless (and (= (car res) 0) (file-exists? tmp-out))
        (error "torch-file->litorch failed:" (cadr res)))
      (read-file tmp-out))))

(define (eval-pytorch py-code)
  "Translate a PyTorch Python snippet to LiTorch and load/evaluate it in the global environment."
  (let* ((scm (torch->litorch py-code))
         (tmp (format "/tmp/lt_eval_py_~a.scm" (inexact->exact (floor (* 1000.0 (time-ms)))))))
    (write-file tmp scm)
    (load tmp)))
