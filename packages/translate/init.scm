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

(define %translate-tmp-seq 0)
(define (%translate-tmp-path prefix ext)
  (setq %translate-tmp-seq (+ %translate-tmp-seq 1))
  (format "~a/~a_~a_~a~a"
          (system-temp-dir) prefix
          (inexact->exact (floor (* 1000.0 (time-ms))))
          %translate-tmp-seq ext))

(define (torch->litorch py-code)
  "Translate a PyTorch (Python) source string into LiTorch (Scheme) code."
  (let* ((script  (%translate-find-script "scripts/torch2litorch.py"))
         (tmp-in  (%translate-tmp-path "lt_t2lt_in" ".py"))
         (tmp-out (%translate-tmp-path "lt_t2lt_out" ".scm")))
    (try
      (begin
        (write-file tmp-in py-code)
        (let ((res (exec-argv (list "python3" script tmp-in "-o" tmp-out))))
          (unless (and (= (car res) 0) (file-exists? tmp-out))
            (error "torch->litorch failed:" (cadr res)))
          (let ((out (read-file tmp-out)))
            (remove-path! tmp-in)
            (remove-path! tmp-out)
            out)))
      (catch err
        (remove-path! tmp-in)
        (remove-path! tmp-out)
        (error err)))))

(define (torch-file->litorch in-path . rest)
  "Translate a PyTorch Python file `in-path` into LiTorch Scheme code (optionally writing to `out-path`)."
  (let* ((script   (%translate-find-script "scripts/torch2litorch.py"))
         (has-out? (pair? rest))
         (tmp-out  (if has-out? (car rest) (%translate-tmp-path "lt_t2lt_file" ".scm"))))
    (try
      (let ((res (exec-argv (list "python3" script in-path "-o" tmp-out))))
        (unless (and (= (car res) 0) (file-exists? tmp-out))
          (error "torch-file->litorch failed:" (cadr res)))
        (let ((out (read-file tmp-out)))
          (unless has-out? (remove-path! tmp-out))
          out))
      (catch err
        (unless has-out? (remove-path! tmp-out))
        (error err)))))

(define (eval-pytorch py-code)
  "Translate a PyTorch Python snippet to LiTorch and load/evaluate it in the global environment."
  (let* ((scm (torch->litorch py-code))
         (tmp (%translate-tmp-path "lt_eval_py" ".scm")))
    (try
      (begin
        (write-file tmp scm)
        (let ((res (load tmp)))
          (remove-path! tmp)
          res))
      (catch err
        (remove-path! tmp)
        (error err)))))
