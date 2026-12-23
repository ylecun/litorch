;; LiTorch IDE Launcher (written in LiTorch using Qt 6)
;;
;; Usage:
;;   ./litorch lib/litorch_ide.scm [file.scm] [--emacs | --standard | --vim]
;;   ./scripts/litorch-ide [file.scm] [--emacs | --standard | --vim]
;;   QT_QPA_PLATFORM=offscreen ./litorch lib/litorch_ide.scm --smoke-test

(import "ide")

(define (parse-ide-args argv)
  (let ((init-file #f)
        (init-mode 'emacs)
        (smoke? #f)
        (screenshot-path "/tmp/litorch_ide_screenshot.png"))
    (let loop ((xs argv))
      (when (pair? xs)
        (let ((a (car xs)))
          (cond
            ((or (string=? a "--emacs") (string=? a "-e"))
             (setq init-mode 'emacs)
             (loop (cdr xs)))
            ((or (string=? a "--standard") (string=? a "--std") (string=? a "-s"))
             (setq init-mode 'standard)
             (loop (cdr xs)))
            ((or (string=? a "--vim") (string=? a "-v"))
             (setq init-mode 'vim)
             (loop (cdr xs)))
            ((string=? a "--smoke-test")
             (setq smoke? #t)
             (loop (cdr xs)))
            ((and (string=? a "--screenshot") (pair? (cdr xs)))
             (setq screenshot-path (cadr xs))
             (loop (cddr xs)))
            ((and (> (string-length a) 0) (not (eq? (string-ref a 0) #\-)))
             (setq init-file a)
             (loop (cdr xs)))
            (else
             (loop (cdr xs)))))))
    (list init-file init-mode smoke? screenshot-path)))

(let* ((args (try *args* (catch _ '())))
       (cfg  (parse-ide-args args))
       (init-file       (car cfg))
       (init-mode       (cadr cfg))
       (smoke?          (caddr cfg))
       (screenshot-path (cadddr cfg))
       (ide-args (append (list 'mode init-mode)
                         (if init-file (list 'file init-file) '())))
       (ide (apply litorch-ide ide-args)))
  (if smoke?
      (let ((app (Application)))
        ;; Exercise buffer evaluation and interactive REPL expressions
        (ide.eval-buffer!)
        (ide.eval-code! "(tensor-add (tensor '(1 2 3)) (tensor '(10 20 30)))" "REPL")
        (ide.eval-code! ":p (tensor '((1.0 2.0) (3.0 4.0)))" "REPL")
        ;; Put cursor near an interesting closing paren to demonstrate live paren highlight
        (let* ((ed (field ide 'editor))
               (txt (ed.text))
               (idx (%ide-str-find txt "(run-demo)" 0)))
          (when (>= idx 0)
            (ed.set-cursor-pos! (+ idx 10))))
        (app.process-events)
        (app.process-events)
        (let ((saved? (ide.save-screenshot! screenshot-path)))
          (ide.open-preferences!)
          (ide.open-translator!)
          (ide.translate-source!)
          (app.process-events)
          (app.process-events)
          (let ((psaved? (ide.save-prefs-screenshot! "/tmp/litorch_ide_prefs_screenshot.png"))
                (tsaved? (ide.save-translator-screenshot! "/tmp/litorch_ide_translator_screenshot.png")))
            (println (format "Smoke test complete: ide=~a (~a), prefs=~a, translator=~a"
                             saved? screenshot-path psaved? tsaved?))))
        (ide.close!))
      (begin
        (println (format "LiTorch IDE running (mode: ~a). Close the window to exit." init-mode))
        ((Application) 'run))))
