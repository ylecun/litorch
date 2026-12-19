;; ============================================================================
;; packages/remote_session/init.scm — Remote GPU Session + Local Graphics & REPL
;; ============================================================================
;;
;; Start and control a remote LiTorch session (over SSH, Slurm GPU cluster, TCP,
;; or local subprocess) from your local Live REPL while streaming live metrics,
;; PyTorch tensors/images/simulation frames, and interactive parameter sliders
;; to a local Qt 6 dashboard!
;;
;; Quick start:
;;   (import "remote_session" as 'rs)
;;
;;   ;; Connect to a remote GPU box over SSH (or use `(rs.connect 'local)` locally):
;;   (define s (rs.connect 'host "user@gpu-cluster"
;;                         'workdir "~/Projects/litorch"
;;                         'cmd "./litorch"
;;                         'gpu 0))
;;
;;   ;; Define a remote training or simulation job:
;;   (s 'define-job!
;;     '(begin (define w (tensor-randn '(64 64))) ...)
;;     '(lambda (step)
;;        (let ((lr (session-param 'lr 0.01)))
;;          ...
;;          (session-log! 'loss loss-val 'acc acc-val)
;;          (session-frame! field-2d 'field))))
;;
;;   ;; Open local Qt 6 interactive monitor (non-blocking — local REPL stays live!):
;;   (define mon (s 'monitor 'title "Remote GPU Training" 'cmap 'inferno))
;;   (mon 'add-param-slider! 'lr "Learning Rate" 0.0005 0.05 0.01 'log? #t)
;;   (s 'start! 'steps-per-tick 5 'interval-ms 30)
;;
;;   ;; Control live from local REPL anytime:
;;   (s 'status)
;;   (s 'set-param! 'lr 0.003)
;;   (define weights (s 'pull 'w))
;;   (s 'repl)   ; enter interactive remote sub-REPL!

(define __doc__ "Remote LiTorch session controller (SSH, Slurm HPC, TCP, local) with local Live REPL control, binary PyTorch Tensor streaming, and local Qt 6 interactive graphics & monitoring dashboard.")

(load "session.scm")
(load "monitor.scm")

;; ==================== Active Session Convenience API ====================

(define *rs-current* #f)

(define (connect . args)
  "Create and activate a `RemoteSession`:
  `(rs.connect)` / `(rs.connect 'local)`
  `(rs.connect 'host \"user@gpu-box\" ['workdir \"...\"] ['cmd \"./litorch\"] ['gpu 0] ['slurm ...])`
  `(rs.connect 'tcp \"127.0.0.1\" 9999)`"
  (let ((s (apply RemoteSession args)))
    (setq *rs-current* s)
    s))

(define (current-session)
  "Return the most recently created `RemoteSession`."
  (unless *rs-current*
    (error "remote_session: no active session — call (rs.connect ...) first"))
  *rs-current*)

(define (monitor . args)
  "Open local Qt 6 monitor for `sess` (or `(current-session)` if first arg isn't a `RemoteSession`)."
  (if (and (pair? args) (is-a? (car args) RemoteSession))
      (apply (car args) 'monitor (cdr args))
      (apply (current-session) 'monitor args)))

;; Forwarding shortcuts for active session
(define (remote-eval expr)       ((current-session) 'eval expr))
(define (push! sym val)          ((current-session) 'push! sym val))
(define (pull sym)               ((current-session) 'pull sym))
(define (set-param! k v)         ((current-session) 'set-param! k v))
(define (start! . opts)          (apply (current-session) 'start! opts))
(define (pause!)                 ((current-session) 'pause!))
(define (resume!)                ((current-session) 'resume!))
(define (stop!)                  ((current-session) 'stop!))
(define (step! . rest)           (apply (current-session) 'step! rest))
(define (status)                 ((current-session) 'status))
(define (repl)                   ((current-session) 'repl))
(define (close)                  (let ((s (current-session))) (setq *rs-current* #f) (s 'close)))
