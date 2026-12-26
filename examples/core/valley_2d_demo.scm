;; examples/core/valley_2d_demo.scm — 2D Valley Autograd Optimization & Trajectory Plot
;;
;; Minimizes the tilted 2D elliptical bowl:
;;   f(x, y) = (x - 3)^2 + 3*(y + 1)^2 + 1.5*(x - 3)*(y + 1) + 1
;; using LiTorch PyTorch autograd (`loss.backward!`) and plots both the 2D loss
;; landscape with the gradient-descent trajectory and the loss vs. iteration curve.
;;
;; Usage:
;;   ./litorch examples/core/valley_2d_demo.scm                          ; interactive Qt 6 window
;;   ./litorch examples/core/valley_2d_demo.scm --save valley_2d.png     ; save figure to PNG/SVG

(import "plot" as 'plt)

;; 1. Optimize f(x, y) from (-1.5, 1.8) -> (3, -1) with autograd
(define x (tensor -1.5 'requires-grad #t))
(define y (tensor  1.8 'requires-grad #t))
(define step-size 0.14)

(define xs '())
(define ys '())
(define losses '())
(define iters '())

(for (iter 0 25)
  (define dx (- x 3.0))
  (define dy (+ y 1.0))
  (define loss {dx**2 + 3.0 * dy**2 + 1.5 * dx * dy + 1.0})

  (setq xs     (cons (x.item) xs)
        ys     (cons (y.item) ys)
        losses (cons (loss.item) losses)
        iters  (cons iter iters))

  (when (or (= iter 0) (= iter 1) (= iter 5) (= iter 12) (= iter 24))
    (println (format "step ~a: (x, y) = (~a, ~a), loss = ~a"
                     iter
                     (/ (round (* (x.item) 10000.0)) 10000.0)
                     (/ (round (* (y.item) 10000.0)) 10000.0)
                     (/ (round (* (loss.item) 10000.0)) 10000.0))))

  (loss.backward!)
  (no-grad
    (x.sub! (* step-size x.grad))
    (y.sub! (* step-size y.grad))
    (x.grad.zero!)
    (y.grad.zero!)))

(setq xs (reverse xs) ys (reverse ys) losses (reverse losses) iters (reverse iters))

;; 2. Plot the 2D loss landscape + trajectory (left) and loss vs. iteration (right)
(define fig (plt.Figure 'figsize '(11.5 4.8) 'dpi 140))
(define ax1 (fig 'add-subplot 1 2 1))
(define ax2 (fig 'add-subplot 1 2 2))

(define gx (tensor-linspace -2.5 5.0 90))
(define gy (tensor-linspace -3.2 2.6 90))
(define X  ((gx 'unsqueeze 0) 'expand '(90 90)))
(define Y  ((gy 'unsqueeze 1) 'expand '(90 90)))
(define Z  (+ (* (- X 3.0) (- X 3.0))
              (* 3.0 (+ Y 1.0) (+ Y 1.0))
              (* 1.5 (- X 3.0) (+ Y 1.0))
              1.0))

(ax1 'contourf gx gy Z 'levels 20 'cmap 'viridis)
(ax1 'contour  gx gy Z 'levels 16 'linewidth 0.8)
(ax1 'plot     xs ys 'color "#ff595e" 'linewidth 2.4 'marker "o" 'markersize 4 'label "GD trajectory")
(ax1 'scatter  '(-1.5) '(1.8) 'color "#ffca3a" 's 85 'label "Start (-1.5, 1.8)")
(ax1 'scatter  '(3.0) '(-1.0) 'color "#8ac926" 's 120 'marker "*" 'label "Minimum (3, -1)")
(ax1 'set-aspect! 'equal)
(ax1 'set-title! "2D Loss Landscape & Optimization Trajectory")
(ax1 'set-xlabel! "x")
(ax1 'set-ylabel! "y")
(ax1 'legend 'loc 'upper-right)

(ax2 'plot iters losses 'color "#0284c7" 'linewidth 2.5 'marker "o" 'markersize 4 'label "f(x, y)")
(ax2 'axhline 1.0 'color "#16a34a" 'linestyle "--" 'linewidth 1.6 'label "Minimum f* = 1.0")
(ax2 'set-title! "Loss vs. Iteration")
(ax2 'set-xlabel! "Iteration")
(ax2 'set-ylabel! "Loss f(x, y)")
(ax2 'grid! #t)
(ax2 'legend 'loc 'upper-right)

;; Parse optional `--save <path>` CLI argument
(define save-path
  (let loop ((args *args*))
    (cond ((or (null? args) (null? (cdr args))) #f)
          ((string=? (car args) "--save") (cadr args))
          (else (loop (cdr args))))))

(if save-path
    (begin
      (fig 'savefig save-path)
      (println "Saved plot to" save-path))
    (fig 'show))
