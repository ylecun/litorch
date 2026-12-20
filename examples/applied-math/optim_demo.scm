;; examples/applied-math/optim_demo.scm — Numerical Optimization Library Benchmark (`packages/nummath/optim.scm`)
;;
;; Compares Conjugate Gradient variants (Polak-Ribiere+, Fletcher-Reeves,
;; Hestenes-Stiefel, Dai-Yuan, Hager-Zhang), Quasi-Newton (BFGS & L-BFGS),
;; Hessian-Free Newton-CG, Barzilai-Borwein, and Nelder-Mead on:
;;   1. 2D & 10D Rosenbrock banana valley (float64)
;;   2. Training a PyTorch `Module` MLP on nonlinear curve fitting (float32)
;;
;; Usage:
;;   ./litorch examples/applied-math/optim_demo.scm

(import "nummath.optim")
(import "nnlib")

(define (pad-right s w)
  (let loop ((cur s))
    (if (>= (string-length cur) w) cur (loop (string-append cur " ")))))

(define (fmt-sci x)
  (if (<= (abs x) 1e-15)
      "0.0"
      (let ((r (/ (round (* x 1e9)) 1e9)))
        (if (= r 0.0) (format "~a" x) (format "~a" r)))))

(define (rosenbrock x)
  (let* ((n  (x 'size 0))
         (x0 (x 'narrow 0 0 (- n 1)))
         (x1 (x 'narrow 0 1 (- n 1)))
         (t1 (x1 'sub (x0 'mul x0)))
         (t2 ((x0 'neg) 'add 1.0)))
    ((((t1 'mul t1) 'mul 100.0) 'add (t2 'mul t2)) 'sum)))

(define (run-bench title x0 methods max-it tol)
  (println (string-append "\n=== " title " ==="))
  (println "Method               | Iters | Evals | Final f(x*)     | ||grad||_inf    | Time (ms)")
  (println "---------------------+-------+-------+-----------------+-----------------+----------")
  (for-each
    (lambda (entry)
      (let* ((label (car entry))
             (meth  (cadr entry))
             (t0    (time-ms))
             (res   (minimize rosenbrock x0 'method meth 'max-iter max-it 'tol tol))
             (dt    (round (- (time-ms) t0))))
        (println (format "~a | ~a | ~a | ~a | ~a | ~a"
                         (pad-right label 20)
                         (pad-right (format "~a" (dict-ref res 'nit)) 5)
                         (pad-right (format "~a" (dict-ref res 'nfev)) 5)
                         (pad-right (fmt-sci (dict-ref res 'fun)) 15)
                         (pad-right (fmt-sci (dict-ref res 'grad-norm)) 15)
                         dt))))
    methods))

;; 1. 2D Rosenbrock from (-1.2, 1.0)
(run-bench "1. 2D Rosenbrock (x0 = [-1.2, 1.0], tol = 1e-7)"
           (tensor '(-1.2 1.0) 'dtype 'float64)
           '(("L-BFGS (m=10)"     lbfgs)
             ("BFGS"              bfgs)
             ("Newton-CG (HVP)"   newton-cg)
             ("CG Polak-Ribiere+" polak-ribiere)
             ("CG Fletcher-Reeves" fletcher-reeves)
             ("CG Hestenes-Stiefel" hestenes-stiefel)
             ("CG Dai-Yuan"       dai-yuan)
             ("CG Hager-Zhang"    hager-zhang)
             ("Barzilai-Borwein"  barzilai-borwein)
             ("Nelder-Mead"       nelder-mead))
           350 1e-7)

;; 2. 10D Rosenbrock
(run-bench "2. 10D Rosenbrock (tol = 1e-6)"
           (tensor '(-1.2 1.0 -1.2 1.0 -1.2 1.0 -1.2 1.0 -1.2 1.0) 'dtype 'float64)
           '(("L-BFGS (m=10)"      lbfgs)
             ("BFGS"               bfgs)
             ("Newton-CG (HVP)"    newton-cg)
             ("CG Polak-Ribiere+"  polak-ribiere)
             ("CG Hager-Zhang"     hager-zhang)
             ("CG Fletcher-Reeves" fletcher-reeves))
           350 1e-6)

;; 3. Neural Network (`Module`) Curve Fitting: y = sin(2*pi*x) + 0.3*cos(5*pi*x)
(println "\n=== 3. PyTorch Module Training (1->16->16->1 MLP, 321 params, 40 steps) ===")
(println "Optimizer            | Iters | Evals | Final MSE       | Time (ms)")
(println "---------------------+-------+-------+-----------------+----------")
(let* ((X ((tensor-linspace -1.0 1.0 64) 'unsqueeze 1))
       (Y (+ (tensor-sin (* X (* 2.0 3.14159265)))
             (* 0.3 (tensor-cos (* X (* 5.0 3.14159265)))))))
  (for-each
    (lambda (entry)
      (torch-manual-seed! 7)
      (let* ((label (car entry))
             (mk    (cadr entry))
             (net   (Sequential (Linear 1 16) (Tanh) (Linear 16 16) (Tanh) (Linear 16 1)))
             (opt   (mk (net 'parameters)))
             (t0    (time-ms))
             (res   (opt 'optimize! (lambda () (nn-mse-loss (net X) Y)) 40 1e-6))
             (dt    (round (- (time-ms) t0))))
        (println (format "~a | ~a | ~a | ~a | ~a"
                         (pad-right label 20)
                         (pad-right (format "~a" (dict-ref res 'nit)) 5)
                         (pad-right (format "~a" (dict-ref res 'nfev)) 5)
                         (pad-right (fmt-sci (dict-ref res 'fun)) 15)
                         dt))))
    (list (list "L-BFGS (m=10)"       (lambda (ps) (LBFGS ps 'history-size 10)))
          (list "BFGS (321x321 H)"    (lambda (ps) (BFGS ps)))
          (list "CG Polak-Ribiere+"   (lambda (ps) (PolakRibiereCG ps)))
          (list "CG Hager-Zhang"      (lambda (ps) (HagerZhangCG ps)))
          (list "CG Fletcher-Reeves"  (lambda (ps) (FletcherReevesCG ps)))
          (list "Barzilai-Borwein"    (lambda (ps) (BarzilaiBorwein ps))))))
