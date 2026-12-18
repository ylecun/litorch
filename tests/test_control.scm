;; Automated test suite for lib/control.scm (CEM, MPPI, ShootingMPC, iLQR)

(import "control")

(define *p* 0)
(define *f* 0)
(define (chk name c)
  (if c (setq *p* (+ *p* 1))
        (begin (setq *f* (+ *f* 1)) (println "  FAIL:" name))))

(println "=== Running test_control.scm ===")
(torch-manual-seed! 7)

;; Shared benchmark: drive 2D point mass from (3, -2, 0, 0) to origin (0, 0, 0, 0)
(define x0 (tensor '(3.0 -2.0 0.0 0.0)))
(define (pm-cost-batch X U _t)
  (+ (tensor-sum (* (X [:, 0:2]) (X [:, 0:2])) 1)
     (* 0.2 (tensor-sum (* (X [:, 2:4]) (X [:, 2:4])) 1))
     (* 0.05 (tensor-sum (* U U) 1))))

(define (pm-cost-single x u _t)
  (+ (tensor-sum (* (x [0:2]) (x [0:2])))
     (* 0.2 (tensor-sum (* (x [2:4]) (x [2:4]))))
     (* 0.05 (tensor-sum (* u u)))))

(define (eval-mpc-closed-loop planner init-x steps)
  (let loop ((k 0) (x init-x))
    (if (>= k steps)
        x
        (let* ((res (planner 'plan x))
               (u0  (car res)))
          (loop (+ k 1) (point-mass-2d-step x u0))))))

(define init-dist (sqrt ((tensor-sum (* (x0 [0:2]) (x0 [0:2]))) 'item)))

;; 1. CEMPlanner
(define cem (CEMPlanner point-mass-2d-step pm-cost-batch 2
                        'horizon 15 'num-samples 200 'num-elites 24 'iters 5 'u-min -4.0 'u-max 4.0))
(define x-cem (eval-mpc-closed-loop cem x0 25))
(define d-cem (sqrt ((tensor-sum (* (x-cem [0:2]) (x-cem [0:2]))) 'item)))
(chk "CEM drove 2D point mass close to origin" (< d-cem 0.35))

;; 2. MPPIPlanner
(define mppi (MPPIPlanner point-mass-2d-step pm-cost-batch 2
                          'horizon 15 'num-samples 200 'iters 4 'temp 1.5 'noise-std 1.0 'u-min -4.0 'u-max 4.0))
(define x-mppi (eval-mpc-closed-loop mppi x0 25))
(define d-mppi (sqrt ((tensor-sum (* (x-mppi [0:2]) (x-mppi [0:2]))) 'item)))
(chk "MPPI drove 2D point mass close to origin" (< d-mppi 0.45))

;; 3. ShootingMPC (Differentiable Autograd BPTT)
(define shoot (ShootingMPC point-mass-2d-step pm-cost-single 2
                           'horizon 15 'iters 35 'lr 0.25 'u-min -4.0 'u-max 4.0))
(define x-shoot (eval-mpc-closed-loop shoot x0 25))
(define d-shoot (sqrt ((tensor-sum (* (x-shoot [0:2]) (x-shoot [0:2]))) 'item)))
(chk "ShootingMPC (autograd BPTT) drove 2D point mass very close to origin" (< d-shoot 0.2))

;; 4. ILQRPlanner (Riccati + Finite-Difference Jacobians + Line Search)
(define ilqr (ILQRPlanner point-mass-2d-step 4 2
                          'horizon 15 'iters 10 'u-min -4.0 'u-max 4.0
                          'Q (tensor-diag (tensor '(1.0 1.0 0.2 0.2)))
                          'R (tensor-diag (tensor '(0.05 0.05)))))
(define x-ilqr (eval-mpc-closed-loop ilqr x0 25))
(define d-ilqr (sqrt ((tensor-sum (* (x-ilqr [0:2]) (x-ilqr [0:2]))) 'item)))
(chk "iLQR drove 2D point mass near exact origin" (< d-ilqr 0.15))

;; 5. Nonlinear Pendulum balance with ShootingMPC
(define pend-x0 (tensor '(0.6 0.0))) ; tilted 0.6 rad from upright
(define (pend-cost x u _t)
  (+ (* 4.0 (tensor-sum (* (x [0:1]) (x [0:1]))))
     (* 0.3 (tensor-sum (* (x [1:2]) (x [1:2]))))
     (* 0.02 (tensor-sum (* u u)))))
(define p-mpc (ShootingMPC pendulum-step pend-cost 1 'horizon 20 'iters 35 'lr 0.25 'u-min -10.0 'u-max 10.0))
(define p-final
  (let loop ((k 0) (x pend-x0))
    (if (>= k 30) x
        (loop (+ k 1) (pendulum-step x (car (p-mpc 'plan x)))))))
(chk "ShootingMPC stabilized nonlinear inverted pendulum"
     (< (abs ((p-final [0]) 'item)) 0.1))

(println (format "  Final distances (init=~a): CEM=~a MPPI=~a Shoot=~a iLQR=~a"
                 (/ (round (* init-dist 100)) 100.0)
                 (/ (round (* d-cem 1000)) 1000.0)
                 (/ (round (* d-mppi 1000)) 1000.0)
                 (/ (round (* d-shoot 1000)) 1000.0)
                 (/ (round (* d-ilqr 1000)) 1000.0)))
(println (format "test_control.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_control.scm failed"))
