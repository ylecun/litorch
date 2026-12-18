;; Automated test suite for lib/prob.scm (Differentiable Probabilistic Programming)

(import "prob")

(define *p* 0)
(define *f* 0)
(define (chk name c)
  (if c (setq *p* (+ *p* 1))
        (begin (setq *f* (+ *f* 1)) (println "  FAIL:" name))))

(println "=== Running test_prob.scm ===")
(torch-manual-seed! 123)

;; Analytic conjugate Normal-Normal benchmark:
;; Prior: mu ~ N(0, 2^2)  (tau0 = 0.25)
;; Likelihood: y_i ~ N(mu, 1^2) for N=10 observations with sample mean ybar = 3.0 (tau = 10)
;; Exact posterior: mu | y ~ N(post_mean, post_std^2)
;;   post_var  = 1 / (0.25 + 10) = 1 / 10.25 = 0.097561  -> post_std  = 0.31235
;;   post_mean = 10 * 3.0 / 10.25 = 2.92683
(define obs-y (tensor '(2.8 3.2 2.9 3.1 3.0 2.7 3.3 3.0 2.95 3.05)))
(define exact-mean (/ 30.0 10.25))
(define exact-std  (sqrt (/ 1.0 10.25)))

(define (bayes-model)
  (let ((mu (sample 'mu (Normal 0.0 2.0))))
    (observe 'y (Normal mu 1.0) obs-y)
    mu))

;; 1. MAP estimation matches exact posterior mean (Gaussian mode == mean!)
(define init-d (make-dict))
(dict-set! init-d 'mu (tensor 0.0))
(define map-res (map-estimate bayes-model init-d 250 0.08))
(define mu-map ((dict-ref map-res 'mu) 'item))
(chk "MAP posterior mean matches analytic exact (< 0.01)"
     (< (abs (- mu-map exact-mean)) 0.01))

;; 2. Stochastic Variational Inference (SVI) recovers BOTH posterior mean and std!
(define (bayes-guide)
  (let ((q-loc      (param 'q-loc 0.0))
        (q-log-std  (param 'q-log-std 0.0)))
    (sample 'mu (Normal q-loc (exp q-log-std)))))

(define svi (SVI bayes-model bayes-guide 0.05))
(svi.fit! 350 4)
(define q-mu  ((dict-ref (svi.params) 'q-loc) 'item))
(define q-std (exp ((dict-ref (svi.params) 'q-log-std) 'item)))
(chk "SVI posterior mean matches analytic (< 0.12)" (< (abs (- q-mu exact-mean)) 0.12))
(chk "SVI posterior std matches analytic (< 0.10)"  (< (abs (- q-std exact-std)) 0.10))

;; 3. Hamiltonian Monte Carlo (HMC) with PyTorch autograd leapfrog
(define hmc (hmc-sample bayes-model init-d 250 80 0.12 6))
(define h-samps (map (lambda (d) ((dict-ref d 'mu) 'item)) (dict-ref hmc 'samples)))
(define h-mean (/ (apply + h-samps) (length h-samps)))
(define h-var  (/ (apply + (map (lambda (v) (* (- v h-mean) (- v h-mean))) h-samps)) (length h-samps)))
(chk "HMC accept rate healthy (> 0.5)" (> (dict-ref hmc 'accept-rate) 0.5))
(chk "HMC posterior mean matches analytic (< 0.12)" (< (abs (- h-mean exact-mean)) 0.12))
(chk "HMC posterior std matches analytic (< 0.12)"  (< (abs (- (sqrt h-var) exact-std)) 0.12))

;; 4. Importance Sampling
(define is-res (importance-sample bayes-model 600))
(define is-vals (tensor (map (lambda (tr) ((dict-ref tr 'value) 'item)) (dict-ref is-res 'samples))))
(define is-mean ((tensor-sum (* (dict-ref is-res 'weights) is-vals)) 'item))
(chk "Importance sampling mean matches analytic (< 0.2)" (< (abs (- is-mean exact-mean)) 0.2))

;; 5. MultivariateNormal distribution log-prob & sampling
(define mvn (MultivariateNormal (tensor '(1.0 -1.0)) (tensor '((2.0 0.5) (0.5 1.0)))))
(define ms (mvn 'sample))
(chk "MVN sample shape (2)" (equal? (ms 'shape) '(2)))
(chk "MVN log-prob finite" (number? ((mvn 'log-prob ms) 'item)))

(println (format "  Exact=~a (+/- ~a) | MAP=~a | SVI=~a (+/- ~a) | HMC=~a (+/- ~a, acc=~a)"
                 (/ (round (* exact-mean 1000)) 1000.0) (/ (round (* exact-std 1000)) 1000.0)
                 (/ (round (* mu-map 1000)) 1000.0)
                 (/ (round (* q-mu 1000)) 1000.0) (/ (round (* q-std 1000)) 1000.0)
                 (/ (round (* h-mean 1000)) 1000.0) (/ (round (* (sqrt h-var) 1000)) 1000.0)
                 (/ (round (* (dict-ref hmc 'accept-rate) 100)) 100.0)))
(println (format "test_prob.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_prob.scm failed"))
