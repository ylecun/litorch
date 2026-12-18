;; ============================================================================
;; packages/nummath/special.scm — Special Functions & Orthogonal Polynomials
;; ============================================================================
;;
;; High-precision (float64) special mathematical functions and orthogonal
;; polynomials — filling the gap beyond LibTorch's built-in `erf` and `lgamma`:
;;   - Gamma / Beta family: `lgamma`, `gamma`, `digamma`, `trigamma`, `beta`,
;;     `betaln`, `gammainc` (P(a,x)), `gammaincc` (Q(a,x)), `betainc` (I_x(a,b))
;;   - Error & Lambert: `erf`, `erfc`, `erfinv`, `erfcinv`, `lambertw`
;;   - Bessel & Airy: `bessel-j0`, `bessel-j1`, `bessel-jn`, `bessel-y0`,
;;     `bessel-y1`, `bessel-yn`, `bessel-i0`, `bessel-i1`, `bessel-k0`,
;;     `bessel-k1`, `spherical-jn`, `airy-ai`, `airy-bi`
;;   - Elliptic, Zeta, Combinatorics: `ellipk`, `ellipe`, `zeta`, `sinc`,
;;     `factorial`, `binom`, `perm`
;;   - Orthogonal Polynomials & Spherical Harmonics: `legendre-p`, `assoc-legendre`,
;;     `chebyshev-t`, `chebyshev-u`, `hermite-h`, `laguerre-l`, `jacobi-p`,
;;     `spherical-harmonic-real`

(define PI 3.14159265358979323846)
(define E  2.71828182845904523536)

;; ==================== Gamma, Digamma, Trigamma, Beta ====================

(define %sp-lanczos-g 7)
(define %sp-lanczos-p
  (vector
    0.99999999999980993
    676.5203681218851
    -1259.1392167224028
    771.32342877765313
    -176.61502916214059
    12.507343278686905
    -0.13857109526572012
    9.9843695780195716e-6
    1.5056327351493116e-7))

(define (lgamma x)
  "Natural logarithm of |Gamma(x)| via 9-term Lanczos approximation (precision ~1e-15)."
  (if (tensor? x)
      (tensor-lgamma x)
      (let ((z (* 1.0 x)))
        (if (< z 0.5)
            ;; Reflection: log|Gamma(z)| = log(pi / |sin(pi*z)|) - lgamma(1 - z)
            (- (log (/ PI (abs (sin (* PI z))))) (lgamma (- 1.0 z)))
            (let* ((zm (- z 1.0))
                   (acc (let lp ((i 1) (s (vector-ref %sp-lanczos-p 0)))
                          (if (>= i 9)
                              s
                              (lp (+ i 1) (+ s (/ (vector-ref %sp-lanczos-p i) (+ zm i)))))))
                   (t (+ zm %sp-lanczos-g 0.5)))
              (+ (* 0.5 (log (* 2.0 PI)))
                 (* (+ zm 0.5) (log t))
                 (- t)
                 (log acc)))))))

(define (gamma x)
  "Euler Gamma function Gamma(x) for real scalar or tensor `x`."
  (if (tensor? x)
      (exp (tensor-lgamma x))
      (let ((z (* 1.0 x)))
        (if (< z 0.5)
            (/ PI (* (sin (* PI z)) (gamma (- 1.0 z))))
            (exp (lgamma z))))))

(define (digamma x)
  "Digamma (psi) function d/dx ln(Gamma(x)) via recurrence + asymptotic Bernoulli expansion."
  (let ((z (* 1.0 x)))
    (if (< z 0.5)
        (- (digamma (- 1.0 z)) (/ PI (tan (* PI z))))
        (let loop ((v z) (acc 0.0))
          (if (< v 8.0)
              (loop (+ v 1.0) (- acc (/ 1.0 v)))
              (let* ((inv (/ 1.0 v))
                     (inv2 (* inv inv))
                     ;; Asymptotic: ln(v) - 1/(2v) - 1/(12v^2) + 1/(120v^4) - 1/(252v^6) + 1/(240v^8) - 1/(132v^10)
                     (poly (* inv2 (+ (- (/ 1.0 12.0))
                                      (* inv2 (+ (/ 1.0 120.0)
                                                 (* inv2 (+ (- (/ 1.0 252.0))
                                                            (* inv2 (+ (/ 1.0 240.0)
                                                                       (* inv2 (- (/ 1.0 132.0)))))))))))))
                (+ acc (log v) (- (* 0.5 inv)) poly)))))))

(define (trigamma x)
  "Trigamma function psi_1(x) = d^2/dx^2 ln(Gamma(x))."
  (let ((z (* 1.0 x)))
    (if (< z 0.5)
        (let ((s (sin (* PI z))))
          (- (/ (* PI PI) (* s s)) (trigamma (- 1.0 z))))
        (let loop ((v z) (acc 0.0))
          (if (< v 8.0)
              (loop (+ v 1.0) (+ acc (/ 1.0 (* v v))))
              (let* ((inv (/ 1.0 v))
                     (inv2 (* inv inv)))
                (+ acc inv (* 0.5 inv2)
                   (* inv inv2 (+ (/ 1.0 6.0)
                                  (* inv2 (+ (- (/ 1.0 30.0))
                                             (* inv2 (+ (/ 1.0 42.0)
                                                        (* inv2 (+ (- (/ 1.0 30.0))
                                                                   (* inv2 (/ 5.0 66.0)))))))))))))))))

(define (betaln a b)
  "Natural logarithm of the Beta function ln(B(a, b)) = lgamma(a) + lgamma(b) - lgamma(a+b)."
  (- (+ (lgamma a) (lgamma b)) (lgamma (+ a b))))

(define (beta a b)
  "Euler Beta function B(a, b) = Gamma(a)*Gamma(b)/Gamma(a+b)."
  (exp (betaln a b)))

;; ==================== Regularized Incomplete Gamma & Beta ====================

(define (%sp-gammainc-series a x)
  (let ((lga (lgamma a)))
    (let loop ((n 1) (ap a) (term (/ 1.0 a)) (sum (/ 1.0 a)))
      (if (> n 300)
          (* sum (exp (- (+ (* a (log x)) (- x)) lga)))
          (let* ((ap2 (+ ap 1.0))
                 (t2  (* term (/ x ap2)))
                 (s2  (+ sum t2)))
            (if (< (abs t2) (* (abs s2) 1e-15))
                (* s2 (exp (- (+ (* a (log x)) (- x)) lga)))
                (loop (+ n 1) ap2 t2 s2)))))))

(define (%sp-gammaincc-cf a x)
  ;; Lentz's algorithm for continued fraction of Q(a, x)
  (let* ((lga (lgamma a))
         (fpmin 1e-300)
         (b0 (+ x 1.0 (- a)))
         (c0 (/ 1.0 fpmin))
         (d0 (if (< (abs b0) fpmin) (/ 1.0 fpmin) (/ 1.0 b0))))
    (let loop ((i 1) (b b0) (c c0) (d d0) (h d0))
      (if (> i 300)
          (* (exp (- (+ (* a (log x)) (- x)) lga)) h)
          (let* ((an (* (- i) (- i a)))
                 (b2 (+ b 2.0))
                 (d1 (+ (* an d) b2))
                 (d2 (/ 1.0 (if (< (abs d1) fpmin) fpmin d1)))
                 (c1 (+ b2 (/ an c)))
                 (c2 (if (< (abs c1) fpmin) fpmin c1))
                 (del (* d2 c2))
                 (h2 (* h del)))
            (if (< (abs (- del 1.0)) 1e-15)
                (* (exp (- (+ (* a (log x)) (- x)) lga)) h2)
                (loop (+ i 1) b2 c2 d2 h2)))))))

(define (gammainc a x)
  "Regularized lower incomplete gamma function P(a, x) = (1/Gamma(a)) int_0^x t^(a-1) e^-t dt."
  (let ((a (* 1.0 a)) (x (* 1.0 x)))
    (cond ((<= x 0.0) 0.0)
          ((< x (+ a 1.0)) (%sp-gammainc-series a x))
          (else (- 1.0 (%sp-gammaincc-cf a x))))))

(define (gammaincc a x)
  "Regularized upper incomplete gamma function Q(a, x) = 1 - P(a, x)."
  (let ((a (* 1.0 a)) (x (* 1.0 x)))
    (cond ((<= x 0.0) 1.0)
          ((< x (+ a 1.0)) (- 1.0 (%sp-gammainc-series a x)))
          (else (%sp-gammaincc-cf a x)))))

(define (%sp-betacf a b x)
  (let* ((fpmin 1e-300)
         (qab (+ a b))
         (qap (+ a 1.0))
         (qam (- a 1.0))
         (c0 1.0)
         (d0_ (- 1.0 (/ (* qab x) qap)))
         (d0 (/ 1.0 (if (< (abs d0_) fpmin) fpmin d0_))))
    (let loop ((m 1) (c c0) (d d0) (h d0))
      (if (> m 300)
          h
          (let* ((m2 (* 2 m))
                 ;; Even step
                 (aa1 (/ (* m (- b m) x) (* (+ qam m2) (+ a m2))))
                 (d1_ (+ 1.0 (* aa1 d)))
                 (d1  (/ 1.0 (if (< (abs d1_) fpmin) fpmin d1_)))
                 (c1_ (+ 1.0 (/ aa1 c)))
                 (c1  (if (< (abs c1_) fpmin) fpmin c1_))
                 (h1  (* h d1 c1))
                 ;; Odd step
                 (aa2 (- (/ (* (+ a m) (+ qab m) x) (* (+ a m2) (+ qap m2)))))
                 (d2_ (+ 1.0 (* aa2 d1)))
                 (d2  (/ 1.0 (if (< (abs d2_) fpmin) fpmin d2_)))
                 (c2_ (+ 1.0 (/ aa2 c1)))
                 (c2  (if (< (abs c2_) fpmin) fpmin c2_))
                 (del (* d2 c2))
                 (h2  (* h1 del)))
            (if (< (abs (- del 1.0)) 1e-14)
                h2
                (loop (+ m 1) c2 d2 h2)))))))

(define (betainc a b x)
  "Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1 (exact CDF backbone for Beta/t/F/Binomial)."
  (let ((a (* 1.0 a)) (b (* 1.0 b)) (x (* 1.0 x)))
    (cond
      ((<= x 0.0) 0.0)
      ((>= x 1.0) 1.0)
      (else
       (let ((bt (exp (+ (lgamma (+ a b)) (- (lgamma a)) (- (lgamma b))
                         (* a (log x)) (* b (log (- 1.0 x)))))))
         (if (< x (/ (+ a 1.0) (+ a b 2.0)))
             (/ (* bt (%sp-betacf a b x)) a)
             (- 1.0 (/ (* bt (%sp-betacf b a (- 1.0 x))) b))))))))

;; ==================== Error Functions & Lambert W ====================

(define (erf x)
  "Gauss error function erf(x) = (2/sqrt(pi)) int_0^x e^(-t^2) dt (scalar float64 or tensor)."
  (if (tensor? x)
      (tensor-erf x)
      (let ((z (* 1.0 x)))
        (cond ((= z 0.0) 0.0)
              ((> z 0.0) (gammainc 0.5 (* z z)))
              (else (- (gammainc 0.5 (* z z))))))))

(define (erfc x)
  "Complementary error function erfc(x) = 1 - erf(x) with full tail precision."
  (if (tensor? x)
      (- 1.0 (tensor-erf x))
      (let ((z (* 1.0 x)))
        (cond ((= z 0.0) 1.0)
              ((> z 0.0) (gammaincc 0.5 (* z z)))
              (else (+ 1.0 (gammainc 0.5 (* z z))))))))

(define (erfinv y)
  "Inverse Gauss error function erfinv(y) for y in (-1, 1) to ~1e-15 precision via Winitzki init + Halley refinement."
  (let ((v (* 1.0 y)))
    (cond
      ((= v 0.0) 0.0)
      ((or (<= v -1.0) (>= v 1.0)) (error "erfinv: argument must be in (-1, 1), got" v))
      (else
       (let* ((sgn (if (< v 0.0) -1.0 1.0))
              (av  (abs v))
              ;; Winitzki initial approximation
              (a   0.147)
              (ln1 (log (- 1.0 (* av av))))
              (t1  (+ (/ 2.0 (* PI a)) (* 0.5 ln1)))
              (x0  (* sgn (sqrt (- (sqrt (- (* t1 t1) (/ ln1 a))) t1))))
              (c   (/ 2.0 (sqrt PI))))
         ;; 3 iterations of Halley's method achieve full IEEE-754 double precision
         (let loop ((k 0) (x x0))
           (if (>= k 4)
               x
               (let* ((err (- (erf x) v))
                      (df  (* c (exp (- (* x x)))))
                      (u   (/ err df))
                      (dx  (/ u (+ 1.0 (* x u)))))
                 (if (< (abs dx) 1e-15) (- x dx) (loop (+ k 1) (- x dx)))))))))))

(define (erfcinv y)
  "Inverse complementary error function erfcinv(y) for y in (0, 2)."
  (erfinv (- 1.0 (* 1.0 y))))

(define (lambertw x . rest)
  "Lambert W function W_k(x) solving w * exp(w) = x (principal branch k=0, or branch k=-1 for -1/e <= x < 0)."
  (let ((branch (if (pair? rest) (car rest) 0))
        (z (* 1.0 x))
        (neg-inv-e (- (/ 1.0 E))))
    (cond
      ((< z (- neg-inv-e 1e-15)) (error "lambertw: real branch requires x >= -1/e, got" z))
      ((= z 0.0) 0.0)
      ((< (abs (- z neg-inv-e)) 1e-14) -1.0)
      (else
       (let ((w0 (if (= branch -1)
                     (if (or (< z neg-inv-e) (>= z 0.0))
                         (error "lambertw branch -1 requires -1/e <= x < 0")
                         (let ((l1 (log (- z))))
                           (- l1 (log (- l1)))))
                     (cond
                       ((> z 1.0) (let ((lz (log z))) (- lz (log lz))))
                       ((> z -0.25) (* z (- 1.0 z)))
                       (else (- -1.0 (sqrt (* 2.0 (+ (* E z) 1.0)))))))))
         ;; Halley's method for w e^w - z = 0
         (let loop ((k 0) (w w0))
           (if (>= k 50)
               w
               (let* ((ew  (exp w))
                      (wew (* w ew))
                      (f   (- wew z))
                      (denom (- (* ew (+ w 1.0))
                                (/ (* (+ w 2.0) f) (+ (* 2.0 w) 2.0))))
                      (dw  (/ f denom))
                      (w2  (- w dw)))
                 (if (< (abs dw) (* 1e-15 (+ 1.0 (abs w2))))
                     w2
                     (loop (+ k 1) w2))))))))))

;; ==================== Bessel & Airy Functions ====================

(define (%sp-bessel-j-series n x)
  ;; Convergent power series for J_n(x): sum_{k>=0} (-1)^k / (k! (n+k)!) * (x/2)^(n+2k)
  (let* ((hx (* 0.5 x))
         (hx2 (- (* hx hx)))
         (t0 (/ (expt hx n) (gamma (+ n 1.0)))))
    (let loop ((k 1) (term t0) (sum t0))
      (if (> k 200)
          sum
          (let* ((t2 (/ (* term hx2) (* k (+ n k))))
                 (s2 (+ sum t2)))
            (if (< (abs t2) (* 1e-15 (+ 1e-30 (abs s2))))
                s2
                (loop (+ k 1) t2 s2)))))))

(define (%sp-bessel-j-asymp n x)
  ;; Hankel asymptotic expansion for large x >= 25
  (let* ((mu (* 4.0 n n))
         (x8 (* 8.0 x))
         (p0 1.0)
         (p1 (- (/ (* (- mu 1.0) (- mu 9.0)) (* 2.0 x8 x8))))
         (p2 (/ (* (- mu 1.0) (- mu 9.0) (- mu 25.0) (- mu 49.0)) (* 24.0 x8 x8 x8 x8)))
         (q0 (/ (- mu 1.0) x8))
         (q1 (- (/ (* (- mu 1.0) (- mu 9.0) (- mu 25.0)) (* 6.0 x8 x8 x8))))
         (chi (- x (* (+ (* 0.5 n) 0.25) PI))))
    (* (sqrt (/ 2.0 (* PI x)))
       (- (* (+ p0 p1 p2) (cos chi))
          (* (+ q0 q1) (sin chi))))))

(define (bessel-jn n x)
  "Bessel function of the first kind J_n(x) for integer order n >= 0 (or real n) and real x."
  (let ((x (* 1.0 x)))
    (cond
      ((and (< x 0.0) (integer? n))
       (if (= (modulo (abs n) 2) 1) (- (bessel-jn n (- x))) (bessel-jn n (- x))))
      ((and (integer? n) (< n 0))
       (if (= (modulo (abs n) 2) 1) (- (bessel-jn (- n) x)) (bessel-jn (- n) x)))
      ((= x 0.0) (if (= n 0) 1.0 0.0))
      ((> x (+ 25.0 (* 2.0 (abs n)))) (%sp-bessel-j-asymp n x))
      (else (%sp-bessel-j-series n x)))))

(define (bessel-j0 x) "Bessel function J_0(x)." (bessel-jn 0 x))
(define (bessel-j1 x) "Bessel function J_1(x)." (bessel-jn 1 x))

(define (bessel-y0 x)
  "Bessel function of the second kind Y_0(x) for x > 0."
  (let ((x (* 1.0 x)))
    (when (<= x 0.0) (error "bessel-y0: requires x > 0"))
    (if (> x 25.0)
        (let* ((x8 (* 8.0 x))
               (p  (+ 1.0 (- (/ 9.0 (* 2.0 x8 x8))) (/ 11025.0 (* 24.0 x8 x8 x8 x8))))
               (q  (+ (- (/ 1.0 x8)) (/ 225.0 (* 6.0 x8 x8 x8))))
               (chi (- x (* 0.25 PI))))
          (* (sqrt (/ 2.0 (* PI x))) (+ (* p (sin chi)) (* q (cos chi)))))
        ;; Series: (2/pi)*[(ln(x/2) + gamma)*J_0(x) - sum_{k>=1} (-1)^k H_k (x/2)^(2k) / (k!)^2]
        (let* ((euler 0.5772156649015328606)
               (hx (* 0.5 x))
               (hx2 (- (* hx hx)))
               (sum-h
                (let lp ((k 1) (term 1.0) (hk 0.0) (acc 0.0))
                  (if (> k 120)
                      acc
                      (let* ((t2 (/ (* term hx2) (* k k)))
                             (h2 (+ hk (/ 1.0 k)))
                             (a2 (+ acc (* t2 h2))))
                        (if (< (abs (* t2 h2)) 1e-16) a2 (lp (+ k 1) t2 h2 a2)))))))
          (* (/ 2.0 PI) (- (* (+ (log hx) euler) (bessel-j0 x)) sum-h))))))

(define (bessel-y1 x)
  "Bessel function of the second kind Y_1(x) for x > 0 (using Wronskian J_1 Y_0 - J_0 Y_1 = 2/(pi x))."
  (let ((x (* 1.0 x)))
    (when (<= x 0.0) (error "bessel-y1: requires x > 0"))
    (if (> x 25.0)
        (let* ((x8 (* 8.0 x))
               (p  (+ 1.0 (/ 15.0 (* 2.0 x8 x8)) (- (/ 4725.0 (* 24.0 x8 x8 x8 x8)))))
               (q  (+ (/ 3.0 x8) (- (/ 315.0 (* 6.0 x8 x8 x8)))))
               (chi (- x (* 0.75 PI))))
          (* (sqrt (/ 2.0 (* PI x))) (+ (* p (sin chi)) (* q (cos chi)))))
        ;; Series for Y_1(x) directly (avoids zeros of J_0!)
        (let* ((euler 0.5772156649015328606)
               (hx (* 0.5 x))
               (hx2 (- (* hx hx)))
               (sum-s
                (let lp ((k 0) (term hx) (hk 0.0) (acc 0.0))
                  (if (> k 120)
                      acc
                      (let* ((hk1 (+ hk (/ 1.0 (+ k 1))))
                             (add (* term (+ hk hk1)))
                             (a2  (+ acc add))
                             (t2  (/ (* term hx2) (* (+ k 1) (+ k 2)))))
                        (if (< (abs add) 1e-16) a2 (lp (+ k 1) t2 hk1 a2)))))))
          (* (/ 2.0 PI)
             (- (* (+ (log hx) euler) (bessel-j1 x))
                (/ 1.0 x)
                (* 0.5 sum-s)))))))

(define (bessel-yn n x)
  "Bessel function of the second kind Y_n(x) for integer n >= 0 and x > 0 via upward recurrence."
  (cond
    ((< n 0) (if (= (modulo (abs n) 2) 1) (- (bessel-yn (- n) x)) (bessel-yn (- n) x)))
    ((= n 0) (bessel-y0 x))
    ((= n 1) (bessel-y1 x))
    (else
     (let loop ((k 1) (ym (bessel-y0 x)) (yc (bessel-y1 x)))
       (if (>= k n)
           yc
           (loop (+ k 1) yc (- (* (/ (* 2.0 k) x) yc) ym)))))))

(define (bessel-i0 x)
  "Modified Bessel function of the first kind I_0(x)."
  (let ((ax (abs (* 1.0 x))))
    (if (< ax 15.0)
        (let ((hx2 (* 0.25 ax ax)))
          (let lp ((k 1) (term 1.0) (sum 1.0))
            (let* ((t2 (/ (* term hx2) (* k k)))
                   (s2 (+ sum t2)))
              (if (< t2 (* s2 1e-15)) s2 (lp (+ k 1) t2 s2)))))
        (let* ((inv (/ 1.0 (* 8.0 ax)))
               (poly (+ 1.0 inv (* 4.5 inv inv) (* 37.5 inv inv inv) (* 459.375 inv inv inv inv))))
          (* (/ (exp ax) (sqrt (* 2.0 PI ax))) poly)))))

(define (bessel-i1 x)
  "Modified Bessel function of the first kind I_1(x)."
  (let* ((sgn (if (< x 0.0) -1.0 1.0))
         (ax  (abs (* 1.0 x))))
    (* sgn
       (if (< ax 15.0)
           (let ((hx2 (* 0.25 ax ax)))
             (let lp ((k 1) (term (* 0.5 ax)) (sum (* 0.5 ax)))
               (let* ((t2 (/ (* term hx2) (* k (+ k 1))))
                      (s2 (+ sum t2)))
                 (if (< t2 (* s2 1e-15)) s2 (lp (+ k 1) t2 s2)))))
           (let* ((inv (/ 1.0 (* 8.0 ax)))
                  (poly (+ 1.0 (* -3.0 inv) (* -7.5 inv inv) (* -52.5 inv inv inv) (* -590.625 inv inv inv inv))))
             (* (/ (exp ax) (sqrt (* 2.0 PI ax))) poly))))))

(define (bessel-k0 x)
  "Modified Bessel function of the second kind K_0(x) for x > 0."
  (let ((x (* 1.0 x)))
    (when (<= x 0.0) (error "bessel-k0: requires x > 0"))
    (if (<= x 2.0)
        (let ((y (* 0.25 x x)))
          (+ (* (- (log (* 0.5 x))) (bessel-i0 x))
             -0.57721566
             (* y (+ 0.42278420
                     (* y (+ 0.23069756
                             (* y (+ 0.03488590
                                     (* y (+ 0.00262698
                                             (* y (+ 0.00010750 (* y 0.00000740)))))))))))))
        (let ((y (/ 2.0 x)))
          (* (/ (exp (- x)) (sqrt x))
             (+ 1.25331414
                (* y (+ -0.07832358
                        (* y (+ 0.02189568
                                (* y (+ -0.01062446
                                        (* y (+ 0.00587872
                                                (* y (+ -0.00251540 (* y 0.00053208)))))))))))))))))

(define (bessel-k1 x)
  "Modified Bessel function of the second kind K_1(x) for x > 0."
  (let ((x (* 1.0 x)))
    (when (<= x 0.0) (error "bessel-k1: requires x > 0"))
    (if (<= x 2.0)
        (let ((y (* 0.25 x x)))
          (+ (* (log (* 0.5 x)) (bessel-i1 x))
             (/ (+ 1.0
                   (* y (+ 0.15443144
                           (* y (+ -0.67278579
                                   (* y (+ -0.18156897
                                           (* y (+ -0.01919402
                                                   (* y (+ -0.00110404 (* y -0.00004686))))))))))))
                x)))
        (let ((y (/ 2.0 x)))
          (* (/ (exp (- x)) (sqrt x))
             (+ 1.25331414
                (* y (+ 0.23498619
                        (* y (+ -0.03655620
                                (* y (+ 0.01504268
                                        (* y (+ -0.00780353
                                                (* y (+ 0.00325614 (* y -0.00068245)))))))))))))))))

(define (spherical-jn n x)
  "Spherical Bessel function j_n(x) = sqrt(pi/(2x)) J_{n+1/2}(x)."
  (let ((x (* 1.0 x)))
    (if (< (abs x) 1e-8)
        (if (= n 0) 1.0 0.0)
        (cond
          ((= n 0) (/ (sin x) x))
          ((= n 1) (- (/ (sin x) (* x x)) (/ (cos x) x)))
          (else
           ;; Use J_{n+0.5}(x) for stable evaluation at any order
           (* (sqrt (/ PI (* 2.0 x))) (bessel-jn (+ n 0.5) x)))))))

(define (airy-ai x)
  "Airy function Ai(x) via power series (|x| <= 6) and asymptotic expansions."
  (let ((z (* 1.0 x)))
    (cond
      ((<= (abs z) 6.5)
       (let* ((c1 0.35502805388781724)
              (c2 0.25881940379280680)
              (z3 (* z z z))
              (f  (let lp ((k 1) (t 1.0) (s 1.0))
                    (let* ((t2 (/ (* t z3) (* (* 3 k) (- (* 3 k) 1))))
                           (s2 (+ s t2)))
                      (if (< (abs t2) 1e-16) s2 (lp (+ k 1) t2 s2)))))
              (g  (let lp ((k 1) (t z) (s z))
                    (let* ((t2 (/ (* t z3) (* (* 3 k) (+ (* 3 k) 1))))
                           (s2 (+ s t2)))
                      (if (< (abs t2) 1e-16) s2 (lp (+ k 1) t2 s2))))))
         (- (* c1 f) (* c2 g))))
      ((> z 0.0)
       (let* ((zeta (* (/ 2.0 3.0) (expt z 1.5)))
              (u1   (/ 5.0 72.0))
              (u2   (/ 385.0 10368.0))
              (u3   (/ 85085.0 2239488.0)))
         (* (/ (exp (- zeta)) (* 2.0 (sqrt PI) (expt z 0.25)))
            (+ 1.0 (- (/ u1 zeta)) (/ u2 (* zeta zeta)) (- (/ u3 (* zeta zeta zeta)))))))
      (else
       (let* ((az   (- z))
              (zeta (* (/ 2.0 3.0) (expt az 1.5)))
              (u1   (/ 5.0 72.0))
              (u2   (/ 385.0 10368.0))
              (ph   (+ zeta (* 0.25 PI))))
         (* (/ 1.0 (* (sqrt PI) (expt az 0.25)))
            (+ (* (- 1.0 (/ u2 (* zeta zeta))) (sin ph))
               (* (- (/ u1 zeta)) (cos ph)))))))))

(define (airy-bi x)
  "Airy function Bi(x) via power series (|x| <= 6.5) and asymptotic expansions."
  (let ((z (* 1.0 x)))
    (cond
      ((<= (abs z) 6.5)
       (let* ((c1 0.61492662744600073)
              (c2 0.44828835735382636)
              (z3 (* z z z))
              (f  (let lp ((k 1) (t 1.0) (s 1.0))
                    (let* ((t2 (/ (* t z3) (* (* 3 k) (- (* 3 k) 1))))
                           (s2 (+ s t2)))
                      (if (< (abs t2) 1e-16) s2 (lp (+ k 1) t2 s2)))))
              (g  (let lp ((k 1) (t z) (s z))
                    (let* ((t2 (/ (* t z3) (* (* 3 k) (+ (* 3 k) 1))))
                           (s2 (+ s t2)))
                      (if (< (abs t2) 1e-16) s2 (lp (+ k 1) t2 s2))))))
         (+ (* c1 f) (* c2 g))))
      ((> z 0.0)
       (let* ((zeta (* (/ 2.0 3.0) (expt z 1.5)))
              (u1   (/ 5.0 72.0))
              (u2   (/ 385.0 10368.0)))
         (* (/ (exp zeta) (* (sqrt PI) (expt z 0.25)))
            (+ 1.0 (/ u1 zeta) (/ u2 (* zeta zeta))))))
      (else
       (let* ((az   (- z))
              (zeta (* (/ 2.0 3.0) (expt az 1.5)))
              (u1   (/ 5.0 72.0))
              (u2   (/ 385.0 10368.0))
              (ph   (+ zeta (* 0.25 PI))))
         (* (/ 1.0 (* (sqrt PI) (expt az 0.25)))
            (+ (* (- 1.0 (/ u2 (* zeta zeta))) (cos ph))
               (* (/ u1 zeta) (sin ph)))))))))

;; ==================== Elliptic Integrals, Zeta, Combinatorics ====================

(define (ellipk m)
  "Complete elliptic integral of the first kind K(m) (parameter m = k^2 < 1) via Gauss AGM (~1e-15)."
  (let ((m (* 1.0 m)))
    (when (>= m 1.0) (error "ellipk: requires m < 1, got" m))
    (let loop ((a 1.0) (b (sqrt (- 1.0 m))))
      (if (< (abs (- a b)) 1e-15)
          (/ PI (* 2.0 a))
          (loop (* 0.5 (+ a b)) (sqrt (* a b)))))))

(define (ellipe m)
  "Complete elliptic integral of the second kind E(m) (parameter m = k^2 <= 1) via Gauss AGM (~1e-15)."
  (let ((m (* 1.0 m)))
    (cond
      ((> m 1.0) (error "ellipe: requires m <= 1, got" m))
      ((= m 1.0) 1.0)
      (else
       (let loop ((a 1.0) (b (sqrt (- 1.0 m))) (pow2 1.0) (csum (* 0.5 m)))
         (if (< (abs (- a b)) 1e-15)
             (* (/ PI (* 2.0 a)) (- 1.0 csum))
             (let* ((a2 (* 0.5 (+ a b)))
                    (b2 (sqrt (* a b)))
                    (c  (* 0.5 (- a b))))
               (loop a2 b2 (* 2.0 pow2) (+ csum (* pow2 c c))))))))))

(define (zeta s)
  "Riemann zeta function zeta(s) for real s != 1 via Dirichlet eta acceleration (Euler-Knopp / Borwein)."
  (let ((s (* 1.0 s)))
    (cond
      ((= s 1.0) (error "zeta: pole at s = 1"))
      ((< s 0.0)
       ;; Functional equation: zeta(s) = 2^s pi^(s-1) sin(pi*s/2) Gamma(1-s) zeta(1-s)
       (* (expt 2.0 s) (expt PI (- s 1.0)) (sin (* 0.5 PI s)) (gamma (- 1.0 s)) (zeta (- 1.0 s))))
      ((= s 0.0) -0.5)
      (else
       ;; Euler-Knopp accelerated alternating Dirichlet eta(s) -> zeta(s) = eta(s)/(1 - 2^(1-s))
       (let* ((n 44)
              ;; Build binomial-weighted sum for eta(s)
              (eta (let lp-k ((k 0) (pow2 0.5) (acc 0.0))
                     (if (> k n)
                         acc
                         (let ((inner
                                (let lp-j ((j 0) (c 1.0) (sgn 1.0) (s0 0.0))
                                  (if (> j k)
                                      s0
                                      (lp-j (+ j 1)
                                            (/ (* c (- k j)) (+ j 1))
                                            (- sgn)
                                            (+ s0 (* sgn c (expt (+ j 1.0) (- s)))))))))
                           (lp-k (+ k 1) (* 0.5 pow2) (+ acc (* pow2 inner))))))))
         (/ eta (- 1.0 (expt 2.0 (- 1.0 s)))))))))

(define (sinc x)
  "Normalized sinc function sin(pi*x)/(pi*x) with sinc(0) = 1."
  (if (tensor? x)
      (let ((px (* PI x)))
        (tensor-where (< (tensor-abs px) 1e-8) (tensor-ones-like x) (/ (sin px) px)))
      (let ((px (* PI (* 1.0 x))))
        (if (< (abs px) 1e-12) 1.0 (/ (sin px) px)))))

(define (factorial n)
  "Exact integer factorial n! (for n <= 20) or float64 Gamma(n+1)."
  (cond
    ((< n 0) (error "factorial: requires n >= 0"))
    ((and (integer? n) (<= n 20))
     (let lp ((k 2) (acc 1)) (if (> k n) acc (lp (+ k 1) (* acc k)))))
    (else (gamma (+ n 1.0)))))

(define (binom n k)
  "Binomial coefficient C(n, k) = n! / (k! (n-k)!)."
  (cond
    ((or (< k 0) (> k n)) 0)
    ((or (= k 0) (= k n)) 1)
    ((and (integer? n) (integer? k) (<= n 60))
     (let ((kk (min k (- n k))))
       (let lp ((i 1) (res 1))
         (if (> i kk) res (lp (+ i 1) (quotient (* res (+ (- n kk) i)) i))))))
    (else (exp (- (lgamma (+ n 1.0)) (lgamma (+ k 1.0)) (lgamma (+ (- n k) 1.0)))))))

(define (perm n k)
  "Permutations P(n, k) = n! / (n-k)!."
  (cond
    ((or (< k 0) (> k n)) 0)
    ((= k 0) 1)
    (else
     (let lp ((i 0) (res 1))
       (if (>= i k) res (lp (+ i 1) (* res (- n i))))))))

;; ==================== Orthogonal Polynomials & Spherical Harmonics ====================

(define (legendre-p n x)
  "Legendre polynomial P_n(x) via Bonnet's three-term recurrence (supports scalars and PyTorch tensors!)."
  (cond
    ((= n 0) (if (tensor? x) (tensor-ones-like x) 1.0))
    ((= n 1) x)
    (else
     (let loop ((k 1) (p0 (if (tensor? x) (tensor-ones-like x) 1.0)) (p1 x))
       (if (>= k n)
           p1
           (let ((p2 (/ (- (* (+ (* 2.0 k) 1.0) (* x p1)) (* (* 1.0 k) p0))
                        (+ k 1.0))))
             (loop (+ k 1) p1 p2)))))))

(define (assoc-legendre l m x)
  "Associated Legendre function P_l^m(x) with Condon-Shortley phase (-1)^m for 0 <= m <= l."
  (let ((x (* 1.0 x)))
    (cond
      ((< m 0)
       (let ((am (- m)))
         (* (if (= (modulo am 2) 1) -1.0 1.0)
            (/ (factorial (- l am)) (factorial (+ l am)))
            (assoc-legendre l am x))))
      ((> m l) 0.0)
      (else
       (let* ((somx2 (sqrt (max 0.0 (- 1.0 (* x x)))))
              ;; Compute P_m^m(x) = (-1)^m (2m-1)!! (1 - x^2)^(m/2)
              (pmm (let lp ((i 1) (p 1.0) (fact 1.0))
                     (if (> i m)
                         p
                         (lp (+ i 1) (* p (- fact) somx2) (+ fact 2.0))))))
         (if (= l m)
             pmm
             (let ((pmmp1 (* x (+ (* 2.0 m) 1.0) pmm)))
               (if (= l (+ m 1))
                   pmmp1
                   (let lp ((ll (+ m 2)) (p0 pmm) (p1 pmmp1))
                     (if (> ll l)
                         p1
                         (let ((p2 (/ (- (* x (- (* 2.0 ll) 1.0) p1) (* (+ ll m -1.0) p0))
                                      (- ll m))))
                           (lp (+ ll 1) p1 p2))))))))))))

(define (spherical-harmonic-real l m theta phi)
  "Real spherical harmonic Y_l^m(theta, phi) (polar theta in [0,pi], azimuth phi in [0,2pi])."
  (let* ((am   (abs m))
         (norm (sqrt (* (/ (+ (* 2.0 l) 1.0) (* 4.0 PI))
                        (/ (factorial (- l am)) (factorial (+ l am))))))
         (plm  (assoc-legendre l am (cos theta))))
    (cond
      ((= m 0) (* norm plm))
      ((> m 0) (* (sqrt 2.0) norm plm (cos (* m phi))))
      (else    (* (sqrt 2.0) norm plm (sin (* am phi)))))))

(define (chebyshev-t n x)
  "Chebyshev polynomial of the first kind T_n(x) (scalar or PyTorch tensor)."
  (cond
    ((= n 0) (if (tensor? x) (tensor-ones-like x) 1.0))
    ((= n 1) x)
    (else
     (let loop ((k 1) (t0 (if (tensor? x) (tensor-ones-like x) 1.0)) (t1 x))
       (if (>= k n) t1 (loop (+ k 1) t1 (- (* 2.0 (* x t1)) t0)))))))

(define (chebyshev-u n x)
  "Chebyshev polynomial of the second kind U_n(x) (scalar or PyTorch tensor)."
  (cond
    ((= n 0) (if (tensor? x) (tensor-ones-like x) 1.0))
    ((= n 1) (* 2.0 x))
    (else
     (let loop ((k 1) (u0 (if (tensor? x) (tensor-ones-like x) 1.0)) (u1 (* 2.0 x)))
       (if (>= k n) u1 (loop (+ k 1) u1 (- (* 2.0 (* x u1)) u0)))))))

(define (hermite-h n x)
  "Physicist's Hermite polynomial H_n(x) (scalar or PyTorch tensor)."
  (cond
    ((= n 0) (if (tensor? x) (tensor-ones-like x) 1.0))
    ((= n 1) (* 2.0 x))
    (else
     (let loop ((k 1) (h0 (if (tensor? x) (tensor-ones-like x) 1.0)) (h1 (* 2.0 x)))
       (if (>= k n) h1 (loop (+ k 1) h1 (- (* 2.0 (* x h1)) (* (* 2.0 k) h0))))))))

(define (laguerre-l n x . rest)
  "Laguerre polynomial L_n(x) or generalized Laguerre L_n^(alpha)(x) (scalar or PyTorch tensor)."
  (let ((alpha (if (pair? rest) (* 1.0 (car rest)) 0.0)))
    (cond
      ((= n 0) (if (tensor? x) (tensor-ones-like x) 1.0))
      ((= n 1) (- (+ 1.0 alpha) x))
      (else
       (let loop ((k 1) (l0 (if (tensor? x) (tensor-ones-like x) 1.0)) (l1 (- (+ 1.0 alpha) x)))
         (if (>= k n)
             l1
             (let ((l2 (/ (- (* (+ (* 2.0 k) 1.0 alpha (- x)) l1)
                             (* (+ k alpha) l0))
                          (+ k 1.0))))
               (loop (+ k 1) l1 l2))))))))

(define (jacobi-p n alpha beta x)
  "Jacobi polynomial P_n^(alpha, beta)(x) via three-term recurrence."
  (let ((a (* 1.0 alpha)) (b (* 1.0 beta)))
    (cond
      ((= n 0) (if (tensor? x) (tensor-ones-like x) 1.0))
      ((= n 1) (+ (* 0.5 (- a b)) (* 0.5 (+ a b 2.0) x)))
      (else
       (let loop ((k 1)
                  (p0 (if (tensor? x) (tensor-ones-like x) 1.0))
                  (p1 (+ (* 0.5 (- a b)) (* 0.5 (+ a b 2.0) x))))
         (if (>= k n)
             p1
             (let* ((k1  (+ k 1.0))
                    (kab (+ (* 2.0 k) a b))
                    (c1  (* 2.0 k1 (+ k1 a b) kab))
                    (c2  (* (+ kab 1.0) (- (* a a) (* b b))))
                    (c3  (* kab (+ kab 1.0) (+ kab 2.0)))
                    (c4  (* 2.0 (+ k a) (+ k b) (+ kab 2.0)))
                    (p2  (/ (- (* (+ c2 (* c3 x)) p1) (* c4 p0)) c1)))
               (loop (+ k 1) p1 p2))))))))
