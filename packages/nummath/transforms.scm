;; ============================================================================
;; packages/nummath/transforms.scm — DCT/DST, Wavelets, Hilbert, WHT & Radon
;; ============================================================================
;;
;; Provides:
;;   - `dct`, `idct` (orthonormal Type-II / Type-III DCT via FFT — differentiable!)
;;   - `dst`, `idst` (orthonormal Type-I DST — self-inverse, diagonalizes Dirichlet Laplacian!)
;;   - `fwht` (Fast Walsh-Hadamard Transform, O(N log N), normalized self-inverse)
;;   - `hilbert`, `analytic-envelope`, `instantaneous-freq` (Hilbert transform via FFT)
;;   - `dwt1d`, `idwt1d`, `wavedec`, `waverec` (1D multi-level DWT: `'haar`, `'db2`, `'db4`, `'db6`)
;;   - `dwt2d`, `idwt2d` (2D separable image wavelet transform!)
;;   - `cwt-morlet` (Continuous Morlet Wavelet scalogram)
;;   - `radon`, `iradon` (2D Radon transform & Filtered Backprojection CT reconstruction)

;; ==================== 1. Orthonormal DCT-II / IDCT-II & DST-I ====================

(define (dct x . rest)
  "Orthonormal Type-II Discrete Cosine Transform (DCT-II) of 1D tensor `x` via FFT (differentiable!)."
  (let* ((xt   (if (tensor? x) (tensor-to x 'float64) (tensor x 'dtype 'float64)))
         (n    (xt 'numel))
         ;; Symmetric mirror [x_0, ..., x_{n-1}, x_{n-1}, ..., x_0] -> length 2n
         (mir  (tensor-cat (list xt (tensor-flip xt '(0))) 0))
         (F    (fft-fft mir))
         (Fk   (F [0:n]))
         (k    (tensor-arange 0 n 1 'dtype 'float64))
         (ang  (* (- (/ PI (* 2.0 n))) k))
         (re   (tensor-real Fk))
         (im   (tensor-imag Fk))
         (raw  (- (* re (cos ang)) (* im (sin ang))))
         ;; Orthonormal scaling: k=0 by 1/(2*sqrt(n)), k>0 by 1/sqrt(2*n)
         (sc   (tensor-full (list n) (/ 1.0 (sqrt (* 2.0 n))) 'dtype 'float64)))
    (tensor-set! sc 0 (/ 1.0 (* 2.0 (sqrt (* 1.0 n)))))
    (* raw sc)))

(define (idct X . rest)
  "Orthonormal Type-III Inverse DCT (exact inverse of `dct`: `idct(dct(x)) == x`, differentiable!)."
  (let* ((Xt  (if (tensor? X) (tensor-to X 'float64) (tensor X 'dtype 'float64)))
         (n   (Xt 'numel))
         (sc  (tensor-full (list n) (sqrt (* 2.0 n)) 'dtype 'float64)))
    (tensor-set! sc 0 (sqrt (* 1.0 n)))
    (let* ((Xs  (* Xt sc))
           (k   (tensor-arange 0 n 1 'dtype 'float64))
           (ang (* (/ PI (* 2.0 n)) k))
           (re  (* Xs (cos ang)))
           (im  (* Xs (sin ang)))
           (z   (tensor-zeros (list n) 'dtype 'float64))
           ;; Pad to 2n so irfft/ifft recovers length-2n symmetric sequence
           (re2 (tensor-cat (list re z) 0))
           (im2 (tensor-cat (list im z) 0))
           (c   (tensor-complex re2 im2))
           (inv (tensor-real (fft-ifft c))))
      (* 2.0 (inv [0:n])))))

(define (dst x)
  "Orthonormal Type-I Discrete Sine Transform (DST-I) of 1D tensor `x` (self-inverse: `dst(dst(x)) == x`!)."
  (let* ((xt  (if (tensor? x) (tensor-to x 'float64) (tensor x 'dtype 'float64)))
         (n   (xt 'numel))
         (z   (tensor-zeros '(1) 'dtype 'float64))
         ;; Odd extension: [0, x_0..x_{n-1}, 0, -x_{n-1}..-x_0] of length 2*(n+1)
         (ext (tensor-cat (list z xt z (- (tensor-flip xt '(0)))) 0))
         (F   (fft-fft ext))
         (im  (- (* 0.5 (tensor-imag (F [1:(+ n 1)])))))
         (sc  (sqrt (/ 2.0 (+ n 1.0)))))
    (* sc im)))

(define (idst X)
  "Inverse Orthonormal DST-I (identical to `dst` since orthonormal DST-I is symmetric & involutory!)."
  (dst X))

;; ==================== 2. Fast Walsh-Hadamard Transform (`fwht`) ====================

(define (fwht x . rest)
  "Normalized Fast Walsh-Hadamard Transform (O(N log N), self-inverse!) on power-of-2 length tensor `x`."
  (let* ((xt (if (tensor? x) (tensor-to (x 'clone) 'float64) (tensor x 'dtype 'float64)))
         (n  (xt 'numel)))
    ;; Verify power of 2
    (let ((pow2? (let lp ((m n)) (cond ((= m 1) #t) ((or (< m 1) (not (= (modulo m 2) 0))) #f) (else (lp (quotient m 2)))))))
      (unless pow2? (error "fwht: length must be a power of 2, got" n)))
    (let loop ((h 1) (cur xt))
      (if (>= h n)
          (/ cur (sqrt (* 1.0 n)))
          (let* ((blk (cur 'reshape (list (quotient n (* 2 h)) 2 h)))
                 (a   (blk [: 0 :]))
                 (b   (blk [: 1 :]))
                 (nxt (tensor-stack (list (+ a b) (- a b)) 1)))
            (loop (* 2 h) (nxt 'reshape (list n))))))))

;; ==================== 3. Hilbert Transform & Analytic Signal ====================

(define (hilbert x)
  "Compute analytic signal `z(t) = x(t) + i * H{x}(t)` via FFT.
Returns complex tensor (use `tensor-real`, `tensor-imag`, `tensor-abs`, `tensor-angle`)."
  (let* ((xt (if (tensor? x) (tensor-to x 'float64) (tensor x 'dtype 'float64)))
         (n  (xt 'numel))
         (X  (fft-fft xt))
         (h  (tensor-zeros (list n) 'dtype 'float64)))
    (tensor-set! h 0 1.0)
    (if (= (modulo n 2) 0)
        (let ((half (quotient n 2)))
          (tensor-set! h half 1.0)
          (for* (k 1 half) (tensor-set! h k 2.0)))
        (let ((half (quotient (+ n 1) 2)))
          (for* (k 1 half) (tensor-set! h k 2.0))))
    (fft-ifft (* X h))))

(define (analytic-envelope x)
  "Instantaneous amplitude envelope `|hilbert(x)|` of real signal `x`."
  (tensor-abs (hilbert x)))

;; ==================== 4. Discrete Wavelet Transform (1D & 2D: Haar, db2, db4, db6) ====================

(define (%dwt-lowpass wavelet)
  "Return orthogonal scaling (low-pass) filter `h` (sum(h)=sqrt(2), sum(h^2)=1)."
  (cond
    ((eq? wavelet 'haar)
     (let ((s (/ 1.0 (sqrt 2.0)))) (list s s)))
    ((eq? wavelet 'db2)
     (let ((s (sqrt 3.0)) (d (* 4.0 (sqrt 2.0))))
       (list (/ (+ 1.0 s) d) (/ (+ 3.0 s) d) (/ (- 3.0 s) d) (/ (- 1.0 s) d))))
    ((eq? wavelet 'db4)
     (list 0.23037781330889650  0.71484657055291570  0.63088076792985890 -0.02798376941685985
          -0.18703481171909309  0.03084138183556076  0.03288301166688520 -0.01059740178506903))
    ((eq? wavelet 'db6)
     (list 0.11154074335010947  0.49462389039845306  0.75113390802109540  0.31525035170919763
          -0.22626469396543983 -0.12976686756726194  0.09750160558732304  0.02752286553030573
          -0.03158203931748603  0.00055384220116149  0.00477725751094551 -0.00107730108530848))
    (else (error "dwt: unsupported wavelet (use 'haar, 'db2, 'db4, 'db6):" wavelet))))

(define (%dwt-highpass h)
  ;; QMF relation: g[k] = (-1)^k * h[L - 1 - k]
  (let* ((L (length h)) (hv (list->vector h)))
    (let lp ((k 0) (acc '()))
      (if (>= k L)
          (reverse acc)
          (let ((sgn (if (= (modulo k 2) 0) 1.0 -1.0)))
            (lp (+ k 1) (cons (* sgn (vector-ref hv (- L 1 k))) acc)))))))

(define (dwt1d x . rest)
  "Single-level periodic 1D Discrete Wavelet Transform `(cons approx detail)` (wavelets: `'haar`, `'db2`, `'db4`, `'db6`).
Exact orthogonal perfect reconstruction (`idwt1d(dwt1d(x)) == x`)!"
  (let* ((wav (if (pair? rest) (car rest) 'db2))
         (xt  (if (tensor? x) (tensor-to x 'float64) (tensor x 'dtype 'float64)))
         (n   (xt 'numel))
         (h   (%dwt-lowpass wav))
         (g   (%dwt-highpass h))
         (L   (length h))
         (hv  (list->vector h))
         (gv  (list->vector g))
         (xv  (list->vector (xt '->list)))
         (m   (quotient n 2))
         (ca  (make-vector m 0.0))
         (cd  (make-vector m 0.0)))
    (when (not (= (modulo n 2) 0)) (error "dwt1d: requires even signal length, got" n))
    (for* (i 0 m)
      (let ((sa 0.0) (sd 0.0) (base (* 2 i)))
        (for* (k 0 L)
          (let ((val (vector-ref xv (modulo (+ base k) n))))
            (setq sa (+ sa (* (vector-ref hv k) val))
                  sd (+ sd (* (vector-ref gv k) val)))))
        (vector-set! ca i sa)
        (vector-set! cd i sd)))
    (cons (tensor (vector->list ca) 'dtype 'float64)
          (tensor (vector->list cd) 'dtype 'float64))))

(define (idwt1d approx detail . rest)
  "Single-level periodic Inverse 1D Discrete Wavelet Transform (exact inverse of `dwt1d`!)."
  (let* ((wav (if (pair? rest) (car rest) 'db2))
         (av  (list->vector ((tensor-to approx 'float64) '->list)))
         (dv  (list->vector ((tensor-to detail 'float64) '->list)))
         (m   (vector-length av))
         (n   (* 2 m))
         (h   (%dwt-lowpass wav))
         (g   (%dwt-highpass h))
         (L   (length h))
         (hv  (list->vector h))
         (gv  (list->vector g))
         (out (make-vector n 0.0)))
    ;; Adjoint (transpose) of the orthogonal analysis operator!
    (for* (i 0 m)
      (let ((ai (vector-ref av i)) (di (vector-ref dv i)) (base (* 2 i)))
        (for* (k 0 L)
          (let ((idx (modulo (+ base k) n)))
            (vector-set! out idx (+ (vector-ref out idx)
                                    (* (vector-ref hv k) ai)
                                    (* (vector-ref gv k) di)))))))
    (tensor (vector->list out) 'dtype 'float64)))

(define (wavedec x levels . rest)
  "Multi-level 1D wavelet decomposition: returns `(list cA_L cD_L ... cD_1)`."
  (let ((wav (if (pair? rest) (car rest) 'db2)))
    (let loop ((lvl 0) (cur x) (details '()))
      (if (>= lvl levels)
          (cons cur details)
          (let ((p (dwt1d cur wav)))
            (loop (+ lvl 1) (car p) (cons (cdr p) details)))))))

(define (waverec coeffs . rest)
  "Multi-level 1D wavelet reconstruction from `(list cA_L cD_L ... cD_1)`."
  (let ((wav (if (pair? rest) (car rest) 'db2)))
    (let loop ((cur (car coeffs)) (ds (cdr coeffs)))
      (if (null? ds)
          cur
          (loop (idwt1d cur (car ds) wav) (cdr ds))))))

(define (dwt2d img . rest)
  "Single-level separable 2D Discrete Wavelet Transform of `[H, W]` image tensor -> `(list LL LH HL HH)`."
  (let* ((wav (if (pair? rest) (car rest) 'haar))
         (M   (tensor-to img 'float64))
         (sh  (M 'shape))
         (H   (car sh)) (W (cadr sh))
         (row-L '()) (row-H '()))
    ;; 1D DWT along rows
    (for* (r 0 H)
      (let ((p (dwt1d (M [r :]) wav)))
        (setq row-L (cons (car p) row-L) row-H (cons (cdr p) row-H))))
    (let ((RL (tensor-stack (reverse row-L) 0))
          (RH (tensor-stack (reverse row-H) 0))
          (W2 (quotient W 2))
          (ll '()) (lh '()) (hl '()) (hh '()))
      ;; 1D DWT along columns
      (for* (c 0 W2)
        (let ((pl (dwt1d (RL [: c]) wav))
              (ph (dwt1d (RH [: c]) wav)))
          (setq ll (cons (car pl) ll) lh (cons (cdr pl) lh)
                hl (cons (car ph) hl) hh (cons (cdr ph) hh))))
      (list (tensor-stack (reverse ll) 1)
            (tensor-stack (reverse lh) 1)
            (tensor-stack (reverse hl) 1)
            (tensor-stack (reverse hh) 1)))))

(define (idwt2d subbands . rest)
  "Inverse 2D Discrete Wavelet Transform reconstructing `[H, W]` image from `(list LL LH HL HH)`."
  (let* ((wav (if (pair? rest) (car rest) 'haar))
         (LL (list-ref subbands 0)) (LH (list-ref subbands 1))
         (HL (list-ref subbands 2)) (HH (list-ref subbands 3))
         (W2 (cadr (LL 'shape)))
         (cL '()) (cH '()))
    (for* (c 0 W2)
      (setq cL (cons (idwt1d (LL [: c]) (LH [: c]) wav) cL)
            cH (cons (idwt1d (HL [: c]) (HH [: c]) wav) cH)))
    (let* ((RL (tensor-stack (reverse cL) 1))
           (RH (tensor-stack (reverse cH) 1))
           (H  (car (RL 'shape)))
           (rows '()))
      (for* (r 0 H)
        (setq rows (cons (idwt1d (RL [r :]) (RH [r :]) wav) rows)))
      (tensor-stack (reverse rows) 0))))

;; ==================== 5. Continuous Morlet Wavelet Scalogram & Radon CT Transform ====================

(define (cwt-morlet x scales . rest)
  "Continuous Morlet Wavelet Transform magnitude scalogram `[len(scales), N]` via FFT convolution!
Options: `'w0 6.0` (Morlet center frequency)."
  (let* ((w0  (if (and (pair? rest) (eq? (car rest) 'w0)) (cadr rest) 6.0))
         (xt  (if (tensor? x) (tensor-to x 'float64) (tensor x 'dtype 'float64)))
         (n   (xt 'numel))
         (X   (fft-fft xt))
         (scs (if (tensor? scales) (scales '->list) scales))
         ;; Angular frequencies omega_k for k=0..n-1
         (om  (tensor (let lp ((k 0) (a '()))
                        (if (>= k n)
                            (reverse a)
                            (let ((f (if (<= k (quotient n 2)) k (- k n))))
                              (lp (+ k 1) (cons (/ (* 2.0 PI f) n) a)))))
                      'dtype 'float64))
         (rows '()))
    (for-each
      (lambda (s)
        ;; Frequency-domain Morlet wavelet psi_hat(s*omega) = pi^(-1/4) * sqrt(s) * exp(-0.5*(s*omega - w0)^2) for omega > 0
        (let* ((sw   (* (* 1.0 s) om))
               (psi  (* (sqrt (* 1.0 s)) (exp (* -0.5 (* (- sw w0) (- sw w0))))))
               (mask (tensor-where (> om 0.0) psi (tensor-zeros-like psi)))
               (wt   (fft-ifft (* X mask))))
          (setq rows (cons (tensor-abs wt) rows))))
      scs)
    (tensor-stack (reverse rows) 0)))

(define (radon img theta-deg)
  "2D Radon transform (sinogram `[H, len(theta-deg)]`) of square `[H, H]` image tensor at angles `theta-deg` (degrees)."
  (let* ((M   (tensor-to img 'float64))
         (H   (car (M 'shape)))
         (mid (* 0.5 (- H 1.0)))
         (ths (if (tensor? theta-deg) (theta-deg '->list) theta-deg))
         (mv  (let ((v (make-vector (* H H) 0.0)) (lst (M '->list)))
                (for* (r 0 H)
                  (let ((row (list-ref lst r)))
                    (for* (c 0 H) (vector-set! v (+ (* r H) c) (list-ref row c)))))
                v))
         (cols '()))
    (define (sample r c)
      (let ((r0 (inexact->exact (floor r))) (c0 (inexact->exact (floor c))))
        (if (or (< r0 0) (< c0 0) (>= (+ r0 1) H) (>= (+ c0 1) H))
            0.0
            (let ((fr (- r r0)) (fc (- c c0))
                  (v00 (vector-ref mv (+ (* r0 H) c0)))
                  (v01 (vector-ref mv (+ (* r0 H) (+ c0 1))))
                  (v10 (vector-ref mv (+ (* (+ r0 1) H) c0)))
                  (v11 (vector-ref mv (+ (* (+ r0 1) H) (+ c0 1)))))
              (+ (* (- 1.0 fr) (- 1.0 fc) v00)
                 (* (- 1.0 fr) fc v01)
                 (* fr (- 1.0 fc) v10)
                 (* fr fc v11))))))
    (for-each
      (lambda (deg)
        (let* ((rad (* (/ PI 180.0) deg))
               (cs  (cos rad)) (sn (sin rad))
               (col (make-vector H 0.0)))
          (for* (s 0 H)
            (let ((ds (- s mid)) (sum 0.0))
              (for* (t 0 H)
                (let* ((dt (- t mid))
                       (x  (+ mid (- (* ds cs) (* dt sn))))
                       (y  (+ mid (+ (* ds sn) (* dt cs)))))
                  (setq sum (+ sum (sample y x)))))
              (vector-set! col s sum)))
          (setq cols (cons (tensor (vector->list col) 'dtype 'float64) cols))))
      ths)
    (tensor-stack (reverse cols) 1)))

(define (iradon sinogram theta-deg)
  "Filtered Backprojection (Ram-Lak ramp filter) inverse Radon CT reconstruction `[H, H]` from sinogram `[H, A]`!"
  (let* ((S   (tensor-to sinogram 'float64))
         (sh  (S 'shape))
         (H   (car sh)) (A (cadr sh))
         (mid (* 0.5 (- H 1.0)))
         (ths (if (tensor? theta-deg) (theta-deg '->list) theta-deg))
         ;; Ramp filter in frequency domain
         (ramp (tensor (let lp ((k 0) (acc '()))
                         (if (>= k H)
                             (reverse acc)
                             (let ((f (if (<= k (quotient H 2)) k (- H k))))
                               (lp (+ k 1) (cons (/ (* 2.0 f) (* 1.0 H)) acc)))))
                       'dtype 'float64))
         (filt-cols '()))
    (for* (j 0 A)
      (let* ((proj (S [: j]))
             (fp   (tensor-real (fft-ifft (* (fft-fft proj) ramp)))))
        (setq filt-cols (cons (list->vector (fp '->list)) filt-cols))))
    (let* ((fvs (list->vector (reverse filt-cols)))
           (rec (tensor-zeros (list H H) 'dtype 'float64))
           (sc  (/ PI (* 2.0 A))))
      (for* (r 0 H)
        (let ((dy (- r mid)))
          (for* (c 0 H)
            (let ((dx (- c mid)) (acc 0.0))
              (for* (j 0 A)
                (let* ((rad (* (/ PI 180.0) (list-ref ths j)))
                       (s   (+ mid (* dx (cos rad)) (* dy (sin rad))))
                       (s0  (inexact->exact (floor s))))
                  (when (and (>= s0 0) (< (+ s0 1) H))
                    (let* ((fs (- s s0))
                           (fv (vector-ref fvs j)))
                      (setq acc (+ acc (* (- 1.0 fs) (vector-ref fv s0))
                                       (* fs (vector-ref fv (+ s0 1)))))))))
              (tensor-set! rec r c (* sc acc))))))
      rec)))
