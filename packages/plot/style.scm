;; ============================================================================
;; packages/plot/style.scm — Matplotlib Styles, Colors, Colormaps & Format Parser
;; ============================================================================

(define %plt-pi 3.14159265358979323846)

;; Matplotlib Tableau-10 default color cycle
(define *plot-color-cycle*
  (vector "#1f77b4" "#ff7f0e" "#2ca02c" "#d62728" "#9467bd"
          "#8c564b" "#e377c2" "#7f7f7f" "#bcbd22" "#17becf"))

(define %plt-named-colors
  '(("b" . "#1f77b4") ("blue" . "#1f77b4") ("tab:blue" . "#1f77b4")
    ("g" . "#2ca02c") ("green" . "#2ca02c") ("tab:green" . "#2ca02c")
    ("r" . "#d62728") ("red" . "#d62728") ("tab:red" . "#d62728")
    ("c" . "#17becf") ("cyan" . "#17becf") ("tab:cyan" . "#17becf")
    ("m" . "#e377c2") ("magenta" . "#d946ef") ("tab:pink" . "#e377c2")
    ("y" . "#bcbd22") ("yellow" . "#eab308") ("tab:olive" . "#bcbd22")
    ("k" . "#111827") ("black" . "#111827")
    ("w" . "#ffffff") ("white" . "#ffffff")
    ("orange" . "#ff7f0e") ("tab:orange" . "#ff7f0e")
    ("purple" . "#9467bd") ("tab:purple" . "#9467bd")
    ("brown" . "#8c564b") ("tab:brown" . "#8c564b")
    ("gray" . "#7f7f7f") ("grey" . "#7f7f7f") ("tab:gray" . "#7f7f7f")
    ("gold" . "#f59e0b") ("coral" . "#fb7185") ("teal" . "#14b8a6")
    ("navy" . "#1e3a8a") ("crimson" . "#dc2626") ("lime" . "#65a30d")
    ("none" . "transparent") ("transparent" . "transparent")))

(define (%plt-hex-byte n)
  (let* ((v  (min 255 (max 0 (inexact->exact (round n)))))
         (hi (quotient v 16)) (lo (modulo v 16))
         (dg "0123456789abcdef"))
    (string-append (substring dg hi (+ hi 1)) (substring dg lo (+ lo 1)))))

(define (%plt-hex-val ch)
  (let ((hit (assoc ch '((#\0 . 0) (#\1 . 1) (#\2 . 2) (#\3 . 3) (#\4 . 4)
                         (#\5 . 5) (#\6 . 6) (#\7 . 7) (#\8 . 8) (#\9 . 9)
                         (#\a . 10) (#\b . 11) (#\c . 12) (#\d . 13) (#\e . 14) (#\f . 15)
                         (#\A . 10) (#\B . 11) (#\C . 12) (#\D . 13) (#\E . 14) (#\F . 15)))))
    (if hit (cdr hit) 0)))

(define (%plt-parse-hex-rgb hex)
  "Parse `#rrggbb` -> `(list r g b)` in 0..255."
  (if (and (string? hex) (= (string-length hex) 7) (eq? (string-ref hex 0) #\#))
      (list (+ (* 16 (%plt-hex-val (string-ref hex 1))) (%plt-hex-val (string-ref hex 2)))
            (+ (* 16 (%plt-hex-val (string-ref hex 3))) (%plt-hex-val (string-ref hex 4)))
            (+ (* 16 (%plt-hex-val (string-ref hex 5))) (%plt-hex-val (string-ref hex 6))))
      '(31 119 180)))

(define (resolve-color col . rest)
  "Resolve Matplotlib color string/symbol/list (e.g. \"r\", \"tab:blue\", \"#38bdf8\", '(255 0 0)) to `#rrggbb` (or `#aarrggbb` with alpha)."
  (let* ((alpha (if (pair? rest) (* 1.0 (car rest)) 1.0))
         (base
           (cond
             ((not col) #f)
             ((symbol? col) (resolve-color (symbol->string col)))
             ((list? col)
              (string-append "#" (%plt-hex-byte (car col)) (%plt-hex-byte (cadr col)) (%plt-hex-byte (caddr col))))
             ((string? col)
              (let ((hit (assoc col %plt-named-colors)))
                (if hit (cdr hit) col)))
             (else "#1f77b4"))))
    (cond
      ((or (not base) (string=? base "transparent")) #f)
      ((and (< alpha 0.999) (= (string-length base) 7) (eq? (string-ref base 0) #\#))
       (string-append "#" (%plt-hex-byte (* 255.0 alpha)) (substring base 1 7)))
      (else base))))

(define (%plt-hex->svg-color-and-alpha col)
  "Convert `#rrggbb` or `#aarrggbb` or `#f` to `(cons svg-hex opacity-float)`."
  (cond
    ((not col) (cons "none" 0.0))
    ((and (string? col) (= (string-length col) 9) (eq? (string-ref col 0) #\#))
     (let ((a (+ (* 16 (%plt-hex-val (string-ref col 1))) (%plt-hex-val (string-ref col 2)))))
       (cons (string-append "#" (substring col 3 9)) (/ (* 1.0 a) 255.0))))
    (else (cons col 1.0))))

;; ==================== Styles / Themes ====================

(define (%plt-make-style fig-bg ax-bg fg grid-col spine-col tick-col legend-bg legend-edge grid-default?)
  (let ((d (make-dict)))
    (dict-set! d 'fig-bg      fig-bg)
    (dict-set! d 'ax-bg       ax-bg)
    (dict-set! d 'fg          fg)
    (dict-set! d 'grid-col    grid-col)
    (dict-set! d 'spine-col   spine-col)
    (dict-set! d 'tick-col    tick-col)
    (dict-set! d 'legend-bg   legend-bg)
    (dict-set! d 'legend-edge legend-edge)
    (dict-set! d 'grid?       grid-default?)
    d))

(define *plot-styles*
  (let ((d (make-dict)))
    (dict-set! d 'default  (%plt-make-style "#ffffff" "#ffffff" "#111827" "#d1d5db" "#374151" "#374151" "#f0ffffff" "#cbd5e1" #t))
    (dict-set! d 'classic  (%plt-make-style "#ffffff" "#ffffff" "#000000" "#cccccc" "#000000" "#000000" "#f0ffffff" "#000000" #f))
    (dict-set! d 'seaborn  (%plt-make-style "#ffffff" "#eaeaf2" "#1f2937" "#ffffff" "#d1d5db" "#374151" "#e8ffffff" "#cbd5e1" #t))
    (dict-set! d 'ggplot   (%plt-make-style "#ffffff" "#e5e5e5" "#222222" "#ffffff" "#ffffff" "#555555" "#e8ffffff" "#cccccc" #t))
    (dict-set! d 'dark     (%plt-make-style "#0f172a" "#111827" "#f1f5f9" "#1e293b" "#475569" "#cbd5e1" "#e00f172a" "#334155" #t))
    (dict-set! d 'dark_background (dict-ref d 'dark))
    d))

(define *current-plot-style* 'default)

(define (use-style name)
  "Select global Matplotlib-style theme: `'default`, `'seaborn`, `'ggplot`, `'dark` (`'dark_background`), or `'classic`."
  (let ((sym (if (string? name) (string->symbol name) name)))
    (unless (dict-has? *plot-styles* sym)
      (error "use-style: unknown style (expected 'default, 'seaborn, 'ggplot, 'dark, 'classic):" sym))
    (setq *current-plot-style* sym)
    sym))

(define (%plt-get-style name)
  (let ((sym (if name (if (string? name) (string->symbol name) name) *current-plot-style*)))
    (dict-ref *plot-styles* sym (dict-ref *plot-styles* 'default))))

;; ==================== Matplotlib Format String Parser (`"r--"`, `"bo-"`, `"g:^"`) ====================

(define (%plt-str-contains? s sub)
  (let ((ns (string-length s)) (nu (string-length sub)))
    (let lp ((i 0))
      (cond ((> (+ i nu) ns) #f)
            ((string=? (substring s i (+ i nu)) sub) #t)
            (else (lp (+ i 1)))))))

(define (parse-fmt fmt)
  "Parse Matplotlib format string (e.g. `\"r--\"`, `\"bo-\"`, `\"g:^\"`, `\"k-.\"`) -> dict `'color`, `'linestyle`, `'marker`."
  (let ((col #f) (ls #f) (mk #f) (s fmt))
    ;; Extract multi-char linestyles first so `--` / `-.` aren't confused with `-`
    (cond
      ((%plt-str-contains? s "--") (setq ls "--"))
      ((%plt-str-contains? s "-.") (setq ls "-."))
      ((%plt-str-contains? s ":")  (setq ls ":"))
      ((%plt-str-contains? s "-")  (setq ls "-")))
    ;; Scan single chars for color & marker
    (let ((n (string-length s)))
      (for* (i 0 n)
        (let ((ch (string-ref s i)))
          (cond
            ((memq ch '(#\b #\g #\r #\c #\m #\y #\k #\w))
             (setq col (resolve-color (substring s i (+ i 1)))))
            ((memq ch '(#\o #\s #\^ #\v #\D #\+ #\x #\* #\.))
             (unless (and (eq? ch #\.) (> i 0) (eq? (string-ref s (- i 1)) #\-))
               (setq mk (substring s i (+ i 1)))))))))
    ;; If marker specified without explicit linestyle, Matplotlib defaults to no connecting line!
    (when (and mk (not ls)) (setq ls "none"))
    (unless ls (setq ls "-"))
    (let ((d (make-dict)))
      (dict-set! d 'color col)
      (dict-set! d 'linestyle ls)
      (dict-set! d 'marker mk)
      d)))

;; ==================== Colormaps (Scalar & Vectorized PyTorch Tensor) ====================

(define (%plt-lerp-lut t stops)
  ;; stops: vector of `(r g b)` triples in [0, 1]
  (let* ((u  (min 1.0 (max 0.0 (* 1.0 t))))
         (m  (- (vector-length stops) 1))
         (x  (* u m))
         (i  (min (- m 1) (max 0 (inexact->exact (floor x)))))
         (f  (- x i))
         (c0 (vector-ref stops i))
         (c1 (vector-ref stops (+ i 1))))
    (list (+ (* (- 1.0 f) (car c0))   (* f (car c1)))
          (+ (* (- 1.0 f) (cadr c0))  (* f (cadr c1)))
          (+ (* (- 1.0 f) (caddr c0)) (* f (caddr c1))))))

(define %plt-cmaps
  (let ((d (make-dict)))
    (dict-set! d 'viridis
      (vector '(0.267 0.005 0.329) '(0.282 0.141 0.458) '(0.254 0.265 0.530)
              '(0.207 0.372 0.553) '(0.164 0.471 0.558) '(0.128 0.567 0.551)
              '(0.208 0.719 0.473) '(0.565 0.843 0.263) '(0.993 0.906 0.144)))
    (dict-set! d 'plasma
      (vector '(0.050 0.030 0.528) '(0.295 0.012 0.615) '(0.495 0.012 0.658)
              '(0.660 0.132 0.589) '(0.798 0.280 0.470) '(0.899 0.422 0.362)
              '(0.973 0.580 0.254) '(0.992 0.764 0.161) '(0.940 0.975 0.131)))
    (dict-set! d 'inferno
      (vector '(0.001 0.000 0.014) '(0.142 0.047 0.310) '(0.341 0.063 0.429)
              '(0.541 0.134 0.415) '(0.735 0.216 0.330) '(0.891 0.348 0.202)
              '(0.978 0.557 0.035) '(0.988 0.798 0.204) '(0.988 0.998 0.645)))
    (dict-set! d 'magma
      (vector '(0.001 0.000 0.014) '(0.114 0.065 0.276) '(0.316 0.071 0.485)
              '(0.508 0.145 0.506) '(0.716 0.215 0.475) '(0.904 0.320 0.388)
              '(0.987 0.535 0.382) '(0.997 0.768 0.535) '(0.987 0.991 0.750)))
    (dict-set! d 'coolwarm
      (vector '(0.230 0.299 0.754) '(0.384 0.510 0.918) '(0.612 0.729 0.988)
              '(0.865 0.865 0.865) '(0.957 0.680 0.562) '(0.864 0.367 0.298)
              '(0.706 0.016 0.150)))
    (dict-set! d 'rdbu
      (vector '(0.404 0.000 0.122) '(0.698 0.094 0.169) '(0.957 0.647 0.510)
              '(0.969 0.969 0.969) '(0.573 0.773 0.871) '(0.129 0.400 0.675)
              '(0.020 0.188 0.380)))
    (dict-set! d 'hot
      (vector '(0.04 0.0 0.0) '(0.55 0.0 0.0) '(1.0 0.15 0.0)
              '(1.0 0.65 0.0) '(1.0 1.0 0.3) '(1.0 1.0 1.0)))
    (dict-set! d 'gray
      (vector '(0.0 0.0 0.0) '(1.0 1.0 1.0)))
    (dict-set! d 'jet
      (vector '(0.0 0.0 0.5) '(0.0 0.0 1.0) '(0.0 0.8 1.0)
              '(0.5 1.0 0.5) '(1.0 0.8 0.0) '(1.0 0.0 0.0) '(0.5 0.0 0.0)))
    d))

(define (cmap-hex val cmap-name)
  "Map normalized scalar `val in [0, 1]` through colormap (`'viridis`, `'plasma`, `'inferno`, `'magma`, `'coolwarm`, `'rdbu`, `'hot`, `'gray`, `'jet`) -> `#rrggbb`."
  (let* ((sym   (if (string? cmap-name) (string->symbol cmap-name) (or cmap-name 'viridis)))
         (stops (dict-ref %plt-cmaps sym (dict-ref %plt-cmaps 'viridis)))
         (rgb   (%plt-lerp-lut val stops)))
    (string-append "#"
                   (%plt-hex-byte (* 255.0 (car rgb)))
                   (%plt-hex-byte (* 255.0 (cadr rgb)))
                   (%plt-hex-byte (* 255.0 (caddr rgb))))))

(define (cmap-tensor field01 cmap-name)
  "Vectorized colormap LUT mapping `[H, W]` float tensor in `[0, 1]` -> `[H, W, 3]` float32 RGB tensor."
  (let* ((sym   (if (string? cmap-name) (string->symbol cmap-name) (or cmap-name 'viridis)))
         (stops (dict-ref %plt-cmaps sym (dict-ref %plt-cmaps 'viridis)))
         ;; Build 256-entry RGB lookup table tensor [256, 3] once per call (super fast!)
         (lut   (tensor (let lp ((i 0) (acc '()))
                          (if (>= i 256)
                              (reverse acc)
                              (lp (+ i 1) (cons (%plt-lerp-lut (/ (* 1.0 i) 255.0) stops) acc))))
                        'dtype 'float32))
         (t     (tensor-clamp (tensor-to field01 'float32) 0.0 1.0))
         (sh    (t 'shape)) (H (car sh)) (W (cadr sh))
         (idx   (tensor-to (tensor-clamp (tensor-round (* t 255.0)) 0.0 255.0) 'int64))
         (flat  (tensor-index-select lut 0 (idx 'reshape (list (* H W))))))
    (flat 'reshape (list H W 3))))

;; ==================== Nice Ticks & Number Formatting ====================

(define (%plt-nice-num range round?)
  (let* ((expv (floor (/ (log (max 1e-30 (abs range))) (log 10.0))))
         (f    (/ range (expt 10.0 expv)))
         (nf   (if round?
                   (cond ((< f 1.5) 1.0) ((< f 3.0) 2.0) ((< f 7.0) 5.0) (else 10.0))
                   (cond ((<= f 1.0) 1.0) ((<= f 2.0) 2.0) ((<= f 5.0) 5.0) (else 10.0)))))
    (* nf (expt 10.0 expv))))

(define (nice-ticks lo hi . rest)
  "Compute clean Heckbert tick values within `[lo, hi]` (optional target count, default 6)."
  (let* ((ntick (if (pair? rest) (car rest) 6))
         (a (* 1.0 lo)) (b (* 1.0 hi)))
    (if (<= (abs (- b a)) 1e-15)
        (list a)
        (let* ((rng   (%plt-nice-num (- b a) #f))
               (step  (%plt-nice-num (/ rng (max 1 (- ntick 1))) #t))
               (start (* (ceiling (/ (- a (* 1e-9 step)) step)) step))
               (stop  (+ b (* 1e-9 step))))
          (let loop ((v start) (acc '()) (guard 0))
            (if (or (> v stop) (>= guard 30))
                (reverse acc)
                (let ((clean (if (< (abs v) (* 1e-11 step)) 0.0 v)))
                  (loop (+ v step) (cons clean acc) (+ guard 1)))))))))

(define (log-ticks lo hi)
  "Compute clean `10^k` logarithmic ticks within `[lo, hi]` (`lo > 0`)."
  (let* ((e0 (inexact->exact (ceiling (- (/ (log (max 1e-30 lo)) (log 10.0)) 1e-9))))
         (e1 (inexact->exact (floor   (+ (/ (log (max 1e-30 hi)) (log 10.0)) 1e-9))))
         (step (max 1 (quotient (- e1 e0) 6))))
    (let loop ((e e0) (acc '()))
      (if (> e e1)
          (if (null? acc) (list lo hi) (reverse acc))
          (loop (+ e step) (cons (expt 10.0 e) acc))))))

(define (format-tick v . rest)
  "Format numeric tick value cleanly (suppressing `-0.0` and trailing `.0` noise)."
  (let ((log? (and (pair? rest) (car rest)))
        (x    (* 1.0 v)))
    (cond
      ((< (abs x) 1e-12) "0")
      (log?
       (let ((e (round (/ (log (abs x)) (log 10.0)))))
         (if (< (abs (- (abs x) (expt 10.0 e))) (* 1e-6 (expt 10.0 e)))
             (format "1e~a" (inexact->exact e))
             (format "~a" (/ (round (* x 100.0)) 100.0)))))
      ((or (>= (abs x) 1e5) (< (abs x) 1e-3))
       (let* ((e (inexact->exact (floor (/ (log (abs x)) (log 10.0)))))
              (m (/ (round (* (/ x (expt 10.0 e)) 100.0)) 100.0)))
         (format "~ae~a" m e)))
      (else
       (let ((r (/ (round (* x 1000.0)) 1000.0)))
         (if (< (abs (- r (round r))) 1e-9)
             (format "~a" (inexact->exact (round r)))
             (format "~a" r)))))))

;; ==================== Data Conversion Helpers ====================

(define (%plt-to-list x)
  "Convert PyTorch Tensor (auto-detached), vector, or list into flat Scheme list of float64 numbers."
  (cond
    ((tensor? x)
     (let* ((cpu  ((x 'detach) 'to 'cpu))
            (vals (tensor-to (cpu 'reshape (list (x 'numel))) 'float64)))
       (vals '->list)))
    ((vector? x) (map (lambda (v) (* 1.0 v)) (vector->list x)))
    ((list? x)   (map (lambda (v) (* 1.0 v)) x))
    (else        (list (* 1.0 x)))))

(define (%plt-to-2d-tensor x)
  "Convert 2D list or tensor to detached float64 tensor."
  (if (tensor? x)
      (tensor-to ((x 'detach) 'to 'cpu) 'float64)
      (tensor x 'dtype 'float64)))

(define (%plt-parse-kw opts)
  "Parse alternating `'key val` options into a dict."
  (let ((d (make-dict)))
    (let lp ((xs opts))
      (when (and (pair? xs) (pair? (cdr xs)))
        (dict-set! d (car xs) (cadr xs))
        (lp (cddr xs))))
    d))
