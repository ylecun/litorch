;; ============================================================================
;; packages/plot/backend.scm — Dual Rendering Backends (Qt 6 Canvas + Pure SVG)
;; ============================================================================
;;
;; Both backends share the exact same drawing methods (`clear!`, `line!`,
;; `polyline!`, `dashed-polyline!`, `rect!`, `circle!`, `polygon!`, `marker!`,
;; `text!`, `image-tensor!`, `clip-box!`) so `Figure` & `Axes` render identically
;; to:
;;   - Interactive Qt 6 Windows & high-DPI PNG/JPG (`QtPlotBackend`)
;;   - Standalone publication-quality vector SVG (`SvgPlotBackend` — zero Qt needed!)

(define (%plt-svg-escape s)
  (let ((n (string-length s)))
    (let lp ((i 0) (acc '()))
      (if (>= i n)
          (string-join (reverse acc) "")
          (let ((ch (string-ref s i)))
            (lp (+ i 1)
                (cons (cond ((eq? ch #\&) "&amp;")
                            ((eq? ch #\<) "&lt;")
                            ((eq? ch #\>) "&gt;")
                            ((eq? ch #\") "&quot;")
                            (else (substring s i (+ i 1))))
                      acc)))))))

(define (%plt-dash-pattern ls lw)
  "Return screen-space `(on-px . off-px)` list for Matplotlib linestyles `\"-\"`, `\"--\"`, `\":\"`, `\"-.\"`."
  (cond
    ((or (not ls) (string=? ls "-") (string=? ls "solid"))    #f)
    ((or (string=? ls "--") (string=? ls "dashed"))           (list (* 4.5 lw) (* 2.5 lw)))
    ((or (string=? ls ":")  (string=? ls "dotted"))           (list (* 1.2 lw) (* 2.2 lw)))
    ((or (string=? ls "-.") (string=? ls "dashdot"))          (list (* 5.0 lw) (* 2.0 lw) (* 1.3 lw) (* 2.0 lw)))
    (else #f)))

(define (%plt-emit-dashed-segs pts pattern draw-seg-fn)
  "Walk polyline `pts` and emit dashed sub-segments according to repeating `pattern`."
  (when (and (pair? pts) (pair? (cdr pts)))
    (let* ((pat  (list->vector pattern))
           (plen (vector-length pat)))
      (let loop ((ps pts) (pi 0) (rem (vector-ref pat 0)) (draw? #t))
        (when (pair? (cdr ps))
          (let* ((p0 (car ps)) (p1 (cadr ps))
                 (x0 (car p0)) (y0 (cadr p0))
                 (x1 (car p1)) (y1 (cadr p1))
                 (dx (- x1 x0)) (dy (- y1 y0))
                 (seglen (sqrt (+ (* dx dx) (* dy dy)))))
            (if (< seglen 1e-9)
                (loop (cdr ps) pi rem draw?)
                (let step ((t 0.0) (pidx pi) (r rem) (on? draw?))
                  (let ((left (- seglen t)))
                    (if (<= left r)
                        (begin
                          (when on?
                            (let ((sx (+ x0 (* (/ t seglen) dx)))
                                  (sy (+ y0 (* (/ t seglen) dy))))
                              (draw-seg-fn sx sy x1 y1)))
                          (loop (cdr ps) pidx (- r left) on?))
                        (let* ((tn (+ t r))
                               (sx (+ x0 (* (/ t seglen) dx)))
                               (sy (+ y0 (* (/ t seglen) dy)))
                               (ex (+ x0 (* (/ tn seglen) dx)))
                               (ey (+ y0 (* (/ tn seglen) dy)))
                               (nidx (modulo (+ pidx 1) plen)))
                          (when on? (draw-seg-fn sx sy ex ey))
                          (step tn nidx (vector-ref pat nidx) (not on?)))))))))))))

(define (%plt-draw-marker backend mk cx cy r fill-col edge-col lw)
  "Draw Matplotlib marker symbol (`o`, `s`, `^`, `v`, `D`, `+`, `x`, `*`, `.`) centered at `(cx, cy)`."
  (cond
    ((or (not mk) (string=? mk "none") (string=? mk "")) #f)
    ((string=? mk ".")
     (backend 'circle! cx cy (max 1.5 (* 0.45 r)) fill-col #f 0.0))
    ((string=? mk "o")
     (backend 'circle! cx cy r fill-col edge-col lw))
    ((string=? mk "s")
     (backend 'rect! (- cx r) (- cy r) (* 2.0 r) (* 2.0 r) fill-col edge-col lw))
    ((string=? mk "^")
     (let ((h (* 1.15 r)))
       (backend 'polygon! (list (list cx (- cy h)) (list (- cx h) (+ cy (* 0.8 r))) (list (+ cx h) (+ cy (* 0.8 r))))
                fill-col edge-col lw)))
    ((string=? mk "v")
     (let ((h (* 1.15 r)))
       (backend 'polygon! (list (list cx (+ cy h)) (list (- cx h) (- cy (* 0.8 r))) (list (+ cx h) (- cy (* 0.8 r))))
                fill-col edge-col lw)))
    ((string=? mk "D")
     (let ((h (* 1.15 r)))
       (backend 'polygon! (list (list cx (- cy h)) (list (+ cx h) cy) (list cx (+ cy h)) (list (- cx h) cy))
                fill-col edge-col lw)))
    ((string=? mk "+")
     (let ((col (or fill-col edge-col "#111827")))
       (backend 'line! (- cx r) cy (+ cx r) cy col (max 1.4 lw))
       (backend 'line! cx (- cy r) cx (+ cy r) col (max 1.4 lw))))
    ((string=? mk "x")
     (let ((col (or fill-col edge-col "#111827")) (d (* 0.85 r)))
       (backend 'line! (- cx d) (- cy d) (+ cx d) (+ cy d) col (max 1.4 lw))
       (backend 'line! (- cx d) (+ cy d) (+ cx d) (- cy d) col (max 1.4 lw))))
    ((string=? mk "*")
     (let ((col (or fill-col edge-col "#111827")) (d (* 0.78 r)))
       (backend 'line! (- cx r) cy (+ cx r) cy col (max 1.3 lw))
       (backend 'line! cx (- cy r) cx (+ cy r) col (max 1.3 lw))
       (backend 'line! (- cx d) (- cy d) (+ cx d) (+ cy d) col (max 1.2 lw))
       (backend 'line! (- cx d) (+ cy d) (+ cx d) (- cy d) col (max 1.2 lw))))
    (else
     (backend 'circle! cx cy r fill-col edge-col lw))))

;; ==================== 1. Qt 6 Canvas Backend ====================

(define-class QtPlotBackend ()
  "Antialiased Qt 6 `Canvas` rendering backend for interactive display and PNG/JPG export."
  (fields canvas width height)
  (constructor (w h . rest)
    (setq width w height h
          canvas (if (pair? rest) (car rest) (Canvas w h))))

  (method (clear! bg) (canvas 'clear bg))
  (method (line! x1 y1 x2 y2 col lw) (canvas 'draw-line x1 y1 x2 y2 col lw))
  (method (polyline! pts col lw ls)
    (let ((pat (%plt-dash-pattern ls lw)))
      (if pat
          (%plt-emit-dashed-segs pts pat (lambda (a b c d) (canvas 'draw-line a b c d col lw)))
          (when (and (pair? pts) (pair? (cdr pts)))
            (canvas 'draw-polyline pts col lw)))))
  (method (rect! x y w h fill stroke lw) (canvas 'draw-rect x y w h fill stroke lw))
  (method (circle! cx cy r fill stroke lw) (canvas 'draw-circle cx cy r fill stroke lw))
  (method (polygon! pts fill stroke lw) (canvas 'draw-polygon pts fill stroke lw))
  (method (marker! mk cx cy r fill edge lw) (%plt-draw-marker self mk cx cy r fill edge lw))
  (method (text! x y str col pt-size . rest)
    ;; Optional horizontal anchor `'left|'center|'right` estimated from char width
    (let* ((anchor (if (pair? rest) (car rest) 'left))
           (est-w  (* (string-length str) (* 0.56 pt-size)))
           (x0     (cond ((eq? anchor 'center) (- x (* 0.5 est-w)))
                         ((eq? anchor 'right)  (- x est-w))
                         (else x))))
      (canvas 'draw-text x0 y str col pt-size)))
  (method (image-tensor! rgb-tensor x y w h smooth?)
    (canvas 'draw-tensor rgb-tensor x y w h #f 0.0 1.0 smooth?))
  (method (save! path) (canvas 'save! path)))

;; ==================== 2. Pure Vector SVG Backend (Zero GUI Dependency!) ====================

(define-class SvgPlotBackend ()
  "Pure vector SVG rendering backend (zero Qt/GUI dependency — crisp publication-quality `.svg`!)."
  (fields width height (elems '()))
  (constructor (w h)
    (setq width w height h elems '()))

  (method (%emit! s) (setq elems (cons s elems)))

  (method (clear! bg)
    (let ((ca (%plt-hex->svg-color-and-alpha bg)))
      (self '%emit! (format "  <rect x=\"0\" y=\"0\" width=\"~a\" height=\"~a\" fill=\"~a\"/>" width height (car ca)))))

  (method (line! x1 y1 x2 y2 col lw)
    (let ((ca (%plt-hex->svg-color-and-alpha col)))
      (unless (string=? (car ca) "none")
        (self '%emit!
          (format "  <line x1=\"~a\" y1=\"~a\" x2=\"~a\" y2=\"~a\" stroke=\"~a\" stroke-opacity=\"~a\" stroke-width=\"~a\" stroke-linecap=\"round\"/>"
                  x1 y1 x2 y2 (car ca) (cdr ca) lw)))))

  (method (polyline! pts col lw ls)
    (when (and (pair? pts) (pair? (cdr pts)))
      (let* ((ca   (%plt-hex->svg-color-and-alpha col))
             (pat  (%plt-dash-pattern ls lw))
             (dash (if pat (format " stroke-dasharray=\"~a\"" (string-join (map (lambda (v) (format "~a" v)) pat) ",")) ""))
             (pstr (string-join (map (lambda (p) (format "~a,~a" (car p) (cadr p))) pts) " ")))
        (unless (string=? (car ca) "none")
          (self '%emit!
            (format "  <polyline fill=\"none\" stroke=\"~a\" stroke-opacity=\"~a\" stroke-width=\"~a\"~a stroke-linejoin=\"round\" stroke-linecap=\"round\" points=\"~a\"/>"
                    (car ca) (cdr ca) lw dash pstr))))))

  (method (rect! x y w h fill stroke lw)
    (let ((fa (%plt-hex->svg-color-and-alpha fill))
          (sa (%plt-hex->svg-color-and-alpha stroke)))
      (self '%emit!
        (format "  <rect x=\"~a\" y=\"~a\" width=\"~a\" height=\"~a\" fill=\"~a\" fill-opacity=\"~a\" stroke=\"~a\" stroke-opacity=\"~a\" stroke-width=\"~a\"/>"
                x y w h (car fa) (cdr fa) (car sa) (cdr sa) lw))))

  (method (circle! cx cy r fill stroke lw)
    (let ((fa (%plt-hex->svg-color-and-alpha fill))
          (sa (%plt-hex->svg-color-and-alpha stroke)))
      (self '%emit!
        (format "  <circle cx=\"~a\" cy=\"~a\" r=\"~a\" fill=\"~a\" fill-opacity=\"~a\" stroke=\"~a\" stroke-opacity=\"~a\" stroke-width=\"~a\"/>"
                cx cy r (car fa) (cdr fa) (car sa) (cdr sa) lw))))

  (method (polygon! pts fill stroke lw)
    (when (pair? pts)
      (let ((fa (%plt-hex->svg-color-and-alpha fill))
            (sa (%plt-hex->svg-color-and-alpha stroke))
            (pstr (string-join (map (lambda (p) (format "~a,~a" (car p) (cadr p))) pts) " ")))
        (self '%emit!
          (format "  <polygon fill=\"~a\" fill-opacity=\"~a\" stroke=\"~a\" stroke-opacity=\"~a\" stroke-width=\"~a\" points=\"~a\"/>"
                  (car fa) (cdr fa) (car sa) (cdr sa) lw pstr)))))

  (method (marker! mk cx cy r fill edge lw) (%plt-draw-marker self mk cx cy r fill edge lw))

  (method (text! x y str col pt-size . rest)
    (let* ((anchor (if (pair? rest) (car rest) 'left))
           (ta (cond ((eq? anchor 'center) "middle") ((eq? anchor 'right) "end") (else "start")))
           (ca (%plt-hex->svg-color-and-alpha col)))
      (self '%emit!
        (format "  <text x=\"~a\" y=\"~a\" fill=\"~a\" font-family=\"DejaVu Sans, Arial, sans-serif\" font-size=\"~a\" text-anchor=\"~a\">~a</text>"
                x y (car ca) (+ pt-size 1.5) ta (%plt-svg-escape str)))))

  (method (image-tensor! rgb-tensor x y w h _smooth?)
    ;; Render RGB tensor `[H, W, 3]` cleanly as crisp vector pixel cells in SVG
    (let* ((t  (tensor-to (rgb-tensor 'detach) 'float32))
           (sh (t 'shape)) (H (car sh)) (W (cadr sh))
           (cw (/ (* 1.0 w) W)) (ch (/ (* 1.0 h) H))
           (rows (t '->list)))
      (for* (r 0 H)
        (let ((row (list-ref rows r)))
          (for* (c 0 W)
            (let* ((px (list-ref row c))
                   (hx (string-append "#"
                                      (%plt-hex-byte (* 255.0 (car px)))
                                      (%plt-hex-byte (* 255.0 (cadr px)))
                                      (%plt-hex-byte (* 255.0 (caddr px))))))
              (self '%emit!
                (format "  <rect x=\"~a\" y=\"~a\" width=\"~a\" height=\"~a\" fill=\"~a\"/>"
                        (+ x (* c cw)) (+ y (* r ch)) (+ cw 0.35) (+ ch 0.35) hx))))))))

  (method (to-svg-string)
    (string-append
      (format "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"~a\" height=\"~a\" viewBox=\"0 0 ~a ~a\">\n"
              width height width height)
      (string-join (reverse elems) "\n")
      "\n</svg>\n"))

  (method (save! path)
    (write-file path (self 'to-svg-string))
    #t))
