;; examples/graphics/opencsg_demo.scm — Interactive Parametric 3D CAD & OpenCSG Studio
;;
;; Demonstrates programmatic 3D solid modeling with OpenCSG 1.8.2 (`lib/opencsg.scm`):
;;   1. Classic CSG Widget — (Cube ∩ Sphere) \ (3 orthogonal drilled cylinders)
;;   2. Parametric Spur Gear Flange — polar-array teeth, chamfered hub, bolt-circle holes & keyway
;;   3. Twisted Star Chalice — twisted linear extrusion + hollowed interior + lathe rim
;;   4. Perforated Torus Cage — concave torus (convexity=2) with radial cutouts & cross ring
;;
;; Interactive Controls:
;;   - Left-drag: Orbit camera | Right-drag / Shift+drag: Pan | Wheel: Zoom
;;   - Solid selector, OpenCSG algorithm (`automatic`/`goldfeather`/`scs`), hole/parameter slider,
;;     auto-spin, wireframe, and one-click Binary STL export!
;;
;; Run:
;;   ./litorch examples/graphics/opencsg_demo.scm                ; interactive Qt 6 OpenCSG studio
;;   QT_QPA_PLATFORM=offscreen ./litorch examples/graphics/opencsg_demo.scm --smoke-test

(import "opencsg")

(define *smoke?* (and (member "--smoke-test" *args*) #t))
(define *repl?*  (and (member "--repl" *args*) #t))

;; ==================== 4 Parametric 3D Solid Generators ====================

;; 1. Iconic CSG Widget: (Cube ∩ Sphere) \ (CylX ∪ CylY ∪ CylZ)
(define (make-csg-widget hole-r)
  (let ((cyl (csg-cylinder hole-r 3.0 'segments 32)))
    (csg-difference
      (csg-intersection
        (csg-cube 2.0 'color '(0.24 0.62 0.94))
        (csg-sphere 1.34 'segments 32 'rings 20 'color '(0.95 0.72 0.24)))
      (csg-color 0.92 0.34 0.32 cyl)
      (csg-color 0.30 0.84 0.48 (csg-rotate 90 0 0 cyl))
      (csg-color 0.74 0.44 0.94 (csg-rotate 0 0 90 cyl)))))

;; 2. Parametric Mechanical Spur Gear & Mounting Flange
(define (make-parametric-gear bore-r)
  (let* ((n-teeth 14)
         (outer-r 1.45)
         (tooth   (csg-cube '(0.36 0.416 0.18) 'color '(0.88 0.62 0.22)))
         (teeth   (csg-polar-array n-teeth outer-r tooth 'axis 'y 'rotate-items? #t))
         (body    (csg-union
                    (csg-cylinder 1.38 0.42 'segments 40 'color '(0.76 0.79 0.84))
                    teeth
                    (csg-translate 0.0 0.28 0.0
                      (csg-cylinder 0.78 0.62 0.30 'segments 32 'color '(0.58 0.66 0.78)))))
         (bolts   (csg-polar-array 6 0.98
                    (csg-cylinder 0.14 1.2 'segments 18 'color '(0.90 0.38 0.32))
                    'axis 'y 'rotate-items? #f))
         (bore    (csg-cylinder bore-r 1.8 'segments 28 'color '(0.30 0.75 0.88)))
         (keyway  (csg-translate bore-r 0.0 0.0
                    (csg-cube '(0.20 1.8 0.16) 'color '(0.95 0.80 0.25)))))
    (csg-difference body bolts bore keyway)))

;; 3. Twisted Star Chalice (Linear Extrude + Lathe + Boolean Hollow)
(define (make-twisted-chalice twist-deg)
  (let* ((star-poly (let loop ((i 0) (acc '()))
                      (if (>= i 12) (reverse acc)
                          (let* ((a (* 2.0 *csg-pi* (/ (* 1.0 i) 12)))
                                 (r (if (= (modulo i 2) 0) 1.05 0.62)))
                            (loop (+ i 1) (cons (list (* r (cos a)) (* r (sin a))) acc))))))
         (outer (csg-extrude-linear star-poly 2.2 'twist twist-deg 'slices 18 'scale 1.15
                                    'color '(0.26 0.76 0.72)))
         (rim   (csg-extrude-rotate '((0.75 0.95) (1.22 0.95) (1.22 1.15) (0.75 1.15))
                                    'segments 32 'color '(0.96 0.76 0.28)))
         (base  (csg-translate 0.0 -1.15 0.0
                  (csg-cylinder 1.15 0.85 0.28 'segments 32 'color '(0.96 0.76 0.28))))
         (inner (csg-translate 0.0 0.18 0.0
                  (csg-cylinder 0.46 0.76 2.2 'segments 28 'color '(0.88 0.36 0.42)))))
    (csg-difference (csg-union outer rim base) inner)))

;; 4. Perforated Torus Cage (Concave Primitives -> Goldfeather)
(define (make-torus-cage hole-r)
  (let* ((t1    (csg-torus 1.15 0.38 'major-seg 36 'minor-seg 18 'color '(0.85 0.42 0.72)))
         (t2    (csg-rotate 90 0 0 (csg-torus 1.15 0.32 'major-seg 36 'minor-seg 18 'color '(0.32 0.72 0.95))))
         (hub   (csg-sphere 0.65 'segments 24 'rings 16 'color '(0.95 0.75 0.28)))
         (holes (csg-polar-array 8 1.15
                  (csg-cylinder hole-r 1.2 'segments 18 'color '(0.22 0.88 0.56))
                  'axis 'y 'rotate-items? #f))
         (core  (csg-cylinder (* 0.75 hole-r) 3.0 'segments 24 'color '(0.92 0.35 0.32))))
    (csg-difference (csg-union t1 t2 hub) holes core)))

;; ==================== Build Interactive Qt 6 Studio ====================

(define *current-idx* 0)
(define *param-val*   55)  ; slider 20..85
(define *spinning?*   #t)

(define (build-active-solid)
  (let ((p (/ *param-val* 100.0)))
    (case *current-idx*
      ((0) (make-csg-widget p))
      ((1) (make-parametric-gear (* 0.65 p)))
      ((2) (make-twisted-chalice (* 140.0 p)))
      (else (make-torus-cage (* 0.42 p))))))

(define win    (Window (format "LiTorch OpenCSG CAD Studio (~a)" (opencsg-version)) 1040 720))
(define root   (VBox))
(define viewer (CSGViewer (build-active-solid)))
(viewer.set-camera! 0.68 0.44 4.8 0.0 0.0 0.0)

(define bar1     (HBox))
(define cb-solid (ComboBox "1. Classic CSG Widget"
                           "2. Parametric Spur Gear"
                           "3. Twisted Star Chalice"
                           "4. Perforated Torus Cage"))
(define cb-algo  (ComboBox "Algorithm: Automatic" "Algorithm: Goldfeather" "Algorithm: SCS"))
(define lbl-p    (Label "Param: 0.55"))
(define sld-p    (Slider 20 85 55))
(define chk-spin (CheckBox "Auto-Spin"))
(chk-spin.set-checked! #t)
(define chk-wire (CheckBox "Wireframe"))
(define btn-stl  (Button "Export STL"))
(define lbl-stat (Label ""))

(define (refresh-solid!)
  (viewer.set-solid! (build-active-solid))
  (let ((st (viewer.stats)))
    (lbl-stat.set-text!
      (format "~a | products=~a | primitives=~a | triangles=~a | algo=~a"
              (opencsg-version) st.products st.primitives st.triangles st.algorithm))))

(cb-solid.on-change
  (lambda (idx text)
    (setq *current-idx* idx)
    (refresh-solid!)))

(cb-algo.on-change
  (lambda (idx text)
    (viewer.set-algorithm! (list-ref '(automatic goldfeather scs) idx))
    (refresh-solid!)))

(sld-p.on-change
  (lambda (v)
    (setq *param-val* v)
    (lbl-p.set-text! (format "Param: ~a" (/ (round (* 1.0 v)) 100.0)))
    (refresh-solid!)))

(chk-spin.on-toggle (lambda (on?) (setq *spinning?* on?)))
(chk-wire.on-toggle (lambda (on?) (viewer.set-wireframe! on?)))

(btn-stl.on-click
  (lambda ()
    (let* ((path "/tmp/litorch_opencsg_export.stl")
           (ntri (viewer.export-stl! path 44)))
      (lbl-stat.set-text! (format "Exported ~a (~a triangles)!" path ntri))
      (println (format "[OpenCSG] Exported binary STL: ~a (~a triangles)" path ntri)))))

(bar1.add cb-solid)
(bar1.add cb-algo)
(bar1.add lbl-p)
(bar1.add sld-p)
(bar1.add chk-spin)
(bar1.add chk-wire)
(bar1.add btn-stl)

(root.add bar1)
(root.add viewer 1)
(root.add lbl-stat)
(win.set-layout! root)
(refresh-solid!)

(define spin-timer (Timer))
(spin-timer.on-timeout (lambda () (when *spinning?* (viewer.orbit-delta! 0.015))))

(if *smoke?*
    (begin
      (for (i 0 3)
        (setq *current-idx* i)
        (refresh-solid!)
        (let ((png (format "/tmp/opencsg_solid_~a.png" i)))
          (viewer.save! png 320 240)
          (println (format "Rendered solid #~a -> ~a (~a)" i png (viewer.stats)))))
      (setq *current-idx* 0)
      (refresh-solid!)
      (let ((ntri (viewer.export-stl! "/tmp/opencsg_widget.stl" 32)))
        (println (format "Exported /tmp/opencsg_widget.stl (~a triangles)" ntri)))
      (println "PASS: opencsg_demo smoke-test"))
    (begin
      (win.show)
      (spin-timer.start! 25)
      (unless *repl?*
        ((Application) 'run))))
