;; tests/test_eurorack_gui.scm — Automated test suite for lib/eurorack_gui.scm (all 26 modules + dynamic matrix)

(import "eurorack_gui")

(define (assert-true cond msg)
  (unless cond
    (error (string-append "ASSERT FAILED: " msg))))

(println "=== Running test_eurorack_gui.scm ===")

;; 1. Verify ALL 26 module classes from lib/modular.scm are in the GUI catalog
(define expected-classes
  '("VCO" "SuperSaw" "NoiseGen" "KarplusStrong"
    "RingMod" "VCA" "Mixer" "Wavefolder" "Crossfader"
    "SVF" "LadderFilter" "OnePoleFilter" "CombFilter"
    "LFO" "ADSR" "SlewLimiter"
    "Quantizer" "SampleAndHold" "Attenuverter" "Clock" "StepSequencer" "MidiToCV"
    "DelayFX" "ChorusFX" "OverdriveFX" "ReverbFX"))

(assert-true (= (length *eurorack-catalog*) 26) "catalog has all 26 module classes")
(for-each
  (lambda (cname)
    (assert-true (eurorack-find-spec-by-name cname)
                 (format "catalog contains module class ~a" cname)))
  expected-classes)

;; 2. Create studio on Empty Rack (preset 3) and mount EVERY SINGLE ONE of the 26 classes!
(define st (EurorackStudio 'audio-device "null" 'preset 3))
(assert-true (= (length (field (field st 'rack) 'modules)) 0) "empty rack starts with 0 modules")

(for-each
  (lambda (cname)
    (let ((id (st.add-module-by-name! cname)))
      (assert-true (symbol? id) (format "mounted ~a -> ~a" cname id))))
  expected-classes)

(assert-true (= (length (field (field st 'rack) 'modules)) 26) "all 26 modules mounted simultaneously")
(assert-true (> (vector-length (field st 'mat-rows)) 30) "matrix populated with all output rows")
(assert-true (> (vector-length (field st 'mat-cols)) 30) "matrix populated with all input cols")

;; Render every single module's control panel (scrolling across the full 26-module rack)
(let ((tot-w (st.%total-rack-width)))
  (for (sx 0 tot-w 900)
    (set! st.rack-scroll-x sx)
    (st.redraw-rack!)))

;; 3. Test interactive remove & reorder
(define before-n (length (field (field st 'rack) 'modules)))
(st.move-selected! -1)
(st.remove-selected!)
(assert-true (= (length (field (field st 'rack) 'modules)) (- before-n 1))
             "remove-selected! decrements mounted module count")

;; 4. Test Preset 0 (Moog), Preset 1 (Buchla), Preset 2 (Karplus) render real non-zero audio!
(for-each
  (lambda (pidx)
    (st.load-preset! pidx)
    (let ((max-pk 0.0))
      (for (k 0 5)
        (st.render-block!)
        (when (> (field st 'peak-level) max-pk)
          (setq max-pk (field st 'peak-level))))
      (println (format "Preset #~a audio peak: ~a" pidx max-pk))
      (assert-true (> max-pk 0.02) (format "preset #~a produces audible signal" pidx))))
  '(0 1 2))

;; 5. Test interactive matrix patching directly on a custom 2-module patch (VCO -> Wavefolder)
(st.load-preset! 3)
(define v-id (st.add-module-by-name! "VCO"))
(define f-id (st.add-module-by-name! "Wavefolder"))
(set! st.out-mod f-id)
;; Unpatched -> silence
(st.render-block!)
(assert-true (< (field st 'peak-level) 1e-4) "unpatched Wavefolder outputs silence")
;; Patch VCO:saw -> Wavefolder:in via Rack/Matrix
((field st 'rack) 'set-cable-gain! v-id 'saw f-id 'in 0.9)
(st.redraw-all!)
(st.render-block!)
(assert-true (> (field st 'peak-level) 0.1) "patched VCO:saw -> Wavefolder:in outputs audio")

(st.close!)
(println "PASS: test_eurorack_gui.scm")
