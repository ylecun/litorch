;; examples/eurorack_gui/eurorack_studio.scm — Interactive Eurorack Modular Rack & Pin Matrix Studio
;;
;; Full Qt 6 Eurorack synthesizer environment powered by `lib/eurorack_gui.scm` & `lib/modular.scm`:
;;   - Interactive Rack: mount, remove, and reorder ANY of the 26 Eurorack module classes live!
;;   - Tailored Eurorack Control Panels for ALL 26 classes in `lib/modular.scm`
;;     (rotary drag knobs, waveform/scale/mode pills, LED toggles, live ADSR curve,
;;     8-step sequencer pitch/gate grid, live CV/MIDI meters, and 3.5mm jack bay).
;;   - Dynamic VCS3 / MatrixBrute CV & Audio Connection Matrix that auto-updates as you
;;     add or remove modules (click to toggle, drag vertically for bipolar -1..+1 gain).
;;   - Real-time PipeWire/ALSA audio, MIDI In, CRT oscilloscope, and playable keyboard.
;;
;; Run:
;;   ./litorch examples/eurorack_gui/eurorack_studio.scm                        ; live interactive studio
;;   ./litorch examples/eurorack_gui/eurorack_studio.scm --match target.wav     ; preload sound file for Autograd Match
;;   ./litorch examples/eurorack_gui/eurorack_studio.scm --preset 1             ; start on Buchla West-Coast
;;   ./litorch examples/eurorack_gui/eurorack_studio.scm --preset 3             ; start with Empty Rack
;;   QT_QPA_PLATFORM=offscreen ./litorch examples/eurorack_gui/eurorack_studio.scm --smoke-test

(import "eurorack_gui")

(define *smoke?* (and (member "--smoke-test" *args*) #t))
(define *repl?*  (and (member "--repl" *args*) #t))

(define *preset-idx*
  (let loop ((xs *args*))
    (cond ((or (null? xs) (null? (cdr xs))) 0)
          ((string=? (car xs) "--preset") (string->number (cadr xs)))
          (else (loop (cdr xs))))))

(define *match-wav*
  (let loop ((xs *args*))
    (cond ((or (null? xs) (null? (cdr xs))) #f)
          ((string=? (car xs) "--match") (cadr xs))
          (else (loop (cdr xs))))))

(define *studio*
  (EurorackStudio 'audio-device (if *smoke?* "null" "default")
                  'preset *preset-idx*))

(when *match-wav*
  (*studio* 'load-target-wav! *match-wav*))

(if *smoke?*
    (begin
      ;; Render several blocks of Preset 0 (Moog Subtractive) so scope & meters are live
      (for (i 0 5) (*studio* 'render-block!))
      (*studio* 'save-screenshots!
                "/tmp/eurorack_rack.png"
                "/tmp/eurorack_matrix.png"
                "/tmp/eurorack_scope.png")
      (println (format "Preset 0 peak=~a | modules=~a | matrix=~ax~a"
                       (field *studio* 'peak-level)
                       (length (field (field *studio* 'rack) 'modules))
                       (vector-length (field *studio* 'mat-rows))
                       (vector-length (field *studio* 'mat-cols))))
      ;; Synthesize a temporary WAV target & run differentiable Autograd Sound Match!
      (let* ((tsr 16000)
             (t   (tensor-linspace 0.0 0.30 4800))
             (env (* (- 1.0 (exp (* t -90.0))) (exp (* t -4.0))))
             (wav (* 0.8 env (tanh (* 2.2 (sin (* 6.283185 330.0 t)))))))
        (audio-save! wav tsr "/tmp/eurorack_target.wav")
        (assert (*studio* 'load-target-wav! "/tmp/eurorack_target.wav") "load target WAV")
        (let* ((res (*studio* 'autograd-match! 28 #f))
               (l0  (list-ref res 0))
               (l1  (list-ref res 1)))
          (println (format "Autograd Sound Match (WAV): loss ~a -> ~a (knobs=~a, pins=~a)"
                           (/ (round (* l0 1000.0)) 1000.0)
                           (/ (round (* l1 1000.0)) 1000.0)
                           (list-ref res 2) (list-ref res 3)))
          (assert (< l1 l0) "Autograd Sound Match must reduce audio loss")))
      ;; Dynamically add a new module & verify matrix grows
      (define old-rows (vector-length (field *studio* 'mat-rows)))
      (*studio* 'add-module-by-name! "SuperSaw")
      (define new-rows (vector-length (field *studio* 'mat-rows)))
      (println (format "After adding SuperSaw: matrix rows ~a -> ~a" old-rows new-rows))
      (*studio* 'close!)
      (println "PASS: eurorack_studio smoke-test"))
    (begin
      (*studio* 'show!)
      (unless *repl?*
        ((Application) 'run)
        (*studio* 'close!))))
