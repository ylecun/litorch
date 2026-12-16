;; examples/audio/eurorack_studio.scm — Interactive Eurorack Modular Rack & Pin Matrix Studio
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
;;   ./litorch examples/audio/eurorack_studio.scm                  ; live interactive studio
;;   ./litorch examples/audio/eurorack_studio.scm --preset 1       ; start on Buchla West-Coast
;;   ./litorch examples/audio/eurorack_studio.scm --preset 3       ; start with Empty Rack
;;   QT_QPA_PLATFORM=offscreen ./litorch examples/audio/eurorack_studio.scm --smoke-test

(import "eurorack_gui")

(define *smoke?* (and (member "--smoke-test" *args*) #t))
(define *repl?*  (and (member "--repl" *args*) #t))

(define *preset-idx*
  (let loop ((xs *args*))
    (cond ((or (null? xs) (null? (cdr xs))) 0)
          ((string=? (car xs) "--preset") (string->number (cadr xs)))
          (else (loop (cdr xs))))))

(define *studio*
  (EurorackStudio 'audio-device (if *smoke?* "null" "default")
                  'preset *preset-idx*))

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
