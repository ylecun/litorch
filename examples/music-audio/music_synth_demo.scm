;; examples/music-audio/music_synth_demo.scm — Live Linux Audio (PipeWire/ALSA) & MIDI Polyphonic Synth Demo
;;
;; Demonstrates `lib/music.scm` (`build/liblitorch_music.so`):
;;   - Enumerates Linux ALSA / PipeWire PCM audio devices and ALSA Sequencer MIDI ports
;;   - Opens a low-latency float32 stereo `AudioOut` stream (~5.3 ms period)
;;   - Opens a virtual bidirectional `MidiPort` ("LiTorchSynth") visible in `aconnect -l` & `qpwgraph`
;;   - Streams real-time polyphonic PyTorch tensor synthesis (`PolySynth`) while emitting MIDI
;;
;; Usage:
;;   ./litorch examples/music-audio/music_synth_demo.scm              ; play Am7 -> Dm7 -> G7 -> Cmaj7 live
;;   ./litorch examples/music-audio/music_synth_demo.scm --midi-in    ; live playable MIDI synth (connect keyboard in qpwgraph/aconnect!)
;;   ./litorch examples/music-audio/music_synth_demo.scm --smoke-test ; headless verification via ALSA "null" device

(import "music")

(define smoke?   (and (member "--smoke-test" *args*) #t))
(define midi-in? (and (member "--midi-in" *args*) #t))
(define audio-dev (if smoke? "null" "default"))

(music-print-devices)

(define out   (AudioOut audio-dev 48000 2 256 #f))
(define midi  (MidiPort "LiTorchSynth" "Main"))
(define synth (PolySynth (out 'sample-rate) 'saw))

(println (format "\nOpened AudioOut: device=~s sr=~a Hz ch=~a period=~a (~a ms)"
                 audio-dev (out 'sample-rate) (out 'num-channels)
                 (out 'period-size) (/ (round (* (out 'latency-ms) 10.0)) 10.0)))
(println (format "Opened virtual MIDI port: ~a:~a (patch via `aconnect` or `qpwgraph`)"
                 (car (midi 'address)) (cadr (midi 'address))))

(define chunk-frames (out 'period-size))

(cond
  (midi-in?
   ;; Live MIDI-controlled polyphonic synthesizer mode (Ctrl-C to exit)
   (println "\nListening for live MIDI on LiTorchSynth (press Ctrl-C to stop)...")
   (let loop ()
     (for-each (lambda (ev)
                 (println "MIDI:" ev)
                 (synth 'handle-midi! ev))
               (midi 'poll))
     (out 'write! (synth 'render chunk-frames))
     (loop)))

  (else
   ;; Sequenced jazz chord progression: Am7 -> Dm7 -> G7 -> Cmaj7
   ;; Simultaneously streams live audio via PipeWire/ALSA AND outputs MIDI events!
   (let* ((prog (list (list "Am7"   (music-chord 'A3 'min7))
                      (list "Dm7"   (music-chord 'D4 'min7))
                      (list "G7"    (music-chord 'G3 'dom7))
                      (list "Cmaj7" (music-chord 'C4 'maj7))))
          (chunks-per-chord (if smoke? 4 95)))  ; ~0.5 s per chord at 48kHz / 256 frames
     (println "\nPlaying real-time polyphonic progression (Am7 -> Dm7 -> G7 -> Cmaj7)...")
     (for-each
       (lambda (step)
         (let ((label (car step))
               (notes (cadr step)))
           (println (format "  Chord ~a : ~a" label (map midi->note notes)))
           ;; Trigger notes on both local tensor synth and Linux MIDI output
           (for-each (lambda (n)
                       (synth 'note-on! n 95)
                       (midi  'note-on! 0 n 95))
                     notes)
           ;; Render and stream real-time audio chunks
           (for* (k 0 chunks-per-chord)
             ;; Also react to any incoming MIDI if connected!
             (for-each (lambda (ev) (synth 'handle-midi! ev)) (midi 'poll))
             (out 'write! (synth 'render chunk-frames)))
           ;; Release chord
           (for-each (lambda (n)
                       (synth 'note-off! n)
                       (midi  'note-off! 0 n))
                     notes)
           ;; Short release tail
           (for* (k 0 (if smoke? 2 18))
             (out 'write! (synth 'render chunk-frames)))))
       prog))))

(midi 'all-notes-off!)
(out 'drain!)
(out 'close!)
(midi 'close!)
(when smoke? (println "PASS: music_synth_demo.scm smoke test"))
