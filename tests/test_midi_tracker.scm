;; tests/test_midi_tracker.scm — Unit & Integration Tests for `packages/midi_tracker`

(println "=== Running test_midi_tracker.scm ===")
(import "midi_tracker")

;; 1. Formatting & Euclidean Rhythm Helpers
(assert-equal (tracker-note->string 60)   "C-4" "Middle C formatting")
(assert-equal (tracker-note->string 61)   "C#4" "C#4 formatting")
(assert-equal (tracker-note->string 69)   "A-4" "A4 formatting")
(assert-equal (tracker-note->string 'off) "===" "Note-Off formatting")
(assert-equal (tracker-note->string 'cut) "^^^" "Note-Cut formatting")
(assert-equal (tracker-note->string #f)   "---" "Empty note formatting")
(assert-equal (tracker-hex2 0)            "00"  "Hex 00")
(assert-equal (tracker-hex2 127)          "7F"  "Hex 7F")
(assert-equal (tracker-hex2 255)          "FF"  "Hex FF")
(assert-equal (tracker-hex2 #f)           "--"  "Hex empty")
(assert-equal (tracker-fx->string 'A #x37) "A37" "FX formatting")
(let ((euc (tracker-euclidean-rhythm 5 16)))
  (assert-equal (length euc) 16 "Euclidean length 16")
  (assert-equal (length (filter (lambda (x) x) euc)) 5 "Euclidean has 5 pulses"))

;; 2. TrackerPattern Editing: Notes, Transpose, Copy/Paste, Interpolate, Euclid, Arp
(let ((p (TrackerPattern 0 8 32 "Test Pat")))
  (p 'set-note! 0 0 60 0 100 'F 64)
  (p 'set-note! 4 0 64 0 110)
  (p 'set-off!  8 0)
  (assert-equal (tracker-cell-note (p 'cell 0 0)) 60 "Cell note readback")
  (assert-equal (tracker-cell-fx   (p 'cell 0 0)) 'F "Cell FX readback")
  (assert-equal (tracker-cell-note (p 'cell 8 0)) 'off "Cell Note-Off readback")

  ;; Transpose +12
  (p 'transpose-track! 0 12)
  (assert-equal (tracker-cell-note (p 'cell 0 0)) 72 "Transpose +12 row 0")
  (assert-equal (tracker-cell-note (p 'cell 4 0)) 76 "Transpose +12 row 4")
  (assert-equal (tracker-cell-note (p 'cell 8 0)) 'off "Transpose preserves Note-Off")

  ;; Copy/Paste region
  (let ((clip (p 'copy-region 0 0 8 0)))
    (p 'paste-region! 16 1 clip)
    (assert-equal (tracker-cell-note (p 'cell 16 1)) 72 "Paste copied note")
    (assert-equal (tracker-cell-note (p 'cell 24 1)) 'off "Paste copied Note-Off"))

  ;; Interpolate FX & Velocity
  (p 'interpolate-fx! 2 0 4 'F 20 100)
  (assert-equal (tracker-cell-fx-val (p 'cell 0 2)) 20  "Interp start")
  (assert-equal (tracker-cell-fx-val (p 'cell 2 2)) 60  "Interp midpoint")
  (assert-equal (tracker-cell-fx-val (p 'cell 4 2)) 100 "Interp end")

  ;; Euclid fill & Arpeggio fill
  (p 'euclid-fill! 5 4 16 36 8 112 0)
  (assert-equal (tracker-cell-note (p 'cell 0 5)) 36 "Euclid beat 0 hit")
  (p 'arpeggio-fill! 3 0 7 '(60 64 67) 3 1 96)
  (assert-equal (tracker-cell-note (p 'cell 0 3)) 60 "Arp note 0")
  (assert-equal (tracker-cell-note (p 'cell 1 3)) 64 "Arp note 1")
  (assert-equal (tracker-cell-note (p 'cell 2 3)) 67 "Arp note 2")
  (assert-equal (tracker-cell-note (p 'cell 3 3)) 60 "Arp wraps"))

;; 3. TrackerSong Arrangement, Mute/Solo & Piano-Roll Tensor Bridge
(let ((s (make-demo-song-electro)))
  (assert-equal (s 'num-tracks) 8 "Demo song has 8 tracks")
  (assert-equal (s 'order-length) 4 "Demo song order length 4")
  (assert (s 'track-audible? 0) "Track 0 audible by default")
  (s 'toggle-mute! 0)
  (assert (not (s 'track-audible? 0)) "Track 0 muted")
  (s 'toggle-mute! 0)
  (s 'toggle-solo! 2)
  (assert (s 'track-audible? 2) "Soloed track 2 audible")
  (assert (not (s 'track-audible? 0)) "Non-solo track 0 silenced")
  (s 'toggle-solo! 2)

  ;; Piano-roll tensor export
  (let ((pr (s 'to-piano-roll-tensor)))
    (assert-equal (pr 'shape) '(256 128) "Piano-roll tensor shape [4*64, 128]")
    (assert (> (((pr 'abs) 'max) 'item) 0.5) "Piano-roll tensor contains note activations"))
  (println "  Song arrangement, Mute/Solo & Piano-Roll Tensor OK"))

;; 4. TrackerPlayer Sub-Tick FX Sequencer (Arpeggio A37, Note Delay Q02, Note Cut K03, Pitch Slide U08, Pattern Break J00)
(let* ((s    (TrackerSong "FX Test" 120.0 4 4 16))
       (p0   (s 'pattern 0))
       (log  '())
       (pl   (TrackerPlayer s #f #f)))
  (pl 'set-event-callback! (lambda (trk ev) (setq log (cons (list (pl 'row) (pl 'sub-tick) trk ev) log))))
  (p0 'set-note! 0 0 60 3 100 'A #x37) ;; Arpeggio C4 -> D#4 -> G4 across sub-ticks!
  (p0 'set-note! 1 1 64 2 90  'Q 2)    ;; Delayed note on sub-tick 2
  (p0 'set-note! 2 2 67 2 95  'K 3)    ;; Note cut on sub-tick 3
  (p0 'set-note! 3 0 60 3 100 'U 8)    ;; Pitch bend up
  (p0 'set-fx!   4 0 'F 88)            ;; CC#74 Cutoff
  (pl 'play-pattern! 0 0)
  (for* (k 0 (* 5 6)) (pl 'step-tick!))
  (let* ((evs     (reverse log))
         (has-ev? (lambda (pred)
                    (let loop ((xs evs))
                      (cond ((null? xs) #f)
                            ((pred (car xs)) #t)
                            (else (loop (cdr xs))))))))
    ;; Verify Arpeggio fired 60 (tick 0), 63 (tick 1), 67 (tick 2)
    (assert (has-ev? (lambda (e) (and (= (list-ref e 0) 0) (= (list-ref e 1) 1)
                                      (eq? (car (list-ref e 3)) 'note-on) (= (list-ref (list-ref e 3) 2) 63))))
            "Arpeggio A37 triggered +3 semitones on sub-tick 1")
    (assert (has-ev? (lambda (e) (and (= (list-ref e 0) 0) (= (list-ref e 1) 2)
                                      (eq? (car (list-ref e 3)) 'note-on) (= (list-ref (list-ref e 3) 2) 67))))
            "Arpeggio A37 triggered +7 semitones on sub-tick 2")
    ;; Verify Note Delay Q02 fired E4 on row 1 sub-tick 2
    (assert (has-ev? (lambda (e) (and (= (list-ref e 0) 1) (= (list-ref e 1) 2)
                                      (eq? (car (list-ref e 3)) 'note-on) (= (list-ref (list-ref e 3) 2) 64))))
            "Note Delay Q02 triggered E4 on sub-tick 2")
    ;; Verify Note Cut K03 fired note-off on row 2 sub-tick 3
    (assert (has-ev? (lambda (e) (and (= (list-ref e 0) 2) (= (list-ref e 1) 3)
                                      (eq? (car (list-ref e 3)) 'note-off) (= (list-ref (list-ref e 3) 2) 67))))
            "Note Cut K03 silenced G4 on sub-tick 3")
    ;; Verify Pitch Bend Up U08 produced positive pitch-bend
    (assert (has-ev? (lambda (e) (and (= (list-ref e 0) 3) (> (list-ref e 1) 0)
                                      (eq? (car (list-ref e 3)) 'pitch-bend) (> (list-ref (list-ref e 3) 2) 0))))
            "Pitch Slide U08 emitted positive pitch bend")
    ;; Verify Filter CC F58 emitted CC#74=88
    (assert (has-ev? (lambda (e) (and (= (list-ref e 0) 4)
                                      (eq? (car (list-ref e 3)) 'cc) (= (list-ref (list-ref e 3) 2) 74)
                                      (= (list-ref (list-ref e 3) 3) 88))))
            "Filter Cutoff FX emitted CC#74=88"))
  (pl 'stop!)
  (println "  TrackerPlayer sub-tick FX (Axy, Qxx, Kxx, Uxx, Fxx) OK"))

;; 5. Lossless `.lttrk` Project Save / Load Roundtrip
(let* ((s1   (make-demo-song-jazz-bop))
       (path "/tmp/test_litorch_tracker.lttrk"))
  (s1 'save-project! path)
  (let ((s2 (tracker-load-project path)))
    (assert-equal (s2 'title) (s1 'title) "Project roundtrip title")
    (assert-equal (s2 'bpm)   (s1 'bpm)   "Project roundtrip BPM")
    (assert-equal (s2 'order) (s1 'order) "Project roundtrip order list")
    (assert-equal (tracker-cell-note ((s2 'pattern 0) 'cell 0 2))
                  (tracker-cell-note ((s1 'pattern 0) 'cell 0 2))
                  "Project roundtrip cell note")
    (println "  Lossless .lttrk Project Save/Load Roundtrip OK")))

;; 6. Standard MIDI File (`.mid`, SMF Format 1) Export & Re-Import Roundtrip
(let* ((s1   (make-demo-song-electro))
       (path "/tmp/test_litorch_tracker.mid")
       (nb   (s1 'export-midi! path))
       (s2   (tracker-import-midi path)))
  (assert (> nb 500) "SMF .mid export wrote valid multi-track file")
  (assert (< (abs (- (s2 'bpm) 124.0)) 0.2) "SMF re-import preserved BPM ~124")
  (assert-equal (s2 'num-patterns) 4 "SMF re-import quantized 4 patterns cleanly")
  (assert-equal (s2 'num-tracks) 8 "SMF re-import preserved 8 tracks")
  (assert-equal (tracker-cell-note ((s2 'pattern 0) 'cell 0 0)) 38 "SMF re-import preserved bass root D2 (38)")
  (println (format "  Standard MIDI File (.mid) Export (~a bytes) & Import Roundtrip OK" nb)))

;; 7. Built-In Multi-Timbral TrackerSynth Audio Rendering (Melodic + Drums)
(let* ((s   (make-demo-song-chiptune))
       (syn (TrackerSynth 48000.0))
       (pl  (TrackerPlayer s #f (lambda (_t ev) (syn 'handle-event! ev s)))))
  (syn 'sync-instruments! s)
  (pl 'play-song! 0 0)
  (for* (k 0 18) (pl 'step-tick!))
  (let* ((y   (syn 'render 1024))
         (rms (sqrt (+ (((* y y) 'mean) 'item) 1e-12))))
    (assert-equal (y 'shape) '(2 1024) "TrackerSynth stereo output shape")
    (assert (> rms 0.05) "TrackerSynth renders energetic stereo audio")
    (println (format "  TrackerSynth Stereo Render OK (RMS = ~a)" (/ (round (* rms 1000.0)) 1000.0))))
  (pl 'stop!))

(println "=== ALL test_midi_tracker.scm PASSED! ===")
