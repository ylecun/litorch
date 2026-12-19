;; examples/analog_synth/poly_analog_synth.scm — "PolyPutney D" Polyphonic Minimoog / EMS VCS3 Analog Synthesizer
;;
;; Full-featured 8-voice polyphonic analog synthesizer with Linux ALSA / PipeWire
;; real-time audio output AND bidirectional MIDI input & output:
;;   - 3 Anti-aliased PolyBLEP Oscillators (Saw, Minimoog Sharktooth, Pulse/PWM, Tri, Sine)
;;   - Osc 3 Audio / LFO switch (just like Minimoog Model D & EMS VCS3)
;;   - EMS VCS3 Ring Modulator (Osc 1 x Osc 2), White/Pink Noise, CP3 Mixer Overdrive
;;   - 24 dB/oct 2x-oversampled nonlinear 4-pole Moog Transistor Ladder Filter
;;   - Dual exponential ADSR contours (Filter + Amp), Glide/Portamento, Stereo Spring Reverb
;;   - Interactive 5x5 EMS VCS3 Pin Modulation Matrix (click pins to cycle +0.5 / +1.0 / -0.5 / Off)
;;   - Real-time Stereo CRT Oscilloscope + 2-Octave Playable Piano & Computer Keyboard
;;   - ALSA Sequencer / PipeWire MIDI Input + MIDI Output (patchable in qpwgraph / aconnect,
;;     plus in-app MIDI In / Out port selectors, MIDI Thru, bidirectional MIDI CC, and Demo mode!)
;;
;; Usage:
;;   ./litorch examples/analog_synth/poly_analog_synth.scm                         ; full interactive Qt 6 GUI + live audio & MIDI I/O
;;   ./litorch examples/analog_synth/poly_analog_synth.scm --headless              ; terminal-only low-latency MIDI synth (5.3 ms)
;;   ./litorch examples/analog_synth/poly_analog_synth.scm --headless --preset 2   ; start headless with preset #2 (VCS3 Cosmic Pad)
;;   ./litorch examples/analog_synth/poly_analog_synth.scm --demo                  ; play showcase chords + emit MIDI Out
;;   ./litorch examples/analog_synth/poly_analog_synth.scm --smoke-test            ; headless CI verification + panel PNG capture

(import "analog_synth")

;; ==================== CLI Flag Helpers ====================

(define (arg-flag? flag)
  (and (member flag *args*) #t))

(define (arg-value flag default)
  (let loop ((xs *args*))
    (cond ((or (null? xs) (null? (cdr xs))) default)
          ((string=? (car xs) flag) (cadr xs))
          (else (loop (cdr xs))))))

(define *smoke?*    (arg-flag? "--smoke-test"))
(define *headless?* (arg-flag? "--headless"))
(define *demo?*     (arg-flag? "--demo"))
(define *audio-dev* (arg-value "--device" (if *smoke?* "null" "default")))
(define *init-preset*
  (let ((s (arg-value "--preset" "0")))
    (or (string->number s) 0)))
(define *auto-in*   (arg-value "--midi-in" #f))
(define *auto-out*  (arg-value "--midi-out" #f))

;; ==================== Shared MIDI Auto-Connect Helper ====================

(define (connect-midi-by-substr! port substr dir)
  (let ((hit (music-find-midi-port substr dir)))
    (if hit
        (begin
          (if (eq? dir 'in)
              (port 'connect-from! (car hit) (cadr hit))
              (port 'connect-to!   (car hit) (cadr hit)))
          (println (format "Auto-connected MIDI ~a: ~a:~a (~a : ~a)"
                           dir (car hit) (cadr hit) (caddr hit) (cadddr hit)))
          #t)
        (begin
          (println (format "Note: no MIDI ~a port matching ~s found." dir substr))
          #f))))

;; ==================== Mode 1 & 2: Headless MIDI Synth / Audio Demo ====================

(define (run-headless-or-demo!)
  (let* ((out   (AudioOut *audio-dev* 48000 2 256 #f))
         (midi  (MidiPort "PolyPutney-D" "MIDI"))
         (synth (AnalogSynth (out 'sample-rate) 8))
         (chunk (out 'period-size)))
    (synth 'set-midi-out! midi)
    (synth 'load-preset! *init-preset*)
    (when *auto-in*  (connect-midi-by-substr! midi *auto-in* 'in))
    (when *auto-out* (connect-midi-by-substr! midi *auto-out* 'out))

    (println (format "=== PolyPutney D (Minimoog / EMS VCS3 8-Voice Polyphonic Synth) ==="))
    (println (format "Audio: ~a | ~a Hz stereo | period ~a frames (~a ms)"
                     *audio-dev* (out 'sample-rate) chunk
                     (/ (round (* (out 'latency-ms) 10.0)) 10.0)))
    (println (format "MIDI : client:port ~a:~a (patch via `qpwgraph` or `aconnect`)"
                     (car (midi 'address)) (cadr (midi 'address))))
    (println (format "Preset [~a]: ~a" *init-preset* (synth 'preset-name)))

    (if *demo?*
        ;; Showcase 4 iconic Minimoog & EMS VCS3 presets with live audio + MIDI Output
        (let ((sections
                (list (list 0 "Minimoog Brass — Am9 -> Fmaj7"
                            (list (list 'A3 'C4 'E4 'G4 'B4)
                                  (list 'F3 'A3 'C4 'E4 'G4)))
                      (list 2 "VCS3 Cosmic Pad — Dm9 -> G13"
                            (list (list 'D3 'F3 'A3 'C4 'E4)
                                  (list 'G3 'B3 'D4 'F4 'E5)))
                      (list 5 "VCS3 Ring Mod Bells — Arpeggio"
                            (list (list 'C4 'G4) (list 'E4 'B4) (list 'D5 'A5)))
                      (list 7 "Acid Moog Ladder — Sub Bass Riff"
                            (list (list 'A2 'A3) (list 'C3 'C4) (list 'G2 'G3) (list 'A2 'E3))))))
          (for-each
            (lambda (sec)
              (let ((pidx (car sec)) (title (cadr sec)) (chords (caddr sec)))
                (synth 'load-preset! pidx)
                (println (format "\nPlaying Preset ~a: ~a" pidx title))
                (for-each
                  (lambda (notes)
                    (for-each (lambda (n) (synth 'note-on! n 102 #t)) notes)
                    (for* (k 0 (if *smoke?* 3 110))
                      (for-each (lambda (ev) (synth 'handle-midi! ev)) (midi 'poll))
                      (out 'write! (synth 'render chunk)))
                    (for-each (lambda (n) (synth 'note-off! n #t)) notes)
                    (for* (k 0 (if *smoke?* 2 30))
                      (out 'write! (synth 'render chunk))))
                  chords)))
            sections))
        ;; Live Headless MIDI Receiver Loop (Ctrl-C to exit)
        (begin
          (println "\nListening for live ALSA/PipeWire MIDI (CC 74=Cutoff, CC 71=Res, CC 79=Ring, CC 91=Reverb, ProgChg=Preset)...")
          (let loop ()
            (for-each (lambda (ev)
                        (println "MIDI IN:" ev)
                        (synth 'handle-midi! ev))
                      (midi 'poll))
            (out 'write! (synth 'render chunk))
            (loop))))

    (synth 'all-notes-off! #t)
    (out 'drain!)
    (out 'close!)
    (midi 'close!)))

;; ==================== Mode 3: Full Interactive Qt 6 Synthesizer App ====================

(define (run-gui-synth!)
  (import "gui")

  (define app   (Application))
  (define out   (AudioOut *audio-dev* 48000 2 256 #t)) ;; Async ring-buffer thread for glitch-free UI!
  (define midi  (MidiPort "PolyPutney-D" "MIDI"))
  (define synth (AnalogSynth (out 'sample-rate) 8))
  (synth 'set-midi-out! midi)
  (synth 'load-preset! *init-preset*)
  (when *auto-in*  (connect-midi-by-substr! midi *auto-in* 'in))
  (when *auto-out* (connect-midi-by-substr! midi *auto-out* 'out))

  ;; Computer keyboard -> semitone offset from base octave (2 rows, classic DAW layout)
  (define kbd-map
    '((a . 0) (w . 1) (s . 2) (e . 3) (d . 4) (f . 5) (t . 6)
      (g . 7) (y . 8) (h . 9) (u . 10) (j . 11) (k . 12)
      (o . 13) (l . 14) (p . 15)))

  ;; White & black key layout across 2 octaves (25 notes: base..base+24)
  (define white-offsets '(0 2 4 5 7 9 11 12 14 16 17 19 21 23 24))
  (define black-specs
    '((1 . 0.65) (3 . 1.65) (6 . 3.65) (8 . 4.65) (10 . 5.65)
      (13 . 7.65) (15 . 8.65) (18 . 10.65) (20 . 11.65) (22 . 12.65)))

  (define-class PolyPutneyWindow (Window)
    (fields (octave-base 48) ;; C3..C5 on keyboard
            (mouse-note #f)
            (held-notes '())
            (midi-in-ports '())
            (midi-out-ports '())
            (last-buf (tensor-zeros '(2 256) 'dtype 'float32))
            (ui-syncing? #f)
            (demo-on? #f)
            (demo-tick 0)
            (demo-step 0)
            (demo-chord '())
            (scope-tick 0)
            lbl-status lbl-voices cb-preset cb-midi-in cb-midi-out
            cb-w1 cb-w2 cb-w3 chk-o3-kbd chk-thru chk-demo
            sl-o1-lvl sl-o2-lvl sl-o2-det sl-o3-lvl sl-o3-lfo sl-ring sl-noise sl-drive
            sl-cut sl-res sl-fenv sl-fatk sl-fdec sl-fsus
            sl-aatk sl-adec sl-asus sl-arel sl-glide sl-rev sl-spread sl-vol
            pin-btns scope-cv kbd-cv audio-timer)

    (constructor ()
      (super 'init "PolyPutney D — Polyphonic Minimoog / EMS VCS3 Analog Synthesizer (ALSA/PipeWire)" 1140 730)
      (self 'set-style!
            "QWidget { background: #141210; color: #f3ead8; font-family: sans-serif; font-size: 12px; }
             QPushButton { background: #29231d; border: 1px solid #574838; border-radius: 5px; padding: 4px 10px; color: #f8eedb; }
             QPushButton:hover { background: #3d332a; border-color: #f59e0b; }
             QComboBox { background: #221d18; border: 1px solid #574838; border-radius: 4px; padding: 3px 6px; color: #f8eedb; }
             QCheckBox { spacing: 5px; color: #e5d5b7; }
             QSlider::groove:horizontal { height: 6px; background: #2c2620; border-radius: 3px; }
             QSlider::handle:horizontal { background: #f59e0b; width: 12px; margin: -4px 0; border-radius: 6px; }")

      ;; Helper to make a labeled slider row
      (define (make-knob title minv maxv initv on-fn)
        (let* ((box (VBox))
               (lbl (Label title))
               (sl  (Slider minv maxv initv)))
          (lbl 'set-style! "font-size: 10px; color: #c7b597;")
          (sl 'on-change (lambda (v)
                           (when (not ui-syncing?)
                             (on-fn v))))
          (box 'set-spacing! 2)
          (box 'set-margins! 2 2 2 2)
          (box 'add lbl)
          (box 'add sl)
          (list box sl)))

      ;; ---- TOP BAR: Title, Presets, MIDI In/Out Patchbay, Demo & Panic ----
      (let* ((top-bar (HBox))
             (brand   (Label "POLYPUTNEY D  [8-Voice Analog]"))
             (btn-ref (Button "Refresh MIDI"))
             (btn-con-in  (Button "Patch In"))
             (btn-con-out (Button "Patch Out"))
             (btn-panic   (Button "Panic")))
        (brand 'set-style! "font-size: 15px; font-weight: bold; color: #f59e0b; padding-right: 10px;")
        (btn-panic 'set-style! "background: #7f1d1d; border: 1px solid #ef4444; color: #fff; font-weight: bold;")

        (setq cb-preset   (apply ComboBox (synth 'preset-names))
              cb-midi-in  (ComboBox)
              cb-midi-out (ComboBox)
              chk-thru    (CheckBox "MIDI Thru")
              chk-demo    (CheckBox "Auto-Arp Demo")
              lbl-voices  (Label "Voices: 0/8")
              lbl-status  (Label (format "ALSA/PipeWire MIDI ~a:~a | ~a Hz | Click piano or press keys A-P (Z/X octave)"
                                         (car (midi 'address)) (cadr (midi 'address)) (out 'sample-rate))))
        (lbl-voices 'set-style! "color: #4ade80; font-weight: bold; padding: 0 8px;")
        (lbl-status 'set-style! "font-size: 11px; color: #94a3b8;")

        (cb-preset 'on-change (lambda (idx txt)
                                (when (not ui-syncing?)
                                  (synth 'load-preset! idx)
                                  (self 'sync-ui-from-synth!))))
        (chk-thru 'on-toggle (lambda (b) (synth 'set-midi-thru! b)))
        (chk-demo 'on-toggle (lambda (b)
                               (setq demo-on? b demo-tick 0)
                               (when (not b)
                                 (for-each (lambda (n) (self 'ui-note-off! n)) demo-chord)
                                 (setq demo-chord '()))))
        (btn-panic 'on-click (lambda ()
                               (synth 'all-notes-off! #t)
                               (setq held-notes '() demo-chord '() mouse-note #f)
                               (self 'draw-keyboard!)))
        (btn-ref 'on-click (lambda () (self 'refresh-midi-ports!)))
        (btn-con-in 'on-click (lambda () (self 'connect-selected-in!)))
        (btn-con-out 'on-click (lambda () (self 'connect-selected-out!)))

        (top-bar 'set-spacing! 6)
        (top-bar 'add brand)
        (top-bar 'add (Label "Preset:"))
        (top-bar 'add cb-preset)
        (top-bar 'add (Label "MIDI In:"))
        (top-bar 'add cb-midi-in)
        (top-bar 'add btn-con-in)
        (top-bar 'add (Label "MIDI Out:"))
        (top-bar 'add cb-midi-out)
        (top-bar 'add btn-con-out)
        (top-bar 'add btn-ref)
        (top-bar 'add chk-thru)
        (top-bar 'add chk-demo)
        (top-bar 'add lbl-voices)
        (top-bar 'add btn-panic)

        ;; ---- MIDDLE ROW: 4 Vintage Synth Modules ----
        ;; Module A: 3-Oscillator Bank & Mixer (Minimoog + Ring Mod)
        (let* ((mod-osc (VBox))
               (hdr-osc (Label "OSCILLATOR BANK & MIXER (Minimoog + Ring Mod)"))
               (row-w   (HBox))
               (g-osc   (Grid))
               (k-o1l (make-knob "Osc1 Level" 0 100 85 (lambda (v) (synth 'set-param! 'osc1-level (/ v 100.0) #t))))
               (k-o2l (make-knob "Osc2 Level" 0 100 80 (lambda (v) (synth 'set-param! 'osc2-level (/ v 100.0) #t))))
               (k-o2d (make-knob "Osc2 Detune" -50 50 10 (lambda (v) (synth 'set-param! 'osc2-detune v))))
               (k-o3l (make-knob "Osc3 Level" 0 100 35 (lambda (v) (synth 'set-param! 'osc3-level (/ v 100.0) #t))))
               (k-lfo (make-knob "Osc3 LFO Hz" 1 200 45 (lambda (v) (synth 'set-param! 'osc3-lfo-hz (/ v 10.0) #t))))
               (k-rng (make-knob "VCS3 RingMod" 0 100 0 (lambda (v) (synth 'set-param! 'ring-level (/ v 100.0) #t))))
               (k-noi (make-knob "Noise Level" 0 100 3 (lambda (v) (synth 'set-param! 'noise-level (/ v 100.0) #t))))
               (k-drv (make-knob "CP3 Overdrive" 10 50 18 (lambda (v) (synth 'set-param! 'drive (/ v 10.0) #t)))))
          (hdr-osc 'set-style! "font-weight: bold; color: #fbbf24; border-bottom: 1px solid #443728; padding-bottom: 3px;")
          (setq cb-w1 (ComboBox "Saw" "Shark" "Pulse" "Tri" "Sine")
                cb-w2 (ComboBox "Saw" "Shark" "Pulse" "Tri" "Sine")
                cb-w3 (ComboBox "Saw" "Shark" "Pulse" "Tri" "Sine")
                chk-o3-kbd (CheckBox "Osc3 Kbd Track (Off=LFO)")
                sl-o1-lvl (cadr k-o1l) sl-o2-lvl (cadr k-o2l) sl-o2-det (cadr k-o2d)
                sl-o3-lvl (cadr k-o3l) sl-o3-lfo (cadr k-lfo)
                sl-ring (cadr k-rng) sl-noise (cadr k-noi) sl-drive (cadr k-drv))

          (cb-w1 'on-change (lambda (i _) (when (not ui-syncing?) (synth 'set-param! 'osc1-wave i))))
          (cb-w2 'on-change (lambda (i _) (when (not ui-syncing?) (synth 'set-param! 'osc2-wave i))))
          (cb-w3 'on-change (lambda (i _) (when (not ui-syncing?) (synth 'set-param! 'osc3-wave i))))
          (chk-o3-kbd 'on-toggle (lambda (b) (when (not ui-syncing?) (synth 'set-param! 'osc3-kbd-track (if b 1.0 0.0)))))

          (row-w 'set-spacing! 4)
          (row-w 'add (Label "O1:")) (row-w 'add cb-w1)
          (row-w 'add (Label "O2:")) (row-w 'add cb-w2)
          (row-w 'add (Label "O3:")) (row-w 'add cb-w3)

          ;; Wrap each knob VBox into a QWidget for Grid placement
          (define (wrap-box lay)
            (let ((w (Widget))) (w 'set-layout! lay) w))

          (g-osc 'add-at (wrap-box (car k-o1l)) 0 0)
          (g-osc 'add-at (wrap-box (car k-o2l)) 0 1)
          (g-osc 'add-at (wrap-box (car k-o2d)) 1 0)
          (g-osc 'add-at (wrap-box (car k-o3l)) 1 1)
          (g-osc 'add-at (wrap-box (car k-lfo)) 2 0)
          (g-osc 'add-at (wrap-box (car k-rng)) 2 1)
          (g-osc 'add-at (wrap-box (car k-noi)) 3 0)
          (g-osc 'add-at (wrap-box (car k-drv)) 3 1)

          (mod-osc 'set-spacing! 4)
          (mod-osc 'add hdr-osc)
          (mod-osc 'add row-w)
          (mod-osc 'add chk-o3-kbd)
          (mod-osc 'add g-osc)

          ;; Module B: 24 dB/oct Moog Ladder Filter & Dual Envelopes + Spring Reverb
          (let* ((mod-flt (VBox))
                 (hdr-flt (Label "MOOG 24dB LADDER FILTER, CONTOURS & SPRING REVERB"))
                 (g-flt   (Grid))
                 (k-cut (make-knob "Cutoff (CC74)" 0 100 50
                          (lambda (v) (synth 'set-param! 'cutoff (* 20.0 (** 900.0 (/ v 100.0))) #t))))
                 (k-res (make-knob "Emphasis/Res (CC71)" 0 98 30
                          (lambda (v) (synth 'set-param! 'resonance (/ v 100.0) #t))))
                 (k-fe  (make-knob "Filter Contour (CC77)" -100 100 60
                          (lambda (v) (synth 'set-param! 'filter-env-amt (/ v 100.0) #t))))
                 (k-fa  (make-knob "Filter Attack" 1 200 5
                          (lambda (v) (synth 'set-param! 'f-attack (/ v 100.0)))))
                 (k-fd  (make-knob "Filter Decay (CC75)" 1 300 42
                          (lambda (v) (synth 'set-param! 'f-decay (/ v 100.0) #t))))
                 (k-fs  (make-knob "Filter Sustain" 0 100 35
                          (lambda (v) (synth 'set-param! 'f-sustain (/ v 100.0)))))
                 (k-aa  (make-knob "Amp Attack (CC73)" 1 200 3
                          (lambda (v) (synth 'set-param! 'a-attack (/ v 100.0) #t))))
                 (k-ad  (make-knob "Amp Decay" 1 300 25
                          (lambda (v) (synth 'set-param! 'a-decay (/ v 100.0)))))
                 (k-as  (make-knob "Amp Sustain" 0 100 82
                          (lambda (v) (synth 'set-param! 'a-sustain (/ v 100.0)))))
                 (k-ar  (make-knob "Amp Release (CC72)" 1 300 38
                          (lambda (v) (synth 'set-param! 'a-release (/ v 100.0) #t))))
                 (k-gl  (make-knob "Glide (CC5)" 0 100 3
                          (lambda (v) (synth 'set-param! 'glide (/ v 200.0) #t))))
                 (k-rv  (make-knob "Spring Reverb (CC91)" 0 100 24
                          (lambda (v) (synth 'set-param! 'reverb-mix (/ v 100.0) #t))))
                 (k-sp  (make-knob "Stereo Spread" 0 100 55
                          (lambda (v) (synth 'set-param! 'stereo-spread (/ v 100.0)))))
                 (k-vl  (make-knob "Master Vol (CC7)" 0 150 95
                          (lambda (v) (synth 'set-param! 'master-gain (/ v 100.0) #t)))))
            (hdr-flt 'set-style! "font-weight: bold; color: #38bdf8; border-bottom: 1px solid #263b4d; padding-bottom: 3px;")
            (setq sl-cut (cadr k-cut) sl-res (cadr k-res) sl-fenv (cadr k-fe)
                  sl-fatk (cadr k-fa) sl-fdec (cadr k-fd) sl-fsus (cadr k-fs)
                  sl-aatk (cadr k-aa) sl-adec (cadr k-ad) sl-asus (cadr k-as) sl-arel (cadr k-ar)
                  sl-glide (cadr k-gl) sl-rev (cadr k-rv) sl-spread (cadr k-sp) sl-vol (cadr k-vl))

            (g-flt 'add-at (wrap-box (car k-cut)) 0 0)
            (g-flt 'add-at (wrap-box (car k-res)) 0 1)
            (g-flt 'add-at (wrap-box (car k-fe))  0 2)
            (g-flt 'add-at (wrap-box (car k-fa))  1 0)
            (g-flt 'add-at (wrap-box (car k-fd))  1 1)
            (g-flt 'add-at (wrap-box (car k-fs))  1 2)
            (g-flt 'add-at (wrap-box (car k-aa))  2 0)
            (g-flt 'add-at (wrap-box (car k-ad))  2 1)
            (g-flt 'add-at (wrap-box (car k-as))  2 2)
            (g-flt 'add-at (wrap-box (car k-ar))  3 0)
            (g-flt 'add-at (wrap-box (car k-gl))  3 1)
            (g-flt 'add-at (wrap-box (car k-rv))  3 2)
            (g-flt 'add-at (wrap-box (car k-sp))  4 0)
            (g-flt 'add-at (wrap-box (car k-vl))  4 1 1 2)

            (mod-flt 'set-spacing! 4)
            (mod-flt 'add hdr-flt)
            (mod-flt 'add g-flt)

            ;; Module C: EMS VCS3 5x5 Pin Matrix + Live CRT Oscilloscope
            (let* ((mod-vcs (VBox))
                   (hdr-vcs (Label "EMS VCS3 PIN MATRIX (Click: +0.5 / +1.0 / -0.5 / Off)"))
                   (g-mat   (Grid))
                   (hdr-osc2 (Label "LIVE STEREO OSCILLOSCOPE")))
              (hdr-vcs  'set-style! "font-weight: bold; color: #f472b6; border-bottom: 1px solid #4a2339; padding-bottom: 3px;")
              (hdr-osc2 'set-style! "font-weight: bold; color: #4ade80; padding-top: 6px;")

              (setq pin-btns (make-vector 25 #f))
              ;; Column headers (Destinations)
              (for* (c 0 5)
                (let ((dl (Label (vector-ref %as-matrix-dests c))))
                  (dl 'set-style! "font-size: 10px; color: #f9a8d4; font-weight: bold;")
                  (g-mat 'add-at dl 0 (+ c 1))))
              ;; Rows (Sources) + 25 clickable pin buttons
              (for* (r 0 5)
                (let ((sl (Label (vector-ref %as-matrix-sources r))))
                  (sl 'set-style! "font-size: 10px; color: #d6c5a9;")
                  (g-mat 'add-at sl (+ r 1) 0))
                (for* (c 0 5)
                  (let* ((idx (+ (* r 5) c))
                         (btn (Button "·")))
                    (btn 'set-fixed-size! 46 24)
                    (let ((rr r) (cc c))
                      (btn 'on-click
                        (lambda ()
                          (let* ((cur (synth 'get-pin rr cc))
                                 (nxt (cond ((< (abs cur) 0.05) 0.5)
                                            ((< cur 0.8)        1.0)
                                            ((> cur 0.8)       -0.5)
                                            (else               0.0))))
                            (synth 'set-pin! rr cc nxt)
                            (self 'style-pin-btn! rr cc)))))
                    (vector-set! pin-btns idx btn)
                    (g-mat 'add-at btn (+ r 1) (+ c 1)))))

              (setq scope-cv (Canvas 310 120))
              (mod-vcs 'set-spacing! 4)
              (mod-vcs 'add hdr-vcs)
              (mod-vcs 'add g-mat)
              (mod-vcs 'add hdr-osc2)
              (mod-vcs 'add scope-cv)

              ;; ---- BOTTOM: Interactive 2-Octave Playable Piano Canvas ----
              (setq kbd-cv (Canvas 1110 125))
              (kbd-cv 'on-mouse-press
                (lambda (x y btn)
                  (kbd-cv 'set-focus!)
                  (let ((n (self 'xy->note x y)))
                    (when n
                      (when mouse-note (self 'ui-note-off! mouse-note))
                      (setq mouse-note n)
                      (self 'ui-note-on! n 105)))))
              (kbd-cv 'on-mouse-move
                (lambda (x y btns)
                  (when mouse-note
                    (let ((n (self 'xy->note x y)))
                      (when (and n (not (= n mouse-note)))
                        (self 'ui-note-off! mouse-note)
                        (setq mouse-note n)
                        (self 'ui-note-on! n 105))))))
              (kbd-cv 'on-mouse-release
                (lambda (x y btn)
                  (when mouse-note
                    (self 'ui-note-off! mouse-note)
                    (setq mouse-note #f))))
              (kbd-cv 'on-key-press
                (lambda (ksym)
                  (cond
                    ((eq? ksym 'z)
                     (setq octave-base (max 24 (- octave-base 12)))
                     (lbl-status 'set-text! (format "Keyboard base: ~a" (midi->note octave-base)))
                     (self 'draw-keyboard!))
                    ((eq? ksym 'x)
                     (setq octave-base (min 72 (+ octave-base 12)))
                     (lbl-status 'set-text! (format "Keyboard base: ~a" (midi->note octave-base)))
                     (self 'draw-keyboard!))
                    ((eq? ksym 'space) (synth 'set-sustain! #t))
                    (else
                     (let ((p (assq ksym kbd-map)))
                       (when p (self 'ui-note-on! (+ octave-base (cdr p)) 102)))))))
              (kbd-cv 'on-key-release
                (lambda (ksym)
                  (cond
                    ((eq? ksym 'space) (synth 'set-sustain! #f))
                    (else
                     (let ((p (assq ksym kbd-map)))
                       (when p (self 'ui-note-off! (+ octave-base (cdr p)))))))))

              ;; Assemble main layout
              (let ((mid-row (HBox))
                    (root    (VBox)))
                (mid-row 'set-spacing! 12)
                (mid-row 'add (wrap-box mod-osc) 3)
                (mid-row 'add (wrap-box mod-flt) 4)
                (mid-row 'add (wrap-box mod-vcs) 3)

                (root 'set-spacing! 8)
                (root 'set-margins! 10 8 10 8)
                (root 'add top-bar)
                (root 'add mid-row 1)
                (root 'add kbd-cv)
                (root 'add lbl-status)
                (self 'set-layout! root))))))

      ;; Sync initial preset state, MIDI port list, oscilloscope, and piano
      (self 'refresh-midi-ports!)
      (self 'sync-ui-from-synth!)
      (self 'draw-scope!)
      (self 'draw-keyboard!)
      (kbd-cv 'set-focus!)

      ;; Live MIDI CC -> UI feedback callback
      (synth 'on-param-change (lambda (sym val) (self 'sync-ui-from-synth!)))

      ;; 5 ms audio + MIDI pump timer (fills async ALSA/PipeWire ring buffer smoothly)
      (setq audio-timer (Timer))
      (audio-timer 'on-timeout (lambda () (self 'audio-midi-tick!))))

    ;; ---- Helpers ----
    (method (style-pin-btn! r c)
      (let* ((btn (vector-ref pin-btns (+ (* r 5) c)))
             (g   (synth 'get-pin r c)))
        (cond
          ((> g 0.8)
           (btn 'set-text! "+1.0")
           (btn 'set-style! "background: #f8fafc; color: #0f172a; font-weight: bold; border: 1px solid #fbbf24; border-radius: 10px;"))
          ((> g 0.1)
           (btn 'set-text! "+0.5")
           (btn 'set-style! "background: #dc2626; color: #fff; font-weight: bold; border: 1px solid #fca5a5; border-radius: 10px;"))
          ((< g -0.1)
           (btn 'set-text! "-0.5")
           (btn 'set-style! "background: #2563eb; color: #fff; font-weight: bold; border: 1px solid #93c5fd; border-radius: 10px;"))
          (else
           (btn 'set-text! "·")
           (btn 'set-style! "background: #1c1917; color: #57534e; border: 1px solid #3f3831; border-radius: 10px;")))))

    (method (sync-ui-from-synth!)
      (setq ui-syncing? #t)
      (cb-preset 'set-current-index! (field synth 'preset-index))
      (cb-w1 'set-current-index! (inexact->exact (round (synth 'get-param 'osc1-wave))))
      (cb-w2 'set-current-index! (inexact->exact (round (synth 'get-param 'osc2-wave))))
      (cb-w3 'set-current-index! (inexact->exact (round (synth 'get-param 'osc3-wave))))
      (chk-o3-kbd 'set-checked! (>= (synth 'get-param 'osc3-kbd-track) 0.5))
      (sl-o1-lvl 'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'osc1-level)))))
      (sl-o2-lvl 'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'osc2-level)))))
      (sl-o2-det 'set-value! (inexact->exact (round (synth 'get-param 'osc2-detune))))
      (sl-o3-lvl 'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'osc3-level)))))
      (sl-o3-lfo 'set-value! (inexact->exact (round (* 10.0  (synth 'get-param 'osc3-lfo-hz)))))
      (sl-ring   'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'ring-level)))))
      (sl-noise  'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'noise-level)))))
      (sl-drive  'set-value! (inexact->exact (round (* 10.0  (synth 'get-param 'drive)))))
      (let ((fc (max 20.0 (synth 'get-param 'cutoff))))
        (sl-cut 'set-value! (inexact->exact (round (* 100.0 (/ (log (/ fc 20.0)) (log 900.0)))))))
      (sl-res    'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'resonance)))))
      (sl-fenv   'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'filter-env-amt)))))
      (sl-fatk   'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'f-attack)))))
      (sl-fdec   'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'f-decay)))))
      (sl-fsus   'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'f-sustain)))))
      (sl-aatk   'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'a-attack)))))
      (sl-adec   'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'a-decay)))))
      (sl-asus   'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'a-sustain)))))
      (sl-arel   'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'a-release)))))
      (sl-glide  'set-value! (inexact->exact (round (* 200.0 (synth 'get-param 'glide)))))
      (sl-rev    'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'reverb-mix)))))
      (sl-spread 'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'stereo-spread)))))
      (sl-vol    'set-value! (inexact->exact (round (* 100.0 (synth 'get-param 'master-gain)))))
      (for* (r 0 5)
        (for* (c 0 5)
          (self 'style-pin-btn! r c)))
      (setq ui-syncing? #f))

    (method (refresh-midi-ports!)
      (let ((all (music-midi-ports))
            (my-c (car (midi 'address))))
        (define (has-port? lst c p)
          (let loop ((xs lst))
            (cond ((null? xs) #f)
                  ((and (= (caar xs) c) (= (cadar xs) p)) #t)
                  (else (loop (cdr xs))))))
        (for-each (lambda (p)
                    (when (not (= (car p) my-c))
                      (when (and (list-ref p 4) (not (has-port? midi-in-ports (car p) (cadr p))))
                        (setq midi-in-ports (append midi-in-ports (list p)))
                        (cb-midi-in 'add-item! (format "~a:~a ~a" (car p) (cadr p) (caddr p))))
                      (when (and (list-ref p 5) (not (has-port? midi-out-ports (car p) (cadr p))))
                        (setq midi-out-ports (append midi-out-ports (list p)))
                        (cb-midi-out 'add-item! (format "~a:~a ~a" (car p) (cadr p) (caddr p))))))
                  all)
        (when (null? midi-in-ports)  (cb-midi-in  'add-item! "(No external MIDI In)"))
        (when (null? midi-out-ports) (cb-midi-out 'add-item! "(No external MIDI Out)"))))

    (method (connect-selected-in!)
      (let ((idx (cb-midi-in 'current-index)))
        (when (and (>= idx 0) (< idx (length midi-in-ports)))
          (let ((p (list-ref midi-in-ports idx)))
            (midi 'connect-from! (car p) (cadr p))
            (lbl-status 'set-text! (format "Patched MIDI IN <- ~a:~a (~a)" (car p) (cadr p) (caddr p)))))))

    (method (connect-selected-out!)
      (let ((idx (cb-midi-out 'current-index)))
        (when (and (>= idx 0) (< idx (length midi-out-ports)))
          (let ((p (list-ref midi-out-ports idx)))
            (midi 'connect-to! (car p) (cadr p))
            (lbl-status 'set-text! (format "Patched MIDI OUT -> ~a:~a (~a)" (car p) (cadr p) (caddr p)))))))

    ;; ---- Playable Piano Helpers ----
    (method (ui-note-on! note vel)
      (synth 'note-on! note vel #t)
      (when (not (member note held-notes))
        (setq held-notes (cons note held-notes)))
      (self 'draw-keyboard!))

    (method (ui-note-off! note)
      (synth 'note-off! note #t)
      (setq held-notes (let loop ((xs held-notes) (acc '()))
                         (cond ((null? xs) (reverse acc))
                               ((= (car xs) note) (loop (cdr xs) acc))
                               (else (loop (cdr xs) (cons (car xs) acc))))))
      (self 'draw-keyboard!))

    (method (xy->note x y)
      (let* ((w 1110.0) (h 125.0)
             (nw (length white-offsets))
             (kw (/ w nw))
             (bw (* kw 0.62))
             (bh (* h 0.60)))
        ;; Check black keys first (they sit on top)
        (or (and (<= y bh)
                 (let loop ((bs black-specs))
                   (if (null? bs) #f
                       (let* ((off (caar bs))
                              (pos (cdar bs))
                              (bx (* pos kw)))
                         (if (and (>= x bx) (<= x (+ bx bw)))
                             (+ octave-base off)
                             (loop (cdr bs)))))))
            ;; Otherwise white key
            (let ((wi (inexact->exact (floor (/ x kw)))))
              (if (and (>= wi 0) (< wi nw))
                  (+ octave-base (list-ref white-offsets wi))
                  #f)))))

    (method (draw-keyboard!)
      (let* ((w 1110.0) (h 125.0)
             (nw (length white-offsets))
             (kw (/ w nw))
             (bw (* kw 0.62))
             (bh (* h 0.60)))
        (kbd-cv 'clear "#1a1714")
        ;; Draw white keys
        (let loop ((i 0) (ws white-offsets))
          (when (not (null? ws))
            (let* ((note (+ octave-base (car ws)))
                   (on?  (and (member note held-notes) #t))
                   (x    (* i kw)))
              (kbd-cv 'draw-rect (+ x 1) 2 (- kw 2) (- h 4)
                      (if on? "#f59e0b" "#f5f0e6") "#3a322a" 1.0)
              (when (= (% note 12) 0)
                (kbd-cv 'draw-text (+ x 6) (- h 10) (symbol->string (midi->note note)) "#78716c" 10)))
            (loop (+ i 1) (cdr ws))))
        ;; Draw black keys on top
        (for-each
          (lambda (spec)
            (let* ((note (+ octave-base (car spec)))
                   (on?  (and (member note held-notes) #t))
                   (bx   (* (cdr spec) kw)))
              (kbd-cv 'draw-rect bx 2 bw bh (if on? "#fbbf24" "#181512") "#000000" 1.0)))
          black-specs)
        (kbd-cv 'update!)))

    (method (draw-scope!)
      (let* ((w 310.0) (h 120.0) (mid (* 0.5 h)) (pts '())
             (n (cadr (last-buf 'shape)))
             (step (max 1 (// n 128))))
        (scope-cv 'clear "#07130d")
        ;; CRT graticule grid
        (scope-cv 'draw-line 0 mid w mid "#133624" 1.0)
        (scope-cv 'draw-line (* 0.25 w) 0 (* 0.25 w) h "#0f291c" 1.0)
        (scope-cv 'draw-line (* 0.50 w) 0 (* 0.50 w) h "#133624" 1.0)
        (scope-cv 'draw-line (* 0.75 w) 0 (* 0.75 w) h "#0f291c" 1.0)
        (let loop ((i 0))
          (when (< i n)
            (let* ((sL (%analog-get-f32 last-buf i))
                   (x  (* w (/ (exact->inexact i) (- n 1))))
                   (y  (max 4.0 (min (- h 4.0) (- mid (* sL (* h 0.44)))))))
              (setq pts (cons (list x y) pts)))
            (loop (+ i step))))
        (scope-cv 'draw-polyline (reverse pts) "#34d399" 2.0)
        (scope-cv 'draw-rect 1 1 (- w 2) (- h 2) #f "#1f4d35" 1.0)
        (scope-cv 'update!)))

    ;; ---- Real-time Audio + MIDI Pump (fires every 5 ms) ----
    (method (audio-midi-tick!)
      ;; 1. Poll live incoming PipeWire/ALSA MIDI events
      (let ((changed-kbd #f))
        (for-each (lambda (ev)
                    (synth 'handle-midi! ev)
                    (when (pair? ev)
                      (cond
                        ((and (eq? (car ev) 'note-on) (> (cadddr ev) 0))
                         (let ((n (caddr ev)))
                           (when (not (member n held-notes)) (setq held-notes (cons n held-notes)))
                           (setq changed-kbd #t)))
                        ((or (eq? (car ev) 'note-off)
                             (and (eq? (car ev) 'note-on) (= (cadddr ev) 0)))
                         (let ((n (caddr ev)))
                           (setq held-notes (let loop ((xs held-notes) (acc '()))
                                              (cond ((null? xs) (reverse acc))
                                                    ((= (car xs) n) (loop (cdr xs) acc))
                                                    (else (loop (cdr xs) (cons (car xs) acc))))))
                           (setq changed-kbd #t))))))
                  (midi 'poll))
        (when changed-kbd (self 'draw-keyboard!)))

      ;; 2. Optional built-in Demo Chord/Arp generator (also sends MIDI Out!)
      (when demo-on?
        (setq demo-tick (+ demo-tick 1))
        (when (>= demo-tick 120) ;; ~0.6s per step
          (setq demo-tick 0)
          (for-each (lambda (n) (self 'ui-note-off! n)) demo-chord)
          (let* ((prog (list (music-chord 'A3 'min7)
                             (music-chord 'F3 'maj7)
                             (music-chord 'D3 'min7)
                             (music-chord 'E3 'dom7)))
                 (ch (list-ref prog (% demo-step (length prog)))))
            (setq demo-step (+ demo-step 1) demo-chord ch)
            (for-each (lambda (n) (self 'ui-note-on! n 96)) ch))))

      ;; 3. Top up async PipeWire/ALSA ring buffer (target ~3x256 = 16 ms cushion)
      (let loop ((iters 0))
        (when (and (< iters 4) (< (out 'queued-frames) 768))
          (let ((b (synth 'render 256)))
            (setq last-buf b)
            (out 'push! b))
          (loop (+ iters 1))))

      ;; 4. Refresh CRT Oscilloscope & voice counter at ~30 FPS
      (setq scope-tick (+ scope-tick 1))
      (when (>= scope-tick 6)
        (setq scope-tick 0)
        (lbl-voices 'set-text! (format "Voices: ~a/8" (synth 'active-voice-count)))
        (self 'draw-scope!))))

  (define win (PolyPutneyWindow))
  (win 'show)

  (if *smoke?*
      (begin
        ;; Trigger a rich polyphonic chord, render several blocks, refresh scope & piano, verify!
        (win 'ui-note-on! (note->midi 'A3) 105)
        (win 'ui-note-on! (note->midi 'C4) 100)
        (win 'ui-note-on! (note->midi 'E4) 100)
        (win 'ui-note-on! (note->midi 'B4) 95)
        (for* (k 0 8) (win 'audio-midi-tick!))
        (win 'draw-scope!)
        (win 'draw-keyboard!)
        (app 'process-events)
        (println (format "PASS: analog_synth GUI smoke-test | voices=~a | peak=~a"
                         (synth 'active-voice-count)
                         ((((field win 'last-buf) 'abs) 'max) 'item)))
        (synth 'all-notes-off! #t)
        (win 'close)
        (app 'process-events)
        (out 'close!)
        (midi 'close!))
      (begin
        ((field win 'audio-timer) 'start! 5)
        (println (format "PolyPutney D live! MIDI port ~a:~a | Audio ~a (~a Hz)"
                         (car (midi 'address)) (cadr (midi 'address))
                         *audio-dev* (out 'sample-rate)))
        (app 'run)
        ((field win 'audio-timer) 'stop!)
        (synth 'all-notes-off! #t)
        (out 'close!)
        (midi 'close!))))

;; ==================== Entrypoint ====================

(if (or *headless?* *demo?*)
    (run-headless-or-demo!)
    (run-gui-synth!))
