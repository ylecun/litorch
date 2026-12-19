;; packages/midi_tracker/init.scm — LiTorch MIDI Tracker Library
;;
;; Load via: (import "midi_tracker")
;;
;; Full-featured classic-meets-modern MIDI Tracker library built for LiTorch:
;;   - `TrackerInstrument` : MIDI channel, GM Program, transpose, default velocity, built-in synth voice
;;   - `TrackerPattern`    : 2D grid of `(note inst vol fx fx-val)` cells with rich editing,
;;                           transpose, copy/paste, interpolation, humanize, Euclidean rhythms & arpeggios
;;   - `TrackerSong`       : Multi-pattern arrangement (order list), BPM/LPB/TPB/Swing, track mute/solo,
;;                           `.lttrk` project save/load, Standard MIDI File (`.mid` SMF) export & import,
;;                           and PyTorch piano-roll tensor export
;;   - `TrackerPlayer`     : Real-time & deterministic sub-tick sequencer supporting Arpeggio (`Axy`),
;;                           Pitch Slides (`Uxx`/`Dxx`), Note Delay (`Qxx`), Note Cut (`Kxx`), Retrigger (`Rxy`),
;;                           MIDI CC (`Pxx` Pan, `Mxx` Mod, `Fxx` Filter, `Exx` Expr), Tempo (`Txx`),
;;                           Pattern Jump/Break (`Bxx`/`Jxx`), 24 PPQN MIDI Clock, and zero-stuck-note tracking
;;   - `TrackerSynth`      : Built-in multi-timbral polyphonic PyTorch tensor synth + drum kit for instant
;;                           zero-setup auditioning alongside external ALSA/PipeWire/CoreMIDI output
;;   - Built-in Demo Songs : Electro Groove, Hardbop Quartet, Chiptune Arp

(define *tracker-has-music* (try (begin (import "music") #t) (catch _ #f)))

;; Load binary SMF (.mid) encoder/decoder
(let ((smf-path (or (resolve-load-path "packages/midi_tracker/smf_io.scm")
                    "packages/midi_tracker/smf_io.scm")))
  (load smf-path))

;; ==================== 1. Formatting & Music Theory Helpers ====================

(define %trk-note-names '#("C-" "C#" "D-" "D#" "E-" "F-" "F#" "G-" "G#" "A-" "A#" "B-"))
(define %trk-hex-digits '#("0" "1" "2" "3" "4" "5" "6" "7" "8" "9" "A" "B" "C" "D" "E" "F"))

(define (tracker-clamp x lo hi) (max lo (min hi x)))

(define (%trk-take xs n)
  (let loop ((ys xs) (k n) (acc '()))
    (if (or (null? ys) (<= k 0))
        (reverse acc)
        (loop (cdr ys) (- k 1) (cons (car ys) acc)))))

(define (tracker-midi->hz n)
  (* 440.0 (expt 2.0 (/ (- (exact->inexact n) 69.0) 12.0))))

(define (tracker-note->string note)
  "Format a tracker cell note (`0..127`, `'off`, `'cut`, or `#f`) as a 3-char string (`\"C-4\"`, `\"===\"`, `\"^^^\"`, `\"---\"`)."
  (cond
    ((not note) "---")
    ((eq? note 'off) "===")
    ((eq? note 'cut) "^^^")
    ((integer? note)
     (let* ((n   (tracker-clamp note 0 127))
            (pc  (modulo n 12))
            (oct (- (quotient n 12) 1)))
       (format "~a~a" (vector-ref %trk-note-names pc) (if (< oct 0) "-" oct))))
    (else "---")))

(define (tracker-hex2 val)
  "Format integer `0..255` as 2 uppercase hex digits, or `\"--\"` if `#f`."
  (if (integer? val)
      (let* ((v  (tracker-clamp val 0 255))
             (hi (quotient v 16))
             (lo (modulo v 16)))
        (string-append (vector-ref %trk-hex-digits hi)
                       (vector-ref %trk-hex-digits lo)))
      "--"))

(define (tracker-fx->string fx fx-val)
  "Format tracker effect command + hex parameter (e.g. `'A 55 -> \"A37\"`, `#f -> \"---\"`)."
  (if fx
      (string-append (symbol->string fx) (tracker-hex2 (or fx-val 0)))
      "---"))

(define (tracker-euclidean-rhythm pulses steps . rest)
  "Generate a Euclidean rhythm boolean list of length `steps` with `pulses` hits (optional `[rotation=0]`)."
  (let* ((rot (if (null? rest) 0 (car rest)))
         (n   (max 1 steps))
         (k   (max 0 (min n pulses)))
         (raw (let loop ((i 0) (acc '()))
                (if (>= i n)
                    (reverse acc)
                    (let* ((cur  (quotient (* i k) n))
                           (prev (if (= i 0) -1 (quotient (* (- i 1) k) n))))
                      (loop (+ i 1) (cons (> cur prev) acc)))))))
    (if (= (modulo rot n) 0)
        raw
        (let* ((v (list->vector raw))
               (r (modulo rot n)))
          (let loop ((i 0) (acc '()))
            (if (>= i n)
                (reverse acc)
                (loop (+ i 1) (cons (vector-ref v (modulo (- i r) n)) acc))))))))

;; ==================== 2. TrackerCell Helpers ====================
;; Cell representation: 5-element vector `#(note inst vol fx fx-val)`

(define (make-tracker-cell . rest)
  "Create a tracker cell vector `#(note inst vol fx fx-val)`."
  (let ((note (if (>= (length rest) 1) (list-ref rest 0) #f))
        (inst (if (>= (length rest) 2) (list-ref rest 1) #f))
        (vol  (if (>= (length rest) 3) (list-ref rest 2) #f))
        (fx   (if (>= (length rest) 4) (list-ref rest 3) #f))
        (fxv  (if (>= (length rest) 5) (list-ref rest 4) #f)))
    (vector note inst vol fx fxv)))

(define (tracker-cell-clone c)
  (vector (vector-ref c 0) (vector-ref c 1) (vector-ref c 2) (vector-ref c 3) (vector-ref c 4)))

(define (tracker-cell-empty? c)
  (and (not (vector-ref c 0)) (not (vector-ref c 1)) (not (vector-ref c 2)) (not (vector-ref c 3))))

(define (tracker-cell-note c)   (vector-ref c 0))
(define (tracker-cell-inst c)   (vector-ref c 1))
(define (tracker-cell-vol c)    (vector-ref c 2))
(define (tracker-cell-fx c)     (vector-ref c 3))
(define (tracker-cell-fx-val c) (vector-ref c 4))

;; ==================== 3. TrackerInstrument ====================

(define-class TrackerInstrument ()
  "MIDI Tracker Instrument definition: MIDI channel, GM Program, transpose, velocity, and built-in synth patch."
  (fields (id 0)
          (name "Lead Synth")
          (midi-channel 0)
          (program 80)
          (transpose 0)
          (default-vel 100)
          (synth-voice 'lead)
          (color "#4fc3f7"))

  (constructor args
    "Create TrackerInstrument: `(TrackerInstrument id name midi-ch program [synth-voice='lead] [color=\"#4fc3f7\"] [default-vel=100] [transpose=0])`."
    (when (>= (length args) 1) (setq id (list-ref args 0)))
    (when (>= (length args) 2) (setq name (list-ref args 1)))
    (when (>= (length args) 3) (setq midi-channel (tracker-clamp (list-ref args 2) 0 15)))
    (when (>= (length args) 4) (setq program (list-ref args 3)))
    (when (>= (length args) 5) (setq synth-voice (list-ref args 4)))
    (when (>= (length args) 6) (setq color (list-ref args 5)))
    (when (>= (length args) 7) (setq default-vel (tracker-clamp (list-ref args 6) 1 127)))
    (when (>= (length args) 8) (setq transpose (list-ref args 7))))

  (method (id)           id)
  (method (name)         name)
  (method (midi-channel) midi-channel)
  (method (program)      program)
  (method (transpose)    transpose)
  (method (default-vel)  default-vel)
  (method (synth-voice)  synth-voice)
  (method (color)        color)

  (method (set-name! s)         (setq name s) self)
  (method (set-midi-channel! c) (setq midi-channel (tracker-clamp c 0 15)) self)
  (method (set-program! p)      (setq program (if p (tracker-clamp p 0 127) #f)) self)
  (method (set-transpose! t)    (setq transpose (tracker-clamp t -36 36)) self)
  (method (set-default-vel! v)  (setq default-vel (tracker-clamp v 1 127)) self)
  (method (set-synth-voice! sv) (setq synth-voice sv) self)
  (method (set-color! c)        (setq color c) self)

  (method (to-sexp)
    (list 'inst id name midi-channel program synth-voice color default-vel transpose))

  (method (from-sexp! sx)
    (setq id           (list-ref sx 1)
          name         (list-ref sx 2)
          midi-channel (list-ref sx 3)
          program      (list-ref sx 4)
          synth-voice  (list-ref sx 5)
          color        (list-ref sx 6)
          default-vel  (list-ref sx 7)
          transpose    (list-ref sx 8))
    self))

(define (make-default-instruments)
  "Create a versatile 12-instrument bank spanning Synth, Keys, Winds/Brass, and Drums (Ch 10)."
  (vector
    (TrackerInstrument 0  "Sub Bass"    0 38 'bass     "#ff8a65" 108 0)
    (TrackerInstrument 1  "Acid 303"    1 39 'acid     "#ffd54f" 104 0)
    (TrackerInstrument 2  "FM E-Piano"  2 4  'epiano   "#4fc3f7" 96  0)
    (TrackerInstrument 3  "Saw Lead"    3 81 'lead     "#ce93d8" 104 0)
    (TrackerInstrument 4  "Warm Pad"    4 89 'pad      "#81c784" 84  0)
    (TrackerInstrument 5  "Pluck Bell"  5 10 'pluck    "#4dd0e1" 98  0)
    (TrackerInstrument 6  "Jazz Brass"  6 61 'brass    "#ffb74d" 102 0)
    (TrackerInstrument 7  "Woodwind"    7 68 'woodwind "#a5d6a7" 94  0)
    (TrackerInstrument 8  "Kick Drum"   9 0  'kick     "#ef5350" 120 0)
    (TrackerInstrument 9  "Snare Drum"  9 0  'snare    "#ff7043" 112 0)
    (TrackerInstrument 10 "Hi-Hat"      9 0  'hihat    "#ffee58" 92  0)
    (TrackerInstrument 11 "Clap / Perc" 9 0  'perc     "#ec407a" 104 0)))

;; ==================== 4. TrackerPattern ====================

(define-class TrackerPattern ()
  "2D MIDI Tracker Pattern (`num-rows x num-tracks`) of `(note inst vol fx fx-val)` cells."
  (fields (id 0)
          (name "Pattern 00")
          (num-tracks 8)
          (num-rows 64)
          cells)

  (constructor args
    "Create TrackerPattern: `(TrackerPattern [id=0] [num-tracks=8] [num-rows=64] [name=\"Pattern 00\"])`."
    (when (>= (length args) 1) (setq id (list-ref args 0)))
    (when (>= (length args) 2) (setq num-tracks (max 1 (min 16 (list-ref args 1)))))
    (when (>= (length args) 3) (setq num-rows (max 4 (min 256 (list-ref args 2)))))
    (setq name (if (>= (length args) 4) (list-ref args 3) (format "Pat ~a" (tracker-hex2 id))))
    (let ((v (make-vector (* num-rows num-tracks) #f)))
      (for* (i 0 (* num-rows num-tracks))
        (vector-set! v i (make-tracker-cell)))
      (setq cells v)))

  (method (id)         id)
  (method (name)       name)
  (method (num-tracks) num-tracks)
  (method (num-rows)   num-rows)
  (method (set-id! i)   (setq id i) self)
  (method (set-name! s) (setq name s) self)

  (method (%idx row trk)
    (+ (* (tracker-clamp row 0 (- num-rows 1)) num-tracks)
       (tracker-clamp trk 0 (- num-tracks 1))))

  (method (cell row trk)
    (vector-ref cells (self '%idx row trk)))

  (method (set-cell! row trk note inst vol fx fx-val)
    (when (and (>= row 0) (< row num-rows) (>= trk 0) (< trk num-tracks))
      (vector-set! cells (+ (* row num-tracks) trk)
                   (vector note inst vol fx fx-val)))
    self)

  (method (clear-cell! row trk)
    (self 'set-cell! row trk #f #f #f #f #f))

  (method (set-note! row trk note . rest)
    "Set note on `(row, trk)` with optional `[inst] [vol] [fx] [fx-val]`. Preserves existing FX if omitted."
    (when (and (>= row 0) (< row num-rows) (>= trk 0) (< trk num-tracks))
      (let* ((c    (self 'cell row trk))
             (inst (if (>= (length rest) 1) (list-ref rest 0) (vector-ref c 1)))
             (vol  (if (>= (length rest) 2) (list-ref rest 1) (vector-ref c 2)))
             (fx   (if (>= (length rest) 3) (list-ref rest 2) (vector-ref c 3)))
             (fxv  (if (>= (length rest) 4) (list-ref rest 3) (vector-ref c 4))))
        (vector-set! c 0 note)
        (vector-set! c 1 inst)
        (vector-set! c 2 vol)
        (vector-set! c 3 fx)
        (vector-set! c 4 fxv)))
    self)

  (method (set-off! row trk)
    (when (and (>= row 0) (< row num-rows) (>= trk 0) (< trk num-tracks))
      (let ((c (self 'cell row trk)))
        (vector-set! c 0 'off)
        (vector-set! c 1 #f)
        (vector-set! c 2 #f)))
    self)

  (method (set-cut! row trk)
    (when (and (>= row 0) (< row num-rows) (>= trk 0) (< trk num-tracks))
      (let ((c (self 'cell row trk)))
        (vector-set! c 0 'cut)
        (vector-set! c 1 #f)
        (vector-set! c 2 #f)))
    self)

  (method (set-inst! row trk inst)
    (when (and (>= row 0) (< row num-rows) (>= trk 0) (< trk num-tracks))
      (vector-set! (self 'cell row trk) 1 inst))
    self)

  (method (set-vol! row trk vol)
    (when (and (>= row 0) (< row num-rows) (>= trk 0) (< trk num-tracks))
      (vector-set! (self 'cell row trk) 2 (if vol (tracker-clamp vol 0 127) #f)))
    self)

  (method (set-fx! row trk fx fx-val)
    (when (and (>= row 0) (< row num-rows) (>= trk 0) (< trk num-tracks))
      (let ((c (self 'cell row trk)))
        (vector-set! c 3 fx)
        (vector-set! c 4 (if fx (tracker-clamp (or fx-val 0) 0 255) #f))))
    self)

  (method (clear-track! trk)
    (for* (r 0 num-rows) (self 'clear-cell! r trk))
    self)

  (method (clear-all!)
    (for* (r 0 num-rows)
      (for* (t 0 num-tracks) (self 'clear-cell! r t)))
    self)

  (method (clone . rest)
    (let* ((nid  (if (pair? rest) (car rest) id))
           (nnam (if (>= (length rest) 2) (cadr rest) (format "~a Copy" name)))
           (cp   (TrackerPattern nid num-tracks num-rows nnam)))
      (for* (r 0 num-rows)
        (for* (t 0 num-tracks)
          (let ((c (self 'cell r t)))
            (cp 'set-cell! r t (vector-ref c 0) (vector-ref c 1) (vector-ref c 2)
                           (vector-ref c 3) (vector-ref c 4)))))
      cp))

  (method (resize-rows! new-rows)
    (let* ((nr (max 4 (min 256 new-rows)))
           (nv (make-vector (* nr num-tracks) #f)))
      (for* (r 0 nr)
        (for* (t 0 num-tracks)
          (vector-set! nv (+ (* r num-tracks) t)
                       (if (< r num-rows)
                           (tracker-cell-clone (self 'cell r t))
                           (make-tracker-cell)))))
      (setq num-rows nr cells nv)
      self))

  (method (transpose-range! trk r0 r1 semitones)
    (let ((lo (max 0 (min r0 r1)))
          (hi (min (- num-rows 1) (max r0 r1))))
      (for* (r lo (+ hi 1))
        (let* ((c (self 'cell r trk))
               (n (vector-ref c 0)))
          (when (integer? n)
            (vector-set! c 0 (tracker-clamp (+ n semitones) 0 127))))))
    self)

  (method (transpose-track! trk semitones)
    (self 'transpose-range! trk 0 (- num-rows 1) semitones))

  (method (copy-region r0 t0 r1 t1)
    "Return a portable clipboard list of `(dr dt cell-clone)`."
    (let ((ra (max 0 (min r0 r1))) (rb (min (- num-rows 1) (max r0 r1)))
          (ta (max 0 (min t0 t1))) (tb (min (- num-tracks 1) (max t0 t1)))
          (out '()))
      (for* (r ra (+ rb 1))
        (for* (t ta (+ tb 1))
          (setq out (cons (list (- r ra) (- t ta) (tracker-cell-clone (self 'cell r t))) out))))
      (reverse out)))

  (method (paste-region! r0 t0 clip)
    (for-each
      (lambda (item)
        (let ((r (+ r0 (list-ref item 0)))
              (t (+ t0 (list-ref item 1)))
              (c (list-ref item 2)))
          (when (and (>= r 0) (< r num-rows) (>= t 0) (< t num-tracks))
            (self 'set-cell! r t (vector-ref c 0) (vector-ref c 1) (vector-ref c 2)
                  (vector-ref c 3) (vector-ref c 4)))))
      clip)
    self)

  (method (interpolate-vol! trk r0 r1 v0 v1)
    "Linearly ramp velocity on track `trk` across rows `[r0..r1]`."
    (let ((lo (max 0 (min r0 r1))) (hi (min (- num-rows 1) (max r0 r1))))
      (let ((span (max 1 (- hi lo))))
        (for* (r lo (+ hi 1))
          (let* ((u (/ (exact->inexact (- r lo)) span))
                 (v (inexact->exact (round (+ v0 (* u (- v1 v0)))))))
            (self 'set-vol! r trk v)))))
    self)

  (method (interpolate-fx! trk r0 r1 fx-sym v0 v1)
    "Linearly ramp effect `fx-sym` parameter from `v0` to `v1` across rows `[r0..r1]`."
    (let ((lo (max 0 (min r0 r1))) (hi (min (- num-rows 1) (max r0 r1))))
      (let ((span (max 1 (- hi lo))))
        (for* (r lo (+ hi 1))
          (let* ((u (/ (exact->inexact (- r lo)) span))
                 (v (inexact->exact (round (+ v0 (* u (- v1 v0)))))))
            (self 'set-fx! r trk fx-sym v)))))
    self)

  (method (humanize-vel! trk amount)
    "Add subtle random velocity variation `[-amount, +amount]` to all note cells on track `trk`."
    (for* (r 0 num-rows)
      (let* ((c (self 'cell r trk))
             (n (vector-ref c 0)))
        (when (integer? n)
          (let* ((base (or (vector-ref c 2) 100))
                 (rnd  (((tensor-randn '(1) 'dtype 'float32) 'item)))
                 (dv   (inexact->exact (round (* amount 0.6 rnd)))))
            (vector-set! c 2 (tracker-clamp (+ base dv) 16 127))))))
    self)

  (method (euclid-fill! trk pulses steps note inst . rest)
    "Fill track `trk` with a repeating Euclidean rhythm (`pulses` over `steps`), optional `[vel=104] [rot=0]`."
    (let* ((vel (if (>= (length rest) 1) (list-ref rest 0) 104))
           (rot (if (>= (length rest) 2) (list-ref rest 1) 0))
           (pat (list->vector (tracker-euclidean-rhythm pulses steps rot)))
           (len (vector-length pat)))
      (for* (r 0 num-rows)
        (if (vector-ref pat (modulo r len))
            (self 'set-note! r trk note inst (if (= (modulo r 4) 0) (min 127 (+ vel 10)) vel))
            (self 'clear-cell! r trk))))
    self)

  (method (arpeggio-fill! trk r0 r1 notes inst . rest)
    "Fill rows `[r0..r1]` on track `trk` cycling through MIDI `notes`, optional `[step=1] [vel=96]`."
    (let* ((step (if (>= (length rest) 1) (max 1 (list-ref rest 0)) 1))
           (vel  (if (>= (length rest) 2) (list-ref rest 1) 96))
           (nv   (list->vector notes))
           (nn   (max 1 (vector-length nv)))
           (idx  0))
      (let loop ((r (max 0 r0)))
        (when (and (<= r r1) (< r num-rows))
          (self 'set-note! r trk (vector-ref nv (modulo idx nn)) inst vel)
          (setq idx (+ idx 1))
          (loop (+ r step)))))
    self)

  (method (to-sexp)
    ;; Compact sparse serialization: only store non-empty cells!
    (let ((entries '()))
      (for* (r 0 num-rows)
        (for* (t 0 num-tracks)
          (let ((c (self 'cell r t)))
            (when (not (tracker-cell-empty? c))
              (setq entries (cons (list r t (vector-ref c 0) (vector-ref c 1)
                                        (vector-ref c 2) (vector-ref c 3) (vector-ref c 4))
                                  entries))))))
      (list 'pattern id name num-tracks num-rows (reverse entries))))

  (method (from-sexp! sx)
    (setq id         (list-ref sx 1)
          name       (list-ref sx 2)
          num-tracks (list-ref sx 3)
          num-rows   (list-ref sx 4))
    (let ((v (make-vector (* num-rows num-tracks) #f)))
      (for* (i 0 (* num-rows num-tracks))
        (vector-set! v i (make-tracker-cell)))
      (setq cells v))
    (for-each
      (lambda (e)
        (self 'set-cell! (list-ref e 0) (list-ref e 1) (list-ref e 2)
              (list-ref e 3) (list-ref e 4) (list-ref e 5) (list-ref e 6)))
      (list-ref sx 5))
    self))

;; ==================== 5. TrackerSong ====================

(define-class TrackerSong ()
  "Complete MIDI Tracker Song: metadata, timing, track routing, patterns, order list, instruments, and I/O."
  (fields (title "Untitled Song")
          (author "LiTorch")
          (bpm 124.0)
          (lpb 4)
          (tpb 6)
          (swing 0.0)
          (num-tracks 8)
          track-names
          track-channels
          track-muted
          track-solo
          patterns
          (order '(0))
          instruments)

  (constructor args
    "Create TrackerSong: `(TrackerSong [title=\"Untitled\"] [bpm=124] [lpb=4] [num-tracks=8] [rows=64])`."
    (let ((t   (if (>= (length args) 1) (list-ref args 0) "Untitled Song"))
          (b   (if (>= (length args) 2) (exact->inexact (list-ref args 1)) 124.0))
          (l   (if (>= (length args) 3) (list-ref args 2) 4))
          (nt  (if (>= (length args) 4) (max 1 (min 16 (list-ref args 3))) 8))
          (nr  (if (>= (length args) 5) (list-ref args 4) 64)))
      (setq title t bpm b lpb l num-tracks nt
            track-names    (make-vector nt "TRK")
            track-channels (make-vector nt 0)
            track-muted    (make-vector nt #f)
            track-solo     (make-vector nt #f)
            instruments    (make-default-instruments)
            patterns       (list (TrackerPattern 0 nt nr "Pat 00"))
            order          '(0))
      (let ((def-names '#("BASS" "ACID" "KEYS" "LEAD" "PAD" "KICK" "SNARE" "HATS"
                          "TRK9" "TRK10" "TRK11" "TRK12" "TRK13" "TRK14" "TRK15" "TRK16"))
            (def-chs   '#(0 1 2 3 4 9 9 9 5 6 7 8 10 11 12 13)))
        (for* (i 0 nt)
          (vector-set! track-names i (vector-ref def-names i))
          (vector-set! track-channels i (vector-ref def-chs i))))))

  ;; Metadata & Timing
  (method (title)  title)
  (method (author) author)
  (method (bpm)    bpm)
  (method (lpb)    lpb)
  (method (tpb)    tpb)
  (method (swing)  swing)
  (method (num-tracks) num-tracks)

  (method (set-title! s)  (setq title s) self)
  (method (set-author! s) (setq author s) self)
  (method (set-bpm! b)    (setq bpm (tracker-clamp (exact->inexact b) 30.0 300.0)) self)
  (method (set-lpb! l)    (setq lpb (tracker-clamp l 1 16)) self)
  (method (set-tpb! t)    (setq tpb (tracker-clamp t 1 24)) self)
  (method (set-swing! sw) (setq swing (tracker-clamp (exact->inexact sw) 0.0 0.45)) self)

  (method (row-duration-ms)  (/ 60000.0 (* bpm lpb)))
  (method (tick-duration-ms) (/ 60000.0 (* bpm lpb tpb)))

  ;; Track routing & Mute/Solo
  (method (track-name i)        (vector-ref track-names (tracker-clamp i 0 (- num-tracks 1))))
  (method (set-track-name! i s) (vector-set! track-names (tracker-clamp i 0 (- num-tracks 1)) s) self)
  (method (track-channel i)        (vector-ref track-channels (tracker-clamp i 0 (- num-tracks 1))))
  (method (set-track-channel! i c) (vector-set! track-channels (tracker-clamp i 0 (- num-tracks 1)) (tracker-clamp c 0 15)) self)
  (method (track-muted? i)      (vector-ref track-muted (tracker-clamp i 0 (- num-tracks 1))))
  (method (track-solo? i)       (vector-ref track-solo  (tracker-clamp i 0 (- num-tracks 1))))
  (method (set-mute! i b)       (vector-set! track-muted (tracker-clamp i 0 (- num-tracks 1)) b) self)
  (method (toggle-mute! i)
    (let ((ti (tracker-clamp i 0 (- num-tracks 1))))
      (vector-set! track-muted ti (not (vector-ref track-muted ti))))
    self)
  (method (toggle-solo! i)
    (let ((ti (tracker-clamp i 0 (- num-tracks 1))))
      (vector-set! track-solo ti (not (vector-ref track-solo ti))))
    self)
  (method (any-solo?)
    (let loop ((i 0))
      (cond ((>= i num-tracks) #f)
            ((vector-ref track-solo i) #t)
            (else (loop (+ i 1))))))
  (method (track-audible? i)
    (let ((ti (tracker-clamp i 0 (- num-tracks 1))))
      (if (self 'any-solo?)
          (vector-ref track-solo ti)
          (not (vector-ref track-muted ti)))))

  ;; Instruments
  (method (num-instruments) (vector-length instruments))
  (method (instrument i)
    (if (and (integer? i) (>= i 0) (< i (vector-length instruments)))
        (vector-ref instruments i)
        #f))
  (method (set-instrument! i inst)
    (when (and (>= i 0) (< i (vector-length instruments)))
      (vector-set! instruments i inst))
    self)

  ;; Patterns
  (method (num-patterns) (length patterns))
  (method (pattern i)
    (list-ref patterns (tracker-clamp i 0 (- (length patterns) 1))))
  (method (add-pattern! . rest)
    (let* ((nid  (length patterns))
           (name (if (pair? rest) (car rest) (format "Pat ~a" (tracker-hex2 nid))))
           (nr   (if (>= (length rest) 2) (cadr rest) ((car patterns) 'num-rows)))
           (p    (TrackerPattern nid num-tracks nr name)))
      (setq patterns (append patterns (list p)))
      nid))
  (method (duplicate-pattern! src-idx)
    (let* ((nid (length patterns))
           (src (self 'pattern src-idx))
           (cp  (src 'clone nid (format "Pat ~a" (tracker-hex2 nid)))))
      (setq patterns (append patterns (list cp)))
      nid))

  ;; Song Order List
  (method (order) order)
  (method (order-length) (length order))
  (method (set-order! ord-list)
    (setq order (if (pair? ord-list) ord-list '(0)))
    self)
  (method (order-set! pos pat-idx)
    (let ((pi (tracker-clamp pat-idx 0 (- (length patterns) 1)))
          (v  (list->vector order)))
      (when (and (>= pos 0) (< pos (vector-length v)))
        (vector-set! v pos pi)
        (setq order (vector->list v))))
    self)
  (method (order-insert! pos pat-idx)
    (let ((pi (tracker-clamp pat-idx 0 (- (length patterns) 1))))
      (let loop ((xs order) (i 0) (acc '()))
        (cond
          ((= i pos) (setq order (append (reverse acc) (list pi) xs)))
          ((null? xs) (setq order (reverse (cons pi acc))))
          (else (loop (cdr xs) (+ i 1) (cons (car xs) acc))))))
    self)
  (method (order-remove! pos)
    (when (> (length order) 1)
      (let loop ((xs order) (i 0) (acc '()))
        (cond
          ((null? xs) (setq order (reverse acc)))
          ((= i pos)  (setq order (append (reverse acc) (cdr xs))))
          (else       (loop (cdr xs) (+ i 1) (cons (car xs) acc))))))
    self)
  (method (order-move! pos delta)
    (let* ((v   (list->vector order))
           (n   (vector-length v))
           (dst (tracker-clamp (+ pos delta) 0 (- n 1))))
      (when (and (>= pos 0) (< pos n) (not (= pos dst)))
        (let ((tmp (vector-ref v pos)))
          (vector-set! v pos (vector-ref v dst))
          (vector-set! v dst tmp)
          (setq order (vector->list v)))))
    self)

  ;; Piano-Roll Tensor Bridge for LiTorch Neural / ML Workflows
  (method (to-piano-roll-tensor)
    "Render the full song order list as a `[total-rows, 128]` float32 PyTorch piano-roll tensor (values in 0..1)."
    (let* ((total-rows (let loop ((os order) (s 0))
                         (if (null? os) s (loop (cdr os) (+ s ((self 'pattern (car os)) 'num-rows))))))
           (flat       (make-vector (* total-rows 128) 0.0))
           (active     (make-vector num-tracks #f))
           (g-row      0))
      (for-each
        (lambda (pi)
          (let* ((pat (self 'pattern pi))
                 (nr  (pat 'num-rows)))
            (for* (r 0 nr)
              (for* (t 0 num-tracks)
                (when (self 'track-audible? t)
                  (let* ((c    (pat 'cell r t))
                         (note (vector-ref c 0))
                         (inst (and (vector-ref c 1) (self 'instrument (vector-ref c 1))))
                         (vel  (or (vector-ref c 2) (if inst (inst 'default-vel) 100))))
                    (cond
                      ((or (eq? note 'off) (eq? note 'cut)) (vector-set! active t #f))
                      ((integer? note)
                       (let ((mn (tracker-clamp (+ note (if inst (inst 'transpose) 0)) 0 127)))
                         (vector-set! active t (cons mn (/ (exact->inexact vel) 127.0))))))
                    (let ((a (vector-ref active t)))
                      (when a
                        (let ((idx (+ (* g-row 128) (car a))))
                          (vector-set! flat idx (max (vector-ref flat idx) (cdr a)))))))))
              (setq g-row (+ g-row 1)))))
        order)
      ((tensor (vector->list flat) 'dtype 'float32) 'reshape (list total-rows 128))))

  ;; Lossless `.lttrk` Project Serialization & SMF `.mid` Export
  (method (to-sexp)
    (list 'litorch-midi-tracker-v1
          (list 'title title)
          (list 'author author)
          (list 'bpm bpm)
          (list 'lpb lpb)
          (list 'tpb tpb)
          (list 'swing swing)
          (list 'num-tracks num-tracks)
          (list 'track-names (vector->list track-names))
          (list 'track-channels (vector->list track-channels))
          (list 'order order)
          (list 'instruments (map (lambda (in) (in 'to-sexp)) (vector->list instruments)))
          (list 'patterns (map (lambda (p) (p 'to-sexp)) patterns))))

  (method (save-project! path)
    "Save lossless `.lttrk` tracker project file to `path`."
    (write-file path (format "~s\n" (self 'to-sexp)))
    self)

  (method (export-midi! path . rest)
    "Export full song arrangement to a Standard MIDI File (`.mid`, SMF Format 1)."
    (apply smf-export-song! self path rest)))

(define (tracker-load-project path)
  "Load a `.lttrk` project file and return a `TrackerSong`."
  (let* ((raw (read-string (read-file path))))
    (when (not (and (pair? raw) (eq? (car raw) 'litorch-midi-tracker-v1)))
      (error "tracker-load-project: invalid .lttrk project file" path))
    (let* ((al   (cdr raw))
           (get  (lambda (k def) (let ((p (assq k al))) (if p (cadr p) def))))
           (nt   (get 'num-tracks 8))
           (song (TrackerSong (get 'title "Loaded Song") (get 'bpm 120.0) (get 'lpb 4) nt 64)))
      (song 'set-author! (get 'author "LiTorch"))
      (song 'set-tpb!    (get 'tpb 6))
      (song 'set-swing!  (get 'swing 0.0))
      (let ((tns (get 'track-names #f))
            (tcs (get 'track-channels #f)))
        (when (pair? tns)
          (let loop ((i 0) (xs tns))
            (when (and (< i nt) (pair? xs))
              (song 'set-track-name! i (car xs))
              (loop (+ i 1) (cdr xs)))))
        (when (pair? tcs)
          (let loop ((i 0) (xs tcs))
            (when (and (< i nt) (pair? xs))
              (song 'set-track-channel! i (car xs))
              (loop (+ i 1) (cdr xs))))))
      ;; Load instruments
      (let ((ins (get 'instruments #f)))
        (when (pair? ins)
          (let ((iv (make-vector (length ins) #f)))
            (let loop ((i 0) (xs ins))
              (when (pair? xs)
                (let ((inst (TrackerInstrument)))
                  (inst 'from-sexp! (car xs))
                  (vector-set! iv i inst))
                (loop (+ i 1) (cdr xs))))
            (set-field! song 'instruments iv))))
      ;; Load patterns
      (let ((ps (get 'patterns #f)))
        (when (pair? ps)
          (let ((loaded (map (lambda (psx)
                               (let ((p (TrackerPattern 0 nt 64)))
                                 (p 'from-sexp! psx)
                                 p))
                             ps)))
            (set-field! song 'patterns loaded))))
      (song 'set-order! (get 'order '(0)))
      song)))

(define (tracker-import-midi path . rest)
  "Import a Standard MIDI File (`.mid`) into a `TrackerSong`."
  (apply smf-import-song path rest))

;; ==================== 6. TrackerPlayer (Real-Time Sub-Tick MIDI Sequencer) ====================

(define-class TrackerPlayer ()
  "Sub-tick MIDI Tracker Sequencer driving external `MidiOut` AND/OR an internal synth callback.
Supports Song & Pattern-Loop modes, Arpeggio (`Axy`), Pitch Bend (`Uxx`/`Dxx`), Note Delay (`Qxx`),
Note Cut (`Kxx`), Retrigger (`Rxy`), CC (`Pxx`/`Mxx`/`Fxx`/`Exx`), Tempo (`Txx`), Pattern Jump/Break
(`Bxx`/`Jxx`), 24 PPQN MIDI Clock, Swing, Mute/Solo, and clean per-track Note-Off tracking."
  (fields song
          (midi-out #f)
          (on-event #f)
          (playing? #f)
          (loop-pattern? #f)
          (send-clock? #f)
          (order-idx 0)
          (pat-idx 0)
          (row 0)
          (sub-tick 0)
          (last-ms 0.0)
          (accum-ms 0.0)
          (clock-accum-ms 0.0)
          active-notes   ;; vector[nt]: #f or (list sounded-note ch base-note inst-idx vel)
          track-levels   ;; vector[nt]: 0.0..1.0 decaying activity meter
          sent-progs     ;; vector[16]: last program sent per MIDI channel
          fx-state       ;; vector[nt]: alist of active sub-tick FX state
          (pending-jump #f)
          (pending-break #f)
          (midi-tx-ticks 0))

  (constructor args
    "Create TrackerPlayer: `(TrackerPlayer song [midi-out=#f] [on-event=#f])`."
    (setq song (car args))
    (when (>= (length args) 2) (setq midi-out (cadr args)))
    (when (>= (length args) 3) (setq on-event (caddr args)))
    (self '%init-arrays!))

  (method (%init-arrays!)
    (let ((nt (song 'num-tracks)))
      (setq active-notes (make-vector nt #f)
            track-levels (make-vector nt 0.0)
            sent-progs   (make-vector 16 #f)
            fx-state     (make-vector nt '()))))

  (method (song)          song)
  (method (set-song! s)
    (self 'stop!)
    (setq song s order-idx 0 pat-idx (car (s 'order)) row 0 sub-tick 0)
    (self '%init-arrays!)
    self)
  (method (set-midi-out! m)       (setq midi-out m) self)
  (method (set-event-callback! f) (setq on-event f) self)
  (method (set-send-clock! b)     (setq send-clock? b) self)
  (method (playing?)              playing?)
  (method (loop-pattern?)         loop-pattern?)
  (method (order-idx)             order-idx)
  (method (pat-idx)               pat-idx)
  (method (row)                   row)
  (method (sub-tick)              sub-tick)
  (method (midi-tx-active?)       (> midi-tx-ticks 0))
  (method (track-level t)
    (if (and (>= t 0) (< t (vector-length track-levels)))
        (vector-ref track-levels t)
        0.0))

  (method (%emit! trk ev)
    "Emit a MIDI event to both `midi-out` and `on-event` callback."
    (setq midi-tx-ticks 6)
    (when midi-out
      (try
        (case (car ev)
          ((note-on)        (midi-out 'note-on!        (list-ref ev 1) (list-ref ev 2) (list-ref ev 3)))
          ((note-off)       (midi-out 'note-off!       (list-ref ev 1) (list-ref ev 2) 0))
          ((cc)             (midi-out 'cc!             (list-ref ev 1) (list-ref ev 2) (list-ref ev 3)))
          ((program-change) (midi-out 'program-change! (list-ref ev 1) (list-ref ev 2)))
          ((pitch-bend)     (midi-out 'pitch-bend!     (list-ref ev 1) (list-ref ev 2)))
          ((start)          (midi-out 'start!))
          ((stop)           (midi-out 'stop!))
          ((clock)          (midi-out 'clock!)))
        (catch _ #f)))
    (when on-event
      (on-event trk ev)))

  (method (%track-note-off! trk)
    (let ((a (vector-ref active-notes trk)))
      (when a
        (self '%emit! trk (list 'note-off (list-ref a 1) (list-ref a 0) (list-ref a 3)))
        (vector-set! active-notes trk #f))))

  (method (panic!)
    "Immediately silence every sounding track and send MIDI CC 123 (All Notes Off)."
    (for* (t 0 (vector-length active-notes))
      (self '%track-note-off! t)
      (vector-set! fx-state t '()))
    (when midi-out
      (try (midi-out 'all-notes-off!) (catch _ #f)))
    (when on-event
      (on-event -1 (list 'all-notes-off)))
    self)

  (method (audition-note! note inst-idx . rest)
    "Audition a single note immediately (e.g. while typing on QWERTY keyboard)."
    (let* ((vel  (if (pair? rest) (car rest) #f))
           (inst (song 'instrument inst-idx))
           (ch   (if inst (inst 'midi-channel) 0))
           (prog (and inst (inst 'program)))
           (mn   (tracker-clamp (+ note (if inst (inst 'transpose) 0)) 0 127))
           (vv   (tracker-clamp (or vel (if inst (inst 'default-vel) 100)) 1 127)))
      (when (and prog (not (equal? (vector-ref sent-progs ch) prog)))
        (self '%emit! -1 (list 'program-change ch prog))
        (vector-set! sent-progs ch prog))
      (self '%emit! -1 (list 'note-on ch mn vv inst-idx))
      mn))

  (method (audition-off! note inst-idx)
    (let* ((inst (song 'instrument inst-idx))
           (ch   (if inst (inst 'midi-channel) 0))
           (mn   (tracker-clamp (+ note (if inst (inst 'transpose) 0)) 0 127)))
      (self '%emit! -1 (list 'note-off ch mn inst-idx))))

  (method (set-position! o-idx r)
    (let* ((olen (song 'order-length))
           (oi   (tracker-clamp o-idx 0 (- olen 1)))
           (pi   (list-ref (song 'order) oi))
           (pat  (song 'pattern pi)))
      (setq order-idx oi
            pat-idx   pi
            row       (tracker-clamp r 0 (- (pat 'num-rows) 1))
            sub-tick  0))
    self)

  (method (play-song! . rest)
    (let ((start-o (if (>= (length rest) 1) (list-ref rest 0) order-idx))
          (start-r (if (>= (length rest) 2) (list-ref rest 1) 0)))
      (self 'panic!)
      (self 'set-position! start-o start-r)
      (setq playing? #t loop-pattern? #f
            pending-jump #f pending-break #f
            last-ms (time-ms) accum-ms 0.0 clock-accum-ms 0.0)
      (when send-clock? (self '%emit! -1 (list 'start)))
      ;; Fire row 0 tick 0 immediately for zero-latency start!
      (self '%fire-current-tick!))
    self)

  (method (play-pattern! . rest)
    (let ((p-idx   (if (>= (length rest) 1) (list-ref rest 0) pat-idx))
          (start-r (if (>= (length rest) 2) (list-ref rest 1) 0)))
      (self 'panic!)
      (let ((pat (song 'pattern p-idx)))
        (setq pat-idx  (tracker-clamp p-idx 0 (- (song 'num-patterns) 1))
              row      (tracker-clamp start-r 0 (- (pat 'num-rows) 1))
              sub-tick 0
              playing? #t loop-pattern? #t
              pending-jump #f pending-break #f
              last-ms (time-ms) accum-ms 0.0 clock-accum-ms 0.0)
        (when send-clock? (self '%emit! -1 (list 'start)))
        (self '%fire-current-tick!)))
    self)

  (method (stop!)
    (when (and playing? send-clock?)
      (self '%emit! -1 (list 'stop)))
    (setq playing? #f sub-tick 0 pending-jump #f pending-break #f)
    (self 'panic!)
    self)

  (method (%trigger-cell! trk cell)
    (let* ((note   (vector-ref cell 0))
           (inst-i (vector-ref cell 1))
           (vol    (vector-ref cell 2))
           (fx     (vector-ref cell 3))
           (fxv    (or (vector-ref cell 4) 0))
           (inst   (and inst-i (song 'instrument inst-i)))
           (ch     (if inst (inst 'midi-channel) (song 'track-channel trk)))
           (prog   (and inst (inst 'program)))
           (vel    (tracker-clamp (or vol (if inst (inst 'default-vel) 100)) 1 127))
           (trans  (if inst (inst 'transpose) 0)))
      ;; Reset pitch bend when starting a fresh note without an active slide
      (when (and (integer? note) (not (eq? fx 'U)) (not (eq? fx 'D)))
        (self '%emit! trk (list 'pitch-bend ch 0)))
      ;; Send Program Change if changed
      (when (and prog (not (equal? (vector-ref sent-progs ch) prog)))
        (self '%emit! trk (list 'program-change ch prog))
        (vector-set! sent-progs ch prog))
      ;; Note trigger / Note Off / Note Cut
      (cond
        ((or (eq? note 'off) (eq? note 'cut))
         (self '%track-note-off! trk))
        ((integer? note)
         (let ((mn (tracker-clamp (+ note trans) 0 127)))
           (self '%track-note-off! trk)
           (self '%emit! trk (list 'note-on ch mn vel (or inst-i 0)))
           (vector-set! active-notes trk (list mn ch mn (or inst-i 0) vel))
           (vector-set! track-levels trk (min 1.0 (+ 0.25 (* 0.75 (/ (exact->inexact vel) 127.0))))))))))

  (method (%fire-current-tick!)
    (let* ((pat (song 'pattern pat-idx))
           (nt  (song 'num-tracks))
           (tpb (song 'tpb)))
      (for* (trk 0 nt)
        (if (not (song 'track-audible? trk))
            (when (vector-ref active-notes trk)
              (self '%track-note-off! trk))
            (let* ((cell (pat 'cell row trk))
                   (fx   (vector-ref cell 3))
                   (fxv  (or (vector-ref cell 4) 0)))
              (if (= sub-tick 0)
                  ;; --- Row boundary (sub-tick 0) ---
                  (begin
                    (vector-set! fx-state trk '())
                    ;; Delayed note (`Qxx`): defer trigger to sub-tick `xx`
                    (if (and (eq? fx 'Q) (> fxv 0) (< fxv tpb))
                        (vector-set! fx-state trk (list (cons 'delay fxv) (cons 'cell cell)))
                        (self '%trigger-cell! trk cell))
                    ;; Immediate row-0 FX commands
                    (let* ((inst (and (vector-ref cell 1) (song 'instrument (vector-ref cell 1))))
                           (ch   (if inst (inst 'midi-channel) (song 'track-channel trk))))
                      (cond
                        ((eq? fx 'A) ;; Arpeggio Axy
                         (when (> fxv 0)
                           (vector-set! fx-state trk (list (cons 'arp (list 0 (quotient fxv 16) (modulo fxv 16)))))))
                        ((eq? fx 'U) ;; Pitch Bend Up
                         (vector-set! fx-state trk (list (cons 'slide (* fxv 64)) (cons 'pb 0) (cons 'ch ch))))
                        ((eq? fx 'D) ;; Pitch Bend Down
                         (vector-set! fx-state trk (list (cons 'slide (* -64 fxv)) (cons 'pb 0) (cons 'ch ch))))
                        ((eq? fx 'K) ;; Note Cut after xx ticks
                         (vector-set! fx-state trk (list (cons 'cut (max 1 fxv)))))
                        ((eq? fx 'R) ;; Retrigger every y ticks
                         (let ((iv (max 1 (modulo fxv 16)))
                               (vd (quotient fxv 16)))
                           (vector-set! fx-state trk (list (cons 'retrig iv) (cons 'vdrop vd) (cons 'cell cell)))))
                        ((eq? fx 'P) (self '%emit! trk (list 'cc ch 10 (min 127 fxv))))
                        ((eq? fx 'M) (self '%emit! trk (list 'cc ch 1  (min 127 fxv))))
                        ((eq? fx 'F) (self '%emit! trk (list 'cc ch 74 (min 127 fxv))))
                        ((eq? fx 'E) (self '%emit! trk (list 'cc ch 11 (min 127 fxv))))
                        ((eq? fx 'T) (when (>= fxv 32) (song 'set-bpm! (exact->inexact fxv))))
                        ((eq? fx 'B) (setq pending-jump fxv))
                        ((eq? fx 'J) (setq pending-break fxv)))))
                  ;; --- Sub-tick > 0: execute active per-track continuous/delayed FX ---
                  (let ((fst (vector-ref fx-state trk)))
                    (when (pair? fst)
                      ;; Note Delay Qxx
                      (let ((dp (assq 'delay fst)))
                        (when (and dp (= sub-tick (cdr dp)))
                          (self '%trigger-cell! trk (cdr (assq 'cell fst)))))
                      ;; Note Cut Kxx
                      (let ((cp (assq 'cut fst)))
                        (when (and cp (= sub-tick (cdr cp)))
                          (self '%track-note-off! trk)))
                      ;; Retrigger Rxy
                      (let ((rp (assq 'retrig fst)))
                        (when (and rp (= (modulo sub-tick (cdr rp)) 0))
                          (self '%trigger-cell! trk (cdr (assq 'cell fst)))))
                      ;; Arpeggio Axy
                      (let ((ap (assq 'arp fst))
                            (an (vector-ref active-notes trk)))
                        (when (and ap an)
                          (let* ((offs (cdr ap))
                                 (semi (list-ref offs (modulo sub-tick 3)))
                                 (base (list-ref an 2))
                                 (ch   (list-ref an 1))
                                 (inst (list-ref an 3))
                                 (vel  (list-ref an 4))
                                 (nn   (tracker-clamp (+ base semi) 0 127)))
                            (when (not (= nn (list-ref an 0)))
                              (self '%emit! trk (list 'note-off ch (list-ref an 0) inst))
                              (self '%emit! trk (list 'note-on  ch nn vel inst))
                              (vector-set! active-notes trk (list nn ch base inst vel))))))
                      ;; Pitch Bend Slide Uxx / Dxx
                      (let ((sp (assq 'slide fst)))
                        (when sp
                          (let* ((pb-cell (assq 'pb fst))
                                 (ch-cell (assq 'ch fst))
                                 (npb     (tracker-clamp (+ (cdr pb-cell) (cdr sp)) -8192 8191)))
                            (set-cdr! pb-cell npb)
                            (self '%emit! trk (list 'pitch-bend (cdr ch-cell) npb)))))))))))))

  (method (step-tick!)
    "Advance sequencer by exactly 1 sub-tick and fire any MIDI events. Deterministic for tests & offline rendering."
    (when playing?
      (let* ((tpb (song 'tpb))
             (pat (song 'pattern pat-idx))
             (nr  (pat 'num-rows)))
        (setq sub-tick (+ sub-tick 1))
        (when (>= sub-tick tpb)
          (setq sub-tick 0)
          (cond
            (pending-jump
             (let ((target (tracker-clamp pending-jump 0 (- (song 'order-length) 1))))
               (setq pending-jump #f pending-break #f
                     order-idx target
                     pat-idx   (list-ref (song 'order) target)
                     row       0)))
            (pending-break
             (let* ((brk  pending-break)
                    (olen (song 'order-length)))
               (setq pending-break #f)
               (when (not loop-pattern?)
                 (setq order-idx (modulo (+ order-idx 1) olen)
                       pat-idx   (list-ref (song 'order) order-idx)))
               (let ((npat (song 'pattern pat-idx)))
                 (setq row (tracker-clamp brk 0 (- (npat 'num-rows) 1))))))
            (else
             (setq row (+ row 1))
             (when (>= row nr)
               (setq row 0)
               (when (not loop-pattern?)
                 (setq order-idx (modulo (+ order-idx 1) (song 'order-length))
                       pat-idx   (list-ref (song 'order) order-idx)))))))
        (self '%fire-current-tick!)))
    self)

  (method (advance-to-ms! now-ms)
    "Real-time monotonic clock step called from UI timer (e.g. every 8–16 ms). Handles swing & 24 PPQN clock."
    ;; Decay visual track meters and TX LED
    (when (> midi-tx-ticks 0) (setq midi-tx-ticks (- midi-tx-ticks 1)))
    (for* (t 0 (vector-length track-levels))
      (vector-set! track-levels t (* 0.86 (vector-ref track-levels t))))

    (when playing?
      (let ((dt (max 0.0 (min 100.0 (- now-ms last-ms)))))
        (setq last-ms now-ms
              accum-ms (+ accum-ms dt)
              clock-accum-ms (+ clock-accum-ms dt))
        ;; 24 PPQN MIDI Clock
        (when send-clock?
          (let ((clk-ms (/ 60000.0 (* (song 'bpm) 24.0))))
            (let cloop ((iters 0))
              (when (and (>= clock-accum-ms clk-ms) (< iters 12))
                (setq clock-accum-ms (- clock-accum-ms clk-ms))
                (self '%emit! -1 (list 'clock))
                (cloop (+ iters 1))))))
        ;; Sub-tick step (incorporates groove swing on even vs odd rows)
        (let loop ((iters 0))
          (let* ((base-ms (song 'tick-duration-ms))
                 (sw      (song 'swing))
                 (row-mul (if (= (modulo row 2) 0) (+ 1.0 sw) (- 1.0 sw)))
                 (step-ms (max 2.0 (* base-ms row-mul))))
            (when (and playing? (>= accum-ms step-ms) (< iters 12))
              (setq accum-ms (- accum-ms step-ms))
              (self 'step-tick!)
              (loop (+ iters 1)))))))
    self))

;; ==================== 7. TrackerSynth (Built-in Multi-Timbral PyTorch Synth + Drums) ====================

(define-class TrackerSynth ()
  "Built-in multi-timbral polyphonic PyTorch synthesizer + drum kit for instant tracker playback.
Renders stereo `[2, nframes]` float32 tensors with per-channel pan, brightness, pitch-bend, and drums."
  (fields (sr 48000.0)
          (master-gain 0.72)
          (voices '())       ;; melodic voices: (list ch note hz phase amp env rel? voice-type)
          (drums  '())       ;; percussive voices: (list kind age-s amp pan)
          (ch-pan   (make-vector 16 0.5))
          (ch-brt   (make-vector 16 0.75))
          (ch-pb    (make-vector 16 0.0))  ;; semitones (-2..+2)
          (ch-expr  (make-vector 16 1.0))
          (ch-voice (vector 'bass 'acid 'epiano 'lead 'pad 'pluck 'brass 'woodwind
                            'lead 'kick 'lead 'lead 'lead 'lead 'lead 'lead)))

  (constructor args
    "Create TrackerSynth: `(TrackerSynth [sr=48000.0])`."
    (when (>= (length args) 1) (setq sr (exact->inexact (car args)))))

  (method (sync-instruments! song)
    (for* (i 0 (song 'num-instruments))
      (let ((in (song 'instrument i)))
        (when (and in (not (= (in 'midi-channel) 9)))
          (vector-set! ch-voice (in 'midi-channel) (in 'synth-voice)))))
    self)

  (method (handle-event! ev . rest)
    "Process an event emitted by `TrackerPlayer` (`note-on`, `note-off`, `cc`, `pitch-bend`, `all-notes-off`)."
    (let ((song (if (pair? rest) (car rest) #f)))
      (when (pair? ev)
        (case (car ev)
          ((all-notes-off)
           (setq voices '()))
          ((cc)
           (let ((ch (tracker-clamp (list-ref ev 1) 0 15))
                 (cc (list-ref ev 2))
                 (v  (/ (exact->inexact (tracker-clamp (list-ref ev 3) 0 127)) 127.0)))
             (cond ((= cc 10)  (vector-set! ch-pan  ch v))
                   ((= cc 74)  (vector-set! ch-brt  ch (+ 0.15 (* 0.85 v))))
                   ((= cc 11)  (vector-set! ch-expr ch (+ 0.10 (* 0.90 v))))
                   ((= cc 123) (setq voices '())))))
          ((pitch-bend)
           (let ((ch (tracker-clamp (list-ref ev 1) 0 15))
                 (pb (list-ref ev 2)))
             (vector-set! ch-pb ch (* 2.0 (/ (exact->inexact pb) 8192.0)))))
          ((note-on)
           (let* ((ch   (tracker-clamp (list-ref ev 1) 0 15))
                  (note (list-ref ev 2))
                  (vel  (list-ref ev 3))
                  (ii   (if (>= (length ev) 5) (list-ref ev 4) #f))
                  (inst (and song ii (song 'instrument ii)))
                  (vt   (if inst (inst 'synth-voice) (vector-ref ch-voice ch)))
                  (amp  (* 0.34 (/ (exact->inexact vel) 127.0))))
             (if (or (= ch 9) (memq vt '(kick snare hihat perc)))
                 ;; Synthesized drum hit!
                 (let ((dk (cond
                             ((memq vt '(kick snare hihat perc)) vt)
                             ((<= note 37) 'kick)
                             ((<= note 41) 'snare)
                             ((<= note 46) 'hihat)
                             (else 'perc))))
                   (setq drums (cons (list dk 0.0 (* 1.45 amp) (vector-ref ch-pan ch))
                                     (%trk-take drums 10))))
                 ;; Melodic polyphonic voice (cap at 18 voices for crisp low-latency CPU performance)
                 (let* ((hz (tracker-midi->hz note))
                        (nv (list ch note hz 0.0 amp 0.0 #f vt))
                        (pruned (filter (lambda (v) (not (and (= (car v) ch) (= (cadr v) note)))) voices)))
                   (setq voices (cons nv (%trk-take pruned 17)))))))
          ((note-off)
           (let ((ch   (tracker-clamp (list-ref ev 1) 0 15))
                 (note (list-ref ev 2)))
             (setq voices
                   (map (lambda (v)
                          (if (and (= (car v) ch) (= (cadr v) note))
                              (list (list-ref v 0) (list-ref v 1) (list-ref v 2)
                                    (list-ref v 3) (list-ref v 4) (list-ref v 5) #t (list-ref v 7))
                              v))
                        voices)))))))
    self)

  (method (render nframes)
    "Render `[2, nframes]` float32 stereo audio tensor."
    (let* ((mixL (tensor-zeros (list nframes) 'dtype 'float32))
           (mixR (tensor-zeros (list nframes) 'dtype 'float32))
           (idx  (tensor-arange nframes 'dtype 'float32))
           (dt   (/ 1.0 sr))
           (tvec (* idx dt))
           (two-pi 6.283185307179586)
           (next-v '())
           (next-d '()))
      ;; 1. Melodic voices
      (for-each
        (lambda (v)
          (let* ((ch   (list-ref v 0))
                 (note (list-ref v 1))
                 (hz0  (list-ref v 2))
                 (ph0  (list-ref v 3))
                 (amp  (* (list-ref v 4) (vector-ref ch-expr ch)))
                 (env0 (list-ref v 5))
                 (rel? (list-ref v 6))
                 (vt   (list-ref v 7))
                 (brt  (vector-ref ch-brt ch))
                 (pan  (vector-ref ch-pan ch))
                 (hz   (* hz0 (expt 2.0 (/ (vector-ref ch-pb ch) 12.0))))
                 (dph  (* two-pi hz dt))
                 (ph   (+ ph0 (* idx dph)))
                 (ph1  (% (+ ph0 (* nframes dph)) two-pi))
                 (att-s (cond ((eq? vt 'pad) 0.14) ((eq? vt 'woodwind) 0.04) (else 0.008)))
                 (rel-s (cond ((eq? vt 'pad) 0.42) ((eq? vt 'pluck) 0.22) ((eq? vt 'epiano) 0.26) (else 0.11)))
                 (att-step (/ 1.0 (max 1.0 (* att-s sr))))
                 (rel-step (/ 1.0 (max 1.0 (* rel-s sr))))
                 (env  (if rel?
                           (max (- env0 (* idx rel-step)) 0.0)
                           (min (+ env0 (* idx att-step)) 1.0)))
                 (env1 ((env 'select 0 (- nframes 1)) 'item))
                 (osc  (cond
                         ((eq? vt 'bass)
                          (+ (* 0.65 (sin ph)) (* 0.30 brt (sin (* 2.0 ph))) (* 0.18 brt (tanh (* 2.5 (sin ph))))))
                         ((eq? vt 'acid)
                          (tanh (* (+ 1.4 (* 2.6 brt)) (+ (sin ph) (* 0.55 (sin (* 2.0 ph))) (* 0.35 (sin (* 3.0 ph)))))))
                         ((eq? vt 'epiano)
                          (+ (* 0.72 (sin (+ ph (* 1.1 brt (sin (* 2.0 ph)))))) (* 0.22 (sin (* 3.0 ph)))))
                         ((eq? vt 'pad)
                          (* 0.55 (+ (sin ph) (sin (* 1.005 ph)) (* 0.35 brt (sin (* 2.0 ph))))))
                         ((eq? vt 'pluck)
                          (* (+ 0.5 (* 0.5 env)) (+ (* 0.6 (sin ph)) (* 0.35 brt (sin (* 2.0 ph))) (* 0.22 brt (sin (* 4.0 ph))))))
                         ((eq? vt 'brass)
                          (* 0.62 (+ (sin ph) (* 0.72 brt (sin (* 2.0 ph))) (* 0.52 brt (sin (* 3.0 ph))) (* 0.28 brt (sin (* 4.0 ph))))))
                         ((eq? vt 'woodwind)
                          (* 0.68 (+ (* 0.55 (sin ph)) (* 0.62 brt (sin (* 2.0 ph))) (* 0.48 brt (sin (* 3.0 ph))))))
                         (else ;; 'lead
                          (* 0.58 (+ (sin ph) (* 0.52 brt (sin (* 2.0 ph))) (* 0.36 brt (sin (* 3.0 ph))) (* 0.22 brt (sin (* 4.0 ph))))))))
                 (sig  (* amp env osc))
                 (gL   (cos (* 1.5707963 pan)))
                 (gR   (sin (* 1.5707963 pan))))
            (setq mixL (+ mixL (* gL sig))
                  mixR (+ mixR (* gR sig)))
            (when (or (not rel?) (> env1 1e-4))
              (setq next-v (cons (list ch note hz0 ph1 (list-ref v 4) env1 rel? vt) next-v)))))
        voices)
      (setq voices (reverse next-v))

      ;; 2. Synthesized Drum Kit (Kick / Snare / Hi-Hat / Clap-Perc)
      (for-each
        (lambda (d)
          (let* ((dk   (list-ref d 0))
                 (age0 (list-ref d 1))
                 (amp  (list-ref d 2))
                 (pan  (list-ref d 3))
                 (tt   (+ age0 tvec))
                 (age1 (+ age0 (* nframes dt)))
                 (dur  (cond ((eq? dk 'kick) 0.22) ((eq? dk 'snare) 0.16) ((eq? dk 'hihat) 0.065) (else 0.14)))
                 (sig  (cond
                         ((eq? dk 'kick)
                          (let* ((env  (exp (* -18.0 tt)))
                                 ;; Punchy exponential pitch sweep 155 Hz -> 46 Hz!
                                 (ph   (* two-pi (+ (* 46.0 tt) (* 2.4 (- 1.0 (exp (* -45.0 tt))))))))
                            (* amp 1.45 (tanh (* 1.8 (* env (sin ph)))))))
                         ((eq? dk 'snare)
                          (let* ((nenv (exp (* -26.0 tt)))
                                 (tenv (exp (* -35.0 tt)))
                                 (nz   (tensor-randn (list nframes) 'dtype 'float32))
                                 (tone (sin (* two-pi 185.0 tt))))
                            (* amp (+ (* 0.65 nenv nz) (* 0.55 tenv tone)))))
                         ((eq? dk 'hihat)
                          (let* ((env (exp (* -62.0 tt)))
                                 (nz  (tensor-randn (list nframes) 'dtype 'float32))
                                 (met (* 0.35 (sin (* two-pi 6800.0 tt)) (sin (* two-pi 4310.0 tt)))))
                            (* amp 0.55 env (+ (* 0.75 nz) met))))
                         (else ;; 'perc / clap
                          (let* ((env (exp (* -28.0 tt)))
                                 (nz  (tensor-randn (list nframes) 'dtype 'float32))
                                 (ton (sin (* two-pi 520.0 tt))))
                            (* amp 0.72 env (+ (* 0.55 nz) (* 0.45 ton)))))))
                 (gL   (cos (* 1.5707963 pan)))
                 (gR   (sin (* 1.5707963 pan))))
            (setq mixL (+ mixL (* gL sig))
                  mixR (+ mixR (* gR sig)))
            (when (< age1 dur)
              (setq next-d (cons (list dk age1 amp pan) next-d)))))
        drums)
      (setq drums (reverse next-d))

      (tensor-stack (list (tanh (* master-gain mixL))
                          (tanh (* master-gain mixR)))
                    0))))

;; ==================== 8. Built-In Demo Songs ====================

(define (make-demo-song-electro)
  "Create a multi-pattern 8-track Electro / Acid Groove tracker demo with FX (Axy, Fxx, Pxx, Kxx)."
  (let* ((song (TrackerSong "Neon Pulse (Electro)" 124.0 4 8 64))
         (p0   (song 'pattern 0)))
    (p0 'set-name! "Main Groove")
    ;; Track 0: Sub Bass (Inst 0) — driving octave D minor bassline
    (let ((bass-notes '#(38 #f 38 50  38 #f 41 #f  38 #f 38 50  45 #f 43 41
                         34 #f 34 46  34 #f 38 #f  36 #f 36 48  43 #f 41 40)))
      (for* (r 0 64)
        (let ((n (vector-ref bass-notes (modulo r 32))))
          (when n (p0 'set-note! r 0 n 0 (if (= (modulo r 4) 0) 114 96))))))
    ;; Track 1: Acid 303 (Inst 1) — resonant filter sweep (`Fxx`) + staccato (`Kxx`)
    (let ((acid-notes '#(50 #f 62 #f  #f 53 50 #f  57 #f 62 60  #f 57 53 50)))
      (for* (r 0 64)
        (let ((n (vector-ref acid-notes (modulo r 16))))
          (when n
            (p0 'set-note! r 1 n 1 102 'F (+ 36 (inexact->exact (round (* 80.0 (/ (modulo r 32) 31.0))))))))))
    ;; Track 2: FM E-Piano (Inst 2) — syncopated minor 9th stabs
    (for-each (lambda (r) (p0 'set-note! r 2 62 2 92 'K 4)) '(0 6 12 24 30 38 48 54 60))
    ;; Track 3: Saw Lead (Inst 3) — tracker Arpeggio FX (`A37` = minor triad, `A47` = major triad!)
    (p0 'set-note! 0  3 62 3 98 'A #x37)
    (p0 'set-note! 8  3 65 3 96 'A #x47)
    (p0 'set-note! 16 3 69 3 102 'A #x37)
    (p0 'set-note! 24 3 67 3 96 'A #x37)
    (p0 'set-note! 32 3 70 3 100 'A #x47)
    (p0 'set-note! 40 3 69 3 96 'A #x37)
    (p0 'set-note! 48 3 67 3 98 'A #x47)
    (p0 'set-note! 56 3 65 3 92 'A #x37)
    ;; Track 4: Warm Pad (Inst 4) — long chords with stereo Pan (`Pxx`)
    (p0 'set-note! 0  4 50 4 76 'P 36)
    (p0 'set-note! 32 4 46 4 76 'P 92)
    (p0 'set-note! 48 4 48 4 78 'P 64)
    ;; Track 5..7: Drums (Kick, Snare, Hi-Hat)
    (for* (r 0 64)
      (when (= (modulo r 4) 0) (p0 'set-note! r 5 36 8 120))
      (when (= (modulo r 8) 4) (p0 'set-note! r 6 38 9 112))
      (when (= (modulo r 2) 0) (p0 'set-note! r 7 42 10 (if (= (modulo r 4) 2) 98 68))))
    (p0 'set-note! 62 5 36 8 104)
    (p0 'set-note! 60 6 38 9 96)
    (p0 'set-note! 62 6 38 9 116)

    ;; Pattern 1: Breakdown / Variation
    (let* ((p1-idx (song 'duplicate-pattern! 0))
           (p1     (song 'pattern p1-idx)))
      (p1 'set-name! "Lift / Arp")
      (p1 'transpose-track! 3 5)
      (p1 'clear-track! 5)
      (p1 'euclid-fill! 5 5 16 36 8 116 0)
      (p1 'arpeggio-fill! 1 0 63 '(50 53 57 60 62 65 69 65) 5 2 94)
      (song 'set-order! '(0 0 1 0)))
    song))

(define (make-demo-song-jazz-bop)
  "Create a swinging Hardbop Quartet (Walking Bass, Rhodes Comping, Brass/Woodwind Head, Ride/Brush Kit)."
  (let* ((song (TrackerSong "Blue Note Bop" 136.0 4 8 64))
         (p0   (song 'pattern 0)))
    (song 'set-swing! 0.28)
    (song 'set-track-name! 0 "W-BASS")
    (song 'set-track-name! 1 "RHODES")
    (song 'set-track-name! 2 "TRUMPET")
    (song 'set-track-name! 3 "OBOE")
    (song 'set-track-name! 4 "PAD")
    (p0 'set-name! "ii-V-I Head")
    ;; Walking Bass (Dm7 -> G7 -> Cmaj7 -> A7) on quarter notes
    (let ((walk '(38 41 45 44  43 47 50 49  48 52 55 54  45 49 52 50)))
      (let loop ((i 0) (ns walk))
        (when (pair? ns)
          (p0 'set-note! (* i 4) 0 (car ns) 0 106)
          (loop (+ i 1) (cdr ns)))))
    ;; Rhodes jazz voicings
    (for-each (lambda (rp) (p0 'set-note! (car rp) 1 (cadr rp) 2 88 'K 5))
              '((0 60) (6 65) (16 59) (22 65) (32 64) (38 67) (48 61) (54 67)))
    ;; Bebop Trumpet lead melody (Inst 6)
    (for-each (lambda (rp) (p0 'set-note! (car rp) 2 (cadr rp) 6 104))
              '((0 69) (2 72) (4 76) (6 74) (8 72) (12 69) (16 71) (18 74)
                (20 77) (22 76) (24 74) (28 71) (32 72) (36 76) (40 79)
                (44 76) (48 73) (52 76) (56 79) (60 76)))
    ;; Counter-melody Woodwind (Inst 7)
    (for-each (lambda (rp) (p0 'set-note! (car rp) 3 (cadr rp) 7 84))
              '((8 65) (12 64) (24 67) (28 65) (40 67) (48 64) (56 67)))
    ;; Swinging Ride / Hi-Hat + Kick + Snare
    (for* (r 0 64)
      (when (or (= (modulo r 4) 0) (= (modulo r 8) 6))
        (p0 'set-note! r 7 42 10 (if (= (modulo r 4) 0) 94 74)))
      (when (= (modulo r 16) 0) (p0 'set-note! r 5 36 8 92))
      (when (or (= (modulo r 16) 4) (= (modulo r 16) 12))
        (p0 'set-note! r 6 38 9 76)))
    (let* ((p1-idx (song 'duplicate-pattern! 0))
           (p1     (song 'pattern p1-idx)))
      (p1 'set-name! "Solo Chorus")
      (p1 'transpose-track! 2 3)
      (song 'set-order! '(0 1)))
    song))

(define (make-demo-song-chiptune)
  "Create an energetic 142 BPM Chiptune Tracker showcase using rapid Axy chord arpeggios & pitch slides."
  (let* ((song (TrackerSong "8-Bit Skyline" 142.0 4 8 64))
         (p0   (song 'pattern 0)))
    (p0 'set-name! "Chip Theme")
    ;; Fast octave chiptune bass
    (let ((roots '(45 45 41 41 48 48 43 43)))
      (for* (b 0 8)
        (let ((rt (list-ref roots b)))
          (for* (s 0 8)
            (p0 'set-note! (+ (* b 8) s) 0 (if (= (modulo s 2) 0) rt (+ rt 12)) 0 108)))))
    ;; Classic tracker chord arpeggio channel (`A37`, `A47`)
    (p0 'set-note! 0  1 57 3 92 'A #x37)
    (p0 'set-note! 16 1 53 3 92 'A #x47)
    (p0 'set-note! 32 1 60 3 92 'A #x47)
    (p0 'set-note! 48 1 55 3 92 'A #x47)
    ;; Bright Pluck melody
    (for-each (lambda (rp) (p0 'set-note! (car rp) 2 (cadr rp) 5 106))
              '((0 69) (4 72) (8 76) (12 79) (16 77) (20 76) (24 72) (28 69)
                (32 72) (36 76) (40 79) (44 84) (48 83) (52 79) (56 76) (60 74)))
    ;; Punchy chip drums
    (p0 'euclid-fill! 5 4 16 36 8 118 0)
    (for* (r 0 64)
      (when (= (modulo r 8) 4) (p0 'set-note! r 6 38 9 112))
      (when (= (modulo r 2) 1) (p0 'set-note! r 7 42 10 86)))
    song))

(define (make-blank-song)
  "Create a clean empty 8-track 64-row MIDI tracker song."
  (TrackerSong "New Track" 120.0 4 8 64))
