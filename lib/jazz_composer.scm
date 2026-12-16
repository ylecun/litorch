;; ============================================================================
;; lib/jazz_composer.scm — Bebop & Hardbop Piano-Roll Jazz Composition System
;; ============================================================================
;;
;; Autoregressive piano-roll sequence predictor for bebop & hardbop jazz:
;;   - 3-track quantized piano roll (Solo horn, Piano comping, Walking bass)
;;     with explicit active + onset channels (6 x 60 pitches = 360 dims/step)
;;   - Chord-progression conditioning (30-dim root + chroma + jazz quality vector)
;;     + 8-dim metrical/phrase positional encoding
;;   - Causal Transformer backbone (`TransformerBlock` with RMSNorm + SwiGLU)
;;     trained with numerically stable positive-weighted BCE loss
;;   - Native `.jazzroll.scm` loader for tracks extracted via Meta Demucs + CQT/YIN
;;     or MIDI (`scripts/extract_jazz_pianoroll.py`)
;;   - Built-in library of 8 bebop & hardbop standards + idiomatic corpus generator
;;     (bebop scales, chromatic enclosures, rootless voicings, walking bass)
;;   - Direct rendering bridge to `NeuralSynth` (Part 1), `PolySynth`, WAV & PipeWire!
;;
;; Usage:
;;   (import "jazz_composer")

(load "lib/nnlib/nnlib.scm")
(import "audio")
(import "music")

(define %jc-pi  3.141592653589793)
(define %jc-2pi 6.283185307179586)

(define *jazz-pitch-min* 36) ;; C2
(define *jazz-pitch-max* 95) ;; B6
(define *jazz-n-pitches* 60) ;; 5 octaves
(define *jazz-roll-dim*  (* 6 *jazz-n-pitches*)) ;; 360: (solo-act solo-on comp-act comp-on bass-act bass-on)
(define *jazz-chord-dim* 30) ;; 12 chroma + 12 root + 6 quality
(define *jazz-meter-dim* 8)  ;; 4 sin/cos metrical bands (beat, bar, 2-bar, 4-bar)

;; ==================== Music Theory & Jazz Chord Parsing ====================

(define %jc-pc-names (vector "C" "Db" "D" "Eb" "E" "F" "Gb" "G" "Ab" "A" "Bb" "B"))

(define (%jc-merge a b less?)
  (cond ((null? a) b)
        ((null? b) a)
        ((less? (car a) (car b)) (cons (car a) (%jc-merge (cdr a) b less?)))
        (else (cons (car b) (%jc-merge a (cdr b) less?)))))

(define (%jc-sort xs less?)
  "Fast O(N log N) stable merge sort."
  (if (or (null? xs) (null? (cdr xs)))
      xs
      (let split ((slow xs) (fast (cdr xs)) (left '()))
        (if (or (null? fast) (null? (cdr fast)))
            (%jc-merge (%jc-sort (reverse (cons (car slow) left)) less?)
                       (%jc-sort (cdr slow) less?)
                       less?)
            (split (cdr slow) (cddr fast) (cons (car slow) left))))))

(define (jazz-parse-chord chord-str)
  "Parse a jazz chord symbol like \"Dm7\", \"G7\", \"Bbmaj7\", \"F#m7b5\", \"Edim7\", \"Cm6\"
into `(list root-pc quality-sym quality-id intervals scale-intervals)`."
  (let* ((len  (string-length chord-str))
         (c0   (if (> len 0) (substring chord-str 0 1) "C"))
         (base (cond ((or (string=? c0 "C") (string=? c0 "c")) 0)
                     ((or (string=? c0 "D") (string=? c0 "d")) 2)
                     ((or (string=? c0 "E") (string=? c0 "e")) 4)
                     ((or (string=? c0 "F") (string=? c0 "f")) 5)
                     ((or (string=? c0 "G") (string=? c0 "g")) 7)
                     ((or (string=? c0 "A") (string=? c0 "a")) 9)
                     ((or (string=? c0 "B") (string=? c0 "b")) 11)
                     (else 0)))
         (acc-info
           (if (> len 1)
               (let ((c1 (substring chord-str 1 2)))
                 (cond ((string=? c1 "#") (list 1 2))
                       ((string=? c1 "b") (list -1 2))
                       (else (list 0 1))))
               (list 0 1)))
         (root (modulo (+ base (car acc-info)) 12))
         (qstr (substring chord-str (cadr acc-info) len)))
    (cond
      ((or (string=? qstr "m7b5") (string=? qstr "ø7") (string=? qstr "min7b5"))
       ;; Half-diminished (Locrian natural 2)
       (list root 'm7b5 3 '(0 3 6 10) '(0 2 3 5 6 8 10)))
      ((or (string=? qstr "dim7") (string=? qstr "o7") (string=? qstr "dim"))
       ;; Diminished 7th (whole-half diminished)
       (list root 'dim7 4 '(0 3 6 9) '(0 2 3 5 6 8 9 11)))
      ((or (string=? qstr "maj7") (string=? qstr "M7") (string=? qstr "maj9") (string=? qstr ""))
       ;; Major bebop scale (includes #5/b6 passing tone!)
       (list root 'maj7 0 '(0 4 7 11) '(0 2 4 5 7 8 9 11)))
      ((or (string=? qstr "m6") (string=? qstr "min6") (string=? qstr "6"))
       ;; Minor 6th / Melodic minor
       (list root 'm6 5 '(0 3 7 9) '(0 2 3 5 7 9 11)))
      ((or (string=? qstr "m7") (string=? qstr "min7") (string=? qstr "m9") (string=? qstr "m"))
       ;; Dorian bebop scale (includes major 3rd / natural 7 passing)
       (list root 'm7 1 '(0 3 7 10) '(0 2 3 4 5 7 9 10)))
      ((or (string=? qstr "7alt") (string=? qstr "7b9") (string=? qstr "7#9"))
       ;; Altered dominant (hardbop V7 tension!)
       (list root 'dom7 2 '(0 4 7 10) '(0 1 3 4 6 8 10)))
      (else
       ;; Dominant 7th bebop scale (Mixolydian + major 7th passing tone!)
       (list root 'dom7 2 '(0 4 7 10) '(0 2 4 5 7 9 10 11))))))

(define (jazz-transpose-chord chord-str semitones)
  "Transpose a jazz chord symbol by `semitones`."
  (let* ((info (jazz-parse-chord chord-str))
         (root (modulo (+ (list-ref info 0) semitones) 12))
         (qsym (list-ref info 1))
         (qual (if (eq? qsym 'dom7) "7" (symbol->string qsym))))
    (string-append (vector-ref %jc-pc-names root) qual)))

(define (jazz-chord-feature-list chord-str)
  "Encode a chord symbol into a 30-element float list: 12 chroma + 12 root one-hot + 6 quality one-hot."
  (let* ((info   (jazz-parse-chord chord-str))
         (root   (list-ref info 0))
         (qid    (list-ref info 2))
         (ivs    (list-ref info 3))
         (v      (make-vector *jazz-chord-dim* 0.0)))
    (for-each (lambda (iv) (vector-set! v (modulo (+ root iv) 12) 1.0)) ivs)
    (vector-set! v (+ 12 root) 1.0)
    (vector-set! v (+ 24 (min 5 qid)) 1.0)
    (vector->list v)))

(define (jazz-meter-feature-list step steps-per-beat)
  "8-element metrical sin/cos positional encoding for step `step` (beat, bar, 2-bar, 4-bar)."
  (let* ((spb  (exact->inexact steps-per-beat))
         (s    (exact->inexact step))
         (p1   (* %jc-2pi (/ s spb)))           ;; within 1 beat
         (p2   (* %jc-2pi (/ s (* 4.0 spb))))   ;; within 1 bar (4/4)
         (p3   (* %jc-2pi (/ s (* 8.0 spb))))   ;; within 2-bar phrase
         (p4   (* %jc-2pi (/ s (* 16.0 spb))))) ;; within 4-bar hypermeter
    (list (sin p1) (cos p1) (sin p2) (cos p2) (sin p3) (cos p3) (sin p4) (cos p4))))

;; ==================== Built-In Bebop & Hardbop Standards Library ====================
;; Each entry: `(list title bpm (list (beats . chord-str) ...))`

(define *jazz-standards*
  (list
    ;; 1. Bird / Bebop Blues in F (Billie's Bounce / Now's the Time — 12 bars)
    (list "Bebop Blues in F" 176.0
      '((4 . "F7")  (4 . "Bb7") (4 . "F7")  (2 . "Cm7") (2 . "F7")
        (4 . "Bb7") (4 . "Bdim7") (4 . "F7") (2 . "Am7") (2 . "D7b9")
        (4 . "Gm7") (4 . "C7")  (2 . "F7") (2 . "D7b9") (2 . "Gm7") (2 . "C7")))

    ;; 2. Rhythm Changes in Bb (Oleo / Anthropology — 16-bar A-A + B-A excerpt = 32 bars)
    (list "Bb Rhythm Changes" 208.0
      '((2 . "Bbmaj7") (2 . "G7") (2 . "Cm7") (2 . "F7")
        (2 . "Dm7")    (2 . "G7") (2 . "Cm7") (2 . "F7")
        (2 . "Fm7")    (2 . "Bb7") (2 . "Ebmaj7") (2 . "Edim7")
        (2 . "Bbmaj7") (2 . "F7") (4 . "Bbmaj7")
        (4 . "D7")     (4 . "D7") (4 . "G7")  (4 . "G7")
        (4 . "C7")     (4 . "C7") (4 . "F7")  (4 . "F7")
        (2 . "Bbmaj7") (2 . "G7") (2 . "Cm7") (2 . "F7")
        (2 . "Fm7")    (2 . "Bb7") (2 . "Ebmaj7") (2 . "Edim7")
        (2 . "Cm7")    (2 . "F7") (4 . "Bbmaj7")))

    ;; 3. Confirmation (Charlie Parker — classic bebop descending ii-V chain, 16-bar A1+A2)
    (list "Confirmation" 192.0
      '((4 . "Fmaj7") (2 . "Em7b5") (2 . "A7b9") (2 . "Dm7") (2 . "G7") (2 . "Cm7") (2 . "F7")
        (4 . "Bb7")   (2 . "Am7")   (2 . "D7b9") (4 . "G7")  (4 . "C7")
        (4 . "Fmaj7") (2 . "Em7b5") (2 . "A7b9") (2 . "Dm7") (2 . "G7") (2 . "Cm7") (2 . "F7")
        (4 . "Bb7")   (2 . "Gm7")   (2 . "C7")   (4 . "Fmaj7") (2 . "Gm7") (2 . "C7")))

    ;; 4. Autumn Leaves (Hardbop ii-V-I cycle in G minor / Bb major — 16 bars)
    (list "Autumn Leaves" 152.0
      '((4 . "Cm7")   (4 . "F7")    (4 . "Bbmaj7") (4 . "Ebmaj7")
        (4 . "Am7b5") (4 . "D7b9")  (4 . "Gm7")    (4 . "Gm7")
        (4 . "Am7b5") (4 . "D7b9")  (4 . "Gm7")    (2 . "Gm7") (2 . "Gb7")
        (2 . "Fm7")   (2 . "E7")    (4 . "Am7b5")  (4 . "D7b9") (4 . "Gm7")))

    ;; 5. Blue Bossa (Kenny Dorham hardbop classic — 16 bars)
    (list "Blue Bossa" 146.0
      '((4 . "Cm7")   (4 . "Cm7")   (4 . "Fm7")    (4 . "Fm7")
        (4 . "Dm7b5") (4 . "G7b9")  (4 . "Cm7")    (4 . "Cm7")
        (4 . "Ebm7")  (4 . "Ab7")   (4 . "Dbmaj7") (4 . "Dbmaj7")
        (4 . "Dm7b5") (4 . "G7b9")  (4 . "Cm7")    (2 . "Dm7b5") (2 . "G7b9")))

    ;; 6. Tune Up (Miles Davis / Eddie Vinson hardbop ii-V-I cascade — 16 bars)
    (list "Tune Up" 168.0
      '((4 . "Em7")   (4 . "A7")    (4 . "Dmaj7")  (4 . "Dmaj7")
        (4 . "Dm7")   (4 . "G7")    (4 . "Cmaj7")  (4 . "Cmaj7")
        (4 . "Cm7")   (4 . "F7")    (4 . "Bbmaj7") (4 . "Bbmaj7")
        (4 . "Em7")   (4 . "F7")    (4 . "Bbmaj7") (4 . "A7")))

    ;; 7. Giant Steps (John Coltrane — major-third key cycle B / G / Eb — 16 bars)
    (list "Giant Steps" 210.0
      '((2 . "Bmaj7") (2 . "D7")    (2 . "Gmaj7")  (2 . "Bb7")
        (4 . "Ebmaj7") (2 . "Am7")  (2 . "D7")
        (2 . "Gmaj7") (2 . "Bb7")   (2 . "Ebmaj7") (2 . "Gb7")
        (4 . "Bmaj7") (2 . "Fm7")   (2 . "Bb7")
        (4 . "Ebmaj7") (2 . "Am7")  (2 . "D7")     (4 . "Gmaj7")
        (2 . "Dbm7")  (2 . "Gb7")   (4 . "Bmaj7")  (2 . "Fm7") (2 . "Bb7")
        (4 . "Ebmaj7") (2 . "Dbm7") (2 . "Gb7")))

    ;; 8. So What / Impressions (Modal Hardbop — 16 bars D Dorian -> Eb Dorian)
    (list "Modal Hardbop" 160.0
      '((4 . "Dm7") (4 . "Dm7") (4 . "Dm7") (4 . "Dm7")
        (4 . "Dm7") (4 . "Dm7") (4 . "Dm7") (4 . "Dm7")
        (4 . "Ebm7") (4 . "Ebm7") (4 . "Ebm7") (4 . "Ebm7")
        (4 . "Dm7") (4 . "Dm7") (4 . "Dm7") (4 . "Dm7")))))

(define (jazz-standard-names)
  (map car *jazz-standards*))

(define (jazz-find-standard name-or-idx)
  (if (integer? name-or-idx)
      (list-ref *jazz-standards* (modulo name-or-idx (length *jazz-standards*)))
      (let loop ((xs *jazz-standards*))
        (cond ((null? xs) (car *jazz-standards*))
              ((string=? (caar xs) name-or-idx) (car xs))
              (else (loop (cdr xs)))))))

;; ==================== Idiomatic Bebop / Hardbop Corpus Generator ====================

(define (%jc-rand) ((tensor-rand '(1)) 'item))
(define (%jc-rand-int n) (inexact->exact (floor (* (exact->inexact n) (%jc-rand)))))
(define (%jc-choice xs) (list-ref xs (%jc-rand-int (length xs))))

(define (%jc-expand-chords chord-chart steps-per-beat)
  "Expand `((beats . chord-str) ...)` into `(list chord-step-vec chord-events total-steps)`."
  (let ((events '())
        (step   0))
    (for-each
      (lambda (entry)
        (let ((beats (car entry))
              (cname (cdr entry)))
          (set! events (cons (list step cname) events))
          (set! step (+ step (inexact->exact (round (* beats steps-per-beat)))))))
      chord-chart)
    (let ((total step)
          (vec   (make-vector step "Cmaj7")))
      (let loop ((evs (reverse events)))
        (when (pair? evs)
          (let* ((st0   (caar evs))
                 (cname (cadar evs))
                 (st1   (if (pair? (cdr evs)) (caadr evs) total)))
            (let fill ((i st0))
              (when (< i st1)
                (vector-set! vec i cname)
                (fill (+ i 1))))
            (loop (cdr evs)))))
      (list vec (reverse events) total))))

(define (%jc-nearest-in-pcs target pcs lo hi)
  "Find MIDI pitch in [lo, hi] whose pitch class is in `pcs` and is closest to `target`."
  (let ((best target)
        (best-d 999))
    (let loop ((m lo))
      (when (<= m hi)
        (when (member (modulo m 12) pcs)
          (let ((d (abs (- m target))))
            (when (< d best-d)
              (set! best m)
              (set! best-d d))))
        (loop (+ m 1))))
    best))

(define (%jc-rootless-voicing chord-str prev-center)
  "Build a smooth voice-led Bill Evans / Bud Powell 4-note jazz voicing (MIDI 50..74)."
  (let* ((info   (jazz-parse-chord chord-str))
         (root   (list-ref info 0))
         (qual   (list-ref info 1))
         ;; Rootless Type A (3-5-7-9) and Type B (7-9-3-5) intervals
         (voicing-a (cond ((eq? qual 'maj7) '(4 7 11 14))
                          ((eq? qual 'm7)   '(3 7 10 14))
                          ((eq? qual 'dom7) '(4 9 10 14))  ;; 3-13-b7-9
                          ((eq? qual 'm7b5) '(3 6 10 14))
                          ((eq? qual 'dim7) '(3 6 9 12))
                          (else             '(3 7 9 14))))
         (voicing-b (cond ((eq? qual 'maj7) '(-1 2 4 7))   ;; 7-9-3-5
                          ((eq? qual 'm7)   '(-2 2 3 7))
                          ((eq? qual 'dom7) '(-2 2 4 9))   ;; b7-9-3-13
                          ((eq? qual 'm7b5) '(-2 0 3 6))
                          ((eq? qual 'dim7) '(-3 0 3 6))
                          (else             '(-3 2 3 7))))
         (make-v (lambda (ivs oct)
                   (map (lambda (iv) (+ (* 12 oct) root iv)) ivs)))
         (cands  (list (make-v voicing-a 4) (make-v voicing-a 5)
                       (make-v voicing-b 4) (make-v voicing-b 5)))
         (best   (car cands))
         (best-d 999.0))
    (for-each
      (lambda (v)
        (let* ((lo (apply min v))
               (hi (apply max v))
               (cm (/ (exact->inexact (apply + v)) (exact->inexact (length v))))
               (pen (if (and (>= lo 48) (<= hi 76)) 0.0 25.0))
               (d   (+ (abs (- cm prev-center)) pen)))
          (when (< d best-d)
            (set! best v)
            (set! best-d d))))
      cands)
    best))

(define (jazz-generate-standard-piece standard . opts)
  "Generate an idiomatic bebop/hardbop 3-track piano-roll piece (`solo`, `comp`, `bass`)
from a standard definition `(list title bpm chord-chart)`.
Options: `'transpose 0`, `'choruses 1`, `'steps-per-beat 4`."
  (let* ((cfg    (%nn-parse-opts opts '((transpose . 0) (choruses . 1) (steps-per-beat . 4))))
         (tr     (dict-ref cfg 'transpose 0))
         (n-ch   (dict-ref cfg 'choruses 1))
         (spb    (dict-ref cfg 'steps-per-beat 4))
         (title  (list-ref standard 0))
         (bpm    (list-ref standard 1))
         (base-c (list-ref standard 2))
         (tr-c   (map (lambda (e) (cons (car e) (jazz-transpose-chord (cdr e) tr))) base-c))
         (chart  (let loop ((k 0) (acc '()))
                   (if (>= k n-ch) acc (loop (+ k 1) (append acc tr-c)))))
         (expd   (%jc-expand-chords chart spb))
         (cvec   (list-ref expd 0))
         (cevs   (list-ref expd 1))
         (T      (list-ref expd 2))
         (solo   '())
         (comp   '())
         (bass   '()))

    ;; 1. Walking Bass: quarter notes, root on chord change, chord tones on 2-3, chromatic approach on beat 4
    (let loop ((st 0) (prev-b 43))
      (when (< st T)
        (let* ((cname  (vector-ref cvec st))
               (info   (jazz-parse-chord cname))
               (root   (list-ref info 0))
               (tones  (map (lambda (iv) (modulo (+ root iv) 12)) (list-ref info 3)))
               (next-st (+ st spb))
               (beat-in-bar (modulo (quotient st spb) 4))
               (is-change (or (= st 0) (not (string=? cname (vector-ref cvec (max 0 (- st spb)))))))
               (next-root (if (< next-st T)
                              (list-ref (jazz-parse-chord (vector-ref cvec next-st)) 0)
                              root))
               (midi
                 (cond
                   ((or is-change (= beat-in-bar 0))
                    (%jc-nearest-in-pcs prev-b (list root) 36 50))
                   ((and (= beat-in-bar 3) (< next-st T))
                    ;; Classic chromatic half-step approach into next root!
                    (let* ((nr (%jc-nearest-in-pcs prev-b (list next-root) 36 52))
                           (dir (if (> (%jc-rand) 0.5) 1 -1)))
                      (max 36 (min 54 (+ nr dir)))))
                   (else
                    ;; Stepwise/arpeggio chord tone walking
                    (let ((dir (cond ((< prev-b 40) 3) ((> prev-b 50) -3)
                                     ((> (%jc-rand) 0.5) 2) (else -2))))
                      (%jc-nearest-in-pcs (+ prev-b dir) tones 36 54)))))
               (vel (+ 0.72 (* 0.22 (%jc-rand)))))
          (set! bass (cons (list st (max 1 (- spb 1)) midi vel) bass))
          (loop (+ st spb) midi))))

    ;; 2. Jazz Piano Comping: rootless Bill Evans / Bud Powell voicings with Charleston & syncopated patterns
    (let ((patterns (list '((0 3) (6 2))           ;; Classic Charleston (beat 1, "and" of 2)
                          '((0 2) (6 2) (10 2))    ;; Syncopated bebop comping
                          '((2 2) (8 3))           ;; Offbeat "and" of 1, beat 3
                          '((4 2) (10 2) (14 2))   ;; Backbeat + upbeat anticipation
                          '((0 4) (10 2)))))       ;; Sustain + pickup
      (let loop ((bar-st 0) (center 60.0))
        (when (< bar-st T)
          (let ((pat (%jc-choice patterns)))
            (for-each
              (lambda (hit)
                (let* ((off (inexact->exact (round (* (/ (car hit) 4.0) spb))))
                       (dur (max 1 (inexact->exact (round (* (/ (cadr hit) 4.0) spb)))))
                       (st  (+ bar-st off)))
                  (when (< st T)
                    (let* ((cname   (vector-ref cvec st))
                           (voicing (%jc-rootless-voicing cname center))
                           (vel     (+ 0.52 (* 0.22 (%jc-rand)))))
                      (set! center (/ (exact->inexact (apply + voicing)) (exact->inexact (length voicing))))
                      (for-each
                        (lambda (m)
                          (set! comp (cons (list st (min dur (- T st)) m vel) comp)))
                        voicing)))))
              pat))
          (loop (+ bar-st (* 4 spb)) center))))

    ;; 3. Bebop / Hardbop Horn Solo: 8th-note bebop lines, chromatic enclosures, chord-tone targets, breathing rests
    (let ((eighth (max 1 (quotient spb 2))))
      (let loop ((st 0) (cur-p 70) (dir 1) (phrase-rem 8))
        (when (< st T)
          (cond
            ;; End of phrase: take a musical breath (rest 1..3 beats)
            ((<= phrase-rem 0)
             (let ((rest-steps (* (+ 1 (%jc-rand-int 3)) spb)))
               (loop (+ st rest-steps) cur-p (if (> (%jc-rand) 0.5) 1 -1) (+ 6 (%jc-rand-int 10)))))
            (else
             (let* ((cname  (vector-ref cvec st))
                    (info   (jazz-parse-chord cname))
                    (root   (list-ref info 0))
                    (tones  (map (lambda (iv) (modulo (+ root iv) 12)) (list-ref info 3)))
                    (scale  (map (lambda (iv) (modulo (+ root iv) 12)) (list-ref info 4)))
                    (on-beat? (= (modulo st spb) 0))
                    (next-dir (cond ((> cur-p 80) -1)
                                    ((< cur-p 60)  1)
                                    ((< (%jc-rand) 0.22) (- dir))
                                    (else dir)))
                    ;; Bebop enclosure motif (upper-diatonic -> lower-chromatic -> chord-tone target)
                    (do-enclosure? (and on-beat? (>= phrase-rem 3) (< (+ st (* 3 eighth)) T) (< (%jc-rand) 0.24))))
               (if do-enclosure?
                   (let* ((t-cname (vector-ref cvec (+ st (* 2 eighth))))
                          (t-info  (jazz-parse-chord t-cname))
                          (t-root  (list-ref t-info 0))
                          (t-37    (list (modulo (+ t-root (list-ref (list-ref t-info 3) 1)) 12)
                                         (modulo (+ t-root (list-ref (list-ref t-info 3) 3)) 12)))
                          (target  (%jc-nearest-in-pcs (+ cur-p (* 2 next-dir)) t-37 58 84))
                          (upper   (+ target 2))
                          (lower   (- target 1)))
                     (set! solo (cons (list st eighth upper (+ 0.75 (* 0.15 (%jc-rand)))) solo))
                     (set! solo (cons (list (+ st eighth) eighth lower (+ 0.78 (* 0.15 (%jc-rand)))) solo))
                     (set! solo (cons (list (+ st (* 2 eighth)) (* 2 eighth) target (+ 0.88 (* 0.10 (%jc-rand)))) solo))
                     (loop (+ st (* 4 eighth)) target next-dir (- phrase-rem 3)))
                   (let* ((step-sz (cond ((< (%jc-rand) 0.18) 4)   ;; bebop arpeggio leap
                                         ((< (%jc-rand) 0.25) 3)
                                         (else 2)))
                          (pool    (if on-beat? tones scale))
                          (next-p  (%jc-nearest-in-pcs (+ cur-p (* next-dir step-sz)) pool 57 84))
                          (dur-m   (cond ((< (%jc-rand) 0.16) (* 2 eighth))  ;; quarter note accent
                                         ((< (%jc-rand) 0.08) (* 3 eighth))  ;; dotted quarter
                                         (else eighth)))
                          (dur     (min dur-m (- T st)))
                          (vel     (+ (if on-beat? 0.80 0.72) (* 0.16 (%jc-rand)))))
                     (set! solo (cons (list st dur next-p vel) solo))
                     (loop (+ st dur) next-p next-dir (- phrase-rem 1))))))))))

    (list 'jazz-piece
          (list 'title title)
          (list 'source "standard")
          (list 'bpm bpm)
          (list 'steps-per-beat spb)
          (list 'pitch-min *jazz-pitch-min*)
          (list 'pitch-max *jazz-pitch-max*)
          (list 'num-steps T)
          (cons 'chords cevs)
          (list 'tracks
                (cons 'solo (reverse solo))
                (cons 'comp (reverse comp))
                (cons 'bass (reverse bass))))))

;; ==================== Piece Accessors & `.jazzroll.scm` File I/O ====================

(define (jazz-piece-field piece key . rest)
  (let ((default (if (pair? rest) (car rest) #f))
        (body    (if (and (pair? piece) (eq? (car piece) 'jazz-piece)) (cdr piece) piece)))
    (let ((hit (assoc key body)))
      (if hit
          (if (= (length hit) 2) (cadr hit) (cdr hit))
          default))))

(define (jazz-piece-track piece track-sym)
  (let* ((tracks (jazz-piece-field piece 'tracks '()))
         (hit    (assoc track-sym tracks)))
    (if hit (cdr hit) '())))

(define (jazz-load-piece path)
  "Load a `.jazzroll.scm` file produced by `scripts/extract_jazz_pianoroll.py` or `jazz-save-piece!`."
  (read-string (read-file path)))

(define (jazz-save-piece! piece path)
  "Save a `jazz-piece` S-expression to `path` (compatible with `extract_jazz_pianoroll.py`)."
  (write-file path (format "~s\n" piece))
  path)

(define (%jc-split-lines s)
  (let ((n (string-length s)))
    (let loop ((i 0) (start 0) (acc '()))
      (cond
        ((>= i n)
         (let ((tail (if (> i start) (cons (substring s start i) acc) acc)))
           (reverse tail)))
        ((string=? (substring s i (+ i 1)) "\n")
         (let ((line (substring s start i)))
           (loop (+ i 1) (+ i 1) (if (> (string-length line) 0) (cons line acc) acc))))
        (else (loop (+ i 1) start acc))))))

(define (jazz-load-dataset-dir dir)
  "Load all `.jazzroll.scm` files in `dir` as a list of `jazz-piece` structures."
  (if (and dir (directory? dir))
      (let* ((raw   (shell-exec (string-append "find \"" dir "\" -maxdepth 2 -name '*.jazzroll.scm' 2>/dev/null | sort")))
             (paths (%jc-split-lines raw)))
        (map jazz-load-piece paths))
      '()))

;; ==================== Piece <-> Dense Piano-Roll Tensor Conversion ====================

(define (jazz-piece->tensors piece . rest)
  "Convert a `jazz-piece` into dense float32 tensors:
  `(list roll-tensor cond-tensor)`
where:
  `roll-tensor` has shape `[T, 360]` (solo-act/on, comp-act/on, bass-act/on over 60 pitches)
  `cond-tensor` has shape `[T, 38]`  (30 chord features + 8 metrical features).
Optional arg: `[device='cpu]`."
  (let* ((dev     (if (pair? rest) (car rest) 'cpu))
         (T       (jazz-piece-field piece 'num-steps 64))
         (spb     (jazz-piece-field piece 'steps-per-beat 4))
         (pmin    (jazz-piece-field piece 'pitch-min *jazz-pitch-min*))
         (chords  (jazz-piece-field piece 'chords '((0 "Cmaj7"))))
         (solo    (jazz-piece-track piece 'solo))
         (comp    (jazz-piece-track piece 'comp))
         (bass    (jazz-piece-track piece 'bass))
         (P       *jazz-n-pitches*)
         (D       *jazz-roll-dim*)
         (roll-v  (make-vector (* T D) 0.0))
         (fill-track
           (lambda (notes act-off on-off)
             (for-each
               (lambda (n)
                 (let* ((st  (list-ref n 0))
                        (dur (list-ref n 1))
                        (m   (list-ref n 2))
                        (p   (- m pmin)))
                   (when (and (>= p 0) (< p P) (>= st 0) (< st T))
                     ;; Mark onset at st
                     (vector-set! roll-v (+ (* st D) on-off p) 1.0)
                     ;; Mark active across [st, st + dur)
                     (let loop ((t st))
                       (when (and (< t T) (< t (+ st dur)))
                         (vector-set! roll-v (+ (* t D) act-off p) 1.0)
                         (loop (+ t 1)))))))
               notes))))
    (fill-track solo 0       P)
    (fill-track comp (* 2 P) (* 3 P))
    (fill-track bass (* 4 P) (* 5 P))

    ;; Build per-step chord string vector
    (let ((cvec (make-vector T "Cmaj7")))
      (let loop ((evs chords))
        (when (pair? evs)
          (let* ((st0   (caar evs))
                 (cname (cadar evs))
                 (st1   (if (pair? (cdr evs)) (caadr evs) T)))
            (let fill ((i (max 0 st0)))
              (when (< i (min T st1))
                (vector-set! cvec i cname)
                (fill (+ i 1))))
            (loop (cdr evs)))))
      ;; Build conditioning [T, 38]
      (let ((cond-rows '()))
        (let loop ((t 0))
          (when (< t T)
            (set! cond-rows
                  (cons (append (jazz-chord-feature-list (vector-ref cvec t))
                                (jazz-meter-feature-list t spb))
                        cond-rows))
            (loop (+ t 1))))
        (let ((roll-t ((tensor (vector->list roll-v) 'dtype 'float32 'device dev) 'reshape (list T D)))
              (cond-t (tensor (reverse cond-rows) 'dtype 'float32 'device dev)))
          (list roll-t cond-t))))))

(define (jazz-roll-tensor->notes roll-2d track-idx . rest)
  "Decode a single track (`0=solo, 1=comp, 2=bass`) from a `[T, 360]` binary piano-roll tensor
into sparse note events `((step dur midi vel) ...)`. Optional args: `[pitch-min=36] [default-vel=0.82]`."
  (let* ((pmin  (if (>= (length rest) 1) (list-ref rest 0) *jazz-pitch-min*))
         (vel   (if (>= (length rest) 2) (list-ref rest 1) 0.82))
         (cpu-r (roll-2d 'to 'cpu))
         (T     (cpu-r 'size 0))
         (P     *jazz-n-pitches*)
         (a-off (* (* 2 track-idx) P))
         (o-off (+ a-off P))
         (act-l ((cpu-r 'narrow 1 a-off P) '->list))
         (on-l  ((cpu-r 'narrow 1 o-off P) '->list))
         (act-v (list->vector (map list->vector act-l)))
         (on-v  (list->vector (map list->vector on-l)))
         (notes '()))
    (let loop-p ((p 0))
      (when (< p P)
        (let loop-t ((t 0) (cur-start #f))
          (if (>= t T)
              (when cur-start
                (set! notes (cons (list cur-start (- T cur-start) (+ pmin p) vel) notes)))
              (let ((a (> (vector-ref (vector-ref act-v t) p) 0.5))
                    (o (> (vector-ref (vector-ref on-v  t) p) 0.5)))
                (cond
                  ;; New onset while already sounding: close old note and start fresh articulation
                  ((and a o cur-start)
                   (set! notes (cons (list cur-start (- t cur-start) (+ pmin p) vel) notes))
                   (loop-t (+ t 1) t))
                  ((and a (not cur-start))
                   (loop-t (+ t 1) t))
                  ((and (not a) cur-start)
                   (set! notes (cons (list cur-start (- t cur-start) (+ pmin p) vel) notes))
                   (loop-t (+ t 1) #f))
                  (else
                   (loop-t (+ t 1) cur-start))))))
        (loop-p (+ p 1))))
    ;; Sort chronologically
    (%jc-sort notes (lambda (a b) (or (< (car a) (car b))
                                      (and (= (car a) (car b)) (< (caddr a) (caddr b))))))))

;; ==================== Positive-Weighted BCE Loss (Numerically Stable) ====================

(define (weighted-bce-with-logits-loss logits targets pos-weight)
  "Numerically stable positive-weighted BCE with logits:
  loss = (1 - y)*z + (1 + (w_pos - 1)*y) * (max(-z, 0) + log(1 + exp(-|z|)))
Handles sparse piano rolls (~95% zeros) cleanly on CPU and XPU."
  (let* ((dev     (logits 'device))
         (zeros   (tensor-zeros-like logits))
         (neg-z   (- logits))
         (max-nz  (tensor-maximum neg-z zeros))
         (abs-z   (logits 'abs))
         (log1p   ((+ 1.0 ((- abs-z) 'exp)) 'log))
         (w       (+ 1.0 (* (- pos-weight 1.0) targets)))
         (elem    (+ (* (- 1.0 targets) logits)
                     (* w (+ max-nz log1p)))))
    (elem 'mean)))

;; ==================== Autoregressive Jazz Piano-Roll Predictor ====================

(define-class JazzPianoRollPredictor (Module)
  "Causal Transformer Piano-Roll Predictor for Bebop & Hardbop Jazz Composition.

Predicts next-step 3-track piano-roll activations & onsets `(solo, comp, bass)`
conditioned on the full causal history of piano-roll frames plus the target chord
progression and metrical position.

Usage:
  (JazzPianoRollPredictor ['embed-dim 192] ['n-head 6] ['n-layer 4]
                          ['max-seq 256] ['dropout 0.1] ['device 'cpu])"
  (fields roll-dim cond-dim embed-dim n-head n-layer max-seq dropout
          in-proj pos-emb drop blocks ln-f out-head pos-ids)
  (constructor opts
    (let* ((cfg (%nn-parse-opts opts
                  '((embed-dim . 192)
                    (n-head    . 6)
                    (n-layer   . 4)
                    (max-seq   . 256)
                    (dropout   . 0.1)
                    (device    . cpu))))
           (ed  (dict-ref cfg 'embed-dim 192))
           (nh  (dict-ref cfg 'n-head 6))
           (nl  (dict-ref cfg 'n-layer 4))
           (ms  (dict-ref cfg 'max-seq 256))
           (dp  (dict-ref cfg 'dropout 0.1))
           (dev (dict-ref cfg 'device 'cpu))
           (rd  *jazz-roll-dim*)
           (cd  (+ *jazz-chord-dim* *jazz-meter-dim*))
           (blks (let loop ((i 0) (acc '()))
                   (if (>= i nl)
                       (reverse acc)
                       (loop (+ i 1)
                             (cons (TransformerBlock ed nh
                                     'n-layer nl
                                     'dropout dp
                                     'norm    'rmsnorm
                                     'mlp     'swiglu
                                     'device  dev)
                                   acc))))))
      (setq roll-dim rd
            cond-dim cd
            embed-dim ed
            n-head   nh
            n-layer  nl
            max-seq  ms
            dropout  dp
            device   dev
            in-proj  (Linear (+ rd cd) ed 'device dev 'init-std 0.02)
            pos-emb  (Embedding ms ed 'device dev 'init-std 0.02)
            drop     (Dropout dp)
            blocks   (apply ModuleList blks)
            ln-f     (RMSNorm ed 'device dev)
            out-head (Linear ed rd 'device dev 'init-std 0.02)
            pos-ids  (tensor-arange 0 ms 1 'dtype 'int64 'device dev))))
  (method (submodules)
    (list in-proj pos-emb drop blocks ln-f out-head))
  (method (move-own-parameters! dev)
    (setq pos-ids (pos-ids 'to dev))
    self)
  (method (forward prev-roll next-cond)
    "Forward pass:
  prev-roll : [B, T, 360] piano roll at steps 0..T-1
  next-cond : [B, T, 38]  chord + meter features at target steps 1..T
Returns logits [B, T, 360] for target steps 1..T."
    (let* ((T   (prev-roll 'size 1))
           (x-in (tensor-cat (list (prev-roll 'to device) (next-cond 'to device)) 2))
           (pos  (pos-emb (pos-ids 'narrow 0 0 T)))
           (h    (drop (+ (in-proj x-in) (pos 'unsqueeze 0)))))
      (blocks 'for-each (lambda (blk) (set! h (blk h))))
      (out-head (ln-f h))))
  (method (loss prev-roll next-cond target-roll . rest)
    "Track-balanced positive-weighted BCE loss over active notes and onsets.
Balances high-entropy monophonic solo lines against denser polyphonic comping."
    (let* ((solo-w  (if (>= (length rest) 1) (list-ref rest 0) 10.0))
           (comp-w  (if (>= (length rest) 2) (list-ref rest 1) 6.5))
           (bass-w  (if (>= (length rest) 3) (list-ref rest 2) 6.0))
           (logits  (self 'forward prev-roll next-cond))
           (tgt     (target-roll 'to device))
           (P       *jazz-n-pitches*)
           ;; Per-track active & onset slices
           (ls-a    (logits 'narrow 2 0       P))
           (ts-a    (tgt    'narrow 2 0       P))
           (ls-o    (logits 'narrow 2 P       P))
           (ts-o    (tgt    'narrow 2 P       P))
           (lc-a    (logits 'narrow 2 (* 2 P) P))
           (tc-a    (tgt    'narrow 2 (* 2 P) P))
           (lc-o    (logits 'narrow 2 (* 3 P) P))
           (tc-o    (tgt    'narrow 2 (* 3 P) P))
           (lb-a    (logits 'narrow 2 (* 4 P) P))
           (tb-a    (tgt    'narrow 2 (* 4 P) P))
           (lb-o    (logits 'narrow 2 (* 5 P) P))
           (tb-o    (tgt    'narrow 2 (* 5 P) P)))
      (+ (* 1.3 (+ (weighted-bce-with-logits-loss ls-a ts-a solo-w)
                   (* 1.2 (weighted-bce-with-logits-loss ls-o ts-o (* 1.4 solo-w)))))
         (+ (weighted-bce-with-logits-loss lc-a tc-a comp-w)
            (* 1.2 (weighted-bce-with-logits-loss lc-o tc-o (* 1.5 comp-w))))
         (+ (weighted-bce-with-logits-loss lb-a tb-a bass-w)
            (* 1.2 (weighted-bce-with-logits-loss lb-o tb-o (* 1.4 bass-w))))))))

;; ==================== Autoregressive Sampling & Composition ====================

(define (%jc-sample-categorical probs-list)
  "Sample an index from an unnormalized non-negative probability list."
  (let ((total (apply + probs-list)))
    (if (<= total 1e-9)
        0
        (let ((r (* total (%jc-rand))))
          (let loop ((xs probs-list) (idx 0) (acc 0.0))
            (if (null? (cdr xs))
                idx
                (let ((nacc (+ acc (car xs))))
                  (if (>= nacc r) idx (loop (cdr xs) (+ idx 1) nacc)))))))))

(define (%jc-sample-step-frame logits-1d temperature . opts)
  "Sample a clean, musically coherent 360-dim binary piano-roll frame from predicted logits:
  - Solo (monophonic): uses total track activity P(any) = 1 - prod(1 - p_i) so high-entropy
    bebop lines sample cleanly via top-k softmax over pitch logits!
  - Comp (polyphonic): rhythmic voicings up to 4 notes gated by probability thresholds
  - Bass (monophonic): walking bass note in low register via total activity + top-k softmax"
  (let* ((cfg         (%nn-parse-opts opts
                        '((solo-thresh . 0.48)
                          (comp-thresh . 0.36)
                          (bass-thresh . 0.48)
                          (solo-topk   . 6)
                          (bass-topk   . 4)
                          (max-comp    . 4))))
         (s-th        (dict-ref cfg 'solo-thresh 0.48))
         (c-th        (dict-ref cfg 'comp-thresh 0.36))
         (b-th        (dict-ref cfg 'bass-thresh 0.48))
         (s-k         (dict-ref cfg 'solo-topk 6))
         (b-k         (dict-ref cfg 'bass-topk 4))
         (max-c       (dict-ref cfg 'max-comp 4))
         (P           *jazz-n-pitches*)
         (raw-l       ((logits-1d 'to 'cpu) '->list))
         (lv          (list->vector raw-l))
         (probs       ((nn-sigmoid (logits-1d 'to 'cpu)) '->list))
         (pv          (list->vector probs))
         (temp        (max 0.15 temperature))
         (out         (make-vector *jazz-roll-dim* 0.0))
         ;; Monophonic sampling: gate by P(any note active) then sample pitch via top-k softmax(logit/T)
         (sample-mono
           (lambda (a-off o-off thresh topk p-lo p-hi)
             (let ((cands '())
                   (p-silent 1.0))
               (let loop ((p p-lo))
                 (when (<= p p-hi)
                   (let ((pa (vector-ref pv (+ a-off p)))
                         (la (vector-ref lv (+ a-off p))))
                     (set! p-silent (* p-silent (- 1.0 (min 0.999 pa))))
                     (set! cands (cons (list p pa la) cands)))
                   (loop (+ p 1))))
               (let ((p-any (- 1.0 p-silent)))
                 (when (and (>= p-any thresh) (pair? cands))
                   (let* ((sorted   (%jc-sort cands (lambda (a b) (> (cadr a) (cadr b)))))
                          (kept     (let take ((xs sorted) (k topk) (acc '()))
                                      (if (or (null? xs) (<= k 0)) (reverse acc)
                                          (take (cdr xs) (- k 1) (cons (car xs) acc)))))
                          (max-l    (caddr (car kept)))
                          (weights  (map (lambda (c) (exp (/ (- (caddr c) max-l) temp))) kept))
                          (chosen   (list-ref kept (%jc-sample-categorical weights)))
                          (p        (car chosen))
                          (po       (vector-ref pv (+ o-off p))))
                     (vector-set! out (+ a-off p) 1.0)
                     (when (> po (* 0.45 thresh))
                       (vector-set! out (+ o-off p) 1.0))))))))
         ;; Polyphonic comping sampling: up to max-n voices above threshold
         (sample-poly
           (lambda (a-off o-off thresh max-n p-lo p-hi)
             (let ((cands '()))
               (let loop ((p p-lo))
                 (when (<= p p-hi)
                   (let ((pa (vector-ref pv (+ a-off p))))
                     (when (> pa thresh)
                       (set! cands (cons (cons p pa) cands))))
                   (loop (+ p 1))))
               (let* ((sorted (%jc-sort cands (lambda (a b) (> (cdr a) (cdr b)))))
                      (kept   (let take ((xs sorted) (k max-n) (acc '()))
                                (if (or (null? xs) (<= k 0)) (reverse acc)
                                    (take (cdr xs) (- k 1) (cons (car xs) acc))))))
                 (for-each
                   (lambda (pair-p)
                     (let* ((p  (car pair-p))
                            (po (vector-ref pv (+ o-off p))))
                       (vector-set! out (+ a-off p) 1.0)
                       (when (> po (* 0.65 thresh))
                         (vector-set! out (+ o-off p) 1.0))))
                   kept))))))
    ;; Solo: MIDI 55..88 -> idx 19..52
    (sample-mono 0 P s-th s-k 19 52)
    ;; Comp: MIDI 48..78 -> idx 12..42
    (sample-poly (* 2 P) (* 3 P) c-th max-c 12 42)
    ;; Bass: MIDI 36..58 -> idx 0..22
    (sample-mono (* 4 P) (* 5 P) b-th b-k 0 22)
    (tensor (vector->list out) 'dtype 'float32)))

(define (jazz-compose model chord-chart . opts)
  "Autoregressively compose a brand-new bebop/hardbop piece over `chord-chart`
`((beats . \"Chord\") ...)` using a trained `JazzPianoRollPredictor`!

Options:
  'title          \"LiTorch Bebop Composition\"
  'bpm            168.0
  'steps-per-beat 4
  'temperature    0.95
  'solo-thresh    0.42
  'comp-thresh    0.45
  'bass-thresh    0.42

Returns a `jazz-piece` S-expression ready for WAV/NeuralSynth rendering or `.jazzroll.scm` saving."
  (let* ((cfg    (%nn-parse-opts opts
                   '((title          . "LiTorch Bebop Composition")
                     (bpm            . 168.0)
                     (steps-per-beat . 4)
                     (temperature    . 0.95)
                     (solo-thresh    . 0.48)
                     (comp-thresh    . 0.36)
                     (bass-thresh    . 0.48))))
         (title  (dict-ref cfg 'title "LiTorch Bebop Composition"))
         (bpm    (dict-ref cfg 'bpm 168.0))
         (spb    (dict-ref cfg 'steps-per-beat 4))
         (temp   (dict-ref cfg 'temperature 0.95))
         (s-th   (dict-ref cfg 'solo-thresh 0.42))
         (c-th   (dict-ref cfg 'comp-thresh 0.45))
         (b-th   (dict-ref cfg 'bass-thresh 0.42))
         (dev    (field model 'device))
         (max-s  (field model 'max-seq))
         (expd   (%jc-expand-chords chord-chart spb))
         (cvec   (list-ref expd 0))
         (cevs   (list-ref expd 1))
         (T      (list-ref expd 2))
         ;; Build full conditioning matrix [1, T, 38]
         (cond-rows
           (let loop ((t 0) (acc '()))
             (if (>= t T)
                 (reverse acc)
                 (loop (+ t 1)
                       (cons (append (jazz-chord-feature-list (vector-ref cvec t))
                                     (jazz-meter-feature-list t spb))
                             acc)))))
         (cond-all ((tensor cond-rows 'dtype 'float32 'device dev) 'unsqueeze 0))
         ;; Start-of-piece zero seed frame [1, 1, 360]
         (hist     (tensor-zeros (list 1 1 *jazz-roll-dim*) 'device dev))
         (frames   '()))
    (model 'eval!)
    (no-grad
      (let loop ((t 0))
        (when (< t T)
          (let* ((cur-len (hist 'size 1))
                 (win-len (min cur-len max-s))
                 (r-in    (hist 'narrow 1 (- cur-len win-len) win-len))
                 (c-start (+ (- t win-len) 1))
                 (c-in    (cond-all 'narrow 1 c-start win-len))
                 (logits  (model r-in c-in))
                 (last-l  (((logits 'narrow 1 (- win-len 1) 1) 'squeeze 0) 'squeeze 0))
                 (step-f  (%jc-sample-step-frame last-l temp
                            'solo-thresh s-th 'comp-thresh c-th 'bass-thresh b-th))
                 (step-3d (((step-f 'to dev) 'unsqueeze 0) 'unsqueeze 0)))
            (set! frames (cons step-f frames))
            (set! hist   (tensor-cat (list hist step-3d) 1)))
          (loop (+ t 1)))))
    (let* ((roll-2d (tensor-stack (reverse frames) 0))
           (solo-n  (jazz-roll-tensor->notes roll-2d 0 *jazz-pitch-min* 0.88))
           (comp-n  (jazz-roll-tensor->notes roll-2d 1 *jazz-pitch-min* 0.62))
           (bass-n  (jazz-roll-tensor->notes roll-2d 2 *jazz-pitch-min* 0.84)))
      (list 'jazz-piece
            (list 'title title)
            (list 'source "composed")
            (list 'bpm bpm)
            (list 'steps-per-beat spb)
            (list 'pitch-min *jazz-pitch-min*)
            (list 'pitch-max *jazz-pitch-max*)
            (list 'num-steps T)
            (cons 'chords cevs)
            (list 'tracks
                  (cons 'solo solo-n)
                  (cons 'comp comp-n)
                  (cons 'bass bass-n))))))

;; ==================== Corpus Preparation & Training Loop ====================

(define (jazz-build-training-corpus . opts)
  "Build a training list of `(list roll-tensor cond-tensor)` from:
  1. Any `.jazzroll.scm` files found in `'data-dir` (e.g. extracted via Demucs/MIDI), AND
  2. Built-in bebop & hardbop standards transposed across keys (`'standards-per-tune`).
Options: `'data-dir #f`, `'standards-per-tune 3`, `'steps-per-beat 4`, `'device 'cpu`."
  (let* ((cfg     (%nn-parse-opts opts
                    '((data-dir           . #f)
                      (standards-per-tune . 3)
                      (steps-per-beat     . 4)
                      (device             . cpu))))
         (ddir    (dict-ref cfg 'data-dir #f))
         (spt     (dict-ref cfg 'standards-per-tune 3))
         (spb     (dict-ref cfg 'steps-per-beat 4))
         (dev     (dict-ref cfg 'device 'cpu))
         (pieces  '()))
    (when ddir
      (let ((loaded (jazz-load-dataset-dir ddir)))
        (when (pair? loaded)
          (println (format "  Loaded ~a extracted .jazzroll.scm pieces from ~a" (length loaded) ddir))
          (set! pieces (append loaded pieces)))))
    (when (> spt 0)
      (for-each
        (lambda (std)
          (let loop ((k 0))
            (when (< k spt)
              (let ((tr (modulo (* k 5) 12))) ;; cycle of fourths transpositions!
                (set! pieces (cons (jazz-generate-standard-piece std
                                     'transpose tr 'choruses 2 'steps-per-beat spb)
                                   pieces)))
              (loop (+ k 1)))))
        *jazz-standards*))
    (map (lambda (p) (jazz-piece->tensors p dev)) pieces)))

(define (jazz-train! model corpus . opts)
  "Train `JazzPianoRollPredictor` on `corpus` (list of `(roll-tensor cond-tensor)` pairs).
Options:
  'steps      200
  'batch-size 8
  'seq-len    128
  'lr         2e-3
  'min-lr     2e-4
  'log-every  25
  'save-dir   #f"
  (let* ((cfg     (%nn-parse-opts opts
                    '((steps      . 200)
                      (batch-size . 8)
                      (seq-len    . 128)
                      (lr         . 2e-3)
                      (min-lr     . 2e-4)
                      (log-every  . 25)
                      (save-dir   . #f))))
         (steps   (dict-ref cfg 'steps 200))
         (bs      (dict-ref cfg 'batch-size 8))
         (seq-len (min (dict-ref cfg 'seq-len 128) (field model 'max-seq)))
         (lr      (dict-ref cfg 'lr 2e-3))
         (min-lr  (dict-ref cfg 'min-lr 2e-4))
         (log-ev  (dict-ref cfg 'log-every 25))
         (sdir    (dict-ref cfg 'save-dir #f))
         (dev     (field model 'device))
         (n-corp  (length corpus))
         (opt     (optim-adamw (model 'parameters) lr 0.9 0.95 1e-8 0.01))
         (sched   (CosineLRScheduler lr min-lr (max 5 (quotient steps 10)) steps))
         (zero1   (tensor-zeros (list 1 *jazz-roll-dim*) 'device dev))
         (last-l  0.0))
    (assert (> n-corp 0) "jazz-train!: corpus must be non-empty")
    (model 'train!)
    (let loop ((step 1))
      (when (<= step steps)
        (sched 'step! opt step)
        (optim-zero-grad! opt)
        (let ((prevs '())
              (conds '())
              (tgts  '()))
          (let b-loop ((b 0))
            (when (< b bs)
              (let* ((item  (list-ref corpus (%jc-rand-int n-corp)))
                     (r-raw (car item))
                     (c-raw (cadr item))
                     (T     (r-raw 'size 0))
                     ;; Pad short pieces if needed, else sample a random contiguous window
                     (L     (min seq-len T))
                     (off   (if (> T L) (%jc-rand-int (- T L)) 0))
                     (tgt   (r-raw 'narrow 0 off L))
                     (cnd   (c-raw 'narrow 0 off L))
                     ;; Teacher-forced previous frame (zero at t=0, else previous roll frame)
                     (prv   (if (> off 0)
                                (r-raw 'narrow 0 (- off 1) L)
                                (if (> L 1)
                                    (tensor-cat (list zero1 (tgt 'narrow 0 0 (- L 1))) 0)
                                    zero1)))
                     ;; If piece shorter than seq-len, zero-pad to seq-len
                     (pad-n (- seq-len L))
                     (prv-p (if (> pad-n 0) (tensor-cat (list prv (tensor-zeros (list pad-n *jazz-roll-dim*) 'device dev)) 0) prv))
                     (cnd-p (if (> pad-n 0) (tensor-cat (list cnd (tensor-zeros (list pad-n (+ *jazz-chord-dim* *jazz-meter-dim*)) 'device dev)) 0) cnd))
                     (tgt-p (if (> pad-n 0) (tensor-cat (list tgt (tensor-zeros (list pad-n *jazz-roll-dim*) 'device dev)) 0) tgt)))
                (set! prevs (cons prv-p prevs))
                (set! conds (cons cnd-p conds))
                (set! tgts  (cons tgt-p tgts)))
              (b-loop (+ b 1))))
          (let* ((bx-r (tensor-stack prevs 0))
                 (bx-c (tensor-stack conds 0))
                 (by-r (tensor-stack tgts  0))
                 (loss (model 'loss bx-r bx-c by-r)))
            (loss 'backward!)
            (clip-grad-norm! (model 'parameters) 1.0)
            (optim-step! opt)
            (set! last-l (loss 'item))
            (when (or (= step 1) (= step steps) (= (modulo step log-ev) 0))
              (println (format "  [JazzComposer] step ~a/~a | loss: ~a | lr: ~a"
                               step steps
                               (/ (round (* last-l 10000.0)) 10000.0)
                               (/ (round (* (optim-lr opt) 100000.0)) 100000.0))))))
        (loop (+ step 1))))
    (when sdir
      (model 'save-weights! sdir)
      (println (format "  Saved JazzPianoRollPredictor checkpoint -> ~a" sdir)))
    (model 'eval!)
    last-l))

;; ==================== Swing Audio Rendering (Bridge to NeuralSynth & Built-In Trio) ====================

(define (jazz-step->sec step bpm steps-per-beat swing)
  "Convert quantized grid step to seconds with authentic jazz swing on offbeat eighths."
  (let* ((beat-sec (/ 60.0 (exact->inexact bpm)))
         (step-sec (/ beat-sec (exact->inexact steps-per-beat)))
         (base     (* (exact->inexact step) step-sec)))
    (if (and (= steps-per-beat 4) (= (modulo step 4) 2))
        (+ base (* (- swing 0.5) (* 2.0 step-sec)))
        base)))

(define (jazz-track->timed-notes notes bpm steps-per-beat swing)
  "Convert quantized track notes `((step dur midi vel) ...)` to `((start-sec dur-sec midi vel) ...)`."
  (map (lambda (n)
         (let* ((st  (list-ref n 0))
                (dur (list-ref n 1))
                (m   (list-ref n 2))
                (v   (list-ref n 3))
                (t0  (jazz-step->sec st bpm steps-per-beat swing))
                (t1  (jazz-step->sec (+ st dur) bpm steps-per-beat swing)))
           (list t0 (max 0.04 (- t1 t0)) m v)))
       notes))

(define (jazz-split-poly-voices timed-notes max-voices)
  "Split polyphonic comping notes into up to `max-voices` non-overlapping monophonic voice lanes
so polyphonic piano chords can be rendered cleanly through a monophonic `NeuralSynth`!"
  (let ((lanes   (make-vector max-voices '()))
        (lane-end (make-vector max-voices -1.0)))
    (for-each
      (lambda (ev)
        (let ((t0  (list-ref ev 0))
              (dur (list-ref ev 1))
              (best 0)
              (best-end 1e9))
          (let loop ((v 0))
            (when (< v max-voices)
              (let ((e (vector-ref lane-end v)))
                (when (< e best-end)
                  (set! best v)
                  (set! best-end e)))
              (loop (+ v 1))))
          (vector-set! lanes best (cons ev (vector-ref lanes best)))
          (vector-set! lane-end best (+ t0 dur))))
      timed-notes)
    (let loop ((v 0) (acc '()))
      (if (>= v max-voices)
          (reverse acc)
          (let ((ln (reverse (vector-ref lanes v))))
            (loop (+ v 1) (if (pair? ln) (cons ln acc) acc)))))))

(define (jazz-render-swing-ride total-sec bpm sr)
  "Synthesize a subtle brushed jazz ride cymbal ('spang-a-lang' swing pattern) + hi-hat on 2 & 4."
  (let* ((L        (max 1 (inexact->exact (round (* total-sec sr)))))
         (beat-sec (/ 60.0 (exact->inexact bpm)))
         (out      (tensor-zeros (list L) 'dtype 'float32))
         (noise    (audio-white-noise total-sec sr 1.0))
         ;; High-pass filter white noise for crisp metallic ride shimmer
         (cym-n    (audio-highpass noise 5200.0 sr 0.8))
         (env-vec  (make-vector L 0.0)))
    (let loop ((beat 0))
      (let ((t0 (* beat beat-sec)))
        (when (< t0 total-sec)
          ;; Ride ding on every beat + swing skip-note on beats 2 & 4 (2/3 of beat)
          (let ((hits (if (or (= (modulo beat 4) 1) (= (modulo beat 4) 3))
                          (list (cons t0 0.24) (cons (+ t0 (* 0.66 beat-sec)) 0.16))
                          (list (cons t0 0.19)))))
            (for-each
              (lambda (h)
                (let* ((s0 (inexact->exact (round (* (car h) sr))))
                       (amp (cdr h))
                       (decay-n (inexact->exact (round (* 0.14 sr)))))
                  (let fill ((i 0))
                    (when (and (< i decay-n) (< (+ s0 i) L))
                      (let ((e (* amp (exp (* -26.0 (/ (exact->inexact i) sr))))))
                        (vector-set! env-vec (+ s0 i) (+ (vector-ref env-vec (+ s0 i)) e)))
                      (fill (+ i 1))))))
              hits))
          (loop (+ beat 1)))))
    (* cym-n (tensor (vector->list env-vec) 'dtype 'float32) 0.35)))

(define (jazz-render-with-neural-synth piece synth . opts)
  "Render a composed (or extracted) `jazz-piece` directly through our trained `NeuralSynth` (Part 1)!
Renders:
  - Solo track -> `solo-timbre` (default 0 = Tenor Sax, or 1 = Muted Trumpet)
  - Comp track -> `comp-timbre` (default 2 = Fender Rhodes EP, split into polyphonic voice lanes)
  - Bass track -> `bass-timbre` (default 3 = Upright Bass)
  - Optional subtle brushed swing ride cymbal (`'drums? #t`) + Schroeder reverb (`'reverb? #t`)!

Returns 1D float32 CPU waveform tensor at `(field synth 'sr)` Hz."
  (let* ((cfg     (%nn-parse-opts opts
                    '((solo-timbre . 0)
                      (comp-timbre . 2)
                      (bass-timbre . 3)
                      (swing       . 0.62)
                      (drums?      . #t)
                      (reverb?     . #t)
                      (chunk-size  . 8192))))
         (s-timb  (dict-ref cfg 'solo-timbre 0))
         (c-timb  (dict-ref cfg 'comp-timbre 2))
         (b-timb  (dict-ref cfg 'bass-timbre 3))
         (swing   (dict-ref cfg 'swing 0.62))
         (drums?  (dict-ref cfg 'drums? #t))
         (reverb? (dict-ref cfg 'reverb? #t))
         (csize   (dict-ref cfg 'chunk-size 8192))
         (sr      (field synth 'sr))
         (bpm     (jazz-piece-field piece 'bpm 168.0))
         (spb     (jazz-piece-field piece 'steps-per-beat 4))
         (T       (jazz-piece-field piece 'num-steps 64))
         (dur-sec (+ 0.6 (jazz-step->sec T bpm spb swing)))
         (solo-ev (jazz-track->timed-notes (jazz-piece-track piece 'solo) bpm spb swing))
         (comp-ev (jazz-track->timed-notes (jazz-piece-track piece 'comp) bpm spb swing))
         (bass-ev (jazz-track->timed-notes (jazz-piece-track piece 'bass) bpm spb swing))
         (L       (max 1 (inexact->exact (round (* dur-sec sr)))))
         (mix     (tensor-zeros (list L) 'dtype 'float32)))
    ;; 1. Solo horn via NeuralSynth
    (when (pair? solo-ev)
      (let ((w (synth 'synthesize-notes solo-ev dur-sec s-timb csize 5.2 12.0)))
        (set! mix (+ mix (* w 0.62)))))
    ;; 2. Polyphonic comping via NeuralSynth voice lanes
    (when (pair? comp-ev)
      (let ((lanes (jazz-split-poly-voices comp-ev 4)))
        (for-each
          (lambda (lane)
            (let ((w (synth 'synthesize-notes lane dur-sec c-timb csize 0.0 0.0)))
              (set! mix (+ mix (* w 0.24)))))
          lanes)))
    ;; 3. Walking bass via NeuralSynth
    (when (pair? bass-ev)
      (let ((w (synth 'synthesize-notes bass-ev dur-sec b-timb csize 0.0 0.0)))
        (set! mix (+ mix (* w 0.52)))))
    ;; 4. Subtle jazz swing ride cymbal
    (when drums?
      (set! mix (+ mix (jazz-render-swing-ride dur-sec bpm sr))))
    ;; 5. Jazz club room ambience
    (let ((final-wav (if reverb? (audio-reverb mix sr 0.62 0.35 0.18) mix)))
      (audio-normalize final-wav 0.92))))

(define (jazz-print-pianoroll piece . rest)
  "Print a compact ASCII piano-roll visualization of a `jazz-piece` (solo `S`, comp `C`, bass `B`)."
  (let* ((max-steps (if (pair? rest) (car rest) 64))
         (title     (jazz-piece-field piece 'title "Untitled"))
         (bpm       (jazz-piece-field piece 'bpm 168.0))
         (T         (min max-steps (jazz-piece-field piece 'num-steps 64)))
         (solo      (jazz-piece-track piece 'solo))
         (comp      (jazz-piece-track piece 'comp))
         (bass      (jazz-piece-track piece 'bass)))
    (println (format "  Piece: ~a | BPM: ~a | Steps: ~a (showing ~a) | Notes: solo=~a comp=~a bass=~a"
                     title bpm (jazz-piece-field piece 'num-steps 64) T
                     (length solo) (length comp) (length bass)))
    (let ((chords (jazz-piece-field piece 'chords '())))
      (println (format "  Chords: ~a"
                       (let loop ((cs chords) (k 0) (acc ""))
                         (if (or (null? cs) (>= k 12))
                             acc
                             (loop (cdr cs) (+ k 1)
                                   (string-append acc (if (= k 0) "" " | ") (cadar cs))))))))))
