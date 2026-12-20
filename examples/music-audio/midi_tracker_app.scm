;; ============================================================================
;; examples/music-audio/midi_tracker_app.scm — LiTorch MIDI Tracker GUI Application
;; ============================================================================
;;
;; Full-featured Renoise / MilkyTracker / Polyend-inspired MIDI Tracker GUI built on
;; top of `packages/midi_tracker` + `packages/gui` (Qt 6) + `packages/music` (ALSA/PipeWire/CoreMIDI).
;;
;; Features:
;;   - 8-track scrollable Pattern Editor with exact sub-column cursor (Note / Inst / Vel / FX / Val)
;;   - Song Order Arranger (Add / Duplicate / Insert / Delete / Reorder patterns)
;;   - 12-Instrument Bank with MIDI Channel, GM Program, color badges, and instant click auditioning
;;   - Built-in multi-timbral PyTorch Synth + Drum Kit for zero-setup audio output
;;   - Dual live ALSA/PipeWire MIDI Routing:
;;       * MIDI Out -> drive external synths, DAWs, or LiTorch Minimoog / VCS3 / Physical Synth!
;;       * MIDI In  -> live step-record notes from any hardware MIDI controller directly into patterns!
;;   - Classic 2-octave QWERTY Piano entry, hex editing, Euclidean generator, FX ramp interpolation,
;;     velocity humanizer, Mute/Solo per track, live stereo oscilloscope, `.lttrk` project save/load,
;;     and Standard MIDI File (`.mid`, SMF Format 1) Export & Import!
;;
;; Usage:
;;   ./litorch examples/music-audio/midi_tracker_app.scm
;;   ./litorch examples/music-audio/midi_tracker_app.scm --demo 1         ; Hardbop Quartet
;;   ./litorch examples/music-audio/midi_tracker_app.scm --midi-out Fluid
;;   ./litorch examples/music-audio/midi_tracker_app.scm --smoke-test --screenshot /tmp/midi_tracker.png

(import "midi_tracker")
(import "gui")

(define *has-music* (try (begin (import "music") #t) (catch _ #f)))

;; ==================== CLI Flags ====================

(define (arg-flag? flag) (and (member flag *args*) #t))
(define (arg-value flag default)
  (let loop ((xs *args*))
    (cond ((or (null? xs) (null? (cdr xs))) default)
          ((string=? (car xs) flag) (cadr xs))
          (else (loop (cdr xs))))))

(define *smoke?*       (arg-flag? "--smoke-test"))
(define *audio-dev*    (arg-value "--device" (if *smoke?* "null" "default")))
(define *init-demo*    (or (string->number (arg-value "--demo" "0")) 0))
(define *load-arg*     (arg-value "--load" #f))
(define *midi-out-arg* (arg-value "--midi-out" #f))
(define *midi-in-arg*  (arg-value "--midi-in" #f))
(define *shot-path*    (arg-value "--screenshot" "/tmp/midi_tracker_panel.png"))

;; ==================== Audio, MIDI & Tracker Engine State ====================

(define *sr* 48000.0)
(define *audio-out* #f)
(define *midi-out*  #f)
(define *midi-in*   #f)

(when *has-music*
  (try
    (begin
      (setq *audio-out* (AudioOut *audio-dev* 48000 2 512 #t))
      (setq *sr* (exact->inexact (*audio-out* 'sample-rate)))
      (setq *midi-out* (MidiOut "LiTorch-Tracker" "MIDI Out"))
      (setq *midi-in*  (MidiIn  "LiTorch-Tracker" "MIDI In")))
    (catch err
      (println "Note: Audio/MIDI init fallback:" err)
      (setq *audio-out* #f))))

(define (make-demo-by-idx idx)
  (cond ((= idx 1) (make-demo-song-jazz-bop))
        ((= idx 2) (make-demo-song-chiptune))
        ((= idx 3) (make-blank-song))
        (else      (make-demo-song-electro))))

(define *song*
  (cond
    ((and *load-arg* (file-exists? *load-arg*))
     (if (string-contains? *load-arg* ".mid")
         (tracker-import-midi *load-arg*)
         (tracker-load-project *load-arg*)))
    (else (make-demo-by-idx *init-demo*))))

(define *synth* (TrackerSynth *sr*))
(*synth* 'sync-instruments! *song*)

(define *player*
  (TrackerPlayer *song* *midi-out*
                 (lambda (_trk ev) (*synth* 'handle-event! ev *song*))))

;; Editor & UI State
(define *cur-order*     0)
(define *cur-pat*       (car (*song* 'order)))
(define *cur-row*       0)
(define *cur-trk*       0)
(define *cur-subcol*    0)   ;; 0=NOTE 1=INST 2=VOL 3=FX-CMD 4=FX-VAL
(define *cur-inst*      0)
(define *cur-oct*       4)
(define *edit-step*     1)
(define *edit-mode?*    #t)
(define *follow?*       #t)
(define *audio-on?*     #t)
(define *scroll-row*    0)
(define *hex-nibble-hi* #t)  ;; toggles high/low nibble while typing 2-digit hex
(define *midi-rx-ticks* 0)
(define *midi-last-msg* "Ready")
(define *scope-buf*     (make-vector 120 0.0))
(define *vu-l*          0.0)
(define *vu-r*          0.0)
(define *audition-note* #f)

(define *midi-out-ports* '())
(define *midi-in-ports*  '())
(define *midi-out-conns* '())
(define *midi-in-conns*  '())

(define (active-pattern) (*song* 'pattern *cur-pat*))

(define (clamp-cursor!)
  (let* ((pat (active-pattern))
         (nr  (pat 'num-rows))
         (nt  (*song* 'num-tracks)))
    (setq *cur-row*    (tracker-clamp *cur-row* 0 (- nr 1))
          *cur-trk*    (tracker-clamp *cur-trk* 0 (- nt 1))
          *cur-subcol* (tracker-clamp *cur-subcol* 0 4))))

(define (ensure-row-visible! r)
  (let* ((vis 28)
         (nr  ((active-pattern) 'num-rows))
         (max-s (max 0 (- nr vis))))
    (cond
      ((< r *scroll-row*) (setq *scroll-row* (max 0 r)))
      ((>= r (+ *scroll-row* vis)) (setq *scroll-row* (min max-s (+ (- r vis) 1)))))))

;; ==================== MIDI Port Discovery & Routing ====================

(define (list-midi-ports-by-dir dir)
  (if (and *has-music* *midi-out* *midi-in*)
      (let* ((out-cid (car (*midi-out* 'address)))
             (in-cid  (car (*midi-in*  'address)))
             (all     (music-midi-ports)))
        (let loop ((ps all) (acc '()))
          (if (null? ps)
              (reverse acc)
              (let* ((p (car ps)) (cid (list-ref p 0)) (pid (list-ref p 1))
                     (cname (list-ref p 2)) (pname (list-ref p 3))
                     (can-r (list-ref p 4)) (can-w (list-ref p 5))
                     (ok-dir (if (eq? dir 'out) can-w can-r)))
                (if (and ok-dir (not (= cid 0)) (not (= cid out-cid)) (not (= cid in-cid))
                         (not (string=? cname "System")))
                    (loop (cdr ps) (cons (list cid pid cname pname) acc))
                    (loop (cdr ps) acc))))))
      '()))

(define (midi-disconnect-outputs!)
  (when *midi-out*
    (for-each (lambda (cp) (try (*midi-out* 'disconnect-to! (car cp) (cdr cp)) (catch _ #f)))
              *midi-out-conns*)
    (setq *midi-out-conns* '())))

(define (midi-connect-output! cid pid)
  (when *midi-out*
    (try (begin (*midi-out* 'connect-to! cid pid)
                (setq *midi-out-conns* (cons (cons cid pid) *midi-out-conns*)) #t)
         (catch _ #f))))

(define (midi-disconnect-inputs!)
  (when *midi-in*
    (for-each (lambda (cp) (try (*midi-in* 'disconnect-from! (car cp) (cdr cp)) (catch _ #f)))
              *midi-in-conns*)
    (setq *midi-in-conns* '())))

(define (midi-connect-input! cid pid)
  (when *midi-in*
    (try (begin (*midi-in* 'connect-from! cid pid)
                (setq *midi-in-conns* (cons (cons cid pid) *midi-in-conns*)) #t)
         (catch _ #f))))

(define (midi-auto-connect-startup!)
  (when (and *has-music* *midi-out* *midi-in*)
    (let ((oa (*midi-out* 'address))
          (ia (*midi-in*  'address)))
      (println (format "  Tracker MIDI Out: LiTorch-Tracker:MIDI Out (~a:~a)" (car oa) (cadr oa)))
      (println (format "  Tracker MIDI In : LiTorch-Tracker:MIDI In  (~a:~a)" (car ia) (cadr ia))))
    (when *midi-out-arg*
      (let ((hit (music-find-midi-port *midi-out-arg* 'out)))
        (when hit
          (midi-connect-output! (car hit) (cadr hit))
          (println (format "  Auto-connected MIDI Out -> ~a:~a (~a)" (car hit) (cadr hit) (caddr hit))))))
    (when *midi-in-arg*
      (let ((hit (music-find-midi-port *midi-in-arg* 'in)))
        (when hit
          (midi-connect-input! (car hit) (cadr hit))
          (println (format "  Auto-connected MIDI In  <- ~a:~a (~a)" (car hit) (cadr hit) (caddr hit))))))))

;; Handle incoming live MIDI In events -> audition + step-record at cursor when Edit Mode ON!
(define (handle-live-midi-in! ev)
  (when (pair? ev)
    (setq *midi-rx-ticks* 8)
    (cond
      ((and (eq? (car ev) 'note-on) (> (cadddr ev) 0))
       (let ((note (caddr ev)) (vel (cadddr ev)))
         (setq *midi-last-msg* (format "IN ~a v~a" (tracker-note->string note) vel))
         (*player* 'audition-note! note *cur-inst* vel)
         (when *edit-mode?*
           (let ((pat (active-pattern)))
             (pat 'set-note! *cur-row* *cur-trk* note *cur-inst* vel)
             (setq *cur-row* (modulo (+ *cur-row* *edit-step*) (pat 'num-rows)))
             (ensure-row-visible! *cur-row*)))))
      ((or (eq? (car ev) 'note-off) (and (eq? (car ev) 'note-on) (= (cadddr ev) 0)))
       (*player* 'audition-off! (caddr ev) *cur-inst*)))))

;; ==================== Real-Time Tick: Sequencer + Audio + Scope ====================

(define (tracker-tick!)
  (when (> *midi-rx-ticks* 0) (setq *midi-rx-ticks* (- *midi-rx-ticks* 1)))
  (when *midi-in* (for-each handle-live-midi-in! (*midi-in* 'poll)))

  (*player* 'advance-to-ms! (time-ms))
  (when (and (*player* 'playing?) *follow?*)
    (setq *cur-order* (*player* 'order-idx)
          *cur-pat*   (*player* 'pat-idx)
          *cur-row*   (*player* 'row))
    (ensure-row-visible! *cur-row*))

  (when *audio-on?*
    (let ((target-q (if *audio-out* 2048 512)) (blk 512))
      (let loop ((iters 0))
        (let ((queued (if *audio-out* (*audio-out* 'queued-frames) (* iters blk))))
          (when (and (< queued target-q) (< iters 4))
            (no-grad
              (let* ((st (tensor-clamp (*synth* 'render blk) -0.98 0.98))
                     (L  (st 'select 0 0))
                     (R  (st 'select 0 1))
                     (m  (* 0.5 (+ L R))))
                (when *audio-out* (*audio-out* 'push! st))
                (setq *vu-l* (+ (* 0.65 *vu-l*) (* 0.35 (((L 'abs) 'max) 'item)))
                      *vu-r* (+ (* 0.65 *vu-r*) (* 0.35 (((R 'abs) 'max) 'item))))
                (let ((pts ((m 'slice 0 0 120) '->list)))
                  (let sl ((i 0) (xs pts))
                    (when (and (< i 120) (pair? xs))
                      (vector-set! *scope-buf* i (car xs))
                      (sl (+ i 1) (cdr xs)))))))
            (loop (+ iters 1))))))))

;; ==================== Canvas Geometry Constants (1440 x 800) ====================

(define *W* 1440)
(define *H* 800)

;; Left Sidebar (x = 12..252)
(define *ORD-X* 12)  (define *ORD-Y* 12)  (define *ORD-W* 240) (define *ORD-H* 298)
(define *INS-X* 12)  (define *INS-Y* 320) (define *INS-W* 240) (define *INS-H* 402)
(define *SCP-X* 12)  (define *SCP-Y* 732) (define *SCP-W* 240) (define *SCP-H* 58)

;; Right Pattern Editor Area (x = 264..1428)
(define *BAR-X* 264) (define *BAR-Y* 12)  (define *BAR-W* 1164) (define *BAR-H* 42)
(define *GRD-X* 264) (define *GRD-Y* 62)  (define *GRD-W* 1164) (define *GRD-H* 680)
(define *FTR-X* 264) (define *FTR-Y* 750) (define *FTR-W* 1164) (define *FTR-H* 40)

(define *GUT-W* 42)   ;; Row-number gutter width
(define *TRK-W* 140)  ;; Exact 8 * 140 = 1120 -> 264 + 42 + 1120 = 1426 (inside 1428!)
(define *HDR-H* 48)   ;; Track header height
(define *ROW-H* 22)   ;; Pattern row height
(define *VIS-ROWS* 28)

;; Shared clickable button definitions
(define *ord-btns*
  (list (list 'new  "+New" 20  280 42 22)
        (list 'dup  "Dup"  66  280 34 22)
        (list 'ins  "Ins" 104  280 30 22)
        (list 'del  "Del" 138  280 30 22)
        (list 'p-   "P-"  172  280 24 22)
        (list 'p+   "P+"  199  280 24 22)
        (list 'up   "^"   226  280 18 22)))

(define *pat-tool-btns*
  (list (list 'oct-   "Oct -"     844 21 54 24)
        (list 'oct+   "Oct +"     904 21 54 24)
        (list 'euclid "Euclid"    964 21 58 24)
        (list 'interp "Ramp FX"  1028 21 68 24)
        (list 'human  "Humanize" 1102 21 72 24)
        (list 'clrtrk "Clr Trk"  1180 21 62 24)
        (list 'clrpat "Clr Pat"  1248 21 62 24)
        (list 'follow "Follow"   1316 21 102 24)))

;; ==================== Drawing Routines ====================

(define (draw-card c x y w h title accent)
  (c 'draw-rect x y w h "#131720" "#2e3748" 1.4)
  (c 'draw-rect x y w 22 "#0d1017" "#2e3748" 1.0)
  (c 'draw-rect x y 4 22 accent #f 0.0)
  (c 'draw-text (+ x 10) (+ y 15) title "#dbe4f0" 8.5))

(define (draw-order-panel c)
  (draw-card c *ORD-X* *ORD-Y* *ORD-W* *ORD-H* "SONG ORDER (ARRANGER)" "#4fc3f7")
  (let* ((ord  (*song* 'order))
         (olen (length ord))
         (play-o (and (*player* 'playing?) (*player* 'order-idx)))
         (max-vis 10))
    (let loop ((i 0))
      (when (and (< i olen) (< i max-vis))
        (let* ((pi   (list-ref ord i))
               (p    (*song* 'pattern pi))
               (ry   (+ *ORD-Y* 28 (* i 24)))
               (sel? (= i *cur-order*))
               (ply? (and play-o (= i play-o))))
          (c 'draw-rect (+ *ORD-X* 8) ry (- *ORD-W* 16) 21
                        (cond (ply? "#193b2f") (sel? "#1e2e44") (else "#10141c"))
                        (cond (ply? "#48c78e") (sel? "#4fc3f7") (else "#262f3e"))
                        (if (or sel? ply?) 1.5 1.0))
          (c 'draw-text (+ *ORD-X* 15) (+ ry 14)
                        (format "~a:" (tracker-hex2 i))
                        (if ply? "#66f2aa" "#7e8ca2") 8.0)
          (c 'draw-text (+ *ORD-X* 42) (+ ry 14)
                        (format "P~a  ~a" (tracker-hex2 pi) (p 'name))
                        (if (or sel? ply?) "#ffffff" "#bcc8da") 8.0))
        (loop (+ i 1))))
    ;; Action buttons along bottom of Order card
    (for-each
      (lambda (b)
        (let ((lbl (list-ref b 1)) (bx (list-ref b 2)) (by (list-ref b 3)) (bw (list-ref b 4)) (bh (list-ref b 5)))
          (c 'draw-rect bx by bw bh "#1a2230" "#3c4b62" 1.1)
          (c 'draw-text (+ bx 5) (+ by 15) lbl "#d6e2f2" 7.6)))
      *ord-btns*)))

(define (draw-instrument-panel c)
  (draw-card c *INS-X* *INS-Y* *INS-W* *INS-H* "INSTRUMENT BANK (CLICK=SELECT)" "#ffd54f")
  (let ((n (*song* 'num-instruments)))
    (for* (i 0 (min n 12))
      (let* ((in   (*song* 'instrument i))
             (ry   (+ *INS-Y* 28 (* i 30)))
             (sel? (= i *cur-inst*))
             (col  (in 'color)))
        (c 'draw-rect (+ *INS-X* 8) ry (- *INS-W* 16) 26
                      (if sel? "#232e3f" "#10141c")
                      (if sel? col "#262f3e")
                      (if sel? 1.8 1.0))
        (c 'draw-rect (+ *INS-X* 10) (+ ry 4) 6 18 col #f 0.0)
        (c 'draw-text (+ *INS-X* 22) (+ ry 17)
                      (format "~a ~a" (tracker-hex2 i) (in 'name))
                      (if sel? "#ffffff" "#c5d1e0") 8.2)
        (c 'draw-text (+ *INS-X* 184) (+ ry 17)
                      (format "CH~a" (+ (in 'midi-channel) 1))
                      "#8898b0" 7.4)))))

(define (draw-scope-panel c)
  (c 'draw-rect *SCP-X* *SCP-Y* *SCP-W* *SCP-H* "#0a130e" "#2e3d35" 1.4)
  (let* ((mid (+ *SCP-Y* 30.0))
         (sx0 (+ *SCP-X* 6))
         (sw  (- *SCP-W* 66)))
    (c 'draw-line sx0 mid (+ sx0 sw) mid "#173424" 1.0)
    (let ((pts (let loop ((i 0) (acc '()))
                 (if (>= i 120) (reverse acc)
                     (loop (+ i 1)
                           (cons (list (+ sx0 (* (/ i 119.0) sw))
                                       (- mid (* (tracker-clamp (vector-ref *scope-buf* i) -1.0 1.0) 22.0)))
                                 acc))))))
      (c 'draw-polyline pts "#42f584" 1.6))
    ;; MIDI TX / RX LEDs on right side of scope
    (let ((tx? (*player* 'midi-tx-active?))
          (rx? (> *midi-rx-ticks* 0)))
      (c 'draw-circle (+ *SCP-X* 194) (+ *SCP-Y* 19) 4.5 (if tx? "#48f590" "#152b1f") "#4a5c52" 1.0)
      (c 'draw-text   (+ *SCP-X* 204) (+ *SCP-Y* 23) "TX" (if tx? "#8dffbb" "#6d7d74") 7.5)
      (c 'draw-circle (+ *SCP-X* 194) (+ *SCP-Y* 40) 4.5 (if rx? "#ffcf40" "#2e2712") "#5c543a" 1.0)
      (c 'draw-text   (+ *SCP-X* 204) (+ *SCP-Y* 44) "RX" (if rx? "#ffe588" "#7c745c") 7.5))))

(define (draw-pattern-toolbar c)
  (c 'draw-rect *BAR-X* *BAR-Y* *BAR-W* *BAR-H* "#131720" "#2e3748" 1.4)
  (let* ((pat  (active-pattern))
         (sc-n (vector-ref '#("NOTE" "INST" "VEL" "FX" "VAL") *cur-subcol*))
         (rec-col (if *edit-mode?* "#ff6b6b" "#4fc3f7")))
    (c 'draw-rect *BAR-X* *BAR-Y* 5 *BAR-H* rec-col #f 0.0)
    (c 'draw-text (+ *BAR-X* 14) (+ *BAR-Y* 18)
                  (format "PAT ~a: ~a  |  ~a ROWS  |  ~a BPM  |  LPB ~a  |  SWING ~a%"
                          (tracker-hex2 *cur-pat*) (pat 'name) (pat 'num-rows)
                          (inexact->exact (round (*song* 'bpm))) (*song* 'lpb)
                          (inexact->exact (round (* 100.0 (*song* 'swing)))))
                  "#eef4fc" 8.8)
    (c 'draw-text (+ *BAR-X* 14) (+ *BAR-Y* 34)
                  (format "CURSOR: R~a T~a [~a]   |   INST ~a (~a)   |   OCT ~a   |   STEP ~a   |   ~a"
                          (tracker-hex2 *cur-row*) (+ *cur-trk* 1) sc-n
                          (tracker-hex2 *cur-inst*) ((*song* 'instrument *cur-inst*) 'name)
                          *cur-oct* *edit-step* (if *edit-mode?* "REC/EDIT ON" "NAV ONLY"))
                  "#8da2bc" 7.6)
    ;; Quick pattern tool buttons
    (for-each
      (lambda (b)
        (let* ((id  (list-ref b 0)) (lbl (list-ref b 1))
               (bx  (list-ref b 2)) (by  (list-ref b 3)) (bw (list-ref b 4)) (bh (list-ref b 5))
               (fol? (and (eq? id 'follow) *follow?*)))
          (c 'draw-rect bx by bw bh
                        (if fol? "#1a3b2e" "#1a2230")
                        (if fol? "#48c78e" "#3c4b62") 1.2)
          (c 'draw-text (+ bx 8) (+ by 16)
                        (if (eq? id 'follow) (if *follow?* "Follow: ON" "Follow: OFF") lbl)
                        (if fol? "#a8ffd0" "#d8e4f4") 7.8)))
      *pat-tool-btns*)))

(define (draw-pattern-grid c)
  (let* ((pat    (active-pattern))
         (nr     (pat 'num-rows))
         (nt     (min 8 (*song* 'num-tracks)))
         (lpb    (*song* 'lpb))
         (play?  (*player* 'playing?))
         (p-pat  (*player* 'pat-idx))
         (p-row  (*player* 'row))
         (grid-y (+ *GRD-Y* *HDR-H*)))
    ;; Outer frame
    (c 'draw-rect *GRD-X* *GRD-Y* *GRD-W* *GRD-H* "#0d1118" "#323d50" 1.5)
    ;; Gutter header
    (c 'draw-rect *GRD-X* *GRD-Y* *GUT-W* *HDR-H* "#141923" "#2c3648" 1.0)
    (c 'draw-text (+ *GRD-X* 8) (+ *GRD-Y* 20) "ROW" "#8596ae" 7.8)
    (c 'draw-text (+ *GRD-X* 10) (+ *GRD-Y* 38) "HEX" "#5c6c82" 7.0)

    ;; Track Headers (0..7)
    (for* (t 0 nt)
      (let* ((tx    (+ *GRD-X* *GUT-W* (* t *TRK-W*)))
             (aud?  (*song* 'track-audible? t))
             (mut?  (*song* 'track-muted? t))
             (sol?  (*song* 'track-solo? t))
             (lvl   (*player* 'track-level t))
             (curt? (= t *cur-trk*)))
        (c 'draw-rect tx *GRD-Y* *TRK-W* *HDR-H*
                      (if curt? "#1b2434" "#131822")
                      (if curt? "#4fc3f7" "#2a3345") 1.1)
        ;; Track Name + MIDI Channel
        (c 'draw-text (+ tx 7) (+ *GRD-Y* 16)
                      (format "T~a ~a" (+ t 1) (*song* 'track-name t))
                      (if aud? "#edf3fc" "#5e6a7c") 8.0)
        (c 'draw-text (+ tx 98) (+ *GRD-Y* 16)
                      (format "CH~a" (+ (*song* 'track-channel t) 1))
                      "#788ba4" 7.3)
        ;; Mute [M] & Solo [S] mini-buttons
        (c 'draw-rect (+ tx 7) (+ *GRD-Y* 24) 18 17
                      (if mut? "#7c2020" "#1b212d") (if mut? "#ff6b6b" "#3b475c") 1.0)
        (c 'draw-text (+ tx 12) (+ *GRD-Y* 36) "M" (if mut? "#ffffff" "#8b9bb2") 7.6)
        (c 'draw-rect (+ tx 29) (+ *GRD-Y* 24) 18 17
                      (if sol? "#7c5e14" "#1b212d") (if sol? "#ffcf40" "#3b475c") 1.0)
        (c 'draw-text (+ tx 35) (+ *GRD-Y* 36) "S" (if sol? "#ffffff" "#8b9bb2") 7.6)
        ;; Live Track Activity / VU Bar
        (c 'draw-rect (+ tx 53) (+ *GRD-Y* 28) 78 9 "#090c12" "#263042" 1.0)
        (when (> lvl 0.02)
          (c 'draw-rect (+ tx 54) (+ *GRD-Y* 29) (* 76.0 (tracker-clamp lvl 0.0 1.0)) 7
                        (if aud? "#48c78e" "#586270") #f 0.0))))

    ;; Sub-column micro-legend bar (row strip right below header? No, crisp rows immediately!)
    ;; Visible Pattern Rows (28 rows)
    (for* (vi 0 *VIS-ROWS*)
      (let ((r (+ *scroll-row* vi)))
        (when (< r nr)
          (let* ((ry     (+ grid-y 2 (* vi *ROW-H*)))
                 (is-bar (= (modulo r (* lpb 4)) 0))
                 (is-bt  (= (modulo r lpb) 0))
                 (is-cur (= r *cur-row*))
                 (is-ply (and play? (= p-pat *cur-pat*) (= r p-row)))
                 (row-bg (cond
                           (is-ply "#153629")
                           (is-cur "#1a2538")
                           (is-bar "#171e2b")
                           (is-bt  "#121722")
                           (else   "#0d1118"))))
            ;; Full row background
            (c 'draw-rect (+ *GRD-X* 1) ry (- *GRD-W* 2) *ROW-H* row-bg #f 0.0)
            ;; Row number gutter cell
            (c 'draw-text (+ *GRD-X* 10) (+ ry 15) (tracker-hex2 r)
                          (cond (is-ply "#58ff9a") (is-cur "#ffcf40") (is-bar "#9ab0cc") (is-bt "#6d7f98") (else "#485468"))
                          8.2)
            ;; Track cells
            (for* (t 0 nt)
              (let* ((tx    (+ *GRD-X* *GUT-W* (* t *TRK-W*)))
                     (cell  (pat 'cell r t))
                     (aud?  (*song* 'track-audible? t))
                     (note  (vector-ref cell 0))
                     (inst  (vector-ref cell 1))
                     (vol   (vector-ref cell 2))
                     (fx    (vector-ref cell 3))
                     (fxv   (vector-ref cell 4))
                     (nstr  (tracker-note->string note))
                     (istr  (tracker-hex2 inst))
                     (vstr  (tracker-hex2 vol))
                     (fstr  (tracker-fx->string fx fxv))
                     (ncol  (cond ((not aud?) "#3a4250")
                                  ((eq? note 'off) "#ffb74d")
                                  ((eq? note 'cut) "#ff7043")
                                  ((integer? note) "#7ce8ff")
                                  (else "#333d4f")))
                     (icol  (if (and aud? inst) "#ffd54f" "#2b3342"))
                     (vcol  (if (and aud? vol)  "#66e89b" "#2b3342"))
                     (fcol  (if (and aud? fx)   "#e091ff" "#2b3342")))
                ;; Vertical track separator
                (c 'draw-line tx ry tx (+ ry *ROW-H*) "#1d2534" 1.0)
                ;; Active edit cursor highlight box around the exact sub-column!
                (when (and is-cur (= t *cur-trk*))
                  (let* ((sc-x (vector-ref '#(4 43 68 94 107) *cur-subcol*))
                         (sc-w (vector-ref '#(36 22 22 13 24) *cur-subcol*))
                         (ccol (if *edit-mode?* "#ffcf40" "#4fc3f7")))
                    (c 'draw-rect (+ tx sc-x) (+ ry 1) sc-w (- *ROW-H* 2) "#2c3d58" ccol 1.6)))
                ;; Draw exact sub-column strings (fixed pixel offsets -> perfect tabular alignment!)
                (c 'draw-text (+ tx 7)  (+ ry 15) nstr ncol 8.4)
                (c 'draw-text (+ tx 45) (+ ry 15) istr icol 8.0)
                (c 'draw-text (+ tx 70) (+ ry 15) vstr vcol 8.0)
                (c 'draw-text (+ tx 96) (+ ry 15) fstr fcol 8.0)))))))
    ;; Subtle scrollbar indicator on right edge of pattern grid
    (let* ((sb-x (+ *GRD-X* *GRD-W* -6))
           (sb-y (+ grid-y 4))
           (sb-h (- *GRD-H* *HDR-H* 8))
           (frac (min 1.0 (/ (exact->inexact *VIS-ROWS*) (max 1 nr))))
           (th   (max 24.0 (* sb-h frac)))
           (ty   (+ sb-y (* (- sb-h th) (/ (exact->inexact *scroll-row*) (max 1 (- nr *VIS-ROWS*)))))))
      (c 'draw-rect sb-x sb-y 4 sb-h "#141a24" #f 0.0)
      (c 'draw-rect sb-x ty   4 th   "#4fc3f7" #f 0.0))))

(define (draw-footer c)
  (c 'draw-rect *FTR-X* *FTR-Y* *FTR-W* *FTR-H* "#11151d" "#2b3446" 1.2)
  (c 'draw-text (+ *FTR-X* 12) (+ *FTR-Y* 16)
                "KEYS: Arrows/Tab = Move  |  Z..M / Q..I = 2-Oct Piano  |  0-9,A-F = Hex  |  = NoteOff  |  Bksp = Clear  |  Space = Play/Stop  |  [ ] = Octave"
                "#b4c6dc" 7.8)
  (c 'draw-text (+ *FTR-X* 12) (+ *FTR-Y* 32)
                "FX: Axy=Arp  |  Uxx/Dxx=PitchSlide  |  Fxx=Cutoff(CC74)  |  Pxx=Pan(CC10)  |  Mxx=Mod(CC1)  |  Kxx=Cut  |  Qxx=Delay  |  Rxy=Retrig  |  Txx=BPM  |  Bxx/Jxx=Jump"
                "#889bb4" 7.4))

(define (redraw-panel! c)
  (c 'clear "#090c12")
  (draw-order-panel c)
  (draw-instrument-panel c)
  (draw-scope-panel c)
  (draw-pattern-toolbar c)
  (draw-pattern-grid c)
  (draw-footer c))

;; ==================== Keyboard Editing (Classic Tracker Workflow) ====================

(define *qwerty-piano*
  '((z . 0) (s . 1) (x . 2) (d . 3) (c . 4) (v . 5) (g . 6) (b . 7) (h . 8) (n . 9) (j . 10) (m . 11)
    (q . 12) (|2| . 13) (w . 14) (|3| . 15) (e . 16) (r . 17) (|5| . 18) (t . 19) (|6| . 20) (y . 21) (|7| . 22) (u . 23) (i . 24)))

(define *hex-keys*
  '((|0| . 0) (|1| . 1) (|2| . 2) (|3| . 3) (|4| . 4) (|5| . 5) (|6| . 6) (|7| . 7)
    (|8| . 8) (|9| . 9) (a . 10) (b . 11) (c . 12) (d . 13) (e . 14) (f . 15)))

(define *fx-cmd-keys*
  '((a . A) (u . U) (d . D) (f . F) (p . P) (m . M) (e . E) (k . K) (q . Q) (r . R) (t . T) (b . B) (j . J)))

(define (advance-after-edit!)
  (let ((nr ((active-pattern) 'num-rows)))
    (setq *cur-row* (modulo (+ *cur-row* *edit-step*) nr)
          *hex-nibble-hi* #t)
    (ensure-row-visible! *cur-row*)))

(define (handle-tracker-key! ksym)
  (let* ((pat (active-pattern))
         (nr  (pat 'num-rows))
         (nt  (min 8 (*song* 'num-tracks))))
    (cond
      ;; Transport Spacebar
      ((eq? ksym 'space)
       (if (*player* 'playing?)
           (*player* 'stop!)
           (*player* 'play-song! *cur-order* *cur-row*)))
      ;; Cursor Navigation
      ((eq? ksym 'up)
       (setq *cur-row* (modulo (- *cur-row* 1) nr) *hex-nibble-hi* #t)
       (ensure-row-visible! *cur-row*))
      ((eq? ksym 'down)
       (setq *cur-row* (modulo (+ *cur-row* 1) nr) *hex-nibble-hi* #t)
       (ensure-row-visible! *cur-row*))
      ((eq? ksym 'left)
       (setq *hex-nibble-hi* #t)
       (if (> *cur-subcol* 0)
           (setq *cur-subcol* (- *cur-subcol* 1))
           (setq *cur-trk* (modulo (- *cur-trk* 1) nt) *cur-subcol* 4)))
      ((eq? ksym 'right)
       (setq *hex-nibble-hi* #t)
       (if (< *cur-subcol* 4)
           (setq *cur-subcol* (+ *cur-subcol* 1))
           (setq *cur-trk* (modulo (+ *cur-trk* 1) nt) *cur-subcol* 0)))
      ((eq? ksym 'tab)
       (setq *cur-trk* (modulo (+ *cur-trk* 1) nt) *cur-subcol* 0 *hex-nibble-hi* #t))
      ;; Octave shift [ / ]
      ((string=? (symbol->string ksym) "[")
       (setq *cur-oct* (max 1 (- *cur-oct* 1)))
       (try (sp-oct 'set-value! *cur-oct*) (catch _ #f)))
      ((string=? (symbol->string ksym) "]")
       (setq *cur-oct* (min 7 (+ *cur-oct* 1)))
       (try (sp-oct 'set-value! *cur-oct*) (catch _ #f)))
      ;; Clear cell (Backspace / minus)
      ((or (eq? ksym 'backspace) (string=? (symbol->string ksym) "-"))
       (when *edit-mode?*
         (cond
           ((= *cur-subcol* 0) (pat 'clear-cell! *cur-row* *cur-trk*))
           ((= *cur-subcol* 1) (pat 'set-inst! *cur-row* *cur-trk* #f))
           ((= *cur-subcol* 2) (pat 'set-vol!  *cur-row* *cur-trk* #f))
           (else               (pat 'set-fx!   *cur-row* *cur-trk* #f #f)))
         (advance-after-edit!)))
      ;; Note Off (`=` or `` ` ``)
      ((and (= *cur-subcol* 0) (or (string=? (symbol->string ksym) "=")
                                   (string=? (symbol->string ksym) "`")))
       (when *edit-mode?*
         (pat 'set-off! *cur-row* *cur-trk*)
         (advance-after-edit!)))
      ;; Note Cut (`\\` or `^`)
      ((and (= *cur-subcol* 0) (or (string=? (symbol->string ksym) "\\")
                                   (string=? (symbol->string ksym) "^")))
       (when *edit-mode?*
         (pat 'set-cut! *cur-row* *cur-trk*)
         (advance-after-edit!)))
      ;; Sub-column 0: 2-Octave QWERTY Piano Note Entry + Live Audition!
      ((and (= *cur-subcol* 0) (assq ksym *qwerty-piano*))
       (let* ((semi (cdr (assq ksym *qwerty-piano*)))
              (midi (tracker-clamp (+ (* (+ *cur-oct* 1) 12) semi) 0 127))
              (inst (*song* 'instrument *cur-inst*))
              (vel  (if inst (inst 'default-vel) 100)))
         (when *audition-note*
           (*player* 'audition-off! (car *audition-note*) (cdr *audition-note*)))
         (*player* 'audition-note! midi *cur-inst* vel)
         (setq *audition-note* (cons midi *cur-inst*))
         (when *edit-mode?*
           (pat 'set-note! *cur-row* *cur-trk* midi *cur-inst* vel)
           (advance-after-edit!))))
      ;; Sub-column 1/2/4: Hex Digit Entry (Instrument / Velocity / FX Value)
      ((and *edit-mode?* (or (= *cur-subcol* 1) (= *cur-subcol* 2) (= *cur-subcol* 4)) (assq ksym *hex-keys*))
       (let* ((d    (cdr (assq ksym *hex-keys*)))
              (cell (pat 'cell *cur-row* *cur-trk*))
              (curv (cond ((= *cur-subcol* 1) (or (vector-ref cell 1) 0))
                          ((= *cur-subcol* 2) (or (vector-ref cell 2) 0))
                          (else               (or (vector-ref cell 4) 0))))
              (nv   (if *hex-nibble-hi*
                        (+ (* d 16) (modulo curv 16))
                        (+ (* (quotient curv 16) 16) d))))
         (cond
           ((= *cur-subcol* 1) (pat 'set-inst! *cur-row* *cur-trk* (tracker-clamp nv 0 (- (*song* 'num-instruments) 1))))
           ((= *cur-subcol* 2) (pat 'set-vol!  *cur-row* *cur-trk* (tracker-clamp nv 0 127)))
           (else               (pat 'set-fx!   *cur-row* *cur-trk* (or (vector-ref cell 3) 'F) (tracker-clamp nv 0 255))))
         (if *hex-nibble-hi*
             (setq *hex-nibble-hi* #f)
             (advance-after-edit!))))
      ;; Sub-column 3: FX Command Letter
      ((and *edit-mode?* (= *cur-subcol* 3) (assq ksym *fx-cmd-keys*))
       (let* ((fxs  (cdr (assq ksym *fx-cmd-keys*)))
              (cell (pat 'cell *cur-row* *cur-trk*)))
         (pat 'set-fx! *cur-row* *cur-trk* fxs (or (vector-ref cell 4) 0))
         (setq *cur-subcol* 4 *hex-nibble-hi* #t))))))

;; ==================== Qt 6 Application Window & Controls ====================

(define app  (Application))
(define win  (Window "LiTorch MIDI Tracker — Pattern Sequencer, Synth & Live MIDI" 1460 890))
(define root (VBox))
(root 'set-spacing! 4)
(root 'set-margins! 6)
(win 'set-layout! root)

;; Top Bar 1: Transport, Timing, Demo & File I/O
(define bar1 (HBox))
(define btn-play (Button "▶ Play Song"))
(define btn-loop (Button "↻ Loop Pat"))
(define btn-stop (Button "■ Stop"))
(define btn-rec  (Button "● Edit: ON"))
(define btn-aud  (Button "Audio: ON"))

(define lbl-bpm  (Label "BPM:"))
(define sp-bpm   (SpinBox 40 280 (*song* 'bpm)))
(sp-bpm 'set-decimals! 0) (sp-bpm 'set-step! 1)

(define lbl-lpb  (Label "LPB:"))
(define cb-lpb   (ComboBox "2" "4" "8"))
(cb-lpb 'set-current-index! 1)

(define lbl-swg  (Label "Swing:"))
(define cb-swg   (ComboBox "0%" "12%" "25%" "35%"))

(define lbl-stp  (Label "Step:"))
(define sp-step  (SpinBox 0 8 *edit-step*))
(sp-step 'set-decimals! 0) (sp-step 'set-step! 1)

(define lbl-oct  (Label "Oct:"))
(define sp-oct   (SpinBox 1 7 *cur-oct*))
(sp-oct 'set-decimals! 0) (sp-oct 'set-step! 1)

(define cb-demo  (ComboBox "Electro Groove" "Hardbop Quartet" "Chiptune Arp" "Blank Song"))
(cb-demo 'set-current-index! (tracker-clamp *init-demo* 0 3))

(define btn-save (Button "Save .lttrk"))
(define btn-load (Button "Load .lttrk"))
(define btn-exp  (Button "Export .mid"))
(define btn-imp  (Button "Import .mid"))

(for-each (lambda (w) (bar1 'add w))
          (list btn-play btn-loop btn-stop btn-rec btn-aud
                lbl-bpm sp-bpm lbl-lpb cb-lpb lbl-swg cb-swg
                lbl-stp sp-step lbl-oct sp-oct cb-demo
                btn-save btn-load btn-exp btn-imp))
(root 'add bar1)

;; Top Bar 2: MIDI Routing (Out + In + Clock) & Status
(define bar2 (HBox))
(define lbl-mo  (Label "MIDI Out:"))
(define cb-mo   (ComboBox "Virtual Port" "All External Out"))
(setq *midi-out-ports* (list-midi-ports-by-dir 'out))
(for-each (lambda (p) (cb-mo 'add-item! (format "~a:~a ~a" (car p) (cadr p) (caddr p)))) *midi-out-ports*)

(define lbl-mi  (Label "MIDI In:"))
(define cb-mi   (ComboBox "Virtual Port" "All External In"))
(setq *midi-in-ports* (list-midi-ports-by-dir 'in))
(for-each (lambda (p) (cb-mi 'add-item! (format "~a:~a ~a" (car p) (cadr p) (caddr p)))) *midi-in-ports*)

(define btn-scan (Button "Scan MIDI"))
(define btn-clk  (Button "Clock: OFF"))
(define lbl-stat (Label "Ready | Click grid + type Z..M / Q..I for notes, Space=Play/Stop"))

(bar2 'add lbl-mo)
(bar2 'add cb-mo)
(bar2 'add lbl-mi)
(bar2 'add cb-mi)
(bar2 'add btn-scan)
(bar2 'add btn-clk)
(bar2 'add lbl-stat 1)
(root 'add bar2)

;; Main Tracker Canvas
(define panel (Canvas *W* *H*))
(panel 'set-keep-aspect! #t)
(root 'add panel 1)

(define (sync-song-ui!)
  (sp-bpm 'set-value! (*song* 'bpm))
  (cb-lpb 'set-current-index! (cond ((= (*song* 'lpb) 2) 0) ((= (*song* 'lpb) 8) 2) (else 1)))
  (let ((sw (*song* 'swing)))
    (cb-swg 'set-current-index! (cond ((>= sw 0.30) 3) ((>= sw 0.20) 2) ((>= sw 0.08) 1) (else 0))))
  (setq *cur-order* 0 *cur-pat* (car (*song* 'order)) *cur-row* 0 *scroll-row* 0)
  (*synth* 'sync-instruments! *song*)
  (*player* 'set-song! *song*)
  (redraw-panel! panel))

;; ==================== Qt 6 Control Callbacks ====================

(btn-play 'on-click (lambda () (*player* 'play-song! *cur-order* *cur-row*) (lbl-stat 'set-text! "Playing Song") (panel 'set-focus!)))
(btn-loop 'on-click (lambda () (*player* 'play-pattern! *cur-pat* *cur-row*) (lbl-stat 'set-text! (format "Looping Pattern ~a" (tracker-hex2 *cur-pat*))) (panel 'set-focus!)))
(btn-stop 'on-click (lambda () (*player* 'stop!) (lbl-stat 'set-text! "Stopped") (panel 'set-focus!)))
(btn-rec  'on-click (lambda ()
                      (setq *edit-mode?* (not *edit-mode?*))
                      (btn-rec 'set-text! (if *edit-mode?* "● Edit: ON" "○ Edit: OFF"))
                      (redraw-panel! panel) (panel 'set-focus!)))
(btn-aud  'on-click (lambda ()
                      (setq *audio-on?* (not *audio-on?*))
                      (btn-aud 'set-text! (if *audio-on?* "Audio: ON" "Audio: MUTE"))
                      (panel 'set-focus!)))

(sp-bpm  'on-change (lambda (v) (*song* 'set-bpm! v) (redraw-panel! panel)))
(cb-lpb  'on-change (lambda (i _t) (*song* 'set-lpb! (list-ref '(2 4 8) i)) (redraw-panel! panel)))
(cb-swg  'on-change (lambda (i _t) (*song* 'set-swing! (list-ref '(0.0 0.12 0.25 0.35) i)) (redraw-panel! panel)))
(sp-step 'on-change (lambda (v) (setq *edit-step* (inexact->exact (round v))) (redraw-panel! panel)))
(sp-oct  'on-change (lambda (v) (setq *cur-oct* (inexact->exact (round v))) (redraw-panel! panel)))

(cb-demo 'on-change
  (lambda (idx _t)
    (setq *song* (make-demo-by-idx idx))
    (sync-song-ui!)
    (lbl-stat 'set-text! (format "Loaded demo: ~a" (*song* 'title)))
    (panel 'set-focus!)))

(btn-save 'on-click
  (lambda ()
    (let ((p (win 'save-file-dialog "Save Tracker Project" "" "LiTorch Tracker (*.lttrk)")))
      (when (and (string? p) (> (string-length p) 0))
        (*song* 'save-project! p)
        (lbl-stat 'set-text! (format "Saved project -> ~a" p))))))

(btn-load 'on-click
  (lambda ()
    (let ((p (win 'open-file-dialog "Load Tracker Project" "" "LiTorch Tracker (*.lttrk)")))
      (when (and (string? p) (> (string-length p) 0))
        (setq *song* (tracker-load-project p))
        (sync-song-ui!)
        (lbl-stat 'set-text! (format "Loaded project <- ~a" p))))))

(btn-exp 'on-click
  (lambda ()
    (let ((p (win 'save-file-dialog "Export Standard MIDI File" "" "Standard MIDI (*.mid)")))
      (when (and (string? p) (> (string-length p) 0))
        (let ((nb (*song* 'export-midi! p)))
          (lbl-stat 'set-text! (format "Exported MIDI (~a bytes) -> ~a" nb p)))))))

(btn-imp 'on-click
  (lambda ()
    (let ((p (win 'open-file-dialog "Import Standard MIDI File" "" "Standard MIDI (*.mid)")))
      (when (and (string? p) (> (string-length p) 0))
        (setq *song* (tracker-import-midi p))
        (sync-song-ui!)
        (lbl-stat 'set-text! (format "Imported MIDI <- ~a (~a pats)" p (*song* 'num-patterns)))))))

(cb-mo 'on-change
  (lambda (idx _t)
    (midi-disconnect-outputs!)
    (cond
      ((= idx 0) (lbl-stat 'set-text! "MIDI Out: Virtual port LiTorch-Tracker:MIDI Out"))
      ((= idx 1)
       (let ((c 0))
         (for-each (lambda (p) (when (midi-connect-output! (car p) (cadr p)) (setq c (+ c 1))))
                   (list-midi-ports-by-dir 'out))
         (lbl-stat 'set-text! (format "MIDI Out: Connected ~a external destination(s)" c))))
      (else
       (let ((pi (- idx 2)))
         (when (and (>= pi 0) (< pi (length *midi-out-ports*)))
           (let ((p (list-ref *midi-out-ports* pi)))
             (midi-connect-output! (car p) (cadr p))
             (lbl-stat 'set-text! (format "MIDI Out -> ~a:~a (~a)" (car p) (cadr p) (caddr p))))))))))

(cb-mi 'on-change
  (lambda (idx _t)
    (midi-disconnect-inputs!)
    (cond
      ((= idx 0) (lbl-stat 'set-text! "MIDI In: Virtual port LiTorch-Tracker:MIDI In"))
      ((= idx 1)
       (let ((c 0))
         (for-each (lambda (p) (when (midi-connect-input! (car p) (cadr p)) (setq c (+ c 1))))
                   (list-midi-ports-by-dir 'in))
         (lbl-stat 'set-text! (format "MIDI In: Connected ~a external source(s)" c))))
      (else
       (let ((pi (- idx 2)))
         (when (and (>= pi 0) (< pi (length *midi-in-ports*)))
           (let ((p (list-ref *midi-in-ports* pi)))
             (midi-connect-input! (car p) (cadr p))
             (lbl-stat 'set-text! (format "MIDI In <- ~a:~a (~a)" (car p) (cadr p) (caddr p))))))))))

(btn-scan 'on-click
  (lambda ()
    (let ((co 0) (ci 0))
      (midi-disconnect-outputs!)
      (midi-disconnect-inputs!)
      (for-each (lambda (p)
                  (when (not (string=? (caddr p) "Midi Through"))
                    (when (midi-connect-output! (car p) (cadr p)) (setq co (+ co 1)))))
                (list-midi-ports-by-dir 'out))
      (for-each (lambda (p)
                  (when (not (string=? (caddr p) "Midi Through"))
                    (when (midi-connect-input! (car p) (cadr p)) (setq ci (+ ci 1)))))
                (list-midi-ports-by-dir 'in))
      (lbl-stat 'set-text! (format "MIDI Scan: Connected ~a Out, ~a In hardware/app port(s)" co ci)))))

(btn-clk 'on-click
  (lambda ()
    (let ((on? (not (field *player* 'send-clock?))))
      (*player* 'set-send-clock! on?)
      (btn-clk 'set-text! (if on? "Clock: ON" "Clock: OFF")))))

;; ==================== Canvas Mouse, Wheel & Keyboard Handlers ====================

(define (hit-btn-list bs x y)
  (let loop ((xs bs))
    (if (null? xs) #f
        (let* ((b (car xs)) (bx (list-ref b 2)) (by (list-ref b 3)) (bw (list-ref b 4)) (bh (list-ref b 5)))
          (if (and (>= x bx) (<= x (+ bx bw)) (>= y by) (<= y (+ by bh)))
              (list-ref b 0)
              (loop (cdr xs)))))))

(panel 'on-mouse-press
  (lambda (x y _btn)
    (panel 'set-focus!)
    (let ((ob (hit-btn-list *ord-btns* x y))
          (tb (hit-btn-list *pat-tool-btns* x y)))
      (cond
        ;; 1. Order list action buttons
        (ob
         (case ob
           ((new)
            (let ((np (*song* 'add-pattern!)))
              (*song* 'order-insert! (+ *cur-order* 1) np)
              (setq *cur-order* (+ *cur-order* 1) *cur-pat* np *cur-row* 0 *scroll-row* 0)))
           ((dup)
            (let ((np (*song* 'duplicate-pattern! *cur-pat*)))
              (*song* 'order-insert! (+ *cur-order* 1) np)
              (setq *cur-order* (+ *cur-order* 1) *cur-pat* np)))
           ((ins)
            (*song* 'order-insert! (+ *cur-order* 1) *cur-pat*)
            (setq *cur-order* (+ *cur-order* 1)))
           ((del)
            (*song* 'order-remove! *cur-order*)
            (setq *cur-order* (tracker-clamp *cur-order* 0 (- (*song* 'order-length) 1))
                  *cur-pat*   (list-ref (*song* 'order) *cur-order*)))
           ((p-)
            (let ((np (max 0 (- *cur-pat* 1))))
              (*song* 'order-set! *cur-order* np)
              (setq *cur-pat* np)))
           ((p+)
            (let ((np (min (- (*song* 'num-patterns) 1) (+ *cur-pat* 1))))
              (*song* 'order-set! *cur-order* np)
              (setq *cur-pat* np)))
           ((up)
            (*song* 'order-move! *cur-order* -1)
            (setq *cur-order* (max 0 (- *cur-order* 1))))))

        ;; 2. Click inside Order List rows
        ((and (>= x (+ *ORD-X* 8)) (<= x (+ *ORD-X* *ORD-W* -8))
              (>= y (+ *ORD-Y* 28)) (< y (+ *ORD-Y* 270)))
         (let ((oi (inexact->exact (floor (/ (- y (+ *ORD-Y* 28)) 24.0)))))
           (when (and (>= oi 0) (< oi (*song* 'order-length)))
             (setq *cur-order* oi
                   *cur-pat*   (list-ref (*song* 'order) oi)
                   *cur-row*   0 *scroll-row* 0))))

        ;; 3. Click inside Instrument Bank -> select + audition!
        ((and (>= x (+ *INS-X* 8)) (<= x (+ *INS-X* *INS-W* -8))
              (>= y (+ *INS-Y* 28)) (< y (+ *INS-Y* *INS-H* -8)))
         (let ((ii (inexact->exact (floor (/ (- y (+ *INS-Y* 28)) 30.0)))))
           (when (and (>= ii 0) (< ii (*song* 'num-instruments)))
             (setq *cur-inst* ii)
             (let ((in (*song* 'instrument ii)))
               (*player* 'audition-note! (if (= (in 'midi-channel) 9) 36 (+ (* (+ *cur-oct* 1) 12))) ii)
               (lbl-stat 'set-text! (format "Selected Instrument ~a: ~a (Ch ~a)"
                                            (tracker-hex2 ii) (in 'name) (+ (in 'midi-channel) 1)))))))

        ;; 4. Pattern Quick-Edit Toolbar Buttons
        (tb
         (let ((pat (active-pattern)))
           (case tb
             ((oct-)   (pat 'transpose-track! *cur-trk* -12) (lbl-stat 'set-text! (format "Transposed Track ~a down 1 octave" (+ *cur-trk* 1))))
             ((oct+)   (pat 'transpose-track! *cur-trk*  12) (lbl-stat 'set-text! (format "Transposed Track ~a up 1 octave" (+ *cur-trk* 1))))
             ((euclid) (pat 'euclid-fill! *cur-trk* 5 16 (+ (* (+ *cur-oct* 1) 12)) *cur-inst* 104 0)
                       (lbl-stat 'set-text! (format "Generated Euclidean (5/16) rhythm on Track ~a" (+ *cur-trk* 1))))
             ((interp) (pat 'interpolate-fx! *cur-trk* 0 (- (pat 'num-rows) 1) 'F 28 124)
                       (lbl-stat 'set-text! (format "Interpolated Filter Cutoff F1C..F7C on Track ~a" (+ *cur-trk* 1))))
             ((human)  (pat 'humanize-vel! *cur-trk* 12)
                       (lbl-stat 'set-text! (format "Humanized velocities on Track ~a" (+ *cur-trk* 1))))
             ((clrtrk) (pat 'clear-track! *cur-trk*)
                       (lbl-stat 'set-text! (format "Cleared Track ~a" (+ *cur-trk* 1))))
             ((clrpat) (pat 'clear-all!)
                       (lbl-stat 'set-text! (format "Cleared Pattern ~a" (tracker-hex2 *cur-pat*))))
             ((follow) (setq *follow?* (not *follow?*))))))

        ;; 5. Click inside Track Headers (Mute [M] / Solo [S] / Select track)
        ((and (>= x (+ *GRD-X* *GUT-W*)) (< x (+ *GRD-X* *GUT-W* (* 8 *TRK-W*)))
              (>= y *GRD-Y*) (< y (+ *GRD-Y* *HDR-H*)))
         (let* ((ti (inexact->exact (floor (/ (- x (+ *GRD-X* *GUT-W*)) *TRK-W*))))
                (lx (- x (+ *GRD-X* *GUT-W* (* ti *TRK-W*))))
                (ly (- y *GRD-Y*)))
           (when (and (>= ti 0) (< ti (*song* 'num-tracks)))
             (cond
               ((and (>= lx 7) (<= lx 25) (>= ly 24) (<= ly 41))
                (*song* 'toggle-mute! ti))
               ((and (>= lx 29) (<= lx 47) (>= ly 24) (<= ly 41))
                (*song* 'toggle-solo! ti))
               (else
                (setq *cur-trk* ti *cur-subcol* 0))))))

        ;; 6. Click inside Pattern Editor Grid -> position cursor on exact (row, track, subcol)!
        ((and (>= x (+ *GRD-X* *GUT-W*)) (< x (+ *GRD-X* *GUT-W* (* 8 *TRK-W*)))
              (>= y (+ *GRD-Y* *HDR-H* 2)) (< y (+ *GRD-Y* *GRD-H*)))
         (let* ((ti  (inexact->exact (floor (/ (- x (+ *GRD-X* *GUT-W*)) *TRK-W*))))
                (lx  (- x (+ *GRD-X* *GUT-W* (* ti *TRK-W*))))
                (vi  (inexact->exact (floor (/ (- y (+ *GRD-Y* *HDR-H* 2)) *ROW-H*))))
                (row (+ *scroll-row* vi))
                (sc  (cond ((< lx 42) 0) ((< lx 67) 1) ((< lx 93) 2) ((< lx 107) 3) (else 4))))
           (when (and (>= ti 0) (< ti (*song* 'num-tracks))
                      (>= row 0) (< row ((active-pattern) 'num-rows)))
             (setq *cur-trk* ti *cur-row* row *cur-subcol* sc *hex-nibble-hi* #t))))))
    (redraw-panel! panel)))

(panel 'on-wheel
  (lambda (_x _y dy _dx)
    (let* ((nr    ((active-pattern) 'num-rows))
           (max-s (max 0 (- nr *VIS-ROWS*)))
           (step  (if (> dy 0) -3 3)))
      (setq *scroll-row* (tracker-clamp (+ *scroll-row* step) 0 max-s))
      (redraw-panel! panel))))

(panel 'on-key-press
  (lambda (ksym)
    (handle-tracker-key! ksym)
    (redraw-panel! panel)))

(panel 'on-key-release
  (lambda (_ksym)
    (when *audition-note*
      (*player* 'audition-off! (car *audition-note*) (cdr *audition-note*))
      (setq *audition-note* #f))))

(midi-auto-connect-startup!)
(redraw-panel! panel)

;; ==================== Smoke Test vs Interactive Run ====================

(if *smoke?*
    (begin
      (println "=== LiTorch MIDI Tracker GUI Smoke Test ===")
      ;; 1. Verify keyboard note entry & cursor advance
      (handle-tracker-key! 'q) ;; Enters C-5 on row 0 track 0
      (assert-equal *cur-row* 1 "QWERTY note entry advanced cursor row")
      (handle-tracker-key! 'up)
      ;; 2. Verify playback & audio rendering across demo song
      (*player* 'play-song! 0 0)
      (for* (k 0 24) (*player* 'step-tick!))
      (tracker-tick!)
      (tracker-tick!)
      (println (format "  Playback row=~a | VU L=~a R=~a"
                       (*player* 'row)
                       (/ (round (* *vu-l* 100.0)) 100.0)
                       (/ (round (* *vu-r* 100.0)) 100.0)))
      (assert (> *vu-l* 0.05) "Built-in TrackerSynth produced audible stereo output")
      ;; 3. Verify live MIDI In loopback -> step-record directly into pattern!
      (when (and *has-music* *midi-in*)
        (*player* 'stop!)
        (setq *cur-row* 2 *cur-trk* 2 *cur-subcol* 0)
        (let ((mout (MidiOut "TestTrackerSender" "Out")))
          (mout 'connect-to! *midi-in* 0)
          (mout 'note-on! 0 'E4 110)
          (let ((ev0 (*midi-in* 'read 300)))
            (when (pair? ev0) (handle-live-midi-in! ev0)))
          (assert-equal (tracker-cell-note ((active-pattern) 'cell 2 2)) 64
                        "MIDI In step-recorded E4 (64) into pattern row 2 track 2")
          (println (format "  MIDI In Step-Record OK | Recorded E-4 at R02 T3 | Cursor -> R~a"
                           (tracker-hex2 *cur-row*)))
          (mout 'note-off! 0 'E4 0)
          (mout 'close!)))
      ;; 4. Resume playback briefly for a lively oscilloscope & active playhead screenshot!
      (*player* 'play-song! 0 4)
      (for* (k 0 12) (*player* 'step-tick!))
      (tracker-tick!)
      (redraw-panel! panel)
      (panel 'save! *shot-path*)
      (println (format "  Saved MIDI Tracker screenshot -> ~a" *shot-path*))
      (*player* 'stop!)
      (when *audio-out* (*audio-out* 'close!))
      (println "=== MIDI TRACKER GUI SMOKE TEST PASSED ==="))
    (begin
      (define ui-timer (Timer))
      (define frame-cnt 0)
      (ui-timer 'on-timeout
        (lambda ()
          (tracker-tick!)
          (setq frame-cnt (+ frame-cnt 1))
          (when (= (modulo frame-cnt 2) 0)
            (redraw-panel! panel))))
      (ui-timer 'start! 12)
      (win 'show)
      (panel 'set-focus!)
      (println "LiTorch MIDI Tracker running! (Press Space to Play/Stop, Z..M / Q..I to enter notes)")
      (app 'run)
      (ui-timer 'stop!)
      (*player* 'stop!)
      (when *audio-out* (*audio-out* 'close!))))
