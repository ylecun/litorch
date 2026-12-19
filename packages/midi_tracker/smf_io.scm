;; packages/midi_tracker/smf_io.scm — Standard MIDI File (SMF Type 0/1) Binary Encoder & Decoder
;;
;; Uses a minimal compiled C++17 byte-I/O helper (`%tracker-write-bytes!`, `%tracker-read-bytes`)
;; so pure-Scheme SMF encoding & decoding handles arbitrary binary `.mid` files cleanly with zero
;; external dependencies.

(define-native-module
  ((%tracker-write-bytes! (bytes tensor) (path string) -> bool)
   (c-inline "[&]() -> bool {
      auto t = v_bytes.detach().to(torch::kCPU, torch::kUInt8).contiguous();
      std::FILE* f = std::fopen(v_path.c_str(), \"wb\");
      if (!f) throw litorch::LispError(\"smf-write-file!: cannot open '\" + v_path + \"' for writing\");
      const uint8_t* ptr = t.data_ptr<uint8_t>();
      size_t n = static_cast<size_t>(t.numel());
      size_t w = (n > 0) ? std::fwrite(ptr, 1, n, f) : 0;
      std::fclose(f);
      return w == n;
   }()"))

  ((%tracker-read-bytes (path string) -> tensor)
   (c-inline "[&]() -> torch::Tensor {
      std::FILE* f = std::fopen(v_path.c_str(), \"rb\");
      if (!f) throw litorch::LispError(\"smf-read-file: cannot open '\" + v_path + \"' for reading\");
      std::fseek(f, 0, SEEK_END);
      long sz = std::ftell(f);
      std::fseek(f, 0, SEEK_SET);
      if (sz < 0) { std::fclose(f); throw litorch::LispError(\"smf-read-file: invalid file size\"); }
      auto out = torch::empty({static_cast<int64_t>(sz)}, torch::kInt64);
      std::vector<uint8_t> buf(static_cast<size_t>(sz));
      if (sz > 0) {
        size_t r = std::fread(buf.data(), 1, static_cast<size_t>(sz), f);
        (void)r;
      }
      std::fclose(f);
      int64_t* dst = out.data_ptr<int64_t>();
      for (long i = 0; i < sz; ++i) dst[i] = static_cast<int64_t>(buf[static_cast<size_t>(i)]);
      return out;
   }()"))

  ((%tracker-str->bytes (s string) -> tensor)
   (c-inline "[&]() -> torch::Tensor {
      int64_t n = static_cast<int64_t>(v_s.size());
      auto out = torch::empty({n}, torch::kInt64);
      int64_t* dst = out.data_ptr<int64_t>();
      for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<int64_t>(static_cast<uint8_t>(v_s[static_cast<size_t>(i)]));
      return out;
   }()")))

;; ==================== Binary Byte Encoding Helpers ====================

(define (%smf-u16be v)
  (list (modulo (quotient v 256) 256) (modulo v 256)))

(define (%smf-u32be v)
  (list (modulo (quotient v 16777216) 256)
        (modulo (quotient v 65536) 256)
        (modulo (quotient v 256) 256)
        (modulo v 256)))

(define (%smf-str-bytes s)
  (if (= (string-length s) 0) '() ((%tracker-str->bytes s) '->list)))

(define (%smf-merge a b less?)
  (cond ((null? a) b)
        ((null? b) a)
        ((less? (car b) (car a)) (cons (car b) (%smf-merge a (cdr b) less?)))
        (else (cons (car a) (%smf-merge (cdr a) b less?)))))

(define (%smf-sort xs less?)
  (if (or (null? xs) (null? (cdr xs)))
      xs
      (let loop ((slow xs) (fast xs) (left '()))
        (if (or (null? fast) (null? (cdr fast)))
            (%smf-merge (%smf-sort (reverse left) less?) (%smf-sort slow less?) less?)
            (loop (cdr slow) (cddr fast) (cons (car slow) left))))))

(define (%smf-vlq val)
  "Encode non-negative integer `val` as a MIDI Variable-Length Quantity byte list."
  (let ((v (max 0 (inexact->exact (round val)))))
    (if (< v 128)
        (list v)
        (let loop ((x (quotient v 128)) (acc (list (modulo v 128))))
          (if (= x 0)
              acc
              (loop (quotient x 128)
                    (cons (+ 128 (modulo x 128)) acc)))))))

(define (%smf-chunk tag-str payload-bytes)
  (append (%smf-str-bytes tag-str)
          (%smf-u32be (length payload-bytes))
          payload-bytes))

(define (%smf-encode-track-events evs)
  "Encode sorted list of `(abs-tick byte-list)` into an MTrk chunk byte list."
  ;; Sort by abs-tick (stable insertion/merge sort)
  (let* ((sorted (%smf-sort evs (lambda (a b) (< (car a) (car b)))))
         (body
           (let loop ((xs sorted) (prev-t 0) (acc '()))
             (if (null? xs)
                 ;; Append End-of-Track meta event (FF 2F 00)
                 (append (reverse acc) (list 0 255 47 0))
                 (let* ((ev (car xs))
                        (t  (max prev-t (car ev)))
                        (dt (- t prev-t))
                        (chunk (append (%smf-vlq dt) (cadr ev))))
                   (loop (cdr xs) t (append (reverse chunk) acc)))))))
    (%smf-chunk "MTrk" body)))

;; ==================== SMF Format 1 Song Exporter ====================

(define (smf-export-song! song path . rest)
  "Export a `TrackerSong` to a Standard MIDI File (`.mid`, SMF Format 1) at `path`.
Optional `[ppqn=480]`. Renders the full song order list with tempo, track names,
program changes, note durations, velocities, CC effects, pitch bends, and arpeggios."
  (let* ((ppqn       (if (null? rest) 480 (car rest)))
         (bpm        (song 'bpm))
         (lpb        (song 'lpb))
         (tpb        (song 'tpb))
         (ntracks    (song 'num-tracks))
         (order      (song 'order))
         (ticks-row  (max 1 (inexact->exact (round (/ (exact->inexact ppqn) lpb)))))
         (ticks-sub  (max 1 (inexact->exact (round (/ (exact->inexact ticks-row) tpb)))))
         (us-per-qn  (inexact->exact (round (/ 60000000.0 (max 20.0 bpm)))))
         ;; Conductor Track 0: Song Title + Tempo + Time Signature 4/4
         (title-b    (%smf-str-bytes (song 'title)))
         (cond-evs   (list
                       (list 0 (append (list 255 3 (length title-b)) title-b))
                       (list 0 (list 255 88 4 4 2 24 8))
                       (list 0 (list 255 81 3
                                     (modulo (quotient us-per-qn 65536) 256)
                                     (modulo (quotient us-per-qn 256) 256)
                                     (modulo us-per-qn 256)))))
         ;; Per-track event accumulators (vector of lists)
         (trk-evs    (make-vector ntracks '()))
         ;; Active sounding note per track: #f or (cons midi-note channel)
         (active     (make-vector ntracks #f))
         (sent-prog? (make-vector ntracks #f))
         (add-ev!    (lambda (ti tick bytes)
                       (vector-set! trk-evs ti (cons (list tick bytes) (vector-ref trk-evs ti)))))
         (note-off!  (lambda (ti tick)
                       (let ((a (vector-ref active ti)))
                         (when a
                           (add-ev! ti tick (list (+ 128 (cdr a)) (car a) 0))
                           (vector-set! active ti #f))))))
    ;; Track names + initial Program Change
    (for* (ti 0 ntracks)
      (let* ((tname (song 'track-name ti))
             (tb    (%smf-str-bytes tname)))
        (add-ev! ti 0 (append (list 255 3 (length tb)) tb))))

    ;; Walk through song order & pattern rows
    (let ((cur-tick 0)
          (ord-len  (length order)))
      (let oloop ((oi 0))
        (when (< oi ord-len)
          (let* ((pat-idx (list-ref order oi))
                 (pat     (song 'pattern pat-idx))
                 (nrows   (pat 'num-rows))
                 (broke?  #f))
            (let rloop ((row 0))
              (when (and (< row nrows) (not broke?))
                (let* ((swing-off (if (= (modulo row 2) 1)
                                      (inexact->exact (round (* (song 'swing) ticks-row)))
                                      0))
                       (row-tick (+ cur-tick swing-off)))
                  (for* (ti 0 ntracks)
                    (when (song 'track-audible? ti)
                      (let* ((cell   (pat 'cell row ti))
                             (note   (vector-ref cell 0))
                             (inst-i (vector-ref cell 1))
                             (vol    (vector-ref cell 2))
                             (fx     (vector-ref cell 3))
                             (fxv    (or (vector-ref cell 4) 0))
                             (inst   (and inst-i (song 'instrument inst-i)))
                             (ch     (if inst (inst 'midi-channel) (song 'track-channel ti)))
                             (vel    (or vol (if inst (inst 'default-vel) 100)))
                             (trans  (if inst (inst 'transpose) 0))
                             (delay-t (if (eq? fx 'Q) (* (min (- tpb 1) fxv) ticks-sub) 0))
                             (ev-tick (+ row-tick delay-t)))
                        ;; Send Program Change if instrument has one and changed
                        (when (and inst (inst 'program) (not (equal? (vector-ref sent-prog? ti) (cons ch (inst 'program)))))
                          (add-ev! ti row-tick (list (+ 192 ch) (modulo (inst 'program) 128)))
                          (vector-set! sent-prog? ti (cons ch (inst 'program))))
                        ;; Handle note events
                        (cond
                          ((or (eq? note 'off) (eq? note 'cut))
                           (note-off! ti ev-tick))
                          ((integer? note)
                           (let ((mn (max 0 (min 127 (+ note trans)))))
                             (note-off! ti ev-tick)
                             (add-ev! ti ev-tick (list (+ 144 ch) mn (max 1 (min 127 vel))))
                             (vector-set! active ti (cons mn ch)))))
                        ;; Handle MIDI FX commands
                        (cond
                          ((eq? fx 'K) ;; Note Cut after fxv sub-ticks
                           (let ((ct (+ row-tick (* (max 1 (min (- tpb 1) fxv)) ticks-sub))))
                             (note-off! ti ct)))
                          ((eq? fx 'P) ;; Pan CC#10
                           (add-ev! ti row-tick (list (+ 176 ch) 10 (min 127 fxv))))
                          ((eq? fx 'M) ;; Mod Wheel CC#1
                           (add-ev! ti row-tick (list (+ 176 ch) 1 (min 127 fxv))))
                          ((eq? fx 'F) ;; Filter Cutoff CC#74
                           (add-ev! ti row-tick (list (+ 176 ch) 74 (min 127 fxv))))
                          ((eq? fx 'E) ;; Expression CC#11
                           (add-ev! ti row-tick (list (+ 176 ch) 11 (min 127 fxv))))
                          ((eq? fx 'U) ;; Pitch Bend Up
                           (let* ((pb (min 16383 (+ 8192 (* fxv 64))))
                                  (lsb (modulo pb 128))
                                  (msb (quotient pb 128)))
                             (add-ev! ti row-tick (list (+ 224 ch) lsb msb))))
                          ((eq? fx 'D) ;; Pitch Bend Down
                           (let* ((pb (max 0 (- 8192 (* fxv 64))))
                                  (lsb (modulo pb 128))
                                  (msb (quotient pb 128)))
                             (add-ev! ti row-tick (list (+ 224 ch) lsb msb))))
                          ((eq? fx 'T) ;; Tempo Change
                           (when (>= fxv 32)
                             (let ((us (inexact->exact (round (/ 60000000.0 fxv)))))
                               (setq cond-evs
                                     (cons (list row-tick
                                                 (list 255 81 3
                                                       (modulo (quotient us 65536) 256)
                                                       (modulo (quotient us 256) 256)
                                                       (modulo us 256)))
                                           cond-evs)))))
                          ((eq? fx 'J) ;; Pattern Break
                           (setq broke? #t))))))
                  (setq cur-tick (+ cur-tick ticks-row)))
                (rloop (+ row 1)))))
          (oloop (+ oi 1))))
      ;; Turn off all lingering notes at song end
      (for* (ti 0 ntracks)
        (note-off! ti cur-tick)))

    ;; Assemble SMF Header (MThd, Format 1, ntracks+1 tracks, ppqn) + all MTrk chunks
    (let* ((header (%smf-chunk "MThd"
                               (append (%smf-u16be 1)
                                       (%smf-u16be (+ ntracks 1))
                                       (%smf-u16be ppqn))))
           (chunks (list header (%smf-encode-track-events cond-evs))))
      (for* (ti 0 ntracks)
        (setq chunks (append chunks (list (%smf-encode-track-events (vector-ref trk-evs ti))))))
      (let* ((all-bytes (apply append chunks))
             (btensor   (tensor all-bytes 'dtype 'uint8)))
        (%tracker-write-bytes! btensor path)
        (length all-bytes)))))

;; ==================== SMF Binary Decoder (Type 0 & Type 1) ====================

(define (%smf-read-u16be vec pos)
  (+ (* 256 (vector-ref vec pos)) (vector-ref vec (+ pos 1))))

(define (%smf-read-u32be vec pos)
  (+ (* 16777216 (vector-ref vec pos))
     (* 65536    (vector-ref vec (+ pos 1)))
     (* 256      (vector-ref vec (+ pos 2)))
     (vector-ref vec (+ pos 3))))

(define (%smf-read-vlq vec pos end)
  "Return `(value . next-pos)`."
  (let loop ((p pos) (acc 0))
    (if (>= p end)
        (cons acc p)
        (let ((b (vector-ref vec p)))
          (if (< b 128)
              (cons (+ (* acc 128) b) (+ p 1))
              (loop (+ p 1) (+ (* acc 128) (- b 128))))))))

(define (smf-read-file path)
  "Parse a Standard MIDI File (`.mid`, SMF Type 0 or 1).
Returns an alist: `((format . fmt) (ppqn . ppqn) (bpm . bpm) (tracks . ((track-idx events) ...)))`
where each event is `(tick kind ch a b)` for `'note-on`, `'note-off`, `'cc`, `'program`, `'pitch-bend`."
  (let* ((raw   (%tracker-read-bytes path))
         (vec   (list->vector (raw '->list)))
         (n     (vector-length vec)))
    (when (or (< n 14)
              (not (= (vector-ref vec 0) 77))  ;; M
              (not (= (vector-ref vec 1) 84))  ;; T
              (not (= (vector-ref vec 2) 104)) ;; h
              (not (= (vector-ref vec 3) 100))) ;; d
      (error "smf-read-file: not a valid Standard MIDI File (missing MThd)" path))
    (let* ((hdr-len (%smf-read-u32be vec 4))
           (fmt     (%smf-read-u16be vec 8))
           (ntrk    (%smf-read-u16be vec 10))
           (ppqn    (%smf-read-u16be vec 12))
           (bpm     120.0)
           (tracks  '())
           (pos     (+ 8 hdr-len)))
      (let tloop ((ti 0))
        (when (and (< ti ntrk) (<= (+ pos 8) n))
          (let* ((is-mtrk (and (= (vector-ref vec pos) 77)
                               (= (vector-ref vec (+ pos 1)) 84)
                               (= (vector-ref vec (+ pos 2)) 114)
                               (= (vector-ref vec (+ pos 3)) 107)))
                 (clen    (%smf-read-u32be vec (+ pos 4)))
                 (tstart  (+ pos 8))
                 (tend    (min n (+ tstart clen))))
            (when is-mtrk
              (let ((evs '())
                    (running 0))
                (let eloop ((p tstart) (tick 0))
                  (when (< p tend)
                    (let* ((vq   (%smf-read-vlq vec p tend))
                           (dt   (car vq))
                           (p1   (cdr vq))
                           (nt   (+ tick dt)))
                      (when (< p1 tend)
                        (let ((b (vector-ref vec p1)))
                          (cond
                            ((= b 255) ;; Meta event
                             (if (< (+ p1 2) tend)
                                 (let* ((mtype (vector-ref vec (+ p1 1)))
                                        (mlq   (%smf-read-vlq vec (+ p1 2) tend))
                                        (mlen  (car mlq))
                                        (mp    (cdr mlq)))
                                   (when (and (= mtype 81) (= mlen 3) (<= (+ mp 3) tend))
                                     (let ((us (+ (* 65536 (vector-ref vec mp))
                                                  (* 256   (vector-ref vec (+ mp 1)))
                                                  (vector-ref vec (+ mp 2)))))
                                       (when (> us 0) (setq bpm (/ 60000000.0 us)))))
                                   (eloop (+ mp mlen) nt))
                                 (eloop tend nt)))
                            ((or (= b 240) (= b 247)) ;; SysEx
                             (let* ((slq (%smf-read-vlq vec (+ p1 1) tend))
                                    (slen (car slq))
                                    (sp   (cdr slq)))
                               (eloop (+ sp slen) nt)))
                            (else
                             (let* ((has-st (>= b 128))
                                    (st     (if has-st b running))
                                    (dp     (if has-st (+ p1 1) p1))
                                    (hi     (quotient st 16))
                                    (ch     (modulo st 16)))
                               (when has-st (setq running st))
                               (cond
                                 ((or (= hi 12) (= hi 13)) ;; 1-byte data: Program / Channel Pressure
                                  (when (< dp tend)
                                    (let ((d1 (vector-ref vec dp)))
                                      (when (= hi 12)
                                        (setq evs (cons (list nt 'program ch d1 0) evs))))
                                    (eloop (+ dp 1) nt)))
                                 ((or (= hi 8) (= hi 9) (= hi 10) (= hi 11) (= hi 14)) ;; 2-byte data
                                  (when (< (+ dp 1) tend)
                                    (let ((d1 (vector-ref vec dp))
                                          (d2 (vector-ref vec (+ dp 1))))
                                      (cond
                                        ((= hi 8)
                                         (setq evs (cons (list nt 'note-off ch d1 d2) evs)))
                                        ((= hi 9)
                                         (if (= d2 0)
                                             (setq evs (cons (list nt 'note-off ch d1 0) evs))
                                             (setq evs (cons (list nt 'note-on  ch d1 d2) evs))))
                                        ((= hi 11)
                                         (setq evs (cons (list nt 'cc ch d1 d2) evs)))
                                        ((= hi 14)
                                         (setq evs (cons (list nt 'pitch-bend ch (+ d1 (* 128 d2)) 0) evs)))))
                                    (eloop (+ dp 2) nt)))
                                 (else (eloop tend nt)))))))))))
                (when (pair? evs)
                  (setq tracks (append tracks (list (list ti (reverse evs))))))))
            (setq pos tend))
          (tloop (+ ti 1))))
      (list (cons 'format fmt)
            (cons 'ppqn   ppqn)
            (cons 'bpm    bpm)
            (cons 'tracks tracks)))))

(define (smf-import-song path . rest)
  "Import a Standard MIDI File (`.mid`) into a fresh `TrackerSong` quantized to `[lpb=4]` rows/beat
and `[rows-per-pat=64]` rows/pattern (max `[max-tracks=8]`)."
  (let* ((lpb          (if (>= (length rest) 1) (list-ref rest 0) 4))
         (rows-per-pat (if (>= (length rest) 2) (list-ref rest 1) 64))
         (max-tracks   (if (>= (length rest) 3) (list-ref rest 2) 8))
         (parsed       (smf-read-file path))
         (ppqn         (max 1 (cdr (assq 'ppqn parsed))))
         (bpm          (max 40.0 (min 260.0 (cdr (assq 'bpm parsed)))))
         (raw-tracks   (cdr (assq 'tracks parsed)))
         ;; Filter tracks that contain at least one note-on
         (note-tracks  (filter (lambda (tr)
                                 (let loop ((es (cadr tr)))
                                   (cond ((null? es) #f)
                                         ((eq? (cadar es) 'note-on) #t)
                                         (else (loop (cdr es))))))
                               raw-tracks))
         ;; If Type 0 (single track with multiple MIDI channels), split by MIDI channel!
         (split-tracks
           (if (= (length note-tracks) 1)
               (let ((by-ch (make-vector 16 '())))
                 (for-each (lambda (ev)
                             (let ((ch (caddr ev)))
                               (vector-set! by-ch ch (cons ev (vector-ref by-ch ch)))))
                           (cadar note-tracks))
                 (let loop ((c 0) (acc '()))
                   (if (>= c 16)
                       (reverse acc)
                       (let ((es (reverse (vector-ref by-ch c))))
                         (if (pair? es)
                             (loop (+ c 1) (cons (list c es) acc))
                             (loop (+ c 1) acc))))))
               note-tracks))
         (used-tracks  (let loop ((xs split-tracks) (i 0) (acc '()))
                         (if (or (null? xs) (>= i max-tracks))
                             (reverse acc)
                             (loop (cdr xs) (+ i 1) (cons (car xs) acc)))))
         (ntracks      (max 4 (min max-tracks (max 1 (length used-tracks)))))
         (ticks-row    (/ (exact->inexact ppqn) (exact->inexact lpb)))
         ;; Find total row count across all imported events
         (max-row      0))
    (for-each (lambda (tr)
                (for-each (lambda (ev)
                            (when (eq? (list-ref ev 1) 'note-on)
                              (let ((r (inexact->exact (round (/ (car ev) ticks-row)))))
                                (when (> r max-row) (setq max-row r)))))
                          (cadr tr)))
              used-tracks)
    (let* ((npats (max 1 (min 32 (+ 1 (quotient max-row rows-per-pat)))))
           (song  (TrackerSong path bpm lpb ntracks rows-per-pat)))
      ;; Create needed patterns and build linear order list
      (let ((ord '(0)))
        (for* (p 1 npats)
          (song 'add-pattern! (format "Pat ~a" p))
          (setq ord (append ord (list p))))
        (song 'set-order! ord))
      ;; Quantize events into tracker cells
      (let tloop ((ti 0) (trs used-tracks))
        (when (and (< ti ntracks) (pair? trs))
          (let ((evs (cadr (car trs)))
                (seen-ch #f))
            (for-each
              (lambda (ev)
                (let* ((tick (list-ref ev 0))
                       (kind (list-ref ev 1))
                       (ch   (list-ref ev 2))
                       (d1   (list-ref ev 3))
                       (d2   (list-ref ev 4))
                       (g-row (inexact->exact (round (/ tick ticks-row))))
                       (pi    (quotient g-row rows-per-pat))
                       (row   (modulo g-row rows-per-pat)))
                  (when (not seen-ch)
                    (setq seen-ch ch)
                    (song 'set-track-channel! ti ch)
                    (when (= ch 9) (song 'set-track-name! ti "DRUMS")))
                  (when (< pi npats)
                    (let ((pat (song 'pattern pi)))
                      (cond
                        ((eq? kind 'note-on)
                         (pat 'set-cell! row ti d1 (min ti 11) (max 1 (min 127 d2)) #f #f))
                        ((eq? kind 'note-off)
                         ;; Only write note-off if cell doesn't already start a new note
                         (let ((c (pat 'cell row ti)))
                           (when (not (integer? (vector-ref c 0)))
                             (pat 'set-off! row ti))))
                        ((eq? kind 'cc)
                         (cond
                           ((= d1 74) (pat 'set-fx! row ti 'F d2))
                           ((= d1 10) (pat 'set-fx! row ti 'P d2))
                           ((= d1 1)  (pat 'set-fx! row ti 'M d2))
                           ((= d1 11) (pat 'set-fx! row ti 'E d2)))))))))
              evs))
          (tloop (+ ti 1) (cdr trs))))
      song)))
