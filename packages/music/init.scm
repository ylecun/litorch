;; lib/music.scm — Cross-Platform Real-Time Audio & MIDI Music System Interface
;;
;; Load via: (import "music")
;;
;; Automatically detects the host OS via `(os-platform)` and loads the appropriate
;; machine-dependent native backend:
;;   - Linux   : `build/liblitorch_music.so`       (ALSA PCM + ALSA Sequencer / PipeWire bridge)
;;   - macOS   : `build/liblitorch_music_macos.so` (CoreAudio AudioQueue + CoreMIDI)
;;   - Windows : `litorch_music_win32.dll`         (WinMM PCM + WinMM MIDI)
;;
;; Classes:
;;   AudioOut  — Low-latency float32 PCM output (blocking or background ring-buffer async)
;;   AudioIn   — Low-latency float32 PCM capture returning PyTorch tensors
;;   MidiPort  — Bidirectional MIDI port (ALSA Sequencer on Linux / CoreMIDI on macOS / WinMM on Windows)
;;   MidiOut   — Output-focused MidiPort subclass
;;   MidiIn    — Input-focused MidiPort subclass

(define *music-os* (try (os-platform) (catch _ 'linux)))

(define *music-backend*
  (cond ((eq? *music-os* 'macos)   'coreaudio-coremidi)
        ((eq? *music-os* 'windows) 'winmm)
        ((eq? *music-os* 'linux)   'alsa-pipewire)
        (else 'unknown)))

(define (music-backend)
  "Return the active OS audio/MIDI backend symbol (`'alsa-pipewire` on Linux, `'coreaudio-coremidi` on macOS, `'winmm` on Windows)."
  *music-backend*)

(unless (try (begin music-midi-ports #t) (catch e #f))
  (let* ((so-rel (cond ((eq? *music-os* 'macos)   "build/liblitorch_music_macos.so")
                       ((eq? *music-os* 'windows) "build/litorch_music_win32.dll")
                       ((eq? *music-os* 'linux)   "build/liblitorch_music.so")
                       (else (error "lib/music.scm: unsupported OS platform:" *music-os*))))
         (cand   (or (resolve-load-path so-rel)
                     (and (file-exists? so-rel) so-rel)
                     (and (file-exists? (string-append "../" so-rel)) (string-append "../" so-rel))
                     (if (eq? *music-os* 'windows) so-rel
                         (error (format "lib/music.scm: ~a not found — run `make music`" so-rel))))))
    (ffi-load-extension cand)))

;; ==================== 1. Musical Pitch, Note Names, Scales & Chords ====================

(define (midi->hz note)
  "Convert MIDI note number (e.g. 69 = A4, 60 = C4) or tensor to frequency in Hz: 440 * 2^((n-69)/12)."
  (* 440.0 (** 2.0 (/ (- note 69.0) 12.0))))

(define (hz->midi hz)
  "Convert frequency in Hz (scalar or tensor) to fractional MIDI note number."
  (+ 69.0 (* 12.0 (/ (log (/ hz 440.0)) (log 2.0)))))

(define %music-note-names
  '#("C" "C#" "D" "D#" "E" "F" "F#" "G" "G#" "A" "A#" "B"))

(define (note->midi n)
  "Convert a note name symbol/string (e.g. 'A4, 'C#4, 'Bb3, \"F#5\") or integer to a MIDI note (0..127)."
  (cond
    ((integer? n) n)
    ((or (symbol? n) (string? n))
     (let* ((s    (if (symbol? n) (symbol->string n) n))
            (len  (string-length s))
            (ltr  (if (>= len 1) (substring s 0 1) ""))
            (base (cond
                    ((or (string=? ltr "C") (string=? ltr "c")) 0)
                    ((or (string=? ltr "D") (string=? ltr "d")) 2)
                    ((or (string=? ltr "E") (string=? ltr "e")) 4)
                    ((or (string=? ltr "F") (string=? ltr "f")) 5)
                    ((or (string=? ltr "G") (string=? ltr "g")) 7)
                    ((or (string=? ltr "A") (string=? ltr "a")) 9)
                    ((or (string=? ltr "B") (string=? ltr "b")) 11)
                    (else (error (format "note->midi: invalid note name ~s" n)))))
            (acc-c (if (>= len 2) (substring s 1 2) ""))
            (acc   (cond
                     ((string=? acc-c "#") 1)
                     ((or (string=? acc-c "b") (string=? acc-c "B")) -1)
                     (else 0)))
            (oct-s (substring s (if (= acc 0) 1 2) len))
            (oct   (string->number oct-s)))
       (unless (integer? oct)
         (error (format "note->midi: invalid octave in ~s" n)))
       (+ (* (+ oct 1) 12) base acc)))
    (else (error (format "note->midi: expected integer, symbol, or string, got ~s" n)))))

(define (midi->note n)
  "Convert a MIDI note number (0..127) to a canonical note symbol (e.g. 69 -> 'A4, 60 -> 'C4)."
  (let* ((ni  (inexact->exact (round n)))
         (pc  (% ni 12))
         (oct (- (// ni 12) 1)))
    (string->symbol (format "~a~a" (vector-ref %music-note-names pc) oct))))

(define (music-scale root . rest)
  "Return a list of MIDI note numbers for a musical scale starting at `root` (e.g. 'C4 or 60).
Optional [kind='major ('minor/'dorian/'phrygian/'lydian/'mixolydian/'pentatonic/'minor-pentatonic/'blues/'chromatic)] [octaves=1]."
  (let* ((kind    (if (>= (length rest) 1) (car rest) 'major))
         (octaves (if (>= (length rest) 2) (cadr rest) 1))
         (r       (note->midi root))
         (steps   (case kind
                    ((major ionian)    '(0 2 4 5 7 9 11))
                    ((minor aeolian)   '(0 2 3 5 7 8 10))
                    ((dorian)          '(0 2 3 5 7 9 10))
                    ((phrygian)        '(0 1 3 5 7 8 10))
                    ((lydian)          '(0 2 4 6 7 9 11))
                    ((mixolydian)      '(0 2 4 5 7 9 10))
                    ((pentatonic)      '(0 2 4 7 9))
                    ((minor-pentatonic)'(0 3 5 7 10))
                    ((blues)           '(0 3 5 6 7 10))
                    ((chromatic)       '(0 1 2 3 4 5 6 7 8 9 10 11))
                    (else (error (format "music-scale: unknown scale kind ~s" kind))))))
    (let loop ((o 0) (acc '()))
      (if (>= o octaves)
          (append (reverse acc) (list (+ r (* 12 octaves))))
          (loop (+ o 1)
                (append (reverse (map (lambda (s) (+ r (* 12 o) s)) steps)) acc))))))

(define (music-chord root . rest)
  "Return a list of MIDI note numbers for a chord rooted at `root` (e.g. 'C4 or 60).
Optional [quality='maj ('min/'dim/'aug/'maj7/'min7/'dom7/'dim7/'sus2/'sus4/'add9)]."
  (let* ((qual  (if (null? rest) 'maj (car rest)))
         (r     (note->midi root))
         (ints  (case qual
                  ((maj major) '(0 4 7))
                  ((min minor) '(0 3 7))
                  ((dim)       '(0 3 6))
                  ((aug)       '(0 4 8))
                  ((maj7)      '(0 4 7 11))
                  ((min7)      '(0 3 7 10))
                  ((dom7 7)    '(0 4 7 10))
                  ((dim7)      '(0 3 6 9))
                  ((sus2)      '(0 2 7))
                  ((sus4)      '(0 5 7))
                  ((add9)      '(0 4 7 14))
                  (else (error (format "music-chord: unknown chord quality ~s" qual))))))
    (map (lambda (i) (+ r i)) ints)))

;; ==================== 2. Device & MIDI Port Discovery Helpers ====================

(define (music-print-devices)
  "Print all available PCM audio devices and MIDI ports for the active OS backend."
  (let ((a-hdr (if (eq? *music-os* 'macos) "CoreAudio" "ALSA / PipeWire"))
        (m-hdr (if (eq? *music-os* 'macos) "CoreMIDI"  "ALSA / PipeWire Bridge")))
    (println (format "=== Audio PCM Devices (~a) ===" a-hdr))
    (for-each (lambda (d)
                (println (format "  ~a  [~a]  ~a" (car d) (cadr d) (caddr d))))
              (music-audio-devices))
    (println (format "\n=== MIDI Ports (~a) ===" m-hdr))
    (for-each (lambda (p)
                (let ((rw (string-append (if (list-ref p 4) "R" "-")
                                         (if (list-ref p 5) "W" "-"))))
                  (println (format "  ~a:~a  [~a]  ~a : ~a"
                                   (list-ref p 0) (list-ref p 1) rw
                                   (list-ref p 2) (list-ref p 3)))))
              (music-midi-ports))))

(define (music-find-midi-port substr . rest)
  "Find first MIDI port whose client or port name contains `substr` (case-insensitive substring check).
Optional [dir='any ('in/'out)]. Returns (list client port client-name port-name) or #f."
  (let ((dir (if (null? rest) 'any (car rest))))
    (let loop ((ps (music-midi-ports)))
      (if (null? ps)
          #f
          (let* ((p     (car ps))
                 (cname (list-ref p 2))
                 (pname (list-ref p 3))
                 (can-r (list-ref p 4))
                 (can-w (list-ref p 5))
                 (dir-ok (cond ((eq? dir 'out) can-w)
                               ((eq? dir 'in)  can-r)
                               (else #t)))
                 (hit (and dir-ok
                           (or (string-contains? cname substr)
                               (string-contains? pname substr)))))
            (if hit
                (list (list-ref p 0) (list-ref p 1) cname pname)
                (loop (cdr ps))))))))

;; ==================== 3. OOP Real-Time Audio Classes ====================

(define-class AudioOut ()
  "Low-latency Linux ALSA / PipeWire float32 PCM audio output stream (sync or async ring-buffer)."
  (fields handle device sr channels period async?)
  (constructor args
    "Create an AudioOut stream:
  (AudioOut [device=\"default\"] [sr=48000] [channels=2] [period=256] [async?=#f])
Use device \"default\" or \"pipewire\" for PipeWire, \"hw:0,0\" for direct hardware, or \"null\" for headless tests."
    (let ((dev (if (>= (length args) 1) (car args) "default"))
          (s   (if (>= (length args) 2) (cadr args) 48000))
          (ch  (if (>= (length args) 3) (caddr args) 2))
          (per (if (>= (length args) 4) (cadddr args) 256))
          (asy (if (>= (length args) 5) (list-ref args 4) #f)))
      (setq device dev async? asy
            handle (music-pcm-out-open dev s ch per asy))
      (setq sr       (music-pcm-out-sr handle)
            channels (music-pcm-out-channels handle)
            period   (music-pcm-out-period handle))))

  (method (write! tensor)
    "Write a 1D [N] or 2D [C, N] float32 PyTorch tensor to the audio output stream (returns frames written)."
    (music-pcm-out-write! handle tensor))
  (method (push! tensor)
    "Alias for write! (enqueues into background ring buffer when opened with async?=#t)."
    (music-pcm-out-write! handle tensor))
  (method (queued-frames) "Return frames currently queued in the async ring buffer." (music-pcm-out-queued handle))
  (method (sample-rate)   "Return negotiated sample rate in Hz." sr)
  (method (num-channels)  "Return negotiated channel count." channels)
  (method (period-size)   "Return negotiated period size in frames." period)
  (method (latency-ms)    "Return nominal period latency in milliseconds." (* 1000.0 (/ (exact->inexact period) sr)))
  (method (drain!)        "Wait for all queued audio to finish playing." (music-pcm-out-drain! handle) self)
  (method (close!)        "Stop and close the audio output stream." (music-pcm-out-close! handle) self))

(define-class AudioIn ()
  "Low-latency Linux ALSA / PipeWire float32 PCM audio capture stream returning PyTorch tensors."
  (fields handle device sr channels period)
  (constructor args
    "Create an AudioIn capture stream:
  (AudioIn [device=\"default\"] [sr=48000] [channels=1] [period=256])."
    (let ((dev (if (>= (length args) 1) (car args) "default"))
          (s   (if (>= (length args) 2) (cadr args) 48000))
          (ch  (if (>= (length args) 3) (caddr args) 1))
          (per (if (>= (length args) 4) (cadddr args) 256)))
      (setq device dev
            handle (music-pcm-in-open dev s ch per))
      (setq sr       (music-pcm-in-sr handle)
            channels (music-pcm-in-channels handle)
            period   per)))

  (method (read frames)
    "Capture `frames` audio samples and return a float32 PyTorch tensor ([N] mono or [C, N] multi-channel)."
    (music-pcm-in-read handle frames))
  (method (sample-rate)  "Return negotiated capture sample rate in Hz." sr)
  (method (num-channels) "Return negotiated capture channel count." channels)
  (method (close!)       "Stop and close the capture stream." (music-pcm-in-close! handle) self))

;; ==================== 4. OOP ALSA Sequencer / PipeWire MIDI Classes ====================

(define-class MidiPort ()
  "Bidirectional ALSA Sequencer MIDI port (automatically bridged into PipeWire/qpwgraph and DAWs)."
  (fields handle client-id port-id name)
  (constructor args
    "Create a virtual MIDI port: (MidiPort [client-name=\"LiTorch\"] [port-name=\"MIDI\"] [in?=#t] [out?=#t])."
    (let ((cn (if (>= (length args) 1) (car args) "LiTorch"))
          (pn (if (>= (length args) 2) (cadr args) "MIDI"))
          (ci (if (>= (length args) 3) (caddr args) #t))
          (co (if (>= (length args) 4) (cadddr args) #t)))
      (setq name cn
            handle (music-midi-open cn pn ci co))
      (let ((addr (music-midi-address handle)))
        (setq client-id (car addr) port-id (cadr addr)))))

  (method (address) "Return (client-id port-id) address of this MIDI port." (list client-id port-id))

  ;; Patchbay connections (like `aconnect`)
  (method (connect-to! dst-client dst-port)
    "Connect this port's MIDI output to destination `dst-client:dst-port` (or another MidiPort object)."
    (if (is-a? dst-client MidiPort)
        (music-midi-connect-to! handle (field dst-client 'client-id) (field dst-client 'port-id))
        (music-midi-connect-to! handle dst-client dst-port))
    self)
  (method (connect-from! src-client src-port)
    "Connect source `src-client:src-port` (or another MidiPort object) into this port's MIDI input."
    (if (is-a? src-client MidiPort)
        (music-midi-connect-from! handle (field src-client 'client-id) (field src-client 'port-id))
        (music-midi-connect-from! handle src-client src-port))
    self)
  (method (disconnect-to! dst-client dst-port)
    (music-midi-disconnect-to! handle dst-client dst-port) self)
  (method (disconnect-from! src-client src-port)
    (music-midi-disconnect-from! handle src-client src-port) self)

  ;; Send MIDI messages (accepts integer note or note symbol like 'A4!)
  (method (note-on! ch note . rest)
    "Send MIDI Note On on channel `ch` (0..15) for `note` (int or 'A4) with optional [velocity=100]."
    (let ((vel (if (null? rest) 100 (car rest))))
      (music-midi-note-on! handle ch (note->midi note) vel))
    self)
  (method (note-off! ch note . rest)
    "Send MIDI Note Off on channel `ch` (0..15) for `note` (int or 'A4) with optional [velocity=0]."
    (let ((vel (if (null? rest) 0 (car rest))))
      (music-midi-note-off! handle ch (note->midi note) vel))
    self)
  (method (cc! ch controller value)
    "Send MIDI Control Change (CC) on channel `ch` (0..15)."
    (music-midi-cc! handle ch controller value) self)
  (method (program-change! ch program)
    "Send MIDI Program Change (0..127) on channel `ch`."
    (music-midi-program-change! handle ch program) self)
  (method (pitch-bend! ch value)
    "Send MIDI Pitch Bend (-8192..+8191, 0=center) on channel `ch`."
    (music-midi-pitch-bend! handle ch value) self)
  (method (aftertouch! ch pressure)
    "Send MIDI Channel Pressure / Aftertouch (0..127) on channel `ch`."
    (music-midi-aftertouch! handle ch pressure) self)
  (method (sysex! bytes)
    "Send MIDI System Exclusive message from a list of byte integers (0xF0..0xF7 added automatically)."
    (music-midi-sysex! handle bytes) self)
  (method (clock!)    "Send MIDI Timing Clock pulse (24 PPQN)." (music-midi-realtime! handle 'clock) self)
  (method (start!)    "Send MIDI Transport Start."              (music-midi-realtime! handle 'start) self)
  (method (stop!)     "Send MIDI Transport Stop."               (music-midi-realtime! handle 'stop) self)
  (method (continue!) "Send MIDI Transport Continue."           (music-midi-realtime! handle 'continue) self)
  (method (all-notes-off! . rest)
    "Send CC 123 (All Notes Off) on channel `ch` (or all 16 channels if omitted)."
    (if (null? rest)
        (for (ch 0 15) (music-midi-cc! handle ch 123 0))
        (music-midi-cc! handle (car rest) 123 0))
    self)

  ;; Receive MIDI messages
  (method (poll)
    "Non-blocking poll: return list of all pending MIDI events, e.g. '((note-on 0 60 100) ...)."
    (music-midi-poll handle))
  (method (read . rest)
    "Wait up to [timeout-ms=1000] for the next MIDI event; returns event list or '() on timeout."
    (apply music-midi-read handle rest))
  (method (close!) "Close this MIDI sequencer port." (music-midi-close! handle) self))

(define-class MidiOut (MidiPort)
  "Output-only ALSA Sequencer / PipeWire MIDI port."
  (constructor args
    (let ((cn (if (>= (length args) 1) (car args) "LiTorch"))
          (pn (if (>= (length args) 2) (cadr args) "Out")))
      (super 'init cn pn #f #t))))

(define-class MidiIn (MidiPort)
  "Input-only ALSA Sequencer / PipeWire MIDI port."
  (constructor args
    (let ((cn (if (>= (length args) 1) (car args) "LiTorch"))
          (pn (if (>= (length args) 2) (cadr args) "In")))
      (super 'init cn pn #t #f))))

;; ==================== 5. Polyphonic Tensor Synthesizer Voice Engine ====================

(define-class PolySynth ()
  "Real-time polyphonic PyTorch tensor synthesizer driven by live MIDI events or note calls."
  (fields (sr 48000) (voices '()) (waveform 'saw) (gain 0.25) (release-s 0.15) (cutoff-ratio 6.0))
  (constructor args
    "Create a PolySynth: (PolySynth [sr=48000] [waveform='saw ('sine/'square/'triangle)])."
    (when (>= (length args) 1) (setq sr (car args)))
    (when (>= (length args) 2) (setq waveform (cadr args))))

  (method (note-on! note . rest)
    "Trigger a voice for MIDI `note` (int or 'A4) with optional [velocity=100]."
    (let* ((n   (note->midi note))
           (vel (if (null? rest) 100 (car rest)))
           (amp (* gain (/ (exact->inexact vel) 127.0)))
           (hz  (midi->hz n))
           ;; Voice tuple: (list note hz phase amp env releasing?)
           (v   (list n hz 0.0 amp 0.0 #f)))
      (setq voices (cons v (filter (lambda (u) (not (= (car u) n))) voices))))
    self)

  (method (note-off! note)
    "Release any active voice playing `note`."
    (let ((n (note->midi note)))
      (setq voices
            (map (lambda (v)
                   (if (= (car v) n)
                       (list (list-ref v 0) (list-ref v 1) (list-ref v 2)
                             (list-ref v 3) (list-ref v 4) #t)
                       v))
                 voices)))
    self)

  (method (handle-midi! ev)
    "Dispatch a decoded MIDI event list from `(midi-in 'poll)` to this synthesizer."
    (when (pair? ev)
      (case (car ev)
        ((note-on)  (self 'note-on!  (caddr ev) (cadddr ev)))
        ((note-off) (self 'note-off! (caddr ev)))
        ((cc)       (when (= (caddr ev) 123) (setq voices '())))))
    self)

  (method (render n-frames)
    "Render `n-frames` of stereo [2, n-frames] float32 audio as a PyTorch tensor."
    (let* ((mix  (tensor-zeros (list n-frames) 'dtype 'float32))
           (idx  (tensor-arange n-frames 'dtype 'float32))
           (dt   (/ 1.0 (exact->inexact sr)))
           (two-pi 6.283185307179586)
           (att-step (/ 1.0 (max 1.0 (* 0.01 sr))))
           (rel-step (/ 1.0 (max 1.0 (* release-s sr))))
           (next-voices '()))
      (for-each
        (lambda (v)
          (let* ((n    (list-ref v 0))
                 (hz   (list-ref v 1))
                 (ph0  (list-ref v 2))
                 (amp  (list-ref v 3))
                 (env0 (list-ref v 4))
                 (rel? (list-ref v 5))
                 (dph  (* two-pi hz dt))
                 (ph   (+ ph0 (* idx dph)))
                 (ph1  (% (+ ph0 (* n-frames dph)) two-pi))
                 (osc  (case waveform
                         ((sine)     (sin ph))
                         ((square)   (tanh (* 4.0 (sin ph))))
                         ((triangle) (* (/ 2.0 3.14159265) (asin (sin ph))))
                         (else
                          ;; Warm 3-harmonic band-limited sawtooth approximation
                          (* 0.6 (+ (sin ph) (* 0.5 (sin (* 2.0 ph))) (* 0.33 (sin (* 3.0 ph))))))))
                 (env  (if rel?
                           (max (- env0 (* idx rel-step)) 0.0)
                           (min (+ env0 (* idx att-step)) 1.0)))
                 (env1 ((env [(- n-frames 1)]) 'item)))
            (set! mix (+ mix (* amp env osc)))
            (when (or (not rel?) (> env1 1e-4))
              (set! next-voices (cons (list n hz ph1 amp env1 rel?) next-voices)))))
        voices)
      (setq voices (reverse next-voices))
      ;; Soft-clip master bus and return stereo [2, n-frames]
      (let ((m (tanh mix)))
        (tensor-stack (list m m) 0)))))
