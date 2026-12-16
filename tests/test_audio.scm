;; tests/test_audio.scm — Comprehensive DSP Test Suite for lib/audio.scm

(println "=== Running test_audio.scm ===")
(import "audio")

(define sr 16000)

;; 1. Synthesis, utilities, preemphasis/deemphasis, and WAV I/O (mono & stereo)
(let* ((s440 (audio-sine 440.0 0.25 sr 0.8))
       (s880 (audio-sine 880.0 0.25 sr 0.5))
       (stereo (tensor-stack (list s440 s880) 0)))
  (assert-equal (s440 'shape) '(4000) "sine length")
  (assert-near (audio-rms s440) (/ 0.8 (sqrt 2.0)) 0.02 "sine RMS")

  ;; Pre-emphasis -> De-emphasis exact inverse
  (let* ((pre (audio-preemphasis s440 0.97))
         (rec (audio-deemphasis pre 0.97)))
    (assert (tensor-allclose? s440 rec 1e-4 1e-4) "preemphasis/deemphasis exact inverse"))

  ;; Mono WAV round-trip
  (assert-equal (audio-save! s440 sr "/tmp/litorch_test_mono.wav") #t "WAV mono save")
  (let* ((loaded (audio-load "/tmp/litorch_test_mono.wav"))
         (x2     (car loaded))
         (sr2    (cadr loaded)))
    (assert-equal sr2 sr "WAV sample rate preserved")
    (assert-equal (x2 'shape) '(4000) "WAV mono shape preserved")
    (assert (tensor-allclose? s440 x2 1e-3 1e-3) "WAV mono PCM round-trip accurate"))

  ;; Stereo WAV round-trip
  (assert-equal (audio-save! stereo sr "/tmp/litorch_test_stereo.wav") #t "WAV stereo save")
  (let* ((loaded (audio-load "/tmp/litorch_test_stereo.wav"))
         (x2     (car loaded)))
    (assert-equal (x2 'shape) '(2 4000) "WAV stereo shape preserved")
    (assert (tensor-allclose? stereo x2 1e-3 1e-3) "WAV stereo PCM round-trip accurate"))

  ;; Other generators
  (assert-equal ((audio-chirp 100.0 2000.0 0.1 sr 'log) 'numel) 1600 "log chirp")
  (assert-equal ((audio-pink-noise 0.1 sr) 'numel) 1600 "pink noise")
  (assert-equal ((audio-adsr 1600 sr 0.01 0.02 0.7 0.02) 'numel) 1600 "ADSR envelope"))

;; 2. FIR & IIR / RBJ Biquad Filters
(let* ((lo  (audio-sine 200.0  0.3 sr 0.5))
       (hi  (audio-sine 3000.0 0.3 sr 0.5))
       (mix (+ lo hi)))
  ;; FIR windowed-sinc lowpass at 800 Hz
  (let* ((h-lp (audio-fir-lowpass 101 800.0 sr 'hamming))
         (y-lp (audio-fir-filter h-lp mix)))
    (assert (< (audio-rms (- (y-lp [200:4600]) (lo [200:4600]))) 0.02)
            "FIR lowpass isolates 200 Hz and rejects 3000 Hz"))

  ;; FIR windowed-sinc highpass at 1200 Hz
  (let* ((h-hp (audio-fir-highpass 101 1200.0 sr 'hamming))
         (y-hp (audio-fir-filter h-hp mix)))
    (assert (< (audio-rms (- (y-hp [200:4600]) (hi [200:4600]))) 0.02)
            "FIR highpass isolates 3000 Hz and rejects 200 Hz"))

  ;; RBJ Biquad lowpass + zero-phase filtfilt
  (let ((y-bp-lp (audio-lowpass mix sr 600.0 0.7071 #t)))
    (assert (< (audio-rms (- (y-bp-lp [400:4400]) (lo [400:4400]))) 0.04)
            "RBJ biquad filtfilt lowpass isolates 200 Hz"))

  ;; RBJ Notch at 3000 Hz removes 3000 Hz component
  (let ((y-notch (audio-notch mix sr 3000.0 5.0 #t)))
    (assert (< (audio-rms (- (y-notch [400:4400]) (lo [400:4400]))) 0.05)
            "RBJ notch removes 3000 Hz tone"))

  ;; RBJ Peaking EQ +6 dB at 1000 Hz (~2x amplitude)
  (let* ((s1k (audio-sine 1000.0 0.25 sr 0.3))
         (eq  (audio-peaking-eq s1k sr 1000.0 6.0 1.5))
         (ratio (/ (audio-rms (eq [500:3500])) (audio-rms (s1k [500:3500])))))
    (assert-near ratio 2.0 0.1 "RBJ peaking EQ +6 dB doubles 1 kHz amplitude"))

  ;; Frequency response freqz
  (let* ((ba (audio-biquad-lowpass 1000.0 sr))
         (fz (audio-freqz (car ba) (cadr ba) sr 512)))
    (assert-equal ((caddr fz) 'shape) '(257) "audio-freqz mag shape")))

;; 3. STFT <-> ISTFT exact reconstruction, Mel spectrogram & MFCC
(let* ((sig  (+ (audio-sine 330.0 0.3 sr 0.5) (audio-sine 990.0 0.3 sr 0.3)))
       (S    (audio-stft sig 512 128 'hann #t))
       (rec  (audio-istft S 128 'hann (sig 'numel) #t))
       (mel  (audio-mel-spectrogram sig sr 512 128 40))
       (mfcc (audio-mfcc sig sr 13 512 128 40)))
  (assert (tensor-allclose? (sig [256:4500]) (rec [256:4500]) 1e-4 1e-4)
          "STFT -> ISTFT exact COLA reconstruction")
  (assert-equal (car (mel 'shape)) 40 "Mel spectrogram 40 bins")
  (assert-equal (car (mfcc 'shape)) 13 "MFCC 13 coefficients"))

;; 4. Time-Domain Constant-Q Transform (CQT) via nn-conv1d!
(let* ((a4    (audio-sine 440.0 0.5 sr 1.0))     ; A4 = 440 Hz
       ;; fmin = 110 Hz (A2), 12 bins/oct => bin 24 is exactly 110 * 2^(24/12) = 440 Hz!
       (cqt   (audio-cqt-time a4 sr 110.0 48 12 256))
       (mag   (abs cqt))
       (mid-t (// (cadr (mag 'shape)) 2))
       (col   (mag [:, mid-t]))
       (pk    ((tensor-argmax col) 'item)))
  (assert-equal (car (cqt 'shape)) 48 "CQT 48 bins")
  (assert-equal pk 24 "Time-domain CQT identifies 440 Hz at exact bin 24")
  ;; Verify CQT chord resolution: A3 (220 Hz -> bin 12) + C#5 (554.37 Hz -> bin 28)
  (let* ((chord (+ (audio-sine 220.0 0.5 sr 0.7) (audio-sine 554.365 0.5 sr 0.7)))
         (cmag  (audio-cqt-magnitude chord sr 110.0 48 12 256))
         (ccol  (cmag [:, (// (cadr (cmag 'shape)) 2)]))
         (top2  ((cadr (tensor-topk ccol 2)) '->list)))
    (assert (and (member 12 top2) (member 28 top2))
            "Time-domain CQT resolves two-note chord at exact bins 12 & 28"))
  ;; Verify inverse CQT reconstructs 440 Hz dominant frequency
  (let* ((rec-cqt (audio-icqt-time cqt sr 110.0 12 256))
         (f0-rec  (car (audio-yin-pitch (rec-cqt [1000:3000]) sr 100.0 800.0))))
    (assert-near f0-rec 440.0 5.0 "ICQT-time preserves 440 Hz fundamental"))
  ;; Verify differentiability through time-domain CQT!
  (let* ((x (tensor-clone a4))
         (_ (x 'requires-grad! #t))
         (c (audio-cqt-time x sr 110.0 24 12 512))
         (loss (tensor-sum (+ (** (tensor-real c) 2) (** (tensor-imag c) 2)))))
    (loss 'backward!)
    (assert (tensor? (x 'grad)) "Time-domain CQT is differentiable via autograd")))

;; 5. Cepstrum (Real, Power, Complex, Liftering, Cepstral Pitch)
(let* ((p200 (audio-pulse-train 200.0 0.25 sr 0.8))
       (rc   (audio-real-cepstrum p200))
       (pc   (audio-power-cepstrum p200))
       (cc   (audio-complex-cepstrum p200))
       (env  (audio-cepstral-envelope p200 30))
       (f0-c (audio-cepstral-pitch p200 sr 80.0 500.0)))
  (assert-equal (rc 'shape) '(4000) "real cepstrum shape")
  (assert-equal (pc 'shape) '(4000) "power cepstrum shape")
  (assert-equal (cc 'shape) '(4000) "complex cepstrum shape")
  (assert-equal (env 'shape) '(2001) "cepstral spectral envelope shape")
  (assert-near f0-c 200.0 4.0 "cepstral pitch detects 200 Hz pulse train")
  ;; Phase unwrapping check
  (let* ((ramp (tensor-linspace 0.0 (* 4.0 3.14159265) 100 'dtype 'float32))
         (wrapped (- (% (+ ramp 3.14159265) (* 2.0 3.14159265)) 3.14159265))
         (unwrapped (audio-unwrap-phase wrapped 0)))
    (assert (tensor-allclose? unwrapped ramp 1e-3 1e-3) "phase unwrapping recovers 4*pi ramp")))

;; 6. Linear Predictive Coding (LPC) & Formant Extraction
(let* ((exc   (audio-pulse-train 140.0 0.25 sr 0.8))
       ;; Create synthetic vowel with two strong resonant formants at 700 Hz and 1800 Hz
       (ba1   (audio-biquad-bandpass 700.0  sr 6.0))
       (ba2   (audio-biquad-bandpass 1800.0 sr 8.0))
       (vowel (+ (audio-lfilter (car ba1) (cadr ba1) exc)
                 (* 0.8 (audio-lfilter (car ba2) (cadr ba2) exc))))
       (lpc   (audio-lpc vowel 16))
       (a     (car lpc))
       (gain  (cadr lpc))
       (kref  (caddr lpc))
       (resid (audio-lpc-residual vowel a))
       (recon (audio-lpc-synthesize resid a 1.0))
       (forms (audio-lpc-formants a sr 4 2048)))
  (assert-equal (a 'shape) '(17) "LPC order-16 a-coeffs length 17")
  (assert-equal (kref 'shape) '(16) "LPC reflection coeffs length 16")
  (assert (> gain 0.0) "LPC gain positive")
  (assert (tensor-allclose? vowel recon 1e-4 1e-4) "LPC residual -> synthesize exact round-trip")
  (assert (and (>= (length forms) 2)
               (< (abs (- (car forms) 700.0)) 80.0)
               (< (abs (- (cadr forms) 1800.0)) 120.0))
          "LPC formant tracker recovers synthetic 700 Hz and 1800 Hz formants"))

;; 7. YIN Pitch Detection, TD-PSOLA, Phase Vocoder & Pitch Shifting
(let* ((saw220 (audio-sawtooth 220.0 0.4 sr 0.8))
       ;; YIN on 220 Hz sawtooth
       (yin220 (car (audio-yin-pitch (saw220 [1000:3000]) sr 80.0 600.0))))
  (assert-near yin220 220.0 1.5 "YIN detects 220 Hz sawtooth accurately")

  ;; TD-PSOLA pitch shift up by +7 semitones (220 * 2^(7/12) = 329.63 Hz), same duration!
  (let* ((up7   (audio-pitch-shift saw220 sr 7.0 'psola))
         (f0-up (car (audio-yin-pitch (up7 [1000:3500]) sr 100.0 700.0))))
    (assert-equal (up7 'numel) (saw220 'numel) "PSOLA pitch shift preserves duration")
    (assert-near f0-up 329.63 5.0 "PSOLA shifts 220 Hz up +7 semitones to ~330 Hz"))

  ;; TD-PSOLA time stretch 1.5x keeping 220 Hz pitch!
  (let* ((slow    (audio-time-stretch saw220 sr 1.5 'psola))
         (f0-slow (car (audio-yin-pitch (slow [2000:5000]) sr 100.0 600.0))))
    (assert-equal (slow 'numel) (inexact->exact (round (* 1.5 (saw220 'numel))))
                  "PSOLA time stretch 1.5x length")
    (assert-near f0-slow 220.0 3.0 "PSOLA time stretch preserves 220 Hz pitch"))

  ;; Phase Vocoder pitch shift down by -5 semitones (440 * 2^(-5/12) = 329.63 Hz)
  (let* ((s440  (audio-sine 440.0 0.4 sr 0.8))
         (dn5   (audio-pitch-shift s440 sr -5.0 'phase-vocoder))
         (f0-dn (car (audio-yin-pitch (dn5 [1500:4500]) sr 100.0 700.0))))
    (assert-equal (dn5 'numel) (s440 'numel) "Phase vocoder pitch shift preserves duration")
    (assert-near f0-dn 329.63 8.0 "Phase vocoder shifts 440 Hz down -5 semitones to ~330 Hz")))

;; 8. Classic Audio Effects (Delay, Reverb, Compressor)
(let* ((sig (audio-sine 440.0 0.25 sr 0.8))
       (dly (audio-delay sig sr 0.05 0.4 0.5))
       (rev (audio-reverb sig sr 0.75 0.3 0.4))
       (cmp (audio-compressor sig sr -18.0 4.0)))
  (assert-equal (dly 'shape) '(4000) "audio-delay shape")
  (assert-equal (rev 'shape) '(4000) "audio-reverb shape")
  (assert-equal (cmp 'shape) '(4000) "audio-compressor shape")
  (assert (< (audio-rms (cmp [1500:4000])) (audio-rms (sig [1500:4000])))
          "compressor attenuates signal above threshold"))

(println "PASS: test_audio.scm")
