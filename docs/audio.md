# Audio & Speech Processing Library (`lib/audio.scm`)

LiTorch ships with a comprehensive audio and speech DSP library in [lib/audio.scm](../lib/audio.scm), combining vectorized PyTorch tensor transforms (`nn-conv1d`, `tensor-unfold`, `fft-rfft`/`irfft`, `tensor-polar`/`angle`) with compiled native C++17 kernels (`define-native-module`) for sequential recurrences (IIR/biquads, Levinson-Durbin LPC, TD-PSOLA, COLA overlap-add, Schroeder reverb, and dependency-free binary WAV I/O).

Load it with:
```scheme
(import "audio")
```

---

## API Reference

### 1. WAV I/O, Playback & Signal Utilities
- `(audio-load path)` → `(list waveform sample-rate)` (`float32` in `[-1, 1]`, `[N]` mono or `[C, N]` multi-channel; supports 8/16-bit PCM & 32-bit float WAV)
- `(audio-save! sig sr path)` — write 16-bit PCM WAV file
- `(audio-play sig sr)` — play via `afplay` (macOS), `paplay`, or `aplay` (Linux)
- `(audio-record dur-sec [sr=16000] [channels=1] [device=#f])` — record from microphone into a `float32` tensor via native CoreAudio (`AudioQueueNewInput` on macOS, zero external CLI dependencies) or `parec`/`arecord` (Linux)
- `(audio-capture-start [sr=16000] [channels=1] [device="default"])`, `(audio-capture-read cap)`, `(audio-capture-alive? cap)`, `(audio-capture-stop! cap)` — non-blocking streaming microphone capture for live GUIs & real-time DSP
- `(audio-input-devices)` — discover available microphones and monitor sources as `(device-id . label)` pairs (CoreAudio on macOS, PipeWire/PulseAudio on Linux)
- `(audio-read-pcm-s16 path [byte-offset=0] [channels=1])` — compiled native C++17 streaming raw `s16le` PCM reader for live capture UIs
- `(audio-to-mono x)`, `(audio-normalize x [peak=0.95])`, `(audio-rms x)`, `(audio-db x [eps])`, `(audio-from-db db)`, `(audio-zcr x)`
- `(audio-preemphasis x [coef=0.97])`, `(audio-deemphasis x [coef=0.97])`, `(audio-resample x orig-sr new-sr)`

### 2. Synthesis & Test Signals
- `(audio-sine freq dur sr [amp] [phase])`, `(audio-chirp f0 f1 dur sr ['linear | 'log])`
- `(audio-sawtooth freq dur sr [amp])`, `(audio-pulse-train freq dur sr [amp])`
- `(audio-white-noise dur sr [amp])`, `(audio-pink-noise dur sr [amp])`, `(audio-adsr n sr a d s r)`

### 3. Windows & Framing
- `(audio-window n [kind='hann ('hamming/'blackman/'bartlett/'rect)] [device])`
- `(audio-frame x win-len hop-len [center?=#t])` — zero-copy strided `[T, win-len]` via `tensor-unfold`
- `(audio-overlap-add frames win hop [out-len])` — compiled COLA overlap-add synthesis

### 4. Digital Filters (FIR, IIR & RBJ Biquads)
- **General IIR**: `(audio-lfilter b a x)` (Direct Form II Transposed in native C++), `(audio-filtfilt b a x)` (zero-phase forward-backward), `(audio-freqz b a sr [nfft])`
- **Windowed-Sinc FIR**: `(audio-fir-lowpass taps fc sr [win])`, `(audio-fir-highpass ...)`, `(audio-fir-bandpass taps flo fhi sr [win])`, `(audio-fir-filter h x)` (vectorized `nn-conv1d`)
- **RBJ Biquad Designers** → `(list b a)`:
  `audio-biquad-lowpass`, `audio-biquad-highpass`, `audio-biquad-bandpass`, `audio-biquad-notch`, `audio-biquad-peaking`, `audio-biquad-lowshelf`, `audio-biquad-highshelf`, `audio-biquad-allpass`
- **Convenience Wrappers**: `audio-lowpass`, `audio-highpass`, `audio-bandpass`, `audio-notch`, `audio-peaking-eq`

### 5. STFT, Mel Spectrogram, MFCC & Time-Domain Constant-Q Transform
- **STFT / ISTFT**: `(audio-stft x [nfft=1024] [hop=256] [win='hann] [center?=#t])`, `(audio-istft spec [hop] [win] [length] [center?])`, `(audio-spectrogram x [nfft] [hop] ['mag | 'power | 'db])`
- **Mel & MFCC**: `(audio-hz->mel hz)`, `(audio-mel->hz mel)`, `(audio-mel-filterbank sr nfft n-mels [fmin fmax])`, `(audio-mel-spectrogram x sr ...)`, `(audio-mfcc x sr [n-mfcc=13] ...)`
- **Time-Domain Constant-Q Transform (CQT)** (vectorized complex Morlet/Hann FIR filterbank via `nn-conv1d`, differentiable & XPU-capable):
  - `(audio-cqt-freqs fmin n-bins [bins-per-octave=12])`
  - `(audio-cqt-kernels sr fmin n-bins [bins-per-octave=12] [q-scale=1.0] [device='cpu])`
  - `(audio-cqt-time x sr [fmin=65.41] [n-bins=60] [bins-per-octave=12] [hop=256] [q-scale=1.0])` (alias `audio-cqt`) → complex `[n-bins, T]`
  - `(audio-cqt-magnitude x sr ... ['db])`
  - `(audio-icqt-time cqt-spec sr [fmin] [bins-per-octave] [hop] [q-scale])`

### 6. Cepstrum & Homomorphic Processing
- `(audio-real-cepstrum x [nfft])`, `(audio-power-cepstrum x [nfft])`, `(audio-complex-cepstrum x [nfft])`
- `(audio-unwrap-phase phase [dim=-1])`
- `(audio-cepstral-lifter ceps cutoff ['low | 'high])`, `(audio-cepstral-envelope x cutoff [nfft])`, `(audio-cepstral-pitch x sr [fmin=60] [fmax=500])`

### 7. Linear Predictive Coding (LPC)
- `(audio-autocorr x [max-lag])` (FFT Wiener-Khinchin autocorrelation)
- `(audio-lpc x order)` → `(list a-coeffs gain reflection-coeffs)` via compiled Levinson-Durbin recursion
- `(audio-lpc-residual x a-coeffs)` (inverse filter $A(z)$)
- `(audio-lpc-synthesize excitation a-coeffs [gain=1.0])` (all-pole synthesis $G / A(z)$)
- `(audio-lpc-spectrum a-coeffs gain sr [nfft])`, `(audio-lpc-formants a-coeffs sr [n-formants=4] [nfft=2048])`

### 8. Pitch Tracking (YIN), TD-PSOLA, Phase Vocoder & Pitch Shifting
- `(audio-yin-pitch frame sr [fmin=60] [fmax=600] [threshold=0.15])` → `(list f0-hz aperiodicity)`
- `(audio-pitch-track x sr [win-len=1024] [hop=256] [fmin=60] [fmax=600])` → `[T]` F0 contour
- `(audio-pitch-marks x sr [fmin] [fmax] [f0-hint])` — pitch-synchronous GCI/epoch marks
- `(audio-psola x sr pitch-ratio [time-ratio=1.0] [fmin] [fmax] [f0-hint])` — compiled Time-Domain PSOLA (preserves formants!)
- `(audio-phase-vocoder x rate [nfft=1024] [hop=256])`
- `(audio-time-stretch x sr time-ratio ['phase-vocoder | 'psola])`
- `(audio-pitch-shift x sr semitones ['psola | 'phase-vocoder | 'resample])`

### 9. Audio Effects
- `(audio-delay x sr delay-sec [feedback=0.4] [mix=0.4])`
- `(audio-reverb x sr [room-size=0.75] [damping=0.3] [mix=0.35])` (Schroeder 4-comb + 2-allpass reverb)
- `(audio-compressor x sr [thresh-db=-18.0] [ratio=4.0] [attack-ms=10.0] [release-ms=100.0])`

---

## Example
```scheme
(import "audio")

(define sr 16000)
(define sig (audio-sawtooth 220.0 0.5 sr))

;; Time-domain Constant-Q Transform (A2=110 Hz, 48 semitone bins)
(define cqt (audio-cqt-time sig sr 110.0 48 12 256))

;; LPC analysis -> residual -> formant extraction
(define lpc (audio-lpc sig 16))
(define formants (audio-lpc-formants (car lpc) sr))

;; Shift pitch up +7 semitones (perfect fifth) via TD-PSOLA preserving formants & duration
(define shifted (audio-pitch-shift sig sr 7.0 'psola))
(audio-save! shifted sr "shifted.wav")
```

## Interactive Demos & Automated Tests
Run the interactive Qt 6 demos (DSP analyzer or live microphone capture + playback studio):
```bash
./litorch examples/audio/audio_demo.scm
./litorch examples/audio/audio_capture_gui_demo.scm
```

Run the full audio & speech DSP test suite (WAV I/O, biquads, STFT/ISTFT, Mel/MFCC, CQT, Cepstrum, LPC, YIN, TD-PSOLA, and Phase Vocoder):
```bash
./litorch tests/test_audio.scm
```

<!-- doc-nav -->
---

← Previous: [Camera & FFmpeg Video I/O](video.md) · [Documentation Index](README.md) · Next: [Remote Interpreters & RPC](remote.md) →
