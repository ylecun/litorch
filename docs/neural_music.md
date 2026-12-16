# Neural Music Systems in LiTorch (`lib/neural_synth.scm` & `lib/jazz_composer.scm`)

LiTorch includes two composable deep learning music systems running natively on Intel Arc `xpu`, CUDA, or CPU:

1. **Causal À Trous ConvNet Neural Synthesizer** ([lib/neural_synth.scm](file:///home/yann/Projects/litorch/lib/neural_synth.scm))
2. **Bebop & Hardbop Piano-Roll Jazz Composition System** ([lib/jazz_composer.scm](file:///home/yann/Projects/litorch/lib/jazz_composer.scm)) + **Meta Hybrid Demucs & MIDI Extractor** ([scripts/extract_jazz_pianoroll.py](file:///home/yann/Projects/litorch/scripts/extract_jazz_pianoroll.py))

The two systems plug directly into each other so composed bebop/hardbop piano rolls render straight through the trained Neural Synthesizer (Tenor Sax / Muted Trumpet + Rhodes EP + Upright Bass).

---

## 1. Causal À Trous ConvNet Neural Synthesizer (`lib/neural_synth.scm`)

Load with:
```scheme
(import "neural_synth")
```

### Input Representation (`neural-synth-encode-features`)
Every audio sample $t$ is conditioned on four explicit musical control streams:
1. **Pitch & Phase Sine-Cosine Waves**:
   - Instantaneous cumulative phase $\phi(t) = \phi_0 + 2\pi \sum_{\tau \le t} f_0(\tau) / f_s$, encoded as $\sin(h\,\phi(t)), \cos(h\,\phi(t))$ for harmonics $h = 1 \dots H$ (`'n-harmonics`, default `4`).
   - Normalized register pitch encoding $\sin(\pi\,p_{\text{norm}}), \cos(\pi\,p_{\text{norm}})$ so instrument formants scale realistically across registers.
2. **Timbre Parameters**: continuous vector `[B, D_timbre]` (static) or `[B, D_timbre, L]` (smooth real-time timbre morphing!), plus a learnable `TimbreBank` (`Embedding`) for discrete instrument IDs (`0: Tenor Sax`, `1: Muted Trumpet`, `2: Rhodes EP`, `3: Upright Bass`).
3. **Breath / Volume / Expression Control**: $e(t) \in [0, 1]$ (`[B, expr-dim, L]`).
4. **Power-of-Two Onset Positional Encoding**: samples elapsed since note onset $\Delta t(t)$, encoded as
   $$\sin\!\left(\frac{2\pi\,\Delta t(t)}{2^k}\right), \quad \cos\!\left(\frac{2\pi\,\Delta t(t)}{2^k}\right), \quad k \in [k_{\min}, k_{\min} + N_{\text{bands}} - 1]$$
   (default $2^4 = 16$ samples to $2^{15} = 32768$ samples, capturing millisecond attack transients through multi-second sustain/decay).

### Architecture (`CausalAtrousConv1d`, `AtrousBlock`, `NeuralSynth`)
- **Causal Convolutions à Trous**: exponentially dilated 1D convolutions (default `'dilations '(1 2 4 8 16 32 64 128 256 512)`, `'kernel-size 3`, giving an exact receptive field of **2047 samples / 128 ms at 16 kHz** with zero future leakage).
- **WaveNet-Style Gated Residual + Skip Blocks**: `tanh(z_f) * sigmoid(z_g)` with local breath+timbre conditioning injection, variance-preserving residual connections, and multi-scale skip-connection aggregation.
- **Training Loss (`neural-synth-loss`)**: device-aware batched Multi-Scale STFT loss (spectral convergence + log-magnitude L1) + phase-aligned waveform L1.
- **Real-Time Streaming (`NeuralSynthStreamer`)**: maintains continuous phase, onset counter, and causal feature context ring-buffer for click-free chunked synthesis or live ALSA/PipeWire MIDI playability.
- **Real Audio Training (`neural-synth-extract-from-wav`)**: extracts `(f0, breath, onset-samples, waveform)` from any monophonic instrument WAV via YIN pitch tracking (`lib/audio.scm`).

### Quick Start
```bash
# Train multi-timbre NeuralSynth on XPU/CPU & render bebop showcase + timbre morph WAV
./litorch examples/audio/neural_synth_demo.scm --steps 150 --play

# Fine-tune directly on a real solo instrument WAV recording
./litorch examples/audio/neural_synth_demo.scm --train-wav my_sax.wav --steps 200 --play

# Play the trained NeuralSynth live from a USB MIDI keyboard (PipeWire/ALSA)
./litorch examples/audio/neural_synth_demo.scm --load checkpoints/neural_synth --midi
```

---

## 2. Bebop & Hardbop Jazz Composition System (`lib/jazz_composer.scm`)

Load with:
```scheme
(import "jazz_composer")
```

### Piano-Roll Representation & Architecture (`JazzPianoRollPredictor`)
- **3-Track Quantized Piano Roll (`[T, 360]`)**: 5-octave pitch range (`MIDI 36..95`, 60 pitches) across 3 tracks (`solo`, `comp`, `bass`), each with explicit **active** and **onset** channels (`6 × 60 = 360` dims/step) so repeated eighth-note bebop articulations stay crisp.
- **Harmonic & Metrical Conditioning (`[T, 38]`)**: 30-dim chord feature (12 pitch-class chroma + 12 root one-hot + 6 jazz chord qualities: `maj7`, `m7`, `7`/`7b9`, `m7b5`, `dim7`, `m6`) + 8-dim metrical sin/cos encoding (beat, bar, 2-bar, 4-bar phrase).
- **Causal Transformer Predictor**: Pre-RMSNorm + SwiGLU `TransformerBlock` stack trained with track-balanced, numerically stable positive-weighted BCE loss.
- **Built-In Bebop & Hardbop Standards (8 tunes)**: *Bebop Blues in F*, *Bb Rhythm Changes*, *Confirmation*, *Autumn Leaves*, *Blue Bossa*, *Tune Up*, *Giant Steps*, and *Modal Hardbop* — transposed across keys with idiomatic bebop scales, enclosures, rootless voicings, and chromatic walking bass.

### Extracting Real Bebop/Hardbop Recordings via Meta Demucs + Pitch Tracking
Use [scripts/extract_jazz_pianoroll.py](file:///home/yann/Projects/litorch/scripts/extract_jazz_pianoroll.py) to build a custom training corpus from real jazz audio recordings (`.wav`, `.flac`, `.mp3`) or MIDI files (`.mid`):

```bash
# Separate audio with Meta Hybrid Demucs (torchaudio HDEMUCS_HIGH_MUSDB_PLUS),
# track bass (YIN) + horn/piano (CQT + harmonic comb) + jazz chords -> .jazzroll.scm
python3 scripts/extract_jazz_pianoroll.py recordings/parker_track.wav -o data/jazz/ --export-midi parker_transcribed.mid

# Batch-import a folder of jazz MIDI or audio files
python3 scripts/extract_jazz_pianoroll.py path/to/bebop_collection/ -o data/jazz/
```

### End-to-End AI Jazz Quartet (Composer → Neural Synthesizer)
```bash
# Train both models (loading any .jazzroll.scm files in data/jazz/ + built-in standards),
# compose a new chorus over Confirmation, and render through NeuralSynth!
./litorch examples/audio/jazz_composer_demo.scm --standard "Confirmation" --play

# Compose over Giant Steps with Muted Trumpet solo
./litorch examples/audio/jazz_composer_demo.scm --standard "Giant Steps" --solo-inst trumpet --play
```
