# Neural Music Systems in LiTorch (`packages/neural_synth`, `packages/jazz_composer` & `packages/jazz_chords`)

LiTorch includes three composable deep learning music packages running natively on Intel Arc `xpu`, NVIDIA `cuda`, Apple Silicon `mps`, or `cpu`:

1. **Causal À Trous ConvNet Neural Synthesizer** ([packages/neural_synth](../packages/neural_synth/init.scm))
2. **Bebop & Hardbop Piano-Roll Jazz Composition System** ([packages/jazz_composer](../packages/jazz_composer/init.scm)) + **Meta Hybrid Demucs & MIDI Extractor** ([scripts/extract_jazz_pianoroll.py](../scripts/extract_jazz_pianoroll.py))
3. **Jazz Chord Progressions Corpus Dataset & Causal Transformer Predictor** ([packages/jazz_chords](../packages/jazz_chords/init.scm)) + **Dataset Builder** ([scripts/build_jazz_chords_dataset.py](../scripts/build_jazz_chords_dataset.py))

All three packages plug directly into one another: `JazzChordPredictor` generates new chord charts (`tokens->chart`), `JazzPianoRollPredictor` composes 3-track bebop/hardbop piano rolls over those changes, and `NeuralSynth` renders the solo horn, Rhodes EP, and upright bass straight to audio.

---

## 1. Causal À Trous ConvNet Neural Synthesizer (`packages/neural_synth`)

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
./litorch examples/neural_synth/neural_synth_demo.scm --steps 150 --play

# Fine-tune directly on a real solo instrument WAV recording
./litorch examples/neural_synth/neural_synth_demo.scm --train-wav my_sax.wav --steps 200 --play

# Play the trained NeuralSynth live from a USB MIDI keyboard (PipeWire/ALSA)
./litorch examples/neural_synth/neural_synth_demo.scm --load checkpoints/neural_synth --midi
```

---

## 2. Bebop & Hardbop Jazz Composition System (`packages/jazz_composer`)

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
Use [scripts/extract_jazz_pianoroll.py](../scripts/extract_jazz_pianoroll.py) to build a custom training corpus from real jazz audio recordings (`.wav`, `.flac`, `.mp3`) or MIDI files (`.mid`):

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
./litorch examples/jazz_composer/jazz_composer_demo.scm --standard "Confirmation" --play

# Compose over Giant Steps with Muted Trumpet solo
./litorch examples/jazz_composer/jazz_composer_demo.scm --standard "Giant Steps" --solo-inst trumpet --play
```

---

## 3. Jazz Chord Progressions Corpus Dataset & Predictor (`packages/jazz_chords`)

Built from Carey Bunks' [Jazz-Chord-Progressions-Corpus](https://github.com/carey-bunks/Jazz-Chord-Progressions-Corpus) (**2,614 jazz standards**, 230,308 bar-aligned tokens, 140-token canonical chord vocabulary, leak-free title-grouped `train`/`val`/`test` splits of 2,237 / 189 / 188 songs).

Load with:
```scheme
(import "jazz_chords")
```

### Rebuild / Convert Raw Corpus
```bash
python3 scripts/build_jazz_chords_dataset.py --raw-dir data/jazz_chords_raw/SongDB --out-dir data/jazz_chords
```

### Dataset Files (`data/jazz_chords/`)
- **Native LibTorch `.pt` tensors** (load in milliseconds via `tensor-load`):
  - `train_tokens.pt`, `val_tokens.pt`, `test_tokens.pt` (`int64` packed bar-delimited token streams)
  - `train_rel_tokens.pt`, `val_rel_tokens.pt`, `test_rel_tokens.pt` (key-normalized to C / Roman-numeral mode)
  - `train_offsets.pt`, `val_offsets.pt`, `test_offsets.pt` (`[N_songs, 3]`: `(start, length, key_pc)`)
  - `transpose_table.pt` (`[12, 140]` O(1) GPU/XPU 12-key transposition augmentation table)
  - `chord_chroma.pt` (`[140, 12]` `float32` pitch-class chroma lookup table)
- **LiTorch S-expression catalogs**: `vocab.scm` (140-token canonical jazz chord vocab), `songs_meta.scm` (all 2,614 song titles, composers, keys, time signatures, bars, splits), and `songs_charts.scm` (beat-annotated charts compatible with `packages/jazz_composer`).

### API Reference (`packages/jazz_chords`)
- **`(JazzChordsDataset [dir="data/jazz_chords"] ['mode 'absolute|'relative] ['device 'cpu])`**:
  - `(ds 'summary)`, `(ds 'to! dev)`
  - `(ds 'sample-batch split batch-size seq-len ['augment-keys? #t] ['device dev])` → `(list bx by)` (`[B, T]` `int64`)
  - `(ds 'transpose-tokens ids-tensor semitones)` — O(1) 12-key transposition on `device`
  - `(ds 'str->token s)` / `(ds 'token->str id)` / `(ds 'encode str-list)` / `(ds 'decode id-list)` — accepts canonical symbols (`"Dm7"`, `"Cmaj7"`) and common aliases (`"FM7"`, `"C#m7"`, `"Fo7"`, `"|"`)
  - `(ds 'format-bars id-list [bars-per-line=4])` — Real Book style 4-bars-per-line formatting
  - `(ds 'tokens->chart id-list [beats-per-bar=4])` — converts any generated progression directly to a beat-annotated `((beats . "Chord") ...)` chart ready for `packages/jazz_composer`
  - `(ds 'find-songs query)` / `(ds 'find-composer query)` / `(ds 'get-song-tokens meta)` / `(ds 'get-song-chart title-query)`
- **`(JazzChordPredictor vocab-size ['block-size 128] ['n-layer 4] ['n-head 4] ['n-embd 192] ['dropout 0.1] ['norm 'rmsnorm] ['mlp 'swiglu] ['device 'cpu])`**:
  - Built on `GPT` with Pre-RMSNorm + SwiGLU blocks and a weight-tied LM head
  - `(model 'loss idx targets)` — cross-entropy training loss
  - `(model 'evaluate ds split ['batches 20] ['batch-size 16] ['seq-len 96])` → `(list mean-loss perplexity top1-acc top5-acc)`
  - `(model 'predict-next ds prompt-tokens [k=8])` → top-`k` `(token-str probability)` predictions
  - `(model 'generate-progression ds prompt-tokens ['max-tokens 96] ['max-bars 32] ['temperature 0.85] ['topk 12])` → autoregressive progression stopping on `<EOS>` or `max-bars`
- **`(jazz-chords-train! model ds ['steps 300] ['batch-size 32] ['seq-len 96] ['lr 3e-3] ['min-lr 3e-4] ['augment-keys? #t] ['log-every 50] ['save-dir #f])`** — AdamW + `CosineLRScheduler` + grad clipping + 12-key augmentation loop.

### Interactive Example & Bridge to `jazz_composer`
```scheme
(import "jazz_chords")
(define dev   (torch-default-device))
(define ds    (JazzChordsDataset "data/jazz_chords" 'mode 'absolute 'device dev))
(define model (JazzChordPredictor (field ds 'vocab-size) 'device dev))

(jazz-chords-train! model ds 'steps 200 'batch-size 32 'augment-keys? #t)
(println (model 'predict-next ds '("<BOS>" "<TS_4_4>" "<BAR>" "Dm7" "<BAR>" "G7" "<BAR>") 5))

;; Generate a new 16-bar progression and convert to a jazz_composer chart!
(define toks  (model 'generate-progression ds '("<BOS>" "<TS_4_4>" "<BAR>" "Dm7" "<BAR>" "G7") 'max-bars 16))
(println (ds 'format-bars toks 4))
(define chart (ds 'tokens->chart toks 4))
```

### Quick Start CLI
```bash
# Train a Causal Transformer (`JazzChordPredictor`) on 2,614 jazz standards with 12-key augmentation
./litorch examples/jazz_chords/jazz_chords_demo.scm --steps 250

# Train in key-invariant (Roman-numeral / transposed-to-C) mode
./litorch examples/jazz_chords/jazz_chords_demo.scm --mode relative --steps 250
```

<!-- doc-nav -->
---

← Previous: [Differentiable Eurorack](modular.md) · [Documentation Index](README.md) · [Examples Catalog](../examples/README.md) →
