# LiTorch Differentiable Eurorack Modular Synthesizer (`packages/modular`)

A composable, **end-to-end differentiable** Eurorack-style modular synthesizer for LiTorch (`packages/modular` + custom C++17 reverse-mode BPTT kernels in `packages/modular/modular_dsp.scm`).

Every module exposes named **audio and control-voltage (CV)** jacks that patch freely inside a `Rack` (supporting 1-to-many mults, automatic summing inputs, learnable cable attenuverters, and feedback loops), streams live to Linux PipeWire/ALSA (`packages/music`), and supports full PyTorch Autograd (`(loss 'backward!)`) through oscillators, wavefolders, filters, ADSR envelopes, CV processors, and delay/reverb effects.

---

## Signal & CV Conventions

All signals flowing across patch cables are 1D `[N]` `float32` PyTorch `Tensor`s:
- **Audio**: `[-1.0, +1.0]`
- **1 V/Oct Pitch CV**: `0.0` = C4 (`261.6256 Hz`), `+1.0` = C5, `1/12` per semitone (`midi->voct`, `voct->hz`, `hz->voct`)
- **Gate / Trigger**: `0.0` (low) / `1.0` (high)
- **Unipolar CV**: `[0.0, 1.0]` (envelopes, `LFO:uni`)
- **Bipolar CV**: `[-1.0, +1.0]` (`LFO:sine`, `NoiseGen`)

---

## Quick Start: Patching a Eurorack Voice

```scheme
(import "modular")

(define rack (Rack 48000))
(rack 'add! 'clk   (Clock 135.0 4.0))
(rack 'add! 'noise (NoiseGen 1.0))
(rack 'add! 'sh    (SampleAndHold))
(rack 'add! 'quant (Quantizer 'minor-pentatonic 0.0))
(rack 'add! 'slew  (SlewLimiter 0.012 0.012))
(rack 'add! 'vco   (VCO 0.0 'saw))
(rack 'add! 'lfo   (LFO 0.6 1.0 'sine))
(rack 'add! 'flt   (LadderFilter 650.0 0.45 1.8))
(rack 'add! 'adsr  (ADSR 0.005 0.14 0.25 0.18))
(rack 'add! 'vca   (VCA 1.0))
(rack 'add! 'rev   (ReverbFX 0.7 0.28))

;; Patch CV & Audio freely (5th arg = attenuverter gain, 6th arg = learnable?)
(rack 'patch! 'noise 'white 'sh    'in     1.0)
(rack 'patch! 'clk   'trig  'sh    'trig   1.0)
(rack 'patch! 'sh    'out   'quant 'in     1.0)
(rack 'patch! 'quant 'out   'slew  'in     1.0)
(rack 'patch! 'slew  'out   'vco   'v/oct  1.0)
(rack 'patch! 'clk   'gate  'adsr  'gate   1.0)
(rack 'patch! 'lfo   'uni   'flt   'cutoff 0.35 #t) ;; learnable cable depth!
(rack 'patch! 'adsr  'out   'flt   'cutoff 0.55)
(rack 'patch! 'vco   'saw   'flt   'in     1.0)
(rack 'patch! 'flt   'out   'vca   'in     1.0)
(rack 'patch! 'adsr  'out   'vca   'cv     1.0)
(rack 'patch! 'vca   'out   'rev   'in     1.0)

;; Render a differentiable PyTorch tensor OR play live via PipeWire/ALSA!
(define y (rack 'render-out 4096 'rev 'out))
;; (rack 'play! 'rev 'out 4.0)
```

---

## Standard Eurorack Module Catalog

### 1. Oscillators & Sound Sources
| Class | Inputs | Outputs | Differentiable Parameters |
|---|---|---|---|
| `VCO` | `'v/oct`, `'fm`, `'pm`, `'pw` | `'out`, `'saw`, `'square`, `'tri`, `'sine`, `'sub` | `'voct`, `'fine`, `'fm-amt`, `'pw` |
| `SuperSaw` | `'v/oct`, `'detune` | `'out` | `'voct`, `'detune` |
| `NoiseGen` | — | `'out`, `'white`, `'pink`, `'red` | `'gain` |
| `KarplusStrong` | `'in`, `'v/oct`, `'feedback` | `'out` | `'voct`, `'feedback`, `'damp` |

### 2. Modulators, Mixers & Waveshapers
| Class | Inputs | Outputs | Differentiable Parameters |
|---|---|---|---|
| `RingMod` | `'x`, `'y`, `'drive` | `'out` | `'drive`, `'mix` |
| `VCA` | `'in`, `'cv` | `'out` | `'gain`, `'bias` |
| `Mixer` | `'in1`..`'in4` | `'out` | `'g1`..`'g4`, `'master` |
| `Wavefolder` | `'in`, `'fold`, `'sym` | `'out` | `'fold`, `'sym`, `'mix` |
| `Crossfader` | `'a`, `'b`, `'cv` | `'out` | `'pos` |

### 3. Differentiable Filters (Exact C++17 Reverse-Mode BPTT)
Filter cutoffs are parameterized logarithmically in V/Oct (`'cutoff-voct`) so `Adam` optimizes smoothly across octaves (`(flt 'cutoff-hz)` reads Hz).

| Class | Inputs | Outputs | Differentiable Parameters |
|---|---|---|---|
| `SVF` | `'in`, `'cutoff`, `'res` | `'out`, `'lp`, `'bp`, `'hp`, `'notch` | `'cutoff-voct`, `'q` |
| `LadderFilter` | `'in`, `'cutoff`, `'res`, `'drive` | `'out` | `'cutoff-voct`, `'res`, `'drive` |
| `OnePoleFilter` | `'in`, `'cutoff` | `'out`, `'lp`, `'hp` | `'cutoff-voct` |
| `CombFilter` | `'in`, `'delay`, `'feedback` | `'out` | `'delay-ms`, `'feedback`, `'mix` |

### 4. Envelopes & LFOs
| Class | Inputs | Outputs | Differentiable Parameters |
|---|---|---|---|
| `LFO` | `'rate`, `'fm` | `'out`, `'sine`, `'tri`, `'saw`, `'square`, `'uni` | `'rate`, `'depth` |
| `ADSR` | `'gate`, `'attack`, `'decay`, `'sustain`, `'release` | `'out`, `'inv` | `'attack`, `'decay`, `'sustain`, `'release` |
| `SlewLimiter` | `'in`, `'rise`, `'fall` | `'out` | `'rise`, `'fall` |

### 5. Control Voltage (CV) Processors
| Class | Inputs | Outputs | Notes |
|---|---|---|---|
| `Quantizer` | `'in` | `'out`, `'trig` | Musical scale quantizer (`'major`, `'minor`, `'pentatonic`, `'minor-pentatonic`, `'dorian`, `'blues`, etc.) using **Straight-Through Estimator (STE)** so gradients pass cleanly. |
| `SampleAndHold` | `'in`, `'trig` | `'out` | Latches `'in` on rising edge of `'trig`; exact BPTT routes gradients from all held samples back to the latched sample (`diff-sh`). |
| `Attenuverter` | `'in`, `'scale`, `'offset` | `'out`, `'inv` | Learnable `'scale` and `'offset`. |
| `Clock` | — | `'out`, `'trig`, `'gate`, `'ramp`, `'div2`, `'div4` | Tempo master clock (`bpm`, `subdiv`). |
| `StepSequencer` | `'trig` | `'out`, `'cv`, `'gate` | Learnable `'steps` CV vector! |
| `MidiToCV` | — | `'v/oct`, `'gate`, `'vel`, `'mod`, `'bend` | Bridges live ALSA/PipeWire MIDI (`MidiPort`) into Eurorack CV. |

### 6. Differentiable Audio Effects
| Class | Inputs | Outputs | Differentiable Parameters |
|---|---|---|---|
| `DelayFX` | `'in`, `'time`, `'feedback`, `'mix` | `'out` | `'time-ms`, `'feedback`, `'mix` |
| `ChorusFX` | `'in`, `'rate`, `'depth`, `'mix` | `'out` | `'rate`, `'depth`, `'mix` |
| `OverdriveFX` | `'in`, `'drive`, `'mix` | `'out` | `'drive`, `'asym`, `'mix` |
| `ReverbFX` | `'in`, `'decay`, `'mix` | `'out` | `'decay`, `'mix` |

---

## Differentiable Sound Matching (DDSP)

```scheme
(define opt (optim-adam (rack 'parameters) 0.07))
(for* (step 0 60)
  (rack 'reset!)
  (optim-zero-grad! opt)
  (let* ((pred (rack 'render-out 2048 'vca 'out ext-inputs))
         (loss (multi-scale-stft-loss pred target-audio)))
    (loss 'backward!)
    (optim-step! opt)))
```

Run the full generative + differentiable sound-matching demo, or launch the interactive **VCS3 / Arturia MatrixBrute Pin Matrix GUI**:
```bash
./litorch examples/music-audio/modular_demo.scm          # generative patch + differentiable sound matching
./litorch examples/music-audio/modular_demo.scm --play   # hear the generative patch via PipeWire/ALSA
./litorch examples/music-audio/modular_demo.scm --midi   # play live via ALSA/PipeWire MIDI-to-CV
./litorch examples/music-audio/modular_matrix_gui.scm    # Qt 6 VCS3 / MatrixBrute 12x14 bipolar pin-matrix GUI
```

<!-- doc-nav -->
---

← Previous: [Real-Time Audio & MIDI](music.md) · [Documentation Index](README.md) · Next: [Neural Music & Jazz](neural_music.md) →
