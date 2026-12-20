# Real-Time Music Systems Interface — Audio & MIDI (`packages/music`)

LiTorch provides a low-latency cross-platform audio & MIDI interface wrapped in OOP Scheme by [packages/music](../packages/music/init.scm), automatically dispatching by `(os-platform)`:
- **Linux**: PipeWire / ALSA PCM + ALSA Sequencer MIDI ([src/music_linux.cpp](../src/music_linux.cpp) → `build/liblitorch_music.so`)
- **macOS**: CoreAudio + CoreMIDI ([src/music_macos.cpp](../src/music_macos.cpp) → `build/liblitorch_music_macos.so`)

Load it with:
```scheme
(import "music")
```

## Platform Backends: PipeWire/ALSA (Linux) & CoreAudio/CoreMIDI (macOS)
On modern Linux desktops (running **PipeWire** + WirePlumber), targeting **ALSA PCM** (`"default"` / `"pipewire"`) and **ALSA Sequencer (`snd_seq`)** gives low latency and zero extra dependencies. On **macOS**, `packages/music` automatically loads the native **CoreAudio** (`AudioUnit` / `HAL`) and **CoreMIDI** backend—built automatically by `bash scripts/setup_macos.sh`—exposing the exact same `AudioOut`, `AudioIn`, `MidiPort`, and `PolySynth` API.
- **Native PipeWire integration**: `"default"` / `"pipewire"` PCM streams directly into PipeWire in 32-bit float (`FLOAT_LE`) with configurable period latency (e.g. 256 frames ≈ 5.3 ms at 48 kHz), and virtual ALSA Sequencer ports (`LiTorch`) automatically appear in **PipeWire / `qpwgraph`**, **`aconnect`**, DAWs (Ardour, Reaper, Bitwig), softsynths (FluidSynth, Vital, Surge XT, Yoshimi), and USB MIDI controllers (including PipeWire's MIDI 2.0/UMP bridge).
- **Bare-metal fallback**: works without any sound server directly on hardware (`"hw:0,0"`) or `"null"` for headless CI/testing.
- **Zero-callback GC safety**: uses a C++ background ring buffer (`AudioOut` async mode) or chunked streaming so Scheme's single-threaded refcounted GC never runs inside a hard real-time audio callback thread.

---

## API Reference

### 1. Device & Port Discovery
- `(music-audio-devices)` → list of `(name direction description)` ALSA/PipeWire PCM devices
- `(music-midi-ports)` → list of `(client-id port-id client-name port-name can-read? can-write?)`
- `(music-print-devices)` — pretty-print all audio devices and MIDI ports
- `(music-find-midi-port substr ['any | 'in | 'out])`

### 2. Real-Time Audio Streaming (`AudioOut` & `AudioIn`)
- `(AudioOut [device="default"] [sr=48000] [channels=2] [period=256] [async?=#f])`
  - `(out 'write! tensor)` / `(out 'push! tensor)` — stream 1D `[N]` (auto mono→stereo) or 2D `[C, N]` `float32` PyTorch tensor
  - `(out 'queued-frames)`, `(out 'sample-rate)`, `(out 'num-channels)`, `(out 'period-size)`, `(out 'latency-ms)`
  - `(out 'drain!)`, `(out 'close!)`
- `(AudioIn [device="default"] [sr=48000] [channels=1] [period=256])`
  - `(in 'read num-frames)` → returns `[N]` or `[C, N]` `float32` PyTorch tensor ready for `lib/audio.scm` (STFT, CQT, YIN, LPC, neural nets)
  - `(in 'sample-rate)`, `(in 'num-channels)`, `(in 'close!)`

### 3. ALSA Sequencer / PipeWire MIDI (`MidiPort`, `MidiOut`, `MidiIn`)
- `(MidiPort [client-name="LiTorch"] [port-name="MIDI"] [in?=#t] [out?=#t])` (plus `MidiOut`, `MidiIn`)
- **Patching**: `(m 'address)`, `(m 'connect-to! client port)`, `(m 'connect-from! client port)`, `(m 'disconnect-to! ...)`, `(m 'disconnect-from! ...)` (also accepts another `MidiPort` object directly!)
- **Sending** (note argument accepts integer `0..127` or symbol like `'A4`, `'C#4`, `'Bb3`):
  - `(m 'note-on! ch note [vel=100])`, `(m 'note-off! ch note [vel=0])`
  - `(m 'cc! ch controller value)`, `(m 'program-change! ch program)`
  - `(m 'pitch-bend! ch value)` (`-8192..+8191`), `(m 'aftertouch! ch pressure)`
  - `(m 'sysex! byte-list)`, `(m 'clock!)`, `(m 'start!)`, `(m 'stop!)`, `(m 'continue!)`, `(m 'all-notes-off! [ch])`
- **Receiving**:
  - `(m 'poll)` — non-blocking list of all queued MIDI events: `(note-on ch note vel)`, `(note-off ch note vel)`, `(cc ch param val)`, `(program-change ch val)`, `(pitch-bend ch val)`, `(aftertouch ch val)`, `(poly-pressure ch note val)`, `(clock)`, `(start)`, `(stop)`, `(continue)`, `(sysex bytes)`
  - `(m 'read [timeout-ms=1000])` — wait for next event (or `'()` on timeout)

### 4. Music Theory & Polyphonic Tensor Synth
- `(midi->hz note)`, `(hz->midi hz)`, `(note->midi 'A4)` → `69`, `(midi->note 69)` → `'A4`
- `(music-scale root [kind='major] [octaves=1])`, `(music-chord root [quality='maj])`
- `(PolySynth [sr=48000] [waveform='saw ('sine/'square/'triangle)])` — live polyphonic PyTorch tensor synthesizer with `'note-on!`, `'note-off!`, `'handle-midi!`, and `(synth 'render n-frames)`

---

## Example
Run the included polyphonic synth + MIDI demo ([examples/music-audio/music_synth_demo.scm](../examples/music-audio/music_synth_demo.scm)):
```bash
./litorch examples/music-audio/music_synth_demo.scm            # plays Am7 -> Dm7 -> G7 -> Cmaj7 via PipeWire/ALSA & MIDI
./litorch examples/music-audio/music_synth_demo.scm --midi-in  # play live from any USB MIDI keyboard (patch in qpwgraph/aconnect)
```

<!-- doc-nav -->
---

← Previous: [raylib 5.5 Game Engine](raylib.md) · [Documentation Index](README.md) · Next: [Differentiable Eurorack](modular.md) →
