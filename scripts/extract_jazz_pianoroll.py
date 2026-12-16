#!/usr/bin/env python3
"""
scripts/extract_jazz_pianoroll.py — Audio (Meta Demucs + CQT/YIN) & MIDI -> LiTorch Jazz Piano-Roll Extractor

Extracts quantized 3-track (solo, comp, bass) piano-roll + jazz chord progressions
from either:
  1. Audio recordings (.wav, .flac, .mp3, .ogg, .m4a) via:
       - Meta's Hybrid Demucs (`torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS`, or `demucs` CLI)
         separating tracks into `drums`, `bass`, `other` (piano/horns), `vocals`
       - YIN autocorrelation pitch tracking on the `bass` stem (walking bass)
       - Constant-Q Transform (CQT) + harmonic comb pitch tracking on `other`/`vocals`
         (melody/horn solo + polyphonic piano comping)
       - Beat/tempo estimation + jazz chord template matching (maj7, m7, 7, m7b5, dim7)
  2. Standard MIDI files (.mid, .midi) via `mido`

Outputs:
  - LiTorch `.jazzroll.scm` S-expression files directly loadable by `lib/jazz_composer.scm`
  - Optional reconstructed `.mid` file (`--export-midi`) for auditioning transcriptions

Examples:
  python3 scripts/extract_jazz_pianoroll.py song.wav -o data/jazz/song.jazzroll.scm --export-midi song_transcribed.mid
  python3 scripts/extract_jazz_pianoroll.py path/to/jazz_midis/ -o data/jazz/
  python3 scripts/extract_jazz_pianoroll.py solo.wav --no-demucs --bpm 180 -o data/jazz/solo.jazzroll.scm
"""

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as spsig

NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Jazz chord pitch-class templates (relative semitones from root)
CHORD_TEMPLATES: Dict[str, List[int]] = {
    "maj7": [0, 4, 7, 11],
    "m7":   [0, 3, 7, 10],
    "7":    [0, 4, 7, 10],
    "m7b5": [0, 3, 6, 10],
    "dim7": [0, 3, 6, 9],
}


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def hz_to_midi(hz: float) -> float:
    if hz <= 1.0:
        return 0.0
    return 69.0 + 12.0 * math.log2(hz / 440.0)


# ==================== Audio Loading & Meta Hybrid Demucs ====================

def load_audio_stereo(path: str, target_sr: int = 44100) -> Tuple[np.ndarray, int]:
    """Load audio file as float32 stereo [2, N] at target_sr."""
    ext = Path(path).suffix.lower()
    if ext == ".wav":
        sr, data = wavfile.read(path)
        if data.dtype == np.int16:
            x = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            x = data.astype(np.float32) / 2147483648.0
        elif data.dtype == np.uint8:
            x = (data.astype(np.float32) - 128.0) / 128.0
        else:
            x = data.astype(np.float32)
        if x.ndim == 1:
            x = np.stack([x, x], axis=0)
        else:
            x = x.T
            if x.shape[0] == 1:
                x = np.concatenate([x, x], axis=0)
            elif x.shape[0] > 2:
                x = x[:2]
    else:
        import torchaudio
        wav, sr = torchaudio.load(path)
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        elif wav.shape[0] > 2:
            wav = wav[:2]
        x = wav.numpy().astype(np.float32)

    if sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        x = np.stack([spsig.resample_poly(x[c], up, down) for c in range(2)], axis=0).astype(np.float32)
        sr = target_sr
    return x, sr


def separate_with_hdemucs(stereo: np.ndarray, sr: int, device: str = "auto",
                          segment_sec: float = 10.0, overlap: float = 0.15) -> Dict[str, np.ndarray]:
    """Separate stereo [2, N] audio into {'drums', 'bass', 'other', 'vocals'} using Meta's Hybrid Demucs."""
    import torch
    import torchaudio

    if device == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            dev = torch.device("xpu")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    print(f"  [Demucs] Loading Meta HDEMUCS_HIGH_MUSDB_PLUS on {dev}...", flush=True)
    bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
    model = bundle.get_model().to(dev)
    model.eval()
    target_sr = bundle.sample_rate
    if sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        stereo = np.stack(
            [spsig.resample_poly(stereo[c], target_sr // g, sr // g) for c in range(2)], axis=0
        ).astype(np.float32)
        sr = target_sr

    mix = torch.from_numpy(stereo).unsqueeze(0)  # [1, 2, N]
    ref = mix.mean(dim=1, keepdim=True)
    mix_mean = ref.mean()
    mix_std = ref.std() + 1e-6
    mix_norm = (mix - mix_mean) / mix_std

    n_samples = mix_norm.shape[-1]
    seg_len = int(segment_sec * sr)
    stride = int(seg_len * (1.0 - overlap))
    out = torch.zeros((1, 4, 2, n_samples), dtype=torch.float32)
    weight = torch.zeros((1, 1, 1, n_samples), dtype=torch.float32)

    # Smooth triangular fade window for overlap-add
    win = torch.linspace(0.0, 1.0, seg_len // 2)
    win = torch.cat([win, win.flip(0)])
    if len(win) < seg_len:
        win = torch.cat([win, torch.ones(seg_len - len(win))])
    win = win.clamp(min=1e-3).view(1, 1, 1, seg_len)

    with torch.no_grad():
        for start in range(0, n_samples, stride):
            end = min(start + seg_len, n_samples)
            chunk = mix_norm[:, :, start:end]
            pad = seg_len - chunk.shape[-1]
            if pad > 0:
                chunk = torch.nn.functional.pad(chunk, (0, pad))
            pred = model(chunk.to(dev)).cpu()
            pred = pred[:, :, :, : end - start]
            w = win[:, :, :, : end - start]
            out[:, :, :, start:end] += pred * w
            weight[:, :, :, start:end] += w
            if end >= n_samples:
                break

    out = (out / weight.clamp(min=1e-6)) * mix_std + mix_mean
    stems_names = ["drums", "bass", "other", "vocals"]
    stems = {}
    for idx, name in enumerate(stems_names):
        stems[name] = out[0, idx].mean(dim=0).numpy().astype(np.float32)
    return stems


# ==================== Pitch Tracking & CQT Polyphonic Transcription ====================

def yin_pitch_frame(frame: np.ndarray, sr: int, fmin: float = 38.0, fmax: float = 280.0,
                    thresh: float = 0.16) -> Tuple[float, float]:
    """Fast vectorized YIN F0 estimator for a monophonic frame (e.g. upright bass)."""
    n = len(frame)
    max_lag = min(n // 2, int(sr / fmin))
    min_lag = max(2, int(sr / fmax))
    if max_lag <= min_lag:
        return 0.0, 1.0

    # FFT autocorrelation for fast difference function
    nfft = 1 << (2 * n - 1).bit_length()
    F = np.fft.rfft(frame, n=nfft)
    ac = np.fft.irfft(F * np.conj(F), n=nfft)[:max_lag + 1]
    sq = frame * frame
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    lags = np.arange(max_lag + 1)
    # d(tau) = sum_{j=0}^{W-1} (x_j - x_{j+tau})^2
    W = n - max_lag
    if W <= 4:
        return 0.0, 1.0
    e0 = csum[W]
    e_tau = csum[lags + W] - csum[lags]
    # Recompute exact cross-term over window W
    x0 = frame[:W]
    F0 = np.fft.rfft(x0, n=nfft)
    Fx = np.fft.rfft(frame, n=nfft)
    cross = np.fft.irfft(np.conj(F0) * Fx, n=nfft)[:max_lag + 1]
    d = np.maximum(0.0, e0 + e_tau - 2.0 * cross)

    cmnd = np.ones_like(d)
    running = np.cumsum(d[1:])
    cmnd[1:] = d[1:] * np.arange(1, max_lag + 1) / np.maximum(running, 1e-12)

    sub = cmnd[min_lag:max_lag]
    below = np.where(sub < thresh)[0]
    if len(below) > 0:
        idx = below[0]
        while idx + 1 < len(sub) and sub[idx + 1] < sub[idx]:
            idx += 1
        tau = min_lag + idx
    else:
        tau = min_lag + int(np.argmin(sub))

    aper = float(cmnd[tau])
    if aper > 0.42:
        return 0.0, aper
    # Parabolic interpolation
    if 1 <= tau < max_lag:
        a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        denom = a - 2.0 * b + c
        if abs(denom) > 1e-12:
            tau = tau + 0.5 * (a - c) / denom
    return float(sr / tau), aper


def compute_cqt_pianoroll(sig: np.ndarray, sr: int, hop: int = 512,
                          pitch_min: int = 36, pitch_max: int = 95,
                          q_scale: float = 1.0) -> np.ndarray:
    """Compute semitone CQT magnitude [n_pitches, n_frames] via vectorized FFT/time-domain kernels."""
    n_pitches = pitch_max - pitch_min + 1
    n_frames = max(1, len(sig) // hop)
    spec = np.zeros((n_pitches, n_frames), dtype=np.float32)

    # Downsample to 16 kHz for fast CQT computation (covers up to 8 kHz > MIDI 95 harmonics)
    work_sr = 16000
    if sr != work_sr:
        g = math.gcd(int(sr), work_sr)
        x = spsig.resample_poly(sig, work_sr // g, sr // g).astype(np.float32)
        work_hop = max(1, int(round(hop * work_sr / sr)))
    else:
        x = sig.astype(np.float32)
        work_hop = hop

    n_frames = max(1, (len(x) + work_hop - 1) // work_hop)
    spec = np.zeros((n_pitches, n_frames), dtype=np.float32)

    Q = q_scale / (2.0 ** (1.0 / 12.0) - 1.0)
    for idx in range(n_pitches):
        midi = pitch_min + idx
        fk = midi_to_hz(midi)
        if fk >= work_sr * 0.48:
            continue
        nk = int(math.ceil(Q * work_sr / fk))
        nk = min(nk, max(256, work_sr))
        t = np.arange(nk, dtype=np.float32) - 0.5 * nk
        win = np.hanning(nk).astype(np.float32)
        win /= (np.sum(win) + 1e-8)
        ang = 2.0 * math.pi * fk * t / work_sr
        k_cos = win * np.cos(ang)
        k_sin = win * np.sin(ang)
        re = spsig.fftconvolve(x, k_cos[::-1], mode="same")[::work_hop]
        im = spsig.fftconvolve(x, k_sin[::-1], mode="same")[::work_hop]
        mag = np.sqrt(re * re + im * im + 1e-12)
        m_len = min(n_frames, len(mag))
        spec[idx, :m_len] = mag[:m_len]

    # Harmonic comb sharpening: suppress false octave (+12) and 12th (+19) overtone detections
    cleaned = spec.copy()
    for p in range(n_pitches):
        if p + 12 < n_pitches:
            cleaned[p + 12] = np.maximum(0.0, cleaned[p + 12] - 0.35 * spec[p])
        if p + 19 < n_pitches:
            cleaned[p + 19] = np.maximum(0.0, cleaned[p + 19] - 0.22 * spec[p])
    return cleaned


def estimate_bpm(sig: np.ndarray, sr: int, bpm_min: float = 95.0, bpm_max: float = 240.0) -> float:
    """Estimate jazz tempo (BPM) via onset-strength autocorrelation."""
    hop = 512
    win = 1024
    n_frames = max(1, (len(sig) - win) // hop)
    if n_frames < 32:
        return 140.0
    # Frame RMS onset strength
    frames = np.lib.stride_tricks.sliding_window_view(sig, win)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    onset = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    onset -= np.mean(onset)
    ac = np.correlate(onset, onset, mode="full")[len(onset) - 1:]
    fps = sr / hop
    lag_min = max(1, int(round(fps * 60.0 / bpm_max)))
    lag_max = min(len(ac) - 1, int(round(fps * 60.0 / bpm_min)))
    if lag_max <= lag_min:
        return 140.0
    best_lag = lag_min + int(np.argmax(ac[lag_min:lag_max + 1]))
    bpm = 60.0 * fps / best_lag
    return float(np.clip(bpm, bpm_min, bpm_max))


def extract_notes_from_pianoroll(roll: np.ndarray, pitch_min: int,
                                 min_dur: int = 1, max_poly: int = 4) -> List[Tuple[int, int, int, float]]:
    """Convert quantized binary/velocity grid [T, P] into sparse notes (step, dur, midi, vel)."""
    T, P = roll.shape
    # Keep at most max_poly strongest active pitches per step
    if max_poly > 0:
        pruned = np.zeros_like(roll)
        for t in range(T):
            row = roll[t]
            nz = np.where(row > 0.0)[0]
            if len(nz) > max_poly:
                top = nz[np.argsort(row[nz])[-max_poly:]]
                pruned[t, top] = row[top]
            else:
                pruned[t, nz] = row[nz]
        roll = pruned

    notes = []
    for p in range(P):
        active = False
        start = 0
        peak_vel = 0.0
        for t in range(T):
            v = float(roll[t, p])
            if v > 0.0 and not active:
                active = True
                start = t
                peak_vel = v
            elif v > 0.0 and active:
                peak_vel = max(peak_vel, v)
            elif v <= 0.0 and active:
                dur = t - start
                if dur >= min_dur:
                    notes.append((start, dur, pitch_min + p, min(1.0, max(0.25, peak_vel))))
                active = False
        if active:
            dur = T - start
            if dur >= min_dur:
                notes.append((start, dur, pitch_min + p, min(1.0, max(0.25, peak_vel))))
    notes.sort(key=lambda x: (x[0], x[2]))
    return notes


def estimate_chords_from_rolls(bass_roll: np.ndarray, comp_roll: np.ndarray, solo_roll: np.ndarray,
                               pitch_min: int, steps_per_beat: int,
                               beats_per_chord: int = 2) -> List[Tuple[int, str]]:
    """Estimate jazz chord symbols every `beats_per_chord` beats from chroma energy."""
    T, P = bass_roll.shape
    span = max(1, steps_per_beat * beats_per_chord)
    chords = []
    for t0 in range(0, T, span):
        t1 = min(T, t0 + span)
        chroma = np.zeros(12, dtype=np.float32)
        bass_chroma = np.zeros(12, dtype=np.float32)
        for p in range(P):
            pc = (pitch_min + p) % 12
            b_val = float(np.sum(bass_roll[t0:t1, p]))
            c_val = float(np.sum(comp_roll[t0:t1, p]))
            s_val = float(np.sum(solo_roll[t0:t1, p]))
            chroma[pc] += 2.2 * b_val + 1.5 * c_val + 0.6 * s_val
            bass_chroma[pc] += b_val

        if np.sum(chroma) < 1e-4:
            if chords:
                chords.append((t0, chords[-1][1]))
            else:
                chords.append((t0, "Cmaj7"))
            continue

        chroma /= (np.linalg.norm(chroma) + 1e-6)
        best_score = -1e9
        best_name = "Cmaj7"
        for root in range(12):
            for qual, ivs in CHORD_TEMPLATES.items():
                tmpl = np.zeros(12, dtype=np.float32)
                for iv in ivs:
                    tmpl[(root + iv) % 12] = 1.0
                tmpl /= np.linalg.norm(tmpl)
                score = float(np.dot(chroma, tmpl)) + 0.25 * float(bass_chroma[root] > 0.0)
                if score > best_score:
                    best_score = score
                    best_name = f"{NOTE_NAMES[root]}{qual}"
        if not chords or chords[-1][1] != best_name:
            chords.append((t0, best_name))
    return chords


def transcribe_audio_to_jazzroll(audio_path: str, use_demucs: bool = True,
                                 bpm_override: Optional[float] = None,
                                 steps_per_beat: int = 4,
                                 pitch_min: int = 36, pitch_max: int = 95,
                                 device: str = "auto") -> dict:
    """Full Audio -> Demucs -> YIN/CQT -> Quantized 3-Track Jazz Piano Roll pipeline."""
    stereo, sr = load_audio_stereo(audio_path, target_sr=44100)
    mono = stereo.mean(axis=0)
    dur_sec = len(mono) / sr
    print(f"  Loaded {audio_path} ({dur_sec:.2f} s @ {sr} Hz)", flush=True)

    if use_demucs:
        stems = separate_with_hdemucs(stereo, sr, device=device)
        bass_sig = stems["bass"]
        other_sig = stems["other"] + 0.7 * stems["vocals"]
        beat_sig = stems["drums"] + 0.5 * stems["bass"] + 0.3 * stems["other"]
    else:
        bass_sig = mono
        other_sig = mono
        beat_sig = mono

    bpm = bpm_override if bpm_override else estimate_bpm(beat_sig, sr)
    step_sec = 60.0 / (bpm * steps_per_beat)
    n_steps = max(1, int(math.ceil(dur_sec / step_sec)))
    n_pitches = pitch_max - pitch_min + 1
    print(f"  Tempo: {bpm:.1f} BPM | Grid: {steps_per_beat} steps/beat | Total steps: {n_steps}", flush=True)

    # 1. Bass stem -> YIN monophonic walking bass tracker
    bass_roll = np.zeros((n_steps, n_pitches), dtype=np.float32)
    win_bass = int(0.06 * sr)
    bass_rms_all = np.sqrt(np.mean(bass_sig * bass_sig) + 1e-10)
    for t in range(n_steps):
        center = int((t + 0.5) * step_sec * sr)
        s0 = max(0, center - win_bass // 2)
        s1 = min(len(bass_sig), s0 + win_bass)
        if s1 - s0 < 256:
            continue
        frame = bass_sig[s0:s1]
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-10))
        if rms < 0.22 * bass_rms_all:
            continue
        f0, aper = yin_pitch_frame(frame, sr, fmin=38.0, fmax=260.0)
        if f0 > 35.0:
            midi = int(round(hz_to_midi(f0)))
            if pitch_min <= midi <= min(62, pitch_max):
                vel = min(1.0, rms / (2.5 * bass_rms_all + 1e-6))
                bass_roll[t, midi - pitch_min] = max(0.35, vel)

    # 2. Other + vocals stem -> CQT polyphonic transcription (split into solo horn + piano comping)
    hop = 512
    cqt = compute_cqt_pianoroll(other_sig, sr, hop=hop, pitch_min=pitch_min, pitch_max=pitch_max)
    cqt_peak = float(np.percentile(cqt, 99.5)) + 1e-6
    cqt_norm = np.clip(cqt / cqt_peak, 0.0, 1.0)

    solo_roll = np.zeros((n_steps, n_pitches), dtype=np.float32)
    comp_roll = np.zeros((n_steps, n_pitches), dtype=np.float32)
    fps = sr / hop

    for t in range(n_steps):
        f0_idx = int(t * step_sec * fps)
        f1_idx = max(f0_idx + 1, int((t + 1) * step_sec * fps))
        f1_idx = min(cqt_norm.shape[1], f1_idx)
        if f0_idx >= f1_idx:
            continue
        col = np.mean(cqt_norm[:, f0_idx:f1_idx], axis=1)
        # Local peak picking across pitch axis
        peaks = []
        for p in range(n_pitches):
            v = col[p]
            if v < 0.24:
                continue
            left = col[p - 1] if p > 0 else 0.0
            right = col[p + 1] if p + 1 < n_pitches else 0.0
            if v >= left and v >= right:
                peaks.append((p, float(v)))

        if not peaks:
            continue
        # Lead/Solo voice: highest prominent peak in melodic register (>= MIDI 57 / A3)
        mel_cands = [pk for pk in peaks if (pitch_min + pk[0]) >= 57]
        if mel_cands:
            lead = max(mel_cands, key=lambda pk: pk[1] + 0.008 * pk[0])
            solo_roll[t, lead[0]] = min(1.0, lead[1])
            comp_cands = [pk for pk in peaks if pk[0] != lead[0] and 45 <= (pitch_min + pk[0]) <= 82]
        else:
            comp_cands = [pk for pk in peaks if 45 <= (pitch_min + pk[0]) <= 82]

        for p, v in sorted(comp_cands, key=lambda pk: pk[1], reverse=True)[:4]:
            comp_roll[t, p] = min(1.0, v)

    chords = estimate_chords_from_rolls(bass_roll, comp_roll, solo_roll, pitch_min, steps_per_beat)
    return {
        "title": Path(audio_path).stem,
        "source": "demucs+cqt" if use_demucs else "cqt+yin",
        "bpm": bpm,
        "steps_per_beat": steps_per_beat,
        "pitch_min": pitch_min,
        "pitch_max": pitch_max,
        "num_steps": n_steps,
        "chords": chords,
        "solo": extract_notes_from_pianoroll(solo_roll, pitch_min, min_dur=1, max_poly=1),
        "comp": extract_notes_from_pianoroll(comp_roll, pitch_min, min_dur=1, max_poly=4),
        "bass": extract_notes_from_pianoroll(bass_roll, pitch_min, min_dur=1, max_poly=1),
    }


# ==================== Standard MIDI File (.mid) Importer ====================

def import_midi_to_jazzroll(midi_path: str, steps_per_beat: int = 4,
                            pitch_min: int = 36, pitch_max: int = 95) -> dict:
    """Import a multi-track jazz MIDI file (.mid) into our 3-track LiTorch piano-roll structure."""
    import mido

    mid = mido.MidiFile(midi_path)
    tpb = max(1, mid.ticks_per_beat)
    bpm = 150.0
    track_notes: Dict[int, List[Tuple[int, int, int, float]]] = {}
    track_programs: Dict[int, int] = {}

    for ti, track in enumerate(mid.tracks):
        abs_ticks = 0
        active: Dict[Tuple[int, int], Tuple[int, float]] = {}
        notes = []
        for msg in track:
            abs_ticks += msg.time
            if msg.type == "set_tempo":
                bpm = float(mido.tempo2bpm(msg.tempo))
            elif msg.type == "program_change":
                track_programs[ti] = msg.program
            elif msg.type == "note_on" and msg.velocity > 0:
                if getattr(msg, "channel", 0) == 9:  # skip percussion channel 10
                    continue
                active[(msg.channel, msg.note)] = (abs_ticks, msg.velocity / 127.0)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (getattr(msg, "channel", 0), msg.note)
                if key in active:
                    t0, vel = active.pop(key)
                    step0 = int(round((t0 / tpb) * steps_per_beat))
                    step1 = int(round((abs_ticks / tpb) * steps_per_beat))
                    dur = max(1, step1 - step0)
                    if pitch_min <= msg.note <= pitch_max:
                        notes.append((step0, dur, msg.note, vel))
        if notes:
            track_notes[ti] = sorted(notes, key=lambda x: (x[0], x[2]))

    solo_notes, comp_notes, bass_notes = [], [], []
    # Classify tracks heuristically by GM program & average pitch / polyphony
    for ti, notes in track_notes.items():
        prog = track_programs.get(ti, -1)
        avg_pitch = float(np.mean([n[2] for n in notes]))
        # Detect polyphony ratio
        starts = [n[0] for n in notes]
        poly_ratio = 1.0 - (len(set(starts)) / max(1, len(starts)))
        if (32 <= prog <= 39) or avg_pitch < 51.0:
            bass_notes.extend(notes)
        elif (56 <= prog <= 79) or (poly_ratio < 0.18 and avg_pitch >= 57.0):
            solo_notes.extend(notes)
        else:
            comp_notes.extend(notes)

    # If single-track piano MIDI, split top voice -> solo, middle -> comp, low -> bass
    if not solo_notes and not bass_notes and comp_notes:
        by_step: Dict[int, List[Tuple[int, int, int, float]]] = {}
        for n in comp_notes:
            by_step.setdefault(n[0], []).append(n)
        new_comp = []
        for s, ns in sorted(by_step.items()):
            ns_sorted = sorted(ns, key=lambda x: x[2])
            if len(ns_sorted) >= 2 and ns_sorted[0][2] <= 54:
                bass_notes.append(ns_sorted[0])
                ns_sorted = ns_sorted[1:]
            if len(ns_sorted) >= 1 and ns_sorted[-1][2] >= 62:
                solo_notes.append(ns_sorted[-1])
                ns_sorted = ns_sorted[:-1]
            new_comp.extend(ns_sorted)
        comp_notes = new_comp

    all_notes = solo_notes + comp_notes + bass_notes
    n_steps = max([n[0] + n[1] for n in all_notes], default=64)
    n_pitches = pitch_max - pitch_min + 1
    b_roll = np.zeros((n_steps, n_pitches), dtype=np.float32)
    c_roll = np.zeros((n_steps, n_pitches), dtype=np.float32)
    s_roll = np.zeros((n_steps, n_pitches), dtype=np.float32)
    for roll, nlist in [(b_roll, bass_notes), (c_roll, comp_notes), (s_roll, solo_notes)]:
        for st, dur, m, vel in nlist:
            if pitch_min <= m <= pitch_max:
                roll[st:min(n_steps, st + dur), m - pitch_min] = vel

    chords = estimate_chords_from_rolls(b_roll, c_roll, s_roll, pitch_min, steps_per_beat)
    return {
        "title": Path(midi_path).stem,
        "source": "midi",
        "bpm": bpm,
        "steps_per_beat": steps_per_beat,
        "pitch_min": pitch_min,
        "pitch_max": pitch_max,
        "num_steps": n_steps,
        "chords": chords,
        "solo": sorted(solo_notes),
        "comp": sorted(comp_notes),
        "bass": sorted(bass_notes),
    }


# ==================== S-Expression (.jazzroll.scm) & MIDI Exporters ====================

def write_jazzroll_scm(piece: dict, out_path: str) -> None:
    """Serialize extracted piece as a clean LiTorch S-expression `.jazzroll.scm` file."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    title = str(piece["title"]).replace('"', "'")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(";; LiTorch Jazz Piano-Roll Data (generated by scripts/extract_jazz_pianoroll.py)\n")
        f.write("(jazz-piece\n")
        f.write(f'  (title "{title}")\n')
        f.write(f'  (source "{piece["source"]}")\n')
        f.write(f'  (bpm {piece["bpm"]:.2f})\n')
        f.write(f'  (steps-per-beat {piece["steps_per_beat"]})\n')
        f.write(f'  (pitch-min {piece["pitch_min"]})\n')
        f.write(f'  (pitch-max {piece["pitch_max"]})\n')
        f.write(f'  (num-steps {piece["num_steps"]})\n')
        f.write("  (chords\n")
        for st, ch in piece["chords"]:
            f.write(f'    ({st} "{ch}")\n')
        f.write("  )\n")
        f.write("  (tracks\n")
        for tname in ("solo", "comp", "bass"):
            f.write(f"    ({tname}\n")
            for st, dur, midi, vel in piece[tname]:
                f.write(f"      ({st} {dur} {midi} {vel:.3f})\n")
            f.write("    )\n")
        f.write("  )\n")
        f.write(")\n")
    print(f"  Wrote LiTorch piano-roll -> {out_path} "
          f"(solo={len(piece['solo'])}, comp={len(piece['comp'])}, bass={len(piece['bass'])}, "
          f"chords={len(piece['chords'])})", flush=True)


def export_jazzroll_midi(piece: dict, midi_out: str, swing: float = 0.60) -> None:
    """Export a jazzroll piece to a multi-track standard MIDI file with swing feel."""
    import mido

    tpb = 480
    mid = mido.MidiFile(ticks_per_beat=tpb)
    spb = piece["steps_per_beat"]
    step_ticks = tpb / spb

    def step_to_tick(step: int) -> int:
        # Apply swing delay to offbeat eighth-note steps (e.g. step % 4 == 2 for 16ths)
        base = step * step_ticks
        if spb == 4 and (step % 4 == 2):
            base += (swing - 0.5) * (2.0 * step_ticks)
        return int(round(base))

    track_specs = [
        ("solo", 0, 66),  # GM 66 = Tenor Sax
        ("comp", 1, 4),   # GM 4  = Electric Piano / Rhodes
        ("bass", 2, 32),  # GM 32 = Acoustic Upright Bass
    ]
    for name, ch, prog in track_specs:
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        if ch == 0:
            tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(piece["bpm"]), time=0))
        tr.append(mido.Message("program_change", channel=ch, program=prog, time=0))
        events = []
        for st, dur, midi, vel in piece[name]:
            t0 = step_to_tick(st)
            t1 = max(t0 + 10, step_to_tick(st + dur))
            v = max(1, min(127, int(round(vel * 127))))
            events.append((t0, 1, midi, v))
            events.append((t1, 0, midi, 0))
        events.sort(key=lambda e: (e[0], e[1]))
        prev_t = 0
        for t, is_on, midi, v in events:
            dt = max(0, t - prev_t)
            prev_t = t
            if is_on:
                tr.append(mido.Message("note_on", channel=ch, note=midi, velocity=v, time=dt))
            else:
                tr.append(mido.Message("note_off", channel=ch, note=midi, velocity=0, time=dt))

    Path(midi_out).parent.mkdir(parents=True, exist_ok=True)
    mid.save(midi_out)
    print(f"  Exported MIDI -> {midi_out}", flush=True)


def process_path(inp: Path, out: Path, args) -> None:
    audio_exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
    midi_exts = {".mid", ".midi"}

    if inp.is_dir():
        out.mkdir(parents=True, exist_ok=True)
        files = sorted([p for p in inp.rglob("*") if p.suffix.lower() in (audio_exts | midi_exts)])
        if not files:
            print(f"No audio or MIDI files found under {inp}")
            return
        for fp in files:
            out_file = out / (fp.stem + ".jazzroll.scm")
            process_path(fp, out_file, args)
        return

    ext = inp.suffix.lower()
    if ext in midi_exts:
        piece = import_midi_to_jazzroll(str(inp), steps_per_beat=args.steps_per_beat,
                                        pitch_min=args.pitch_min, pitch_max=args.pitch_max)
    elif ext in audio_exts:
        piece = transcribe_audio_to_jazzroll(str(inp), use_demucs=(not args.no_demucs),
                                             bpm_override=args.bpm,
                                             steps_per_beat=args.steps_per_beat,
                                             pitch_min=args.pitch_min, pitch_max=args.pitch_max,
                                             device=args.device)
    else:
        raise ValueError(f"Unsupported input format: {inp}")

    out_scm = out / (inp.stem + ".jazzroll.scm") if out.is_dir() else out
    write_jazzroll_scm(piece, str(out_scm))
    if args.export_midi:
        midi_dest = args.export_midi if not Path(args.export_midi).is_dir() else str(Path(args.export_midi) / (inp.stem + ".mid"))
        export_jazzroll_midi(piece, midi_dest, swing=args.swing)


def main():
    p = argparse.ArgumentParser(description="Extract LiTorch Jazz Piano-Roll from Audio (Demucs + CQT/YIN) or MIDI.")
    p.add_argument("input", help="Input audio file (.wav/.mp3/.flac), MIDI file (.mid), or directory")
    p.add_argument("-o", "--output", default="data/jazz/", help="Output .jazzroll.scm file or directory")
    p.add_argument("--no-demucs", action="store_true", help="Skip Meta HDemucs separation (for already-isolated stems)")
    p.add_argument("--bpm", type=float, default=None, help="Override detected tempo in BPM")
    p.add_argument("--steps-per-beat", type=int, default=4, help="Quantization steps per quarter-note beat (default: 4)")
    p.add_argument("--pitch-min", type=int, default=36, help="Lowest MIDI pitch (default: 36 = C2)")
    p.add_argument("--pitch-max", type=int, default=95, help="Highest MIDI pitch (default: 95 = B6)")
    p.add_argument("--device", default="auto", help="Device for HDemucs: auto, cpu, cuda, xpu")
    p.add_argument("--export-midi", default=None, help="Optional path to export transcribed MIDI")
    p.add_argument("--swing", type=float, default=0.60, help="Swing ratio for MIDI export (default: 0.60)")
    args = p.parse_args()

    process_path(Path(args.input), Path(args.output), args)


if __name__ == "__main__":
    main()
