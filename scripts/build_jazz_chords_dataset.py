#!/usr/bin/env python3
"""
scripts/build_jazz_chords_dataset.py

Converts Carey Bunks' Jazz-Chord-Progressions-Corpus (2,614 jazz standards) into a
fast, LiTorch-readable dataset in `data/jazz_chords/`:

  - Native LibTorch `.pt` tensors (loadable in ~5 ms via `(tensor-load ...)`):
      * train_tokens.pt / val_tokens.pt / test_tokens.pt       (int64 [N])
      * train_rel_tokens.pt / val_rel_tokens.pt / test_rel_tokens.pt (key-normalized to C)
      * train_offsets.pt / val_offsets.pt / test_offsets.pt    (int64 [N_songs, 3]: start, len, key_pc)
      * transpose_table.pt                                     (int64 [12, 140])
      * chord_chroma.pt                                        (float32 [140, 12])
  - LiTorch S-expression files (loadable via `(read-string (read-file ...))`):
      * vocab.scm          — token <-> string vocabulary, qualities, dataset statistics
      * songs_meta.scm     — metadata index for all 2,614 songs (title, composer, key, time-sig, bars, split)
      * songs_charts.scm   — beat-annotated chord charts compatible with `lib/jazz_composer.scm`

Train/Val/Test splits (85% / 7.5% / 7.5%) are grouped by normalized song title so
alternate harmonizations of the same tune never leak across splits.

Usage:
  python3 scripts/build_jazz_chords_dataset.py \
      --raw-dir data/jazz_chords_raw/SongDB \
      --out-dir data/jazz_chords
"""

import argparse
import collections
import hashlib
import pathlib
import re
from typing import Dict, List, Optional, Tuple

import torch

NOTE_TO_PC: Dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

PC_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# 11 pitched canonical jazz chord qualities (plus NC = token 4)
CANON_QUALITIES = [
    "maj",   # 0: triad / 6 / 69 / add9
    "maj7",  # 1: M7 / M9 / M13 / M7#11
    "m",     # 2: minor triad / m6 / m69
    "m7",    # 3: m7 / m9 / m11 / m13
    "mM7",   # 4: minor-major 7th
    "7",     # 5: dominant 7 / 9 / 13 / 7#11
    "7alt",  # 6: altered dominant (7b9, 7#9, 7alt, 7#5, 7b5, 7+, ...)
    "sus",   # 7: 7sus4 / 9sus4 / sus4 / sus2 / 11
    "m7b5",  # 8: half-diminished (m7b5 / h7)
    "dim7",  # 9: diminished (o7 / o / dim)
    "aug",   # 10: augmented (+ / M7#5)
]

QUAL_INTERVALS: Dict[str, List[int]] = {
    "maj":  [0, 4, 7],
    "maj7": [0, 4, 7, 11],
    "m":    [0, 3, 7],
    "m7":   [0, 3, 7, 10],
    "mM7":  [0, 3, 7, 11],
    "7":    [0, 4, 7, 10],
    "7alt": [0, 4, 8, 10, 1],
    "sus":  [0, 5, 7, 10],
    "m7b5": [0, 3, 6, 10],
    "dim7": [0, 3, 6, 9],
    "aug":  [0, 4, 8],
}

# Special tokens
TOK_PAD = 0
TOK_BOS = 1
TOK_EOS = 2
TOK_BAR = 3
TOK_NC = 4
CHORD_OFFSET = 5
N_QUAL = len(CANON_QUALITIES)  # 11
TOK_TS_4_4 = CHORD_OFFSET + 12 * N_QUAL      # 137
TOK_TS_3_4 = CHORD_OFFSET + 12 * N_QUAL + 1  # 138
TOK_TS_OTHER = CHORD_OFFSET + 12 * N_QUAL + 2  # 139
VOCAB_SIZE = CHORD_OFFSET + 12 * N_QUAL + 3  # 140

CHORD_RE = re.compile(r"^([A-G][b#]?)(.*?)(?:/([A-G][b#]?))?$")


def map_raw_quality(raw_q: str) -> int:
    """Map any of the 122 raw Impro-Visor/SongDB quality suffixes to canonical quality ID 0..10."""
    q = raw_q.strip()

    # Exact fast-paths for the most frequent qualities
    if q in ("", "M", "6", "69", "M6", "M69", "M69#11", "6#11", "6b5", "add9", "addb9", "add9no3", "2", "5", "Mb5"):
        return 0  # maj
    if q in ("M7", "maj7", "M9", "maj9", "M13", "maj13", "M7#11", "M9#11", "M13#11", "maj9#11",
             "M7b5", "M7add13", "M7#9b5", "M7#9#11"):
        return 1  # maj7
    if q in ("m", "mi", "m6", "m69", "madd9", "madd4", "mb6", "m+", "m#5"):
        return 2  # m
    if q in ("m7", "m9", "m11", "m13", "m7add11", "m7add4", "m7b9", "m7#5"):
        return 3  # m7
    if q in ("mM7", "mMaj7", "mM9", "mM7b6"):
        return 4  # mM7
    if q in ("7", "9", "13", "7#11", "9#11", "13#11", "7add6", "7add13", "67"):
        return 5  # 7
    if q in ("m7b5", "m9b5", "m11b5", "h7", "mb5"):
        return 8  # m7b5
    if q in ("o7", "o", "dim", "dim7", "oM7", "o7M7"):
        return 9  # dim7
    if q in ("+", "M7#5", "M9#5", "M#5add9", "maj7#5", "M7+", "+add9", "+add#9"):
        return 10  # aug
    if "sus" in q or q in ("11", "4"):
        return 7  # sus
    if q.startswith(("7", "9", "13", "+7")):
        # Remaining dominant chords carry altered extensions (b9, #9, #5, b5, alt, b13, +)
        return 6  # 7alt

    # Fallback heuristic for any unseen future corpus additions
    if q.startswith("m") and "b5" in q:
        return 8
    if q.startswith("m") and ("M7" in q or "Maj7" in q):
        return 4
    if q.startswith("m") and ("7" in q or "9" in q or "11" in q or "13" in q):
        return 3
    if q.startswith("m"):
        return 2
    if "o" in q or "dim" in q:
        return 9
    if "+" in q:
        return 10
    if "M7" in q or "maj" in q:
        return 1
    if "7" in q or "9" in q or "13" in q:
        return 5
    return 0


def chord_to_token(chord_sym: str) -> Tuple[int, int, int, int, str]:
    """Parse raw chord string -> (tok_id, root_pc, qual_id, bass_pc, canon_name)."""
    if chord_sym == "NC":
        return TOK_NC, -1, -1, -1, "NC"
    m = CHORD_RE.match(chord_sym)
    if not m:
        return TOK_NC, -1, -1, -1, "NC"
    root_s, qual_s, bass_s = m.group(1), m.group(2), m.group(3)
    root_pc = NOTE_TO_PC[root_s]
    qual_id = map_raw_quality(qual_s)
    bass_pc = NOTE_TO_PC[bass_s] if bass_s else root_pc
    tok_id = CHORD_OFFSET + root_pc * N_QUAL + qual_id
    canon_name = f"{PC_NAMES[root_pc]}{CANON_QUALITIES[qual_id]}"
    return tok_id, root_pc, qual_id, bass_pc, canon_name


def build_vocab_list() -> List[str]:
    vocab = ["<PAD>", "<BOS>", "<EOS>", "<BAR>", "NC"]
    for pc_name in PC_NAMES:
        for qname in CANON_QUALITIES:
            vocab.append(f"{pc_name}{qname}")
    vocab.extend(["<TS_4_4>", "<TS_3_4>", "<TS_OTHER>"])
    assert len(vocab) == VOCAB_SIZE
    return vocab


def build_transpose_table() -> torch.Tensor:
    table = torch.zeros((12, VOCAB_SIZE), dtype=torch.int64)
    for k in range(12):
        for tid in range(VOCAB_SIZE):
            if CHORD_OFFSET <= tid < CHORD_OFFSET + 12 * N_QUAL:
                idx = tid - CHORD_OFFSET
                r = idx // N_QUAL
                q = idx % N_QUAL
                table[k, tid] = CHORD_OFFSET + ((r + k) % 12) * N_QUAL + q
            else:
                table[k, tid] = tid
    return table


def build_chroma_table() -> torch.Tensor:
    chroma = torch.zeros((VOCAB_SIZE, 12), dtype=torch.float32)
    for r in range(12):
        for q_id, q_name in enumerate(CANON_QUALITIES):
            tid = CHORD_OFFSET + r * N_QUAL + q_id
            for iv in QUAL_INTERVALS[q_name]:
                chroma[tid, (r + iv) % 12] = 1.0
    return chroma


def save_litorch_tensor(tensor: torch.Tensor, path: pathlib.Path) -> None:
    """Save a PyTorch tensor in exact LibTorch `torch::load(torch::Tensor&, path)` archive format."""
    class _TensorArchive(torch.nn.Module):
        def __init__(self, x: torch.Tensor):
            super().__init__()
            self.register_buffer("0", x.contiguous().cpu())

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(_TensorArchive(tensor)).save(str(path))


def normalize_title_group(title: str, filename: str) -> str:
    """Normalize song title for leak-free grouping of alternate harmonizations across splits."""
    s = (title or filename).lower()
    # Strip trailing harmonization tags like "-MS", "(alt)", "v2", "#2"
    s = re.sub(r"\s*[\(\[].*?[\)\]]\s*", " ", s)
    s = re.sub(r"\b(alt|v\d+|version\s*\d+|changes)\b", "", s)
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s or filename.lower()


def assign_split(group_key: str) -> str:
    """Deterministic hash split: 85% train, 7.5% val, 7.5% test (grouped by song title)."""
    h = int(hashlib.md5(group_key.encode("utf-8")).hexdigest()[:8], 16) % 1000
    if h < 850:
        return "train"
    elif h < 925:
        return "val"
    return "test"


def scm_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', "'").replace("\n", " ").replace("\r", " ")


def parse_song_file(fp: pathlib.Path) -> dict:
    txt = fp.read_text(encoding="utf-8", errors="replace")
    meta: Dict[str, str] = {}
    bars: List[List[str]] = []

    for raw_line in txt.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "=" in line and "|" not in line:
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
        else:
            for part in line.split("|"):
                part = part.strip()
                if part:
                    bars.append(part.split())

    title = meta.get("Title") or meta.get("mpTitle") or fp.stem
    composer = meta.get("ComposedBy", "Unknown")
    key_str = meta.get("DBKeySig") or meta.get("DB Key") or "C"
    key_pc = NOTE_TO_PC.get(key_str, -1)

    ts_raw = meta.get("TimeSig", "4 4").split()
    try:
        ts_num = int(ts_raw[0])
        ts_den = int(ts_raw[1]) if len(ts_raw) > 1 else 4
    except ValueError:
        ts_num, ts_den = 4, 4

    # Quarter-note beats per bar
    beats_per_bar = float(ts_num) * (4.0 / float(max(1, ts_den)))
    if ts_num == 4 and ts_den == 4:
        ts_tok = TOK_TS_4_4
    elif ts_num == 3 and ts_den == 4:
        ts_tok = TOK_TS_3_4
    else:
        ts_tok = TOK_TS_OTHER

    tokens: List[int] = [TOK_BOS, ts_tok]
    chart_events: List[Tuple[float, str]] = []

    for bar_chords in bars:
        tokens.append(TOK_BAR)
        n = len(bar_chords)
        dur = beats_per_bar / float(max(1, n))
        for raw_c in bar_chords:
            tid, root_pc, qual_id, bass_pc, canon_name = chord_to_token(raw_c)
            tokens.append(tid)
            # Merge consecutive identical chords inside chart_events for clean lead-sheet playback
            # while keeping exact bar-level token stream lossless!
            chart_name = canon_name
            if chart_name == "NC" and chart_events:
                chart_name = chart_events[-1][1]
            elif chart_name == "NC":
                chart_name = f"{PC_NAMES[key_pc if key_pc >= 0 else 0]}maj7"
            # Map canonical name to jazz_composer chord parser compatibility
            if chart_name.endswith("maj") and not chart_name.endswith("maj7"):
                chart_name = chart_name + "7"
            elif chart_name.endswith("m") and not chart_name.endswith(("m7", "m6", "m7b5", "mM7", "dim")):
                chart_name = chart_name + "7"
            elif chart_name.endswith("mM7"):
                chart_name = chart_name[:-3] + "m6"
            elif chart_name.endswith("sus"):
                chart_name = chart_name[:-3] + "7"
            elif chart_name.endswith("aug"):
                chart_name = chart_name[:-3] + "7"

            if chart_events and chart_events[-1][1] == chart_name:
                prev_dur, prev_c = chart_events[-1]
                chart_events[-1] = (prev_dur + dur, prev_c)
            else:
                chart_events.append((dur, chart_name))

    tokens.append(TOK_EOS)

    group = normalize_title_group(title, fp.stem)
    split = assign_split(group)

    return {
        "file": fp.name,
        "title": title,
        "composer": composer,
        "key": key_str,
        "key_pc": key_pc,
        "ts_num": ts_num,
        "ts_den": ts_den,
        "bars": len(bars),
        "split": split,
        "tokens": tokens,
        "chart": chart_events,
    }


def main():
    p = argparse.ArgumentParser(description="Build LiTorch-readable dataset from Jazz-Chord-Progressions-Corpus.")
    p.add_argument("--raw-dir", default="data/jazz_chords_raw/SongDB", help="Path to cloned SongDB directory")
    p.add_argument("--out-dir", default="data/jazz_chords", help="Output directory for LiTorch dataset")
    args = p.parse_args()

    raw_dir = pathlib.Path(args.raw_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(raw_dir.rglob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt song files found in {raw_dir}")

    print(f"Parsing {len(files)} jazz chord progression files from {raw_dir}...")
    songs = [parse_song_file(fp) for fp in files]
    songs.sort(key=lambda s: (s["split"], s["title"].lower(), s["file"].lower()))

    vocab = build_vocab_list()
    transpose_table = build_transpose_table()
    chroma_table = build_chroma_table()

    save_litorch_tensor(transpose_table, out_dir / "transpose_table.pt")
    save_litorch_tensor(chroma_table, out_dir / "chord_chroma.pt")

    split_stats = {}
    meta_entries = []
    song_id = 0

    for split_name in ("train", "val", "test"):
        split_songs = [s for s in songs if s["split"] == split_name]
        packed: List[int] = []
        packed_rel: List[int] = []
        offsets: List[List[int]] = []

        for s in split_songs:
            start = len(packed)
            toks = s["tokens"]
            length = len(toks)
            kpc = s["key_pc"]
            shift = (-kpc) % 12 if kpc >= 0 else 0
            rel_toks = [int(transpose_table[shift, t]) for t in toks]

            packed.extend(toks)
            packed_rel.extend(rel_toks)
            offsets.append([start, length, kpc])

            meta_entries.append((song_id, s, start, length))
            song_id += 1

        t_tok = torch.tensor(packed, dtype=torch.int64)
        t_rel = torch.tensor(packed_rel, dtype=torch.int64)
        t_off = torch.tensor(offsets, dtype=torch.int64)

        save_litorch_tensor(t_tok, out_dir / f"{split_name}_tokens.pt")
        save_litorch_tensor(t_rel, out_dir / f"{split_name}_rel_tokens.pt")
        save_litorch_tensor(t_off, out_dir / f"{split_name}_offsets.pt")

        split_stats[split_name] = (len(split_songs), len(packed))
        print(f"  [{split_name:5s}] {len(split_songs):4d} songs | {len(packed):6d} tokens")

    # Write vocab.scm
    with open(out_dir / "vocab.scm", "w", encoding="utf-8") as f:
        f.write(";; LiTorch Jazz Chord Progressions Corpus — Vocabulary & Stats\n")
        f.write("(jazz-chords-vocab\n")
        f.write(f"  (vocab-size {VOCAB_SIZE})\n")
        f.write(f"  (pad-id {TOK_PAD})\n")
        f.write(f"  (bos-id {TOK_BOS})\n")
        f.write(f"  (eos-id {TOK_EOS})\n")
        f.write(f"  (bar-id {TOK_BAR})\n")
        f.write(f"  (nc-id {TOK_NC})\n")
        f.write(f"  (chord-offset {CHORD_OFFSET})\n")
        f.write(f"  (num-qualities {N_QUAL})\n")
        f.write(f"  (ts-4-4-id {TOK_TS_4_4})\n")
        f.write(f"  (ts-3-4-id {TOK_TS_3_4})\n")
        f.write(f"  (ts-other-id {TOK_TS_OTHER})\n")
        f.write("  (qualities (" + " ".join(f'"{q}"' for q in CANON_QUALITIES) + "))\n")
        f.write("  (splits\n")
        for sp in ("train", "val", "test"):
            ns, nt = split_stats[sp]
            f.write(f"    ({sp} {ns} {nt})\n")
        f.write("  )\n")
        f.write("  (tokens\n")
        for idx, tok in enumerate(vocab):
            f.write(f'    ({idx} "{tok}")\n')
        f.write("  )\n")
        f.write(")\n")

    # Write songs_meta.scm (fast index of all 2,614 songs)
    with open(out_dir / "songs_meta.scm", "w", encoding="utf-8") as f:
        f.write(";; LiTorch Jazz Chord Progressions Corpus — Song Metadata Index\n")
        f.write(";; Each entry: (id title composer key key-pc ts-num ts-den bars split offset len)\n")
        f.write("(\n")
        for sid, s, start, length in meta_entries:
            f.write(
                f'  ({sid} "{scm_escape(s["title"])}" "{scm_escape(s["composer"])}" '
                f'"{scm_escape(s["key"])}" {s["key_pc"]} {s["ts_num"]} {s["ts_den"]} '
                f'{s["bars"]} {s["split"]} {start} {length})\n'
            )
        f.write(")\n")

    # Write songs_charts.scm (beat-annotated charts directly compatible with lib/jazz_composer.scm!)
    with open(out_dir / "songs_charts.scm", "w", encoding="utf-8") as f:
        f.write(";; LiTorch Jazz Chord Progressions Corpus — Beat-Annotated Chord Charts\n")
        f.write(";; Each entry: (id title key split ((beats . \"Chord\") ...))\n")
        f.write("(\n")
        for sid, s, _start, _length in meta_entries:
            chart_str = " ".join(f'({dur:.4g} . "{ch}")' for dur, ch in s["chart"])
            f.write(
                f'  ({sid} "{scm_escape(s["title"])}" "{scm_escape(s["key"])}" {s["split"]} ({chart_str}))\n'
            )
        f.write(")\n")

    total_songs = sum(v[0] for v in split_stats.values())
    total_toks = sum(v[1] for v in split_stats.values())
    print(f"\nBuilt LiTorch dataset in {out_dir}/: {total_songs} songs, {total_toks} tokens, vocab={VOCAB_SIZE}")


if __name__ == "__main__":
    main()
