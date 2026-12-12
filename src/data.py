"""MAESTRO v3.0.0 -> pitch-token sequences.

Steps
1. Read the metadata CSV and keep the official performance-level splits.
2. Optionally take a random (seeded) subset of pieces per split.
3. Parse each MIDI file with pretty_midi, collect every note from every
   instrument, and sort by (onset time, pitch) -> the tie-break rule for
   simultaneous notes is "lower pitch first".
4. Keep only the pitch of each note (integer 0-127): one token per note.
5. Cache the per-piece token arrays to a .npz file so we parse once.

Windows are built *inside each piece* by `make_windows`, so a window never
crosses piece boundaries, and since splits are by performance, no window
overlaps between train/validation/test.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import pretty_midi

VOCAB = 128  # MIDI pitches 0..127


def piece_to_pitches(path):
    pm = pretty_midi.PrettyMIDI(path)
    notes = [n for inst in pm.instruments if not inst.is_drum for n in inst.notes]
    notes.sort(key=lambda n: (n.start, n.pitch))  # tie-break: lower pitch first
    return np.array([n.pitch for n in notes], dtype=np.int16)


def build_cache(root, out, n_train, n_val, n_test, seed=0):
    meta = pd.read_csv(os.path.join(root, "maestro-v3.0.0.csv"))
    rng = np.random.default_rng(seed)
    sizes = {"train": n_train, "validation": n_val, "test": n_test}
    arrays, rows = {}, []
    for split, n in sizes.items():
        sub = meta[meta.split == split]
        if n and n < len(sub):
            sub = sub.iloc[rng.choice(len(sub), size=n, replace=False)]
        for i, r in enumerate(sub.itertuples()):
            p = piece_to_pitches(os.path.join(root, r.midi_filename))
            key = f"{split}/{i:04d}"
            arrays[key] = p
            rows.append({"key": key, "split": split, "composer": r.canonical_composer,
                         "title": r.canonical_title, "midi": r.midi_filename,
                         "duration_s": r.duration, "n_notes": int(len(p))})
    np.savez_compressed(out, **arrays)
    pd.DataFrame(rows).to_csv(out.replace(".npz", "_pieces.csv"), index=False)
    summary = (pd.DataFrame(rows).groupby("split")
               .agg(pieces=("key", "count"), notes=("n_notes", "sum"),
                    hours=("duration_s", lambda s: round(s.sum() / 3600, 2))))
    print(summary)
    return summary


def load_cache(path):
    z = np.load(path)
    by_split = {"train": [], "validation": [], "test": []}
    for k in sorted(z.files):
        by_split[k.split("/")[0]].append(z[k].astype(np.int64))
    return by_split


def make_windows(pieces, seq_len, stride):
    """Inputs x[t..t+L-1], target x[t+L] (next pitch). Built within each piece."""
    X, Y = [], []
    for p in pieces:
        for s in range(0, len(p) - seq_len, stride):
            X.append(p[s:s + seq_len])
            Y.append(p[s + seq_len])
    return np.stack(X), np.array(Y)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with maestro-v3.0.0.csv")
    ap.add_argument("--out", default="cache/maestro_pitches.npz")
    ap.add_argument("--n_train", type=int, default=150)
    ap.add_argument("--n_val", type=int, default=25)
    ap.add_argument("--n_test", type=int, default=25)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    s = build_cache(a.root, a.out, a.n_train, a.n_val, a.n_test)
    s.to_json(a.out.replace(".npz", "_summary.json"))
