"""MAESTRO v3.0.0 -> pitch-token sequences.

Steps
1. Read the metadata CSV and keep the official performance-level splits.
2. Optionally take a random (seeded) subset of pieces per split.
3. Parse each MIDI file with pretty_midi, collect every note from every
   non-drum instrument, and sort by (onset time, pitch) -> the tie-break rule
   for simultaneous notes is "lower pitch first".
4. Keep only the pitch of each note (integer 0-127): one token per note.
5. Cache the per-piece token arrays to a .npz file so we parse once.

Windows are built *inside each piece* by `make_windows`, so a window never
crosses piece boundaries, and since splits are by performance, no window
overlaps between train/validation/test.
"""
import argparse
import os

import numpy as np
import pandas as pd
import pretty_midi

VOCABULARY_SIZE = 128  # MIDI pitches 0..127


def note_sort_key(note):
    return (note.start, note.pitch)


def total_hours(durations):
    return round(durations.sum() / 3600, 2)


def piece_to_pitches(midi_path):
    midi = pretty_midi.PrettyMIDI(midi_path)
    notes = [
        note
        for instrument in midi.instruments
        if not instrument.is_drum
        for note in instrument.notes
    ]
    notes.sort(key=note_sort_key)  # tie-break: lower pitch first
    return np.array([note.pitch for note in notes], dtype=np.int16)


def build_cache(
    root_directory,
    output_path,
    train_pieces,
    validation_pieces,
    test_pieces,
    seed=0,
):
    metadata = pd.read_csv(os.path.join(root_directory, "maestro-v3.0.0.csv"))
    random_generator = np.random.default_rng(seed)
    split_sizes = {
        "train": train_pieces,
        "validation": validation_pieces,
        "test": test_pieces,
    }
    arrays = {}
    rows = []
    for split, piece_count in split_sizes.items():
        split_metadata = metadata[metadata.split == split]
        if piece_count and piece_count < len(split_metadata):
            selected_indices = random_generator.choice(
                len(split_metadata),
                size=piece_count,
                replace=False,
            )
            split_metadata = split_metadata.iloc[selected_indices]
        for piece_index, row in enumerate(split_metadata.itertuples()):
            midi_path = os.path.join(root_directory, row.midi_filename)
            pitches = piece_to_pitches(midi_path)
            key = f"{split}/{piece_index:04d}"
            arrays[key] = pitches
            rows.append(
                {
                    "key": key,
                    "split": split,
                    "composer": row.canonical_composer,
                    "title": row.canonical_title,
                    "midi": row.midi_filename,
                    "duration_s": row.duration,
                    "n_notes": int(len(pitches)),
                }
            )
    np.savez_compressed(output_path, **arrays)
    pieces_frame = pd.DataFrame(rows)
    pieces_frame.to_csv(output_path.replace(".npz", "_pieces.csv"), index=False)
    summary = pieces_frame.groupby("split").agg(
        pieces=("key", "count"),
        notes=("n_notes", "sum"),
        hours=("duration_s", total_hours),
    )
    print(summary)
    return summary


def load_cache(cache_path):
    pieces_by_split = {"train": [], "validation": [], "test": []}
    with np.load(cache_path) as archive:
        for key in sorted(archive.files):
            split_name = key.split("/")[0]
            pieces_by_split[split_name].append(archive[key].astype(np.int64))
    return pieces_by_split


def make_windows(pieces, sequence_length, stride):
    """Build input windows and next-pitch targets strictly within each piece."""
    inputs = []
    targets = []
    for pitches in pieces:
        for start_index in range(0, len(pitches) - sequence_length, stride):
            inputs.append(pitches[start_index:start_index + sequence_length])
            targets.append(pitches[start_index + sequence_length])
    return np.stack(inputs), np.array(targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="folder with maestro-v3.0.0.csv")
    parser.add_argument("--out", dest="output_path", default="cache/maestro_pitches.npz")
    parser.add_argument("--train_pieces", type=int, default=150)
    parser.add_argument("--validation_pieces", type=int, default=25)
    parser.add_argument("--test_pieces", type=int, default=25)
    arguments = parser.parse_args()

    output_directory = os.path.dirname(arguments.output_path) or "."
    os.makedirs(output_directory, exist_ok=True)
    summary = build_cache(
        arguments.root,
        arguments.output_path,
        arguments.train_pieces,
        arguments.validation_pieces,
        arguments.test_pieces,
    )
    summary.to_json(arguments.output_path.replace(".npz", "_summary.json"))


if __name__ == "__main__":
    main()
