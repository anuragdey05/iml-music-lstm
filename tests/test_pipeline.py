"""Plain assert-based checks for the music-generation pipeline.

Run from the repository root with:
  python tests/test_pipeline.py
"""
import math
import os
import sys

import numpy as np
import torch

SOURCE_DIRECTORY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "src")
)
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from data import make_windows
from evaluate import bootstrap_difference, continuation_statistics
from model import PitchLSTM


def test_make_windows():
    first_piece = np.array([10, 11, 12, 13, 14, 15], dtype=np.int64)
    second_piece = np.array([50, 51, 52, 53, 54], dtype=np.int64)
    inputs, targets = make_windows([first_piece, second_piece], sequence_length=3, stride=1)

    assert inputs.shape == (5, 3)
    assert targets.shape == (5,)
    expected_targets = np.array([13, 14, 15, 53, 54], dtype=np.int64)
    assert np.array_equal(targets, expected_targets)

    for window, target in zip(inputs, targets):
        combined = np.append(window, target)
        in_first_piece = np.all(combined < 20)
        in_second_piece = np.all(combined >= 50)
        assert in_first_piece or in_second_piece
        assert np.array_equal(combined[1:], combined[:-1] + 1)


def test_model_output_shape():
    model = PitchLSTM(hidden_size=32, number_of_layers=2)
    batch_size = 4
    sequence_length = 16
    sample_inputs = torch.randint(0, 128, (batch_size, sequence_length))
    logits = model(sample_inputs)
    assert logits.shape == (batch_size, 128)


def test_continuation_statistics():
    # Counts: 60 (4/8 = 0.5), 62 (2/8 = 0.25), 64 (2/8 = 0.25) -> entropy = 1.5 bits.
    # Adjacent pairs: 7 total, 2 equal ((60, 60) twice) -> immediate_repeat_rate = 2/7.
    # Longest same-pitch run: 2 (two consecutive 60s).
    # 4-grams: 5 total, 4 unique ((60, 60, 62, 64) appears twice) -> share = 1 - 4/5 = 0.2.
    # Pitch range: 64 - 60 = 4.
    toy_sequence = [60, 60, 62, 64, 60, 60, 62, 64]
    statistics = continuation_statistics(toy_sequence)

    assert statistics["unique_pitches"] == 3
    assert math.isclose(statistics["pitch_entropy_bits"], 1.5, abs_tol=1e-9)
    assert math.isclose(statistics["immediate_repeat_rate"], 2 / 7, abs_tol=1e-9)
    assert statistics["longest_same_pitch_run"] == 2
    assert math.isclose(statistics["repeated_4gram_share"], 0.2, abs_tol=1e-9)
    assert statistics["pitch_range"] == 4


def test_bootstrap_difference():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    piece_indices = np.array([0, 0, 1, 1, 2, 2])
    summary = bootstrap_difference(values, values, piece_indices, repetitions=200, seed=0)

    assert summary["mean_difference"] == 0.0
    assert summary["ci_low"] == 0.0
    assert summary["ci_high"] == 0.0


def main():
    test_make_windows()
    test_model_output_shape()
    test_continuation_statistics()
    test_bootstrap_difference()
    print("all checks passed")


if __name__ == "__main__":
    main()
