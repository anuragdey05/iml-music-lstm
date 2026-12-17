"""Fair comparison of sequence lengths and generation experiments.

1. Evaluate every trained model on the SAME test targets: each note at
   position >= 128 in a test piece (every 4th note), so the L=32 and L=128
   models are scored on identical predictions, only their context differs.
2. Compute piece-level cluster bootstrap confidence intervals when comparing
   two runs, and per-piece perplexities for the bigram baseline and each model.
3. Generation: take held-out seeds from test pieces, continue each seed for
   generation_length notes with greedy decoding and temperature sampling
   (T = 0.7, 1.0, 1.3), save MIDI files, and compute repetition / diversity
   statistics.

Example:
  python src/evaluate.py --cache cache/maestro_pitches.npz --runs L32 L128 --generation_run L128
"""
import argparse
import json
import math
import os

import numpy as np
import pretty_midi
import torch
import torch.nn.functional as F

from data import VOCABULARY_SIZE, load_cache
from model import PitchLSTM
from train import compute_metrics

MAXIMUM_CONTEXT_LENGTH = 128


def load_model(run_name):
    checkpoint_path = os.path.join("runs", run_name, "best.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    saved_arguments = checkpoint["arguments"]
    model = PitchLSTM(
        hidden_size=saved_arguments["hidden_size"],
        number_of_layers=saved_arguments["number_of_layers"],
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, saved_arguments["sequence_length"]


def baselines(train_pieces, inputs, targets):
    """Unigram: always predict the training pitch frequencies.
    Bigram: P(next | previous pitch), add-one smoothing.
    """
    all_pitches = np.concatenate(train_pieces)
    unigram_counts = np.bincount(all_pitches, minlength=VOCABULARY_SIZE) + 1.0
    unigram_log_probabilities = torch.tensor(
        np.log(unigram_counts / unigram_counts.sum()),
        dtype=torch.float32,
    )

    bigram_counts = np.ones((VOCABULARY_SIZE, VOCABULARY_SIZE))
    for pitches in train_pieces:
        np.add.at(bigram_counts, (pitches[:-1], pitches[1:]), 1)
    bigram_probabilities = bigram_counts / bigram_counts.sum(axis=1, keepdims=True)
    bigram_log_table = torch.tensor(np.log(bigram_probabilities), dtype=torch.float32)

    target_tensor = torch.tensor(targets)
    unigram_predictions = unigram_log_probabilities.expand(len(target_tensor), -1)
    bigram_predictions = bigram_log_table[torch.tensor(inputs[:, -1])]

    summary = {
        "unigram": compute_metrics(unigram_predictions, target_tensor),
        "bigram": compute_metrics(bigram_predictions, target_tensor),
    }
    row_indices = torch.arange(len(target_tensor))
    bigram_negative_log_likelihood = (-bigram_predictions[row_indices, target_tensor]).numpy()
    return summary, bigram_negative_log_likelihood


def common_targets(pieces, step=4):
    inputs = []
    targets = []
    piece_indices = []
    for piece_index, pitches in enumerate(pieces):
        for position in range(MAXIMUM_CONTEXT_LENGTH, len(pitches), step):
            inputs.append(pitches[position - MAXIMUM_CONTEXT_LENGTH:position])
            targets.append(pitches[position])
            piece_indices.append(piece_index)
    return np.stack(inputs), np.array(targets), np.array(piece_indices)


def bootstrap_difference(first_values, second_values, piece_indices, repetitions=1000, seed=0):
    """Piece-level (cluster) bootstrap for the mean of (first_values - second_values)."""
    differences = np.asarray(first_values, dtype=np.float64) - np.asarray(second_values, dtype=np.float64)
    unique_pieces, inverse_indices = np.unique(piece_indices, return_inverse=True)
    number_of_pieces = len(unique_pieces)

    piece_sums = np.bincount(inverse_indices, weights=differences, minlength=number_of_pieces)
    piece_counts = np.bincount(inverse_indices, minlength=number_of_pieces)

    random_generator = np.random.default_rng(seed)
    sampled_pieces = random_generator.integers(
        0,
        number_of_pieces,
        size=(repetitions, number_of_pieces),
    )
    sampled_sums = piece_sums[sampled_pieces].sum(axis=1)
    sampled_counts = piece_counts[sampled_pieces].sum(axis=1)
    bootstrap_means = sampled_sums / sampled_counts

    confidence_low, confidence_high = np.percentile(bootstrap_means, [2.5, 97.5])
    return {
        "mean_difference": float(differences.mean()),
        "ci_low": float(confidence_low),
        "ci_high": float(confidence_high),
    }


def per_piece_perplexity(negative_log_likelihood, piece_indices):
    perplexities = []
    for piece_index in np.unique(piece_indices):
        mean_loss = negative_log_likelihood[piece_indices == piece_index].mean()
        perplexities.append(float(math.exp(mean_loss)))
    return perplexities


@torch.no_grad()
def score(model, sequence_length, inputs, targets, batch_size=1024):
    outputs = []
    for start_index in range(0, len(inputs), batch_size):
        batch = torch.tensor(inputs[start_index:start_index + batch_size, -sequence_length:])
        logits = model(batch)
        outputs.append(F.log_softmax(logits, dim=1))
    log_probabilities = torch.cat(outputs)
    target_tensor = torch.tensor(targets)

    summary_metrics = compute_metrics(log_probabilities, target_tensor)
    row_indices = torch.arange(len(target_tensor))
    negative_log_likelihood = (-log_probabilities[row_indices, target_tensor]).numpy()
    top1_predictions = log_probabilities.topk(1, dim=1).indices.squeeze(1)
    top1_correct = (top1_predictions == target_tensor).float().numpy()
    return summary_metrics, negative_log_likelihood, top1_correct


@torch.no_grad()
def generate_continuation(
    model,
    sequence_length,
    seed_pitches,
    generation_length,
    temperature=None,
    random_generator=None,
):
    sequence = list(seed_pitches)
    for _ in range(generation_length):
        context = torch.tensor([sequence[-sequence_length:]])
        logits = model(context)
        if temperature is None:  # greedy
            next_pitch = int(logits.argmax())
        else:
            probabilities = F.softmax(logits[0] / temperature, dim=0).numpy().astype(np.float64)
            next_pitch = int(
                random_generator.choice(VOCABULARY_SIZE, p=probabilities / probabilities.sum())
            )
        sequence.append(next_pitch)
    return sequence[len(seed_pitches):]


def continuation_statistics(generated_pitches):
    pitches = np.array(generated_pitches)
    counts = np.bincount(pitches, minlength=VOCABULARY_SIZE)
    probabilities = counts[counts > 0] / len(pitches)
    longest_run = 1
    current_run = 1
    for previous_pitch, current_pitch in zip(pitches[:-1], pitches[1:]):
        if previous_pitch == current_pitch:
            current_run += 1
        else:
            current_run = 1
        longest_run = max(longest_run, current_run)
    # Share of 4-note patterns that already appeared earlier in the continuation.
    four_grams = [tuple(pitches[position:position + 4]) for position in range(len(pitches) - 3)]
    repeated_four_gram_share = 1 - len(set(four_grams)) / max(1, len(four_grams))
    return {
        "unique_pitches": int((counts > 0).sum()),
        "pitch_entropy_bits": float(-(probabilities * np.log2(probabilities)).sum()),
        "immediate_repeat_rate": float((pitches[1:] == pitches[:-1]).mean()),
        "longest_same_pitch_run": int(longest_run),
        "repeated_4gram_share": float(repeated_four_gram_share),
        "pitch_range": int(pitches.max() - pitches.min()),
    }


def write_midi(pitches, output_path, note_duration=0.25, velocity=80, seed=None):
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    onset_time = 0.0
    all_pitches = list(seed or []) + list(pitches)
    for note_index, pitch in enumerate(all_pitches):
        # Seed notes are played quieter so the continuation stands out.
        note_velocity = 50 if seed is not None and note_index < len(seed) else velocity
        note = pretty_midi.Note(
            velocity=note_velocity,
            pitch=int(pitch),
            start=onset_time,
            end=onset_time + note_duration,
        )
        instrument.notes.append(note)
        onset_time += note_duration
    midi.instruments.append(instrument)
    midi.write(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--generation_run", required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--generation_length", type=int, default=200)
    parser.add_argument("--output", default="results")
    arguments = parser.parse_args()

    os.makedirs(os.path.join(arguments.output, "midi"), exist_ok=True)
    pieces = load_cache(arguments.cache)

    inputs, targets, piece_indices = common_targets(pieces["test"])
    baseline_metrics, bigram_negative_log_likelihood = baselines(
        pieces["train"],
        inputs,
        targets,
    )
    results = {
        "common_test_targets": int(len(targets)),
        "models": {},
        "baselines": baseline_metrics,
        "per_piece": {
            "bigram": per_piece_perplexity(bigram_negative_log_likelihood, piece_indices),
        },
    }

    per_target_losses = {}
    per_target_top1 = {}
    for run_name in arguments.runs:
        model, sequence_length = load_model(run_name)
        model_metrics, negative_log_likelihood, top1_correct = score(
            model,
            sequence_length,
            inputs,
            targets,
        )
        results["models"][run_name] = {
            "sequence_length": sequence_length,
            **model_metrics,
        }
        results["per_piece"][run_name] = per_piece_perplexity(
            negative_log_likelihood,
            piece_indices,
        )
        per_target_losses[run_name] = negative_log_likelihood
        per_target_top1[run_name] = top1_correct

    if len(arguments.runs) == 2:
        first_run, second_run = arguments.runs
        results["context_length_comparison"] = {
            "difference": f"{first_run} - {second_run}",
            "first_run": first_run,
            "second_run": second_run,
            "cross_entropy": bootstrap_difference(
                per_target_losses[first_run],
                per_target_losses[second_run],
                piece_indices,
            ),
            "top1_accuracy": bootstrap_difference(
                per_target_top1[first_run],
                per_target_top1[second_run],
                piece_indices,
            ),
        }

    print(json.dumps(results, indent=2))

    # Generation from held-out seeds: 128 consecutive notes starting one third
    # of the way into each selected test piece.
    generation_model, generation_sequence_length = load_model(arguments.generation_run)
    generation_random_generator = np.random.default_rng(0)
    selected_piece_indices = generation_random_generator.choice(
        len(pieces["test"]),
        size=arguments.seeds,
        replace=False,
    )
    decoding_settings = [
        ("greedy", None),
        ("T0.7", 0.7),
        ("T1.0", 1.0),
        ("T1.3", 1.3),
    ]
    generation_results = []
    for seed_index, test_piece_index in enumerate(selected_piece_indices):
        pitches = pieces["test"][test_piece_index]
        seed_start = len(pitches) // 3
        seed_pitches = pitches[seed_start:seed_start + MAXIMUM_CONTEXT_LENGTH].tolist()
        real_continuation = pitches[
            seed_start + MAXIMUM_CONTEXT_LENGTH:seed_start + MAXIMUM_CONTEXT_LENGTH + arguments.generation_length
        ].tolist()
        row = {
            "seed_id": seed_index,
            "test_piece_index": int(test_piece_index),
            "real_continuation": continuation_statistics(real_continuation),
        }
        write_midi(
            real_continuation,
            os.path.join(arguments.output, "midi", f"seed{seed_index}_real.mid"),
            seed=seed_pitches,
        )
        for decoding_name, temperature in decoding_settings:
            generated_pitches = generate_continuation(
                generation_model,
                generation_sequence_length,
                seed_pitches,
                arguments.generation_length,
                temperature=temperature,
                random_generator=generation_random_generator,
            )
            row[decoding_name] = continuation_statistics(generated_pitches)
            write_midi(
                generated_pitches,
                os.path.join(arguments.output, "midi", f"seed{seed_index}_{decoding_name}.mid"),
                seed=seed_pitches,
            )
        generation_results.append(row)

    results["generation"] = generation_results
    results_path = os.path.join(arguments.output, "results.json")
    with open(results_path, "w", encoding="utf-8") as results_file:
        json.dump(results, results_file, indent=2)


if __name__ == "__main__":
    main()
