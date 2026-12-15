"""Figures for the report: learning curves, test comparison, piano roll, and per-piece perplexity."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pretty_midi

MODEL_COLORS = ["#3b6ea5", "#c8553d", "#2a9d8f", "#e9c46a"]


def plot_learning_curves(run_names, figures_directory):
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for run_index, run_name in enumerate(run_names):
        color = MODEL_COLORS[run_index % len(MODEL_COLORS)]
        history_path = os.path.join("runs", run_name, "history.json")
        with open(history_path, "r", encoding="utf-8") as history_file:
            history = json.load(history_file)
        epochs = [entry["epoch"] for entry in history]
        axes[0].plot(
            epochs,
            [entry["train_cross_entropy"] for entry in history],
            "--",
            color=color,
            label=f"{run_name} train",
        )
        axes[0].plot(
            epochs,
            [entry["validation_cross_entropy"] for entry in history],
            "-",
            color=color,
            label=f"{run_name} validation",
        )
        axes[1].plot(
            epochs,
            [entry["validation_top1_accuracy"] for entry in history],
            "-",
            color=color,
            label=f"{run_name} top-1",
        )
        axes[1].plot(
            epochs,
            [entry["validation_top5_accuracy"] for entry in history],
            ":",
            color=color,
            label=f"{run_name} top-5",
        )
    axes[0].set(xlabel="epoch", ylabel="cross-entropy (nats)", title="Learning curves")
    axes[1].set(xlabel="epoch", ylabel="accuracy", title="Validation accuracy")
    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(os.path.join(figures_directory, "learning_curves.png"), dpi=150)
    plt.close(figure)


def plot_test_comparison(results, figures_directory):
    model_names = ["unigram", "bigram"] + list(results["models"])
    model_values = [
        results["baselines"]["unigram"],
        results["baselines"]["bigram"],
    ] + list(results["models"].values())
    bar_colors = ["#999999", "#bbbbbb"] + MODEL_COLORS[:len(model_values) - 2]

    metric_panels = [
        ("perplexity", "perplexity (lower better)", "{:.2f}"),
        ("top1_accuracy", "top-1 accuracy", "{:.3f}"),
        ("top5_accuracy", "top-5 accuracy", "{:.3f}"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for axis, (metric_key, metric_label, number_format) in zip(axes, metric_panels):
        bar_values = [metrics[metric_key] for metrics in model_values]
        bars = axis.bar(model_names, bar_values, color=bar_colors)
        axis.set_ylim(0, max(bar_values) * 1.15)
        for bar, value in zip(bars, bar_values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                number_format.format(value),
                horizontalalignment="center",
                verticalalignment="bottom",
                fontsize=8,
            )
        axis.set_title(metric_label)
        axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(os.path.join(figures_directory, "test_comparison.png"), dpi=150)
    plt.close(figure)


def plot_pianoroll(figures_directory):
    panels = [
        ("Real continuation", os.path.join("results", "midi", "seed0_real.mid")),
        ("Greedy", os.path.join("results", "midi", "seed0_greedy.mid")),
        ("Temperature 1.0", os.path.join("results", "midi", "seed0_T1.0.mid")),
    ]
    figure, axes = plt.subplots(3, 1, figsize=(10, 6.2), sharex=True)
    for axis, (panel_title, midi_path) in zip(axes, panels):
        midi = pretty_midi.PrettyMIDI(midi_path)
        notes = midi.instruments[0].notes
        seed_times = [note.start for note in notes if note.velocity == 50]
        seed_pitches = [note.pitch for note in notes if note.velocity == 50]
        continuation_times = [note.start for note in notes if note.velocity == 80]
        continuation_pitches = [note.pitch for note in notes if note.velocity == 80]

        axis.scatter(
            seed_times,
            seed_pitches,
            s=5,
            marker="s",
            color="#999999",
            linewidths=0,
        )
        axis.scatter(
            continuation_times,
            continuation_pitches,
            s=5,
            marker="s",
            color="#c8553d",
            linewidths=0,
        )
        axis.set_title(panel_title, loc="left", fontsize=10)
        axis.set_ylabel("pitch")
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("time (s): grey = 128-note seed, red = continuation")
    figure.tight_layout()
    figure.savefig(os.path.join(figures_directory, "pianoroll_seed0.png"), dpi=150)
    plt.close(figure)


def plot_per_piece_perplexity(results, run_names, figures_directory):
    per_piece = results["per_piece"]
    sort_reference = "L128" if "L128" in per_piece else run_names[-1]
    order = np.argsort(np.array(per_piece[sort_reference]))
    piece_positions = np.arange(1, len(order) + 1)

    series_names = ["bigram"] + list(run_names)
    series_colors = ["#888888"] + MODEL_COLORS
    series_markers = ["^", "o", "s", "D", "v"]

    figure, axis = plt.subplots(figsize=(9, 4.0))
    for series_index, series_name in enumerate(series_names):
        sorted_values = np.array(per_piece[series_name])[order]
        axis.scatter(
            piece_positions,
            sorted_values,
            s=32,
            color=series_colors[series_index % len(series_colors)],
            marker=series_markers[series_index % len(series_markers)],
            label=series_name,
        )
    axis.set_xlabel(f"test piece (sorted by {sort_reference} perplexity)")
    axis.set_ylabel("perplexity")
    axis.set_title("Per-piece test perplexity")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(os.path.join(figures_directory, "per_piece_perplexity.png"), dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["L32", "L128"])
    arguments = parser.parse_args()

    figures_directory = os.path.join("results", "figures")
    os.makedirs(figures_directory, exist_ok=True)

    plot_learning_curves(arguments.runs, figures_directory)
    with open(os.path.join("results", "results.json"), "r", encoding="utf-8") as results_file:
        results = json.load(results_file)
    plot_test_comparison(results, figures_directory)
    plot_pianoroll(figures_directory)
    plot_per_piece_perplexity(results, arguments.runs, figures_directory)
    print("saved figures")


if __name__ == "__main__":
    main()
