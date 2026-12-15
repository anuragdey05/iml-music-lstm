"""Train one PitchLSTM configuration with early stopping on validation cross-entropy.

Example:
  python src/train.py --cache cache/maestro_pitches.npz --sequence_length 32 --name L32
Writes runs/<name>/{best.pt, metrics.json, history.json}.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from data import load_cache, make_windows
from model import PitchLSTM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def top_k_accuracy(logits, targets, top_k):
    top_predictions = logits.topk(top_k, dim=1).indices
    matches = (top_predictions == targets[:, None]).any(dim=1)
    return matches.float().mean().item()


def compute_metrics(log_probabilities, targets):
    """log_probabilities: (count, 128) log-probabilities.

    Returns cross-entropy (nats), perplexity, top-1 accuracy, and top-5 accuracy.
    """
    row_indices = torch.arange(len(targets))
    cross_entropy = -log_probabilities[row_indices, targets].mean().item()
    return {
        "cross_entropy": cross_entropy,
        "perplexity": math.exp(cross_entropy),
        "top1_accuracy": top_k_accuracy(log_probabilities, targets, 1),
        "top5_accuracy": top_k_accuracy(log_probabilities, targets, 5),
    }


def build_dataset(inputs, targets):
    return TensorDataset(torch.tensor(inputs), torch.tensor(targets))


@torch.no_grad()
def evaluate_model(model, data_loader):
    model.eval()
    all_log_probabilities = []
    all_targets = []
    for input_batch, target_batch in data_loader:
        logits = model(input_batch.to(DEVICE))
        all_log_probabilities.append(F.log_softmax(logits, dim=1).cpu())
        all_targets.append(target_batch)
    return compute_metrics(torch.cat(all_log_probabilities), torch.cat(all_targets))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--sequence_length", type=int, default=32)
    parser.add_argument("--max_train_windows", type=int, default=100_000)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--number_of_layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=2e-3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()

    torch.manual_seed(arguments.seed)
    np.random.seed(arguments.seed)

    run_directory = os.path.join("runs", arguments.name)
    os.makedirs(run_directory, exist_ok=True)
    checkpoint_path = os.path.join(run_directory, "best.pt")

    pieces = load_cache(arguments.cache)
    # Stride chosen so every configuration sees about the same number of training windows.
    total_train_notes = sum(len(pitches) for pitches in pieces["train"])
    train_stride = max(1, total_train_notes // arguments.max_train_windows)
    train_inputs, train_targets = make_windows(
        pieces["train"],
        arguments.sequence_length,
        train_stride,
    )
    validation_inputs, validation_targets = make_windows(
        pieces["validation"],
        arguments.sequence_length,
        arguments.sequence_length,
    )  # non-overlapping
    data_summary = {
        "train_windows": len(train_inputs),
        "validation_windows": len(validation_inputs),
        "train_stride": train_stride,
    }
    print(data_summary)

    train_loader = DataLoader(
        build_dataset(train_inputs, train_targets),
        batch_size=arguments.batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        build_dataset(validation_inputs, validation_targets),
        batch_size=1024,
    )

    model = PitchLSTM(
        hidden_size=arguments.hidden_size,
        number_of_layers=arguments.number_of_layers,
    ).to(DEVICE)
    print("device:", DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=arguments.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=0.5,
        patience=1,
    )
    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, arguments.epochs + 1):
        model.train()
        epoch_start_time = time.time()
        total_loss = 0.0
        total_examples = 0
        for input_batch, target_batch in train_loader:
            input_batch = input_batch.to(DEVICE)
            target_batch = target_batch.to(DEVICE)
            logits = model(input_batch)
            loss = F.cross_entropy(logits, target_batch)  # categorical loss over 128 pitches
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(target_batch)
            total_examples += len(target_batch)

        validation_metrics = evaluate_model(model, validation_loader)
        scheduler.step(validation_metrics["cross_entropy"])
        history_entry = {
            "epoch": epoch,
            "train_cross_entropy": total_loss / total_examples,
            "validation_cross_entropy": validation_metrics["cross_entropy"],
            "validation_perplexity": validation_metrics["perplexity"],
            "validation_top1_accuracy": validation_metrics["top1_accuracy"],
            "validation_top5_accuracy": validation_metrics["top5_accuracy"],
            "seconds": round(time.time() - epoch_start_time, 1),
        }
        history.append(history_entry)
        print(history_entry, flush=True)

        if validation_metrics["cross_entropy"] < best_validation_loss - 1e-4:
            best_validation_loss = validation_metrics["cross_entropy"]
            epochs_without_improvement = 0
            checkpoint = {"model": model.state_dict(), "arguments": vars(arguments)}
            torch.save(checkpoint, checkpoint_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= arguments.patience:
                break

    best_checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(best_checkpoint["model"])
    best_validation_metrics = evaluate_model(model, validation_loader)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    results = {
        "config": vars(arguments),
        "data": data_summary,
        "validation": best_validation_metrics,
        "parameters": parameter_count,
    }
    with open(os.path.join(run_directory, "metrics.json"), "w", encoding="utf-8") as metrics_file:
        json.dump(results, metrics_file, indent=2)
    with open(os.path.join(run_directory, "history.json"), "w", encoding="utf-8") as history_file:
        json.dump(history, history_file, indent=2)
    print(json.dumps(best_validation_metrics))


if __name__ == "__main__":
    main()
