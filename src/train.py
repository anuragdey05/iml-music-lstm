"""Train and evaluate one configuration, plus the frequency baselines.

Example:
  python src/train.py --cache cache/maestro_pitches.npz --seq_len 32 --name L32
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

from data import VOCAB, load_cache, make_windows
from model import PitchLSTM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def topk_acc(logits, y, k):
    return (logits.topk(k, dim=1).indices == y[:, None]).any(1).float().mean().item()


def evaluate_logits(logp, y):
    """logp: (N,128) log-probabilities. Returns CE (nats), perplexity, top-1/5."""
    ce = -logp[torch.arange(len(y)), y].mean().item()
    return {"cross_entropy": ce, "perplexity": math.exp(ce),
            "top1": topk_acc(logp, y, 1), "top5": topk_acc(logp, y, 5)}


def baselines(train_pieces, X, Y):
    """Unigram: always predict the training pitch frequencies.
    Bigram: P(next | previous pitch), add-one smoothing."""
    allp = np.concatenate(train_pieces)
    uni = np.bincount(allp, minlength=VOCAB) + 1.0
    uni = torch.tensor(np.log(uni / uni.sum()), dtype=torch.float32)
    big = np.ones((VOCAB, VOCAB))
    for p in train_pieces:
        np.add.at(big, (p[:-1], p[1:]), 1)
    big = torch.tensor(np.log(big / big.sum(1, keepdims=True)), dtype=torch.float32)
    y = torch.tensor(Y)
    return {"unigram": evaluate_logits(uni.expand(len(y), -1), y),
            "bigram": evaluate_logits(big[torch.tensor(X[:, -1])], y)}


@torch.no_grad()
def evaluate_model(model, loader):
    model.eval()
    out, ys = [], []
    for xb, yb in loader:
        logits, _ = model(xb.to(DEVICE))
        out.append(F.log_softmax(logits, 1).cpu()); ys.append(yb)
    return evaluate_logits(torch.cat(out), torch.cat(ys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seq_len", type=int, default=32)
    ap.add_argument("--max_train_windows", type=int, default=150_000)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    run = os.path.join("runs", a.name); os.makedirs(run, exist_ok=True)

    pieces = load_cache(a.cache)
    # Stride chosen so every config sees about the same number of training windows.
    n_notes = sum(len(p) for p in pieces["train"])
    stride = max(1, n_notes // a.max_train_windows)
    Xtr, Ytr = make_windows(pieces["train"], a.seq_len, stride)
    Xva, Yva = make_windows(pieces["validation"], a.seq_len, a.seq_len)  # non-overlapping
    Xte, Yte = make_windows(pieces["test"], a.seq_len, a.seq_len)
    sizes = {"train_windows": len(Xtr), "val_windows": len(Xva), "test_windows": len(Xte),
             "train_stride": stride}
    print(sizes)

    t = lambda X, Y: TensorDataset(torch.tensor(X), torch.tensor(Y))
    tr = DataLoader(t(Xtr, Ytr), batch_size=a.batch, shuffle=True)
    va = DataLoader(t(Xva, Yva), batch_size=1024)
    te = DataLoader(t(Xte, Yte), batch_size=1024)

    model = PitchLSTM(hidden=a.hidden, layers=a.layers).to(DEVICE)
    print("device:", DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    best, bad, hist = float("inf"), 0, []
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot, n = 0.0, 0
        for xb, yb in tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits, _ = model(xb)
            loss = F.cross_entropy(logits, yb)  # categorical loss over 128 pitches
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item() * len(yb); n += len(yb)
        v = evaluate_model(model, va); sched.step(v["cross_entropy"])
        hist.append({"epoch": ep, "train_ce": tot / n, **{f"val_{k}": x for k, x in v.items()},
                     "secs": round(time.time() - t0, 1)})
        print(hist[-1], flush=True)
        if v["cross_entropy"] < best - 1e-4:
            best, bad = v["cross_entropy"], 0
            torch.save({"model": model.state_dict(), "args": vars(a)}, os.path.join(run, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=DEVICE)["model"])
    res = {"config": vars(a), "data": sizes,
           "test": evaluate_model(model, te), "val": evaluate_model(model, va),
           "baselines_test": baselines(pieces["train"], Xte, Yte),
           "params": sum(p.numel() for p in model.parameters())}
    json.dump(res, open(os.path.join(run, "metrics.json"), "w"), indent=2)
    json.dump(hist, open(os.path.join(run, "history.json"), "w"), indent=2)
    print(json.dumps(res["test"]), json.dumps(res["baselines_test"]))


if __name__ == "__main__":
    main()
