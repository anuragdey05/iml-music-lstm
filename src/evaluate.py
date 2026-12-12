"""Fair comparison of sequence lengths + generation experiments.

1. Evaluate every trained model on the SAME test targets: each note at
   position >= 128 in a test piece (every 4th note), so the L=32 and L=128
   models are scored on identical predictions, only their context differs.
2. Generation: take held-out seeds from test pieces, continue each seed for
   N notes with greedy decoding and temperature sampling (T = 0.7, 1.0, 1.3),
   save MIDI files and compute repetition / diversity statistics.

Example:
  python src/evaluate.py --cache cache/maestro_pitches.npz --runs L32 L128 --gen_run L128
"""
import argparse
import json
import math
import os

import numpy as np
import pretty_midi
import torch
import torch.nn.functional as F

from data import load_cache
from model import PitchLSTM
from train import baselines, evaluate_logits

MAX_CTX = 128


def load(run):
    ck = torch.load(os.path.join("runs", run, "best.pt"), map_location="cpu")
    a = ck["args"]
    m = PitchLSTM(hidden=a["hidden"], layers=a["layers"])
    m.load_state_dict(ck["model"]); m.eval()
    return m, a["seq_len"]


def common_targets(pieces, step=4):
    X, Y = [], []
    for p in pieces:
        for t in range(MAX_CTX, len(p), step):
            X.append(p[t - MAX_CTX:t]); Y.append(p[t])
    return np.stack(X), np.array(Y)


@torch.no_grad()
def score(model, L, X, Y, bs=1024):
    out = []
    for i in range(0, len(X), bs):
        logits, _ = model(torch.tensor(X[i:i + bs, -L:]))
        out.append(F.log_softmax(logits, 1))
    return evaluate_logits(torch.cat(out), torch.tensor(Y))


@torch.no_grad()
def generate(model, L, seed, n, temperature=None, rng=None):
    seq = list(seed)
    for _ in range(n):
        logits, _ = model(torch.tensor([seq[-L:]]))
        if temperature is None:  # greedy
            nxt = int(logits.argmax())
        else:
            p = F.softmax(logits[0] / temperature, 0).numpy().astype(np.float64)
            nxt = int(rng.choice(128, p=p / p.sum()))
        seq.append(nxt)
    return seq[len(seed):]


def stats(gen):
    g = np.array(gen)
    counts = np.bincount(g, minlength=128); p = counts[counts > 0] / len(g)
    longest, run = 1, 1
    for a, b in zip(g[:-1], g[1:]):
        run = run + 1 if a == b else 1; longest = max(longest, run)
    # share of 4-note patterns that already appeared earlier in the continuation
    grams = [tuple(g[i:i + 4]) for i in range(len(g) - 3)]
    rep4 = 1 - len(set(grams)) / max(1, len(grams))
    return {"unique_pitches": int((counts > 0).sum()),
            "pitch_entropy_bits": float(-(p * np.log2(p)).sum()),
            "immediate_repeat_rate": float((g[1:] == g[:-1]).mean()),
            "longest_same_pitch_run": int(longest),
            "repeated_4gram_share": float(rep4),
            "pitch_range": int(g.max() - g.min())}


def to_midi(pitches, path, dur=0.25, vel=80, seed=None):
    pm = pretty_midi.PrettyMIDI(); inst = pretty_midi.Instrument(program=0)
    t = 0.0
    for i, p in enumerate(list(seed or []) + list(pitches)):
        v = 50 if seed is not None and i < len(seed) else vel  # seed quieter
        inst.notes.append(pretty_midi.Note(velocity=v, pitch=int(p), start=t, end=t + dur))
        t += dur
    pm.instruments.append(inst); pm.write(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--gen_run", required=True)
    ap.add_argument("--n_seeds", type=int, default=3)
    ap.add_argument("--gen_len", type=int, default=200)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "midi"), exist_ok=True)
    pieces = load_cache(a.cache)

    X, Y = common_targets(pieces["test"])
    res = {"common_test_targets": int(len(Y)), "models": {},
           "baselines": baselines(pieces["train"], X, Y)}
    for r in a.runs:
        m, L = load(r); res["models"][r] = {"seq_len": L, **score(m, L, X, Y)}
    print(json.dumps(res, indent=2))

    # generation from held-out seeds (first MAX_CTX notes of 3 test pieces)
    m, L = load(a.gen_run)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(pieces["test"]), size=a.n_seeds, replace=False)
    gen = []
    for s, i in enumerate(idx):
        p = pieces["test"][i]; start = len(p) // 3
        seed = p[start:start + MAX_CTX].tolist()
        real = p[start + MAX_CTX:start + MAX_CTX + a.gen_len].tolist()
        row = {"seed_id": s, "test_piece_index": int(i), "real_continuation": stats(real)}
        to_midi(real, os.path.join(a.out, "midi", f"seed{s}_real.mid"), seed=seed)
        for name, T in [("greedy", None), ("T0.7", 0.7), ("T1.0", 1.0), ("T1.3", 1.3)]:
            g = generate(m, L, seed, a.gen_len, T, rng)
            row[name] = stats(g)
            to_midi(g, os.path.join(a.out, "midi", f"seed{s}_{name}.mid"), seed=seed)
        gen.append(row)
    res["generation"] = gen
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
