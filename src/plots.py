"""Figures for the report: learning curves and model-vs-baseline bars."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = sys.argv[1:] or ["L32", "L128"]
os.makedirs("results/figures", exist_ok=True)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for r in runs:
    h = json.load(open(f"runs/{r}/history.json"))
    ep = [x["epoch"] for x in h]
    ax[0].plot(ep, [x["train_ce"] for x in h], "--", label=f"{r} train")
    ax[0].plot(ep, [x["val_cross_entropy"] for x in h], "-", label=f"{r} val")
    ax[1].plot(ep, [x["val_top1"] for x in h], label=f"{r} top-1")
    ax[1].plot(ep, [x["val_top5"] for x in h], ":", label=f"{r} top-5")
ax[0].set(xlabel="epoch", ylabel="cross-entropy (nats)", title="Learning curves")
ax[1].set(xlabel="epoch", ylabel="accuracy", title="Validation accuracy")
for a in ax: a.legend(fontsize=8); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig("results/figures/learning_curves.png", dpi=150)

res = json.load(open("results/results.json"))
names = ["unigram", "bigram"] + list(res["models"])
vals = [res["baselines"]["unigram"], res["baselines"]["bigram"]] + list(res["models"].values())
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
for a, key, lab in zip(ax, ["perplexity", "top1", "top5"], ["perplexity (lower better)", "top-1 accuracy", "top-5 accuracy"]):
    a.bar(names, [v[key] for v in vals], color=["#999", "#bbb"] + ["#3b6ea5", "#c8553d"][:len(vals) - 2])
    a.set_title(lab); a.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig("results/figures/test_comparison.png", dpi=150)
print("saved figures")
