# Next-note prediction and piano music generation with an LSTM

CS-3410 / MAT-3211 Introduction to Machine Learning, final project (Option 2: Music Generation using Sequential Models).

We train an LSTM on piano performances from MAESTRO v3.0.0 to predict the next MIDI pitch from the preceding notes, compare it with frequency baselines, compare two context lengths, and generate MIDI continuations with greedy decoding and temperature sampling.

## Run on Colab

Open `iml_music_lstm_colab.ipynb` in Google Colab (File, then Upload notebook, or open it from GitHub), set the runtime to a T4 GPU and run all cells. It downloads MAESTRO, trains both models, evaluates them and lets you download the outputs. Trained checkpoints and results from our run are already in `runs/` and `results/`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch pretty_midi numpy pandas matplotlib
```

Download the MIDI-only archive (about 56 MB) from the MAESTRO page on magenta.tensorflow.org and unzip it, so that `maestro-v3.0.0/maestro-v3.0.0.csv` exists.

## Run

```bash
# 1. Parse MIDI to pitch tokens (seeded subset of the official splits: 150 / 25 / 25 pieces)
python src/data.py --root path/to/maestro-v3.0.0 --out cache/maestro_pitches.npz

# 2. Train the two configurations (about 30 min and 90 min on a 4-core CPU)
python src/train.py --cache cache/maestro_pitches.npz --seq_len 32  --epochs 10 --max_train_windows 100000 --name L32
python src/train.py --cache cache/maestro_pitches.npz --seq_len 128 --epochs 8  --max_train_windows 100000 --name L128

# 3. Evaluate both on identical test targets, then generate MIDI continuations
python src/evaluate.py --cache cache/maestro_pitches.npz --runs L32 L128 --gen_run L128

# 4. Figures
python src/plots.py L32 L128
```

Outputs: `runs/<name>/metrics.json` and `history.json`, `results/results.json`, `results/midi/*.mid`, `results/figures/*.png`. All randomness is seeded (seed 0).

## Files

| File | What it does |
|---|---|
| `src/data.py` | Reads MIDI, sorts notes by (onset, pitch), keeps pitch tokens, builds windows within each piece |
| `src/model.py` | Embedding (128 to 64) then a 2-layer LSTM (256 units) then a linear layer to 128 pitch scores |
| `src/train.py` | Cross-entropy training with Adam, early stopping on validation loss; unigram and bigram baselines |
| `src/evaluate.py` | Same-target comparison of context lengths; greedy vs temperature generation; repetition and diversity statistics; MIDI export |
| `src/plots.py` | Learning curves and test comparison charts |

## Data and licence

MAESTRO v3.0.0 (Hawthorne et al., 2019, "Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset", ICLR). Licensed CC BY-NC-SA 4.0. The generated MIDI files are derived from it and are shared under the same licence, for non-commercial use.
