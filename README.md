# Next-Note Prediction and Piano Music Generation with an LSTM

CS-3410 / MAT-3211 Introduction to Machine Learning, final project (Option 2: Music Generation using Sequential Models).

This project trains a two-layer LSTM on MIDI pitch sequences from MAESTRO v3.0.0 to predict the next note, compares it against unigram and bigram frequency baselines (RQ1), compares context lengths of 32 and 128 notes on identical test targets (RQ2), and evaluates greedy decoding versus temperature sampling (`T = 0.7`, `1.0`, `1.3`) for MIDI generation (RQ3).

## Main results

Scored on the same 18,937 held-out test targets (every 4th note from position 128 onward across 25 test pieces):

| Model | Cross-entropy (nats) | Perplexity | Top-1 accuracy | Top-5 accuracy |
|---|---:|---:|---:|---:|
| Unigram | 3.98 | 53.5 | 3.4% | 14.1% |
| Bigram | 3.77 | 43.5 | 7.2% | 25.2% |
| L32 (LSTM, context 32) | 3.27 | 26.3 | 12.6% | 42.7% |
| L128 (LSTM, context 128) | 3.26 | 26.2 | 13.1% | 43.7% |

- **RQ1 (LSTM vs baselines):** Both LSTMs beat the frequency baselines, cutting perplexity from 53.5 (unigram) and 43.5 (bigram) to 26.3 (`L32`) and 26.2 (`L128`), raising top-5 accuracy from 25.2% to 42.7% / 43.7%, and outperforming the bigram on all 25 test pieces.
- **RQ2 (Context length 32 vs 128):** There is no reliable difference between `L32` and `L128`. The `L32 - L128` cross-entropy difference is 0.004 nats (95% interval -0.010 to 0.019), and the top-1 accuracy difference is -0.46 percentage points (95% interval -1.09 to 0.14). Both intervals contain zero, and `L128` is better on 14 of 25 pieces. Because each model was trained once with one seed, these intervals reflect which test pieces were tested rather than training randomness.
- **RQ3 (Greedy vs temperature sampling):** Greedy decoding loops on 2 to 4 pitches, with 97% repeated 4-note patterns. `T = 1.0` is closest to real music in pitch entropy (4.91 vs 4.88 bits). `T = 0.7` repeats more than real music, and `T = 1.3` is more varied than real music. Matching these statistics does not mean the generated music is coherent.

## Setup

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the MAESTRO v3.0.0 MIDI-only archive (`https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip`, about 56 MB) and extract it in the repository root so that `maestro-v3.0.0/maestro-v3.0.0.csv` exists. The notebook downloads and extracts it automatically if missing.

## Quick start (notebook)

Open `music_generation.ipynb` in Jupyter from the repository root, or open it in Google Colab (select `Runtime -> Change runtime type -> T4 GPU` if retraining). By default, `TRAIN_FROM_SCRATCH = False`, so the notebook skips training, uses the saved checkpoints in `runs/`, runs evaluation and plotting, shows all tables and figures, and plays synthesized audio in a few minutes. Set `TRAIN_FROM_SCRATCH = True` to retrain both models (about 2 hours on CPU, well under half an hour on a GPU).

## Running the scripts one by one

Run all commands from the repository root:

```bash
# 1. Build the pitch-token cache (150 train / 25 validation / 25 test pieces, seed 0)
python src/data.py --root maestro-v3.0.0 --out cache/maestro_pitches.npz

# 2. Train both context-length configurations (optional: checkpoints are already in runs/)
python src/train.py --cache cache/maestro_pitches.npz --sequence_length 32 --epochs 10 --max_train_windows 100000 --name L32
python src/train.py --cache cache/maestro_pitches.npz --sequence_length 128 --epochs 8 --max_train_windows 100000 --name L128

# 3. Evaluate on identical test targets, run bootstrap comparison, and generate MIDI files
python src/evaluate.py --cache cache/maestro_pitches.npz --runs L32 L128 --generation_run L128

# 4. Generate all four figures
python src/plots.py --runs L32 L128
```

## Running the checks

```bash
python tests/test_pipeline.py
```

This runs assert-based checks for within-piece windowing, `PitchLSTM` output shapes, continuation statistics on a toy sequence, and the piece-level bootstrap.

## Folder structure

```text
.
├── music_generation.ipynb   # Main notebook (Colab and local)
├── requirements.txt         # Python dependencies
├── src/
│   ├── data.py              # MIDI parsing, (onset, pitch) sorting, cache and windowing
│   ├── model.py             # PitchLSTM: embedding -> 2-layer LSTM -> linear
│   ├── train.py             # Training loop with Adam and early stopping
│   ├── evaluate.py          # Same-target test evaluation, bootstrap intervals, MIDI generation
│   └── plots.py             # Learning curves, test comparison, piano roll, per-piece perplexity
├── tests/
│   └── test_pipeline.py     # Pipeline unit checks
├── runs/
│   ├── L32/                 # Saved checkpoint, metrics.json, history.json (context 32)
│   └── L128/                # Saved checkpoint, metrics.json, history.json (context 128)
├── results/
│   ├── results.json         # Evaluation metrics, bootstrap intervals, generation statistics
│   ├── maestro_pitches_pieces.csv, maestro_pitches_summary.json  # Pieces used and totals per split
│   ├── figures/             # PNG figures written by src/plots.py
│   └── midi/                # Generated and real continuation MIDI files
├── IML_Final_Project_Report.pdf  # Final written report
├── report/                  # LaTeX source (report.tex) and a copy of the report PDF
└── presentation/            # Slides and viva notes (separate from the project code)
```

## Generated MIDI files

`src/evaluate.py` writes 15 MIDI files into `results/midi/` for three held-out test seeds (`seed0`, `seed1`, `seed2`):

- `seed<id>_real.mid`: real 200-note continuation from the test piece
- `seed<id>_greedy.mid`: greedy decoding continuation
- `seed<id>_T0.7.mid`, `seed<id>_T1.0.mid`, `seed<id>_T1.3.mid`: temperature-sampled continuations

Each file plays at a fixed 0.25 seconds per note: the first 128 notes (32 seconds, velocity 50) are the quieter real seed, and the remaining 200 notes (50 seconds, velocity 80) are the louder continuation.

## Data and licence

Data: MAESTRO v3.0.0 — Curtis Hawthorne, Andriy Stasyuk, Adam Roberts, Ian Simon, Cheng-Zhi Anna Huang, Sander Dieleman, Erich Elsen, Jesse Engel, and Douglas Eck (2019), "Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset", ICLR.

MAESTRO v3.0.0 is licensed under **CC BY-NC-SA 4.0**. The generated MIDI files in `results/midi/` are derived from MAESTRO and are shared under the same **CC BY-NC-SA 4.0** licence (non-commercial use).
