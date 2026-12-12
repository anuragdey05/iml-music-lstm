# Slide outline: IML final project (music generation)

Ten slides, about 10 minutes, split across three speakers. Each slide has what goes on it and what to say. Figures are in `results/figures/`, MIDI files in `results/midi/`. Check the time limit your TFs gave before you trim or add.

---

## Speaker 1: problem, data, model (slides 1 to 4)

### 1. Title
- "Next-note prediction and piano music generation with an LSTM"
- Group names, CS-3410 / MAT-3211, Dec 15
- Say: we treated piano music as a sequence of pitch tokens and asked how well an LSTM can predict, and then continue, real performances.

### 2. Task and research questions
- Input: the last L pitches (0 to 127). Output: a probability for each of the 128 possible next pitches.
- RQ1: does an LSTM beat frequency baselines? RQ2: does more context (32 vs 128 notes) help? RQ3: how does decoding (greedy vs temperature) change the music?
- Say: prediction and generation use the same model; generation just feeds predictions back in.

### 3. Data: MAESTRO v3.0.0
- Table: train 150 pieces / 758k notes / 22 h; validation 25 / 118k / 3.7 h; test 25 / 79k / 2.1 h
- Seeded subset of the official splits, so no performance is in two splits
- Notes sorted by onset, chords flattened low to high, only pitch kept
- Windows built inside each piece; training stride 7, about 106k windows each
- Say: why a subset (CPU training) and why windows never cross pieces (no leakage).

### 4. Model
- Diagram: pitch IDs (B, L) → Embedding 64 → (B, L, 64) → 2-layer LSTM 256 → last hidden state (B, 256) → Linear → (B, 128) logits
- About 0.9M parameters; cross-entropy; Adam 2e-3; batch 256; dropout 0.2; clip 1.0; early stopping
- Say: walk the tensor shapes out loud. This is the slide the viva will come back to (see VIVA_PREP.md).

---

## Speaker 2: training and prediction results (slides 5 to 7)

### 5. Training curves
- Figure: `learning_curves.png`
- Say: validation loss bottoms out at epoch 4 (L = 32) and 5 (L = 128), then rises while training loss keeps falling. That's overfitting, and early stopping keeps the best epoch.

### 6. Prediction results (RQ1)
- Figure: `test_comparison.png`, plus the table:

| Model | Perplexity | Top-1 | Top-5 |
|---|---|---|---|
| Unigram | 53.5 | 3.4% | 14.1% |
| Bigram | 43.5 | 7.2% | 25.2% |
| LSTM L = 32 | 26.3 | 12.6% | 42.7% |
| LSTM L = 128 | 26.2 | 13.1% | 43.7% |

- Say: same 18,937 test targets for every model, so the comparison is fair. The LSTM roughly halves the bigram's perplexity.

### 7. Context length (RQ2)
- One line: 32 → 128 notes of context barely helps (26.3 → 26.2 perplexity)
- Say: our reading is that the model mostly uses local harmony and the last few notes; without timing, 128 notes can mean very different lengths of music.

---

## Speaker 3: generation, limitations, wrap-up (slides 8 to 10)

### 8. Generation: greedy vs temperature (RQ3)
- Figure: `pianoroll_seed0.png` (real continuation, greedy, T = 1.0 from the same seed)
- Table:

| Decoding | Unique pitches | Entropy (bits) | Repeated 4-note patterns |
|---|---|---|---|
| Real | 40.7 | 4.88 | 3% |
| Greedy | 3.3 | 1.12 | 97% |
| T = 0.7 | 29.7 | 3.64 | 14% |
| T = 1.0 | 45.0 | 4.91 | 0% |
| T = 1.3 | 52.0 | 5.29 | 0% |

- Say: greedy locks onto two pitches almost immediately. T = 1.0 matches real music's variety most closely; T = 1.3 overshoots.

### 9. Listen
- Play about 10 seconds each of `seed0_greedy.mid` and `seed0_T1.0.mid` (the quiet part is the seed, the loud part is the model)
- Add one line from your own listening notes for each
- Practical note: most slide software won't play MIDI, so export these two to audio first (for example, open them in GarageBand or MuseScore and export as MP3) and test playback on the laptop you'll present from.

### 10. Limitations and next steps
- Pitch only: no rhythm, note length or dynamics
- Flattened chords make some "next notes" part of the same chord
- Subset of data and a small CPU model; overfits after about 5 epochs
- No long-range structure (no repeated themes or form)
- Next: add duration and timing tokens, train on the full dataset, try a Transformer
- Close with: thanks, questions

---

## Before you present
- Fill in group names (slide 1) and listening notes (slide 9)
- Each speaker should be able to answer the tensor-shape and sampling questions in VIVA_PREP.md, not only their own slides
- Cite MAESTRO (Hawthorne et al., 2019, CC BY-NC-SA 4.0) on slide 3 or a references slide
