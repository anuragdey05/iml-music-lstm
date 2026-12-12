# Next-note prediction and piano music generation with an LSTM

CS-3410 / MAT-3211 Introduction to Machine Learning, final project, Option 2
Group: [names]

> Draft. Numbers come from `results/results.json` and `runs/*/metrics.json`. The listening notes in section 5 are still to be written after you listen to the MIDI files.

## 1. Problem

Given the preceding notes of a piano performance, predict the pitch of the next note, and use that model to continue a short seed into new music. We treat music as a sequence of pitch tokens (0 to 127) and model it with an LSTM.

## 2. Data

MAESTRO v3.0.0, MIDI-only archive (1,276 performances; official split 962 / 137 / 177). We used a seeded random subset of the official splits:

| Split | Pieces | Notes | Hours |
|---|---|---|---|
| Train | 150 | 757,759 | 21.99 |
| Validation | 25 | 118,178 | 3.67 |
| Test | 25 | 78,905 | 2.14 |

Processing: all notes from each file are sorted by onset time, with simultaneous notes ordered by lower pitch first, and only the pitch is kept. Windows of L input notes and 1 target note are built separately inside each piece, so no window crosses pieces and no performance appears in two splits. Training windows use stride 7 (about 106,000 to 108,000 windows for each context length); validation and test windows do not overlap.

## 3. Model and training

Embedding (128 to 64) then a 2-layer LSTM (hidden size 256, dropout 0.2) then a linear layer to 128 logits, using the hidden state at the last step. About 0.9M parameters. Loss: cross-entropy on the next pitch. Adam (learning rate 2e-3, halved on a validation plateau), batch size 256, gradient clipping at 1.0, early stopping on validation loss (patience 3). Two configurations differ only in context length: L = 32 and L = 128.

Baselines: a unigram model (training pitch frequencies) and a bigram model (next pitch given the previous pitch, add-one smoothing).

![Learning curves](results/figures/learning_curves.png)

Both models start to overfit after epoch 4 or 5: training loss keeps falling while validation loss rises. Early stopping keeps epoch 4 for L = 32 and epoch 5 for L = 128.

## 4. Next-note prediction results

To compare context lengths fairly, both models are scored on the same 18,937 test targets (every 4th note at position 128 or later in each test piece). Only the amount of context each model sees differs.

| Model | Cross-entropy (nats) | Perplexity | Top-1 | Top-5 |
|---|---|---|---|---|
| Unigram baseline | 3.98 | 53.5 | 3.4% | 14.1% |
| Bigram baseline | 3.77 | 43.5 | 7.2% | 25.2% |
| LSTM, L = 32 | 3.27 | 26.3 | 12.6% | 42.7% |
| LSTM, L = 128 | 3.26 | 26.2 | 13.1% | 43.7% |

![Test comparison](results/figures/test_comparison.png)

**RQ1.** The LSTM clearly beats the frequency baselines: perplexity falls from 43.5 (bigram) to about 26, and top-5 accuracy rises from 25% to about 43%.

**RQ2.** Going from 32 to 128 notes of context helps only slightly (perplexity 26.3 to 26.2, top-1 12.6% to 13.1%). Most of what the model uses seems to be local: the current harmony and the last few notes. A likely reason is that the pitch-only sequence loses timing, so 128 notes can span very different lengths of music, and the LSTM's memory of distant notes fades anyway.

## 5. Generation results

Seeds: 128 real notes from the middle third of 3 held-out test pieces. Each seed is continued for 200 notes with greedy decoding and with temperature sampling (T = 0.7, 1.0, 1.3), using the L = 128 model. All 15 MIDI files are in `results/midi/` (`seedN_real.mid` is the true continuation, for comparison). Each file has the seed played quieter, then the continuation, with a fixed note length of 0.25 s and velocity 80.

![Piano roll for seed 0](results/figures/pianoroll_seed0.png)

Averages over the 3 seeds:

| Decoding | Unique pitches | Pitch entropy (bits) | Repeated 4-note patterns | Pitch range |
|---|---|---|---|---|
| Real continuation | 40.7 | 4.88 | 3% | 50.7 |
| Greedy | 3.3 | 1.12 | 97% | 18.3 |
| T = 0.7 | 29.7 | 3.64 | 14% | 56.7 |
| T = 1.0 | 45.0 | 4.91 | 0% | 63.7 |
| T = 1.3 | 52.0 | 5.29 | 0% | 71.0 |

**RQ3.** Greedy decoding falls into a loop of 2 to 4 pitches almost at once (97% of its 4-note patterns repeat). Temperature sampling fixes the repetition: T = 1.0 matches the real music's pitch diversity most closely (entropy 4.91 vs 4.88 bits), while T = 1.3 is more varied than real music and spans a wider range than the pieces themselves.

Listening notes: [to write after listening. Suggested points: does T = 0.7 stay in the seed's key? Does T = 1.3 sound random? Where does T = 1.0 lose the thread?]

## 6. Limitations

- Pitch only: rhythm, note length and dynamics are not modelled, so outputs are rendered at a fixed tempo and loudness.
- Flattening chords into ascending pitch runs means the model spends effort on predicting chord spellings, and the "next note" is sometimes part of the same chord.
- Subset of the data (about 12% of training pieces) and a small model trained on CPU; both models overfit after 5 epochs, so more data or regularisation would likely help more than longer context.
- No long-range structure: generated music does not repeat themes or follow a form.
- Repetition and diversity statistics are rough proxies for musical quality; listening is still needed.

## 7. Reproducibility

All randomness is seeded. See README.md for exact commands. Training took about 20 minutes (L = 32) and 85 minutes (L = 128) on a 4-core CPU.

## References

- Hawthorne et al. (2019). Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset. ICLR. Dataset licensed CC BY-NC-SA 4.0.
- Hochreiter and Schmidhuber (1997). Long Short-Term Memory. Neural Computation.
