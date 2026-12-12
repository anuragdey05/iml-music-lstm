# Viva prep: what each part does, with tensor shapes

The brief says the viva checks that you can explain tensor dimensions, training, sampling and MIDI reconstruction. Go through this with the code open.

## 1. Data (src/data.py)
- Each MIDI file has notes with (pitch 0-127, onset, duration, velocity). We take all notes, sort by onset, and break ties by lower pitch first. Chords become short runs of ascending pitches.
- We keep only the pitch, so a piece becomes a 1-D integer array of length N_notes.
- Windows are cut *inside* each piece: input = notes t to t+L-1, target = note t+L. The split is by performance (official MAESTRO split), so no window or piece is shared between train, validation and test.
- Training windows use a stride (7) so both context lengths see about 100k windows. Validation and test windows don't overlap.

## 2. Model (src/model.py), B = batch size, L = context length
| Step | Shape | Notes |
|---|---|---|
| input x | (B, L) | integer pitches |
| nn.Embedding(128, 64) | (B, L, 64) | each pitch becomes a learned 64-d vector |
| 2-layer LSTM, hidden 256 | (B, L, 256) | hidden state at every step; layer 2 reads layer 1's outputs |
| take last step h[:, -1] | (B, 256) | summary of the whole window |
| dropout 0.2 then nn.Linear(256, 128) | (B, 128) | one score (logit) per possible next pitch |
| softmax | (B, 128) | probability of each next pitch |

About 0.9M parameters. LSTM gates (input, forget, output) decide what to keep in the cell state, which is why it handles longer context better than a plain RNN (less vanishing gradient).

## 3. Training (src/train.py)
- Loss: cross-entropy between the 128 logits and the true next pitch (categorical, i.e. the negative log-likelihood of the right pitch).
- Adam, learning rate 2e-3, halved when validation loss stops improving; gradient clipping at norm 1.0; batch 256.
- Early stopping: keep the checkpoint with the lowest validation loss, stop after 3 epochs without improvement.

## 4. Metrics
- Cross-entropy in nats; perplexity = exp(cross-entropy). Perplexity 26 means the model is as uncertain as choosing uniformly among about 26 pitches (uniform guessing over all 128 would be 128).
- Top-k accuracy: true pitch is among the k highest-scored pitches.
- Baselines: unigram (training pitch frequencies, ignores context) and bigram (next pitch given only the previous pitch).

## 5. Generation (src/evaluate.py)
- Seed: 128 real notes from a test piece (never seen in training).
- Loop: feed the last L notes, get 128 logits, choose the next pitch, append, repeat 200 times.
- Greedy: always take the argmax. Temperature T: divide logits by T, softmax, sample. T < 1 sharpens (safer, more repetitive), T > 1 flattens (more varied, less coherent).
- MIDI reconstruction: every note gets a fixed duration of 0.25 s and velocity 80, placed one after another (the seed is written quieter, velocity 50, so you can hear where generation starts). Timing and velocity aren't modelled; that's a stated limitation.

## Likely questions
- Why sort by (onset, pitch)? It makes the sequence deterministic, so the same piece always gives the same tokens.
- Why per-piece windows? A window crossing two pieces would teach the model a transition that never happens in real music.
- Why does training loss keep falling while validation rises after epoch 5? Overfitting; early stopping picks the best validation epoch.
- Why is accuracy only about 13% top-1? Piano music has many plausible next notes; top-5 (about 45%) and perplexity are fairer measures.
