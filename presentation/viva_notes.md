# Viva notes

The brief says you must be able to explain tensor dimensions, training, sampling and MIDI reconstruction. Go through this with the code open. B is the batch size and L is the context length (32 or 128).

## 1. Data (`src/data.py`)

- Every MIDI note has a pitch (0 to 127), an onset time, a duration and a velocity. We sort by onset, and simultaneous notes by lower pitch first, so a chord becomes a short run of ascending pitches.
- We keep only the pitch. A piece becomes a one-dimensional array of integers.
- `make_windows` cuts windows inside each piece: L input pitches and the pitch that follows them.
- The official MAESTRO splits separate performances, so no performance is in two splits. We also checked that no test composition appears in our training subset.
- Training windows start every 7 notes, which gives 107,629 windows for L = 32 and 105,574 for L = 128.

## 2. Model (`src/model.py`)

| Step | Output shape | Meaning |
|---|---|---|
| Input pitches | (B, L) | integers from 0 to 127 |
| `embedding` | (B, L, 64) | a learned vector for each pitch |
| `lstm`, two layers | (B, L, 256) | hidden state after every note |
| last time step `[:, -1]`, dropout | (B, 256) | summary of the whole window |
| `output_layer` | (B, 128) | one score (logit) for each possible next pitch |
| softmax | (B, 128) | probabilities that add up to 1 |

The model has 897,152 parameters. The LSTM gates (forget, input, output) decide what to drop from the cell state, what to add and what to show. This gives gradients a more direct path back through time than in a plain recurrent network.

## 3. Training (`src/train.py`)

- Loss: cross-entropy, the negative log-probability the model gave to the correct pitch.
- Adam with a learning rate of 0.002, halved when validation loss stalls. Batch size 256. Gradient norm clipped at 1.0.
- Early stopping: keep the epoch with the lowest validation loss and stop after 3 epochs without improvement. The best epochs were 4 (L = 32) and 5 (L = 128).

## 4. Test evaluation (`src/evaluate.py`)

- Both models and both baselines predict the same 18,937 notes: every fourth note from position 128 in each test piece.
- Perplexity is e to the power of the cross-entropy. A perplexity of 26 means the model is as unsure as a uniform choice among 26 pitches. Guessing among all 128 would give 128.
- Top-k accuracy: how often the correct pitch is among the k highest scores.
- Unigram baseline: training pitch frequencies. Bigram baseline: next pitch given only the previous pitch, with add-one smoothing so that no probability is zero.
- Bootstrap: resample the 25 test pieces with replacement 1,000 times and recompute the difference between the models each time. The middle 95% of the results is the interval. We resample pieces, not single notes, because predictions inside one piece are related.

## 5. Generation and MIDI (`src/evaluate.py`)

- Seed: 128 real notes, starting one third of the way into a test piece.
- Loop: feed in the last L notes, get 128 scores, choose a pitch, append it, and repeat 200 times.
- Greedy takes the highest score. Temperature T divides the scores by T before the softmax and then samples. Below 1 it favours likely notes; above 1 it spreads the choice out.
- MIDI: each pitch is written as a 0.25-second note, one after another. The seed has velocity 50 and the continuation velocity 80.

## Likely questions

- **Why sort simultaneous notes?** The order must be consistent, so that the same piece always gives the same sequence.
- **Why not let windows cross pieces?** The model would learn transitions that never happen in real music.
- **Does longer context help?** We found no reliable difference. The loss difference is 0.004 nats with an interval from -0.010 to 0.019, which contains zero. L = 128 is better on 14 of 25 pieces.
- **Does that prove context is useless?** No. We trained each model once, on a subset, without timing information. A larger test could find a small effect.
- **Why does training loss keep falling while validation loss rises?** Overfitting: the model starts to memorise the training pieces.
- **Why is top-1 accuracy only about 13%?** Many next notes are musically reasonable. The correct pitch is in the top five about 43% of the time.
- **Why does greedy decoding loop?** Once a short pattern fills the context, continuing it is the most likely choice, so the loop feeds itself.
- **Is T = 1.0 the best music?** It is closest to real music in pitch variety. That does not make it coherent: it almost never brings a pattern back.
