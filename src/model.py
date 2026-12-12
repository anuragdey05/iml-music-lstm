import torch
import torch.nn as nn


class PitchLSTM(nn.Module):
    """Embedding -> stacked LSTM -> linear over 128 pitches.

    Shapes (B = batch, L = sequence length, E = embed dim, H = hidden size):
      x:        (B, L)       integer pitch tokens 0..127
      embed:    (B, L, E)
      lstm out: (B, L, H)    hidden state at every step
      logits:   (B, 128)     from the hidden state at the last step only
    The last hidden state summarises the whole window, and the linear layer
    turns it into a score for each of the 128 possible next pitches.
    """

    def __init__(self, vocab=128, embed=64, hidden=256, layers=2, dropout=0.2):
        super().__init__()
        self.embed = nn.Embedding(vocab, embed)
        self.lstm = nn.LSTM(embed, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, x, state=None, all_steps=False):
        h, state = self.lstm(self.embed(x), state)
        h = self.drop(h)
        logits = self.head(h if all_steps else h[:, -1])
        return logits, state
