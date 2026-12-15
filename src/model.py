import torch.nn as nn


class PitchLSTM(nn.Module):
    """Embedding -> stacked LSTM -> linear over 128 pitches.

    Shapes:
      inputs:       (batch, sequence_length)                  integer pitch tokens 0..127
      embeddings:   (batch, sequence_length, embedding_size)
      lstm_outputs: (batch, sequence_length, hidden_size)     hidden state at every step
      logits:       (batch, vocabulary_size)                  from the hidden state at the last step only
    The last hidden state summarises the whole window, and the linear layer
    turns it into a score for each of the 128 possible next pitches.
    """

    def __init__(
        self,
        vocabulary_size=128,
        embedding_size=64,
        hidden_size=256,
        number_of_layers=2,
        dropout=0.2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_size)
        lstm_dropout = dropout if number_of_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            embedding_size,
            hidden_size,
            num_layers=number_of_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(hidden_size, vocabulary_size)

    def forward(self, inputs):
        embeddings = self.embedding(inputs)
        lstm_outputs, _ = self.lstm(embeddings)
        dropped_outputs = self.dropout(lstm_outputs)
        last_hidden_state = dropped_outputs[:, -1]
        logits = self.output_layer(last_hidden_state)
        return logits
