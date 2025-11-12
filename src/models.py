#!/usr/bin/env python3
import torch
import torch.nn as nn

class BaseRNNClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_size: int, num_layers: int,
                 dropout: float, bidirectional: bool, rnn_type: str = "rnn", rnn_nonlinearity: str = "tanh",
                 activation_name: str = "relu"):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn_type = rnn_type

        if rnn_type == "rnn":
            self.rnn = nn.RNN(
                input_size=embed_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                nonlinearity=rnn_nonlinearity,  # tanh or relu
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=bidirectional
            )
        elif rnn_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=embed_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=bidirectional
            )
        else:
            raise ValueError("rnn_type must be 'rnn' or 'lstm'")

        # Activation applied to pooled representation before the final FC
        if activation_name.lower() == "relu":
            self.proj_activation = nn.ReLU()
        elif activation_name.lower() == "tanh":
            self.proj_activation = nn.Tanh()
        elif activation_name.lower() == "sigmoid":
            self.proj_activation = nn.Sigmoid()
        else:
            raise ValueError(f"Unsupported activation: {activation_name}")

        out_in_features = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_in_features, 1),
            nn.Sigmoid()  # Binary classification
        )

    def forward(self, x):
        """
        x: (batch, seq_len)
        """
        emb = self.embedding(x)  # (B, L, E)

        if self.rnn_type == "lstm":
            out, (h_n, c_n) = self.rnn(emb)
            # Take last hidden state from top layer
            if self.bidirectional:
                # Concatenate final states from both directions
                h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)
            else:
                h_last = h_n[-1]
        else:
            out, h_n = self.rnn(emb)
            if self.bidirectional:
                h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)
            else:
                h_last = h_n[-1]

        z = self.proj_activation(h_last)
        y = self.classifier(z).squeeze(-1)
        return y


def RNNClassifier(vocab_size: int, embed_dim: int = 100, hidden_size: int = 64, num_layers: int = 2,
                  dropout: float = 0.3, activation_name: str = "relu", rnn_nonlinearity: str = "tanh"):
    return BaseRNNClassifier(vocab_size, embed_dim, hidden_size, num_layers, dropout,
                             bidirectional=False, rnn_type="rnn", rnn_nonlinearity=rnn_nonlinearity,
                             activation_name=activation_name)


def LSTMClassifier(vocab_size: int, embed_dim: int = 100, hidden_size: int = 64, num_layers: int = 2,
                   dropout: float = 0.3, activation_name: str = "relu"):
    return BaseRNNClassifier(vocab_size, embed_dim, hidden_size, num_layers, dropout,
                             bidirectional=False, rnn_type="lstm", activation_name=activation_name)


def BiLSTMClassifier(vocab_size: int, embed_dim: int = 100, hidden_size: int = 64, num_layers: int = 2,
                     dropout: float = 0.3, activation_name: str = "relu"):
    return BaseRNNClassifier(vocab_size, embed_dim, hidden_size, num_layers, dropout,
                             bidirectional=True, rnn_type="lstm", activation_name=activation_name)
