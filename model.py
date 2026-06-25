"""
model.py — Bidirectional LSTM with temporal attention for behaviour recognition.

Improvements over a vanilla LSTM:
  1. Bidirectional — captures both past and future context in the sequence.
  2. Layer normalisation — stabilises training.
  3. Temporal attention — lets the model focus on the most informative frames
     (e.g., the frame where someone starts to fall matters more than idle frames).
  4. Residual connection — helps gradient flow in deeper networks.
"""

import torch
import torch.nn as nn
import config as C


class TemporalAttention(nn.Module):
    """Simple additive attention over the time dimension."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1, bias=False),
        )

    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        lstm_out : (batch, seq_len, hidden_size)

        Returns
        -------
        context : (batch, hidden_size)
        """
        scores = self.attn(lstm_out).squeeze(-1)          # (B, T)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # (B, T, 1)
        context = (lstm_out * weights).sum(dim=1)          # (B, H)
        return context


class BehaviourLSTM(nn.Module):
    """Bidirectional LSTM + Attention for action recognition."""

    def __init__(
        self,
        input_size:  int = C.NUM_RAW_FEATURES,
        hidden_size: int = C.LSTM_HIDDEN,
        num_layers:  int = C.LSTM_LAYERS,
        num_classes: int = C.NUM_CLASSES,
        dropout:     float = C.LSTM_DROPOUT,
        bidirectional: bool = C.LSTM_BIDIRECT,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        dir_mult = 2 if bidirectional else 1
        self.layer_norm = nn.LayerNorm(hidden_size * dir_mult)
        self.attention = TemporalAttention(hidden_size * dir_mult)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * dir_mult, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, seq_len, input_size)

        Returns
        -------
        logits : (batch, num_classes)
        """
        proj = self.input_proj(x)                   # (B, T, H)
        lstm_out, _ = self.lstm(proj)                # (B, T, H*dir)
        lstm_out = self.layer_norm(lstm_out)          # (B, T, H*dir)
        context = self.attention(lstm_out)            # (B, H*dir)
        logits = self.classifier(context)            # (B, C)
        return logits
