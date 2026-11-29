"""Multi-task PyTorch LSTM predicting movement direction, 20-coin destination, and map (X, Z) path."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .preprocessing import NUM_CLASSES, NUM_COINS, NUM_FEATURES


class EchoMovementLSTM(nn.Module):
    """
    2-layer LSTM with three synchronized heads:
    1. Movement direction logits (9 classes)
    2. Target Coin location logits (20 coins C1..C20)
    3. Future normalized map (X, Z) coordinates in [-1, 1]
    """

    def __init__(
        self,
        input_size: int = NUM_FEATURES,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_classes: int = NUM_CLASSES,
        num_coins: int = NUM_COINS,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.num_coins = num_coins
        self.dropout_rate = dropout

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )
        self.coin_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 48),
            nn.ReLU(),
            nn.Linear(48, num_coins),
        )
        self.coord_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
            nn.Tanh(),
        )

    def forward_all(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (dir_logits, coin_logits, coord_norm)."""
        lstm_out, _ = self.lstm(x)
        last_hidden = self.norm(lstm_out[:, -1, :])
        return (
            self.classifier(last_hidden),
            self.coin_head(last_hidden),
            self.coord_head(last_hidden),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Backwards-compatible forward returning movement class logits (batch, num_classes)."""
        dir_logits, _, _ = self.forward_all(x)
        return dir_logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return movement class softmax probabilities of shape (batch, num_classes)."""
        self.eval()
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    @torch.no_grad()
    def predict_all(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (dir_probs, coin_probs, coord_norm)."""
        self.eval()
        dir_logits, coin_logits, coord_norm = self.forward_all(x)
        return (
            F.softmax(dir_logits, dim=-1),
            F.softmax(coin_logits, dim=-1),
            coord_norm,
        )

    def get_config(self) -> dict:
        return {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_classes": self.num_classes,
            "num_coins": self.num_coins,
            "dropout": self.dropout_rate,
        }
