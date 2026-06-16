"""
gesture_net.py
--------------
Lightweight MLP for gesture classification.

Input  : 63-dim normalised landmark vector  (21 landmarks × 3 axes)
Output : logits over num_classes gesture categories

Architecture is intentionally simple — hand gesture classification
from normalised landmarks is not a hard problem, and a small model
avoids overfitting on limited training data.
"""

import torch
import torch.nn as nn


class GestureNet(nn.Module):
    """
    Three-layer MLP with BatchNorm and Dropout for regularisation.

    Parameters
    ----------
    input_dim   : int  default 63
    num_classes : int  number of gesture classes
    hidden      : int  hidden layer width
    dropout     : float  dropout probability
    """

    def __init__(self, input_dim: int = 63, num_classes: int = 6,
                 hidden: int = 128, dropout: float = 0.3):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    model = GestureNet()
    dummy = torch.randn(4, 63)           # batch of 4
    out   = model(dummy)
    print("Output shape:", out.shape)    # expect (4, 6)
