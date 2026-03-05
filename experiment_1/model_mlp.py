"""
Local-neighborhood MLP for cellular automata prediction.

Ablation baseline: same unrolling + masking as CATransformer, but uses
Conv1d with circular padding instead of self-attention. Tests whether
global attention is necessary for constraint propagation, or if local
processing + multi-step unrolling suffices.

Architecture: Conv1d (kernel_size=2*radius+1, circular padding) for
neighborhood extraction, then pointwise Conv1d layers (kernel_size=1)
for nonlinear processing. Translation-invariant — correct inductive
bias for CAs.

Effective receptive field: radius * num_steps positions in each direction.
For radius=2, num_steps=4: 8 positions each way (16 total + center = 17),
vs transformer's full 101-position global view per step.
"""

import torch
import torch.nn as nn

from model import gumbel_sigmoid, straight_through_threshold


class CAMLP(nn.Module):
    """
    Local-neighborhood MLP for cellular automata prediction.

    Uses Conv1d with circular padding for MPS-compatible neighborhood extraction,
    followed by pointwise convolutions for per-position nonlinear processing.
    """

    def __init__(self, width=101, radius=2, hidden_dim=128, num_hidden_layers=3, dropout=0.1):
        super().__init__()
        self.width = width
        self.radius = radius
        self.neighborhood_size = 2 * radius + 1

        layers = []

        # First layer: extract local neighborhood via Conv1d with circular padding
        layers.append(nn.Conv1d(
            in_channels=1,
            out_channels=hidden_dim,
            kernel_size=self.neighborhood_size,
            padding=radius,
            padding_mode='circular',
        ))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))

        # Hidden layers: pointwise (kernel_size=1) to keep local-only processing
        for _ in range(num_hidden_layers - 1):
            layers.append(nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

        # Output layer: one logit per position
        layers.append(nn.Conv1d(hidden_dim, 1, kernel_size=1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: (batch, width) with values in [0, 1]

        Returns:
            logits: (batch, width)
        """
        # Conv1d expects (batch, channels, length)
        x_conv = x.unsqueeze(1)

        # Process through network: (batch, 1, width) -> (batch, 1, width)
        logits = self.network(x_conv).squeeze(1)

        return logits

    def forward_unrolled_soft(self, x, num_steps=4):
        """Unroll with soft probabilities (for training)."""
        current = x
        all_logits = []
        for _ in range(num_steps):
            logits = self.forward(current)
            all_logits.append(logits)
            current = torch.sigmoid(logits)
        return all_logits

    def forward_unrolled_hard(self, x, num_steps=4):
        """Unroll with hard thresholds (for testing)."""
        current = x
        all_logits = []
        for _ in range(num_steps):
            logits = self.forward(current)
            all_logits.append(logits)
            current = (torch.sigmoid(logits) > 0.5).float()
        return all_logits

    def forward_unrolled_gumbel(self, x, num_steps=4, temperature=1.0, hard=False):
        """Unroll with Gumbel-Sigmoid for differentiable discrete approximation."""
        current = x
        all_logits = []
        for _ in range(num_steps):
            logits = self.forward(current)
            all_logits.append(logits)
            current = gumbel_sigmoid(logits, temperature=temperature, hard=hard)
        return all_logits

    def forward_unrolled_ste(self, x, num_steps=4):
        """Unroll with straight-through estimator (hard forward, soft backward)."""
        current = x
        all_logits = []
        for _ in range(num_steps):
            logits = self.forward(current)
            all_logits.append(logits)
            probs = torch.sigmoid(logits)
            current = straight_through_threshold(probs)
        return all_logits
