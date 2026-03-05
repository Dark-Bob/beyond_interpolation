"""
Shared parameterized transformer for cellular automata experiments.

Supports both radius-1 (3-bit, 8 patterns) and radius-2 (5-bit, 32 patterns).
"""

import torch
import torch.nn as nn


class StraightThroughBernoulli(torch.autograd.Function):
    """Straight-through estimator: hard threshold forward, soft gradient backward."""

    @staticmethod
    def forward(ctx, probs):
        return (probs > 0.5).float()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


def straight_through_threshold(probs):
    """Apply straight-through estimator for hard thresholding with gradient flow."""
    return StraightThroughBernoulli.apply(probs)


def gumbel_sigmoid(logits, temperature=1.0, hard=False):
    """
    Gumbel-Sigmoid for differentiable binary sampling.

    Args:
        logits: Input logits
        temperature: Controls sharpness (high=soft, low=hard)
        hard: If True, use hard outputs with soft gradients
    """
    if temperature > 0.1:
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-8) + 1e-8)
        logits = logits + gumbel_noise * 0.1

    soft = torch.sigmoid(logits / temperature)

    if hard:
        hard_output = (soft > 0.5).float()
        return hard_output - soft.detach() + soft
    return soft


class CATransformer(nn.Module):
    """
    Parameterized transformer for cellular automata prediction.

    Accepts soft (probability) inputs for differentiable unrolling.
    """

    def __init__(
        self,
        width=101,
        embedding_dim=64,
        num_heads=4,
        num_layers=2,
        feedforward_dim=128,
        dropout=0.1
    ):
        super().__init__()
        self.width = width
        self.embedding_dim = embedding_dim

        self.value_projection = nn.Linear(1, embedding_dim)
        self.position_embedding = nn.Embedding(width, embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_projection = nn.Linear(embedding_dim, 1)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: (batch, width) with values in [0, 1]

        Returns:
            logits: (batch, width)
        """
        batch_size = x.shape[0]

        x_expanded = x.unsqueeze(-1)
        value_embeddings = self.value_projection(x_expanded)

        positions = torch.arange(self.width, device=x.device)
        position_embeddings = self.position_embedding(positions).unsqueeze(0).expand(batch_size, -1, -1)

        embeddings = value_embeddings + position_embeddings
        transformed = self.transformer(embeddings)

        logits = self.output_projection(transformed).squeeze(-1)
        return logits

    def get_embeddings(self, x):
        """Extract pre-transformer embeddings (value projection + position embedding).

        These are the actual input embeddings before any transformer layers process them.
        For post-transformer hidden states, use get_hidden_states().
        """
        batch_size = x.shape[0]

        x_expanded = x.unsqueeze(-1)
        value_embeddings = self.value_projection(x_expanded)

        positions = torch.arange(self.width, device=x.device)
        position_embeddings = self.position_embedding(positions).unsqueeze(0).expand(batch_size, -1, -1)

        embeddings = value_embeddings + position_embeddings
        return embeddings

    def get_hidden_states(self, x):
        """Extract post-transformer hidden states (before output projection).

        These are the transformer's computed representations after all layers.
        For pre-transformer input embeddings, use get_embeddings().
        """
        embeddings = self.get_embeddings(x)
        transformed = self.transformer(embeddings)
        return transformed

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
