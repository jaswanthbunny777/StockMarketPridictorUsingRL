"""
Interpretable Multi-Head Attention for TFT.

Purpose:
    Implement the interpretable multi-head attention mechanism used in
    the Temporal Fusion Transformer. Unlike standard multi-head attention,
    this version:
    1. Uses additive aggregation (not concatenation) across heads
    2. Produces interpretable attention weights (which time steps matter)
    3. Includes a final gate to modulate the attention output

Why Interpretable Attention?
    Standard multi-head attention concatenates head outputs, making it
    hard to interpret what each head learned. The TFT's interpretable
    attention averages across heads, producing a single attention pattern
    that shows which historical time steps influenced the prediction.

    For our framework, this is valuable because:
    - We can visualize which past days drove the prediction
    - We can correlate attention patterns with market events
    - Reviewers can verify the model is learning meaningful patterns
    - It provides evidence that AMRA's adapted indicators are useful

Mathematical Definition:
    Standard MHA:
        MultiHead(Q, K, V) = Concat(head₁, ..., headₕ) × Wₒ

    Interpretable MHA (TFT):
        InterpretableMultiHead(Q, K, V) = (1/H) × Σᵢ headᵢ × Wₒ

    Where headᵢ = Attention(Q × Wᵢᵠ, K × Wᵢᵏ, V × Wᵥ)
    Note: V projection (Wᵥ) is SHARED across all heads.

    This means all heads produce values in the same space,
    so averaging is meaningful (unlike concatenation).

Reference:
    Lim et al., "Temporal Fusion Transformers", 2021, Section 4.3

Dependencies:
    - torch
    - torch.nn
    - math

Example Usage:
    >>> attn = InterpretableMultiHeadAttention(d_model=64, n_heads=4)
    >>> output, weights = attn(query, key, value)
    >>> weights.shape  # (B, T_query, T_key)
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class InterpretableMultiHeadAttention(nn.Module):
    """Interpretable Multi-Head Attention as defined in the TFT paper.

    Key differences from standard multi-head attention:
    1. Value projection (W_V) is shared across all heads
    2. Heads are averaged (not concatenated) for interpretability
    3. Produces a single attention weight matrix for visualization

    This design ensures that attention weights are directly interpretable
    as "how much attention each query pays to each key."
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        """Initialize interpretable multi-head attention.

        Args:
            d_model: Model dimension (must be divisible by n_heads).
            n_heads: Number of attention heads.
            dropout: Attention dropout probability.

        Raises:
            ValueError: If d_model is not divisible by n_heads.
        """
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Per-head projections for Q and K
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)

        # SHARED value projection (key design choice for interpretability)
        self.W_V = nn.Linear(d_model, self.d_head, bias=False)

        # Output projection
        self.W_O = nn.Linear(self.d_head, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_head)

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier initialization for attention weights."""
        for module in [self.W_Q, self.W_K, self.W_V, self.W_O]:
            nn.init.xavier_uniform_(module.weight)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute interpretable multi-head attention.

        Args:
            query: (B, T_q, d_model) — Query vectors.
            key: (B, T_k, d_model) — Key vectors.
            value: (B, T_k, d_model) — Value vectors.
            mask: Optional (B, T_q, T_k) or (T_q, T_k) attention mask.
                  True/1 values are MASKED (set to -inf before softmax).

        Returns:
            Tuple of:
                - output: (B, T_q, d_model) — Attention output.
                - attention_weights: (B, T_q, T_k) — Interpretable weights.
                  These are averaged across heads for interpretability.
        """
        B, T_q, _ = query.shape
        T_k = key.shape[1]

        # Project Q and K into per-head representations
        # (B, T, d_model) → (B, T, n_heads, d_head) → (B, n_heads, T, d_head)
        Q = self.W_Q(query).view(B, T_q, self.n_heads, self.d_head).transpose(1, 2)
        K = self.W_K(key).view(B, T_k, self.n_heads, self.d_head).transpose(1, 2)

        # Project V with SHARED projection (key design choice)
        # (B, T_k, d_model) → (B, T_k, d_head)
        V = self.W_V(value)

        # Compute scaled dot-product attention scores
        # (B, n_heads, T_q, d_head) × (B, n_heads, d_head, T_k) → (B, n_heads, T_q, T_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # Apply mask if provided
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, T_q, T_k)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)  # (B, 1, T_q, T_k)
            scores = scores.masked_fill(mask.bool(), float("-inf"))

        # Softmax to get attention weights
        attn_weights = F.softmax(scores, dim=-1)  # (B, n_heads, T_q, T_k)
        attn_weights = self.dropout(attn_weights)

        # Average attention across heads for interpretability
        # (B, n_heads, T_q, T_k) → (B, T_q, T_k)
        avg_attention = attn_weights.mean(dim=1)

        # Apply attention to shared values
        # avg_attention: (B, T_q, T_k) × V: (B, T_k, d_head) → (B, T_q, d_head)
        context = torch.matmul(avg_attention, V)

        # Output projection
        output = self.W_O(context)  # (B, T_q, d_model)

        return output, avg_attention
