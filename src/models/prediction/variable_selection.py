"""
Variable Selection Network (VSN) — Feature Importance in TFT.

Purpose:
    The VSN is a key interpretability component of the Temporal Fusion
    Transformer. It learns to assign importance weights to each input
    feature at each time step, effectively performing learned feature
    selection.

Why Variable Selection?
    In financial data, not all features are equally important at all times:
    - During trending markets: momentum indicators (MACD, EMA) are more useful
    - During volatile markets: volatility indicators (ATR, BB) dominate
    - During earnings season: fundamental data may be most relevant

    The VSN learns these dynamic importance patterns, providing:
    1. Automatic feature weighting (no manual feature engineering)
    2. Interpretability (which features drive each prediction)
    3. Noise reduction (suppresses irrelevant features)

    This is particularly valuable for our framework because AMRA's
    adaptive indicators create different feature sets over time.

Architecture:
    Input: [x₁, x₂, ..., xₙ] (n features at time t)

    For each feature xᵢ:
        ξᵢ = GRN_i(xᵢ, context)     ← per-feature transformation

    Combined: ξ = flatten([ξ₁, ξ₂, ..., ξₙ])

    Importance weights:
        v = Softmax(GRN_selector(ξ, context))   ← (n,) importance vector

    Output:
        ξ_selected = Σᵢ vᵢ × ξᵢ     ← weighted combination

    The softmax ensures weights sum to 1, making them interpretable
    as a probability distribution over features.

Reference:
    Lim et al., "Temporal Fusion Transformers", 2021

Dependencies:
    - torch
    - torch.nn
    - src.models.prediction.grn

Example Usage:
    >>> vsn = VariableSelectionNetwork(
    ...     d_model=64, num_inputs=10, d_input=1
    ... )
    >>> selected, weights = vsn(inputs)
    >>> weights.shape  # (batch, seq_len, num_inputs)
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from src.models.prediction.grn import GatedResidualNetwork


class VariableSelectionNetwork(nn.Module):
    """Variable Selection Network for learned feature importance.

    The VSN processes each input feature through its own GRN,
    then uses a shared GRN to compute importance weights (via softmax).
    The final output is the weighted sum of transformed features.

    This provides both:
    - Automatic feature selection
    - Interpretable feature importance scores
    """

    def __init__(
        self,
        d_model: int,
        num_inputs: int,
        d_input: int = 1,
        d_context: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        """Initialize the Variable Selection Network.

        Args:
            d_model: Internal and output dimension.
            num_inputs: Number of input features/variables.
            d_input: Dimension of each input feature (1 for scalar features).
            d_context: Context vector dimension (e.g., from static covariates).
            dropout: Dropout probability.
        """
        super().__init__()

        self.d_model = d_model
        self.num_inputs = num_inputs
        self.d_input = d_input

        # Per-feature GRNs: transform each feature independently
        self.feature_grns = nn.ModuleList([
            GatedResidualNetwork(
                d_model=d_input,
                d_hidden=d_model,
                d_output=d_model,
                d_context=d_context,
                dropout=dropout,
            )
            for _ in range(num_inputs)
        ])

        # Selector GRN: computes importance weights from flattened features
        # Input is the concatenation of all raw features
        self.flatten_grn = GatedResidualNetwork(
            d_model=num_inputs * d_input,
            d_hidden=d_model,
            d_output=num_inputs,
            d_context=d_context,
            dropout=dropout,
        )

        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self,
        inputs: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute variable selection.

        Args:
            inputs: Input features of shape (B, T, num_inputs * d_input)
                    or (B, num_inputs * d_input) for non-temporal usage.
            context: Optional context of shape (B, d_context).

        Returns:
            Tuple of:
                - selected: Weighted feature combination, shape (B, [T,] d_model)
                - weights: Feature importance weights, shape (B, [T,] num_inputs)
        """
        # Compute importance weights from flattened inputs
        flatten_out = self.flatten_grn(inputs, context=context)
        weights = self.softmax(flatten_out)  # (B, [T,] num_inputs)

        # Split inputs into individual features
        has_time = inputs.dim() == 3

        if has_time:
            # inputs: (B, T, num_inputs * d_input)
            B, T, _ = inputs.shape
            # Reshape to (B, T, num_inputs, d_input)
            split_inputs = inputs.view(B, T, self.num_inputs, self.d_input)
        else:
            # inputs: (B, num_inputs * d_input)
            B = inputs.shape[0]
            split_inputs = inputs.view(B, self.num_inputs, self.d_input)

        # Process each feature through its GRN
        transformed = []
        for i in range(self.num_inputs):
            if has_time:
                feat_i = split_inputs[:, :, i, :]  # (B, T, d_input)
            else:
                feat_i = split_inputs[:, i, :]  # (B, d_input)

            transformed_i = self.feature_grns[i](feat_i, context=context)
            transformed.append(transformed_i)

        # Stack and weight
        if has_time:
            # stacked: (B, T, num_inputs, d_model)
            stacked = torch.stack(transformed, dim=2)
            # weights: (B, T, num_inputs) → (B, T, num_inputs, 1)
            weights_expanded = weights.unsqueeze(-1)
        else:
            # stacked: (B, num_inputs, d_model)
            stacked = torch.stack(transformed, dim=1)
            # weights: (B, num_inputs) → (B, num_inputs, 1)
            weights_expanded = weights.unsqueeze(-1)

        # Weighted sum: (B, [T,] d_model)
        selected = (stacked * weights_expanded).sum(dim=-2)

        return selected, weights
