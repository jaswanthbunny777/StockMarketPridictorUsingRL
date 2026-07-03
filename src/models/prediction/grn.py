"""
Gated Residual Network (GRN) — Core Building Block of TFT.

Purpose:
    The GRN is the fundamental building block of the Temporal Fusion
    Transformer. It provides flexible nonlinear processing with:
    1. Skip connections (residual learning)
    2. Gating (GLU) to suppress unnecessary components
    3. Optional context conditioning

Why GRN?
    Standard feedforward networks have a fixed capacity — every input
    is processed with the same depth. The GRN adds:
    - GLU gating: learns WHICH parts of the representation to use
    - Residual connection: allows the layer to be "skipped" if not needed
    - Context input: external information can modulate processing

    In financial data, this is crucial because:
    - Some time steps are informationally rich (earnings, news)
    - Others are noise (random daily fluctuations)
    - The gate learns to amplify signal and suppress noise

Mathematical Definition:
    GRN(a, c) =
        LayerNorm(a + GLU(η₁))

    Where:
        η₁ = W₁ · a + W₂ · c + b₁     (if context c provided)
        η₁ = W₁ · a + b₁               (if no context)
        η₂ = ELU(η₁)
        η₃ = Dropout(W₃ · η₂ + b₃)
        GLU(η₃) = σ(η₃[d:]) ⊙ η₃[:d]  (Gated Linear Unit)

    GLU splits the output into two halves:
    - First half: linear transformation
    - Second half: sigmoid gate
    - Output = element-wise product

    This allows the network to learn which features to pass through
    and which to suppress.

Reference:
    Lim et al., "Temporal Fusion Transformers for Interpretable
    Multi-horizon Time Series Forecasting", 2021 (Google Research)

Dependencies:
    - torch
    - torch.nn

Example Usage:
    >>> grn = GatedResidualNetwork(d_model=64, d_hidden=64, dropout=0.1)
    >>> output = grn(x)                    # Without context
    >>> output = grn(x, context=static)    # With context conditioning
"""

import torch
import torch.nn as nn
from typing import Optional


class GatedLinearUnit(nn.Module):
    """Gated Linear Unit (GLU).

    GLU splits the input along the last dimension into two halves:
    - First half passes through unchanged
    - Second half passes through sigmoid (gate)
    - Output = first_half * sigmoid(second_half)

    This allows the network to learn feature selection:
    if gate → 0, the corresponding feature is suppressed.
    """

    def __init__(self, input_dim: int) -> None:
        """Initialize GLU.

        Args:
            input_dim: Input dimension (must be 2 × output dimension).
        """
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply GLU.

        Args:
            x: Input tensor of shape (..., 2 * d).

        Returns:
            Output tensor of shape (..., d).
        """
        d = x.shape[-1] // 2
        return x[..., :d] * torch.sigmoid(x[..., d:])


class GatedResidualNetwork(nn.Module):
    """Gated Residual Network (GRN) as defined in the TFT paper.

    The GRN is the core building block used throughout the TFT for:
    - Variable Selection Networks (feature importance)
    - Static covariate encoders
    - Position-wise feedforward layers

    It combines residual connections with gated processing for
    flexible, adaptive nonlinear transformations.
    """

    def __init__(
        self,
        d_model: int,
        d_hidden: Optional[int] = None,
        d_output: Optional[int] = None,
        d_context: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        """Initialize GRN.

        Args:
            d_model: Input dimension.
            d_hidden: Hidden layer dimension. Defaults to d_model.
            d_output: Output dimension. Defaults to d_model.
                      If different from d_model, a projection is added
                      to the skip connection.
            d_context: Context vector dimension (for conditional processing).
                       If None, no context conditioning is used.
            dropout: Dropout probability.
        """
        super().__init__()

        if d_hidden is None:
            d_hidden = d_model
        if d_output is None:
            d_output = d_model

        self.d_model = d_model
        self.d_output = d_output

        # Primary processing path
        self.fc1 = nn.Linear(d_model, d_hidden)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(d_hidden, d_output * 2)  # × 2 for GLU
        self.dropout = nn.Dropout(dropout)
        self.glu = GatedLinearUnit(d_output * 2)

        # Context conditioning (optional)
        if d_context is not None:
            self.context_projection = nn.Linear(d_context, d_hidden, bias=False)
        else:
            self.context_projection = None

        # Layer normalization (after residual add)
        self.layer_norm = nn.LayerNorm(d_output)

        # Skip connection projection (if dimensions differ)
        if d_model != d_output:
            self.skip_projection = nn.Linear(d_model, d_output)
        else:
            self.skip_projection = None

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights for stable training."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through the GRN.

        Computation:
            1. η₁ = Linear(x) [+ Linear(context)]
            2. η₂ = ELU(η₁)
            3. η₃ = Dropout(Linear(η₂))
            4. gated = GLU(η₃)
            5. output = LayerNorm(skip(x) + gated)

        Args:
            x: Input tensor of shape (..., d_model).
            context: Optional context tensor of shape (..., d_context).
                     Used for static covariate conditioning.

        Returns:
            Output tensor of shape (..., d_output).
        """
        # Step 1: Primary projection (with optional context)
        hidden = self.fc1(x)

        if context is not None and self.context_projection is not None:
            # Context conditioning: add context projection
            # Handle broadcasting for different sequence lengths
            if context.dim() < hidden.dim():
                # Static context (B, d_context) → (B, 1, d_hidden) for sequences
                context_proj = self.context_projection(context).unsqueeze(-2)
            else:
                context_proj = self.context_projection(context)
            hidden = hidden + context_proj

        # Step 2: ELU activation
        hidden = self.elu(hidden)

        # Step 3: Second projection + dropout
        hidden = self.fc2(hidden)
        hidden = self.dropout(hidden)

        # Step 4: GLU gating
        gated = self.glu(hidden)

        # Step 5: Skip connection + LayerNorm
        if self.skip_projection is not None:
            skip = self.skip_projection(x)
        else:
            skip = x

        return self.layer_norm(skip + gated)
