"""
Level 0: Market Encoder — Multi-Modal Feature Fusion.

Purpose:
    Convert heterogeneous market information (prices, volume, macro indicators,
    sentiment) into a unified Market State Embedding. This embedding captures
    the complete market condition at time t and is used by AMRA (Level 1)
    to decide how to configure technical indicators.

Why a Separate Encoder?
    Different data modalities have different statistical properties:
    - Prices: 5 correlated features (OHLCV), non-stationary
    - Volume: Single feature, heavy-tailed distribution
    - Macro data: Slow-changing, different scale than prices
    - Sentiment: Sparse, noisy, categorical-like

    A shared encoder would be dominated by the highest-variance modality
    (usually prices). Separate branches allow each modality to be
    independently normalized and projected before fusion.

Architecture:
    ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐
    │  Price    │  │  Volume   │  │   Macro   │  │ Sentiment │
    │  Branch   │  │  Branch   │  │  Branch   │  │  Branch   │
    │ (5→64)   │  │ (1→32)   │  │ (M→32)   │  │ (S→32)   │
    └─────┬─────┘  └─────┬─────┘  └─────┬─────┘  └─────┬─────┘
          │              │              │              │
          └──────────────┴──────┬───────┴──────────────┘
                                │
                           Concatenation
                                │
                           ┌─────────────┐
                           │ Fusion Layer │
                           │ (D→128→d)   │
                           └─────────────┘
                                │
                           Market State
                           Embedding ∈ ℝᵈ

Design Decisions:
    - LayerNorm over BatchNorm: Financial data is non-stationary.
      BatchNorm's running statistics become stale during regime changes.
      LayerNorm normalizes per-sample, which is more robust.

    - GELU activation: Standard in transformer architectures. Smoother
      than ReLU, avoids dead neurons. Used by BERT, GPT, TFT.

    - Separate branches: Each modality gets its own projection.
      This allows the model to learn modality-specific representations
      before fusion.

    - No temporal modeling here: The encoder processes a SINGLE time step.
      Temporal dependencies are captured by the TFT in Level 2.
      This separation keeps the encoder simple and fast.

Why Not a Transformer?
    The encoder processes a single time step's multimodal features.
    There is no sequence to attend over. A simple MLP with modality
    branches is sufficient and more efficient.

Inputs:
    price_features: Tensor (B, 5) — Open, High, Low, Close, Volume
    volume_features: Tensor (B, 1) — Volume (separate for feature gating)
    macro_features: Tensor (B, M) — Macroeconomic indicators
    sentiment_features: Tensor (B, S) — Sentiment scores

Outputs:
    market_state: Tensor (B, d_model) — Unified embedding

Dependencies:
    - torch
    - torch.nn

Possible Failure Cases:
    - Missing modalities: handled by zeroing out disabled branches
    - Feature dimension mismatch: caught by Linear layer shape checks
    - Gradient explosion: mitigated by LayerNorm and careful initialization

Testing Strategy:
    - Test output shape with various input configurations
    - Test with missing modalities (zeros)
    - Test gradient flow (backward pass)
    - Test that different inputs produce different embeddings

Example Usage:
    >>> encoder = MarketEncoder(d_model=64, price_dim=5, volume_dim=1)
    >>> state = encoder(price_features=prices, volume_features=volume)
    >>> state.shape  # torch.Size([batch_size, 64])
"""

import torch
import torch.nn as nn
from typing import Optional


class ModalityBranch(nn.Module):
    """Single modality encoding branch.

    Processes one type of input data (e.g., prices, volume) through
    a simple feedforward network to produce a modality-specific embedding.

    Architecture: Linear → LayerNorm → Activation → Dropout
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        activation: str = "gelu",
        dropout: float = 0.1,
    ) -> None:
        """Initialize a modality branch.

        Args:
            input_dim: Number of input features for this modality.
            output_dim: Dimension of the output embedding.
            activation: Activation function ("gelu", "relu", "silu").
            dropout: Dropout probability.
        """
        super().__init__()

        # Choose activation
        activations = {
            "gelu": nn.GELU(),
            "relu": nn.ReLU(),
            "silu": nn.SiLU(),
        }
        if activation not in activations:
            raise ValueError(
                f"Unknown activation: {activation}. "
                f"Choose from {list(activations.keys())}"
            )

        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            activations[activation],
            nn.Dropout(dropout),
        )

        # Xavier initialization for stable training
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights using Xavier uniform.

        Why Xavier?
        It maintains the variance of activations across layers,
        preventing vanishing/exploding gradients in deep networks.
        Combined with LayerNorm, this provides very stable training.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the modality branch.

        Args:
            x: Input tensor of shape (batch_size, input_dim).

        Returns:
            Embedding tensor of shape (batch_size, output_dim).
        """
        return self.net(x)


class MarketEncoder(nn.Module):
    """Level 0: Multi-modal Market State Encoder.

    Encodes heterogeneous market data into a unified embedding.
    Each data modality has its own branch for independent processing,
    and all branches are fused into a single d_model-dimensional vector.

    This encoder is shared by:
    - AMRA (Level 1): Uses the embedding to decide indicator parameters
    - TFT (Level 2): Uses as static context (optional)
    - Trading Agent (Level 3): Part of the state observation
    """

    def __init__(
        self,
        d_model: int = 64,
        price_dim: int = 5,
        volume_dim: int = 1,
        macro_dim: int = 4,
        sentiment_dim: int = 0,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        """Initialize the Market Encoder.

        Args:
            d_model: Output embedding dimension.
            price_dim: Number of price features (OHLCV = 5).
            volume_dim: Number of volume features (typically 1).
            macro_dim: Number of macroeconomic features.
            sentiment_dim: Number of sentiment features (0 = disabled).
            dropout: Dropout probability.
            activation: Activation function name.
        """
        super().__init__()

        self.d_model = d_model
        self.price_dim = price_dim
        self.volume_dim = volume_dim
        self.macro_dim = macro_dim
        self.sentiment_dim = sentiment_dim

        # Branch output dimensions (proportional to modality importance)
        price_out = 64
        volume_out = 32
        macro_out = 32 if macro_dim > 0 else 0
        sentiment_out = 32 if sentiment_dim > 0 else 0

        # Create modality branches
        self.price_branch = ModalityBranch(price_dim, price_out, activation, dropout)
        self.volume_branch = ModalityBranch(volume_dim, volume_out, activation, dropout)

        if macro_dim > 0:
            self.macro_branch = ModalityBranch(macro_dim, macro_out, activation, dropout)
        else:
            self.macro_branch = None

        if sentiment_dim > 0:
            self.sentiment_branch = ModalityBranch(
                sentiment_dim, sentiment_out, activation, dropout
            )
        else:
            self.sentiment_branch = None

        # Fusion layer: concatenated branches → d_model
        fusion_input_dim = price_out + volume_out + macro_out + sentiment_out

        # Choose activation for fusion
        act_fn = {"gelu": nn.GELU(), "relu": nn.ReLU(), "silu": nn.SiLU()}[activation]

        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, 128),
            nn.LayerNorm(128),
            act_fn,
            nn.Dropout(dropout),
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
        )

        # Initialize fusion weights
        for module in self.fusion.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        price_features: torch.Tensor,
        volume_features: torch.Tensor,
        macro_features: Optional[torch.Tensor] = None,
        sentiment_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode multi-modal market data into a unified embedding.

        Args:
            price_features: (B, price_dim) — OHLCV price data.
            volume_features: (B, volume_dim) — Trading volume.
            macro_features: (B, macro_dim) — Macroeconomic indicators.
                           Pass None if macro data is not available.
            sentiment_features: (B, sentiment_dim) — Sentiment scores.
                               Pass None if sentiment data is not available.

        Returns:
            market_state: (B, d_model) — Unified market state embedding.
        """
        # Process each modality
        price_emb = self.price_branch(price_features)  # (B, 64)
        volume_emb = self.volume_branch(volume_features)  # (B, 32)

        # Collect all branch outputs
        branch_outputs = [price_emb, volume_emb]

        if self.macro_branch is not None:
            if macro_features is not None:
                macro_emb = self.macro_branch(macro_features)  # (B, 32)
            else:
                # Zero embedding if macro data not available
                macro_emb = torch.zeros(
                    price_features.shape[0], 32,
                    device=price_features.device, dtype=price_features.dtype,
                )
            branch_outputs.append(macro_emb)

        if self.sentiment_branch is not None:
            if sentiment_features is not None:
                sentiment_emb = self.sentiment_branch(sentiment_features)
            else:
                sentiment_emb = torch.zeros(
                    price_features.shape[0], 32,
                    device=price_features.device, dtype=price_features.dtype,
                )
            branch_outputs.append(sentiment_emb)

        # Concatenate and fuse
        concatenated = torch.cat(branch_outputs, dim=-1)
        market_state = self.fusion(concatenated)

        return market_state

    def get_embedding_dim(self) -> int:
        """Return the output embedding dimension."""
        return self.d_model

    def count_parameters(self) -> int:
        """Count total number of trainable parameters.

        Useful for reporting model size in the paper.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
