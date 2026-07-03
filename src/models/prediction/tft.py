"""
Temporal Fusion Transformer (TFT) — Level 2 Prediction Engine.

Purpose:
    The TFT is the prediction engine of the AMRL framework. It takes
    historical features (including AMRA-adapted indicators) and produces
    multi-horizon predictions with quantile estimates for uncertainty.

Why TFT?
    The TFT is specifically designed for multi-horizon time series forecasting
    with heterogeneous inputs. Key advantages over alternatives:

    1. vs. LSTM: TFT captures long-range dependencies via attention while
       LSTM is limited by vanishing gradients over long sequences.

    2. vs. Standard Transformer: TFT has built-in variable selection and
       interpretable attention, which are essential for financial analysis.

    3. vs. N-BEATS/N-HiTS: TFT handles exogenous features naturally.
       Pure univariate models cannot use indicators or macro data.

    4. vs. Informer/Autoformer: TFT is designed for interpretability,
       which is critical for academic papers and reviewer scrutiny.

Architecture Overview:
    ┌──────────────────────────────────────────┐
    │ Input Embedding & Variable Selection     │
    │  → Feature-wise GRNs + softmax weights   │
    └────────────────┬─────────────────────────┘
                     │
    ┌────────────────┴─────────────────────────┐
    │ Temporal Processing (LSTM Encoder)        │
    │  → Captures local temporal patterns       │
    └────────────────┬─────────────────────────┘
                     │
    ┌────────────────┴─────────────────────────┐
    │ Static Enrichment                         │
    │  → Conditions temporal features on static │
    └────────────────┬─────────────────────────┘
                     │
    ┌────────────────┴─────────────────────────┐
    │ Interpretable Multi-Head Attention        │
    │  → Long-range temporal dependencies       │
    └────────────────┬─────────────────────────┘
                     │
    ┌────────────────┴─────────────────────────┐
    │ Position-wise Feedforward (GRN)           │
    │  → Final nonlinear transformation         │
    └────────────────┬─────────────────────────┘
                     │
    ┌────────────────┴─────────────────────────┐
    │ Quantile Output Layer                     │
    │  → q10, q50, q90 predictions              │
    └──────────────────────────────────────────┘

Inputs:
    historical_features: (B, T_h, F) — lookback window features
    (Optional) static_features: (B, S) — time-invariant features

Outputs:
    predictions: (B, T_f, Q) — quantile predictions for each horizon
    attention_weights: (B, T_h, T_h) — temporal attention patterns
    variable_importance: (B, T_h, F) — feature importance over time

Dependencies:
    - torch, torch.nn
    - src.models.prediction.grn
    - src.models.prediction.variable_selection
    - src.models.prediction.attention

Example Usage:
    >>> tft = TemporalFusionTransformer(
    ...     num_features=10,
    ...     d_model=64,
    ...     n_heads=4,
    ...     forecast_horizon=5,
    ... )
    >>> output = tft(historical_features)
    >>> output["predictions"].shape   # (B, 5, 3)  — 3 quantiles
    >>> output["attention"].shape     # (B, T_h, T_h)
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from src.models.prediction.grn import GatedResidualNetwork, GatedLinearUnit
from src.models.prediction.variable_selection import VariableSelectionNetwork
from src.models.prediction.attention import InterpretableMultiHeadAttention


class TemporalFusionTransformer(nn.Module):
    """Temporal Fusion Transformer for multi-horizon time series forecasting.

    This is a custom implementation (not from pytorch-forecasting) to allow
    tight integration with AMRA's adaptive features and full control
    for the research paper.

    The TFT processes data in these stages:
    1. Variable Selection: Learn which features matter
    2. LSTM Encoding: Capture local temporal patterns
    3. Static Enrichment: Condition on static context (optional)
    4. Self-Attention: Learn long-range dependencies
    5. Feedforward: Final nonlinear transformation
    6. Quantile Output: Produce uncertainty estimates
    """

    def __init__(
        self,
        num_features: int,
        d_model: int = 64,
        n_heads: int = 4,
        num_lstm_layers: int = 1,
        forecast_horizon: int = 5,
        num_targets: int = 1,
        quantiles: Optional[List[float]] = None,
        dropout: float = 0.1,
        d_static: Optional[int] = None,
    ) -> None:
        """Initialize the Temporal Fusion Transformer.

        Args:
            num_features: Number of input features per time step.
            d_model: Internal model dimension.
            n_heads: Number of attention heads.
            num_lstm_layers: Number of LSTM layers in the encoder.
            forecast_horizon: Number of future time steps to predict.
            num_targets: Number of target variables to predict.
            quantiles: List of quantile values to predict.
                       Default: [0.1, 0.5, 0.9] for 10th/50th/90th percentiles.
            dropout: Dropout probability throughout the model.
            d_static: Dimension of static features (None = no static features).
        """
        super().__init__()

        if quantiles is None:
            quantiles = [0.1, 0.5, 0.9]

        self.num_features = num_features
        self.d_model = d_model
        self.n_heads = n_heads
        self.forecast_horizon = forecast_horizon
        self.num_targets = num_targets
        self.quantiles = quantiles
        self.num_quantiles = len(quantiles)

        # ──────────────────────────────────────────
        # 1. Input Projection
        # Project raw features to d_model dimension
        # ──────────────────────────────────────────
        self.input_projection = nn.Linear(num_features, d_model)

        # ──────────────────────────────────────────
        # 2. Variable Selection Network
        # Learn which features matter at each time step
        # ──────────────────────────────────────────
        self.variable_selection = VariableSelectionNetwork(
            d_model=d_model,
            num_inputs=num_features,
            d_input=1,
            d_context=d_model if d_static else None,
            dropout=dropout,
        )

        # ──────────────────────────────────────────
        # 3. LSTM Encoder
        # Capture local temporal dependencies
        # ──────────────────────────────────────────
        self.lstm_encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_lstm_layers,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
            batch_first=True,
        )

        # Post-LSTM gate + residual
        self.post_lstm_gate = GatedResidualNetwork(
            d_model=d_model,
            dropout=dropout,
        )

        # ──────────────────────────────────────────
        # 4. Static Enrichment (optional)
        # Condition temporal features on static context
        # ──────────────────────────────────────────
        if d_static is not None:
            self.static_encoder = GatedResidualNetwork(
                d_model=d_static,
                d_output=d_model,
                dropout=dropout,
            )
            self.static_enrichment = GatedResidualNetwork(
                d_model=d_model,
                d_context=d_model,
                dropout=dropout,
            )
        else:
            self.static_encoder = None
            self.static_enrichment = None

        # ──────────────────────────────────────────
        # 5. Interpretable Multi-Head Attention
        # Learn long-range temporal dependencies
        # ──────────────────────────────────────────
        self.attention = InterpretableMultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )

        # Post-attention gate + residual
        self.post_attention_gate = GatedResidualNetwork(
            d_model=d_model,
            dropout=dropout,
        )

        # ──────────────────────────────────────────
        # 6. Position-wise Feedforward
        # Final nonlinear transformation
        # ──────────────────────────────────────────
        self.positionwise_grn = GatedResidualNetwork(
            d_model=d_model,
            dropout=dropout,
        )

        # ──────────────────────────────────────────
        # 7. Output Layer
        # Produce quantile predictions
        # ──────────────────────────────────────────
        # One output head per quantile per target
        self.output_projection = nn.Linear(
            d_model, num_targets * self.num_quantiles
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize non-GRN weights."""
        nn.init.xavier_uniform_(self.input_projection.weight)
        nn.init.zeros_(self.input_projection.bias)
        nn.init.xavier_uniform_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        historical_features: torch.Tensor,
        static_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through the TFT.

        Args:
            historical_features: (B, T_h, num_features) — Historical input
                                 features (OHLCV + indicators).
            static_features: (B, d_static) — Static features (optional).

        Returns:
            Dictionary with:
                'predictions': (B, forecast_horizon, num_targets * num_quantiles)
                    Quantile predictions for each horizon step.
                'attention': (B, T_h, T_h)
                    Interpretable attention weights.
                'variable_importance': (B, T_h, num_features)
                    Feature importance weights from VSN.
        """
        B, T_h, F = historical_features.shape

        # ── 1. Static context (if available) ──
        static_context = None
        if self.static_encoder is not None and static_features is not None:
            static_context = self.static_encoder(static_features)  # (B, d_model)

        # ── 2. Variable Selection ──
        # VSN expects (B, T, num_inputs * d_input) where d_input=1
        selected_features, variable_importance = self.variable_selection(
            historical_features, context=static_context
        )  # selected: (B, T_h, d_model), importance: (B, T_h, num_features)

        # ── 3. LSTM Encoding ──
        lstm_out, _ = self.lstm_encoder(selected_features)  # (B, T_h, d_model)

        # Post-LSTM gate + residual
        temporal = self.post_lstm_gate(lstm_out)  # (B, T_h, d_model)

        # ── 4. Static Enrichment (optional) ──
        if self.static_enrichment is not None and static_context is not None:
            temporal = self.static_enrichment(
                temporal, context=static_context
            )  # (B, T_h, d_model)

        # ── 5. Self-Attention ──
        attention_out, attention_weights = self.attention(
            query=temporal,
            key=temporal,
            value=temporal,
        )  # attention_out: (B, T_h, d_model), weights: (B, T_h, T_h)

        # Post-attention gate + residual
        attention_out = self.post_attention_gate(attention_out)  # (B, T_h, d_model)

        # ── 6. Position-wise Feedforward ──
        output = self.positionwise_grn(attention_out)  # (B, T_h, d_model)

        # ── 7. Output Projection ──
        # Take the last `forecast_horizon` time steps as prediction basis
        # If T_h >= forecast_horizon, use the last forecast_horizon steps
        # Otherwise, use all available steps
        if T_h >= self.forecast_horizon:
            output_slice = output[:, -self.forecast_horizon:, :]
        else:
            # Pad or repeat if necessary (edge case for very short sequences)
            output_slice = output

        predictions = self.output_projection(output_slice)
        # (B, forecast_horizon, num_targets * num_quantiles)

        return {
            "predictions": predictions,
            "attention": attention_weights,
            "variable_importance": variable_importance,
        }

    def predict_point(
        self,
        historical_features: torch.Tensor,
        static_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Get point predictions (median quantile only).

        Convenience method that returns only the 50th percentile prediction,
        which serves as the point estimate.

        Args:
            historical_features: (B, T_h, num_features)
            static_features: Optional (B, d_static)

        Returns:
            (B, forecast_horizon, num_targets) — Point predictions.
        """
        output = self.forward(historical_features, static_features)
        predictions = output["predictions"]

        # Extract the median (q50) quantile
        # predictions shape: (B, T_f, num_targets * num_quantiles)
        # Reshape to (B, T_f, num_targets, num_quantiles)
        B, T_f, _ = predictions.shape
        predictions = predictions.view(B, T_f, self.num_targets, self.num_quantiles)

        # q50 is at index 1 (for [0.1, 0.5, 0.9])
        q50_idx = self.quantiles.index(0.5) if 0.5 in self.quantiles else 1
        point_predictions = predictions[:, :, :, q50_idx]

        return point_predictions  # (B, T_f, num_targets)

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class QuantileLoss(nn.Module):
    """Quantile Loss (Pinball Loss) for probabilistic forecasting.

    For each quantile q and prediction ŷ:
        QL_q(y, ŷ) = q × max(y - ŷ, 0) + (1-q) × max(ŷ - y, 0)

    Properties:
    - QL(q=0.5) ≡ 0.5 × MAE (recovers median regression)
    - QL(q=0.1): penalizes under-prediction more (lower bound)
    - QL(q=0.9): penalizes over-prediction more (upper bound)

    The total loss is the sum (or mean) across all quantiles,
    encouraging the model to learn the full predictive distribution.
    """

    def __init__(self, quantiles: Optional[List[float]] = None) -> None:
        """Initialize quantile loss.

        Args:
            quantiles: List of quantile values. Default: [0.1, 0.5, 0.9].
        """
        super().__init__()
        if quantiles is None:
            quantiles = [0.1, 0.5, 0.9]
        self.quantiles = quantiles

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute quantile loss.

        Args:
            predictions: (B, T, num_targets * num_quantiles)
            targets: (B, T, num_targets)

        Returns:
            Scalar loss value (mean across all quantiles, targets, and time steps).
        """
        B, T, _ = predictions.shape
        num_targets = targets.shape[-1]
        num_quantiles = len(self.quantiles)

        # Reshape predictions: (B, T, num_targets, num_quantiles)
        predictions = predictions.view(B, T, num_targets, num_quantiles)

        # Expand targets for quantile dimension: (B, T, num_targets, 1)
        targets_expanded = targets.unsqueeze(-1)

        # Compute errors: (B, T, num_targets, num_quantiles)
        errors = targets_expanded - predictions

        # Quantile loss per element
        losses = torch.zeros_like(errors)
        for i, q in enumerate(self.quantiles):
            losses[:, :, :, i] = torch.where(
                errors[:, :, :, i] >= 0,
                q * errors[:, :, :, i],
                (q - 1) * errors[:, :, :, i],
            )

        return losses.mean()
