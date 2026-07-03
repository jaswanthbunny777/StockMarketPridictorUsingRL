"""
AMRA Action Space Definition.

Purpose:
    Define the continuous action space for the Adaptive Market Representation
    Agent. AMRA outputs an 11-dimensional continuous vector that configures
    technical indicators and feature gates.

Why a Custom Action Space (Not Gymnasium)?
    While we use Gymnasium for the Trading Agent's environment, AMRA operates
    in a different paradigm — it's not interacting with a traditional RL
    environment with states/rewards at every step. Instead:

    1. AMRA observes a market state embedding
    2. Outputs a configuration vector
    3. The configuration is used to compute indicators
    4. Indicators feed the TFT for prediction
    5. Prediction quality determines the reward

    This is more like a "configuration optimization" loop than a traditional
    RL environment, so we define the action space explicitly.

Action Space Layout:
    ┌─────────────────────────────────────────────────────────────┐
    │ Dimension │ Name          │ Range     │ Type     │ Output   │
    │─────────── │──────────────│──────────│─────────│─────────│
    │ 0         │ SMA window    │ [5, 200]  │ integer  │ sigmoid  │
    │ 1         │ EMA window    │ [5, 200]  │ integer  │ sigmoid  │
    │ 2         │ RSI period    │ [5, 50]   │ integer  │ sigmoid  │
    │ 3         │ MACD fast     │ [5, 30]   │ integer  │ sigmoid  │
    │ 4         │ MACD slow     │ [15, 60]  │ integer  │ sigmoid  │
    │ 5         │ MACD signal   │ [3, 20]   │ integer  │ sigmoid  │
    │ 6         │ ATR window    │ [5, 50]   │ integer  │ sigmoid  │
    │ 7         │ BB window     │ [5, 50]   │ integer  │ sigmoid  │
    │ 8         │ Use sentiment │ {0, 1}    │ binary   │ sigmoid  │
    │ 9         │ Use macro     │ {0, 1}    │ binary   │ sigmoid  │
    │ 10        │ Use volume    │ {0, 1}    │ binary   │ sigmoid  │
    └─────────────────────────────────────────────────────────────┘

    The policy network outputs values in [0, 1] (via sigmoid).
    These are then scaled to the appropriate ranges by the FeatureConfig.

Why Continuous (Not Discrete)?
    - Window sizes are ordinal/continuous in nature (SMA=49 ≈ SMA=50)
    - Continuous PPO is more sample-efficient than discretizing into bins
    - Allows smooth adaptation: gradual changes rather than jumps
    - The smoothness penalty in the reward function exploits this continuity

Dependencies:
    - numpy
    - dataclasses

Example Usage:
    >>> space = AMRAActionSpace()
    >>> raw_action = policy.act(state)           # values in [0, 1]
    >>> config = space.decode(raw_action)         # FeatureConfig
    >>> features = generator.compute_adaptive(ohlcv, raw_action)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class ActionDimension:
    """Definition of a single action dimension.

    Attributes:
        name: Human-readable name.
        index: Position in the action vector.
        low: Minimum value after scaling.
        high: Maximum value after scaling.
        is_integer: Whether to round to integer after scaling.
        is_gate: Whether this is a binary feature gate.
        description: What this dimension controls.
    """

    name: str
    index: int
    low: float
    high: float
    is_integer: bool = True
    is_gate: bool = False
    description: str = ""


class AMRAActionSpace:
    """AMRA's 11-dimensional continuous action space.

    Manages the mapping between the policy's raw [0, 1] outputs
    and the actual indicator parameters / feature gates.

    This class provides:
    1. Action space metadata (names, ranges, types)
    2. Encoding: FeatureConfig → raw [0, 1] vector (for initialization)
    3. Decoding: raw [0, 1] vector → FeatureConfig (for execution)
    4. Constraint enforcement (e.g., MACD fast < slow)
    5. Default configuration for Phase 1 baseline
    """

    def __init__(self) -> None:
        """Initialize the action space with all 11 dimensions."""
        self.dimensions: List[ActionDimension] = [
            ActionDimension(
                name="sma_window", index=0, low=5, high=200,
                description="Simple Moving Average rolling window size",
            ),
            ActionDimension(
                name="ema_window", index=1, low=5, high=200,
                description="Exponential Moving Average span",
            ),
            ActionDimension(
                name="rsi_period", index=2, low=5, high=50,
                description="RSI calculation period",
            ),
            ActionDimension(
                name="macd_fast", index=3, low=5, high=30,
                description="MACD fast EMA period",
            ),
            ActionDimension(
                name="macd_slow", index=4, low=15, high=60,
                description="MACD slow EMA period",
            ),
            ActionDimension(
                name="macd_signal", index=5, low=3, high=20,
                description="MACD signal line EMA period",
            ),
            ActionDimension(
                name="atr_window", index=6, low=5, high=50,
                description="Average True Range lookback window",
            ),
            ActionDimension(
                name="bb_window", index=7, low=5, high=50,
                description="Bollinger Bands rolling window",
            ),
            ActionDimension(
                name="use_sentiment", index=8, low=0, high=1,
                is_integer=False, is_gate=True,
                description="Feature gate: include sentiment data",
            ),
            ActionDimension(
                name="use_macro", index=9, low=0, high=1,
                is_integer=False, is_gate=True,
                description="Feature gate: include macroeconomic data",
            ),
            ActionDimension(
                name="use_volume", index=10, low=0, high=1,
                is_integer=False, is_gate=True,
                description="Feature gate: include volume data",
            ),
        ]

        self._dim_by_name = {d.name: d for d in self.dimensions}

    @property
    def action_dim(self) -> int:
        """Total number of action dimensions."""
        return len(self.dimensions)

    @property
    def num_indicator_params(self) -> int:
        """Number of indicator parameter dimensions (non-gate)."""
        return sum(1 for d in self.dimensions if not d.is_gate)

    @property
    def num_gates(self) -> int:
        """Number of feature gate dimensions."""
        return sum(1 for d in self.dimensions if d.is_gate)

    def get_default_action(self) -> np.ndarray:
        """Get the raw action vector corresponding to default indicator params.

        Default params: SMA=50, EMA=200, RSI=14, MACD=(12,26,9), ATR=14, BB=20.
        All feature gates ON.

        Returns:
            np.ndarray of shape (11,) with values in [0, 1].
        """
        defaults = {
            "sma_window": 50, "ema_window": 200, "rsi_period": 14,
            "macd_fast": 12, "macd_slow": 26, "macd_signal": 9,
            "atr_window": 14, "bb_window": 20,
            "use_sentiment": 1.0, "use_macro": 1.0, "use_volume": 1.0,
        }
        return self.encode(defaults)

    def encode(self, params: Dict[str, float]) -> np.ndarray:
        """Encode named parameters to a raw [0, 1] action vector.

        This is the inverse of decode(). Used for:
        - Initializing the policy near default parameters
        - Creating baseline actions for comparison

        Args:
            params: Dictionary of parameter_name → value pairs.

        Returns:
            np.ndarray of shape (11,) with values in [0, 1].
        """
        action = np.zeros(self.action_dim, dtype=np.float64)

        for dim in self.dimensions:
            if dim.name in params:
                value = params[dim.name]
                # Scale from [low, high] → [0, 1]
                if dim.high > dim.low:
                    action[dim.index] = (value - dim.low) / (dim.high - dim.low)
                else:
                    action[dim.index] = 0.5
            else:
                action[dim.index] = 0.5  # Default to midpoint

        return np.clip(action, 0.0, 1.0)

    def decode(self, action: np.ndarray) -> Dict[str, float]:
        """Decode a raw [0, 1] action vector to named parameters.

        Args:
            action: np.ndarray of shape (11,) with values in [0, 1].

        Returns:
            Dictionary of parameter_name → decoded value.
        """
        action = np.clip(np.asarray(action, dtype=np.float64), 0.0, 1.0)
        params = {}

        for dim in self.dimensions:
            raw = action[dim.index]
            # Scale from [0, 1] → [low, high]
            value = dim.low + raw * (dim.high - dim.low)

            if dim.is_integer:
                value = int(round(value))
            elif dim.is_gate:
                # Threshold at 0.5 for binary gates
                value = 1.0 if raw >= 0.5 else 0.0

            params[dim.name] = value

        # Enforce MACD constraint: fast < slow
        if params["macd_fast"] >= params["macd_slow"]:
            params["macd_fast"], params["macd_slow"] = (
                params["macd_slow"], params["macd_fast"]
            )
            if params["macd_fast"] >= params["macd_slow"]:
                params["macd_slow"] = params["macd_fast"] + 1

        return params

    def get_ranges_array(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get action space bounds as arrays.

        Returns:
            Tuple of (low_bounds, high_bounds), each shape (11,).
            Both are in [0, 1] since the policy outputs sigmoid values.
        """
        return (
            np.zeros(self.action_dim, dtype=np.float64),
            np.ones(self.action_dim, dtype=np.float64),
        )

    def describe(self) -> str:
        """Get a human-readable description of the action space."""
        lines = ["AMRA Action Space (11 dimensions):", ""]
        for d in self.dimensions:
            gate_str = " [GATE]" if d.is_gate else ""
            int_str = " (int)" if d.is_integer else ""
            lines.append(
                f"  [{d.index:2d}] {d.name:15s} "
                f"[{d.low:5.0f}, {d.high:5.0f}]{int_str}{gate_str}"
                f"  — {d.description}"
            )
        return "\n".join(lines)
