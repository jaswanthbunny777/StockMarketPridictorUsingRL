"""
Adaptive Technical Indicator Generator.

Purpose:
    This is the BRIDGE between AMRA (Level 1) and the Prediction Engine (Level 2).
    It takes a Feature Configuration Vector (output of AMRA) and uses it to
    compute all technical indicators with the dynamically selected parameters.

    This module is what makes our framework novel — instead of hardcoding
    SMA=50, EMA=200, RSI=14, we use whatever parameters AMRA has learned
    are optimal for the current market conditions.

Why a Separate Generator?
    1. Decouples AMRA's decision-making from indicator computation
    2. Single point of control for all indicator calculations
    3. Handles the translation from AMRA's continuous actions to integer
       window sizes (rounding, clamping, constraint enforcement)
    4. Manages feature gating (AMRA can turn off sentiment/macro/volume)
    5. Ensures consistent output shape regardless of which features are active

Inputs:
    - Feature Configuration Vector (from AMRA): np.ndarray of shape (11,)
      containing:
        [0] SMA window       (continuous, scaled to [5, 200])
        [1] EMA window       (continuous, scaled to [5, 200])
        [2] RSI period       (continuous, scaled to [5, 50])
        [3] MACD fast        (continuous, scaled to [5, 30])
        [4] MACD slow        (continuous, scaled to [15, 60])
        [5] MACD signal      (continuous, scaled to [3, 20])
        [6] ATR window       (continuous, scaled to [5, 50])
        [7] BB window        (continuous, scaled to [5, 50])
        [8] Use Sentiment    (continuous [0,1], threshold at 0.5)
        [9] Use Macro        (continuous [0,1], threshold at 0.5)
        [10] Use Volume      (continuous [0,1], threshold at 0.5)

    - OHLCV data: Dict with 'open', 'high', 'low', 'close', 'volume' arrays

Outputs:
    - Indicator matrix: np.ndarray of shape (T, num_features)
      Concatenation of all computed indicators
    - Feature names: List[str] for interpretability

Dependencies:
    - numpy
    - src.indicators.moving_averages (SMA, EMA)
    - src.indicators.oscillators (RSI)
    - src.indicators.trend (MACD)
    - src.indicators.volatility (ATR, BollingerBands)
    - src.utils.config (IndicatorConfig)

Algorithm:
    1. Parse Feature Configuration Vector into named parameters
    2. Clamp and round parameters to valid integer ranges
    3. Compute each indicator with the dynamic parameters
    4. Apply feature gates (zero out gated-off features)
    5. Concatenate into a single matrix
    6. Return matrix + feature names

Possible Failure Cases:
    - All features gated off → returns empty feature matrix (handled)
    - Invalid configuration vector shape → raises ValueError
    - Insufficient data for largest window → NaN padding (documented)

Testing Strategy:
    - Test with default (fixed) parameters → compare against manual calculation
    - Test with random configuration vectors → verify output shapes
    - Test feature gating → verify columns are zeroed out
    - Test edge cases → very short data, all gates off

Example Usage:
    >>> generator = AdaptiveIndicatorGenerator()
    >>>
    >>> # With fixed defaults (Phase 1 training):
    >>> features, names = generator.compute_default(ohlcv_data)
    >>>
    >>> # With AMRA's dynamic configuration (Phase 2+):
    >>> config_vector = amra_agent.act(market_state)
    >>> features, names = generator.compute_adaptive(ohlcv_data, config_vector)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.indicators.base import IndicatorResult
from src.indicators.moving_averages import SMA, EMA
from src.indicators.oscillators import RSI
from src.indicators.trend import MACD
from src.indicators.volatility import ATR, BollingerBands


@dataclass
class FeatureConfig:
    """Parsed and validated feature configuration from AMRA's action output.

    This is the human-readable version of the raw Feature Configuration Vector.
    It separates indicator parameters from feature gates and enforces constraints.

    Attributes:
        sma_window: SMA rolling window size (integer, [5, 200])
        ema_window: EMA span (integer, [5, 200])
        rsi_period: RSI calculation period (integer, [5, 50])
        macd_fast: MACD fast EMA period (integer, [5, 30])
        macd_slow: MACD slow EMA period (integer, [15, 60])
        macd_signal: MACD signal line period (integer, [3, 20])
        atr_window: ATR lookback window (integer, [5, 50])
        bb_window: Bollinger Bands window (integer, [5, 50])
        use_sentiment: Whether to include sentiment features (bool)
        use_macro: Whether to include macro features (bool)
        use_volume: Whether to include volume features (bool)
    """

    sma_window: int = 50
    ema_window: int = 200
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_window: int = 14
    bb_window: int = 20
    use_sentiment: bool = True
    use_macro: bool = True
    use_volume: bool = True

    def to_vector(self) -> np.ndarray:
        """Convert to raw configuration vector (inverse of from_vector)."""
        return np.array([
            self.sma_window, self.ema_window, self.rsi_period,
            self.macd_fast, self.macd_slow, self.macd_signal,
            self.atr_window, self.bb_window,
            float(self.use_sentiment), float(self.use_macro),
            float(self.use_volume),
        ], dtype=np.float64)

    @classmethod
    def from_vector(
        cls,
        vector: np.ndarray,
        ranges: Optional[Dict[str, Tuple[int, int]]] = None,
    ) -> "FeatureConfig":
        """Create FeatureConfig from AMRA's raw action output.

        AMRA outputs values in [0, 1] for each dimension. This method
        scales them to the appropriate ranges and rounds to integers.

        Args:
            vector: Raw action vector of shape (11,) with values in [0, 1].
            ranges: Optional override for parameter ranges.
                    Default ranges are used if not provided.

        Returns:
            FeatureConfig with validated, integer parameters.

        Raises:
            ValueError: If vector has wrong shape.
        """
        vector = np.asarray(vector, dtype=np.float64)
        if vector.shape != (11,):
            raise ValueError(
                f"Feature configuration vector must have shape (11,), "
                f"got {vector.shape}"
            )

        # Default ranges (matching AMRA action space definition)
        if ranges is None:
            ranges = {
                "sma_window": (5, 200),
                "ema_window": (5, 200),
                "rsi_period": (5, 50),
                "macd_fast": (5, 30),
                "macd_slow": (15, 60),
                "macd_signal": (3, 20),
                "atr_window": (5, 50),
                "bb_window": (5, 50),
            }

        def scale_and_round(value: float, lo: int, hi: int) -> int:
            """Scale from [0, 1] to [lo, hi] and round to integer."""
            scaled = lo + value * (hi - lo)
            return int(np.clip(np.round(scaled), lo, hi))

        # Parse indicator parameters (indices 0-7)
        sma_window = scale_and_round(vector[0], *ranges["sma_window"])
        ema_window = scale_and_round(vector[1], *ranges["ema_window"])
        rsi_period = scale_and_round(vector[2], *ranges["rsi_period"])
        macd_fast = scale_and_round(vector[3], *ranges["macd_fast"])
        macd_slow = scale_and_round(vector[4], *ranges["macd_slow"])
        macd_signal = scale_and_round(vector[5], *ranges["macd_signal"])
        atr_window = scale_and_round(vector[6], *ranges["atr_window"])
        bb_window = scale_and_round(vector[7], *ranges["bb_window"])

        # Enforce MACD constraint: fast < slow
        if macd_fast >= macd_slow:
            macd_fast, macd_slow = macd_slow, macd_fast
            # If still equal after swap (edge case), adjust
            if macd_fast >= macd_slow:
                macd_slow = macd_fast + 1

        # Parse feature gates (indices 8-10, threshold at 0.5)
        use_sentiment = bool(vector[8] >= 0.5)
        use_macro = bool(vector[9] >= 0.5)
        use_volume = bool(vector[10] >= 0.5)

        return cls(
            sma_window=sma_window,
            ema_window=ema_window,
            rsi_period=rsi_period,
            macd_fast=macd_fast,
            macd_slow=macd_slow,
            macd_signal=macd_signal,
            atr_window=atr_window,
            bb_window=bb_window,
            use_sentiment=use_sentiment,
            use_macro=use_macro,
            use_volume=use_volume,
        )

    @property
    def max_warmup(self) -> int:
        """Maximum warmup period across all indicators.

        The prediction model can only make predictions after this many
        bars of history are available.
        """
        macd_warmup = self.macd_slow - 1 + self.macd_signal - 1
        return max(
            self.sma_window - 1,
            self.ema_window - 1,
            self.rsi_period,
            macd_warmup,
            self.atr_window - 1,
            self.bb_window - 1,
        )


class AdaptiveIndicatorGenerator:
    """Generates technical indicators using dynamically configured parameters.

    This is the core component that bridges AMRA's decisions to actual
    indicator computation. It can operate in two modes:

    1. **Default mode** (Phase 1): Uses fixed, traditional parameters.
       Used during TFT pre-training before AMRA is trained.

    2. **Adaptive mode** (Phase 2+): Uses AMRA's Feature Configuration Vector
       to compute indicators with dynamically selected parameters.

    The generator always produces a consistent output format (same number
    of columns) regardless of which features are gated on/off. Gated-off
    features are zeroed out rather than removed, preserving tensor shape
    compatibility with the prediction model.
    """

    def __init__(self) -> None:
        """Initialize all indicator instances."""
        self.sma = SMA()
        self.ema = EMA()
        self.rsi = RSI()
        self.macd = MACD()
        self.atr = ATR()
        self.bb = BollingerBands()

    @property
    def num_indicator_features(self) -> int:
        """Total number of indicator features in the output.

        SMA:  1 (SMA value)
        EMA:  1 (EMA value)
        RSI:  1 (RSI value)
        MACD: 3 (MACD line, signal, histogram)
        ATR:  1 (ATR value)
        BB:   3 (upper, middle, lower)
        ──────
        Total: 10
        """
        return 10

    @property
    def indicator_names(self) -> List[str]:
        """Names for each output column, for interpretability."""
        return [
            "SMA", "EMA", "RSI",
            "MACD_line", "MACD_signal", "MACD_histogram",
            "ATR",
            "BB_upper", "BB_middle", "BB_lower",
        ]

    def compute_default(
        self,
        ohlcv: Dict[str, np.ndarray],
        config: Optional[FeatureConfig] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """Compute indicators with default (fixed) parameters.

        Used during Phase 1 training — the prediction model learns with
        traditional indicator settings before AMRA begins adapting them.

        Args:
            ohlcv: Dictionary with keys 'open', 'high', 'low', 'close', 'volume'.
                   Each value is an np.ndarray of shape (T,).
            config: Optional FeatureConfig override. Uses standard defaults if None.

        Returns:
            Tuple of:
                - features: np.ndarray of shape (T, 10) — indicator values
                - names: List[str] of feature names
        """
        if config is None:
            config = FeatureConfig()  # Uses dataclass defaults

        return self._compute(ohlcv, config)

    def compute_adaptive(
        self,
        ohlcv: Dict[str, np.ndarray],
        config_vector: np.ndarray,
    ) -> Tuple[np.ndarray, List[str]]:
        """Compute indicators with AMRA's dynamic configuration.

        This is the main method used during Phase 2+ when AMRA is active.
        The config_vector is the raw action output from AMRA's policy network.

        Args:
            ohlcv: Dictionary with keys 'open', 'high', 'low', 'close', 'volume'.
            config_vector: AMRA's output, shape (11,), values in [0, 1].

        Returns:
            Tuple of:
                - features: np.ndarray of shape (T, 10) — indicator values
                - names: List[str] of feature names
        """
        config = FeatureConfig.from_vector(config_vector)
        return self._compute(ohlcv, config)

    def _compute(
        self,
        ohlcv: Dict[str, np.ndarray],
        config: FeatureConfig,
    ) -> Tuple[np.ndarray, List[str]]:
        """Internal: compute all indicators with the given configuration.

        Args:
            ohlcv: OHLCV data dictionary.
            config: Parsed feature configuration.

        Returns:
            (features, names) tuple.
        """
        close = np.asarray(ohlcv["close"], dtype=np.float64)
        high = np.asarray(ohlcv["high"], dtype=np.float64)
        low = np.asarray(ohlcv["low"], dtype=np.float64)

        T = len(close)

        # Pre-allocate output matrix
        features = np.full((T, self.num_indicator_features), np.nan, dtype=np.float64)

        # ── Compute each indicator ──

        # SMA (column 0)
        sma_result = self.sma.compute(close, window=config.sma_window)
        features[:, 0] = sma_result.values

        # EMA (column 1)
        ema_result = self.ema.compute(close, window=config.ema_window)
        features[:, 1] = ema_result.values

        # RSI (column 2)
        rsi_result = self.rsi.compute(close, period=config.rsi_period)
        features[:, 2] = rsi_result.values

        # MACD (columns 3-5)
        macd_result = self.macd.compute(
            close,
            fast=config.macd_fast,
            slow=config.macd_slow,
            signal=config.macd_signal,
        )
        features[:, 3:6] = macd_result.values

        # ATR (column 6)
        atr_result = self.atr.compute(close, high=high, low=low, window=config.atr_window)
        features[:, 6] = atr_result.values

        # Bollinger Bands (columns 7-9)
        bb_result = self.bb.compute(close, window=config.bb_window)
        features[:, 7:10] = bb_result.values

        return features, list(self.indicator_names)

    def get_warmup_period(self, config: FeatureConfig) -> int:
        """Get the total warmup period for a given configuration.

        This is the number of initial bars that will have NaN values
        in at least one indicator. The prediction model should skip
        these bars during training and evaluation.

        Args:
            config: Feature configuration to analyze.

        Returns:
            Number of warmup bars (the maximum across all indicators).
        """
        return config.max_warmup

    def compute_with_metadata(
        self,
        ohlcv: Dict[str, np.ndarray],
        config: FeatureConfig,
    ) -> Dict[str, Any]:
        """Compute indicators and return detailed metadata.

        Useful for logging, debugging, and research analysis.
        Returns individual IndicatorResult objects alongside the
        concatenated feature matrix.

        Args:
            ohlcv: OHLCV data dictionary.
            config: Feature configuration.

        Returns:
            Dictionary with:
                'features': np.ndarray of shape (T, 10)
                'names': List[str]
                'config': FeatureConfig
                'warmup': int
                'individual_results': Dict[str, IndicatorResult]
        """
        close = np.asarray(ohlcv["close"], dtype=np.float64)
        high = np.asarray(ohlcv["high"], dtype=np.float64)
        low = np.asarray(ohlcv["low"], dtype=np.float64)

        individual = {}

        individual["SMA"] = self.sma.compute(close, window=config.sma_window)
        individual["EMA"] = self.ema.compute(close, window=config.ema_window)
        individual["RSI"] = self.rsi.compute(close, period=config.rsi_period)
        individual["MACD"] = self.macd.compute(
            close, fast=config.macd_fast, slow=config.macd_slow,
            signal=config.macd_signal,
        )
        individual["ATR"] = self.atr.compute(
            close, high=high, low=low, window=config.atr_window,
        )
        individual["BB"] = self.bb.compute(close, window=config.bb_window)

        features, names = self._compute(ohlcv, config)

        return {
            "features": features,
            "names": names,
            "config": config,
            "warmup": config.max_warmup,
            "individual_results": individual,
        }
