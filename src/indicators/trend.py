"""
Dynamic Trend Indicators (MACD).

Purpose:
    Implement the Moving Average Convergence Divergence (MACD) indicator
    with dynamically configurable parameters (fast period, slow period,
    signal period). MACD is a trend-following momentum indicator.

Why MACD?
    MACD is the most widely used trend indicator because it captures both
    trend direction AND momentum in a single indicator. It consists of:

    1. MACD Line = EMA(fast) - EMA(slow)
       → When MACD > 0: short-term trend is above long-term (bullish)
       → When MACD < 0: short-term trend is below long-term (bearish)

    2. Signal Line = EMA(MACD Line, signal_period)
       → Smoothed version of MACD for crossover signals

    3. Histogram = MACD Line - Signal Line
       → Rate of change of the trend. Histogram increasing → momentum growing.

Mathematical Definition:

    MACD_Line(t) = EMA(prices, fast)(t) - EMA(prices, slow)(t)
    Signal(t)    = EMA(MACD_Line, signal)(t)
    Histogram(t) = MACD_Line(t) - Signal(t)

    Traditional parameters: fast=12, slow=26, signal=9

    AMRA adapts all three parameters:
    - In fast-moving markets: smaller fast/slow periods (e.g., 8/18)
    - In slow-moving markets: larger fast/slow periods (e.g., 15/35)

Constraint:
    fast < slow (always). If AMRA outputs fast >= slow, we swap them.
    This is handled in the compute method as a soft constraint.

Alternatives Considered:
    - ADX (Average Directional Index): Measures trend strength but not direction.
      ADX complements MACD but is less commonly used. Could be added later.
    - Parabolic SAR: Trend following with stop-and-reverse. Different paradigm.
    - Ichimoku Cloud: Complex multi-line system. Too many parameters for AMRA
      to optimize in the initial version.

Time Complexity: O(T) — three EMA computations
Space Complexity: O(T) for three output arrays

Dependencies:
    - numpy
    - src.indicators.base

Example Usage:
    >>> macd = MACD()
    >>> result = macd.compute(prices, fast=12, slow=26, signal=9)  # Traditional
    >>> result = macd.compute(prices, fast=10, slow=22, signal=8)  # AMRA-adapted
    >>> macd_line, signal_line, histogram = result.values.T
"""

from typing import Any, Dict

import numpy as np

from src.indicators.base import BaseIndicator, IndicatorResult


def _compute_ema(prices: np.ndarray, window: int) -> np.ndarray:
    """Compute EMA as a helper function (used by MACD internally).

    This is a private helper that returns raw EMA values without
    NaN padding, for use in MACD computation.

    Args:
        prices: Input array of shape (T,).
        window: EMA span/period.

    Returns:
        EMA values of shape (T,). First value = prices[0].
    """
    alpha = 2.0 / (window + 1.0)
    ema = np.empty_like(prices, dtype=np.float64)
    ema[0] = prices[0]
    for t in range(1, len(prices)):
        ema[t] = alpha * prices[t] + (1.0 - alpha) * ema[t - 1]
    return ema


class MACD(BaseIndicator):
    """Moving Average Convergence Divergence with dynamic parameters.

    MACD produces three output channels:
        - Column 0: MACD Line (fast EMA - slow EMA)
        - Column 1: Signal Line (EMA of MACD Line)
        - Column 2: Histogram (MACD Line - Signal Line)

    AMRA optimizes fast, slow, and signal periods independently.
    """

    @property
    def name(self) -> str:
        return "MACD"

    @property
    def default_params(self) -> Dict[str, Any]:
        return {"fast": 12, "slow": 26, "signal": 9}

    @property
    def param_ranges(self) -> Dict[str, tuple]:
        return {
            "fast": (5, 30),
            "slow": (15, 60),
            "signal": (3, 20),
        }

    @property
    def num_outputs(self) -> int:
        return 3  # MACD line, Signal line, Histogram

    def compute(self, prices: np.ndarray, **params) -> IndicatorResult:
        """Compute MACD with the specified parameters.

        Algorithm:
            1. Compute EMA(prices, fast) and EMA(prices, slow)
            2. MACD Line = EMA_fast - EMA_slow
            3. Signal Line = EMA(MACD Line, signal)
            4. Histogram = MACD Line - Signal Line

        Constraint enforcement:
            If fast >= slow, we swap them. This can happen because AMRA's
            continuous action space doesn't inherently enforce ordering.

        Args:
            prices: Close price array of shape (T,).
            fast: Fast EMA period. Default=12, range=[5, 30].
            slow: Slow EMA period. Default=26, range=[15, 60].
            signal: Signal line EMA period. Default=9, range=[3, 20].

        Returns:
            IndicatorResult with values of shape (T, 3):
                [:, 0] = MACD Line
                [:, 1] = Signal Line
                [:, 2] = Histogram
            First `slow-1` rows are NaN.
        """
        prices = self.validate_prices(prices)
        validated = self.validate_params(params)
        fast = validated["fast"]
        slow = validated["slow"]
        signal = validated["signal"]

        # Enforce fast < slow constraint
        if fast >= slow:
            fast, slow = slow, fast
            validated["fast"] = fast
            validated["slow"] = slow

        T = len(prices)
        result = np.full((T, 3), np.nan, dtype=np.float64)
        warmup = slow - 1 + signal - 1  # Total warmup for all three outputs

        if T < slow:
            return IndicatorResult(
                values=result,
                name=f"MACD_{fast}_{slow}_{signal}",
                params=validated,
                warmup_period=T,
            )

        # Step 1: Compute fast and slow EMAs
        ema_fast = _compute_ema(prices, fast)
        ema_slow = _compute_ema(prices, slow)

        # Step 2: MACD Line
        macd_line = ema_fast - ema_slow

        # Step 3: Signal Line (EMA of MACD Line)
        signal_line = _compute_ema(macd_line, signal)

        # Step 4: Histogram
        histogram = macd_line - signal_line

        # Apply warmup NaN-padding
        # MACD Line is meaningful after slow-1 warmup
        # Signal Line adds signal-1 more warmup
        result[warmup:, 0] = macd_line[warmup:]
        result[warmup:, 1] = signal_line[warmup:]
        result[warmup:, 2] = histogram[warmup:]

        return IndicatorResult(
            values=result,
            name=f"MACD_{fast}_{slow}_{signal}",
            params=validated,
            warmup_period=warmup,
        )
