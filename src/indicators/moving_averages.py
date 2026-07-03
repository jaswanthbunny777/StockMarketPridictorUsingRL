"""
Dynamic Moving Average Indicators (SMA and EMA).

Purpose:
    Implement Simple Moving Average (SMA) and Exponential Moving Average (EMA)
    with dynamically configurable window sizes. These are the primary indicators
    that AMRA adapts — changing SMA from 50 to 32 or EMA from 200 to 140 based
    on market conditions.

Why Moving Averages?
    Moving averages are the most widely used technical indicators in finance.
    They smooth price data to identify trends by reducing noise.

    - SMA: Equal weight to all observations in the window. Simple, intuitive,
      but lagging. Larger windows → smoother but more lagging.
    - EMA: Exponentially decaying weights — recent prices matter more.
      More responsive to recent changes than SMA.

    The CHOICE of window size is critical:
    - In trending markets: larger windows work better (reduce noise)
    - In choppy/ranging markets: smaller windows are more responsive
    - Traditional approach: fixed windows (SMA=50, EMA=200)
    - Our approach: AMRA dynamically selects optimal windows

Mathematical Definition:

    SMA(t, w) = (1/w) × Σᵢ₌₀ᵂ⁻¹ P(t-i)

    EMA(t, w) = α × P(t) + (1-α) × EMA(t-1, w)
    where α = 2 / (w + 1)     ← smoothing factor

    Key property of α:
    - w=10  → α=0.182  (18.2% weight on latest price)
    - w=50  → α=0.039  (3.9% weight on latest price)
    - w=200 → α=0.010  (1.0% weight on latest price)

    Larger window → smaller α → slower response → smoother line

Alternatives Considered:
    - Weighted Moving Average (WMA): Linear decay weights. Between SMA and EMA.
      Not used because EMA is more popular in practice and research.
    - Hull Moving Average (HMA): Reduces lag. More complex, harder to justify
      dynamic parameterization. Could be added as future work.
    - VWAP: Volume-weighted. Different purpose (intraday fair price).

Time Complexity: O(T) for both SMA and EMA (single pass with cumulative sum)
Space Complexity: O(T) for output array

Possible Failure Cases:
    - window > len(prices): All outputs are NaN
    - window = 1: Output equals input (trivial case but valid)
    - NaN in prices: Propagates through computation

Testing Strategy:
    - Compare against manual calculation on small arrays
    - Compare against pandas.rolling().mean() for SMA
    - Compare against pandas.ewm(span=w).mean() for EMA
    - Edge cases: window=1, window=len(prices), single-element input

Dependencies:
    - numpy
    - src.indicators.base

Example Usage:
    >>> sma = SMA()
    >>> result = sma.compute(close_prices, window=50)  # Traditional
    >>> result = sma.compute(close_prices, window=32)  # AMRA-adapted

    >>> ema = EMA()
    >>> result = ema.compute(close_prices, window=200)  # Traditional
    >>> result = ema.compute(close_prices, window=140)  # AMRA-adapted
"""

from typing import Any, Dict

import numpy as np

from src.indicators.base import BaseIndicator, IndicatorResult


class SMA(BaseIndicator):
    """Simple Moving Average with dynamic window size.

    The SMA is the arithmetic mean of the last `window` prices.
    It treats all observations in the window equally.

    AMRA dynamically adjusts the window based on market conditions:
    - Trending market → larger window (e.g., 50-100) for noise reduction
    - Volatile/choppy market → smaller window (e.g., 10-30) for responsiveness
    """

    @property
    def name(self) -> str:
        return "SMA"

    @property
    def default_params(self) -> Dict[str, Any]:
        return {"window": 50}

    @property
    def param_ranges(self) -> Dict[str, tuple]:
        return {"window": (5, 200)}

    @property
    def num_outputs(self) -> int:
        return 1

    def compute(self, prices: np.ndarray, **params) -> IndicatorResult:
        """Compute SMA with the specified window size.

        Algorithm:
            Uses cumulative sum for O(T) computation instead of naive O(T×w).

            cumsum[i] = Σⱼ₌₀ⁱ prices[j]
            SMA[i] = (cumsum[i] - cumsum[i-w]) / w   for i >= w-1

        Args:
            prices: Close price array of shape (T,).
            window: Rolling window size. Default=50, range=[5, 200].

        Returns:
            IndicatorResult with SMA values. First (window-1) values are NaN.
        """
        prices = self.validate_prices(prices)
        validated = self.validate_params(params)
        window = validated["window"]

        T = len(prices)
        result = np.full(T, np.nan, dtype=np.float64)

        if window > T:
            return IndicatorResult(
                values=result,
                name=f"SMA_{window}",
                params=validated,
                warmup_period=T,
            )

        # Efficient O(T) computation using cumulative sum
        # cumsum[i] = sum of prices[0:i+1]
        cumsum = np.cumsum(prices)

        # SMA[w-1] = cumsum[w-1] / w  (first valid value)
        result[window - 1] = cumsum[window - 1] / window

        # SMA[i] = (cumsum[i] - cumsum[i-w]) / w  for i >= w
        if window < T:
            result[window:] = (cumsum[window:] - cumsum[:-window]) / window

        return IndicatorResult(
            values=result,
            name=f"SMA_{window}",
            params=validated,
            warmup_period=window - 1,
        )


class EMA(BaseIndicator):
    """Exponential Moving Average with dynamic window (span).

    The EMA applies exponentially decaying weights to past prices.
    Unlike SMA, it gives more weight to recent observations.

    The smoothing factor α = 2 / (window + 1) determines how quickly
    the EMA responds to price changes.

    AMRA dynamically adjusts the span:
    - High volatility → smaller span for faster adaptation
    - Low volatility / strong trend → larger span for stability
    """

    @property
    def name(self) -> str:
        return "EMA"

    @property
    def default_params(self) -> Dict[str, Any]:
        return {"window": 200}

    @property
    def param_ranges(self) -> Dict[str, tuple]:
        return {"window": (5, 200)}

    @property
    def num_outputs(self) -> int:
        return 1

    def compute(self, prices: np.ndarray, **params) -> IndicatorResult:
        """Compute EMA with the specified span (window).

        Algorithm:
            α = 2 / (window + 1)

            EMA[0] = prices[0]     ← initialized with first price
            EMA[t] = α × prices[t] + (1 - α) × EMA[t-1]   for t > 0

            Note: We NaN-pad the first (window-1) values to match SMA
            convention, even though EMA is technically defined from t=0.
            This ensures consistent warmup handling across all indicators.

        Why initialize EMA[0] = prices[0]?
            Alternatives:
            - EMA[0] = SMA(first window prices): Common in some implementations.
              We chose simple initialization because AMRA will operate on data
              well past the warmup period, making initialization irrelevant.
            - The warmup NaN-padding effectively hides the initialization period.

        Args:
            prices: Close price array of shape (T,).
            window: EMA span (period). Default=200, range=[5, 200].

        Returns:
            IndicatorResult with EMA values. First (window-1) values are NaN.
        """
        prices = self.validate_prices(prices)
        validated = self.validate_params(params)
        window = validated["window"]

        T = len(prices)
        result = np.full(T, np.nan, dtype=np.float64)

        if window > T:
            return IndicatorResult(
                values=result,
                name=f"EMA_{window}",
                params=validated,
                warmup_period=T,
            )

        # Smoothing factor
        alpha = 2.0 / (window + 1.0)

        # Compute EMA iteratively (no closed-form vectorization for EMA)
        # Initialize with SMA of first 'window' values for stability
        ema_values = np.empty(T, dtype=np.float64)
        ema_values[0] = prices[0]

        for t in range(1, T):
            ema_values[t] = alpha * prices[t] + (1.0 - alpha) * ema_values[t - 1]

        # Apply warmup NaN-padding
        result[window - 1:] = ema_values[window - 1:]

        return IndicatorResult(
            values=result,
            name=f"EMA_{window}",
            params=validated,
            warmup_period=window - 1,
        )
