"""
Dynamic Oscillator Indicators (RSI).

Purpose:
    Implement the Relative Strength Index (RSI) with a dynamically
    configurable period. RSI measures the magnitude of recent price
    changes to evaluate overbought/oversold conditions.

Why RSI?
    RSI is one of the most popular momentum oscillators in technical analysis.
    It oscillates between 0 and 100:
    - RSI > 70: Traditionally considered "overbought" (potential sell signal)
    - RSI < 30: Traditionally considered "oversold" (potential buy signal)
    - RSI ≈ 50: Neutral momentum

    The PERIOD parameter (typically 14) determines sensitivity:
    - Shorter period (e.g., 7): More sensitive, more signals, more false positives
    - Longer period (e.g., 21): Smoother, fewer signals, less responsive

    AMRA dynamically adjusts the period:
    - In trending markets: longer period to avoid false reversal signals
    - In ranging markets: shorter period for quicker overbought/oversold detection

Mathematical Definition:

    Step 1: Compute price changes
        Δ(t) = P(t) - P(t-1)

    Step 2: Separate gains and losses
        Gain(t) = max(Δ(t), 0)
        Loss(t) = max(-Δ(t), 0)     ← absolute value of losses

    Step 3: Compute average gain/loss using Wilder's smoothing
        First average (simple):
            AvgGain(period) = mean(Gain[1:period+1])
            AvgLoss(period) = mean(Loss[1:period+1])

        Subsequent values (exponential smoothing):
            AvgGain(t) = (AvgGain(t-1) × (period-1) + Gain(t)) / period
            AvgLoss(t) = (AvgLoss(t-1) × (period-1) + Loss(t)) / period

    Step 4: Compute RSI
        RS(t) = AvgGain(t) / AvgLoss(t)
        RSI(t) = 100 - 100 / (1 + RS(t))

    Special case: AvgLoss = 0 → RSI = 100 (all gains, no losses)

Why Wilder's Smoothing (Not Simple Average)?
    Wilder's smoothing is equivalent to an EMA with α = 1/period.
    It is the standard RSI definition used by most trading platforms.
    A simple rolling average RSI exists but gives different (less stable) results.
    For research reproducibility, we follow the standard Wilder definition.

Alternatives Considered:
    - Stochastic Oscillator: Compares close to high-low range. Different signal.
      Could be added as future work.
    - Williams %R: Similar to Stochastic. Less popular in literature.
    - CCI (Commodity Channel Index): Uses mean deviation. More complex.

Time Complexity: O(T) — single pass after initial period
Space Complexity: O(T)

Dependencies:
    - numpy
    - src.indicators.base

Example Usage:
    >>> rsi = RSI()
    >>> result = rsi.compute(close_prices, period=14)  # Traditional
    >>> result = rsi.compute(close_prices, period=11)  # AMRA-adapted
"""

from typing import Any, Dict

import numpy as np

from src.indicators.base import BaseIndicator, IndicatorResult


class RSI(BaseIndicator):
    """Relative Strength Index with dynamic period.

    RSI measures the speed and magnitude of directional price movements.
    AMRA optimizes the period to match current market dynamics.
    """

    @property
    def name(self) -> str:
        return "RSI"

    @property
    def default_params(self) -> Dict[str, Any]:
        return {"period": 14}

    @property
    def param_ranges(self) -> Dict[str, tuple]:
        return {"period": (5, 50)}

    @property
    def num_outputs(self) -> int:
        return 1

    def compute(self, prices: np.ndarray, **params) -> IndicatorResult:
        """Compute RSI using Wilder's smoothing method.

        Algorithm (Wilder's RSI):
            1. Compute price deltas: Δ = prices[1:] - prices[:-1]
            2. Separate into gains (positive Δ) and losses (|negative Δ|)
            3. First AvgGain/AvgLoss = mean of first `period` gains/losses
            4. Subsequent: smoothed using α = 1/period (Wilder's method)
            5. RS = AvgGain / AvgLoss
            6. RSI = 100 - 100 / (1 + RS)

        Args:
            prices: Close price array of shape (T,).
            period: RSI calculation period. Default=14, range=[5, 50].

        Returns:
            IndicatorResult with RSI values in [0, 100].
            First `period` values are NaN (warmup period).
        """
        prices = self.validate_prices(prices)
        validated = self.validate_params(params)
        period = validated["period"]

        T = len(prices)
        result = np.full(T, np.nan, dtype=np.float64)

        # Need at least period + 1 prices to compute first RSI
        if T < period + 1:
            return IndicatorResult(
                values=result,
                name=f"RSI_{period}",
                params=validated,
                warmup_period=T,
            )

        # Step 1: Price changes
        deltas = np.diff(prices)  # shape (T-1,)

        # Step 2: Separate gains and losses
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)

        # Step 3: Initial averages (simple mean of first `period` values)
        avg_gain = np.mean(gains[:period])
        avg_loss = np.mean(losses[:period])

        # Step 4: Compute RSI for each subsequent point using Wilder's smoothing
        rsi_values = np.empty(T - period, dtype=np.float64)

        # First RSI value
        if avg_loss == 0:
            rsi_values[0] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi_values[0] = 100.0 - 100.0 / (1.0 + rs)

        # Subsequent RSI values with exponential smoothing
        for t in range(1, len(rsi_values)):
            idx = period + t - 1  # index into gains/losses arrays
            if idx < len(gains):
                avg_gain = (avg_gain * (period - 1) + gains[idx]) / period
                avg_loss = (avg_loss * (period - 1) + losses[idx]) / period

                if avg_loss == 0:
                    rsi_values[t] = 100.0
                else:
                    rs = avg_gain / avg_loss
                    rsi_values[t] = 100.0 - 100.0 / (1.0 + rs)
            else:
                rsi_values[t] = np.nan

        # Place results with proper offset
        # RSI is undefined for first `period` values
        result[period:] = rsi_values

        return IndicatorResult(
            values=result,
            name=f"RSI_{period}",
            params=validated,
            warmup_period=period,
        )
