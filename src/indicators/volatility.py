"""
Dynamic Volatility Indicators (ATR and Bollinger Bands).

Purpose:
    Implement Average True Range (ATR) and Bollinger Bands with dynamically
    configurable window sizes. These indicators measure market volatility,
    which is critical for:
    - Risk management (position sizing, stop-loss placement)
    - Regime detection (high vs. low volatility periods)
    - Confidence estimation (wider bands = more uncertainty)

Why Volatility Indicators?
    Volatility is the single most important factor in risk management.
    - ATR: Measures the average magnitude of price movement per bar.
      Used for stop-loss placement and position sizing.
    - Bollinger Bands: Show price relative to its statistical distribution.
      Prices touching upper/lower bands suggest extreme moves.

    AMRA adapts these windows because optimal volatility measurement
    depends on the current regime:
    - In calm markets: shorter ATR window captures recent conditions
    - In crisis: longer window provides more stable volatility estimate

═══════════════════════════════════════════════════════════
Average True Range (ATR)
═══════════════════════════════════════════════════════════

Mathematical Definition:

    True Range(t) = max(
        High(t) - Low(t),             ← Current bar range
        |High(t) - Close(t-1)|,       ← Gap up from previous close
        |Low(t) - Close(t-1)|         ← Gap down from previous close
    )

    ATR(t, w) = Wilder's smoothed average of True Range over window w

    ATR(first) = mean(TR[0:w])
    ATR(t) = (ATR(t-1) × (w-1) + TR(t)) / w    ← Wilder's smoothing

═══════════════════════════════════════════════════════════
Bollinger Bands
═══════════════════════════════════════════════════════════

Mathematical Definition:

    Middle Band = SMA(prices, window)
    Upper Band  = Middle Band + num_std × StdDev(prices, window)
    Lower Band  = Middle Band - num_std × StdDev(prices, window)

    Band Width  = (Upper - Lower) / Middle    ← Normalized width
    %B          = (Price - Lower) / (Upper - Lower)  ← Position within bands

    Traditional: window=20, num_std=2.0
    With num_std=2: ~95% of prices should fall within the bands
    (assuming normal distribution, which markets violate — fat tails)

Dependencies:
    - numpy
    - src.indicators.base

Example Usage:
    >>> atr = ATR()
    >>> result = atr.compute(close, high=high, low=low, window=14)

    >>> bb = BollingerBands()
    >>> result = bb.compute(close, window=20, num_std=2.0)
    >>> upper, middle, lower = result.values.T
"""

from typing import Any, Dict

import numpy as np

from src.indicators.base import BaseIndicator, IndicatorResult


class ATR(BaseIndicator):
    """Average True Range with dynamic window.

    ATR measures volatility by considering the full range of price movement
    including gaps. It is used for:
    - Dynamic stop-loss placement (e.g., stop at 2 × ATR below entry)
    - Position sizing (smaller position when ATR is high)
    - Regime detection (high ATR = volatile regime)

    AMRA optimizes the ATR window to balance responsiveness vs. stability.

    Note: ATR requires High, Low, and Close prices. Close is passed as the
    main `prices` argument; High and Low are passed via keyword arguments.
    """

    @property
    def name(self) -> str:
        return "ATR"

    @property
    def default_params(self) -> Dict[str, Any]:
        return {"window": 14}

    @property
    def param_ranges(self) -> Dict[str, tuple]:
        return {"window": (5, 50)}

    @property
    def num_outputs(self) -> int:
        return 1

    def compute(self, prices: np.ndarray, **params) -> IndicatorResult:
        """Compute ATR using Wilder's smoothing method.

        Algorithm:
            1. Compute True Range for each bar
            2. First ATR = simple mean of first `window` True Ranges
            3. Subsequent ATR: Wilder's exponential smoothing

        Args:
            prices: Close price array of shape (T,).
            high: High price array of shape (T,). Required.
            low: Low price array of shape (T,). Required.
            window: ATR lookback period. Default=14, range=[5, 50].

        Returns:
            IndicatorResult with ATR values. First `window` values are NaN.

        Raises:
            ValueError: If 'high' or 'low' arrays are not provided.
        """
        prices = self.validate_prices(prices)

        # Extract and validate high/low arrays
        high = params.pop("high", None)
        low = params.pop("low", None)

        if high is None or low is None:
            raise ValueError(
                f"{self.name}: 'high' and 'low' price arrays are required. "
                f"Pass them as keyword arguments: compute(close, high=high, low=low)"
            )

        high = np.asarray(high, dtype=np.float64)
        low = np.asarray(low, dtype=np.float64)

        if len(high) != len(prices) or len(low) != len(prices):
            raise ValueError(
                f"{self.name}: high ({len(high)}), low ({len(low)}), and "
                f"close ({len(prices)}) must have the same length"
            )

        validated = self.validate_params(params)
        window = validated["window"]

        T = len(prices)
        result = np.full(T, np.nan, dtype=np.float64)

        if T < window + 1:
            return IndicatorResult(
                values=result,
                name=f"ATR_{window}",
                params=validated,
                warmup_period=T,
            )

        # Step 1: Compute True Range
        # TR(t) = max(H(t)-L(t), |H(t)-C(t-1)|, |L(t)-C(t-1)|)
        tr = np.empty(T, dtype=np.float64)
        tr[0] = high[0] - low[0]  # First bar: just the range

        high_low = high[1:] - low[1:]
        high_prev_close = np.abs(high[1:] - prices[:-1])
        low_prev_close = np.abs(low[1:] - prices[:-1])

        tr[1:] = np.maximum(high_low, np.maximum(high_prev_close, low_prev_close))

        # Step 2: First ATR = simple mean
        atr_value = np.mean(tr[:window])
        result[window - 1] = atr_value

        # Step 3: Wilder's smoothing for subsequent values
        for t in range(window, T):
            atr_value = (atr_value * (window - 1) + tr[t]) / window
            result[t] = atr_value

        return IndicatorResult(
            values=result,
            name=f"ATR_{window}",
            params=validated,
            warmup_period=window - 1,
        )


class BollingerBands(BaseIndicator):
    """Bollinger Bands with dynamic window and standard deviation multiplier.

    Bollinger Bands create an envelope around price based on its
    statistical distribution. They show:
    - Middle Band: SMA (trend direction)
    - Upper Band: SMA + k×σ (resistance / overbought boundary)
    - Lower Band: SMA - k×σ (support / oversold boundary)

    Output has 3 channels:
        - Column 0: Upper Band
        - Column 1: Middle Band (SMA)
        - Column 2: Lower Band

    AMRA optimizes the window size (and optionally num_std) to adapt
    the band width to current volatility regime.
    """

    @property
    def name(self) -> str:
        return "BB"

    @property
    def default_params(self) -> Dict[str, Any]:
        return {"window": 20, "num_std": 2.0}

    @property
    def param_ranges(self) -> Dict[str, tuple]:
        return {
            "window": (5, 50),
            "num_std": (1.0, 3.0),
        }

    @property
    def num_outputs(self) -> int:
        return 3  # Upper, Middle, Lower

    def compute(self, prices: np.ndarray, **params) -> IndicatorResult:
        """Compute Bollinger Bands.

        Algorithm:
            1. Middle = SMA(prices, window)
            2. StdDev = rolling standard deviation(prices, window)
            3. Upper = Middle + num_std × StdDev
            4. Lower = Middle - num_std × StdDev

        Args:
            prices: Close price array of shape (T,).
            window: SMA window for middle band. Default=20, range=[5, 50].
            num_std: Number of standard deviations for bands. Default=2.0.

        Returns:
            IndicatorResult with values of shape (T, 3):
                [:, 0] = Upper Band
                [:, 1] = Middle Band
                [:, 2] = Lower Band
            First `window-1` rows are NaN.
        """
        prices = self.validate_prices(prices)
        validated = self.validate_params(params)
        window = validated["window"]
        num_std = validated["num_std"]

        T = len(prices)
        result = np.full((T, 3), np.nan, dtype=np.float64)

        if window > T:
            return IndicatorResult(
                values=result,
                name=f"BB_{window}_{num_std}",
                params=validated,
                warmup_period=T,
            )

        # Compute rolling SMA and standard deviation
        # Using stride tricks would be faster but less readable
        for t in range(window - 1, T):
            window_data = prices[t - window + 1 : t + 1]
            middle = np.mean(window_data)
            std = np.std(window_data, ddof=0)  # Population std (industry standard)

            result[t, 0] = middle + num_std * std  # Upper
            result[t, 1] = middle                   # Middle
            result[t, 2] = middle - num_std * std  # Lower

        return IndicatorResult(
            values=result,
            name=f"BB_{window}_{num_std}",
            params=validated,
            warmup_period=window - 1,
        )
