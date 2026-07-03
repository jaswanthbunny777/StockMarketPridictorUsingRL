"""
Abstract Base Class for Dynamic Technical Indicators.

Purpose:
    Define a unified interface for all technical indicators that support
    dynamic (runtime-configurable) parameters. This is the foundation
    of AMRA's novelty — instead of computing SMA(50) always, we compute
    SMA(w) where w is chosen by the RL agent.

Why an Abstract Base Class?
    - Enforces a consistent interface across all indicator types
    - Makes it easy to add new indicators without modifying existing code
    - Enables the Adaptive Indicator Generator to treat all indicators uniformly
    - Facilitates testing — mock any indicator with the same interface

Design Decision: NumPy over Pandas
    We use NumPy arrays internally for computation because:
    1. Vectorized NumPy operations are faster than Pandas rolling methods
       for our use case (we need to recompute with different parameters frequently)
    2. The dynamic window sizes make Pandas' .rolling(window) less convenient
       (would need to create new rolling objects each time)
    3. PyTorch tensors interoperate more naturally with NumPy

Inputs:
    prices: np.ndarray of shape (T,) — price series (typically Close)
    Additional inputs vary by indicator type (e.g., High, Low for ATR)

Outputs:
    np.ndarray of shape (T,) — indicator values (NaN-padded at start)

Dependencies:
    - numpy
    - abc (stdlib)

Possible Failure Cases:
    - Window size > len(prices): Returns all NaN
    - Window size < 1: Raises ValueError
    - Input contains NaN: Propagates NaN (documented behavior)

Research Notes:
    Every indicator must handle the "warm-up period" gracefully.
    For a window of size w, the first w-1 values will be NaN.
    The Adaptive Indicator Generator accounts for this by ensuring
    the lookback window is always >= max(all indicator windows).

Example Usage:
    >>> from src.indicators.moving_averages import SMA
    >>> sma = SMA()
    >>> values = sma.compute(close_prices, window=50)
    >>> # AMRA changes the window:
    >>> values = sma.compute(close_prices, window=32)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class IndicatorResult:
    """Container for indicator computation results.

    Attributes:
        values: The computed indicator values, shape (T,) or (T, C)
                where C is the number of output channels.
        name: Human-readable name (e.g., "SMA_50", "RSI_14").
        params: Dictionary of parameters used for this computation.
        warmup_period: Number of initial values that are NaN due to
                       insufficient history.
    """

    values: np.ndarray
    name: str
    params: Dict[str, Any]
    warmup_period: int

    def __repr__(self) -> str:
        valid = np.sum(~np.isnan(self.values) if self.values.ndim == 1
                       else ~np.isnan(self.values[:, 0]))
        total = len(self.values)
        return (
            f"IndicatorResult(name={self.name!r}, "
            f"params={self.params}, "
            f"valid={valid}/{total}, "
            f"warmup={self.warmup_period})"
        )


class BaseIndicator(ABC):
    """Abstract base class for all dynamic technical indicators.

    All indicators in the AMRL framework must:
    1. Accept dynamic parameters (window sizes, periods, etc.)
    2. Return IndicatorResult with metadata
    3. Handle edge cases (short data, NaN propagation)
    4. Be stateless — no internal state between calls

    Subclasses must implement:
        - compute(): Core computation logic
        - name: Human-readable indicator name
        - default_params: Dictionary of default parameter values
        - param_ranges: Dictionary of (min, max) for each parameter
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable indicator name (e.g., 'SMA', 'RSI')."""
        ...

    @property
    @abstractmethod
    def default_params(self) -> Dict[str, Any]:
        """Default parameter values for this indicator.

        These are the 'traditional' fixed values used as baseline.
        Example: {'window': 50} for SMA.
        """
        ...

    @property
    @abstractmethod
    def param_ranges(self) -> Dict[str, tuple]:
        """Valid parameter ranges for AMRA's action space.

        Each value is a (min, max) tuple.
        Example: {'window': (5, 200)} for SMA.
        """
        ...

    @property
    @abstractmethod
    def num_outputs(self) -> int:
        """Number of output channels.

        Most indicators output 1 value per timestep (e.g., SMA, RSI).
        Some output multiple (e.g., MACD outputs 3: MACD line, signal, histogram).
        Bollinger Bands output 3: upper, middle, lower.
        """
        ...

    @abstractmethod
    def compute(self, prices: np.ndarray, **params) -> IndicatorResult:
        """Compute the indicator with the given parameters.

        This is the core method that all subclasses must implement.

        Args:
            prices: Price array of shape (T,). Typically close prices,
                    but some indicators need OHLC (passed via **params).
            **params: Dynamic parameters. If not provided, defaults are used.
                      Example: window=32 for SMA.

        Returns:
            IndicatorResult containing the computed values and metadata.

        Raises:
            ValueError: If parameters are outside valid ranges.
        """
        ...

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and fill in default values for parameters.

        This method:
        1. Fills in missing parameters with defaults
        2. Validates that all parameters are within allowed ranges
        3. Converts float window sizes to integers (for RL output compatibility)

        Args:
            params: Dictionary of parameter name -> value pairs.

        Returns:
            Complete, validated parameter dictionary.

        Raises:
            ValueError: If any parameter is outside its valid range.
        """
        # Start with defaults, override with provided params
        validated = dict(self.default_params)
        validated.update(params)

        # Validate ranges
        for param_name, (lo, hi) in self.param_ranges.items():
            if param_name not in validated:
                continue

            value = validated[param_name]

            # RL agents output continuous values — round to int for windows
            if isinstance(lo, int) and isinstance(hi, int):
                value = int(round(value))
                validated[param_name] = value

            if value < lo or value > hi:
                raise ValueError(
                    f"{self.name}: Parameter '{param_name}' = {value} "
                    f"is outside valid range [{lo}, {hi}]"
                )

        return validated

    def validate_prices(self, prices: np.ndarray) -> np.ndarray:
        """Validate input price array.

        Args:
            prices: Input price array.

        Returns:
            Validated price array (1D, float64).

        Raises:
            ValueError: If prices is empty or wrong shape.
        """
        prices = np.asarray(prices, dtype=np.float64)
        if prices.ndim != 1:
            raise ValueError(
                f"{self.name}: Expected 1D price array, got shape {prices.shape}"
            )
        if len(prices) == 0:
            raise ValueError(f"{self.name}: Empty price array")
        return prices

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name={self.name!r}, "
            f"defaults={self.default_params}, "
            f"outputs={self.num_outputs})"
        )
