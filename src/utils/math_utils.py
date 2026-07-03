"""
Mathematical Utility Functions for AMRL Framework.

Purpose:
    Centralize numerical operations that appear across multiple modules.
    Avoids code duplication and ensures consistent numerical behavior
    (e.g., safe division, EMA accumulation, Sharpe ratio calculation).

Design Philosophy:
    All functions are pure (no side effects), stateless, and accept
    numpy arrays unless a torch version is specifically needed.
    Each function has clear domain constraints and handles edge cases
    explicitly rather than relying on IEEE floating point behavior.

Why a Separate Module?
    Several modules (AMRAReward, TradingRewardEngine, PredictionMetrics)
    independently implement similar utilities like EMA and safe division.
    Centralizing them makes testing trivial and prevents subtle
    inconsistencies (e.g., different EMA alpha conventions).

Dependencies:
    - numpy (core)
    - torch (optional, for tensor-specific operations)

Example Usage:
    >>> from src.utils.math_utils import safe_divide, ema_update, sharpe_ratio
    >>> r = safe_divide(numerator=0.1, denominator=0.0, default=0.0)
    >>> new_ema = ema_update(prev_ema=0.05, new_value=0.04, alpha=0.1)
"""

import numpy as np
from typing import Optional, Union

ArrayLike = Union[np.ndarray, list, float]


# ─── Safe Arithmetic ──────────────────────────────────────────────────────────

def safe_divide(
    numerator: float,
    denominator: float,
    default: float = 0.0,
    eps: float = 1e-10,
) -> float:
    """Divide numerator by denominator safely, returning default when near zero.

    Why not just use eps in denominator directly?
    Adding eps to the denominator distorts the result — e.g.,
    safe_divide(1.0, 0.0001 + eps) ≠ safe_divide(1.0, 0.0001).
    This function gives the *mathematically correct* result when
    |denominator| > eps and the *safe default* otherwise.

    Args:
        numerator: Dividend.
        denominator: Divisor.
        default: Value to return when denominator is near zero.
        eps: Threshold for "near zero".

    Returns:
        numerator / denominator if |denominator| > eps, else default.
    """
    if abs(denominator) < eps:
        return default
    return numerator / denominator


def safe_log(x: float, eps: float = 1e-10) -> float:
    """Natural log with a floor at eps to prevent log(0) = -inf.

    Args:
        x: Input value.
        eps: Floor value.

    Returns:
        log(max(x, eps)).
    """
    return float(np.log(max(x, eps)))


def clip(value: float, lo: float, hi: float) -> float:
    """Clip value to [lo, hi] range.

    Args:
        value: Input.
        lo: Lower bound.
        hi: Upper bound.

    Returns:
        Clipped value.
    """
    return max(lo, min(hi, value))


# ─── Exponential Moving Average ───────────────────────────────────────────────

def ema_update(
    prev_ema: float,
    new_value: float,
    alpha: float = 0.1,
) -> float:
    """Update an Exponential Moving Average with a new observation.

    Formula: EMA_t = alpha * new_value + (1 - alpha) * EMA_{t-1}

    Alpha convention:
        - alpha = 0.1 → slow (more history, less reactive)
        - alpha = 0.9 → fast (less history, very reactive)

    This is "smoothing factor" convention (NOT the "span" convention
    used by pandas where alpha = 2 / (span + 1)).

    Args:
        prev_ema: Previous EMA value.
        new_value: New observation to incorporate.
        alpha: Smoothing factor in (0, 1].

    Returns:
        Updated EMA value.
    """
    if not 0 < alpha <= 1:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    return alpha * new_value + (1 - alpha) * prev_ema


def ema_array(values: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Compute EMA for an entire array.

    Args:
        values: Input time series.
        alpha: Smoothing factor.

    Returns:
        EMA array of the same shape.
    """
    values = np.asarray(values, dtype=np.float64)
    result = np.empty_like(values)
    result[0] = values[0]
    for i in range(1, len(values)):
        result[i] = ema_update(result[i - 1], values[i], alpha)
    return result


# ─── Financial Statistics ─────────────────────────────────────────────────────

def sharpe_ratio(
    returns: ArrayLike,
    risk_free_rate: float = 0.0,
    annualization: int = 252,
) -> float:
    """Compute the annualized Sharpe ratio.

    Sharpe = (mean_return - rf) / std_return * sqrt(annualization)

    Why annualization=252?
    252 is the number of US trading days per year. We assume daily returns.

    Args:
        returns: Array of period returns (e.g., daily portfolio returns).
        risk_free_rate: Risk-free rate per period.
        annualization: Periods per year for annualization.

    Returns:
        Annualized Sharpe ratio. Returns 0.0 if std == 0.
    """
    returns = np.asarray(returns, dtype=np.float64)
    if len(returns) < 2:
        return 0.0
    excess = returns - risk_free_rate
    std = np.std(excess, ddof=1)
    if std < 1e-10:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(annualization))


def sortino_ratio(
    returns: ArrayLike,
    risk_free_rate: float = 0.0,
    annualization: int = 252,
) -> float:
    """Compute the annualized Sortino ratio.

    Like Sharpe but only penalizes DOWNSIDE volatility.
    More appropriate for asymmetric return distributions.

    Sortino = (mean_return - rf) / downside_std * sqrt(annualization)

    Args:
        returns: Array of period returns.
        risk_free_rate: Risk-free rate per period.
        annualization: Periods per year.

    Returns:
        Annualized Sortino ratio.
    """
    returns = np.asarray(returns, dtype=np.float64)
    if len(returns) < 2:
        return 0.0
    excess = returns - risk_free_rate
    downside = excess[excess < 0]
    if len(downside) == 0:
        return float("inf")  # No downside = perfect (infinite Sortino)
    downside_std = np.std(downside, ddof=1)
    if downside_std < 1e-10:
        return float("inf")
    return float(np.mean(excess) / downside_std * np.sqrt(annualization))


def max_drawdown(portfolio_values: ArrayLike) -> float:
    """Compute maximum peak-to-trough drawdown.

    Max Drawdown = max over all (peak, trough) pairs of:
        (peak_value - trough_value) / peak_value

    Always returns a NON-NEGATIVE value (0 = no drawdown ever).

    Args:
        portfolio_values: Array of portfolio values over time.

    Returns:
        Maximum drawdown as a fraction (e.g., 0.20 = 20% drawdown).
    """
    values = np.asarray(portfolio_values, dtype=np.float64)
    if len(values) < 2:
        return 0.0
    rolling_peak = np.maximum.accumulate(values)
    drawdowns = (rolling_peak - values) / (rolling_peak + 1e-10)
    return float(np.max(drawdowns))


def calmar_ratio(
    portfolio_values: ArrayLike,
    annualization: int = 252,
) -> float:
    """Compute the Calmar ratio (annualized return / max drawdown).

    Args:
        portfolio_values: Portfolio value series.
        annualization: Trading days per year.

    Returns:
        Calmar ratio. Returns 0.0 if max drawdown is zero.
    """
    values = np.asarray(portfolio_values, dtype=np.float64)
    if len(values) < 2:
        return 0.0
    total_return = (values[-1] / values[0]) - 1.0
    n_periods = len(values)
    annual_return = (1 + total_return) ** (annualization / n_periods) - 1
    mdd = max_drawdown(values)
    return safe_divide(annual_return, mdd, default=0.0)


def annualized_return(
    portfolio_values: ArrayLike,
    annualization: int = 252,
) -> float:
    """Compute compound annual growth rate (CAGR).

    CAGR = (final / initial) ^ (annualization / n_periods) - 1

    Args:
        portfolio_values: Portfolio value series.
        annualization: Trading days per year.

    Returns:
        CAGR as a fraction.
    """
    values = np.asarray(portfolio_values, dtype=np.float64)
    if len(values) < 2 or values[0] <= 0:
        return 0.0
    n = len(values)
    return float((values[-1] / values[0]) ** (annualization / n) - 1)


def win_rate(returns: ArrayLike) -> float:
    """Fraction of periods with positive return.

    Args:
        returns: Array of period returns.

    Returns:
        Win rate in [0, 1].
    """
    returns = np.asarray(returns, dtype=np.float64)
    if len(returns) == 0:
        return 0.0
    return float(np.mean(returns > 0))


def profit_factor(returns: ArrayLike) -> float:
    """Ratio of gross profits to gross losses.

    Values > 1 indicate the strategy makes more money than it loses.
    Values < 1 indicate a losing strategy.

    Args:
        returns: Array of period returns.

    Returns:
        Profit factor (>= 0). Returns inf if no losses.
    """
    returns = np.asarray(returns, dtype=np.float64)
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    return safe_divide(gains, losses, default=float("inf") if gains > 0 else 0.0)


# ─── Normalization Helpers ─────────────────────────────────────────────────────

def zscore(x: np.ndarray, axis: int = 0, eps: float = 1e-10) -> np.ndarray:
    """Compute Z-score normalization.

    Args:
        x: Input array.
        axis: Axis along which to compute statistics.
        eps: Floor for standard deviation.

    Returns:
        Z-scored array.
    """
    mean = np.mean(x, axis=axis, keepdims=True)
    std = np.std(x, axis=axis, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return (x - mean) / std


def scale_to_range(
    value: float,
    src_min: float,
    src_max: float,
    dst_min: float,
    dst_max: float,
) -> float:
    """Linearly rescale a value from [src_min, src_max] to [dst_min, dst_max].

    Used by AMRA action space to convert policy outputs [0, 1] to
    indicator parameter ranges [5, 200].

    Args:
        value: Input value in source range.
        src_min: Source range minimum.
        src_max: Source range maximum.
        dst_min: Destination range minimum.
        dst_max: Destination range maximum.

    Returns:
        Rescaled value clamped to [dst_min, dst_max].
    """
    if abs(src_max - src_min) < 1e-10:
        return dst_min
    normalized = (value - src_min) / (src_max - src_min)
    scaled = dst_min + normalized * (dst_max - dst_min)
    return float(np.clip(scaled, dst_min, dst_max))


def rolling_zscore(
    x: np.ndarray,
    window: int = 20,
    eps: float = 1e-10,
) -> np.ndarray:
    """Apply rolling Z-score normalization to prevent look-ahead bias.

    Unlike global Z-score (which uses future data to compute mean/std),
    rolling Z-score only uses past `window` observations.

    Args:
        x: 1D input array.
        window: Lookback window for statistics.
        eps: Standard deviation floor.

    Returns:
        Rolling Z-scored array (first `window` values are NaN).
    """
    x = np.asarray(x, dtype=np.float64)
    result = np.full_like(x, np.nan)
    for i in range(window, len(x)):
        segment = x[i - window:i]
        mean = segment.mean()
        std = segment.std()
        std = max(std, eps)
        result[i] = (x[i] - mean) / std
    return result
