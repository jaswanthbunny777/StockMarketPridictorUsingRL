"""
Prediction and Trading Evaluation Metrics.

Purpose:
    Compute all metrics needed for the IEEE paper:
    - Prediction metrics: MAE, RMSE, MAPE, Direction Accuracy
    - Trading metrics: Annual Return, Sharpe, Sortino, Max Drawdown, Win Rate

Why These Specific Metrics?
    These are the standard metrics used in financial ML literature.
    An IEEE reviewer will expect all of these, plus:
    - Mean ± std across multiple seeds
    - Statistical significance tests
    - Comparison against baselines

Dependencies:
    - numpy
    - scipy (for statistical tests)

Example Usage:
    >>> metrics = PredictionMetrics()
    >>> results = metrics.compute(predictions, actuals)
    >>> print(results)  # {'mae': 0.5, 'rmse': 0.8, 'direction_accuracy': 0.65}
"""

from typing import Dict, List, Optional

import numpy as np


class PredictionMetrics:
    """Compute prediction quality metrics.

    Used to evaluate:
    - TFT prediction quality (Phase 1)
    - AMRA's impact on prediction quality (Phase 2)
    """

    @staticmethod
    def compute(
        predictions: np.ndarray,
        actuals: np.ndarray,
    ) -> Dict[str, float]:
        """Compute all prediction metrics.

        Args:
            predictions: Predicted values, shape (N,) or (N, T).
            actuals: Actual values, same shape as predictions.

        Returns:
            Dictionary of metric names → values.
        """
        predictions = np.asarray(predictions).flatten()
        actuals = np.asarray(actuals).flatten()

        # Remove NaN pairs
        mask = ~(np.isnan(predictions) | np.isnan(actuals))
        predictions = predictions[mask]
        actuals = actuals[mask]

        if len(predictions) == 0:
            return {
                "mae": float("nan"), "rmse": float("nan"),
                "mape": float("nan"), "direction_accuracy": float("nan"),
                "r_squared": float("nan"), "count": 0,
            }

        # MAE: Mean Absolute Error
        mae = np.mean(np.abs(predictions - actuals))

        # RMSE: Root Mean Square Error
        rmse = np.sqrt(np.mean((predictions - actuals) ** 2))

        # MAPE: Mean Absolute Percentage Error
        nonzero = np.abs(actuals) > 1e-8
        if np.any(nonzero):
            mape = np.mean(np.abs((actuals[nonzero] - predictions[nonzero]) / actuals[nonzero])) * 100
        else:
            mape = float("nan")

        # Direction Accuracy: % of times we correctly predict up/down
        if len(predictions) >= 2:
            pred_direction = np.sign(np.diff(predictions))
            actual_direction = np.sign(np.diff(actuals))
            direction_accuracy = np.mean(pred_direction == actual_direction) * 100
        else:
            direction_accuracy = float("nan")

        # R²: Coefficient of determination
        ss_res = np.sum((actuals - predictions) ** 2)
        ss_tot = np.sum((actuals - np.mean(actuals)) ** 2)
        r_squared = 1 - (ss_res / max(ss_tot, 1e-8))

        return {
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
            "direction_accuracy": float(direction_accuracy),
            "r_squared": float(r_squared),
            "count": int(len(predictions)),
        }


class TradingMetrics:
    """Compute trading performance metrics.

    Used to evaluate the Trading Agent (Phase 3) and compare
    against baselines in the paper.
    """

    @staticmethod
    def compute(
        portfolio_values: List[float],
        risk_free_rate: float = 0.02,
        trading_days: int = 252,
    ) -> Dict[str, float]:
        """Compute all trading metrics from portfolio value history.

        Args:
            portfolio_values: List of daily portfolio values.
            risk_free_rate: Annual risk-free rate (for Sharpe/Sortino).
            trading_days: Number of trading days per year.

        Returns:
            Dictionary of metric names → values.
        """
        values = np.array(portfolio_values, dtype=np.float64)
        if len(values) < 2:
            return {
                "total_return": 0.0, "annual_return": 0.0,
                "sharpe_ratio": 0.0, "sortino_ratio": 0.0,
                "max_drawdown": 0.0, "calmar_ratio": 0.0,
                "volatility": 0.0, "win_rate": 0.0,
                "profit_factor": 0.0,
            }

        # Daily returns
        returns = np.diff(values) / values[:-1]

        # Total return
        total_return = (values[-1] - values[0]) / values[0]

        # Annualized return
        num_days = len(returns)
        annual_return = (1 + total_return) ** (trading_days / max(num_days, 1)) - 1

        # Volatility (annualized)
        daily_vol = np.std(returns)
        annual_vol = daily_vol * np.sqrt(trading_days)

        # Sharpe Ratio
        daily_rf = risk_free_rate / trading_days
        excess_returns = returns - daily_rf
        if daily_vol > 1e-8:
            sharpe = np.mean(excess_returns) / daily_vol * np.sqrt(trading_days)
        else:
            sharpe = 0.0

        # Sortino Ratio (uses only downside deviation)
        downside_returns = returns[returns < daily_rf] - daily_rf
        if len(downside_returns) > 0:
            downside_vol = np.sqrt(np.mean(downside_returns ** 2))
            if downside_vol > 1e-8:
                sortino = np.mean(excess_returns) / downside_vol * np.sqrt(trading_days)
            else:
                sortino = 0.0
        else:
            sortino = float("inf") if np.mean(excess_returns) > 0 else 0.0

        # Maximum Drawdown
        peak = np.maximum.accumulate(values)
        drawdowns = (peak - values) / peak
        max_drawdown = np.max(drawdowns)

        # Calmar Ratio (annual return / max drawdown)
        calmar = annual_return / max(max_drawdown, 1e-8)

        # Win Rate (fraction of positive return days)
        win_rate = np.mean(returns > 0) * 100 if len(returns) > 0 else 0.0

        # Profit Factor (sum of gains / sum of losses)
        gains = returns[returns > 0]
        losses = returns[returns < 0]
        total_gains = np.sum(gains) if len(gains) > 0 else 0.0
        total_losses = abs(np.sum(losses)) if len(losses) > 0 else 1e-8
        profit_factor = total_gains / total_losses

        return {
            "total_return": float(total_return),
            "annual_return": float(annual_return),
            "sharpe_ratio": float(sharpe),
            "sortino_ratio": float(sortino),
            "max_drawdown": float(max_drawdown),
            "calmar_ratio": float(calmar),
            "volatility": float(annual_vol),
            "win_rate": float(win_rate),
            "profit_factor": float(profit_factor),
            "num_days": int(num_days),
        }

    @staticmethod
    def format_results(metrics: Dict[str, float]) -> str:
        """Format metrics as a human-readable table.

        Args:
            metrics: Dictionary from compute().

        Returns:
            Formatted string.
        """
        lines = [
            "╔══════════════════════════════════════╗",
            "║       Trading Performance            ║",
            "╠══════════════════════════════════════╣",
            f"║ Total Return:    {metrics['total_return']:>10.2%}         ║",
            f"║ Annual Return:   {metrics['annual_return']:>10.2%}         ║",
            f"║ Sharpe Ratio:    {metrics['sharpe_ratio']:>10.3f}         ║",
            f"║ Sortino Ratio:   {metrics['sortino_ratio']:>10.3f}         ║",
            f"║ Max Drawdown:    {metrics['max_drawdown']:>10.2%}         ║",
            f"║ Volatility:      {metrics['volatility']:>10.2%}         ║",
            f"║ Win Rate:        {metrics['win_rate']:>10.1f}%        ║",
            f"║ Profit Factor:   {metrics['profit_factor']:>10.3f}         ║",
            "╚══════════════════════════════════════╝",
        ]
        return "\n".join(lines)


def compute_statistical_significance(
    results_a: List[float],
    results_b: List[float],
    test: str = "wilcoxon",
) -> Dict[str, float]:
    """Test statistical significance between two models' results.

    Used to compare AMRL framework against baselines in the paper.
    Reports p-value and whether the difference is significant.

    Args:
        results_a: Metric values for model A (e.g., AMRL Sharpe ratios across seeds).
        results_b: Metric values for model B (e.g., baseline Sharpe ratios).
        test: Statistical test to use ("wilcoxon", "ttest").

    Returns:
        Dictionary with test statistic, p-value, and significance flag.
    """
    from scipy import stats

    a = np.array(results_a)
    b = np.array(results_b)

    if test == "wilcoxon":
        # Non-parametric (doesn't assume normal distribution)
        # Better for small sample sizes (N=5 seeds)
        try:
            stat, p_value = stats.wilcoxon(a, b)
        except ValueError:
            # All differences are zero
            stat, p_value = 0.0, 1.0
    elif test == "ttest":
        # Parametric (assumes normal distribution)
        stat, p_value = stats.ttest_rel(a, b)
    else:
        raise ValueError(f"Unknown test: {test}")

    return {
        "test": test,
        "statistic": float(stat),
        "p_value": float(p_value),
        "significant_at_005": bool(p_value < 0.05),
        "significant_at_001": bool(p_value < 0.01),
    }
