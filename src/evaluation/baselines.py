"""
Baseline Strategies for Comparison.

Purpose:
    Provide baseline strategies to compare against the full AMRL framework
    in the paper. Without baselines, results are uninterpretable.

Baselines Implemented:
    1. BuyAndHold:    Simplest possible strategy — buy at start, hold forever.
                      Hard to beat in bull markets.
    2. MovingAverageCrossover: Classic technical analysis.
                      Buy when SMA50 > SMA200, sell otherwise.
                      Widely used in industry and literature.
    3. RandomPolicy:  Random buy/sell/hold decisions.
                      Lower bound — a strategy should beat this.
    4. MeanReversion: Buy when price falls >k% below moving average,
                      sell when price rises >k% above.

Why These Specific Baselines?
    - Buy & Hold: Any strategy must justify its trading costs vs. this
    - MA Crossover: Standard in both industry and ML papers
    - Random: Statistical lower bound
    - Mean Reversion: Different market regime assumption (vs. momentum MA)

    IEEE reviewers will expect at minimum Buy&Hold and one technical baseline.

Dependencies:
    - numpy
    - src.evaluation.prediction_metrics (TradingMetrics)
    - src.environment.portfolio (Portfolio)
    - src.environment.broker (Broker)

Example Usage:
    >>> strategy = MovingAverageCrossover(fast=50, slow=200)
    >>> portfolio_values = strategy.backtest(prices, volumes)
    >>> metrics = TradingMetrics.compute(portfolio_values)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.evaluation.prediction_metrics import TradingMetrics
from src.environment.portfolio import Portfolio

logger = logging.getLogger(__name__)


class BuyAndHoldBaseline:
    """Buy-and-hold strategy.

    Buys the full position at the start and holds until the end.
    Transaction costs are applied once at entry.
    This is a strong baseline in trending markets.
    """

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        allocation: float = 0.99,
    ) -> None:
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.allocation = allocation

    def backtest(self, prices: np.ndarray) -> Dict[str, object]:
        """Run buy-and-hold backtest.

        Args:
            prices: Array of closing prices.

        Returns:
            Dict with 'portfolio_values' and 'metrics'.
        """
        prices = np.asarray(prices)
        n = len(prices)

        if n == 0:
            return {"portfolio_values": [self.initial_capital], "metrics": {}}

        entry_price = prices[0] * (1 + self.slippage)
        entry_cost = entry_price * self.transaction_cost
        shares = (self.initial_capital * self.allocation) / (entry_price + entry_cost)

        portfolio_values = [shares * p for p in prices]
        metrics = TradingMetrics.compute(portfolio_values)

        return {"portfolio_values": portfolio_values, "metrics": metrics, "name": "Buy & Hold"}


class MovingAverageCrossover:
    """Classic moving average crossover strategy.

    Signal:
        - Buy (go long) when fast SMA > slow SMA (uptrend)
        - Sell (close long) when fast SMA < slow SMA (downtrend)
        - No short selling by default

    This is the most widely cited technical analysis strategy.
    SMA(50) vs SMA(200) is the "Golden Cross / Death Cross" in finance.
    """

    def __init__(
        self,
        fast_window: int = 50,
        slow_window: int = 200,
        initial_capital: float = 100_000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        allow_short: bool = False,
    ) -> None:
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.allow_short = allow_short

    def _compute_signals(self, prices: np.ndarray) -> np.ndarray:
        """Compute buy/sell signals from MA crossover.

        Args:
            prices: Closing price array.

        Returns:
            Signal array: +1 (long), -1 (short/sell), 0 (no position).
        """
        n = len(prices)
        signals = np.zeros(n, dtype=np.float64)

        for i in range(self.slow_window, n):
            fast_ma = np.mean(prices[i - self.fast_window:i])
            slow_ma = np.mean(prices[i - self.slow_window:i])
            if fast_ma > slow_ma:
                signals[i] = 1.0   # Long
            elif self.allow_short:
                signals[i] = -1.0  # Short
            else:
                signals[i] = 0.0   # Flat

        return signals

    def backtest(self, prices: np.ndarray) -> Dict[str, object]:
        """Run MA crossover backtest.

        Args:
            prices: Array of closing prices.

        Returns:
            Dict with portfolio_values, metrics, signals.
        """
        prices = np.asarray(prices, dtype=np.float64)
        signals = self._compute_signals(prices)

        portfolio = Portfolio(
            initial_capital=self.initial_capital,
            transaction_cost=self.transaction_cost,
            slippage=self.slippage,
            allow_short=self.allow_short,
        )

        prev_signal = 0.0
        portfolio_values = [self.initial_capital]

        for i, (price, signal) in enumerate(zip(prices, signals)):
            portfolio.update_price(price)

            if signal != prev_signal:
                if signal == 1.0:
                    portfolio.execute_trade(direction=1, fraction=0.95, price=price)
                elif signal == -1.0:
                    portfolio.execute_trade(direction=-1, fraction=0.95, price=price)
                elif signal == 0.0 and prev_signal != 0.0:
                    portfolio.close_position(price)

            portfolio_values.append(portfolio.portfolio_value)
            prev_signal = signal

        metrics = TradingMetrics.compute(portfolio_values)
        logger.info(
            f"MA({self.fast_window}/{self.slow_window}): "
            f"Return={metrics['total_return']:+.2%}, "
            f"Sharpe={metrics['sharpe_ratio']:.3f}"
        )

        return {
            "portfolio_values": portfolio_values,
            "metrics": metrics,
            "signals": signals,
            "name": f"MA({self.fast_window}/{self.slow_window})",
        }


class RandomPolicy:
    """Random buy/sell/hold policy — statistical lower bound.

    At each step, randomly selects one of: buy (33%), sell (33%), hold (33%).
    Uses a fixed random seed for reproducibility.
    """

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        seed: int = 42,
    ) -> None:
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.seed = seed

    def backtest(self, prices: np.ndarray) -> Dict[str, object]:
        """Run random policy backtest.

        Args:
            prices: Array of closing prices.

        Returns:
            Dict with portfolio_values and metrics.
        """
        rng = np.random.RandomState(self.seed)
        prices = np.asarray(prices)

        portfolio = Portfolio(
            initial_capital=self.initial_capital,
            transaction_cost=self.transaction_cost,
            slippage=self.slippage,
        )
        portfolio_values = [self.initial_capital]

        for price in prices:
            portfolio.update_price(price)
            direction = rng.choice([-1, 0, 1])
            size = rng.uniform(0.1, 0.5)
            if direction != 0:
                portfolio.execute_trade(direction=direction, fraction=size, price=price)
            portfolio_values.append(portfolio.portfolio_value)

        metrics = TradingMetrics.compute(portfolio_values)
        return {"portfolio_values": portfolio_values, "metrics": metrics, "name": "Random"}


class MeanReversionStrategy:
    """Mean reversion strategy.

    Buys when price is significantly below its rolling average (oversold),
    sells when price is significantly above (overbought).

    This is the opposite momentum assumption from MA crossover.
    Useful for range-bound markets.
    """

    def __init__(
        self,
        window: int = 20,
        entry_threshold: float = 0.02,
        exit_threshold: float = 0.01,
        initial_capital: float = 100_000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
    ) -> None:
        """Initialize mean reversion strategy.

        Args:
            window: Rolling average window.
            entry_threshold: Buy when price < mean * (1 - threshold).
            exit_threshold: Sell when price > mean * (1 + exit_threshold).
            initial_capital: Starting capital.
            transaction_cost: Per-trade cost rate.
            slippage: Base slippage rate.
        """
        self.window = window
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.slippage = slippage

    def backtest(self, prices: np.ndarray) -> Dict[str, object]:
        """Run mean reversion backtest."""
        prices = np.asarray(prices, dtype=np.float64)
        n = len(prices)

        portfolio = Portfolio(
            initial_capital=self.initial_capital,
            transaction_cost=self.transaction_cost,
            slippage=self.slippage,
            allow_short=False,
        )
        portfolio_values = [self.initial_capital]
        in_position = False

        for i in range(self.window, n):
            price = prices[i]
            ma = np.mean(prices[i - self.window:i])
            portfolio.update_price(price)

            if not in_position and price < ma * (1 - self.entry_threshold):
                portfolio.execute_trade(direction=1, fraction=0.9, price=price)
                in_position = True
            elif in_position and price > ma * (1 + self.exit_threshold):
                portfolio.close_position(price)
                in_position = False

            portfolio_values.append(portfolio.portfolio_value)

        metrics = TradingMetrics.compute(portfolio_values)
        return {
            "portfolio_values": portfolio_values,
            "metrics": metrics,
            "name": f"MeanReversion(w={self.window})",
        }


def run_all_baselines(
    prices: np.ndarray,
    initial_capital: float = 100_000.0,
    transaction_cost: float = 0.001,
    slippage: float = 0.0005,
) -> List[Dict]:
    """Run all baseline strategies on the same price series.

    Convenience function for generating the paper comparison table.

    Args:
        prices: Closing prices for the evaluation period.
        initial_capital: Starting capital.
        transaction_cost: Cost rate.
        slippage: Base slippage rate.

    Returns:
        List of result dicts (one per baseline), each with 'name' and 'metrics'.
    """
    baselines = [
        BuyAndHoldBaseline(initial_capital, transaction_cost, slippage),
        MovingAverageCrossover(50, 200, initial_capital, transaction_cost, slippage),
        MovingAverageCrossover(20, 50, initial_capital, transaction_cost, slippage),
        MeanReversionStrategy(20, 0.02, 0.01, initial_capital, transaction_cost, slippage),
        RandomPolicy(initial_capital, transaction_cost, slippage),
    ]

    results = []
    for baseline in baselines:
        result = baseline.backtest(prices)
        results.append(result)
        m = result["metrics"]
        logger.info(
            f"{result['name']:30s} | "
            f"Return={m.get('total_return', 0):+.2%} | "
            f"Sharpe={m.get('sharpe_ratio', 0):.3f} | "
            f"MaxDD={m.get('max_drawdown', 0):.2%}"
        )

    return results
