"""
Backtester — Walk-Forward Evaluation for Research Papers.

Purpose:
    Perform rigorous walk-forward backtesting for evaluation and paper
    results. Unlike simple in-sample evaluation, walk-forward testing
    prevents data leakage and produces publishable results.

Walk-Forward Protocol:
    Instead of a single train/test split, walk-forward testing uses
    multiple expanding windows:

    Window 1: Train [t0, t1] → Test [t1, t2]
    Window 2: Train [t0, t2] → Test [t2, t3]
    Window 3: Train [t0, t3] → Test [t3, t4]

    This simulates the real-world scenario where:
    1. You train on all available past data
    2. You test on the next period
    3. You retrain (or update) on the new data
    4. Repeat

    Walk-forward results are more reliable than a single test split
    because they average over multiple market regimes.

Baselines Compared:
    1. Buy & Hold: Buy at start, hold until end
    2. Fixed Indicators + TFT: TFT with standard indicator params
    3. Full AMRL Framework: TFT with AMRA-adapted indicators

Dependencies:
    - numpy, pandas
    - src.evaluation.prediction_metrics
    - src.environment.portfolio, broker

Example Usage:
    >>> backtester = Backtester(config)
    >>> results = backtester.run(agent, env_data)
    >>> report = backtester.compare_baselines(results, baseline_results)
"""

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from src.evaluation.prediction_metrics import TradingMetrics
from src.environment.portfolio import Portfolio

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Results from a single backtest run.

    Attributes:
        portfolio_values: Daily portfolio values.
        actions: Actions taken at each step.
        trading_metrics: Computed performance metrics.
        ticker: Ticker symbol.
        start_date: Backtest start index.
        end_date: Backtest end index.
        strategy_name: Name of the strategy.
    """

    portfolio_values: List[float]
    actions: List[np.ndarray]
    trading_metrics: Dict[str, float]
    ticker: str = ""
    start_idx: int = 0
    end_idx: int = 0
    strategy_name: str = "AMRL"


class Backtester:
    """Walk-forward backtester for rigorous strategy evaluation.

    Runs the trading agent over the test set and computes all
    performance metrics needed for the research paper.

    Also provides baseline strategies for comparison:
    - Buy and hold (trivial but hard to beat)
    - Moving average crossover (classic technical analysis)
    """

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
    ) -> None:
        """Initialize backtester.

        Args:
            initial_capital: Starting portfolio value.
            transaction_cost: Per-trade cost rate.
            slippage: Base slippage rate.
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.slippage = slippage

    def run_agent(
        self,
        agent_act_fn: Callable[[np.ndarray], np.ndarray],
        env,
        strategy_name: str = "AMRL",
        deterministic: bool = True,
    ) -> BacktestResult:
        """Run the agent in the environment and collect results.

        Args:
            agent_act_fn: Function that takes obs and returns action.
            env: MarketTradingEnv instance (already configured for test period).
            strategy_name: Name for this backtest run.
            deterministic: Use deterministic policy (no exploration).

        Returns:
            BacktestResult with portfolio history and metrics.
        """
        obs, info = env.reset()
        portfolio_values = [self.initial_capital]
        actions = []
        done = False
        truncated = False

        while not done and not truncated:
            action = agent_act_fn(obs)
            obs, reward, done, truncated, info = env.step(action)
            portfolio_values.append(info["portfolio_value"])
            actions.append(action)

        # Compute metrics
        metrics = TradingMetrics.compute(portfolio_values)

        logger.info(
            f"{strategy_name}: "
            f"Return={metrics['total_return']:+.2%}, "
            f"Sharpe={metrics['sharpe_ratio']:.3f}, "
            f"MaxDD={metrics['max_drawdown']:.2%}"
        )

        return BacktestResult(
            portfolio_values=portfolio_values,
            actions=actions,
            trading_metrics=metrics,
            strategy_name=strategy_name,
        )

    def run_buy_and_hold(
        self,
        prices: np.ndarray,
        start_idx: int = 0,
        end_idx: Optional[int] = None,
    ) -> BacktestResult:
        """Buy-and-hold baseline: buy at start, sell at end.

        Args:
            prices: Price array.
            start_idx: Start bar.
            end_idx: End bar (None = last bar).

        Returns:
            BacktestResult for buy-and-hold.
        """
        if end_idx is None:
            end_idx = len(prices)

        prices_slice = prices[start_idx:end_idx]
        n = len(prices_slice)

        if n == 0:
            return BacktestResult(
                portfolio_values=[self.initial_capital],
                actions=[],
                trading_metrics=TradingMetrics.compute([self.initial_capital]),
                strategy_name="Buy & Hold",
            )

        # Buy shares at start_price (minus one transaction cost)
        start_price = prices_slice[0]
        cost = start_price * self.transaction_cost
        effective_start = start_price * (1 + self.slippage) + cost
        shares = (self.initial_capital * 0.999) / effective_start

        portfolio_values = []
        for price in prices_slice:
            portfolio_values.append(shares * price)

        metrics = TradingMetrics.compute(portfolio_values)

        return BacktestResult(
            portfolio_values=portfolio_values,
            actions=[np.array([1.0, 1.0])] * n,  # Always fully invested
            trading_metrics=metrics,
            strategy_name="Buy & Hold",
        )

    def compare(self, results: List[BacktestResult]) -> str:
        """Generate a comparison table of multiple backtest results.

        Args:
            results: List of BacktestResult objects.

        Returns:
            Formatted comparison table string.
        """
        metrics_to_show = [
            ("total_return", "Total Return", "{:+.2%}"),
            ("annual_return", "Annual Return", "{:+.2%}"),
            ("sharpe_ratio", "Sharpe Ratio", "{:.3f}"),
            ("sortino_ratio", "Sortino Ratio", "{:.3f}"),
            ("max_drawdown", "Max Drawdown", "{:.2%}"),
            ("calmar_ratio", "Calmar Ratio", "{:.3f}"),
            ("volatility", "Volatility", "{:.2%}"),
            ("win_rate", "Win Rate", "{:.1f}%"),
            ("profit_factor", "Profit Factor", "{:.3f}"),
        ]

        # Header
        col_width = 18
        strategy_names = [r.strategy_name for r in results]
        header = f"{'Metric':<25}" + "".join(f"{n:>{col_width}}" for n in strategy_names)

        lines = [
            "=" * (25 + col_width * len(results)),
            "  Backtest Comparison",
            "=" * (25 + col_width * len(results)),
            header,
            "-" * (25 + col_width * len(results)),
        ]

        for key, label, fmt in metrics_to_show:
            row = f"{label:<25}"
            for r in results:
                val = r.trading_metrics.get(key, float("nan"))
                if not np.isnan(val):
                    row += f"{fmt.format(val):>{col_width}}"
                else:
                    row += f"{'N/A':>{col_width}}"
            lines.append(row)

        lines.append("=" * (25 + col_width * len(results)))
        return "\n".join(lines)
