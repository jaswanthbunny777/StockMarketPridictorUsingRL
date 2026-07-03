"""
Trading Agent Reward Function and Reward Engine.

Purpose:
    Compute risk-adjusted rewards for the Trading Agent (Level 3).
    The reward combines multiple objectives to encourage profitable
    AND safe trading behavior.

Why Multi-Objective Reward?
    A simple profit-based reward leads to:
    - Excessive risk-taking (lever up for maximum returns)
    - Ignoring drawdowns (large swings are acceptable if net positive)
    - Ignoring transaction costs (overtrades for marginal gains)

    A multi-objective reward forces the agent to balance:
    1. Profit: Actually making money
    2. Risk adjustment: Sharpe/Sortino ratios (risk-adjusted returns)
    3. Drawdown control: Penalty for large portfolio losses
    4. Cost awareness: Transaction costs eat into profits

Reward Formula:
    R_trade(t) = w₁·r_pnl + w₂·r_sharpe + w₃·r_drawdown + w₄·r_cost

    Where:
    - r_pnl = (V(t) - V(t-1)) / V(t-1)  (simple return)
    - r_sharpe = rolling_sharpe(window=20) / sqrt(252)  (annualized)
    - r_drawdown = -max(0, MDD - threshold)  (penalty above threshold)
    - r_cost = -cost(t) / V(t)  (relative cost)

    Default weights: w₁=1.0, w₂=0.5, w₃=0.3, w₄=0.2

Dependencies:
    - numpy

Example Usage:
    >>> reward_engine = TradingRewardEngine()
    >>> reward = reward_engine.compute(
    ...     portfolio_value=105000,
    ...     prev_portfolio_value=100000,
    ...     transaction_cost=50,
    ...     max_drawdown=0.05,
    ... )
"""

from collections import deque
from typing import Optional

import numpy as np


class TradingRewardEngine:
    """Multi-objective reward engine for the Trading Agent.

    Computes a composite reward that balances profit, risk, drawdown,
    and transaction costs. Maintains a rolling window of returns
    for Sharpe ratio computation.
    """

    def __init__(
        self,
        pnl_weight: float = 1.0,
        sharpe_weight: float = 0.5,
        drawdown_weight: float = 0.3,
        cost_weight: float = 0.2,
        drawdown_threshold: float = 0.10,
        sharpe_window: int = 20,
    ) -> None:
        """Initialize the reward engine.

        Args:
            pnl_weight: Weight for PnL component.
            sharpe_weight: Weight for rolling Sharpe ratio.
            drawdown_weight: Weight for drawdown penalty.
            cost_weight: Weight for transaction cost penalty.
            drawdown_threshold: Drawdown level before penalty kicks in (0.10 = 10%).
            sharpe_window: Rolling window for Sharpe ratio computation.
        """
        self.w_pnl = pnl_weight
        self.w_sharpe = sharpe_weight
        self.w_drawdown = drawdown_weight
        self.w_cost = cost_weight
        self.drawdown_threshold = drawdown_threshold
        self.sharpe_window = sharpe_window

        # Rolling returns for Sharpe calculation
        self.returns_history: deque = deque(maxlen=sharpe_window)

    def compute(
        self,
        portfolio_value: float,
        prev_portfolio_value: float,
        transaction_cost: float = 0.0,
        max_drawdown: float = 0.0,
    ) -> dict:
        """Compute the composite trading reward.

        Args:
            portfolio_value: Current portfolio value.
            prev_portfolio_value: Previous portfolio value.
            transaction_cost: Transaction cost incurred this step.
            max_drawdown: Current maximum drawdown of the portfolio.

        Returns:
            Dictionary with 'total' and individual component values.
        """
        # ── PnL Component ──
        if prev_portfolio_value > 0:
            r_pnl = (portfolio_value - prev_portfolio_value) / prev_portfolio_value
        else:
            r_pnl = 0.0

        self.returns_history.append(r_pnl)

        # ── Sharpe Ratio Component ──
        if len(self.returns_history) >= 5:
            returns_arr = np.array(self.returns_history)
            mean_ret = np.mean(returns_arr)
            std_ret = np.std(returns_arr)
            if std_ret > 1e-8:
                # Annualized Sharpe (assuming daily data)
                # Divide by 10 (not 100) so Sharpe contributes meaningfully
                r_sharpe = (mean_ret / std_ret) * np.sqrt(252) / 10.0
            else:
                r_sharpe = 0.0
        else:
            r_sharpe = 0.0

        # ── Drawdown Penalty ──
        # Multiplier reduced from 10 → 2 so drawdown penalty doesn't dominate PnL signal
        if max_drawdown > self.drawdown_threshold:
            r_drawdown = -(max_drawdown - self.drawdown_threshold) * 2.0
        else:
            r_drawdown = 0.0

        # ── Transaction Cost Penalty ──
        if portfolio_value > 0:
            r_cost = -transaction_cost / portfolio_value
        else:
            r_cost = 0.0

        # ── Composite Reward ──
        total = (
            self.w_pnl * r_pnl
            + self.w_sharpe * r_sharpe
            + self.w_drawdown * r_drawdown
            + self.w_cost * r_cost
        )

        return {
            "total": float(total),
            "pnl": float(r_pnl),
            "sharpe": float(r_sharpe),
            "drawdown_penalty": float(r_drawdown),
            "cost_penalty": float(r_cost),
        }


    def reset(self) -> None:
        """Reset for a new episode."""
        self.returns_history.clear()
