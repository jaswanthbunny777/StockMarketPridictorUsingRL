"""
Portfolio Simulator — Realistic Trading Simulation.

Purpose:
    Track portfolio state (cash, positions, value) during backtesting
    and RL training. Enforces realistic constraints:
    - No unlimited buying (must have cash)
    - Position limits
    - Proper P&L tracking including costs

Why Not Use Existing Backtesting Libraries?
    Libraries like Backtrader, Zipline, or VectorBT:
    1. Add heavy dependencies
    2. Are designed for rule-based strategies, not RL integration
    3. Don't provide the tight feedback loop RL needs
    4. Hide cost details we need for reward computation

    A custom simulator gives us full control over:
    - Transaction cost application
    - Reward signal computation
    - State representation for the RL agent
    - Reproducibility (no external library version changes)

Portfolio State:
    - cash: Available cash balance
    - shares: Number of shares held (positive = long, negative = short)
    - portfolio_value: cash + shares × current_price
    - entry_price: Average price of current position (for P&L)

Dependencies:
    - numpy
    - src.environment.broker

Example Usage:
    >>> portfolio = Portfolio(initial_capital=100000)
    >>> portfolio.execute_trade(direction=1, fraction=0.5, price=150.0)
    >>> portfolio.get_state()  # returns dict with cash, shares, value, etc.
"""

import logging
from typing import Dict, List, Optional

import numpy as np

from src.environment.broker import Broker, OrderExecution

logger = logging.getLogger(__name__)


class Portfolio:
    """Simulates a trading portfolio with realistic execution.

    Tracks cash, positions, portfolio value, and performance metrics.
    Integrates with the Broker for transaction costs and slippage.

    Supports:
    - Long positions (buying shares)
    - Short positions (selling shares you don't own)
    - Partial position sizing (fractional allocation)
    - Stop-loss and take-profit orders
    """

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        max_position_pct: float = 1.0,
        allow_short: bool = True,
    ) -> None:
        """Initialize the portfolio.

        Args:
            initial_capital: Starting cash balance.
            transaction_cost: Per-trade cost rate.
            slippage: Base slippage rate.
            max_position_pct: Maximum fraction of portfolio in a single position.
            allow_short: Whether short selling is allowed.
        """
        self.initial_capital = initial_capital
        self.max_position_pct = max_position_pct
        self.allow_short = allow_short

        self.broker = Broker(
            transaction_cost=transaction_cost,
            base_slippage=slippage,
        )

        # State
        self.cash = initial_capital
        self.shares = 0.0
        self.entry_price = 0.0
        self.current_price = 0.0

        # History tracking
        self.portfolio_values: List[float] = [initial_capital]
        self.trade_log: List[Dict] = []
        self.daily_returns: List[float] = []

        # Performance tracking
        self.peak_value = initial_capital
        self.max_drawdown = 0.0

    @property
    def portfolio_value(self) -> float:
        """Current total portfolio value (cash + position value)."""
        return self.cash + self.shares * self.current_price

    @property
    def position_value(self) -> float:
        """Current position value (shares × price)."""
        return self.shares * self.current_price

    @property
    def position_pct(self) -> float:
        """Fraction of portfolio in the current position."""
        pv = self.portfolio_value
        if pv == 0:
            return 0.0
        return abs(self.position_value) / pv

    @property
    def unrealized_pnl(self) -> float:
        """Unrealized profit/loss on current position."""
        if self.shares == 0:
            return 0.0
        return self.shares * (self.current_price - self.entry_price)

    @property
    def total_return(self) -> float:
        """Total return since inception."""
        return (self.portfolio_value - self.initial_capital) / self.initial_capital

    def update_price(self, price: float) -> None:
        """Update the current market price and track performance.

        Args:
            price: Current market price.
        """
        prev_value = self.portfolio_value
        self.current_price = price

        new_value = self.portfolio_value
        self.portfolio_values.append(new_value)

        # Daily return
        if prev_value > 0:
            daily_ret = (new_value - prev_value) / prev_value
            self.daily_returns.append(daily_ret)

        # Update peak and drawdown
        if new_value > self.peak_value:
            self.peak_value = new_value
        drawdown = (self.peak_value - new_value) / self.peak_value
        self.max_drawdown = max(self.max_drawdown, drawdown)

    def execute_trade(
        self,
        direction: int,
        fraction: float,
        price: float,
        avg_volume: Optional[float] = None,
    ) -> Optional[OrderExecution]:
        """Execute a trade based on the Trading Agent's decision.

        Args:
            direction: +1 for buy/long, -1 for sell/short, 0 for hold.
            fraction: Fraction of portfolio to allocate (0 to 1).
                      For close: fraction of current position to close.
            price: Current market price.
            avg_volume: Average daily volume for slippage calculation.

        Returns:
            OrderExecution details, or None if no trade was executed.
        """
        self.current_price = price

        if direction == 0 or abs(fraction) < 1e-6:
            return None  # Hold

        # Calculate target shares
        max_trade_value = self.portfolio_value * self.max_position_pct * abs(fraction)

        if direction > 0:
            # BUY
            # Limit by available cash
            buy_value = min(max_trade_value, self.cash * 0.99)  # Keep 1% buffer
            if buy_value < self.broker.min_trade_size:
                return None

            target_shares = buy_value / price

            execution = self.broker.execute_order(
                order_price=price,
                direction=1,
                shares=target_shares,
                avg_volume=avg_volume,
            )

            # Update portfolio
            cost = execution.executed_price * execution.shares + execution.transaction_cost
            self.cash -= cost

            # Update entry price (weighted average)
            if self.shares >= 0:
                total_shares = self.shares + execution.shares
                if total_shares > 0:
                    self.entry_price = (
                        (self.shares * self.entry_price + execution.shares * execution.executed_price)
                        / total_shares
                    )
                self.shares = total_shares
            else:
                # Covering short position
                self.shares += execution.shares
                if self.shares >= 0:
                    self.entry_price = execution.executed_price

        elif direction < 0:
            if not self.allow_short and self.shares <= 0:
                return None  # Can't short if not allowed

            # SELL
            if self.shares > 0:
                # Closing long position
                sell_shares = min(self.shares, max_trade_value / price)
            else:
                # Opening/adding to short
                sell_shares = max_trade_value / price

            if sell_shares * price < self.broker.min_trade_size:
                return None

            execution = self.broker.execute_order(
                order_price=price,
                direction=-1,
                shares=sell_shares,
                avg_volume=avg_volume,
            )

            # Update portfolio
            proceeds = execution.executed_price * execution.shares - execution.transaction_cost
            self.cash += proceeds
            self.shares -= execution.shares

            if abs(self.shares) < 1e-8:
                self.shares = 0.0
                self.entry_price = 0.0
            elif self.shares < 0:
                self.entry_price = execution.executed_price

        else:
            return None

        # Log trade
        self.trade_log.append({
            "direction": direction,
            "shares": execution.shares,
            "price": execution.executed_price,
            "cost": execution.total_cost,
            "portfolio_value": self.portfolio_value,
        })

        return execution

    def close_position(self, price: float, avg_volume: Optional[float] = None) -> Optional[OrderExecution]:
        """Close the entire current position.

        Args:
            price: Current market price.
            avg_volume: Average daily volume.

        Returns:
            OrderExecution or None if no position to close.
        """
        if abs(self.shares) < 1e-8:
            return None

        direction = -1 if self.shares > 0 else 1
        return self.execute_trade(direction, 1.0, price, avg_volume)

    def get_state(self) -> Dict[str, float]:
        """Get the current portfolio state as a dictionary.

        Used as part of the Trading Agent's observation.

        Returns:
            Dictionary with portfolio metrics.
        """
        return {
            "cash": self.cash,
            "shares": self.shares,
            "portfolio_value": self.portfolio_value,
            "position_pct": self.position_pct,
            "unrealized_pnl": self.unrealized_pnl,
            "total_return": self.total_return,
            "max_drawdown": self.max_drawdown,
            "num_trades": len(self.trade_log),
        }

    def reset(self) -> None:
        """Reset portfolio to initial state for a new episode."""
        self.cash = self.initial_capital
        self.shares = 0.0
        self.entry_price = 0.0
        self.current_price = 0.0
        self.portfolio_values = [self.initial_capital]
        self.trade_log = []
        self.daily_returns = []
        self.peak_value = self.initial_capital
        self.max_drawdown = 0.0
        self.broker.reset()
