"""
Broker Model — Transaction Costs and Slippage Simulation.

Purpose:
    Simulate realistic trade execution with transaction costs, slippage,
    and brokerage fees. This prevents the framework from producing
    unrealistically optimistic backtesting results.

Why Realistic Execution Matters:
    Many ML trading papers show impressive results that evaporate when
    real trading costs are considered:
    - A strategy that trades 100x/day with 0.1% cost/trade loses ~10%/day in fees alone
    - Slippage in illiquid markets can be 0.5-1% per trade
    - An IEEE reviewer will immediately question results without realistic costs

    By including these costs from the start, our reward signal and
    evaluation metrics reflect real-world conditions.

Slippage Model:
    Executed price = order_price × (1 + slippage × direction)

    Where:
    - slippage = base_slippage × sqrt(order_size / avg_volume)
    - direction = +1 for buy (pay more), -1 for sell (receive less)

    This models the market impact of order size relative to liquidity.
    Larger orders relative to volume → more slippage.

Transaction Cost Model:
    cost = |trade_value| × cost_rate

    Where cost_rate includes brokerage commission and exchange fees.
    Default: 0.1% (10 bps), which is conservative for retail trading.

Dependencies:
    - numpy

Example Usage:
    >>> broker = Broker(transaction_cost=0.001, base_slippage=0.0005)
    >>> exec_price = broker.execute_order(
    ...     order_price=100.0, direction=1, shares=100, avg_volume=10000
    ... )
    >>> cost = broker.compute_cost(exec_price * 100)
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class OrderExecution:
    """Result of an order execution.

    Attributes:
        order_price: The intended execution price.
        executed_price: Actual execution price after slippage.
        shares: Number of shares traded.
        direction: +1 for buy, -1 for sell.
        slippage_amount: Dollar amount of slippage per share.
        transaction_cost: Total transaction cost in dollars.
        total_cost: slippage_cost + transaction_cost.
    """

    order_price: float
    executed_price: float
    shares: float
    direction: int
    slippage_amount: float
    transaction_cost: float
    total_cost: float


class Broker:
    """Simulates realistic trade execution.

    Models:
    1. Slippage: Price impact from order execution
    2. Transaction costs: Brokerage fees and commissions
    3. Market impact: Larger orders → more slippage

    All costs are subtracted from the portfolio during execution,
    ensuring the Trading Agent learns with realistic constraints.
    """

    def __init__(
        self,
        transaction_cost: float = 0.001,
        base_slippage: float = 0.0005,
        min_trade_size: float = 1.0,
    ) -> None:
        """Initialize the broker.

        Args:
            transaction_cost: Cost rate per trade (0.001 = 0.1% = 10 bps).
            base_slippage: Base slippage rate (0.0005 = 0.05% = 5 bps).
                           Actual slippage scales with order size.
            min_trade_size: Minimum trade size in dollars.
        """
        self.transaction_cost_rate = transaction_cost
        self.base_slippage = base_slippage
        self.min_trade_size = min_trade_size

        # Tracking
        self.total_costs_paid = 0.0
        self.total_slippage_paid = 0.0
        self.num_trades = 0

    def execute_order(
        self,
        order_price: float,
        direction: int,
        shares: float,
        avg_volume: Optional[float] = None,
    ) -> OrderExecution:
        """Execute a trade order with slippage and transaction costs.

        Args:
            order_price: Intended execution price per share.
            direction: +1 for buy, -1 for sell.
            shares: Number of shares to trade (absolute value).
            avg_volume: Average daily volume (for market impact scaling).
                        If None, uses base slippage without scaling.

        Returns:
            OrderExecution with detailed cost breakdown.
        """
        shares = abs(shares)
        if shares == 0:
            return OrderExecution(
                order_price=order_price, executed_price=order_price,
                shares=0, direction=direction,
                slippage_amount=0, transaction_cost=0, total_cost=0,
            )

        # Compute slippage
        if avg_volume is not None and avg_volume > 0:
            # Market impact: scales with sqrt(order_size / volume)
            volume_ratio = shares / avg_volume
            slippage_rate = self.base_slippage * np.sqrt(max(volume_ratio, 0.001))
        else:
            slippage_rate = self.base_slippage

        # Apply slippage in the adverse direction
        # Buy: pay more than mid-price
        # Sell: receive less than mid-price
        slippage_per_share = order_price * slippage_rate * direction
        executed_price = order_price + slippage_per_share

        # Compute transaction cost
        trade_value = abs(executed_price * shares)
        txn_cost = trade_value * self.transaction_cost_rate

        # Total cost
        slippage_cost = abs(slippage_per_share * shares)
        total_cost = slippage_cost + txn_cost

        # Update tracking
        self.total_costs_paid += txn_cost
        self.total_slippage_paid += slippage_cost
        self.num_trades += 1

        return OrderExecution(
            order_price=order_price,
            executed_price=executed_price,
            shares=shares,
            direction=direction,
            slippage_amount=slippage_per_share,
            transaction_cost=txn_cost,
            total_cost=total_cost,
        )

    def reset(self) -> None:
        """Reset cost tracking for a new episode."""
        self.total_costs_paid = 0.0
        self.total_slippage_paid = 0.0
        self.num_trades = 0

    def get_stats(self) -> dict:
        """Get cumulative cost statistics."""
        return {
            "total_costs": self.total_costs_paid,
            "total_slippage": self.total_slippage_paid,
            "num_trades": self.num_trades,
            "avg_cost_per_trade": (
                self.total_costs_paid / max(self.num_trades, 1)
            ),
        }
