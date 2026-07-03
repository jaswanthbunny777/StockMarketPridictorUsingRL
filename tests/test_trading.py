"""
Unit Tests — Trading Environment (Broker, Portfolio, RewardEngine, MarketEnv).

Tests cover:
    - Broker: slippage direction, cost calculation, market impact scaling
    - Portfolio: buy/sell execution, P&L calculation, drawdown tracking,
      position limits, reset
    - TradingRewardEngine: reward signs, Sharpe component, drawdown penalty
    - MarketTradingEnv: reset/step interface, observation shape, episode termination

Design Notes:
    Trading tests are financially sensitive — an incorrect slippage sign
    (e.g., buy at below market price) would corrupt the reward signal.
    These tests explicitly verify the DIRECTION of each cost component.
"""

import os
import tempfile

import numpy as np
import pytest
import torch


# ─── Broker Tests ─────────────────────────────────────────────────────────────

class TestBroker:
    """Tests for the Broker (execution + slippage model)."""

    def _make_broker(self, txn_cost=0.001, slippage=0.001):
        from src.environment.broker import Broker
        return Broker(transaction_cost=txn_cost, base_slippage=slippage)

    def test_buy_slippage_adverse(self):
        """Buy orders must execute at a HIGHER price than mid-price (adverse slippage)."""
        broker = self._make_broker()
        exec_ = broker.execute_order(order_price=100.0, direction=1, shares=100)
        assert exec_.executed_price > 100.0, \
            f"Buy must pay more than mid-price, got {exec_.executed_price}"

    def test_sell_slippage_adverse(self):
        """Sell orders must execute at a LOWER price than mid-price."""
        broker = self._make_broker()
        exec_ = broker.execute_order(order_price=100.0, direction=-1, shares=100)
        assert exec_.executed_price < 100.0, \
            f"Sell must receive less than mid-price, got {exec_.executed_price}"

    def test_transaction_cost_positive(self):
        """Transaction cost must always be positive."""
        broker = self._make_broker(txn_cost=0.001)
        exec_ = broker.execute_order(100.0, direction=1, shares=100)
        assert exec_.transaction_cost > 0, "Transaction cost must be positive"

    def test_zero_shares_no_cost(self):
        """Zero shares must produce zero cost."""
        broker = self._make_broker()
        exec_ = broker.execute_order(100.0, direction=1, shares=0)
        assert exec_.total_cost == 0.0
        assert exec_.executed_price == 100.0

    def test_market_impact_scaling(self):
        """Larger orders relative to volume → more slippage."""
        broker = self._make_broker()
        # Small order
        e_small = broker.execute_order(100.0, 1, shares=10, avg_volume=100_000)
        broker.reset()
        # Large order
        e_large = broker.execute_order(100.0, 1, shares=10_000, avg_volume=100_000)
        assert e_large.executed_price > e_small.executed_price, \
            "Larger order must have more slippage"

    def test_tracking_increments(self):
        """Trade counter must increment with each executed trade."""
        broker = self._make_broker()
        assert broker.num_trades == 0
        broker.execute_order(100.0, 1, shares=10)
        broker.execute_order(100.0, -1, shares=5)
        assert broker.num_trades == 2

    def test_reset_clears_tracking(self):
        """reset() must clear accumulated costs and trade counter."""
        broker = self._make_broker()
        broker.execute_order(100.0, 1, shares=100)
        broker.reset()
        assert broker.num_trades == 0
        assert broker.total_costs_paid == 0.0
        assert broker.total_slippage_paid == 0.0

    def test_cost_proportional_to_trade_size(self):
        """Larger trade → larger transaction cost."""
        broker = self._make_broker()
        e1 = broker.execute_order(100.0, 1, shares=10)
        e2 = broker.execute_order(100.0, 1, shares=1000)
        assert e2.transaction_cost > e1.transaction_cost


# ─── Portfolio Tests ──────────────────────────────────────────────────────────

class TestPortfolio:
    """Tests for the Portfolio simulator."""

    def _make_portfolio(self, capital=100_000.0):
        from src.environment.portfolio import Portfolio
        return Portfolio(initial_capital=capital, transaction_cost=0.001, slippage=0.0005)

    def test_initial_state(self):
        """Fresh portfolio must be fully in cash with no position."""
        pf = self._make_portfolio(100_000)
        assert pf.cash == 100_000.0
        assert pf.shares == 0.0
        assert pf.position_pct == 0.0

    def test_buy_reduces_cash(self):
        """Buying must reduce cash."""
        pf = self._make_portfolio()
        pf.update_price(150.0)
        cash_before = pf.cash
        pf.execute_trade(direction=1, fraction=0.5, price=150.0)
        assert pf.cash < cash_before, "Buying must reduce cash"

    def test_buy_increases_shares(self):
        """Buying must increase share count."""
        pf = self._make_portfolio()
        pf.update_price(150.0)
        pf.execute_trade(direction=1, fraction=0.5, price=150.0)
        assert pf.shares > 0, "Buying must give positive shares"

    def test_sell_increases_cash(self):
        """Selling shares must increase cash."""
        pf = self._make_portfolio()
        pf.update_price(150.0)
        pf.execute_trade(direction=1, fraction=0.8, price=150.0)
        cash_after_buy = pf.cash
        pf.execute_trade(direction=-1, fraction=1.0, price=150.0)
        assert pf.cash > cash_after_buy, "Selling must increase cash"

    def test_portfolio_value_conservation(self):
        """Portfolio value ≈ initial capital immediately after buy (before price moves)."""
        pf = self._make_portfolio(100_000)
        pf.update_price(100.0)
        pf.execute_trade(direction=1, fraction=0.9, price=100.0)
        # Value should be close to initial (minus transaction costs)
        value = pf.portfolio_value
        assert 95_000 < value < 100_000, f"Portfolio value should be close to initial: {value}"

    def test_unrealized_pnl_positive_on_gain(self):
        """Unrealized PnL must be positive when price rises above entry."""
        pf = self._make_portfolio()
        pf.update_price(100.0)
        pf.execute_trade(direction=1, fraction=0.5, price=100.0)
        pf.update_price(110.0)  # Price rises
        assert pf.unrealized_pnl > 0, "Unrealized PnL must be positive after price rise"

    def test_max_drawdown_tracking(self):
        """Max drawdown must be non-negative and increase with losses."""
        pf = self._make_portfolio(100_000)
        pf.update_price(100.0)
        pf.execute_trade(1, 1.0, 100.0)
        pf.update_price(110.0)  # Peak
        pf.update_price(90.0)   # Drawdown
        assert pf.max_drawdown > 0, "Must track positive drawdown"

    def test_total_return_calculation(self):
        """total_return must equal (value - initial) / initial."""
        pf = self._make_portfolio(100_000)
        pf.update_price(100.0)
        pf.execute_trade(1, 1.0, 100.0)
        pf.update_price(200.0)  # Double price
        tr = pf.total_return
        expected_approx = (pf.portfolio_value - 100_000) / 100_000
        assert abs(tr - expected_approx) < 0.01

    def test_close_position(self):
        """close_position() must bring shares to 0."""
        pf = self._make_portfolio()
        pf.update_price(100.0)
        pf.execute_trade(1, 0.5, 100.0)
        assert pf.shares > 0
        pf.close_position(100.0)
        assert abs(pf.shares) < 1e-6, f"Shares after close: {pf.shares}"

    def test_reset(self):
        """reset() must restore initial state."""
        pf = self._make_portfolio(100_000)
        pf.update_price(150.0)
        pf.execute_trade(1, 0.5, 150.0)
        pf.reset()
        assert pf.cash == 100_000.0
        assert pf.shares == 0.0
        assert pf.max_drawdown == 0.0
        assert len(pf.trade_log) == 0

    def test_get_state_keys(self):
        """get_state() must contain all required keys."""
        pf = self._make_portfolio()
        state = pf.get_state()
        for key in ["cash", "shares", "portfolio_value", "position_pct",
                    "unrealized_pnl", "total_return", "max_drawdown", "num_trades"]:
            assert key in state, f"Missing key: {key}"

    def test_no_trade_on_hold(self):
        """direction=0 must not change position."""
        pf = self._make_portfolio()
        pf.update_price(100.0)
        result = pf.execute_trade(direction=0, fraction=0.5, price=100.0)
        assert result is None, "Hold must return None"
        assert pf.shares == 0.0


# ─── TradingRewardEngine Tests ────────────────────────────────────────────────

class TestTradingRewardEngine:
    """Tests for the multi-objective trading reward."""

    def _make_engine(self, **kwargs):
        from src.environment.reward_engine import TradingRewardEngine
        return TradingRewardEngine(**kwargs)

    def test_reward_keys(self):
        """All reward components must be returned."""
        engine = self._make_engine()
        r = engine.compute(portfolio_value=105000, prev_portfolio_value=100000)
        for key in ["total", "pnl", "sharpe", "drawdown_penalty", "cost_penalty"]:
            assert key in r

    def test_positive_pnl_component(self):
        """When portfolio grows, pnl component must be positive."""
        engine = self._make_engine()
        r = engine.compute(portfolio_value=110000, prev_portfolio_value=100000)
        assert r["pnl"] > 0, f"Positive return must have positive pnl: {r['pnl']}"

    def test_negative_pnl_component(self):
        """When portfolio shrinks, pnl component must be negative."""
        engine = self._make_engine()
        r = engine.compute(portfolio_value=90000, prev_portfolio_value=100000)
        assert r["pnl"] < 0

    def test_drawdown_penalty_above_threshold(self):
        """Drawdown above threshold must produce negative penalty."""
        engine = self._make_engine(drawdown_threshold=0.10, drawdown_weight=1.0,
                                    pnl_weight=0.0, sharpe_weight=0.0, cost_weight=0.0)
        r = engine.compute(100000, 100000, transaction_cost=0, max_drawdown=0.20)
        assert r["drawdown_penalty"] < 0, "Drawdown above threshold must be penalized"

    def test_drawdown_no_penalty_below_threshold(self):
        """Drawdown below threshold must produce zero penalty."""
        engine = self._make_engine(drawdown_threshold=0.10)
        r = engine.compute(100000, 100000, transaction_cost=0, max_drawdown=0.05)
        assert r["drawdown_penalty"] == 0.0

    def test_cost_penalty_negative(self):
        """Transaction cost must produce negative penalty."""
        engine = self._make_engine(cost_weight=1.0, pnl_weight=0.0,
                                    sharpe_weight=0.0, drawdown_weight=0.0)
        r = engine.compute(100000, 100000, transaction_cost=100)
        assert r["cost_penalty"] < 0

    def test_reset_clears_history(self):
        """reset() must clear returns history for fresh Sharpe calculation."""
        engine = self._make_engine()
        for _ in range(30):
            engine.compute(100000, 100000)
        engine.reset()
        assert len(engine.returns_history) == 0
