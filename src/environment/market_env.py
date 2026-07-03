"""
Market Trading Environment — Gymnasium-Compatible RL Environment.

Purpose:
    Provide a standard Gymnasium environment that wraps the portfolio simulator
    and market data, allowing the Trading Agent to interact with the market.

    This is the environment for Level 3 (Trading Agent). It provides:
    1. Observation: Market state + portfolio state + TFT predictions
    2. Action: Trading decision (buy/sell/hold + position size)
    3. Reward: Risk-adjusted return (from TradingRewardEngine)
    4. Step: Advance one bar in the market data

Environment Design:
    ┌──────────────────────────────────────────────────────────┐
    │ State Space (observation_space):                          │
    │  [market_embedding (d_model)] — from MarketEncoder       │
    │  [indicator_features (10)] — from AdaptiveIndicatorGen   │
    │  [tft_prediction (horizon)] — from frozen TFT            │
    │  [portfolio_state (8)] — cash, shares, value, pct, ...   │
    │  [time_context (2)] — day_of_week, month (normalized)    │
    │  Total: d_model + 10 + horizon + 8 + 2                   │
    └──────────────────────────────────────────────────────────┘

    ┌──────────────────────────────────────────────────────────┐
    │ Action Space (action_space):                              │
    │  [direction (1)] — sigmoid: >0.5 = buy, <0.5 = sell/hold │
    │  [size (1)] — sigmoid: fraction of portfolio to trade    │
    │  Total: 2-dimensional continuous                         │
    └──────────────────────────────────────────────────────────┘

Why Gymnasium?
    - Standard interface for RL libraries (Stable-Baselines3, CleanRL)
    - Easy to swap environments and algorithms for ablation studies
    - Built-in episode management (reset/step/done)
    - Compatible with vectorized environments for faster training

References:
    - Gymnasium: https://gymnasium.farama.org/
    - Adapted from FinRL (https://github.com/AI4Finance-Foundation/FinRL)
      but rebuilt from scratch for full control.

Dependencies:
    - gymnasium
    - numpy
    - torch
    - src.environment.portfolio
    - src.environment.reward_engine
    - src.models.market_encoder
    - src.models.prediction.tft

Example Usage:
    >>> env = MarketTradingEnv(data, tft, encoder, amra_config_fn)
    >>> obs, info = env.reset()
    >>> obs, reward, done, truncated, info = env.step(action)
"""

import logging
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch

from src.environment.portfolio import Portfolio
from src.environment.reward_engine import TradingRewardEngine
from src.indicators.generator import AdaptiveIndicatorGenerator

logger = logging.getLogger(__name__)


class MarketTradingEnv:
    """Gymnasium-style trading environment.

    Wraps the market data, portfolio simulator, and model predictions into
    a standard step/reset interface. The TFT and MarketEncoder are frozen
    and used purely for observation generation.

    Unlike a full Gymnasium env, we skip the gym.Env base class to avoid
    the dependency, but maintain the same interface (reset, step, close).
    If Gymnasium is available, this can easily subclass gym.Env.
    """

    def __init__(
        self,
        ohlcv_data: Dict[str, np.ndarray],
        market_encoder: torch.nn.Module,
        tft: torch.nn.Module,
        amra_config_fn: Optional[Callable] = None,
        initial_capital: float = 100_000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        lookback_window: int = 60,
        forecast_horizon: int = 5,
        d_model: int = 64,
        device: str = "cpu",
        episode_length: Optional[int] = None,
        min_episode_start: int = 60,
        full_feature_data: Optional[np.ndarray] = None,
        max_position_pct: float = 0.3,
        allow_short: bool = False,
    ) -> None:
        """Initialize the trading environment.

        Args:
            ohlcv_data: Dictionary with arrays: 'open', 'high', 'low',
                        'close', 'volume' of shape (T,).
            market_encoder: Frozen Level 0 encoder for state embedding.
            tft: Frozen Level 2 TFT for price predictions.
            amra_config_fn: Callable that returns current FeatureConfig from AMRA.
                            If None, uses default fixed indicators.
            initial_capital: Starting portfolio value.
            transaction_cost: Per-trade cost rate.
            slippage: Base slippage rate.
            lookback_window: Historical bars used for TFT input.
            forecast_horizon: Number of future bars predicted by TFT.
            d_model: Market encoder output dimension.
            device: "cpu" or "cuda".
            episode_length: Number of steps per episode.
                            If None, uses entire dataset length.
            min_episode_start: Minimum starting bar index (for indicator warmup).
        """
        self.ohlcv = ohlcv_data
        self.T = len(ohlcv_data["close"])
        self.encoder = market_encoder.eval()
        self.tft = tft.eval()
        self.amra_config_fn = amra_config_fn
        self.lookback_window = lookback_window
        self.forecast_horizon = forecast_horizon
        self.d_model = d_model
        self.device = device
        self.episode_length = episode_length
        self.min_episode_start = max(min_episode_start, lookback_window)

        # Full normalized feature array for TFT (18 cols = OHLCV+derived+indicators).
        # When provided, TFT receives the same 18-feature format it was trained on.
        # When None, falls back to 10-indicator array (ablation / legacy use only).
        self._full_feature_data = full_feature_data  # shape (T, 18) or None

        # Components
        self.portfolio = Portfolio(
            initial_capital=initial_capital,
            transaction_cost=transaction_cost,
            slippage=slippage,
            max_position_pct=max_position_pct,
            allow_short=allow_short,
        )
        self.reward_engine = TradingRewardEngine()
        self.indicator_gen = AdaptiveIndicatorGenerator()

        # Pre-compute indicators for the full dataset
        self._precompute_indicators()

        # Observation and action spaces
        portfolio_state_dim = 8
        time_context_dim = 2
        indicator_dim = 10  # Fixed: 10 indicators

        self.obs_dim = d_model + indicator_dim + forecast_horizon + portfolio_state_dim + time_context_dim
        self.action_dim = 2  # [direction, size]

        # Current state
        self._current_step = self.min_episode_start
        self._episode_start = self.min_episode_start
        self._episode_steps = 0

        logger.info(
            f"MarketTradingEnv initialized: T={self.T}, "
            f"obs_dim={self.obs_dim}, action_dim={self.action_dim}"
        )

    def _precompute_indicators(self) -> None:
        """Pre-compute indicators for the full dataset.

        Pre-computing avoids recomputing indicators at each step,
        which would be very slow in the inner training loop.
        Indicators are recomputed when AMRA changes the configuration.
        """
        self._indicators, self._indicator_names = self.indicator_gen.compute_default(
            self.ohlcv
        )
        self._amra_config_hash = "default"

    def _maybe_recompute_indicators(self) -> None:
        """Recompute indicators if AMRA has changed the configuration."""
        if self.amra_config_fn is None:
            return

        config = self.amra_config_fn()
        config_hash = str(config.to_vector())

        if config_hash != self._amra_config_hash:
            self._indicators, _ = self.indicator_gen.compute_default(
                self.ohlcv, config=config
            )
            self._amra_config_hash = config_hash

    @property
    def observation_space_shape(self) -> Tuple[int]:
        """Shape of the observation space."""
        return (self.obs_dim,)

    @property
    def action_space_shape(self) -> Tuple[int]:
        """Shape of the action space."""
        return (self.action_dim,)

    def reset(
        self,
        seed: Optional[int] = None,
        start_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """Reset the environment for a new episode.

        Args:
            seed: Random seed for episode start selection.
            start_idx: If provided, start at this bar index.
                      Otherwise, pick randomly from valid range.

        Returns:
            Tuple of (observation, info_dict).
        """
        if seed is not None:
            np.random.seed(seed)

        # Select episode start
        if start_idx is not None:
            self._episode_start = max(start_idx, self.min_episode_start)
        else:
            max_start = self.T - (self.episode_length or 252) - self.forecast_horizon
            max_start = max(max_start, self.min_episode_start + 1)
            self._episode_start = np.random.randint(self.min_episode_start, max_start)

        self._current_step = self._episode_start
        self._episode_steps = 0

        # Reset components
        self.portfolio.reset()
        self.reward_engine.reset()

        # Initial price update
        self.portfolio.update_price(self.ohlcv["close"][self._current_step])

        obs = self._get_observation()
        info = {
            "step": self._current_step,
            "price": self.ohlcv["close"][self._current_step],
        }
        return obs, info

    def step(
        self,
        action: np.ndarray,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step in the environment.

        Args:
            action: Array of shape (2,):
                    action[0] in [0,1] — direction (>0.5 = buy, <0.5 = sell)
                    action[1] in [0,1] — position size fraction

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        action = np.clip(action, 0.0, 1.0)
        current_price = self.ohlcv["close"][self._current_step]
        avg_volume = self.ohlcv["volume"][self._current_step]

        prev_value = self.portfolio.portfolio_value
        self.portfolio.update_price(current_price)

        # Decode action
        direction_raw = action[0]
        size = action[1]

        if direction_raw > 0.6:
            direction = 1    # Buy
        elif direction_raw < 0.4:
            direction = -1   # Sell
        else:
            direction = 0    # Hold

        # Execute trade
        trade_cost = 0.0
        if direction != 0:
            execution = self.portfolio.execute_trade(
                direction=direction,
                fraction=float(size),
                price=current_price,
                avg_volume=float(avg_volume),
            )
            if execution is not None:
                trade_cost = execution.total_cost

        # Compute reward
        reward_info = self.reward_engine.compute(
            portfolio_value=self.portfolio.portfolio_value,
            prev_portfolio_value=prev_value,
            transaction_cost=trade_cost,
            max_drawdown=self.portfolio.max_drawdown,
        )
        reward = reward_info["total"]

        # Advance step
        self._current_step += 1
        self._episode_steps += 1

        # Check episode termination
        max_steps = self.episode_length or (self.T - self._episode_start - self.forecast_horizon)
        terminated = self._current_step >= self.T - self.forecast_horizon
        truncated = (self._episode_steps >= max_steps) if self.episode_length else False

        # Ruin condition: portfolio lost more than 50%
        # NOTE: We do NOT terminate early — this ensures full-length 252-step rollouts
        # for stable PPO updates. The large penalty still teaches the agent ruin is bad.
        if self.portfolio.total_return < -0.5:
            reward += -1.0  # Reduced from -10 to avoid gradient explosion


        # Get next observation
        obs = self._get_observation()

        info = {
            "step": self._current_step,
            "price": current_price,
            "portfolio_value": self.portfolio.portfolio_value,
            "total_return": self.portfolio.total_return,
            "max_drawdown": self.portfolio.max_drawdown,
            "direction": direction,
            "trade_cost": trade_cost,
            **reward_info,
        }

        return obs, float(reward), terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        """Build the observation vector for the current step.

        Components:
        1. Market embedding from encoder (d_model dims)
        2. Technical indicators at current step (10 dims)
        3. TFT predictions for next `forecast_horizon` steps (horizon dims)
        4. Portfolio state (8 dims)
        5. Time context (2 dims: day_of_week, month)

        Returns:
            Observation array of shape (obs_dim,).
        """
        t = self._current_step

        # ── 1. Indicator features at current step ──
        indicator_features = self._indicators[t]  # (10,)
        if np.isnan(indicator_features).any():
            indicator_features = np.nan_to_num(indicator_features, nan=0.0)

        # ── 2. Market encoding ──
        # Use OHLCV at current step for market embedding
        price_feat = np.array([
            self.ohlcv["open"][t], self.ohlcv["high"][t],
            self.ohlcv["low"][t], self.ohlcv["close"][t],
            np.log1p(self.ohlcv["volume"][t]),
        ], dtype=np.float32)

        with torch.no_grad():
            price_tensor = torch.FloatTensor(price_feat).unsqueeze(0).to(self.device)
            volume_tensor = torch.FloatTensor([np.log1p(self.ohlcv["volume"][t])]).unsqueeze(0).to(self.device)
            embedding = self.encoder(price_tensor, volume_tensor)
            market_emb = embedding.cpu().numpy().squeeze(0)  # (d_model,)

        # ── 3. TFT predictions ──
        # Use full_feature_data (18 cols) when provided — matches Phase 1 training format.
        # Falls back to 10-indicator array only when full_feature_data is not supplied.
        start = max(0, t - self.lookback_window)
        if self._full_feature_data is not None:
            lookback_data = self._full_feature_data[start:t]  # (lookback, 18) ✓
        else:
            lookback_data = self._indicators[start:t]         # (lookback, 10) — fallback

        if len(lookback_data) < self.lookback_window:
            pad_len = self.lookback_window - len(lookback_data)
            lookback_data = np.vstack([
                np.zeros((pad_len, lookback_data.shape[1]), dtype=np.float32),
                lookback_data,
            ])

        lookback_data = np.nan_to_num(lookback_data.astype(np.float32), nan=0.0)

        with torch.no_grad():
            lookback_tensor = torch.FloatTensor(lookback_data).unsqueeze(0).to(self.device)
            tft_out = self.tft(lookback_tensor)
            point_preds = self.tft.predict_point(lookback_tensor)
            # Use median predictions, shape (1, horizon, 1) → (horizon,)
            predictions = point_preds.cpu().numpy().squeeze()
            if predictions.ndim == 0:
                predictions = np.array([float(predictions)])
            predictions = predictions[:self.forecast_horizon]
            if len(predictions) < self.forecast_horizon:
                predictions = np.pad(predictions, (0, self.forecast_horizon - len(predictions)))

        # ── 4. Portfolio state ──
        ps = self.portfolio.get_state()
        portfolio_obs = np.array([
            ps["cash"] / 1e5,             # Normalize by initial capital
            ps["shares"] / 1e3,           # Normalize
            ps["portfolio_value"] / 1e5,  # Normalize
            ps["position_pct"],           # Already [0,1]
            ps["unrealized_pnl"] / 1e4,   # Normalize
            ps["total_return"],           # Return (signed)
            ps["max_drawdown"],           # [0,1]
            ps["num_trades"] / 100.0,     # Normalize trade count
        ], dtype=np.float32)

        # ── 5. Time context ──
        # Day of week (0=Mon, 4=Fri) and month, both normalized to [0,1]
        # We approximate using step index since we don't always have dates
        day_of_week = (t % 5) / 4.0
        month = ((t // 20) % 12) / 11.0
        time_obs = np.array([day_of_week, month], dtype=np.float32)

        # ── Concatenate all components ──
        obs = np.concatenate([
            market_emb.astype(np.float32),
            indicator_features.astype(np.float32),
            predictions.astype(np.float32),
            portfolio_obs,
            time_obs,
        ])

        return obs

    def close(self) -> None:
        """Clean up environment resources."""
        pass

    def render(self) -> None:
        """Print current portfolio state."""
        ps = self.portfolio.get_state()
        print(
            f"Step {self._current_step} | "
            f"Price: {self.ohlcv['close'][self._current_step]:.2f} | "
            f"Value: ${ps['portfolio_value']:,.0f} | "
            f"Return: {ps['total_return']:+.2%} | "
            f"DrawDown: {ps['max_drawdown']:.2%}"
        )
