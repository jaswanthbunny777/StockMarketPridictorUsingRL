"""
Configuration Management for AMRL Framework.

Purpose:
    Provide a type-safe, hierarchical configuration system using Python
    dataclasses backed by YAML files. This ensures every hyperparameter
    is explicitly defined, documented, and reproducible.

Why Dataclasses Over Hydra?
    - Hydra adds significant dependency overhead and complexity
    - Dataclasses provide native Python type checking
    - YAML loading gives us human-readable config files
    - For a research project, we want full transparency over config management
    - Hydra's dynamic composition is overkill for a single-pipeline framework

Design:
    - Each pipeline level has its own config dataclass
    - A master `AMRLConfig` aggregates all sub-configs
    - Configs can be loaded from YAML, overridden programmatically, and
      serialized back to YAML for experiment logging

Dependencies:
    - dataclasses (stdlib)
    - yaml (PyYAML)
    - pathlib (stdlib)

Example Usage:
    >>> config = AMRLConfig.from_yaml("configs/default.yaml")
    >>> config.data.lookback_window
    60
    >>> config.amra.ppo.learning_rate
    3e-4
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional, Tuple, Any, Dict

import yaml


# ──────────────────────────────────────────────
# Sub-Configurations
# ──────────────────────────────────────────────


@dataclass
class GlobalConfig:
    """Global settings that apply to the entire framework."""

    seed: int = 42
    device: str = "auto"
    deterministic: bool = False
    log_level: str = "INFO"
    experiment_name: str = "amrl_default"


@dataclass
class DataConfig:
    """Configuration for data acquisition and preprocessing."""

    tickers: List[str] = field(default_factory=lambda: ["AAPL"])
    start_date: str = "2010-01-01"
    end_date: str = "2024-12-31"
    frequency: str = "1d"
    normalization: str = "zscore"
    fill_method: str = "ffill"
    min_history: int = 200
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    lookback_window: int = 60
    forecast_horizon: int = 5

    def __post_init__(self) -> None:
        """Validate split ratios sum to 1.0."""
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.4f} "
                f"(train={self.train_ratio}, val={self.val_ratio}, test={self.test_ratio})"
            )


@dataclass
class IndicatorDefaults:
    """Default (fixed) technical indicator parameters.

    These are used during Phase 1 training (before AMRA adapts them).
    They also serve as the baseline for comparison.
    """

    sma_window: int = 50
    ema_window: int = 200
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_window: int = 14
    bb_window: int = 20
    bb_std: float = 2.0


@dataclass
class IndicatorRanges:
    """Valid ranges for AMRA's continuous action space.

    Each tuple is (min, max). AMRA's policy network outputs values
    in [0, 1] which are then scaled to these ranges.
    """

    sma_window: Tuple[int, int] = (5, 200)
    ema_window: Tuple[int, int] = (5, 200)
    rsi_period: Tuple[int, int] = (5, 50)
    macd_fast: Tuple[int, int] = (5, 30)
    macd_slow: Tuple[int, int] = (15, 60)
    macd_signal: Tuple[int, int] = (3, 20)
    atr_window: Tuple[int, int] = (5, 50)
    bb_window: Tuple[int, int] = (5, 50)


@dataclass
class IndicatorConfig:
    """Combined indicator configuration."""

    defaults: IndicatorDefaults = field(default_factory=IndicatorDefaults)
    ranges: IndicatorRanges = field(default_factory=IndicatorRanges)


@dataclass
class MarketEncoderConfig:
    """Level 0: Market Encoder architecture configuration."""

    d_model: int = 64
    price_dim: int = 5
    volume_dim: int = 1
    macro_dim: int = 4
    sentiment_dim: int = 0
    dropout: float = 0.1
    activation: str = "gelu"


@dataclass
class PPOConfig:
    """PPO hyperparameters (shared by AMRA and Trading Agent)."""

    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coeff: float = 0.01
    value_coeff: float = 0.5
    max_grad_norm: float = 0.5
    num_epochs: int = 10
    batch_size: int = 64
    rollout_length: int = 256


@dataclass
class AMRARewardConfig:
    """AMRA reward function weights.

    The reward is: α * R_pred + β * R_smooth + γ * R_stable

    Where:
        R_pred   = normalized prediction improvement over baseline
        R_smooth = penalty for large parameter changes between steps
        R_stable = penalty for high variance in recent actions
    """

    prediction_weight: float = 1.0   # α
    smoothness_weight: float = 0.1   # β
    stability_weight: float = 0.05   # γ
    stability_lookback: int = 10


@dataclass
class AMRAConfig:
    """Level 1: AMRA configuration."""

    hidden_dims: List[int] = field(default_factory=lambda: [256, 256, 128])
    activation: str = "gelu"
    action_dim: int = 11
    ppo: PPOConfig = field(default_factory=PPOConfig)
    reward: AMRARewardConfig = field(default_factory=AMRARewardConfig)
    total_episodes: int = 500
    eval_frequency: int = 10


@dataclass
class TFTConfig:
    """Temporal Fusion Transformer architecture configuration."""

    d_model: int = 64
    n_heads: int = 4
    num_encoder_layers: int = 1
    num_decoder_layers: int = 1
    dropout: float = 0.1
    quantiles: List[float] = field(default_factory=lambda: [0.1, 0.5, 0.9])


@dataclass
class LSTMConfig:
    """LSTM fallback model configuration."""

    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.2


@dataclass
class PredictionTrainingConfig:
    """Prediction engine training configuration."""

    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 20
    lr_scheduler: str = "cosine"
    warmup_epochs: int = 5


@dataclass
class PredictionConfig:
    """Level 2: Prediction Engine configuration."""

    model: str = "tft"
    tft: TFTConfig = field(default_factory=TFTConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    training: PredictionTrainingConfig = field(
        default_factory=PredictionTrainingConfig
    )


@dataclass
class TradingRewardConfig:
    """Trading agent reward function weights."""

    pnl_weight: float = 1.0
    sharpe_weight: float = 0.5
    drawdown_weight: float = 0.3
    cost_weight: float = 0.2
    drawdown_threshold: float = 0.1


@dataclass
class TradingConfig:
    """Level 3: Trading Agent configuration."""

    action_dim: int = 3
    hidden_dims: List[int] = field(default_factory=lambda: [256, 256, 128])
    activation: str = "gelu"
    ppo: PPOConfig = field(default_factory=lambda: PPOConfig(rollout_length=512))
    reward: TradingRewardConfig = field(default_factory=TradingRewardConfig)
    total_episodes: int = 1000
    eval_frequency: int = 20


@dataclass
class PortfolioConfig:
    """Portfolio simulator settings."""

    initial_capital: float = 100_000.0
    transaction_cost: float = 0.001
    slippage: float = 0.0005
    max_position_pct: float = 1.0
    allow_short: bool = True


@dataclass
class EvaluationConfig:
    """Evaluation and statistical testing configuration."""

    num_seeds: int = 5
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 1024])
    bootstrap_samples: int = 1000
    significance_level: float = 0.05


# ──────────────────────────────────────────────
# Master Configuration
# ──────────────────────────────────────────────


@dataclass
class AMRLConfig:
    """Master configuration for the entire AMRL framework.

    Aggregates all sub-configurations into a single, serializable object.
    Can be loaded from YAML, modified programmatically, and saved back.
    """

    global_config: GlobalConfig = field(default_factory=GlobalConfig)
    data: DataConfig = field(default_factory=DataConfig)
    indicators: IndicatorConfig = field(default_factory=IndicatorConfig)
    market_encoder: MarketEncoderConfig = field(default_factory=MarketEncoderConfig)
    amra: AMRAConfig = field(default_factory=AMRAConfig)
    prediction: PredictionConfig = field(default_factory=PredictionConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> AMRLConfig:
        """Load configuration from a YAML file.

        The YAML file can be partial — only specified fields override defaults.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            AMRLConfig: Fully populated configuration.

        Raises:
            FileNotFoundError: If the config file does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        if raw is None:
            return cls()

        return cls._from_dict(raw)

    @classmethod
    def _from_dict(cls, d: Dict[str, Any]) -> AMRLConfig:
        """Recursively construct config from a dictionary."""
        config = cls()

        if "global" in d:
            config.global_config = _update_dataclass(GlobalConfig(), d["global"])
        if "data" in d:
            config.data = _update_dataclass(DataConfig(), d["data"])
        if "indicators" in d:
            ind = d["indicators"]
            config.indicators.defaults = _update_dataclass(
                IndicatorDefaults(), ind.get("defaults", {})
            )
            if "ranges" in ind:
                ranges = ind["ranges"]
                config.indicators.ranges = IndicatorRanges(
                    **{k: tuple(v) for k, v in ranges.items()}
                )
        if "market_encoder" in d:
            config.market_encoder = _update_dataclass(
                MarketEncoderConfig(), d["market_encoder"]
            )
        if "amra" in d:
            amra_d = d["amra"]
            config.amra = _update_dataclass(AMRAConfig(), amra_d)
            if "ppo" in amra_d:
                config.amra.ppo = _update_dataclass(PPOConfig(), amra_d["ppo"])
            if "reward" in amra_d:
                config.amra.reward = _update_dataclass(
                    AMRARewardConfig(), amra_d["reward"]
                )
        if "prediction" in d:
            pred_d = d["prediction"]
            config.prediction = _update_dataclass(PredictionConfig(), pred_d)
            if "tft" in pred_d:
                config.prediction.tft = _update_dataclass(TFTConfig(), pred_d["tft"])
            if "lstm" in pred_d:
                config.prediction.lstm = _update_dataclass(
                    LSTMConfig(), pred_d["lstm"]
                )
            if "training" in pred_d:
                config.prediction.training = _update_dataclass(
                    PredictionTrainingConfig(), pred_d["training"]
                )
        if "trading" in d:
            trade_d = d["trading"]
            config.trading = _update_dataclass(TradingConfig(), trade_d)
            if "ppo" in trade_d:
                config.trading.ppo = _update_dataclass(PPOConfig(), trade_d["ppo"])
            if "reward" in trade_d:
                config.trading.reward = _update_dataclass(
                    TradingRewardConfig(), trade_d["reward"]
                )
        if "portfolio" in d:
            config.portfolio = _update_dataclass(PortfolioConfig(), d["portfolio"])
        if "evaluation" in d:
            config.evaluation = _update_dataclass(
                EvaluationConfig(), d["evaluation"]
            )

        return config

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the entire configuration to a dictionary."""
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to a YAML file.

        Args:
            path: Output file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    def copy(self) -> AMRLConfig:
        """Create a deep copy of this configuration."""
        return copy.deepcopy(self)


def _update_dataclass(dc: Any, updates: Dict[str, Any]) -> Any:
    """Update a dataclass instance with values from a dictionary.

    Only updates fields that exist on the dataclass and are not
    themselves nested dataclass configs (those are handled separately).

    Args:
        dc: A dataclass instance to update.
        updates: Dictionary of field_name -> value pairs.

    Returns:
        The updated dataclass instance.
    """
    if not updates:
        return dc
    for key, value in updates.items():
        if hasattr(dc, key) and not isinstance(value, dict):
            setattr(dc, key, value)
    return dc
