"""
Phase 3: Train the Trading Agent (Level 3).

Purpose:
    Train the Trading Agent using the complete AMRL representation —
    market embeddings from the frozen encoder, predictions from the
    frozen TFT with AMRA-adapted indicators.

    This is the final phase. After this, the system can trade.

Training Protocol:
    1. Load frozen TFT (Phase 1) and frozen AMRA (Phase 2)
    2. Initialize MarketTradingEnv with AMRA's config function
    3. Train TradingAgent with PPO on multi-objective reward
    4. Evaluate periodically on validation period
    5. Save best checkpoint
    6. Final evaluation on held-out test set

Key Principle:
    The Trading Agent should benefit from AMRA's adaptive indicators.
    We verify this in the paper by comparing:
    - Trading Agent WITHOUT AMRA (fixed indicators)
    - Trading Agent WITH AMRA (adaptive indicators)

Dependencies:
    - src.training.phase1_prediction (prepare_data)
    - src.training.phase2_amra (load_frozen_tft)
    - src.models.trading.agent
    - src.environment.market_env
    - src.evaluation.backtester

Usage:
    python -m src.training.phase3_trading --config configs/default.yaml
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.data.downloader import MarketDataDownloader
from src.environment.market_env import MarketTradingEnv
from src.indicators.generator import AdaptiveIndicatorGenerator, FeatureConfig
from src.models.amra.agent import AMRAAgent
from src.models.market_encoder import MarketEncoder
from src.models.trading.agent import TradingAgent
from src.training.phase2_amra import load_frozen_tft
from src.evaluation.backtester import Backtester
from src.evaluation.prediction_metrics import TradingMetrics
from src.utils.config import AMRLConfig
from src.utils.reproducibility import set_global_seed, get_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def train_trading_agent(
    config: AMRLConfig,
    tft_checkpoint: str = "checkpoints/tft_best.pt",
    amra_checkpoint: Optional[str] = "checkpoints/amra_best.pt",
    checkpoint_dir: str = "checkpoints",
    num_episodes: int = 1000,
    episode_length: int = 252,
    rollout_length: int = 128,
) -> TradingAgent:
    """Full Phase 3 training pipeline.

    Args:
        config: Framework configuration.
        tft_checkpoint: Frozen TFT from Phase 1.
        amra_checkpoint: Frozen AMRA from Phase 2 (None = use fixed indicators).
        checkpoint_dir: Directory for checkpoints.
        num_episodes: Training episodes.
        episode_length: Steps per episode.
        rollout_length: Steps before each PPO update.

    Returns:
        Trained TradingAgent.
    """
    set_global_seed(config.global_config.seed)
    device = get_device()
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Phase 3: Training Trading Agent")
    use_amra = amra_checkpoint is not None and Path(amra_checkpoint).exists()
    logger.info(f"AMRA Enabled: {use_amra}")
    logger.info("=" * 60)

    # ── Load data ──
    downloader = MarketDataDownloader(cache_dir="data/raw")
    raw_data = downloader.download(
        tickers=config.data.tickers,
        start_date=config.data.start_date,
        end_date=config.data.end_date,
    )
    ticker = config.data.tickers[0]
    df = raw_data[ticker]

    ohlcv = {
        "open": df["Open"].values,
        "high": df["High"].values,
        "low": df["Low"].values,
        "close": df["Close"].values,
        "volume": df["Volume"].values,
    }
    T = len(ohlcv["close"])
    train_end = int(T * config.data.train_ratio)
    val_end = int(T * (config.data.train_ratio + config.data.val_ratio))

    # ── Load frozen TFT ──
    tft = load_frozen_tft(tft_checkpoint, config, device)

    # ── Initialize Market Encoder ──
    encoder = MarketEncoder(
        d_model=config.market_encoder.d_model,
        price_dim=config.market_encoder.price_dim,
        volume_dim=config.market_encoder.volume_dim,
        macro_dim=0,
        sentiment_dim=0,
    ).to(device)

    # ── Load frozen AMRA (if available) ──
    amra_config_fn = None
    if use_amra:
        amra = AMRAAgent(state_dim=config.market_encoder.d_model)
        amra.load(amra_checkpoint)

        # Freeze AMRA's policy
        for param in amra.policy.parameters():
            param.requires_grad = False

        # Create a config function that AMRA uses to configure indicators
        # For the environment, we use AMRA's default/trained action
        default_action = amra.action_space.get_default_action()

        def amra_config_fn():
            return FeatureConfig.from_vector(default_action)

        logger.info("Loaded frozen AMRA agent")
    else:
        logger.info("No AMRA checkpoint — using fixed indicators")

    # ── Build full normalized feature array (matches Phase 1 format) ──
    # Phase 1: OHLCV(5) + derived(3) + indicators(10) = 18 cols, normalized.
    # Phase 3 must feed the same 18-col sequences to the frozen TFT.
    import pandas as pd
    from src.data.preprocessor import DataPreprocessor
    from src.indicators.generator import FeatureConfig

    ohlcv_df = pd.DataFrame({
        "Open":   ohlcv["open"],
        "High":   ohlcv["high"],
        "Low":    ohlcv["low"],
        "Close":  ohlcv["close"],
        "Volume": ohlcv["volume"],
    })
    _ind_gen_base = AdaptiveIndicatorGenerator()
    _def_cfg = FeatureConfig()
    _base_inds, _ind_names = _ind_gen_base.compute_default(ohlcv, _def_cfg)
    for i, name in enumerate(_ind_names):
        ohlcv_df[name] = _base_inds[:, i]

    _prep = DataPreprocessor(
        normalization=config.data.normalization,
        fill_method=config.data.fill_method,
        train_ratio=config.data.train_ratio,
        val_ratio=config.data.val_ratio,
        test_ratio=config.data.test_ratio,
    )
    _splits = _prep.preprocess(ohlcv_df)
    # Reconstruct full array aligned with the full T-length ohlcv arrays:
    # train / val / test split arrays concatenated back in order
    full_feature_arr = np.concatenate([
        _splits["train"].values,
        _splits["val"].values,
        _splits["test"].values,
    ], axis=0).astype(np.float32)   # shape (T, 18)
    logger.info(f"Phase 3 full feature array: {full_feature_arr.shape}")

    # Slice into train / val / test regions
    full_train_feat = full_feature_arr[:train_end]
    full_val_feat   = full_feature_arr[train_end:val_end]
    full_test_feat  = full_feature_arr[val_end:]

    # ── Create training environment ──
    train_env = MarketTradingEnv(
        ohlcv_data=ohlcv,
        market_encoder=encoder,
        tft=tft,
        amra_config_fn=amra_config_fn,
        initial_capital=config.portfolio.initial_capital,
        transaction_cost=config.portfolio.transaction_cost,
        slippage=config.portfolio.slippage,
        max_position_pct=config.portfolio.max_position_pct,
        allow_short=config.portfolio.allow_short,
        lookback_window=config.data.lookback_window,
        forecast_horizon=config.data.forecast_horizon,
        d_model=config.market_encoder.d_model,
        device=device,
        episode_length=episode_length,
        full_feature_data=full_feature_arr,
    )

    # ── Create validation environment ──
    val_ohlcv = {k: v[train_end:val_end] for k, v in ohlcv.items()}
    val_env = MarketTradingEnv(
        ohlcv_data=val_ohlcv,
        market_encoder=encoder,
        tft=tft,
        amra_config_fn=amra_config_fn,
        initial_capital=config.portfolio.initial_capital,
        transaction_cost=config.portfolio.transaction_cost,
        slippage=config.portfolio.slippage,
        max_position_pct=config.portfolio.max_position_pct,
        allow_short=config.portfolio.allow_short,
        lookback_window=config.data.lookback_window,
        forecast_horizon=config.data.forecast_horizon,
        d_model=config.market_encoder.d_model,
        device=device,
        episode_length=None,
        full_feature_data=full_val_feat,
    )

    # ── Initialize Trading Agent ──
    obs_dim = train_env.obs_dim
    trading_agent = TradingAgent(
        obs_dim=obs_dim,
        hidden_dims=[256, 256, 128],
        learning_rate=config.trading.ppo.learning_rate,
        gamma=config.trading.ppo.gamma,
        gae_lambda=config.trading.ppo.gae_lambda,
        clip_epsilon=config.trading.ppo.clip_epsilon,
        entropy_coeff=config.trading.ppo.entropy_coeff,
        batch_size=config.trading.ppo.batch_size,
        device=device,
    )

    logger.info(f"TradingAgent obs_dim={obs_dim}")

    # ── Training loop ──
    best_val_sharpe = float("-inf")
    backtester = Backtester(
        initial_capital=config.portfolio.initial_capital,
        transaction_cost=config.portfolio.transaction_cost,
        slippage=config.portfolio.slippage,
    )
    # Minimum steps before PPO update (avoids degenerate tiny-batch updates)
    min_update_steps = max(config.trading.ppo.batch_size * 2, 128)
    accumulated_steps = 0

    for episode in range(1, num_episodes + 1):
        obs, _ = train_env.reset()
        done = truncated = False
        episode_reward = 0.0
        steps = 0

        while not done and not truncated:
            action, log_prob, value = trading_agent.act(obs)
            next_obs, reward, done, truncated, info = train_env.step(action)

            # Clip reward to prevent extreme gradient signals
            reward = float(np.clip(reward, -5.0, 5.0))

            trading_agent.store_transition(obs, action, log_prob, reward, value, done or truncated)
            episode_reward += reward
            steps += 1
            accumulated_steps += 1
            obs = next_obs

            # PPO update only when we have enough steps in the buffer
            if accumulated_steps >= rollout_length and len(trading_agent._states) >= min_update_steps:
                trading_agent.update()
                accumulated_steps = 0

        # End-of-episode update only if buffer is large enough
        if len(trading_agent._states) >= min_update_steps:
            trading_agent.update()
            accumulated_steps = 0
        # If too few steps, keep accumulating into next episode

        # ── Periodic logging ──
        if episode % 10 == 0:
            total_ret = info.get("total_return", 0)
            max_dd = info.get("max_drawdown", 0)
            logger.info(
                f"Episode {episode:4d}/{num_episodes} | "
                f"Steps: {steps} | "
                f"Reward: {episode_reward/max(steps,1):+.4f} | "
                f"Return: {total_ret:+.2%} | "
                f"MaxDD: {max_dd:.2%}"
            )

        # ── Validation ──
        if episode % config.trading.eval_frequency == 0:
            def act_fn(o):
                a, _, _ = trading_agent.act(o, deterministic=True)
                return a

            val_result = backtester.run_agent(act_fn, val_env, strategy_name="AMRL")
            val_sharpe = val_result.trading_metrics["sharpe_ratio"]

            logger.info(
                f"  [Validation] Sharpe={val_sharpe:.3f} | "
                f"Return={val_result.trading_metrics['total_return']:+.2%} | "
                f"MaxDD={val_result.trading_metrics['max_drawdown']:.2%}"
            )

            if val_sharpe > best_val_sharpe:
                best_val_sharpe = val_sharpe
                trading_agent.save(str(Path(checkpoint_dir) / "trading_best.pt"))
                logger.info(f"  ** New best: Sharpe={best_val_sharpe:.3f} — saved")

    # ── Test set evaluation ──
    logger.info("\n" + "=" * 60)
    logger.info("Final evaluation on TEST set")
    logger.info("=" * 60)

    test_ohlcv = {k: v[val_end:] for k, v in ohlcv.items()}
    test_env = MarketTradingEnv(
        ohlcv_data=test_ohlcv,
        market_encoder=encoder,
        tft=tft,
        amra_config_fn=amra_config_fn,
        initial_capital=config.portfolio.initial_capital,
        transaction_cost=config.portfolio.transaction_cost,
        slippage=config.portfolio.slippage,
        lookback_window=config.data.lookback_window,
        forecast_horizon=config.data.forecast_horizon,
        d_model=config.market_encoder.d_model,
        device=device,
        full_feature_data=full_test_feat,
    )

    # Load best checkpoint for test evaluation
    if Path(checkpoint_dir, "trading_best.pt").exists():
        trading_agent.load(str(Path(checkpoint_dir) / "trading_best.pt"))

    def test_act_fn(o):
        a, _, _ = trading_agent.act(o, deterministic=True)
        return a

    amrl_result = backtester.run_agent(test_act_fn, test_env, strategy_name="AMRL")
    bnh_result = backtester.run_buy_and_hold(ohlcv["close"], start_idx=val_end)

    print("\n" + backtester.compare([amrl_result, bnh_result]))

    return trading_agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 3: Train Trading Agent")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--tft-checkpoint", type=str, default="checkpoints/tft_best.pt")
    parser.add_argument("--amra-checkpoint", type=str, default="checkpoints/amra_best.pt")
    parser.add_argument("--num-episodes", type=int, default=1000)
    args = parser.parse_args()

    config = AMRLConfig.from_yaml(args.config)
    train_trading_agent(
        config,
        tft_checkpoint=args.tft_checkpoint,
        amra_checkpoint=args.amra_checkpoint,
        num_episodes=args.num_episodes,
    )
