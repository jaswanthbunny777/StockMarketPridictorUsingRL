"""
Phase 2: Train AMRA (Adaptive Market Representation Agent).

Purpose:
    Train the AMRA agent to learn optimal indicator configurations using
    a FROZEN TFT as the evaluation oracle. This is the core novelty phase.

Training Protocol:
    1. Load the frozen TFT from Phase 1 checkpoint
    2. For each training episode:
       a. Sample a segment of market data
       b. For each time step in the segment:
          - Compute market state embedding (Level 0 encoder)
          - AMRA selects indicator configuration
          - Compute indicators with adaptive parameters
          - Also compute indicators with FIXED (baseline) parameters
          - Feed both to the frozen TFT → get adaptive_error and baseline_error
          - Compute AMRA reward: R = -adaptive_error/baseline_error + smoothness + stability
          - Store transition in rollout buffer
       c. PPO update after episode
    3. Save AMRA checkpoint when validation reward improves

Key Research Decision — What Is the Baseline?
    The baseline is TFT predictions with FIXED indicators (SMA=50, EMA=200, etc.)
    If AMRA's adaptive config produces BETTER predictions than fixed indicators,
    it gets a POSITIVE reward signal. If it's worse, it gets a NEGATIVE signal.

    This makes AMRA's reward RELATIVE — it only needs to beat the fixed baseline,
    not achieve perfect prediction (which is impossible).

Dependencies:
    - src.training.phase1_prediction (for data prep)
    - src.models.amra.agent
    - src.models.market_encoder
    - src.models.prediction.tft
    - src.utils.config, reproducibility

Usage:
    python -m src.training.phase2_amra --config configs/default.yaml
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from src.data.downloader import MarketDataDownloader
from src.data.preprocessor import DataPreprocessor
from src.indicators.generator import AdaptiveIndicatorGenerator, FeatureConfig
from src.models.amra.agent import AMRAAgent
from src.models.market_encoder import MarketEncoder
from src.models.prediction.tft import TemporalFusionTransformer, QuantileLoss
from src.evaluation.prediction_metrics import PredictionMetrics
from src.utils.config import AMRLConfig
from src.utils.reproducibility import set_global_seed, get_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_frozen_tft(
    checkpoint_path: str,
    config: AMRLConfig,
    device: torch.device,
) -> TemporalFusionTransformer:
    """Load the Phase 1 TFT checkpoint and freeze its weights.

    Args:
        checkpoint_path: Path to Phase 1 TFT checkpoint.
        config: Framework configuration.
        device: Compute device.

    Returns:
        Frozen TFT model (all parameters require_grad=False).
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Read num_features from checkpoint (saved by Phase 1).
    # This is CRITICAL: Phase 1 uses DataPreprocessor which adds derived
    # features (Returns, Log_Returns, Log_Volume), making num_features=18,
    # not just 5 OHLCV + 10 indicators = 15.
    # Always trust the checkpoint over any hardcoded assumption.
    num_features = checkpoint.get("num_features", 15)  # fallback for old checkpoints
    logger.info(f"Loading TFT with num_features={num_features} (from checkpoint)")

    tft = TemporalFusionTransformer(
        num_features=num_features,
        d_model=config.prediction.tft.d_model,
        n_heads=config.prediction.tft.n_heads,
        num_lstm_layers=config.prediction.tft.num_encoder_layers,
        forecast_horizon=config.data.forecast_horizon,
        num_targets=1,
        quantiles=config.prediction.tft.quantiles,
        dropout=0.0,  # No dropout during evaluation
    ).to(device)

    tft.load_state_dict(checkpoint["model_state_dict"])

    # Freeze all TFT parameters
    for param in tft.parameters():
        param.requires_grad = False

    tft.eval()
    logger.info(f"Loaded and froze TFT from {checkpoint_path}")
    return tft


def compute_prediction_error(
    tft: TemporalFusionTransformer,
    feature_sequence: np.ndarray,
    actual_prices: np.ndarray,
    device: torch.device,
) -> float:
    """Compute TFT prediction error for a given feature sequence.

    Args:
        tft: Frozen TFT model.
        feature_sequence: (lookback, num_features) array.
        actual_prices: (forecast_horizon,) actual future prices.
        device: Compute device.

    Returns:
        MAE prediction error (scalar).
    """
    feature_tensor = torch.FloatTensor(feature_sequence).unsqueeze(0).to(device)

    with torch.no_grad():
        point_predictions = tft.predict_point(feature_tensor)

    # point_predictions: (1, forecast_horizon, 1)
    preds = point_predictions.cpu().numpy().squeeze()
    if preds.ndim == 0:
        preds = np.array([float(preds)])

    # Compute MAE
    min_len = min(len(preds), len(actual_prices))
    mae = float(np.mean(np.abs(preds[:min_len] - actual_prices[:min_len])))
    return mae


def train_amra(
    config: AMRLConfig,
    tft_checkpoint: str = "checkpoints/tft_best.pt",
    checkpoint_dir: str = "checkpoints",
    num_episodes: int = 500,
    episode_length: int = 252,
    rollout_length: int = 64,
) -> AMRAAgent:
    """Full Phase 2 training pipeline.

    Args:
        config: Framework configuration.
        tft_checkpoint: Path to frozen TFT checkpoint from Phase 1.
        checkpoint_dir: Directory to save AMRA checkpoints.
        num_episodes: Total number of training episodes.
        episode_length: Number of steps per episode.
        rollout_length: Steps per PPO update.

    Returns:
        Trained AMRA agent.
    """
    set_global_seed(config.global_config.seed)
    device = get_device()
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Phase 2: Training AMRA Agent")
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

    # Temporal split index (AMRA trains on same split as TFT)
    train_end = int(T * config.data.train_ratio)
    logger.info(f"Training data: {train_end} bars")

    # ── Load frozen TFT ──
    if not Path(tft_checkpoint).exists():
        raise FileNotFoundError(
            f"TFT checkpoint not found: {tft_checkpoint}. "
            "Run Phase 1 training first: python -m src.training.phase1_prediction"
        )
    tft = load_frozen_tft(tft_checkpoint, config, device)

    # ── Initialize MarketEncoder ──
    encoder = MarketEncoder(
        d_model=config.market_encoder.d_model,
        price_dim=config.market_encoder.price_dim,
        volume_dim=config.market_encoder.volume_dim,
        macro_dim=0,   # Phase 2: no macro
        sentiment_dim=0,
    ).to(device)

    # ── Pre-compute baseline indicators and build full feature matrix ──
    # Phase 1 built features = OHLCV(5) + derived(3) + indicators(10) = 18 cols
    # Phase 2 must feed the same 18-col sequences to the frozen TFT.
    import pandas as pd
    from src.data.preprocessor import DataPreprocessor

    # Build the same full feature DataFrame that Phase 1 used
    ohlcv_df = pd.DataFrame({
        "Open":   ohlcv["open"],
        "High":   ohlcv["high"],
        "Low":    ohlcv["low"],
        "Close":  ohlcv["close"],
        "Volume": ohlcv["volume"],
    })
    indicator_gen_base = AdaptiveIndicatorGenerator()
    default_config = FeatureConfig()
    baseline_inds, ind_names = indicator_gen_base.compute_default(ohlcv, default_config)
    for i, name in enumerate(ind_names):
        ohlcv_df[name] = baseline_inds[:, i]

    # Apply the same preprocessing as Phase 1 (normalization fit on train)
    preprocessor = DataPreprocessor(
        normalization=config.data.normalization,
        fill_method=config.data.fill_method,
        train_ratio=config.data.train_ratio,
        val_ratio=config.data.val_ratio,
        test_ratio=config.data.test_ratio,
    )
    splits = preprocessor.preprocess(ohlcv_df)
    # Reconstruct full normalized feature array (same order as Phase 1)
    full_train_arr = splits["train"].values.astype(np.float32)  # (train_bars, 18)
    num_tft_features = full_train_arr.shape[1]                   # must match checkpoint
    logger.info(f"Phase 2 feature matrix: {full_train_arr.shape} (matches TFT num_features={num_tft_features})")

    # Separate generator for adaptive (per-step) computation
    indicator_gen = AdaptiveIndicatorGenerator()
    warmup = default_config.max_warmup + config.data.lookback_window

    # ── Initialize AMRA agent ──
    state_dim = config.market_encoder.d_model
    amra = AMRAAgent(
        state_dim=state_dim,
        hidden_dims=[256, 256, 128],
        learning_rate=config.amra.ppo.learning_rate,
        gamma=config.amra.ppo.gamma,
        gae_lambda=config.amra.ppo.gae_lambda,
        clip_epsilon=config.amra.ppo.clip_epsilon,
        entropy_coeff=config.amra.ppo.entropy_coeff,
        prediction_weight=config.amra.reward.prediction_weight,
        smoothness_weight=config.amra.reward.smoothness_weight,
        stability_weight=config.amra.reward.stability_weight,
        device=device,
    )

    logger.info(f"AMRA policy parameters: {sum(p.numel() for p in amra.policy.parameters()):,}")

    # ── Training loop ──
    best_val_reward = float("-inf")
    loss_fn = QuantileLoss(quantiles=config.prediction.tft.quantiles)

    for episode in range(1, num_episodes + 1):
        amra.reset_episode()

        # Sample episode start (within training split)
        max_start = max(train_end - episode_length - config.data.forecast_horizon, warmup + 1)
        episode_start = np.random.randint(warmup, max_start)

        episode_reward = 0.0
        num_steps = 0

        # Track decoded indicator values for logging (physical window sizes)
        ep_sma_vals, ep_ema_vals, ep_rsi_vals = [], [], []
        ep_improvement_ratios = []

        for step in range(episode_length):
            t = episode_start + step
            if t + config.data.forecast_horizon >= train_end:
                break

            # ── Compute market state ──
            price_feats = np.array([
                ohlcv["open"][t], ohlcv["high"][t],
                ohlcv["low"][t], ohlcv["close"][t],
                np.log1p(ohlcv["volume"][t]),
            ], dtype=np.float32)

            with torch.no_grad():
                price_tensor = torch.FloatTensor(price_feats).unsqueeze(0).to(device)
                vol_tensor = torch.FloatTensor([[np.log1p(ohlcv["volume"][t])]]).to(device)
                market_embedding = encoder(price_tensor, vol_tensor).cpu().numpy().squeeze(0)

            # ── AMRA selects action ──
            state = amra.build_state(market_embedding)
            action, log_prob, value = amra.act(state)
            feature_config = amra.decode_action(action)

            # ── Compute adaptive indicators ──
            # Build full feature sequence (OHLCV + derived + adaptive indicators)
            # This MUST match the 18-feature format that Phase 1 trained the TFT on.
            lookback_start = max(0, t - config.data.lookback_window)
            lookback_end = t + 1
            ohlcv_window = {k: v[lookback_start:lookback_end] for k, v in ohlcv.items()}

            # Compute adaptive indicators for the lookback window
            adaptive_inds, _ = indicator_gen.compute_adaptive(ohlcv_window, action)
            adaptive_inds = adaptive_inds[-config.data.lookback_window:]
            if len(adaptive_inds) < config.data.lookback_window:
                pad = np.zeros((config.data.lookback_window - len(adaptive_inds), 10), dtype=np.float32)
                adaptive_inds = np.vstack([pad, adaptive_inds])

            # Build OHLCV portion from the normalized full array
            # (lookback_start is relative to start of training data)
            lb_s = max(0, lookback_start)
            lb_e = min(lb_s + config.data.lookback_window, full_train_arr.shape[0])
            ohlcv_portion = full_train_arr[lb_s:lb_e, :8]   # first 8 cols: OHLCV + derived
            if len(ohlcv_portion) < config.data.lookback_window:
                pad_rows = config.data.lookback_window - len(ohlcv_portion)
                ohlcv_portion = np.vstack([np.zeros((pad_rows, 8), np.float32), ohlcv_portion])

            # Concatenate: OHLCV+derived (8) + adaptive indicators (10) = 18
            adaptive_seq = np.concatenate([ohlcv_portion, adaptive_inds], axis=1).astype(np.float32)

            # ── Build baseline sequence using pre-normalized full_train_arr ──
            baseline_seq = full_train_arr[lb_s:lb_e, :]   # full 18 cols (already normalized)
            if len(baseline_seq) < config.data.lookback_window:
                pad_rows = config.data.lookback_window - len(baseline_seq)
                baseline_seq = np.vstack([np.zeros((pad_rows, num_tft_features), np.float32), baseline_seq])

            # ── Get actual future prices ──
            future_prices = ohlcv["close"][t+1:t+1+config.data.forecast_horizon]

            # ── Compute TFT errors for both configs ──
            adaptive_error = compute_prediction_error(
                tft, np.nan_to_num(adaptive_seq.astype(np.float32)),
                future_prices, device,
            )
            baseline_error = compute_prediction_error(
                tft, np.nan_to_num(baseline_seq.astype(np.float32)),
                future_prices, device,
            )

            # ── Compute AMRA reward ──
            reward_info = amra.compute_reward(adaptive_error, baseline_error, action)
            reward = reward_info["total"]

            # Track decoded indicator values for logging
            ep_sma_vals.append(float(feature_config.sma_window))
            ep_ema_vals.append(float(feature_config.ema_window))
            ep_rsi_vals.append(float(feature_config.rsi_period))
            ep_improvement_ratios.append(float(reward_info.get("improvement_ratio", 0.0)))

            done = (step == episode_length - 1)
            amra.store_transition(state, action, log_prob, reward, value, done)

            episode_reward += reward
            num_steps += 1

            # ── PPO update every rollout_length steps ──
            if num_steps % rollout_length == 0:
                metrics = amra.update()

        # Final update for remaining transitions
        if len(amra._states) > 0:
            amra.update()

        # ── Logging ──
        if episode % 10 == 0:
            avg_sma = np.mean(ep_sma_vals) if ep_sma_vals else 0
            avg_ema = np.mean(ep_ema_vals) if ep_ema_vals else 0
            avg_rsi = np.mean(ep_rsi_vals) if ep_rsi_vals else 0
            avg_impr = np.mean(ep_improvement_ratios) if ep_improvement_ratios else 0
            better_pct = 100 * np.mean([r > 0 for r in ep_improvement_ratios]) if ep_improvement_ratios else 0
            logger.info(
                f"Episode {episode:4d}/{num_episodes} | "
                f"Reward: {episode_reward/max(num_steps, 1):+.4f} | "
                f"Steps: {num_steps} | "
                f"SMA: {avg_sma:.0f} | EMA: {avg_ema:.0f} | RSI: {avg_rsi:.0f} | "
                f"Impr: {avg_impr:+.3f} | Better%: {better_pct:.1f}%"
            )

        # ── Save best checkpoint ──
        avg_ep_reward = episode_reward / max(num_steps, 1)
        if avg_ep_reward > best_val_reward:
            best_val_reward = avg_ep_reward
            amra.save(str(Path(checkpoint_dir) / "amra_best.pt"))

        # ── Save periodic checkpoint ──
        if episode % 100 == 0:
            amra.save(str(Path(checkpoint_dir) / f"amra_ep{episode}.pt"))

    logger.info(f"\nPhase 2 complete. Best reward: {best_val_reward:.4f}")
    logger.info(f"Best AMRA checkpoint saved to {checkpoint_dir}/amra_best.pt")

    return amra


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2: Train AMRA")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--tft-checkpoint", type=str, default="checkpoints/tft_best.pt")
    parser.add_argument("--num-episodes", type=int, default=500)
    args = parser.parse_args()

    config = AMRLConfig.from_yaml(args.config)
    train_amra(config, tft_checkpoint=args.tft_checkpoint, num_episodes=args.num_episodes)
