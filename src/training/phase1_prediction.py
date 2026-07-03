"""
Phase 1: Train the Prediction Engine (TFT) with Fixed Indicators.

Purpose:
    Train the Temporal Fusion Transformer on historical market data using
    FIXED technical indicators (SMA=50, EMA=200, RSI=14, etc.). This
    establishes the prediction baseline before AMRA adapts the indicators.

Why Train TFT First?
    Per the training strategy (Phase 1 → Phase 2 → Phase 3):
    1. TFT needs to be a competent predictor BEFORE AMRA starts adapting
    2. AMRA's reward is based on prediction improvement over THIS baseline
    3. If TFT were untrained, AMRA would get noisy reward signals
    4. The frozen TFT serves as a stable evaluation function for AMRA

Training Protocol:
    1. Download and preprocess market data
    2. Compute fixed technical indicators
    3. Create sliding window datasets
    4. Train TFT with quantile loss
    5. Evaluate on validation set
    6. Save best checkpoint (by validation loss)
    7. Report prediction metrics

Dependencies:
    - torch
    - src.data (downloader, preprocessor, dataset)
    - src.indicators (generator)
    - src.models.prediction.tft
    - src.evaluation.prediction_metrics
    - src.utils (config, reproducibility)

Usage:
    python -m src.training.phase1_prediction --config configs/default.yaml
"""

import argparse
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.downloader import MarketDataDownloader
from src.data.preprocessor import DataPreprocessor
from src.data.dataset import TimeSeriesDataset
from src.indicators.generator import AdaptiveIndicatorGenerator, FeatureConfig
from src.models.prediction.tft import TemporalFusionTransformer, QuantileLoss
from src.evaluation.prediction_metrics import PredictionMetrics
from src.utils.config import AMRLConfig
from src.utils.reproducibility import set_global_seed, get_device, seed_worker, create_generator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def prepare_data(
    config: AMRLConfig,
) -> Tuple[DataLoader, DataLoader, DataLoader, DataPreprocessor]:
    """Download, preprocess, and create data loaders.

    Steps:
        1. Download OHLCV data from Yahoo Finance
        2. Compute fixed technical indicators
        3. Concatenate OHLCV + indicators into feature matrix
        4. Preprocess (normalize, split)
        5. Create PyTorch DataLoaders

    Args:
        config: Framework configuration.

    Returns:
        Tuple of (train_loader, val_loader, test_loader, preprocessor).
    """
    # Step 1: Download data
    downloader = MarketDataDownloader(cache_dir="data/raw")
    data = downloader.download(
        tickers=config.data.tickers,
        start_date=config.data.start_date,
        end_date=config.data.end_date,
        frequency=config.data.frequency,
    )

    if not data:
        raise RuntimeError(f"No data downloaded for tickers: {config.data.tickers}")

    # Use first ticker
    ticker = config.data.tickers[0]
    df = data[ticker]
    logger.info(f"Using {ticker}: {len(df)} bars")

    # Step 2: Compute fixed technical indicators
    indicator_gen = AdaptiveIndicatorGenerator()
    ohlcv = {
        "open": df["Open"].values,
        "high": df["High"].values,
        "low": df["Low"].values,
        "close": df["Close"].values,
        "volume": df["Volume"].values,
    }

    default_config = FeatureConfig()  # Fixed defaults
    indicators, indicator_names = indicator_gen.compute_default(ohlcv, default_config)

    logger.info(f"Computed {len(indicator_names)} indicators: {indicator_names}")
    logger.info(f"Warmup period: {default_config.max_warmup} bars")

    # Step 3: Combine OHLCV + indicators into one feature matrix
    import pandas as pd

    ohlcv_df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    # Add indicators as columns
    for i, name in enumerate(indicator_names):
        if indicators.ndim == 2:
            ohlcv_df[name] = indicators[:, i]
        else:
            ohlcv_df[name] = indicators

    # Step 4: Preprocess
    preprocessor = DataPreprocessor(
        normalization=config.data.normalization,
        fill_method=config.data.fill_method,
        train_ratio=config.data.train_ratio,
        val_ratio=config.data.val_ratio,
        test_ratio=config.data.test_ratio,
    )

    splits = preprocessor.preprocess(ohlcv_df)
    train_df = splits["train"]
    val_df = splits["val"]
    test_df = splits["test"]

    logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # Step 5: Create datasets
    target_cols = ["Close"]

    train_dataset = TimeSeriesDataset(
        data=train_df,
        lookback_window=config.data.lookback_window,
        forecast_horizon=config.data.forecast_horizon,
        target_columns=target_cols,
    )
    val_dataset = TimeSeriesDataset(
        data=val_df,
        lookback_window=config.data.lookback_window,
        forecast_horizon=config.data.forecast_horizon,
        target_columns=target_cols,
    )
    test_dataset = TimeSeriesDataset(
        data=test_df,
        lookback_window=config.data.lookback_window,
        forecast_horizon=config.data.forecast_horizon,
        target_columns=target_cols,
    )

    # Step 6: Create DataLoaders
    g = create_generator(config.global_config.seed)
    batch_size = config.prediction.training.batch_size

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        worker_init_fn=seed_worker, generator=g,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
    )

    return train_loader, val_loader, test_loader, preprocessor


def train_epoch(
    model: TemporalFusionTransformer,
    loader: DataLoader,
    loss_fn: QuantileLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    """Train for one epoch.

    Args:
        model: TFT model.
        loader: Training DataLoader.
        loss_fn: Quantile loss function.
        optimizer: Optimizer.
        device: Compute device.

    Returns:
        Dictionary with 'loss' (mean training loss for this epoch).
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        output = model(batch_x)
        predictions = output["predictions"]

        loss = loss_fn(predictions, batch_y)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return {"loss": total_loss / max(num_batches, 1)}


@torch.no_grad()
def evaluate(
    model: TemporalFusionTransformer,
    loader: DataLoader,
    loss_fn: QuantileLoss,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate the model on a dataset.

    Args:
        model: TFT model.
        loader: Evaluation DataLoader.
        loss_fn: Quantile loss function.
        device: Compute device.

    Returns:
        Dictionary with loss and prediction metrics.
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_predictions = []
    all_actuals = []

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        output = model(batch_x)
        predictions = output["predictions"]

        loss = loss_fn(predictions, batch_y)
        total_loss += loss.item()
        num_batches += 1

        # Extract point predictions (median quantile)
        point_preds = model.predict_point(batch_x)
        all_predictions.append(point_preds.cpu().numpy())
        all_actuals.append(batch_y.cpu().numpy())

    # Compute prediction metrics
    preds = np.concatenate(all_predictions, axis=0)
    actuals = np.concatenate(all_actuals, axis=0)

    pred_metrics = PredictionMetrics.compute(preds, actuals)

    metrics = {"loss": total_loss / max(num_batches, 1)}
    metrics.update(pred_metrics)

    return metrics


def train_tft(
    config: AMRLConfig,
    checkpoint_dir: str = "checkpoints",
    max_epochs: Optional[int] = None,
) -> Dict[str, float]:
    """Full Phase 1 training pipeline.

    Args:
        config: Framework configuration.
        checkpoint_dir: Directory to save model checkpoints.
        max_epochs: Override max training epochs (useful for quick/test runs).
                    If None, uses config.prediction.training.max_epochs.

    Returns:
        Test set metrics from the best model.
    """
    # Setup
    set_global_seed(config.global_config.seed)
    device = get_device()

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # Prepare data
    logger.info("=" * 60)
    logger.info("Phase 1: Training Prediction Engine (TFT)")
    logger.info("=" * 60)

    train_loader, val_loader, test_loader, preprocessor = prepare_data(config)

    # Model
    num_features = train_loader.dataset.num_features
    tft = TemporalFusionTransformer(
        num_features=num_features,
        d_model=config.prediction.tft.d_model,
        n_heads=config.prediction.tft.n_heads,
        num_lstm_layers=config.prediction.tft.num_encoder_layers,
        forecast_horizon=config.data.forecast_horizon,
        num_targets=1,
        quantiles=config.prediction.tft.quantiles,
        dropout=config.prediction.tft.dropout,
    ).to(device)

    logger.info(f"TFT parameters: {tft.count_parameters():,}")

    # Training setup
    loss_fn = QuantileLoss(quantiles=config.prediction.tft.quantiles)
    optimizer = torch.optim.Adam(
        tft.parameters(),
        lr=config.prediction.training.learning_rate,
        weight_decay=config.prediction.training.weight_decay,
    )

    # Learning rate scheduler
    if config.prediction.training.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.prediction.training.max_epochs,
        )
    elif config.prediction.training.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=10, factor=0.5,
        )
    else:
        scheduler = None

    # Training loop
    best_val_loss = float("inf")
    patience_counter = 0
    best_epoch = 0
    effective_max_epochs = max_epochs if max_epochs is not None else config.prediction.training.max_epochs
    logger.info(f"Training for up to {effective_max_epochs} epochs (patience={config.prediction.training.patience})")

    for epoch in range(1, effective_max_epochs + 1):
        t0 = time.time()

        # Train
        train_metrics = train_epoch(tft, train_loader, loss_fn, optimizer, device)

        # Validate
        val_metrics = evaluate(tft, val_loader, loss_fn, device)

        # Learning rate step
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics["loss"])
            else:
                scheduler.step()

        elapsed = time.time() - t0

        # Logging
        lr = optimizer.param_groups[0]["lr"]
        logger.info(
            f"Epoch {epoch:3d}/{config.prediction.training.max_epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val MAE: {val_metrics['mae']:.4f} | "
            f"Val Dir: {val_metrics['direction_accuracy']:.1f}% | "
            f"LR: {lr:.1e} | {elapsed:.1f}s"
        )

        # Early stopping
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            patience_counter = 0

            # Save best model
            checkpoint_path = Path(checkpoint_dir) / "tft_best.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": tft.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_metrics["loss"],
                "val_metrics": val_metrics,
                "config": config.to_dict(),
                "num_features": num_features,   # CRITICAL: saved so Phase 2/3 reconstruct same arch
            }, checkpoint_path)
            logger.info(f"  ★ New best model saved (val_loss={best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.prediction.training.patience:
                logger.info(
                    f"Early stopping at epoch {epoch} "
                    f"(best: epoch {best_epoch}, val_loss={best_val_loss:.4f})"
                )
                break

    # Load best model and evaluate on test set
    logger.info("\n" + "=" * 60)
    logger.info("Evaluating best model on test set...")
    logger.info("=" * 60)

    checkpoint = torch.load(Path(checkpoint_dir) / "tft_best.pt", map_location=device)
    tft.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate(tft, test_loader, loss_fn, device)

    logger.info(f"Test Loss:               {test_metrics['loss']:.4f}")
    logger.info(f"Test MAE:                {test_metrics['mae']:.4f}")
    logger.info(f"Test RMSE:               {test_metrics['rmse']:.4f}")
    logger.info(f"Test Direction Accuracy:  {test_metrics['direction_accuracy']:.1f}%")
    logger.info(f"Test R²:                 {test_metrics['r_squared']:.4f}")

    return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1: Train TFT")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to configuration file",
    )
    args = parser.parse_args()

    config = AMRLConfig.from_yaml(args.config)
    train_tft(config)
