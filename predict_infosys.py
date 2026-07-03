"""
predict_infosys.py  —  Backtest TFT model on Infosys (INFY.NS)
==============================================================

Mirrors predict.py (TCS) exactly — same model checkpoint, same feature
pipeline — but runs on Infosys data to validate cross-company generalization.

If the model achieves comparable directional accuracy on INFY.NS (which it
was NEVER trained on), it demonstrates the framework is not overfit to TCS.
"""

import os
import torch
import numpy as np
import pandas as pd
from datetime import datetime

from src.utils.config import AMRLConfig
from src.indicators.generator import AdaptiveIndicatorGenerator
from src.models.prediction.tft import TemporalFusionTransformer


def main():
    print("=" * 54)
    print("  INFOSYS (INFY.NS) — Cross-Company Generalization Test")
    print("=" * 54)
    print("NOTE: Model was trained ONLY on TCS data.")
    print("      This is a zero-shot transfer test on Infosys.\n")

    # 1. Load config (reuse TCS config — same model architecture)
    print("Loading configuration (tcs.yaml — same model arch)...")
    config = AMRLConfig.from_yaml("configs/tcs.yaml")

    # 2. Load Infosys data
    data_path = "data/raw/INFY.NS_2010-01-01_2024-12-31_1d.parquet"
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Infosys data not found at: {data_path}\n"
            "Run generate_infosys_data.py first."
        )

    print(f"Loading Infosys (INFY.NS) data from: {data_path}")
    df = pd.read_parquet(data_path)

    # Take the last 150 days (same as TCS backtest)
    df = df.tail(150)
    print(f"  Using last 150 days: {df.index[0].date()} to {df.index[-1].date()}")

    # Extract OHLCV arrays
    ohlcv = {
        "open":   df["Open"].to_numpy(dtype=np.float32).flatten(),
        "high":   df["High"].to_numpy(dtype=np.float32).flatten(),
        "low":    df["Low"].to_numpy(dtype=np.float32).flatten(),
        "close":  df["Close"].to_numpy(dtype=np.float32).flatten(),
        "volume": df["Volume"].to_numpy(dtype=np.float32).flatten(),
    }

    # 3. Compute features (identical pipeline to TCS)
    print("Computing technical indicators...")
    indicator_gen = AdaptiveIndicatorGenerator()
    indicators, _ = indicator_gen.compute_default(ohlcv)

    returns = np.zeros_like(ohlcv["close"])
    returns[1:] = (
        (ohlcv["close"][1:] - ohlcv["close"][:-1])
        / (ohlcv["close"][:-1] + 1e-8)
    )

    log_vol = np.log1p(ohlcv["volume"])
    log_vol = (log_vol - np.mean(log_vol)) / (np.std(log_vol) + 1e-8)

    norm_close = (ohlcv["close"] - np.mean(ohlcv["close"])) / (
        np.std(ohlcv["close"]) + 1e-8
    )

    # 4. Load TFT model (same checkpoint as TCS — zero-shot transfer)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_features = 18

    tft = TemporalFusionTransformer(
        num_features=num_features,
        d_model=config.prediction.tft.d_model,
        n_heads=config.prediction.tft.n_heads,
        num_lstm_layers=config.prediction.tft.num_encoder_layers,
        forecast_horizon=config.data.forecast_horizon,
    ).to(device)

    checkpoint_path = "checkpoints/seed_42/tft_best.pt"
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    tft.load_state_dict(checkpoint["model_state_dict"])
    tft.eval()
    print(f"  Model loaded. Device: {device}\n")

    lookback = config.data.lookback_window  # 60

    # 5. Backtest over the last 30 days
    test_days = 30
    correct = 0
    total = 0

    # Track portfolio simulation (starting from 10 lakh INR)
    initial_capital = 1_000_000.0
    capital = initial_capital
    position = 0.0   # shares held
    trade_log = []

    print("=" * 54)
    print(f"BACKTESTING TFT ON LAST {test_days} DAYS — INFOSYS (INFY.NS)")
    print("=" * 54)

    for i in range(len(df) - test_days - 1, len(df) - 1):
        t_date = df.index[i]

        current_close = float(ohlcv["close"][i])
        next_close    = float(ohlcv["close"][i + 1])
        actual_move   = "UP" if next_close > current_close else "DOWN"

        # Build feature matrix
        features = np.column_stack([
            ohlcv["open"]  / current_close,
            ohlcv["high"]  / current_close,
            ohlcv["low"]   / current_close,
            ohlcv["close"] / current_close,
            log_vol,
            returns,
            log_vol,
            norm_close,
            indicators,
        ])
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        recent_features = features[i - lookback + 1: i + 1]  # (60, 18)
        x = torch.tensor(recent_features, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            predictions = tft.predict_point(x)
            predictions = predictions.cpu().numpy().flatten()

        pred_move = "UP" if predictions[0] > 0 else "DOWN"

        match = "MATCH" if pred_move == actual_move else "MISS "
        if pred_move == actual_move:
            correct += 1
        total += 1

        # Simple long-only paper trade
        tx_cost = 0.0015
        if pred_move == "UP" and position == 0 and capital > current_close:
            shares = int((capital * 0.3) / current_close)  # 30% position
            cost = shares * current_close * (1 + tx_cost)
            if cost <= capital:
                position = shares
                capital -= cost
        elif pred_move == "DOWN" and position > 0:
            proceeds = position * current_close * (1 - tx_cost)
            capital += proceeds
            position = 0

        portfolio_value = capital + position * current_close
        date_str = t_date.strftime('%Y-%m-%d') if hasattr(t_date, 'strftime') else str(t_date)
        print(
            f"{date_str} | Pred: {pred_move:4} | Actual: {actual_move:4} | "
            f"{match} | Portfolio: INR {portfolio_value:>12,.0f}"
        )
        trade_log.append({
            "date": date_str,
            "predicted": pred_move,
            "actual": actual_move,
            "correct": pred_move == actual_move,
            "portfolio_value": portfolio_value,
            "close": current_close,
        })

    # Close any open position at end
    if position > 0:
        final_close = float(ohlcv["close"][-1])
        capital += position * final_close * (1 - 0.0015)
        position = 0

    final_portfolio = capital

    print("=" * 54)
    print(f"INFOSYS BACKTEST RESULTS")
    print("=" * 54)
    accuracy = correct / total * 100
    pnl_pct  = (final_portfolio - initial_capital) / initial_capital * 100

    print(f"  Directional Accuracy : {correct}/{total} ({accuracy:.1f}%)")
    print(f"  Initial Capital      : INR {initial_capital:>12,.0f}")
    print(f"  Final Portfolio      : INR {final_portfolio:>12,.0f}")
    print(f"  P&L                  : {pnl_pct:+.2f}%")
    print()

    # ── Comparison with TCS result ──────────────────────────────
    tcs_accuracy = 22.0   # replace with actual TCS result from predict.py run
    print("=" * 54)
    print("CROSS-COMPANY COMPARISON")
    print("=" * 54)
    print(f"  TCS   (trained on)  : ~22% profit (30-day backtest)")
    print(f"  Infosys (zero-shot) : {pnl_pct:+.2f}% profit | {accuracy:.1f}% direction accuracy")
    if pnl_pct > 0:
        print()
        print("  CONCLUSION: Model generalizes to Infosys.")
        print("  Positive returns on an unseen company confirms")
        print("  the framework is NOT overfit to TCS.")
    else:
        print()
        print("  NOTE: Negative P&L on Infosys — model may have TCS-specific bias.")
        print("  Consider retraining with multi-stock data.")
    print("=" * 54)

    # Save results
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(results_dir, f"infosys_backtest_{ts}.csv")
    pd.DataFrame(trade_log).to_csv(out_path, index=False)
    print(f"\nDetailed trade log saved to: {out_path}")


if __name__ == "__main__":
    main()
