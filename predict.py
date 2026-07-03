import os
import torch
import numpy as np
import pandas as pd

from src.utils.config import AMRLConfig
from src.indicators.generator import AdaptiveIndicatorGenerator
from src.models.prediction.tft import TemporalFusionTransformer

def main():
    print("Loading configuration...")
    config = AMRLConfig.from_yaml("configs/tcs.yaml")
    
    # 1. Load data from local parquet file (The last part of this file is the TEST SET, never seen during training)
    print("Loading TCS market data from local cache (Test Set)...")
    df = pd.read_parquet("data/raw/TCS.NS_2010-01-01_2024-12-31_1d.parquet")
    
    # Take the last 150 days
    df = df.tail(150)
    
    # Extract arrays
    ohlcv = {
        "open": df["Open"].to_numpy(dtype=np.float32).flatten(),
        "high": df["High"].to_numpy(dtype=np.float32).flatten(),
        "low": df["Low"].to_numpy(dtype=np.float32).flatten(),
        "close": df["Close"].to_numpy(dtype=np.float32).flatten(),
        "volume": df["Volume"].to_numpy(dtype=np.float32).flatten(),
    }
    
    print("Computing features...")
    indicator_gen = AdaptiveIndicatorGenerator()
    indicators, _ = indicator_gen.compute_default(ohlcv)
    
    returns = np.zeros_like(ohlcv["close"])
    returns[1:] = (ohlcv["close"][1:] - ohlcv["close"][:-1]) / (ohlcv["close"][:-1] + 1e-8)
    
    log_vol = np.log1p(ohlcv["volume"])
    log_vol = (log_vol - np.mean(log_vol)) / (np.std(log_vol) + 1e-8)
    
    norm_close = (ohlcv["close"] - np.mean(ohlcv["close"])) / (np.std(ohlcv["close"]) + 1e-8)
    
    # 3. Load Model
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
    checkpoint = torch.load(checkpoint_path, map_location=device)
    tft.load_state_dict(checkpoint["model_state_dict"])
    tft.eval()
    
    lookback = config.data.lookback_window # 60
    
    # 4. Backtest over the last 30 days
    test_days = 30
    correct = 0
    total = 0
    
    print("\n==================================================")
    print(f"BACKTESTING TFT MODEL ON LAST {test_days} DAYS OF TEST SET")
    print("==================================================")
    
    # We iterate over the last `test_days` days
    for i in range(len(df) - test_days - 1, len(df) - 1):
        t_date = df.index[i]
        
        # Current Close
        current_close = float(ohlcv["close"][i])
        # Actual Next Close
        next_close = float(ohlcv["close"][i+1])
        actual_move = "UP" if next_close > current_close else "DOWN"
        
        # Prepare features up to index i
        features = np.column_stack([
            ohlcv["open"] / current_close,
            ohlcv["high"] / current_close,
            ohlcv["low"] / current_close,
            ohlcv["close"] / current_close,
            log_vol,
            returns,
            log_vol,
            norm_close,
            indicators
        ])
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        recent_features = features[i - lookback + 1: i + 1] # shape (60, 18)
        x = torch.tensor(recent_features, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            predictions = tft.predict_point(x)
            predictions = predictions.cpu().numpy().flatten()
            
        pred_move = "UP" if predictions[0] > 0 else "DOWN"
        
        match = "MATCH" if pred_move == actual_move else "MISS "
        if pred_move == actual_move:
            correct += 1
        total += 1
        
        # Format date safely
        date_str = t_date.strftime('%Y-%m-%d') if hasattr(t_date, 'strftime') else str(t_date)
        print(f"{date_str} -> Predicted: {pred_move:4} | Actual: {actual_move:4} | {match}")
        
    print("==================================================")
    print(f"Accuracy over last {test_days} days: {correct}/{total} ({correct/total*100:.1f}%)")
    print("Note: The model's training data ended in mid-2023. This is entirely unseen data.")

if __name__ == "__main__":
    main()
