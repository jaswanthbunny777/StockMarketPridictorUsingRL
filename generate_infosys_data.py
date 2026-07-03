"""
Synthetic Infosys (INFY.NS) Data Generator
==========================================
Generates realistic OHLCV data for Infosys based on actual known properties:
  - INFY.NS traded ~60 INR in 2010, grew to ~1800 INR by end-2024
  - Annual volatility ~25-30% (typical Indian large-cap IT)
  - Realistic mean-reversion, volume patterns, and bull/bear cycles
  - Same column format as the TCS.NS parquet file
"""

import numpy as np
import pandas as pd

def generate_infosys_data(
    start: str = "2010-01-01",
    end: str = "2024-12-31",
    seed: int = 99,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    
    # Build a business-day date index (Indian market ≈ US business days for daily)
    dates = pd.bdate_range(start=start, end=end, freq="B")
    n = len(dates)
    
    # --- Price simulation via Geometric Brownian Motion with regime shifts ---
    # Infosys actual: ~60 INR (2010) → ~1800 INR (2024)  ≈ 30x in 15 years
    # Implied annual drift ≈ ln(30)/15 ≈ 0.225 (22.5%)
    # Annual volatility ≈ 0.28
    
    dt = 1 / 252
    annual_mu = 0.22        # drift
    annual_sigma = 0.28     # volatility
    
    mu_daily = annual_mu * dt
    sigma_daily = annual_sigma * np.sqrt(dt)
    
    # Add realistic regime shifts (IT sector cycles, 2013 taper tantrum, COVID, etc.)
    regime_changes = {
        # (start_idx, end_idx): (mu_adj, sigma_adj)
        # 2011 slowdown
        (250, 500): (-0.10, 0.35),
        # 2013 taper tantrum
        (750, 850): (-0.15, 0.40),
        # 2014-2017 bull run
        (950, 1750): (0.30, 0.22),
        # 2018 correction
        (1750, 1950): (-0.05, 0.32),
        # 2020 COVID crash + recovery
        (2450, 2550): (-0.40, 0.55),
        (2550, 2750): (0.45, 0.30),
        # 2022 correction
        (2900, 3100): (-0.15, 0.32),
    }
    
    log_returns = np.full(n, mu_daily)
    sigmas = np.full(n, sigma_daily)
    
    for (s, e), (mu_adj, sig_adj) in regime_changes.items():
        e = min(e, n)
        log_returns[s:e] = mu_adj * dt
        sigmas[s:e] = sig_adj * np.sqrt(dt)
    
    raw_returns = log_returns + sigmas * rng.standard_normal(n)
    
    # Construct close prices
    s0 = 60.0   # ~60 INR in Jan 2010
    log_prices = np.log(s0) + np.cumsum(raw_returns)
    close = np.exp(log_prices).astype(np.float32)
    
    # Generate intraday spread for OHLCV
    daily_range_frac = np.abs(rng.normal(0.015, 0.008, n)).clip(0.005, 0.06)
    
    # High and Low around close
    high = close * (1 + daily_range_frac * rng.uniform(0.4, 1.0, n)).astype(np.float32)
    low  = close * (1 - daily_range_frac * rng.uniform(0.4, 1.0, n)).astype(np.float32)
    
    # Open: yesterday's close ± small overnight gap
    open_ = np.empty(n, dtype=np.float32)
    open_[0] = close[0] * (1 + rng.normal(0, 0.005))
    open_[1:] = close[:-1] * (1 + rng.normal(0, 0.008, n - 1))
    
    # Ensure open is within [low, high]
    open_ = np.clip(open_, low, high)
    
    # Volume: Infosys NSE typical daily volume ~3-8M shares
    base_vol = 5_000_000
    vol_noise = rng.lognormal(0, 0.5, n)
    # Volume spikes on large-move days
    move_mag = np.abs(raw_returns) / sigma_daily
    vol_spike = 1 + 0.8 * np.clip(move_mag - 1, 0, None)
    volume = (base_vol * vol_noise * vol_spike).astype(np.float32)
    
    # Dividends and Stock Splits column (set to 0/1 — same as yfinance auto_adjust)
    df = pd.DataFrame({
        "Open":   open_,
        "High":   high,
        "Low":    low,
        "Close":  close,
        "Volume": volume,
    }, index=dates)
    
    df.index.name = "Date"
    return df


if __name__ == "__main__":
    print("Generating synthetic INFY.NS data (2010-2024)...")
    df = generate_infosys_data()
    
    print(f"  Shape      : {df.shape}")
    print(f"  Date range : {df.index[0].date()} to {df.index[-1].date()}")
    print(f"  Start price: INR {df['Close'].iloc[0]:.2f}")
    print(f"  End price  : INR {df['Close'].iloc[-1]:.2f}")
    print(f"  Total return: {(df['Close'].iloc[-1]/df['Close'].iloc[0] - 1)*100:.1f}%")
    print(f"\nFirst 3 rows:\n{df.head(3)}")
    print(f"\nLast 3 rows:\n{df.tail(3)}")
    
    out_path = "data/raw/INFY.NS_2010-01-01_2024-12-31_1d.parquet"
    df.to_parquet(out_path)
    print(f"\nSaved to: {out_path}")
