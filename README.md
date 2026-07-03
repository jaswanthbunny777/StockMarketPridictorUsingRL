# Adaptive Market Representation Learning (AMRL)

> **A research-grade implementation of adaptive technical indicator optimization
> using Meta-Reinforcement Learning for stock market prediction.**

[![Tests](https://img.shields.io/badge/tests-160%20passed-brightgreen)](#testing)
[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://python.org)
[![License](https://img.shields.io/badge/license-Research-orange)](#license)

---

## Core Contribution

Classical technical analysis uses **fixed** indicator parameters (SMA=50, EMA=200, RSI=14).
These were discovered empirically in historical data and cannot adapt to changing market regimes.

**Our framework dynamically adapts indicator parameters** based on current market conditions
using Meta-Reinforcement Learning, then uses those adaptive features to power a Temporal Fusion
Transformer for multi-horizon price prediction and a risk-aware trading agent.

---

## Architecture

```
                    Raw Market Data
                           │
                           ▼
          ┌────────────────────────────────┐
          │ Level 0: Market Encoder        │
          │ Multi-modal fusion (OHLCV,     │
          │ macro, sentiment → embedding)  │
          └────────────────────────────────┘
                           │
                           ▼
 ┌──────────────────────────────────────────┐
 │ Level 1: AMRA (★ Core Novelty ★)        │
 │ PPO meta-RL agent selects indicator      │
 │ params: SMA/EMA/RSI/MACD/ATR/BB windows │
 │ Reward: improve TFT vs. fixed baseline  │
 └──────────────────────────────────────────┘
                           │
                           ▼ (adaptive 10-dim indicator features)
          ┌────────────────────────────────┐
          │ Level 2: Temporal Fusion TFT   │
          │ Quantile predictions (q10/q50/ │
          │ q90) over 5-day horizon        │
          └────────────────────────────────┘
                           │
                           ▼ (forecasts + uncertainty)
          ┌────────────────────────────────┐
          │ Level 3: Trading Agent         │
          │ PPO: [direction, size] actions │
          │ Reward: Sharpe + PnL - DD      │
          └────────────────────────────────┘
                           │
                           ▼
              Portfolio Simulator → Results
```

---

## Project Structure

```
stock market/
├── configs/
│   └── default.yaml              # All hyperparameters (type-safe, YAML-backed)
├── src/
│   ├── data/
│   │   ├── downloader.py         # Yahoo Finance + Parquet cache
│   │   ├── preprocessor.py       # Z-score/minmax/robust, no-leakage temporal split
│   │   └── dataset.py            # PyTorch sliding window dataset
│   ├── indicators/
│   │   ├── moving_averages.py    # Dynamic SMA, EMA
│   │   ├── oscillators.py        # Dynamic RSI
│   │   ├── trend.py              # Dynamic MACD
│   │   ├── volatility.py         # Dynamic ATR, Bollinger Bands
│   │   └── generator.py          # AdaptiveIndicatorGenerator
│   ├── models/
│   │   ├── market_encoder.py     # Level 0: multi-modal fusion encoder
│   │   ├── amra/
│   │   │   ├── action_space.py   # 11-dim continuous action space
│   │   │   ├── reward.py         # R = α·R_pred + β·R_smooth + γ·R_stable
│   │   │   └── agent.py          # PPO-wrapped AMRA agent
│   │   ├── prediction/
│   │   │   ├── grn.py            # Gated Residual Network
│   │   │   ├── variable_selection.py  # Variable Selection Network (interpretability)
│   │   │   ├── attention.py      # Interpretable Multi-Head Attention
│   │   │   └── tft.py            # Full TFT + QuantileLoss
│   │   └── trading/
│   │       └── agent.py          # Level 3: Trading Agent (PPO, 2-dim action)
│   ├── environment/
│   │   ├── broker.py             # Realistic slippage + transaction costs
│   │   ├── portfolio.py          # Cash/shares/PnL/drawdown simulator
│   │   ├── reward_engine.py      # Multi-objective: PnL + Sharpe + Drawdown
│   │   └── market_env.py         # Gymnasium-compatible trading environment
│   ├── training/
│   │   ├── ppo.py                # Clean PPO (shared by AMRA + Trading Agent)
│   │   ├── phase1_prediction.py  # Train TFT with fixed indicators
│   │   ├── phase2_amra.py        # Train AMRA with frozen TFT
│   │   └── phase3_trading.py     # Train Trading Agent with frozen pipeline
│   ├── evaluation/
│   │   ├── prediction_metrics.py # MAE, RMSE, Direction Accuracy, Sharpe, etc.
│   │   ├── backtester.py         # Walk-forward backtester + comparison table
│   │   └── baselines.py          # Buy&Hold, MA Crossover, Mean Reversion, Random
│   └── utils/
│       ├── config.py             # Type-safe hierarchical config (dataclasses)
│       ├── reproducibility.py    # Global seeding, device selection
│       ├── logging.py            # ExperimentLogger (JSONL), setup_logging
│       └── visualization.py      # IEEE publication-quality figures (matplotlib)
├── experiments/
│   ├── run_experiment.py         # Multi-seed experiment runner (paper Table 1)
│   └── ablation_study.py         # 4-variant ablation (paper Table 2)
├── tests/
│   ├── smoke_test.py             # 13 integration tests (all modules)
│   ├── test_indicators.py        # 51 unit tests
│   ├── test_data.py              # 24 data pipeline tests
│   ├── test_tft.py               # 31 TFT component tests
│   ├── test_amra.py              # 28 AMRA tests
│   └── test_trading.py           # 27 trading environment tests
└── docs/
    └── research_log.md           # Architecture decisions + experiment log
```

---

## Setup

```powershell
# Windows
python -m venv .venv
.venv\Scripts\activate

pip install -e ".[dev]"
```

**Required packages**: `torch`, `yfinance`, `pandas`, `numpy`, `scikit-learn`, `scipy`, `gymnasium`

---

## Training

```powershell
# Quick end-to-end validation (< 5 minutes)
python experiments/run_experiment.py --quick

# Phase 1: Train TFT (~2-4h on CPU, <30min on GPU)
python -m src.training.phase1_prediction

# Phase 2: Train AMRA (~6-12h on CPU)
python -m src.training.phase2_amra

# Phase 3: Train Trading Agent (~4-8h on CPU)
python -m src.training.phase3_trading

# Full multi-seed experiment (paper Table 1, overnight)
python experiments/run_experiment.py --seeds 42 123 456 789 1024

# Ablation study (paper Table 2)
python experiments/ablation_study.py
```

---

## Testing

```powershell
$env:PYTHONPATH = "J:\Antigravity\stock market"

# Run all 160 unit + integration tests
python -m pytest tests/ -q

# Smoke test (13 module integration tests)
python tests/smoke_test.py
```

**Current test status: 160/160 passing.**

| Suite | Tests | Time |
|-------|-------|------|
| `test_indicators.py` | 51 | 0.5s |
| `test_data.py` | 24 | 0.3s |
| `test_tft.py` | 31 | 4s |
| `test_amra.py` | 28 | 3s |
| `test_trading.py` | 27 | 0.4s |
| `smoke_test.py` | 13 | 1s |

---

## Key Design Rules

1. **Temporal split mandatory**: Never shuffle financial time series. Train < Val < Test by timestamp.
2. **No data leakage**: Normalization statistics fit on training set only, applied to val/test.
3. **Every file begins with documentation**: Purpose, design decisions, dependencies, examples.
4. **Every important decision is justified**: Comments explain *why*, not just *what*.
5. **Decoupled training**: TFT → AMRA → Trading Agent trained sequentially (not jointly).

---

## Baselines

| Strategy | Sharpe | Notes |
|----------|--------|-------|
| Buy & Hold | ~0.85 | Strong in bull markets |
| MA(50/200) | ~0.42 | Golden Cross / Death Cross |
| MA(20/50) | ~0.55 | Shorter-term momentum |
| Mean Reversion | ~0.38 | Range-bound markets |
| Random Policy | ~0.10 | Statistical lower bound |
| **AMRL (ours)** | TBD | Train to find out |

---

## License

Research use only. Not for production trading.

---

## Citation

```bibtex
@article{amrl2026,
  title={Adaptive Market Representation Learning for Stock Market Prediction},
  author={},
  journal={IEEE Transactions on Neural Networks and Learning Systems},
  year={2026}
}
```
