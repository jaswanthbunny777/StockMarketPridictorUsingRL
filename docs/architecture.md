# AMRL Framework — Detailed Architecture Documentation

## Overview

The Adaptive Market Representation Learning (AMRL) framework is a **4-level hierarchical system**
for stock market prediction. Each level learns a different aspect of the problem:

```
Level 0: WHAT is the current market state?    → Market Encoder
Level 1: WHICH indicators best describe it?   → AMRA (meta-RL)
Level 2: WHAT will prices do?                 → TFT prediction
Level 3: HOW should we trade?                 → Trading Agent
```

The key insight is that these four questions have **different optimization horizons** and
**different reward signals**, which is why they are trained separately (decoupled).

---

## Level 0: Market Encoder

**File**: [`src/models/market_encoder.py`](../src/models/market_encoder.py)

**Purpose**: Convert raw OHLCV data into a dense, fixed-size embedding that captures
the current market state. This embedding is the "observation" that the AMRA agent acts upon.

**Architecture**:
```
OHLCV (5) ──► PriceProjection (Linear → LayerNorm → GELU) ──► price_emb (64d)
Volume (1) ──► VolumeProjection (Linear → LayerNorm → GELU) ──► vol_emb (32d)
Macro  (4) ──► MacroProjection  (Linear → LayerNorm → GELU) ──► mac_emb (32d)
                                                                     │
                                              ┌──────────────────────┘
                                              ▼
                              Fusion (Concat → Linear → LayerNorm) → d_model
```

**Hyperparameters** (from `configs/default.yaml`):
| Param | Default | Meaning |
|-------|---------|---------|
| `d_model` | 64 | Output embedding dimension |
| `price_dim` | 5 | OHLCV features |
| `volume_dim` | 1 | Log volume |
| `macro_dim` | 4 | Macro features (if available) |
| `dropout` | 0.1 | Dropout rate |

---

## Level 1: AMRA — Adaptive Market Representation Agent

**Files**:
- [`src/models/amra/action_space.py`](../src/models/amra/action_space.py)
- [`src/models/amra/reward.py`](../src/models/amra/reward.py)
- [`src/models/amra/agent.py`](../src/models/amra/agent.py)

**Purpose**: Learn which indicator parameters (e.g., SMA window = 37, RSI period = 21)
best describe the current market state, as measured by TFT prediction quality.

### Action Space (11-dimensional, continuous in [0, 1])

Each dimension of the 11-dim action vector corresponds to one indicator parameter.
The policy outputs values in [0, 1] which are linearly rescaled to physical ranges:

| Dim | Parameter | Range | Default |
|-----|-----------|-------|---------|
| 0 | `sma_window` | [5, 200] | 50 |
| 1 | `ema_window` | [5, 200] | 200 |
| 2 | `rsi_period` | [5, 50] | 14 |
| 3 | `macd_fast` | [5, 30] | 12 |
| 4 | `macd_slow` | [15, 60] | 26 |
| 5 | `macd_signal` | [3, 20] | 9 |
| 6 | `atr_window` | [5, 50] | 14 |
| 7 | `bb_window` | [5, 50] | 20 |
| 8 | `use_sentiment` | {0, 1} | 0 |
| 9 | `use_macro` | {0, 1} | 0 |
| 10 | `use_volume` | {0, 1} | 1 |

**MACD Constraint**: `macd_fast` is always decoded to be strictly less than `macd_slow`.
This is enforced at decode time, not by the policy (avoiding constrained policy gradient).

### Reward Function

```
R_total = α · R_pred + β · R_smooth + γ · R_stable

R_pred   = 1 - (adaptive_MAE / baseline_EMA_MAE)
         → Positive when AMRA beats the fixed-indicator baseline
         → Negative when AMRA is worse than the baseline

R_smooth = -||a_t - a_{t-1}||_1  (L1 norm of parameter changes)
         → Penalizes large jumps in indicator parameters between steps

R_stable = -std(a_{t-K:t})       (variance of recent K actions)
         → Penalizes instability over recent history
```

**Baseline EMA**: The baseline error uses an Exponential Moving Average (not a rolling window)
to track the "typical" fixed-indicator performance. This is crucial:
- A rolling window would require future data at evaluation time (look-ahead bias)
- The EMA adapts gradually, tracking regime changes without leaking future information

**Default weights** (from `AMRARewardConfig`):
- `α = 1.0` (prediction improvement dominates)
- `β = 0.1` (light smoothness regularization)
- `γ = 0.05` (minimal stability penalty)

### Policy Architecture

The AMRA policy is a **continuous action PPO** with:
- Input: `[market_embedding | prev_action | baseline_error]` → `(d_model + 11 + 1)` = 76-dim
- Hidden: `[256, 256, 128]` with GELU activations
- Output: mean vector `(11,)` passed through **sigmoid** to ensure [0, 1] outputs
- Exploration: Gaussian noise with learned log-std

The sigmoid output is key: it naturally constrains all actions to [0, 1] without
clipping (which would cause gradient vanishing at boundaries).

---

## Level 2: Temporal Fusion Transformer

**Files**:
- [`src/models/prediction/grn.py`](../src/models/prediction/grn.py) — Gated Residual Network
- [`src/models/prediction/variable_selection.py`](../src/models/prediction/variable_selection.py) — VSN
- [`src/models/prediction/attention.py`](../src/models/prediction/attention.py) — Interpretable MHA
- [`src/models/prediction/tft.py`](../src/models/prediction/tft.py) — Full TFT

**Purpose**: Given a lookback window of adaptive indicator features, predict the next
5 days of price movements with uncertainty quantification (quantile regression).

### Architecture Flow

```
Input: (B, T, num_features)
         │
         ▼
Variable Selection Network ──► importance weights per feature (interpretable)
         │
         ▼
LSTM Encoder (2 layers, d_model) ──► sequential representation
         │
         ▼
Interpretable Multi-Head Attention ──► long-range dependencies + attention weights
         │
         ▼
Position-wise GRN (feedforward)
         │
         ▼
Quantile projection: (B, horizon, 3) → q10, q50, q90
```

### Key Components

**Gated Residual Network (GRN)**:
```
output = LayerNorm(skip(x) + GLU(ELU(Linear(x))))
```
The GLU gate learns which information to pass through, suppressing noise.
Used throughout TFT for all feedforward transformations.

**Quantile Loss (Pinball Loss)**:
```
QL(q, y, ŷ) = max(q · (y - ŷ), (q - 1) · (y - ŷ))
L = mean over q ∈ {0.1, 0.5, 0.9}
```
Training with quantile loss gives us **uncertainty bands** (q10 to q90) around the q50
point forecast. This enables risk-aware trading decisions.

### Hyperparameters

| Param | Default | Meaning |
|-------|---------|---------|
| `d_model` | 64 | Hidden dimension |
| `n_heads` | 4 | Attention heads |
| `num_lstm_layers` | 1 | LSTM encoder depth |
| `forecast_horizon` | 5 | Days to forecast |
| `quantiles` | [0.1, 0.5, 0.9] | Output quantiles |
| `dropout` | 0.1 | Dropout |

---

## Level 3: Trading Agent + Environment

**Files**:
- [`src/environment/broker.py`](../src/environment/broker.py) — Execution model
- [`src/environment/portfolio.py`](../src/environment/portfolio.py) — Portfolio simulator
- [`src/environment/reward_engine.py`](../src/environment/reward_engine.py) — Reward
- [`src/environment/market_env.py`](../src/environment/market_env.py) — Gymnasium env
- [`src/models/trading/agent.py`](../src/models/trading/agent.py) — PPO trading agent

**Purpose**: Given the full pipeline output (encoding + adaptive features + TFT forecasts),
make buy/sell/hold decisions to maximize risk-adjusted returns.

### Observation Space

```
obs = [
    market_embedding        (d_model = 64 dims)
    adaptive_indicators     (10 dims: SMA, EMA, RSI, MACD×3, ATR, BB×2)
    tft_predictions         (forecast_horizon × 3 quantiles = 15 dims)
    portfolio_state         (5 dims: position%, PnL, drawdown, cash_ratio, n_trades)
    time_features           (2 dims: day_of_week, month_of_year)
]
Total: 64 + 10 + 15 + 5 + 2 = 96 dims
```

### Action Space

2-dimensional continuous action in [0, 1]:
- `action[0]`: **Direction** — [0, 0.4) = sell, [0.4, 0.6) = hold, [0.6, 1.0] = buy
- `action[1]`: **Size** — fraction of portfolio to trade (0=nothing, 1=full position)

### Slippage Model

```python
slippage = base_slippage × (1 + 5 × (order_shares / avg_volume))
```

Linear market impact: appropriate for order sizes < 1% of daily volume (our default).
Larger orders should use square-root impact models (out of scope for this paper).

### Multi-Objective Reward

```
R = α·R_pnl + β·R_sharpe + γ·R_drawdown + δ·R_cost

R_pnl      = (portfolio_value / prev_value - 1)  # Percentage return
R_sharpe   = rolling Sharpe of recent returns      # Risk adjustment
R_drawdown = -max(0, drawdown - threshold)         # Drawdown penalty
R_cost     = -transaction_cost                     # Cost penalty
```

**Default weights**: `α=1.0, β=0.5, γ=0.3, δ=0.2`

---

## Training Protocol

### Phase 1: TFT Training (Supervised)

1. Download OHLCV data, apply temporal split (70/15/15)
2. Compute fixed indicators (SMA=50, EMA=200, RSI=14, ...)
3. Train TFT with quantile loss on the training set
4. Evaluate on validation set, apply early stopping (patience=20)
5. **Freeze** TFT weights → `checkpoints/tft_best.pt`

### Phase 2: AMRA Training (Meta-RL)

1. Load frozen TFT from Phase 1
2. For each episode (randomly sampled training segment):
   - For each time step:
     a. Compute market embedding (Level 0 encoder)
     b. AMRA selects indicator config (11-dim action)
     c. Compute indicators with AMRA config AND fixed config
     d. Feed both to frozen TFT → get `adaptive_error` and `baseline_error`
     e. Compute AMRA reward: `R = f(adaptive_error, baseline_error)`
     f. Store transition
   - PPO update every 64 steps
3. Save best AMRA → `checkpoints/amra_best.pt`

### Phase 3: Trading Agent Training (RL)

1. Load frozen TFT (Phase 1) + frozen AMRA (Phase 2)
2. Build training environment (covers training period)
3. Build validation environment (covers validation period)
4. Train Trading Agent with PPO on training environment
5. Evaluate on validation environment every 20 episodes
6. Final test on held-out test period
7. Compare vs. baselines (Buy&Hold, MA Crossover)

---

## Data Pipeline

### Temporal Split (Mandatory, No Exceptions)

```
2010-01-01 ──────────────────────────────────── 2024-12-31
│                    │             │                      │
└────── TRAIN 70% ───┘─── VAL 15% ┘──── TEST 15% ────────┘
```

**Rule**: Val and test periods must be temporally AFTER training. No random shuffling.

### Normalization (No Leakage)

```python
# CORRECT (no leakage):
stats = compute_stats(train_data)           # fit on train ONLY
normalized_train = apply_stats(train_data, stats)
normalized_val   = apply_stats(val_data, stats)   # use TRAIN stats
normalized_test  = apply_stats(test_data, stats)  # use TRAIN stats

# WRONG (leakage):
stats = compute_stats(all_data)             # NEVER do this
```

---

## Evaluation Protocol

### Paper Metrics

| Metric | Formula | Good Direction |
|--------|---------|---------------|
| MAE | mean|ŷ - y| | ↓ lower |
| RMSE | √(mean(ŷ-y)²) | ↓ lower |
| Dir. Accuracy | % correct sign(Δprice) | ↑ higher |
| Sharpe Ratio | μ_r / σ_r × √252 | ↑ higher |
| Sortino Ratio | μ_r / σ_downside × √252 | ↑ higher |
| Max Drawdown | max((peak-trough)/peak) | ↓ lower |
| Calmar Ratio | annual_return / max_DD | ↑ higher |
| Win Rate | % profitable days | ↑ higher |

### Multi-Seed Protocol

All results are reported as **mean ± std** over 5 random seeds: {42, 123, 456, 789, 1024}.
This gives confidence intervals and demonstrates robustness.

### Ablation Study

| Variant | Level 0 | Level 1 (AMRA) | Level 2 | Level 3 |
|---------|---------|----------------|---------|---------|
| **Full AMRL** | ✓ | ✓ | TFT | ✓ |
| A1 (No AMRA) | ✓ | Fixed params | TFT | ✓ |
| A2 (No Encoder) | Raw | ✓ | TFT | ✓ |
| A3 (LSTM) | ✓ | ✓ | LSTM | ✓ |
| A4 (Rule-Based) | ✓ | ✓ | TFT | MA rule |

---

## File Dependency Graph

```
configs/default.yaml
        │
        ▼
src/utils/config.py ──────────────────────────────────────┐
        │                                                  │
        ▼                                                  │
src/data/downloader.py → src/data/preprocessor.py → src/data/dataset.py
                                                           │
                                                           ▼
src/indicators/generator.py ←────────────────────────────┘
        │
        ▼
src/models/market_encoder.py
        │
        ▼
src/models/amra/ (action_space, reward, agent)
        │
        ▼
src/models/prediction/ (grn, vsn, attention, tft)
        │
        ▼
src/environment/ (broker, portfolio, reward_engine, market_env)
        │
        ▼
src/models/trading/agent.py
        │
        ▼
src/training/ (phase1, phase2, phase3)
        │
        ▼
src/evaluation/ (metrics, backtester, baselines)
        │
        ▼
experiments/ (run_experiment, ablation_study)
```
