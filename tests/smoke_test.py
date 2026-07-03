"""Expanded smoke test for all AMRL framework modules."""
import sys
import numpy as np
import torch

def run_test(name, fn):
    """Run a test and report result."""
    try:
        fn()
        print(f"  [PASS] {name}")
        return True
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        return False

results = []

print("=" * 60)
print("AMRL Framework — Full Module Smoke Test")
print("=" * 60)

# ── 1. Indicators ──
print("\n1. Technical Indicators")
def test_indicators():
    from src.indicators.generator import AdaptiveIndicatorGenerator, FeatureConfig
    gen = AdaptiveIndicatorGenerator()
    np.random.seed(42)
    T = 300
    close = 100 + np.cumsum(np.random.randn(T) * 0.5)
    high = close + np.abs(np.random.randn(T) * 0.3)
    low = close - np.abs(np.random.randn(T) * 0.3)
    ohlcv = {"open": close, "high": high, "low": low, "close": close, "volume": np.random.rand(T)*1000}
    features, names = gen.compute_default(ohlcv)
    assert features.shape == (300, 10), f"Bad shape: {features.shape}"
    config_vec = np.random.rand(11)
    features2, _ = gen.compute_adaptive(ohlcv, config_vec)
    assert features2.shape == (300, 10)
results.append(run_test("AdaptiveIndicatorGenerator", test_indicators))

# ── 2. Data Pipeline ──
print("\n2. Data Pipeline")
def test_preprocessor():
    import pandas as pd
    from src.data.preprocessor import DataPreprocessor
    dates = pd.date_range("2020-01-01", periods=500, freq="B")
    df = pd.DataFrame({
        "Open": np.cumsum(np.random.randn(500)) + 100,
        "High": np.cumsum(np.random.randn(500)) + 101,
        "Low": np.cumsum(np.random.randn(500)) + 99,
        "Close": np.cumsum(np.random.randn(500)) + 100,
        "Volume": np.random.randint(1000, 10000, 500).astype(float),
    }, index=dates)
    pp = DataPreprocessor(normalization="zscore")
    splits = pp.preprocess(df)
    assert "train" in splits
    assert "val" in splits
    assert "test" in splits
    assert len(splits["train"]) > len(splits["val"])
    # Inverse transform
    sample = splits["train"].values[:5]
    recovered = pp.inverse_transform(sample)
    assert recovered.shape == sample.shape
results.append(run_test("DataPreprocessor", test_preprocessor))

def test_dataset():
    from src.data.dataset import TimeSeriesDataset
    data = np.random.randn(200, 10).astype(np.float32)
    ds = TimeSeriesDataset(data, lookback_window=20, forecast_horizon=5, target_columns=[0])
    x, y = ds[0]
    assert x.shape == torch.Size([20, 10])
    assert y.shape == torch.Size([5, 1])
    assert len(ds) > 100
results.append(run_test("TimeSeriesDataset", test_dataset))

# ── 3. Market Encoder ──
print("\n3. Market Encoder (Level 0)")
def test_encoder():
    from src.models.market_encoder import MarketEncoder
    enc = MarketEncoder(d_model=64, price_dim=5, volume_dim=1, macro_dim=4)
    prices = torch.randn(4, 5)
    volume = torch.randn(4, 1)
    macro = torch.randn(4, 4)
    emb = enc(prices, volume, macro)
    assert emb.shape == torch.Size([4, 64])
    loss = emb.sum()
    loss.backward()
results.append(run_test("MarketEncoder", test_encoder))

# ── 4. TFT ──
print("\n4. Temporal Fusion Transformer (Level 2)")
def test_tft():
    from src.models.prediction.tft import TemporalFusionTransformer, QuantileLoss
    tft = TemporalFusionTransformer(num_features=10, d_model=32, n_heads=4, forecast_horizon=5)
    x = torch.randn(3, 60, 10)
    out = tft(x)
    assert out["predictions"].shape == torch.Size([3, 5, 3])
    assert out["attention"].shape == torch.Size([3, 60, 60])
    assert out["variable_importance"].shape == torch.Size([3, 60, 10])
    point = tft.predict_point(x)
    assert point.shape == torch.Size([3, 5, 1])
    loss_fn = QuantileLoss()
    loss = loss_fn(out["predictions"], torch.randn(3, 5, 1))
    loss.backward()
results.append(run_test("TFT + QuantileLoss", test_tft))

# ── 5. PPO ──
print("\n5. PPO (Reinforcement Learning)")
def test_ppo():
    from src.training.ppo import ContinuousPolicy, ValueNetwork, PPOTrainer, RolloutBuffer
    policy = ContinuousPolicy(state_dim=32, action_dim=11)
    value = ValueNetwork(state_dim=32)
    trainer = PPOTrainer(policy, value, num_epochs=2, batch_size=8)
    rollout = RolloutBuffer(
        states=torch.randn(32, 32), actions=torch.randn(32, 11),
        log_probs=torch.randn(32), rewards=torch.randn(32),
        values=torch.randn(32), dones=torch.zeros(32),
    )
    rollout.compute_gae(0.0)
    metrics = trainer.update(rollout)
    assert "policy_loss" in metrics
    assert "value_loss" in metrics
results.append(run_test("PPO (Policy + Value + Trainer)", test_ppo))

# ── 6. AMRA ──
print("\n6. AMRA Agent (Level 1)")
def test_amra_action_space():
    from src.models.amra.action_space import AMRAActionSpace
    space = AMRAActionSpace()
    assert space.action_dim == 11
    default = space.get_default_action()
    assert default.shape == (11,)
    assert np.all(default >= 0) and np.all(default <= 1)
    decoded = space.decode(default)
    assert "sma_window" in decoded
    assert decoded["macd_fast"] < decoded["macd_slow"]
results.append(run_test("AMRAActionSpace", test_amra_action_space))

def test_amra_reward():
    from src.models.amra.reward import AMRAReward
    reward = AMRAReward()
    result = reward.compute(
        adaptive_error=0.02, baseline_error=0.05,
        current_action=np.random.rand(11),
    )
    assert "total" in result
    assert "prediction" in result
    assert "smoothness" in result
    assert result["improvement_ratio"] < 1.0  # Adaptive is better
results.append(run_test("AMRAReward", test_amra_reward))

def test_amra_agent():
    from src.models.amra.agent import AMRAAgent
    agent = AMRAAgent(state_dim=64)
    market_emb = np.random.randn(64).astype(np.float32)
    state = agent.build_state(market_emb)
    assert state.shape == (64 + 11 + 1,)
    action, log_prob, value = agent.act(state)
    assert action.shape == (11,)
    config = agent.decode_action(action)
    assert hasattr(config, "sma_window")
    # Test rollout
    reward_info = agent.compute_reward(0.02, 0.05, action)
    agent.store_transition(state, action, log_prob, reward_info["total"], value, False)
    # Store enough transitions for update
    for _ in range(31):
        s = agent.build_state(np.random.randn(64).astype(np.float32))
        a, lp, v = agent.act(s)
        ri = agent.compute_reward(np.random.rand() * 0.1, 0.05, a)
        agent.store_transition(s, a, lp, ri["total"], v, False)
    metrics = agent.update()
    assert "policy_loss" in metrics
    assert "improvement_ratio_mean" in metrics
results.append(run_test("AMRAAgent (full cycle)", test_amra_agent))

# ── 7. Environment ──
print("\n7. Trading Environment")
def test_broker():
    from src.environment.broker import Broker
    broker = Broker(transaction_cost=0.001, base_slippage=0.0005)
    exec_ = broker.execute_order(100.0, direction=1, shares=100, avg_volume=10000)
    assert exec_.executed_price > 100.0  # Slippage for buy
    assert exec_.transaction_cost > 0
    assert broker.num_trades == 1
results.append(run_test("Broker", test_broker))

def test_portfolio():
    from src.environment.portfolio import Portfolio
    pf = Portfolio(initial_capital=100000)
    pf.update_price(150.0)
    exec_ = pf.execute_trade(direction=1, fraction=0.5, price=150.0)
    assert exec_ is not None
    assert pf.shares > 0
    assert pf.cash < 100000
    state = pf.get_state()
    assert "portfolio_value" in state
    assert "max_drawdown" in state
results.append(run_test("Portfolio", test_portfolio))

def test_reward_engine():
    from src.environment.reward_engine import TradingRewardEngine
    engine = TradingRewardEngine()
    r = engine.compute(
        portfolio_value=105000, prev_portfolio_value=100000,
        transaction_cost=50, max_drawdown=0.05,
    )
    assert "total" in r
    assert r["pnl"] > 0  # Portfolio went up
results.append(run_test("TradingRewardEngine", test_reward_engine))

# ── 8. Evaluation ──
print("\n8. Evaluation Metrics")
def test_metrics():
    from src.evaluation.prediction_metrics import PredictionMetrics, TradingMetrics
    preds = np.array([100, 102, 104, 103, 105])
    actuals = np.array([101, 103, 103, 104, 106])
    pm = PredictionMetrics.compute(preds, actuals)
    assert "mae" in pm and pm["mae"] > 0
    assert "direction_accuracy" in pm
    # Trading metrics
    values = [100000, 101000, 102000, 101500, 103000, 104000]
    tm = TradingMetrics.compute(values)
    assert "sharpe_ratio" in tm
    assert "max_drawdown" in tm
    assert tm["total_return"] > 0
results.append(run_test("Prediction + Trading Metrics", test_metrics))

# ── Summary ──
print("\n" + "=" * 60)
passed = sum(results)
total = len(results)
if passed == total:
    print(f"ALL {total} TESTS PASSED! [OK]")
else:
    print(f"{passed}/{total} TESTS PASSED ({total - passed} FAILED)")
    sys.exit(1)
print("=" * 60)
