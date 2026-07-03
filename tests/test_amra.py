"""
Unit Tests — AMRA Agent, Action Space, and Reward Function.

Tests cover:
    - AMRAActionSpace: dimensionality, encode/decode roundtrip, MACD constraint,
      default action validity, gate decoding
    - AMRAReward: component signs, EMA accumulation, reset behavior
    - AMRAAgent: state building, act() shapes, rollout storage, PPO update,
      checkpoint save/load

Design Notes:
    AMRA tests focus on CORRECTNESS of the reward signal — if the reward
    function is wrong, the entire framework produces garbage. These tests
    are therefore the most research-critical.
"""

import os
import tempfile
import numpy as np
import pytest
import torch


# ─── AMRAActionSpace Tests ────────────────────────────────────────────────────

class TestAMRAActionSpace:
    """Tests for the 11-dim AMRA action space."""

    def _make_space(self):
        from src.models.amra.action_space import AMRAActionSpace
        return AMRAActionSpace()

    def test_action_dim(self):
        """Action space must have exactly 11 dimensions."""
        space = self._make_space()
        assert space.action_dim == 11

    def test_num_indicator_params(self):
        """Must have 8 indicator parameter dimensions."""
        space = self._make_space()
        assert space.num_indicator_params == 8

    def test_num_gates(self):
        """Must have 3 feature gate dimensions."""
        space = self._make_space()
        assert space.num_gates == 3

    def test_default_action_in_range(self):
        """Default action must be in [0, 1] for all dimensions."""
        space = self._make_space()
        default = space.get_default_action()
        assert default.shape == (11,)
        assert np.all(default >= 0.0), "Default action must be >= 0"
        assert np.all(default <= 1.0), "Default action must be <= 1"

    def test_encode_decode_roundtrip(self):
        """Decode(encode(params)) must recover original params."""
        space = self._make_space()
        params = {
            "sma_window": 50, "ema_window": 100, "rsi_period": 14,
            "macd_fast": 12, "macd_slow": 26, "macd_signal": 9,
            "atr_window": 14, "bb_window": 20,
            "use_sentiment": 1.0, "use_macro": 0.0, "use_volume": 1.0,
        }
        encoded = space.encode(params)
        decoded = space.decode(encoded)

        assert abs(decoded["sma_window"] - 50) <= 2, f"SMA mismatch: {decoded['sma_window']}"
        assert abs(decoded["rsi_period"] - 14) <= 2, f"RSI mismatch: {decoded['rsi_period']}"

    def test_macd_constraint_enforced(self):
        """MACD fast must always be < slow after decode."""
        space = self._make_space()
        # Force fast > slow by setting fast=1.0, slow=0.0 in raw action
        action = np.zeros(11)
        action[3] = 1.0  # macd_fast → max (30)
        action[4] = 0.0  # macd_slow → min (15)
        decoded = space.decode(action)
        assert decoded["macd_fast"] < decoded["macd_slow"], \
            f"MACD constraint violated: fast={decoded['macd_fast']}, slow={decoded['macd_slow']}"

    def test_gate_binary_decoding(self):
        """Gate dimensions (>=0.5) should decode to 1.0, (<0.5) to 0.0."""
        space = self._make_space()
        action = np.full(11, 0.5)
        action[8] = 0.8  # use_sentiment > 0.5 → 1.0
        action[9] = 0.2  # use_macro < 0.5 → 0.0
        action[10] = 0.5  # use_volume = 0.5 → 1.0 (threshold is >= 0.5)

        decoded = space.decode(action)
        assert decoded["use_sentiment"] == 1.0
        assert decoded["use_macro"] == 0.0

    def test_decode_clamps_input(self):
        """decode() must handle out-of-range inputs gracefully."""
        space = self._make_space()
        action = np.array([1.5, -0.3] + [0.5] * 9)  # Two out-of-range values
        decoded = space.decode(action)
        # Should not raise, and values should be within valid parameter ranges
        assert decoded["sma_window"] <= 200
        assert decoded["sma_window"] >= 5

    def test_get_ranges_array(self):
        """Ranges must be arrays of zeros and ones."""
        space = self._make_space()
        low, high = space.get_ranges_array()
        assert low.shape == (11,)
        assert high.shape == (11,)
        assert np.all(low == 0.0)
        assert np.all(high == 1.0)

    def test_describe_returns_string(self):
        """describe() must return a non-empty string."""
        space = self._make_space()
        desc = space.describe()
        assert isinstance(desc, str)
        assert "sma_window" in desc
        assert len(desc) > 100


# ─── AMRAReward Tests ─────────────────────────────────────────────────────────

class TestAMRAReward:
    """Tests for the multi-component AMRA reward function."""

    def _make_reward(self, **kwargs):
        from src.models.amra.reward import AMRAReward
        return AMRAReward(**kwargs)

    def test_reward_dict_keys(self):
        """Reward must contain all expected keys."""
        reward = self._make_reward()
        action = np.random.rand(11)
        result = reward.compute(adaptive_error=0.02, baseline_error=0.05,
                                current_action=action)
        for key in ["total", "prediction", "smoothness", "stability", "improvement_ratio"]:
            assert key in result, f"Missing key: {key}"

    def test_better_prediction_higher_reward(self):
        """Lower adaptive_error relative to baseline → higher R_pred."""
        reward = self._make_reward(prediction_weight=1.0, smoothness_weight=0.0,
                                   stability_weight=0.0)
        action = np.zeros(11)
        # Good: adaptive beats baseline
        r_good = reward.compute(adaptive_error=0.01, baseline_error=0.10,
                                current_action=action)
        reward.reset()
        # Bad: adaptive worse than baseline
        r_bad = reward.compute(adaptive_error=0.15, baseline_error=0.10,
                               current_action=action)
        assert r_good["total"] > r_bad["total"], \
            "Better prediction must give higher reward"

    def test_smoothness_penalty_sign(self):
        """Smoothness penalty must be <= 0 (it's a penalty)."""
        reward = self._make_reward(prediction_weight=0.0, smoothness_weight=1.0,
                                   stability_weight=0.0)
        action1 = np.zeros(11)
        action2 = np.ones(11)  # Large change from action1
        # First call: no previous action
        r1 = reward.compute(0.05, 0.05, action1)
        # Second call: large change
        r2 = reward.compute(0.05, 0.05, action2)
        assert r2["smoothness"] <= 0, "Smoothness penalty must be <= 0"
        assert r2["smoothness"] < r1["smoothness"], \
            "Large change must produce larger (more negative) smoothness penalty"

    def test_stability_penalty_after_history(self):
        """Stability penalty must be <= 0 and appear after history builds up."""
        reward = self._make_reward(prediction_weight=0.0, smoothness_weight=0.0,
                                   stability_weight=1.0, stability_lookback=3)
        # Need 3+ steps before stability kicks in
        for i in range(3):
            r = reward.compute(0.05, 0.05, np.random.rand(11))
        # After 3 steps, stability should be non-zero
        assert r["stability"] <= 0, "Stability penalty must be <= 0"

    def test_improvement_ratio(self):
        """improvement_ratio = adaptive_error / baseline_error."""
        reward = self._make_reward()
        action = np.zeros(11)
        r = reward.compute(adaptive_error=0.04, baseline_error=0.08,
                           current_action=action)
        expected_ratio = 0.04 / 0.08
        assert abs(r["improvement_ratio"] - expected_ratio) < 0.01

    def test_reset_clears_history(self):
        """After reset(), smoothness penalty must reset (no previous action)."""
        reward = self._make_reward(smoothness_weight=1.0, prediction_weight=0.0,
                                   stability_weight=0.0)
        action = np.ones(11)
        reward.compute(0.05, 0.05, action)  # Set _previous_action = ones

        reward.reset()
        action2 = np.zeros(11)  # Large change from ones
        r = reward.compute(0.05, 0.05, action2)
        # After reset, no previous action → smoothness penalty should be 0.0
        assert r["smoothness"] == 0.0, \
            "Smoothness must be 0 after reset (no previous action)"

    def test_baseline_ema_stabilizes(self):
        """Baseline EMA must converge (not drift) over many steps."""
        reward = self._make_reward(baseline_error_ema_alpha=0.1)
        action = np.zeros(11)
        ema_values = []
        for _ in range(50):
            reward.compute(0.05, 0.05, action)
            ema_values.append(reward._baseline_error_ema)
        # EMA must stabilize (last few values should be close to 0.05)
        assert abs(ema_values[-1] - 0.05) < 0.01, \
            f"EMA should converge to 0.05, got {ema_values[-1]}"

    def test_handles_zero_baseline(self):
        """Must not divide by zero when baseline_error = 0."""
        reward = self._make_reward()
        action = np.zeros(11)
        # Should not raise
        r = reward.compute(adaptive_error=0.0, baseline_error=0.0,
                           current_action=action)
        assert np.isfinite(r["total"]), "Reward must be finite even with zero baseline"


# ─── AMRAAgent Tests ──────────────────────────────────────────────────────────

class TestAMRAAgent:
    """Tests for the full AMRA agent."""

    def _make_agent(self, state_dim=32):
        from src.models.amra.agent import AMRAAgent
        return AMRAAgent(
            state_dim=state_dim,
            hidden_dims=[64, 64],
            num_epochs=2,
            batch_size=8,
        )

    def test_full_state_dim(self):
        """Full state dim must be state_dim + 11 (action) + 1 (error)."""
        agent = self._make_agent(state_dim=32)
        assert agent.full_state_dim == 32 + 11 + 1  # = 44

    def test_build_state_shape(self):
        """build_state() must produce vector of shape (full_state_dim,)."""
        agent = self._make_agent(state_dim=32)
        embedding = np.random.randn(32).astype(np.float32)
        state = agent.build_state(embedding)
        assert state.shape == (44,), f"State shape: {state.shape}"

    def test_act_shapes(self):
        """act() must return (action(11,), log_prob(scalar), value(scalar))."""
        agent = self._make_agent(state_dim=32)
        embedding = np.random.randn(32).astype(np.float32)
        state = agent.build_state(embedding)
        action, log_prob, value = agent.act(state)
        assert action.shape == (11,), f"Action shape: {action.shape}"
        assert np.isscalar(log_prob) or isinstance(log_prob, float)
        assert np.isscalar(value) or isinstance(value, float)

    def test_action_in_range(self):
        """Policy actions must be in [0, 1] (sigmoid output)."""
        agent = self._make_agent(state_dim=32)
        for _ in range(10):
            embedding = np.random.randn(32).astype(np.float32)
            state = agent.build_state(embedding)
            action, _, _ = agent.act(state)
            assert np.all(action >= 0.0), "Action must be >= 0"
            assert np.all(action <= 1.0), "Action must be <= 1"

    def test_decode_action_returns_feature_config(self):
        """decode_action() must return a FeatureConfig."""
        from src.indicators.generator import FeatureConfig
        agent = self._make_agent(state_dim=32)
        embedding = np.random.randn(32).astype(np.float32)
        state = agent.build_state(embedding)
        action, _, _ = agent.act(state)
        config = agent.decode_action(action)
        assert isinstance(config, FeatureConfig)
        assert hasattr(config, "sma_window")
        assert hasattr(config, "rsi_period")

    def test_store_and_update(self):
        """Full rollout: store N transitions then PPO update must return metrics."""
        agent = self._make_agent(state_dim=32)
        n_steps = 20
        for i in range(n_steps):
            emb = np.random.randn(32).astype(np.float32)
            state = agent.build_state(emb)
            action, log_prob, value = agent.act(state)
            reward_info = agent.compute_reward(
                adaptive_error=np.random.rand() * 0.1,
                baseline_error=0.05,
                current_action=action,
            )
            agent.store_transition(state, action, log_prob,
                                   reward_info["total"], value, i == n_steps - 1)

        metrics = agent.update()
        assert "policy_loss" in metrics
        assert "value_loss" in metrics
        assert "improvement_ratio_mean" in metrics
        assert np.isfinite(metrics["policy_loss"])

    def test_reset_episode(self):
        """reset_episode() must clear internal state without error."""
        agent = self._make_agent(state_dim=32)
        emb = np.random.randn(32).astype(np.float32)
        state = agent.build_state(emb)
        action, log_prob, value = agent.act(state)
        agent.store_transition(state, action, log_prob, 0.1, value, False)
        agent.reset_episode()
        # After reset, internal lists should be clear
        assert len(agent._episode_rewards) == 0

    def test_save_load_roundtrip(self):
        """save() then load() must produce identical outputs."""
        agent = self._make_agent(state_dim=32)
        emb = np.random.randn(32).astype(np.float32)
        state = agent.build_state(emb)

        # Record output before save
        agent.policy.eval()
        action_before, _, _ = agent.act(state, deterministic=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "amra.pt")
            agent.save(ckpt_path)

            # Load into new agent
            agent2 = self._make_agent(state_dim=32)
            agent2.load(ckpt_path)
            agent2.policy.eval()
            action_after, _, _ = agent2.act(state, deterministic=True)

        np.testing.assert_allclose(action_before, action_after, atol=1e-5,
                                   err_msg="Loaded policy must produce same actions")

    def test_deterministic_vs_stochastic(self):
        """Deterministic act() must produce the same action twice."""
        agent = self._make_agent(state_dim=32)
        emb = np.random.randn(32).astype(np.float32)
        state = agent.build_state(emb)
        a1, _, _ = agent.act(state, deterministic=True)
        a2, _, _ = agent.act(state, deterministic=True)
        np.testing.assert_allclose(a1, a2, atol=1e-6,
                                   err_msg="Deterministic act must be identical")

    def test_get_action_stats(self):
        """get_action_stats() must return expected keys."""
        agent = self._make_agent(state_dim=32)
        for _ in range(5):
            emb = np.random.randn(32).astype(np.float32)
            state = agent.build_state(emb)
            action, log_prob, value = agent.act(state)
            agent.store_transition(state, action, log_prob, 0.1, value, False)

        stats = agent.get_action_stats()
        assert "sma_window_mean" in stats
        assert "rsi_period_mean" in stats
        assert "sma_window_std" in stats
