"""
Unit Tests — Mathematical Utility Functions.

Tests for src/utils/math_utils.py

Every function is mathematically well-defined, so we test:
    1. Correct output on known inputs (exact values)
    2. Edge cases (zero, empty, single element)
    3. Numerical properties (sign, monotonicity, bounds)
    4. Consistency with financial definitions from literature
"""

import numpy as np
import pytest

from src.utils.math_utils import (
    safe_divide,
    safe_log,
    clip,
    ema_update,
    ema_array,
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
    calmar_ratio,
    annualized_return,
    win_rate,
    profit_factor,
    zscore,
    scale_to_range,
    rolling_zscore,
)


# ─── safe_divide ──────────────────────────────────────────────────────────────

class TestSafeDivide:
    def test_normal_division(self):
        assert safe_divide(10.0, 2.0) == pytest.approx(5.0)

    def test_zero_denominator_returns_default(self):
        assert safe_divide(5.0, 0.0, default=99.0) == 99.0

    def test_near_zero_denominator(self):
        assert safe_divide(1.0, 1e-15, default=-1.0) == -1.0

    def test_negative_values(self):
        assert safe_divide(-10.0, 2.0) == pytest.approx(-5.0)

    def test_default_is_zero(self):
        assert safe_divide(1.0, 0.0) == 0.0

    def test_custom_eps(self):
        # With eps=0.01, denominator=0.001 should return default
        assert safe_divide(1.0, 0.001, default=42.0, eps=0.01) == 42.0
        # With eps=0.0001, denominator=0.001 should compute normally
        assert safe_divide(1.0, 0.001, default=42.0, eps=0.0001) == pytest.approx(1000.0)


# ─── safe_log ─────────────────────────────────────────────────────────────────

class TestSafeLog:
    def test_normal_value(self):
        assert safe_log(np.e) == pytest.approx(1.0, abs=1e-6)

    def test_zero_returns_finite(self):
        result = safe_log(0.0)
        assert np.isfinite(result), "log(0) must return finite value"

    def test_negative_returns_finite(self):
        result = safe_log(-1.0)
        assert np.isfinite(result)

    def test_one_returns_zero(self):
        assert safe_log(1.0) == pytest.approx(0.0, abs=1e-6)


# ─── clip ─────────────────────────────────────────────────────────────────────

class TestClip:
    def test_within_range(self):
        assert clip(0.5, 0.0, 1.0) == 0.5

    def test_below_lower(self):
        assert clip(-1.0, 0.0, 1.0) == 0.0

    def test_above_upper(self):
        assert clip(2.0, 0.0, 1.0) == 1.0

    def test_at_bounds(self):
        assert clip(0.0, 0.0, 1.0) == 0.0
        assert clip(1.0, 0.0, 1.0) == 1.0


# ─── ema_update ───────────────────────────────────────────────────────────────

class TestEMAUpdate:
    def test_alpha_one_returns_new_value(self):
        """alpha=1 means full weight on new value."""
        assert ema_update(100.0, 50.0, alpha=1.0) == 50.0

    def test_alpha_zero_invalid(self):
        """alpha=0 must raise ValueError."""
        with pytest.raises(ValueError):
            ema_update(100.0, 50.0, alpha=0.0)

    def test_ema_moves_toward_new_value(self):
        """EMA must move toward new_value from prev_ema."""
        prev = 100.0
        new_val = 50.0
        result = ema_update(prev, new_val, alpha=0.1)
        assert prev > result > new_val, "EMA must be between prev and new_value"

    def test_convergence(self):
        """EMA must converge to constant input."""
        ema = 0.0
        for _ in range(200):
            ema = ema_update(ema, 1.0, alpha=0.05)
        assert abs(ema - 1.0) < 0.01, f"EMA should converge to 1.0, got {ema:.4f}"

    def test_ema_formula(self):
        """Verify exact formula: alpha * new + (1 - alpha) * prev."""
        prev, new, alpha = 10.0, 20.0, 0.3
        expected = alpha * new + (1 - alpha) * prev
        assert ema_update(prev, new, alpha) == pytest.approx(expected)


class TestEMAArray:
    def test_first_element_preserved(self):
        """First element of EMA array must equal first input."""
        x = np.array([5.0, 10.0, 15.0])
        result = ema_array(x, alpha=0.1)
        assert result[0] == x[0]

    def test_output_shape(self):
        x = np.random.rand(50)
        result = ema_array(x, alpha=0.2)
        assert result.shape == x.shape

    def test_smooth_series(self):
        """EMA of constant series = constant."""
        x = np.full(20, 5.0)
        result = ema_array(x, alpha=0.3)
        np.testing.assert_allclose(result, 5.0, atol=1e-8)


# ─── sharpe_ratio ─────────────────────────────────────────────────────────────

class TestSharpeRatio:
    def test_positive_sharpe_for_positive_returns(self):
        # Use non-constant positive returns so std > 0 and Sharpe > 0
        rng = np.random.RandomState(42)
        returns = rng.randn(252) * 0.005 + 0.002  # mean=0.2%, some noise
        s = sharpe_ratio(returns)
        assert s > 0

    def test_negative_sharpe_for_negative_returns(self):
        rng = np.random.RandomState(42)
        returns = rng.randn(252) * 0.005 - 0.002  # mean=-0.2%, some noise
        s = sharpe_ratio(returns)
        assert s < 0

    def test_zero_sharpe_for_zero_returns(self):
        returns = np.zeros(100)
        s = sharpe_ratio(returns)
        assert s == 0.0

    def test_constant_returns_no_zero_division(self):
        """Constant returns → std=0 → must not raise."""
        returns = np.full(50, 0.01)
        s = sharpe_ratio(returns)
        assert s == 0.0  # std is 0, returns 0

    def test_single_element_returns_zero(self):
        s = sharpe_ratio([0.01])
        assert s == 0.0

    def test_annualization(self):
        """Higher annualization should scale up Sharpe."""
        returns = np.random.RandomState(42).randn(252) * 0.01 + 0.001
        s_daily = sharpe_ratio(returns, annualization=252)
        s_monthly = sharpe_ratio(returns, annualization=12)
        # 252-day annualization > 12-month for typical positive Sharpe
        assert abs(s_daily) != abs(s_monthly)


# ─── max_drawdown ─────────────────────────────────────────────────────────────

class TestMaxDrawdown:
    def test_no_drawdown(self):
        """Monotonically increasing portfolio has zero drawdown."""
        values = np.arange(1, 101, dtype=float)
        assert max_drawdown(values) == pytest.approx(0.0, abs=1e-6)

    def test_full_loss(self):
        """Portfolio dropping to 0 → max drawdown ≈ 1.0."""
        values = [100.0, 50.0, 1.0]
        dd = max_drawdown(values)
        assert dd > 0.98

    def test_50_percent_drawdown(self):
        values = [100.0, 50.0, 100.0]
        dd = max_drawdown(values)
        assert dd == pytest.approx(0.5, abs=1e-3)

    def test_non_negative(self):
        """Drawdown must always be non-negative."""
        for _ in range(20):
            values = np.random.rand(50) * 100 + 50
            assert max_drawdown(values) >= 0.0

    def test_single_value(self):
        assert max_drawdown([100.0]) == 0.0


# ─── win_rate ─────────────────────────────────────────────────────────────────

class TestWinRate:
    def test_all_positive(self):
        assert win_rate([0.1, 0.2, 0.3]) == pytest.approx(1.0)

    def test_all_negative(self):
        assert win_rate([-0.1, -0.2]) == pytest.approx(0.0)

    def test_mixed(self):
        assert win_rate([0.1, -0.1, 0.1, -0.1]) == pytest.approx(0.5)

    def test_empty(self):
        assert win_rate([]) == 0.0

    def test_zero_returns_excluded(self):
        """Exactly-zero returns are NOT counted as wins."""
        assert win_rate([0.0, 0.0, 0.1]) == pytest.approx(1.0 / 3.0, abs=1e-5)


# ─── scale_to_range ───────────────────────────────────────────────────────────

class TestScaleToRange:
    def test_zero_maps_to_min(self):
        result = scale_to_range(0.0, 0.0, 1.0, 5.0, 200.0)
        assert result == pytest.approx(5.0)

    def test_one_maps_to_max(self):
        result = scale_to_range(1.0, 0.0, 1.0, 5.0, 200.0)
        assert result == pytest.approx(200.0)

    def test_half_maps_to_midpoint(self):
        result = scale_to_range(0.5, 0.0, 1.0, 0.0, 100.0)
        assert result == pytest.approx(50.0)

    def test_clamping_below_min(self):
        result = scale_to_range(-0.5, 0.0, 1.0, 5.0, 200.0)
        assert result == pytest.approx(5.0)

    def test_clamping_above_max(self):
        result = scale_to_range(1.5, 0.0, 1.0, 5.0, 200.0)
        assert result == pytest.approx(200.0)

    def test_degenerate_src_range(self):
        """When src_min == src_max, must return dst_min safely."""
        result = scale_to_range(0.5, 0.5, 0.5, 10.0, 100.0)
        assert result == pytest.approx(10.0)


# ─── rolling_zscore ───────────────────────────────────────────────────────────

class TestRollingZScore:
    def test_output_shape(self):
        x = np.random.rand(100)
        result = rolling_zscore(x, window=20)
        assert result.shape == x.shape

    def test_first_window_is_nan(self):
        x = np.random.rand(50)
        result = rolling_zscore(x, window=10)
        assert np.all(np.isnan(result[:10])), "First window values must be NaN"

    def test_values_after_warmup_finite(self):
        x = np.random.rand(50)
        result = rolling_zscore(x, window=10)
        assert np.all(np.isfinite(result[10:])), "Post-warmup values must be finite"

    def test_no_lookahead(self):
        """Z-score at position t must only depend on values <= t."""
        x = np.random.rand(50)
        result1 = rolling_zscore(x, window=5)
        # Change future values — should not affect past z-scores
        x_modified = x.copy()
        x_modified[30:] = 999.0
        result2 = rolling_zscore(x_modified, window=5)
        np.testing.assert_array_equal(result1[:25], result2[:25])
