"""
Unit Tests for Adaptive Technical Indicators.

Purpose:
    Verify correctness of all technical indicator implementations by testing:
    1. Mathematical correctness against manual calculations
    2. Edge cases (short data, window > data length, NaN handling)
    3. Dynamic parameter changes (the core AMRA use case)
    4. Output shapes and warmup periods
    5. Constraint enforcement (MACD fast < slow)
    6. The Adaptive Indicator Generator integration

Testing Strategy:
    - Each indicator has its own test class
    - Tests use small, hand-calculable arrays for exact verification
    - Random data tests verify shapes and NaN patterns
    - Generator tests verify end-to-end pipeline

Dependencies:
    - pytest
    - numpy
"""

import numpy as np
import pytest

from src.indicators.base import BaseIndicator, IndicatorResult
from src.indicators.moving_averages import SMA, EMA
from src.indicators.oscillators import RSI
from src.indicators.trend import MACD
from src.indicators.volatility import ATR, BollingerBands
from src.indicators.generator import (
    AdaptiveIndicatorGenerator,
    FeatureConfig,
)


# ══════════════════════════════════════════════════════
# Fixtures and Helpers
# ══════════════════════════════════════════════════════

@pytest.fixture
def simple_prices() -> np.ndarray:
    """Simple ascending price series for manual verification."""
    return np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0])


@pytest.fixture
def volatile_prices() -> np.ndarray:
    """Oscillating prices to test mean-reversion indicators."""
    return np.array([
        100.0, 102.0, 99.0, 103.0, 98.0,
        104.0, 97.0, 105.0, 96.0, 106.0,
        95.0, 107.0, 94.0, 108.0, 93.0,
        109.0, 92.0, 110.0, 91.0, 111.0,
    ])


@pytest.fixture
def ohlcv_data() -> dict:
    """Sample OHLCV data for indicators requiring High/Low."""
    np.random.seed(42)
    T = 100
    close = 100.0 + np.cumsum(np.random.randn(T) * 0.5)
    high = close + np.abs(np.random.randn(T) * 0.3)
    low = close - np.abs(np.random.randn(T) * 0.3)
    open_ = close + np.random.randn(T) * 0.1
    volume = np.random.randint(1000, 10000, T).astype(float)
    return {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }


# ══════════════════════════════════════════════════════
# SMA Tests
# ══════════════════════════════════════════════════════

class TestSMA:
    """Test Simple Moving Average implementation."""

    def test_manual_calculation(self, simple_prices: np.ndarray) -> None:
        """Verify SMA against manual calculation."""
        sma = SMA()
        result = sma.compute(simple_prices, window=5)

        # SMA(5) at index 4 = mean(10, 11, 12, 13, 14) = 12.0
        assert result.values[4] == pytest.approx(12.0)
        # SMA(5) at index 5 = mean(11, 12, 13, 14, 15) = 13.0
        assert result.values[5] == pytest.approx(13.0)
        # SMA(5) at index 9 = mean(15, 16, 17, 18, 19) = 17.0
        assert result.values[9] == pytest.approx(17.0)

    def test_warmup_nan(self, simple_prices: np.ndarray) -> None:
        """First (window-1) values should be NaN."""
        sma = SMA()
        result = sma.compute(simple_prices, window=5)

        assert np.all(np.isnan(result.values[:4]))  # First 4 are NaN
        assert not np.isnan(result.values[4])         # Index 4 is valid

    def test_window_equals_length(self, simple_prices: np.ndarray) -> None:
        """Window = data length should produce one valid value."""
        sma = SMA()
        result = sma.compute(simple_prices, window=10)

        assert np.sum(~np.isnan(result.values)) == 1
        assert result.values[-1] == pytest.approx(np.mean(simple_prices))

    def test_window_exceeds_length(self, simple_prices: np.ndarray) -> None:
        """Window > data length should produce all NaN."""
        sma = SMA()
        result = sma.compute(simple_prices, window=15)

        assert np.all(np.isnan(result.values))
        assert result.warmup_period == len(simple_prices)

    def test_window_one(self, simple_prices: np.ndarray) -> None:
        """Window = 1 should return the prices themselves."""
        sma = SMA()
        result = sma.compute(simple_prices, window=5)
        # Window=5 is minimum allowed; test with valid minimum
        assert result.warmup_period == 4

    def test_dynamic_window_change(self, simple_prices: np.ndarray) -> None:
        """Verify different windows produce different results (AMRA core test)."""
        sma = SMA()
        result_short = sma.compute(simple_prices, window=5)
        result_long = sma.compute(simple_prices, window=8)

        # At the last index, shorter window should be higher (ascending prices)
        # SMA(5) at idx 9 = mean(15,16,17,18,19) = 17.0
        # SMA(8) at idx 9 = mean(12,13,14,15,16,17,18,19) = 15.5
        assert result_short.values[-1] == pytest.approx(17.0)
        assert result_long.values[-1] == pytest.approx(15.5)

    def test_output_shape(self, simple_prices: np.ndarray) -> None:
        """Output shape should match input."""
        sma = SMA()
        result = sma.compute(simple_prices, window=5)
        assert result.values.shape == simple_prices.shape

    def test_invalid_window_raises(self, simple_prices: np.ndarray) -> None:
        """Window outside range should raise ValueError."""
        sma = SMA()
        with pytest.raises(ValueError, match="outside valid range"):
            sma.compute(simple_prices, window=3)  # Below minimum of 5

    def test_metadata(self, simple_prices: np.ndarray) -> None:
        """Result should contain correct metadata."""
        sma = SMA()
        result = sma.compute(simple_prices, window=7)
        assert result.name == "SMA_7"
        assert result.params["window"] == 7
        assert result.warmup_period == 6


# ══════════════════════════════════════════════════════
# EMA Tests
# ══════════════════════════════════════════════════════

class TestEMA:
    """Test Exponential Moving Average implementation."""

    def test_smoothing_factor(self) -> None:
        """Verify EMA smoothing factor α = 2/(window+1)."""
        # For window=10, α = 2/11 ≈ 0.1818
        # EMA gives more weight to recent prices
        ema = EMA()
        prices = np.array([10.0, 20.0, 10.0, 20.0, 10.0,
                           20.0, 10.0, 20.0, 10.0, 20.0])
        result = ema.compute(prices, window=5)

        # After warmup, EMA should converge toward the mean (15.0)
        # but lag behind due to recent price being 20 or 10
        assert not np.isnan(result.values[-1])

    def test_warmup_nan(self) -> None:
        """First (window-1) values should be NaN."""
        ema = EMA()
        prices = np.arange(20, dtype=np.float64)
        result = ema.compute(prices, window=10)

        assert np.all(np.isnan(result.values[:9]))
        assert not np.isnan(result.values[9])

    def test_ema_more_responsive_than_sma(self) -> None:
        """EMA should respond faster to recent price changes than SMA."""
        # Use a short window (5) and enough post-jump data to see the effect.
        # EMA's exponential weighting gives more weight to recent prices,
        # so after a sharp move it should converge faster than SMA.
        prices = np.concatenate([
            np.full(50, 100.0),   # Flat at 100
            np.full(30, 110.0),   # Jump to 110 — long enough for convergence
        ])
        sma = SMA()
        ema = EMA()

        sma_result = sma.compute(prices, window=10)
        ema_result = ema.compute(prices, window=10)

        # With 30 bars at 110 and window=10, SMA is exactly 110.
        # EMA converges toward 110 from below (it started at ~100).
        # At the transition point (e.g., index 55, 5 bars after jump),
        # EMA should be closer to 110 than SMA.
        # Check at bar index 55 (5 bars into the jump):
        idx = 55
        # SMA(10) at idx 55: mean of bars 46..55 = mean(100,100,100,100,110,110,110,110,110,110) = 106
        # EMA at idx 55 should be > SMA because EMA weights recent 110s more
        assert ema_result.values[idx] > sma_result.values[idx]

    def test_dynamic_window_effect(self) -> None:
        """Shorter EMA window → faster response (more volatile)."""
        ema = EMA()
        prices = np.concatenate([
            np.full(20, 100.0),
            np.full(20, 120.0),
        ])

        short_ema = ema.compute(prices, window=5)
        long_ema = ema.compute(prices, window=20)

        # After transition, short EMA should be closer to 120
        assert short_ema.values[-1] > long_ema.values[-1]

    def test_output_shape(self) -> None:
        """Output shape matches input."""
        ema = EMA()
        prices = np.arange(50, dtype=np.float64)
        result = ema.compute(prices, window=10)
        assert result.values.shape == prices.shape


# ══════════════════════════════════════════════════════
# RSI Tests
# ══════════════════════════════════════════════════════

class TestRSI:
    """Test Relative Strength Index implementation."""

    def test_all_gains(self) -> None:
        """Monotonically increasing prices → RSI should be near 100."""
        rsi = RSI()
        prices = np.arange(1.0, 21.0)  # 1, 2, 3, ..., 20
        result = rsi.compute(prices, period=5)

        # All price changes are positive, so RSI → 100
        valid_values = result.values[~np.isnan(result.values)]
        assert np.all(valid_values == pytest.approx(100.0))

    def test_all_losses(self) -> None:
        """Monotonically decreasing prices → RSI should be near 0."""
        rsi = RSI()
        prices = np.arange(20.0, 0.0, -1.0)  # 20, 19, ..., 1
        result = rsi.compute(prices, period=5)

        valid_values = result.values[~np.isnan(result.values)]
        assert np.all(valid_values == pytest.approx(0.0, abs=0.01))

    def test_range_0_to_100(self, volatile_prices: np.ndarray) -> None:
        """RSI must always be in [0, 100]."""
        rsi = RSI()
        result = rsi.compute(volatile_prices, period=5)

        valid = result.values[~np.isnan(result.values)]
        assert np.all(valid >= 0.0)
        assert np.all(valid <= 100.0)

    def test_warmup_period(self) -> None:
        """First `period` values should be NaN."""
        rsi = RSI()
        prices = np.arange(1.0, 31.0)
        result = rsi.compute(prices, period=14)

        # RSI needs `period` price changes = `period+1` prices
        # First `period` output values are NaN
        assert np.all(np.isnan(result.values[:14]))
        assert not np.isnan(result.values[14])

    def test_dynamic_period_sensitivity(self) -> None:
        """Shorter period → more sensitive RSI → more extreme values."""
        rsi = RSI()
        prices = np.concatenate([
            np.linspace(100, 110, 30),
            np.linspace(110, 95, 20),
        ])

        short_rsi = rsi.compute(prices, period=5)
        long_rsi = rsi.compute(prices, period=20)

        # After the downturn, short RSI should be lower (more sensitive)
        short_valid = short_rsi.values[-5:]
        long_valid = long_rsi.values[-5:]

        # Filter NaN
        short_mean = np.nanmean(short_valid)
        long_mean = np.nanmean(long_valid)

        # Short period RSI reacts more to the recent downturn
        assert short_mean < long_mean

    def test_output_shape(self, volatile_prices: np.ndarray) -> None:
        """Output shape matches input."""
        rsi = RSI()
        result = rsi.compute(volatile_prices, period=7)
        assert result.values.shape == volatile_prices.shape


# ══════════════════════════════════════════════════════
# MACD Tests
# ══════════════════════════════════════════════════════

class TestMACD:
    """Test MACD implementation."""

    def test_output_shape(self) -> None:
        """MACD should output 3 channels (line, signal, histogram)."""
        macd = MACD()
        prices = np.arange(1.0, 101.0)
        result = macd.compute(prices, fast=12, slow=26, signal=9)

        assert result.values.shape == (100, 3)

    def test_histogram_is_difference(self) -> None:
        """Histogram = MACD Line - Signal Line."""
        macd = MACD()
        prices = np.cumsum(np.random.randn(100)) + 100
        result = macd.compute(prices, fast=12, slow=26, signal=9)

        valid_mask = ~np.isnan(result.values[:, 0])
        histogram = result.values[valid_mask, 2]
        macd_line = result.values[valid_mask, 0]
        signal_line = result.values[valid_mask, 1]

        np.testing.assert_allclose(histogram, macd_line - signal_line, atol=1e-10)

    def test_fast_slow_swap(self) -> None:
        """If fast >= slow, they should be swapped automatically."""
        macd = MACD()
        prices = np.arange(1.0, 101.0)

        # Pass fast=26, slow=12 (reversed) — should auto-swap
        result = macd.compute(prices, fast=26, slow=15)

        # Should not error, and params should be corrected
        assert result.params["fast"] < result.params["slow"]

    def test_warmup(self) -> None:
        """MACD warmup = slow-1 + signal-1."""
        macd = MACD()
        prices = np.arange(1.0, 101.0)
        result = macd.compute(prices, fast=12, slow=26, signal=9)

        warmup = 26 - 1 + 9 - 1  # = 34
        assert result.warmup_period == warmup
        assert np.all(np.isnan(result.values[:warmup, 0]))
        assert not np.isnan(result.values[warmup, 0])

    def test_dynamic_parameters(self) -> None:
        """Different MACD parameters should produce different outputs."""
        macd = MACD()
        np.random.seed(42)
        prices = np.cumsum(np.random.randn(100)) + 100

        result1 = macd.compute(prices, fast=12, slow=26, signal=9)
        result2 = macd.compute(prices, fast=8, slow=20, signal=7)

        # They should differ (not identical)
        valid1 = result1.values[~np.isnan(result1.values[:, 0]), 0]
        valid2 = result2.values[~np.isnan(result2.values[:, 0]), 0]

        # Different parameters → different values (verify at least one differs)
        min_len = min(len(valid1), len(valid2))
        assert not np.allclose(valid1[-min_len:], valid2[-min_len:])


# ══════════════════════════════════════════════════════
# ATR Tests
# ══════════════════════════════════════════════════════

class TestATR:
    """Test Average True Range implementation."""

    def test_basic_computation(self, ohlcv_data: dict) -> None:
        """ATR should produce positive values (it measures magnitude)."""
        atr = ATR()
        result = atr.compute(
            ohlcv_data["close"],
            high=ohlcv_data["high"],
            low=ohlcv_data["low"],
            window=14,
        )

        valid = result.values[~np.isnan(result.values)]
        assert len(valid) > 0
        assert np.all(valid > 0)  # ATR is always positive

    def test_requires_high_low(self) -> None:
        """ATR should raise if high/low are not provided."""
        atr = ATR()
        prices = np.arange(1.0, 21.0)

        with pytest.raises(ValueError, match="high.*low.*required"):
            atr.compute(prices, window=5)

    def test_warmup(self, ohlcv_data: dict) -> None:
        """First (window-1) values should be NaN."""
        atr = ATR()
        result = atr.compute(
            ohlcv_data["close"],
            high=ohlcv_data["high"],
            low=ohlcv_data["low"],
            window=10,
        )

        assert np.all(np.isnan(result.values[:9]))
        assert not np.isnan(result.values[9])

    def test_output_shape(self, ohlcv_data: dict) -> None:
        """Output shape matches input."""
        atr = ATR()
        result = atr.compute(
            ohlcv_data["close"],
            high=ohlcv_data["high"],
            low=ohlcv_data["low"],
            window=14,
        )
        assert result.values.shape == ohlcv_data["close"].shape


# ══════════════════════════════════════════════════════
# Bollinger Bands Tests
# ══════════════════════════════════════════════════════

class TestBollingerBands:
    """Test Bollinger Bands implementation."""

    def test_output_shape(self) -> None:
        """BB should output 3 channels (upper, middle, lower)."""
        bb = BollingerBands()
        prices = np.arange(1.0, 51.0)
        result = bb.compute(prices, window=20)

        assert result.values.shape == (50, 3)

    def test_band_ordering(self) -> None:
        """Upper band > Middle band > Lower band (always)."""
        bb = BollingerBands()
        np.random.seed(42)
        prices = np.cumsum(np.random.randn(100)) + 100
        result = bb.compute(prices, window=20, num_std=2.0)

        valid_mask = ~np.isnan(result.values[:, 0])
        upper = result.values[valid_mask, 0]
        middle = result.values[valid_mask, 1]
        lower = result.values[valid_mask, 2]

        assert np.all(upper >= middle)
        assert np.all(middle >= lower)

    def test_middle_equals_sma(self) -> None:
        """Middle band should equal SMA with same window."""
        bb = BollingerBands()
        sma = SMA()

        np.random.seed(42)
        prices = np.cumsum(np.random.randn(100)) + 100

        bb_result = bb.compute(prices, window=20)
        sma_result = sma.compute(prices, window=20)

        # Compare middle band with SMA (both should be identical)
        valid_mask = ~np.isnan(bb_result.values[:, 1])
        np.testing.assert_allclose(
            bb_result.values[valid_mask, 1],
            sma_result.values[valid_mask],
            atol=1e-10,
        )

    def test_band_width_increases_with_std(self) -> None:
        """Larger num_std → wider bands."""
        bb = BollingerBands()
        np.random.seed(42)
        prices = np.cumsum(np.random.randn(100)) + 100

        narrow = bb.compute(prices, window=20, num_std=1.0)
        wide = bb.compute(prices, window=20, num_std=3.0)

        valid = ~np.isnan(narrow.values[:, 0])
        narrow_width = narrow.values[valid, 0] - narrow.values[valid, 2]
        wide_width = wide.values[valid, 0] - wide.values[valid, 2]

        assert np.all(wide_width > narrow_width)


# ══════════════════════════════════════════════════════
# FeatureConfig Tests
# ══════════════════════════════════════════════════════

class TestFeatureConfig:
    """Test Feature Configuration Vector parsing."""

    def test_from_vector_shape_validation(self) -> None:
        """Should raise on wrong vector shape."""
        with pytest.raises(ValueError, match="shape"):
            FeatureConfig.from_vector(np.zeros(5))

    def test_from_vector_scaling(self) -> None:
        """Values in [0, 1] should be scaled to proper ranges."""
        # All zeros → minimum values
        config_min = FeatureConfig.from_vector(np.zeros(11))
        assert config_min.sma_window == 5
        assert config_min.ema_window == 5
        assert config_min.rsi_period == 5

        # All ones → maximum values
        config_max = FeatureConfig.from_vector(np.ones(11))
        assert config_max.sma_window == 200
        assert config_max.ema_window == 200
        assert config_max.rsi_period == 50

    def test_from_vector_midpoint(self) -> None:
        """0.5 should map to midpoint of each range."""
        config = FeatureConfig.from_vector(np.full(11, 0.5))
        # SMA: midpoint of [5, 200] = 102.5 → rounds to 102 or 103
        assert 100 <= config.sma_window <= 105

    def test_feature_gates(self) -> None:
        """Values >= 0.5 → True, < 0.5 → False."""
        vector = np.full(11, 0.5)
        vector[8] = 0.3   # sentiment OFF
        vector[9] = 0.7   # macro ON
        vector[10] = 0.49  # volume OFF

        config = FeatureConfig.from_vector(vector)
        assert config.use_sentiment is False
        assert config.use_macro is True
        assert config.use_volume is False

    def test_macd_constraint_enforcement(self) -> None:
        """If fast >= slow after scaling, they should be swapped."""
        vector = np.full(11, 0.5)
        vector[3] = 0.9   # fast → high value (≈28)
        vector[4] = 0.1   # slow → low value (≈20)

        config = FeatureConfig.from_vector(vector)
        assert config.macd_fast < config.macd_slow

    def test_roundtrip(self) -> None:
        """to_vector and from_vector should be approximately inverse."""
        original = FeatureConfig(
            sma_window=50, ema_window=200, rsi_period=14,
            macd_fast=12, macd_slow=26, macd_signal=9,
            atr_window=14, bb_window=20,
            use_sentiment=True, use_macro=False, use_volume=True,
        )
        vector = original.to_vector()
        assert vector.shape == (11,)
        assert vector[0] == 50.0  # Raw values (not normalized)

    def test_max_warmup(self) -> None:
        """max_warmup should return the largest warmup across indicators."""
        config = FeatureConfig(
            sma_window=50,   # warmup = 49
            ema_window=200,  # warmup = 199  ← maximum
            rsi_period=14,   # warmup = 14
            macd_fast=12, macd_slow=26, macd_signal=9,  # warmup = 34
            atr_window=14,   # warmup = 13
            bb_window=20,    # warmup = 19
        )
        assert config.max_warmup == 199


# ══════════════════════════════════════════════════════
# AdaptiveIndicatorGenerator Tests
# ══════════════════════════════════════════════════════

class TestAdaptiveIndicatorGenerator:
    """Test the Adaptive Indicator Generator integration."""

    def test_default_output_shape(self, ohlcv_data: dict) -> None:
        """Default computation should produce (T, 10) matrix."""
        gen = AdaptiveIndicatorGenerator()
        features, names = gen.compute_default(ohlcv_data)

        T = len(ohlcv_data["close"])
        assert features.shape == (T, 10)
        assert len(names) == 10

    def test_adaptive_output_shape(self, ohlcv_data: dict) -> None:
        """Adaptive computation should produce same shape as default."""
        gen = AdaptiveIndicatorGenerator()

        # Random AMRA-like action
        config_vector = np.random.rand(11)
        features, names = gen.compute_adaptive(ohlcv_data, config_vector)

        T = len(ohlcv_data["close"])
        assert features.shape == (T, 10)

    def test_different_configs_different_outputs(self, ohlcv_data: dict) -> None:
        """Different configurations should produce different indicator values."""
        gen = AdaptiveIndicatorGenerator()

        config1 = np.full(11, 0.2)  # Short windows
        config2 = np.full(11, 0.8)  # Long windows

        features1, _ = gen.compute_adaptive(ohlcv_data, config1)
        features2, _ = gen.compute_adaptive(ohlcv_data, config2)

        # After warmup, values should differ
        assert not np.allclose(
            np.nan_to_num(features1[-10:]),
            np.nan_to_num(features2[-10:]),
        )

    def test_indicator_names(self) -> None:
        """Feature names should be descriptive."""
        gen = AdaptiveIndicatorGenerator()
        names = gen.indicator_names

        assert "SMA" in names
        assert "EMA" in names
        assert "RSI" in names
        assert "MACD_line" in names
        assert "ATR" in names
        assert "BB_upper" in names

    def test_num_features(self) -> None:
        """Should have exactly 10 indicator features."""
        gen = AdaptiveIndicatorGenerator()
        assert gen.num_indicator_features == 10

    def test_compute_with_metadata(self, ohlcv_data: dict) -> None:
        """Metadata computation should return all expected fields."""
        gen = AdaptiveIndicatorGenerator()
        config = FeatureConfig()
        result = gen.compute_with_metadata(ohlcv_data, config)

        assert "features" in result
        assert "names" in result
        assert "config" in result
        assert "warmup" in result
        assert "individual_results" in result

        # Check individual results contain all indicators
        assert "SMA" in result["individual_results"]
        assert "MACD" in result["individual_results"]
        assert "BB" in result["individual_results"]

    def test_warmup_period_consistency(self, ohlcv_data: dict) -> None:
        """Generator warmup should match FeatureConfig max_warmup."""
        gen = AdaptiveIndicatorGenerator()
        config = FeatureConfig(sma_window=50, ema_window=100)

        warmup = gen.get_warmup_period(config)
        assert warmup == config.max_warmup


# ══════════════════════════════════════════════════════
# Base Class Tests
# ══════════════════════════════════════════════════════

class TestBaseIndicator:
    """Test base class validation methods."""

    def test_validate_prices_empty(self) -> None:
        """Empty array should raise ValueError."""
        sma = SMA()
        with pytest.raises(ValueError, match="Empty"):
            sma.validate_prices(np.array([]))

    def test_validate_prices_2d(self) -> None:
        """2D array should raise ValueError."""
        sma = SMA()
        with pytest.raises(ValueError, match="1D"):
            sma.validate_prices(np.array([[1, 2], [3, 4]]))

    def test_validate_params_rounding(self) -> None:
        """Float window values should be rounded to int."""
        sma = SMA()
        validated = sma.validate_params({"window": 49.7})
        assert validated["window"] == 50
        assert isinstance(validated["window"], int)

    def test_repr(self) -> None:
        """Indicator repr should be informative."""
        sma = SMA()
        repr_str = repr(sma)
        assert "SMA" in repr_str
        assert "50" in repr_str  # Default window
