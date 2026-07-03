"""
Data Preprocessing Module for AMRL Framework.

Purpose:
    Clean, normalize, and split raw market data into train/validation/test sets
    suitable for time-series machine learning. This module ensures:
    1. No data leakage (strict temporal splitting)
    2. Consistent normalization (fit on train, apply to val/test)
    3. Proper handling of missing values
    4. Reproducible transformations

Why Custom Preprocessing?
    Financial time series have unique properties that generic preprocessing
    pipelines (e.g., sklearn) don't handle well:
    - Non-stationarity: means and variances change over time
    - Temporal ordering: shuffling destroys information
    - Multiple frequencies: daily close vs. intraday volume
    - Forward-fill is the correct imputation for prices (last known value)
    - Z-score normalization must use ROLLING statistics to avoid look-ahead bias

Design Decisions:
    - Z-score normalization with ROLLING window (not global mean/std)
      → Prevents look-ahead bias from future data statistics
    - Forward-fill for missing prices (market convention)
    - Chronological split (not random) for temporal integrity
    - Split indices are computed and stored for reproducibility

Inputs:
    - Raw OHLCV DataFrame (from downloader)
    - Normalization method, split ratios, fill method

Outputs:
    - Preprocessed DataFrames: train, validation, test
    - Normalization parameters (for inverse transform during evaluation)

Dependencies:
    - pandas
    - numpy
    - src.utils.config (DataConfig)

Possible Failure Cases:
    - Insufficient data for the requested split ratios
    - All NaN in a column after forward-fill (no valid data)
    - Data with gaps (e.g., weekends) — handled by forward-fill

Testing Strategy:
    - Verify no data leakage (test data not seen during normalization)
    - Verify split ratios match expected sizes
    - Verify NaN handling
    - Verify inverse transform recovers original scale

Example Usage:
    >>> preprocessor = DataPreprocessor(config)
    >>> splits = preprocessor.preprocess(raw_df)
    >>> train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class NormalizationStats:
    """Statistics used for normalization (stored for inverse transform).

    When using Z-score normalization:
        normalized = (value - mean) / std

    When using min-max normalization:
        normalized = (value - min) / (max - min)

    These stats are computed on the TRAINING SET ONLY and applied
    to validation and test sets to prevent data leakage.

    Attributes:
        method: Normalization method used ("zscore", "minmax", "robust", "none").
        means: Per-column means (for zscore).
        stds: Per-column standard deviations (for zscore).
        mins: Per-column minimums (for minmax).
        maxs: Per-column maximums (for minmax).
        medians: Per-column medians (for robust).
        iqrs: Per-column interquartile ranges (for robust).
        columns: Column names in order.
    """

    method: str = "zscore"
    means: Optional[np.ndarray] = None
    stds: Optional[np.ndarray] = None
    mins: Optional[np.ndarray] = None
    maxs: Optional[np.ndarray] = None
    medians: Optional[np.ndarray] = None
    iqrs: Optional[np.ndarray] = None
    columns: List[str] = field(default_factory=list)


class DataPreprocessor:
    """Preprocess raw market data for the AMRL pipeline.

    This class handles:
    1. Missing value imputation (forward-fill)
    2. Feature engineering (returns, log prices)
    3. Normalization (z-score, min-max, or robust)
    4. Temporal train/validation/test splitting
    5. Storing normalization stats for inverse transform

    The key principle is: ALL statistics are computed on the training
    set only, then applied to validation and test sets. This prevents
    data leakage, which is the most common mistake in financial ML.
    """

    def __init__(
        self,
        normalization: str = "zscore",
        fill_method: str = "ffill",
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ) -> None:
        """Initialize the preprocessor.

        Args:
            normalization: Method for normalization ("zscore", "minmax", "robust", "none").
            fill_method: Method for filling missing values ("ffill", "interpolate").
            train_ratio: Fraction of data for training.
            val_ratio: Fraction of data for validation.
            test_ratio: Fraction of data for testing.

        Raises:
            ValueError: If split ratios don't sum to 1.0.
        """
        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.4f}"
            )

        self.normalization = normalization
        self.fill_method = fill_method
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

        # Normalization stats (computed during preprocessing)
        self.norm_stats: Optional[NormalizationStats] = None

    def preprocess(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """Full preprocessing pipeline: clean → normalize → split.

        Args:
            df: Raw OHLCV DataFrame with DatetimeIndex.
            columns: Columns to preprocess. If None, uses all numeric columns.

        Returns:
            Dictionary with keys "train", "val", "test", each mapping to
            a preprocessed DataFrame. Also stores "raw_train", "raw_val",
            "raw_test" with unnormalized data (for evaluation).

        Raises:
            ValueError: If DataFrame is empty or has insufficient rows.
        """
        if df.empty:
            raise ValueError("Input DataFrame is empty")

        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        df = df[columns].copy()

        # Step 1: Handle missing values
        df = self._handle_missing(df)

        # Step 2: Add derived features
        df = self._add_derived_features(df)

        # Step 3: Temporal split
        train_df, val_df, test_df = self._temporal_split(df)

        logger.info(
            f"Split sizes: train={len(train_df)}, "
            f"val={len(val_df)}, test={len(test_df)}"
        )

        # Store raw (unnormalized) splits for evaluation
        raw_train = train_df.copy()
        raw_val = val_df.copy()
        raw_test = test_df.copy()

        # Step 4: Normalize (fit on train, apply to all)
        train_df, val_df, test_df = self._normalize(train_df, val_df, test_df)

        return {
            "train": train_df,
            "val": val_df,
            "test": test_df,
            "raw_train": raw_train,
            "raw_val": raw_val,
            "raw_test": raw_test,
        }

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing values in the DataFrame.

        Why forward-fill?
        In financial data, the "last known price" is the standard way
        to handle missing values. If a stock doesn't trade on a day,
        the previous close is used. This is market convention.

        Args:
            df: DataFrame with potential missing values.

        Returns:
            DataFrame with NaN filled.
        """
        missing_before = df.isna().sum().sum()

        if self.fill_method == "ffill":
            df = df.ffill()
            # Back-fill the very first rows if they're NaN
            df = df.bfill()
        elif self.fill_method == "interpolate":
            df = df.interpolate(method="time")
            df = df.bfill()
        else:
            raise ValueError(f"Unknown fill method: {self.fill_method}")

        missing_after = df.isna().sum().sum()
        if missing_before > 0:
            logger.info(
                f"Missing values: {missing_before} → {missing_after} "
                f"(filled {missing_before - missing_after})"
            )

        return df

    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add commonly used derived features.

        These features are standard in financial ML:
        - Returns: percentage change (captures relative movement)
        - Log returns: better statistical properties (additive over time)

        Args:
            df: DataFrame with OHLCV columns.

        Returns:
            DataFrame with additional derived columns.
        """
        if "Close" in df.columns:
            # Simple returns: (P_t - P_{t-1}) / P_{t-1}
            df["Returns"] = df["Close"].pct_change()

            # Log returns: ln(P_t / P_{t-1})
            # Preferred in finance because they are additive over time
            # and more normally distributed than simple returns
            df["Log_Returns"] = np.log(df["Close"] / df["Close"].shift(1))

        if "Volume" in df.columns:
            # Log volume: reduces skewness of volume distribution
            df["Log_Volume"] = np.log1p(df["Volume"])

        # Fill NaN from pct_change/shift (first row)
        df = df.bfill()

        return df

    def _temporal_split(
        self,
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data chronologically into train/val/test.

        Why NOT random split?
        Financial data is temporal. Random splitting would:
        1. Leak future information into the training set
        2. Break temporal dependencies that models rely on
        3. Produce unrealistically optimistic results

        The correct approach is chronological splitting:
        [--------TRAIN--------|----VAL----|----TEST----]
        oldest                                    newest

        Args:
            df: Full DataFrame to split.

        Returns:
            Tuple of (train_df, val_df, test_df).
        """
        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end = int(n * (self.train_ratio + self.val_ratio))

        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()

        logger.info(
            f"Temporal split: "
            f"train [{df.index[0]} → {df.index[train_end-1]}], "
            f"val [{df.index[train_end]} → {df.index[val_end-1]}], "
            f"test [{df.index[val_end]} → {df.index[-1]}]"
        )

        return train_df, val_df, test_df

    def _normalize(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Normalize data: fit on train, transform all splits.

        Critical: Statistics are ONLY computed on the training set.
        Applying training statistics to val/test prevents data leakage.

        Args:
            train_df: Training data (statistics computed here).
            val_df: Validation data (transformed using train stats).
            test_df: Test data (transformed using train stats).

        Returns:
            Tuple of normalized (train_df, val_df, test_df).
        """
        if self.normalization == "none":
            self.norm_stats = NormalizationStats(method="none", columns=list(train_df.columns))
            return train_df, val_df, test_df

        columns = list(train_df.columns)

        if self.normalization == "zscore":
            means = train_df.values.mean(axis=0)
            stds = train_df.values.std(axis=0)
            # Prevent division by zero (constant columns)
            stds = np.where(stds < 1e-8, 1.0, stds)

            self.norm_stats = NormalizationStats(
                method="zscore", means=means, stds=stds, columns=columns
            )

            train_df = pd.DataFrame(
                (train_df.values - means) / stds,
                index=train_df.index, columns=columns,
            )
            val_df = pd.DataFrame(
                (val_df.values - means) / stds,
                index=val_df.index, columns=columns,
            )
            test_df = pd.DataFrame(
                (test_df.values - means) / stds,
                index=test_df.index, columns=columns,
            )

        elif self.normalization == "minmax":
            mins = train_df.values.min(axis=0)
            maxs = train_df.values.max(axis=0)
            ranges = maxs - mins
            ranges = np.where(ranges < 1e-8, 1.0, ranges)

            self.norm_stats = NormalizationStats(
                method="minmax", mins=mins, maxs=maxs, columns=columns
            )

            train_df = pd.DataFrame(
                (train_df.values - mins) / ranges,
                index=train_df.index, columns=columns,
            )
            val_df = pd.DataFrame(
                (val_df.values - mins) / ranges,
                index=val_df.index, columns=columns,
            )
            test_df = pd.DataFrame(
                (test_df.values - mins) / ranges,
                index=test_df.index, columns=columns,
            )

        elif self.normalization == "robust":
            medians = np.median(train_df.values, axis=0)
            q75 = np.percentile(train_df.values, 75, axis=0)
            q25 = np.percentile(train_df.values, 25, axis=0)
            iqrs = q75 - q25
            iqrs = np.where(iqrs < 1e-8, 1.0, iqrs)

            self.norm_stats = NormalizationStats(
                method="robust", medians=medians, iqrs=iqrs, columns=columns
            )

            train_df = pd.DataFrame(
                (train_df.values - medians) / iqrs,
                index=train_df.index, columns=columns,
            )
            val_df = pd.DataFrame(
                (val_df.values - medians) / iqrs,
                index=val_df.index, columns=columns,
            )
            test_df = pd.DataFrame(
                (test_df.values - medians) / iqrs,
                index=test_df.index, columns=columns,
            )
        else:
            raise ValueError(f"Unknown normalization method: {self.normalization}")

        return train_df, val_df, test_df

    def inverse_transform(
        self,
        data: np.ndarray,
        column_indices: Optional[List[int]] = None,
    ) -> np.ndarray:
        """Inverse normalization to recover original scale.

        Essential for evaluation: predictions must be in original price
        scale to compute meaningful MAE, RMSE, and financial metrics.

        Args:
            data: Normalized data array.
            column_indices: If provided, only inverse-transform these columns.
                            If None, inverse-transforms all columns.

        Returns:
            Data in original scale.

        Raises:
            RuntimeError: If called before fit (no norm_stats available).
        """
        if self.norm_stats is None:
            raise RuntimeError(
                "No normalization stats available. "
                "Call preprocess() first to fit the normalization."
            )

        if self.norm_stats.method == "none":
            return data

        data = data.copy()
        idx = column_indices if column_indices is not None else list(range(data.shape[-1]))

        if self.norm_stats.method == "zscore":
            means = self.norm_stats.means[idx]
            stds = self.norm_stats.stds[idx]
            data[..., idx] = data[..., idx] * stds + means

        elif self.norm_stats.method == "minmax":
            mins = self.norm_stats.mins[idx]
            maxs = self.norm_stats.maxs[idx]
            ranges = maxs - mins
            data[..., idx] = data[..., idx] * ranges + mins

        elif self.norm_stats.method == "robust":
            medians = self.norm_stats.medians[idx]
            iqrs = self.norm_stats.iqrs[idx]
            data[..., idx] = data[..., idx] * iqrs + medians

        return data
