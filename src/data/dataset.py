"""
PyTorch Dataset Classes for AMRL Framework.

Purpose:
    Provide PyTorch-compatible Dataset classes that create sliding window
    sequences from preprocessed time series data. These datasets feed
    the Temporal Fusion Transformer and other models.

Why Sliding Window?
    Time series models need context (historical observations) to make
    predictions. A sliding window creates (input, target) pairs:

    Given lookback=5, horizon=1:
        Input:  [x_{t-4}, x_{t-3}, x_{t-2}, x_{t-1}, x_t]
        Target: [x_{t+1}]

    The window slides forward by 1 step to create the next sample.

Design Decisions:
    - Store data as NumPy arrays internally (memory efficient)
    - Convert to PyTorch tensors only in __getitem__ (lazy conversion)
    - Support multiple target columns (e.g., Close + Volume prediction)
    - Handle warmup periods from indicators (skip NaN rows)

Inputs:
    - data: pd.DataFrame or np.ndarray — preprocessed time series
    - lookback_window: Number of historical time steps as input
    - forecast_horizon: Number of future steps to predict
    - target_columns: Which columns to predict

Outputs:
    - Tuple of (input_sequence, target_sequence) as torch.Tensors
    - input_sequence shape: (lookback_window, num_features)
    - target_sequence shape: (forecast_horizon, num_targets)

Dependencies:
    - torch
    - numpy
    - pandas (optional, for DataFrame input)

Example Usage:
    >>> dataset = TimeSeriesDataset(
    ...     data=train_df,
    ...     lookback_window=60,
    ...     forecast_horizon=5,
    ...     target_columns=["Close"],
    ... )
    >>> input_seq, target_seq = dataset[0]
    >>> input_seq.shape   # torch.Size([60, num_features])
    >>> target_seq.shape  # torch.Size([5, 1])
"""

import logging
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class TimeSeriesDataset(Dataset):
    """Sliding window dataset for time series prediction.

    Creates (input, target) pairs by sliding a window across the data.
    Handles NaN warmup periods by skipping initial rows.

    This dataset is used for:
    - Phase 1: Training the TFT with fixed indicators
    - Phase 2: Evaluating AMRA-adapted indicators
    - Phase 3: Training the Trading Agent (as part of the environment)

    Attributes:
        data: Full feature matrix of shape (T, F).
        targets: Target values of shape (T, C) where C = num target columns.
        lookback_window: Number of historical steps in each input.
        forecast_horizon: Number of future steps to predict.
        valid_start: First index where all features are non-NaN.
        num_samples: Total number of valid sliding window samples.
    """

    def __init__(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        lookback_window: int = 60,
        forecast_horizon: int = 5,
        target_columns: Optional[List[str]] = None,
        skip_nan: bool = True,
    ) -> None:
        """Initialize the sliding window dataset.

        Args:
            data: Time series data. If DataFrame, column names are used for
                  target selection. If ndarray, target_columns should be indices.
            lookback_window: Number of historical time steps per sample.
            forecast_horizon: Number of future steps to predict.
            target_columns: Columns to use as prediction targets.
                           If None and data is DataFrame, defaults to ["Close"].
                           If None and data is ndarray, defaults to column 0.
            skip_nan: If True, skip rows with NaN values (from indicator warmup).

        Raises:
            ValueError: If data is too short for the given window sizes.
        """
        self.lookback_window = lookback_window
        self.forecast_horizon = forecast_horizon

        # Convert DataFrame to array, extracting target indices
        if isinstance(data, pd.DataFrame):
            if target_columns is None:
                target_columns = ["Close"] if "Close" in data.columns else [data.columns[0]]

            self.feature_names = list(data.columns)
            self.target_names = list(target_columns)
            self.target_indices = [data.columns.get_loc(c) for c in target_columns]

            self.data = data.values.astype(np.float32)
        else:
            self.data = np.asarray(data, dtype=np.float32)
            self.feature_names = [f"feature_{i}" for i in range(self.data.shape[1])]

            if target_columns is None:
                self.target_indices = [0]
            else:
                self.target_indices = [int(c) for c in target_columns]

            self.target_names = [f"target_{i}" for i in self.target_indices]

        # Extract target columns
        self.targets = self.data[:, self.target_indices]

        # Find the first valid index (where no NaN exists in any feature)
        if skip_nan:
            self.valid_start = self._find_valid_start()
        else:
            self.valid_start = 0

        # Calculate number of valid samples
        total_available = len(self.data) - self.valid_start
        self.num_samples = total_available - self.lookback_window - self.forecast_horizon + 1

        if self.num_samples <= 0:
            raise ValueError(
                f"Insufficient data for sliding window: "
                f"data_length={len(self.data)}, valid_start={self.valid_start}, "
                f"lookback={self.lookback_window}, horizon={self.forecast_horizon}. "
                f"Need at least {self.lookback_window + self.forecast_horizon + self.valid_start} rows."
            )

        logger.info(
            f"TimeSeriesDataset: {self.num_samples} samples "
            f"(lookback={lookback_window}, horizon={forecast_horizon}, "
            f"features={self.data.shape[1]}, targets={len(self.target_indices)}, "
            f"valid_start={self.valid_start})"
        )

    def _find_valid_start(self) -> int:
        """Find the first row where all features are non-NaN.

        This accounts for the warmup period of technical indicators.
        For example, if EMA(200) is one of the features, the first 199
        rows will have NaN in that column.

        Returns:
            Index of the first fully valid row.
        """
        nan_mask = np.isnan(self.data)
        any_nan_per_row = nan_mask.any(axis=1)

        if not any_nan_per_row.any():
            return 0

        # Find the last NaN row + 1
        last_nan_idx = np.where(any_nan_per_row)[0][-1]
        valid_start = last_nan_idx + 1

        if valid_start >= len(self.data):
            valid_start = 0  # Fall back, will be caught by num_samples check

        return valid_start

    def __len__(self) -> int:
        """Return the number of valid samples."""
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a single (input, target) pair.

        The input is a sequence of `lookback_window` historical observations.
        The target is a sequence of `forecast_horizon` future values.

        Args:
            idx: Sample index (0-based).

        Returns:
            Tuple of:
                - input_seq: torch.Tensor of shape (lookback_window, num_features)
                - target_seq: torch.Tensor of shape (forecast_horizon, num_targets)

        Raises:
            IndexError: If idx is out of bounds.
        """
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(
                f"Index {idx} out of range for dataset with {self.num_samples} samples"
            )

        # Calculate actual array indices
        start = self.valid_start + idx
        end = start + self.lookback_window
        target_end = end + self.forecast_horizon

        # Input: historical features
        input_seq = self.data[start:end]  # (lookback_window, num_features)

        # Target: future values of target columns
        target_seq = self.targets[end:target_end]  # (forecast_horizon, num_targets)

        return (
            torch.from_numpy(input_seq),
            torch.from_numpy(target_seq),
        )

    @property
    def num_features(self) -> int:
        """Number of input features per time step."""
        return self.data.shape[1]

    @property
    def num_targets(self) -> int:
        """Number of target variables."""
        return len(self.target_indices)

    def get_full_sequence(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the entire dataset as a single tensor (for small datasets).

        Warning: This loads everything into memory. Use only for small datasets
        or visualization.

        Returns:
            Tuple of:
                - inputs: torch.Tensor of shape (num_samples, lookback, features)
                - targets: torch.Tensor of shape (num_samples, horizon, targets)
        """
        inputs = []
        targets = []
        for i in range(len(self)):
            inp, tgt = self[i]
            inputs.append(inp)
            targets.append(tgt)

        return torch.stack(inputs), torch.stack(targets)
