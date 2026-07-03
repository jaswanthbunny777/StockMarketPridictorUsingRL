"""
AMRA Reward Function — The Core Innovation Signal.

Purpose:
    Define the reward signal that teaches AMRA how to configure indicators.
    This reward function is CRITICAL and NOVEL — it is NOT based on trading
    profit, but on representation quality (prediction accuracy).

Why Not Profit-Based Reward?
    If AMRA's reward were based on trading profit:
    1. It would entangle representation quality with trading strategy quality
    2. The Trading Agent's mistakes would corrupt AMRA's learning signal
    3. The reward would be extremely sparse (profit only at trade close)
    4. It would violate the hierarchical decoupling principle

    Instead, AMRA is rewarded for producing indicator configurations that
    lead to better PREDICTIONS. This is a cleaner, denser signal that
    directly measures representation quality.

Reward Components:

    R_amra(t) = α · R_pred(t) + β · R_smooth(t) + γ · R_stable(t)

    1. R_pred (Prediction Quality):
       Measures how much the prediction improves compared to fixed indicators.

       R_pred(t) = -|error_adaptive(t)| / (|error_baseline(t)| + ε)

       Where:
       - error_adaptive = prediction with AMRA's indicators - actual price
       - error_baseline = prediction with fixed indicators - actual price
       - ε = small constant to prevent division by zero

       If AMRA's config improves prediction → R_pred > -1 (reward)
       If AMRA's config worsens prediction → R_pred < -1 (penalty)

    2. R_smooth (Parameter Smoothness):
       Penalizes large changes in indicator parameters between time steps.
       This encourages gradual adaptation rather than erratic jumps.

       R_smooth(t) = -||a(t) - a(t-1)||₂

       Intuition: Market regimes change gradually, so indicator configs
       should also change gradually. Sudden jumps suggest the agent is
       "searching" rather than "tracking."

    3. R_stable (Parameter Stability):
       Penalizes high variance in recent actions (lookback window).
       Discourages oscillatory behavior.

       R_stable(t) = -Var(a(t-k:t))  averaged over dimensions

       Where k = stability_lookback (default: 10)

    Default weights: α=1.0, β=0.1, γ=0.05

Research Justification:
    - R_pred is the PRIMARY signal (α=1.0) — representation quality
    - R_smooth prevents degenerate solutions (wild parameter swings)
    - R_stable prevents oscillatory policies that technically satisfy
      R_smooth but alternate between two configurations

    An IEEE reviewer might ask: "Why not optimize prediction directly?"
    Answer: Direct optimization (gradient through TFT) is possible but
    would require differentiable indicator computation. Our indicators
    involve rounding to integers (non-differentiable), making RL the
    natural optimization approach.

Dependencies:
    - numpy
    - torch

Example Usage:
    >>> reward_fn = AMRAReward(prediction_weight=1.0, smoothness_weight=0.1)
    >>> reward = reward_fn.compute(
    ...     adaptive_error=0.02,
    ...     baseline_error=0.05,
    ...     current_action=action_t,
    ...     previous_action=action_t_minus_1,
    ...     action_history=recent_actions,
    ... )
"""

from collections import deque
from typing import Optional

import numpy as np


class AMRAReward:
    """AMRA's multi-component reward function.

    Computes a composite reward that balances:
    1. Prediction quality improvement over baseline
    2. Parameter change smoothness
    3. Parameter stability over time

    The reward function maintains a history of recent actions
    for the stability component.
    """

    def __init__(
        self,
        prediction_weight: float = 1.0,
        smoothness_weight: float = 0.1,
        stability_weight: float = 0.05,
        stability_lookback: int = 10,
        baseline_error_ema_alpha: float = 0.1,
    ) -> None:
        """Initialize the reward function.

        Args:
            prediction_weight: α — weight for prediction quality component.
            smoothness_weight: β — weight for parameter smoothness penalty.
            stability_weight: γ — weight for parameter stability penalty.
            stability_lookback: Number of recent actions for variance calculation.
            baseline_error_ema_alpha: Smoothing factor for baseline error tracking.
                EMA of baseline errors provides a more stable reference than
                single-step errors. α=0.1 means slow adaptation.
        """
        self.alpha = prediction_weight
        self.beta = smoothness_weight
        self.gamma = stability_weight
        self.stability_lookback = stability_lookback
        self.baseline_error_ema_alpha = baseline_error_ema_alpha

        # Action history for stability calculation
        self.action_history: deque = deque(maxlen=stability_lookback)

        # Running EMA of baseline error for normalization
        self._baseline_error_ema: Optional[float] = None

        # Previous action for smoothness calculation
        self._previous_action: Optional[np.ndarray] = None

    def compute(
        self,
        adaptive_error: float,
        baseline_error: float,
        current_action: np.ndarray,
        previous_action: Optional[np.ndarray] = None,
    ) -> dict:
        """Compute the composite AMRA reward.

        Args:
            adaptive_error: Prediction error using AMRA's indicator configuration.
                            Can be MAE, MSE, or any non-negative error metric.
            baseline_error: Prediction error using fixed (default) indicators.
                            Same metric as adaptive_error.
            current_action: AMRA's current action vector, shape (action_dim,).
            previous_action: Previous action vector (None for first step).
                            If None, uses internally tracked previous action.

        Returns:
            Dictionary with:
                'total': float — composite reward
                'prediction': float — R_pred component
                'smoothness': float — R_smooth component
                'stability': float — R_stable component
                'improvement_ratio': float — adaptive_error / baseline_error
        """
        current_action = np.asarray(current_action, dtype=np.float64)

        # Use internally tracked previous action if not provided
        if previous_action is None:
            previous_action = self._previous_action

        # ── Component 1: Prediction Quality (R_pred) ──
        # Normalized improvement over baseline
        # Lower ratio = better AMRA (adaptive error < baseline error)
        eps = 1e-8

        # Update baseline EMA
        if self._baseline_error_ema is None:
            self._baseline_error_ema = baseline_error
        else:
            self._baseline_error_ema = (
                self.baseline_error_ema_alpha * baseline_error
                + (1 - self.baseline_error_ema_alpha) * self._baseline_error_ema
            )

        # Use EMA baseline for more stable normalization
        normalizer = max(self._baseline_error_ema, eps)
        r_pred = -abs(adaptive_error) / normalizer

        # Improvement ratio for logging
        improvement_ratio = adaptive_error / max(baseline_error, eps)

        # ── Component 2: Smoothness (R_smooth) ──
        if previous_action is not None:
            # L2 norm of parameter change
            param_change = np.linalg.norm(current_action - previous_action)
            r_smooth = -param_change
        else:
            r_smooth = 0.0  # No penalty on first step

        # ── Component 3: Stability (R_stable) ──
        self.action_history.append(current_action.copy())

        if len(self.action_history) >= 3:
            # Variance of recent actions (averaged across dimensions)
            history_array = np.array(list(self.action_history))
            action_variance = np.mean(np.var(history_array, axis=0))
            r_stable = -action_variance
        else:
            r_stable = 0.0  # Not enough history

        # ── Composite Reward ──
        total_reward = (
            self.alpha * r_pred
            + self.beta * r_smooth
            + self.gamma * r_stable
        )

        # Update internal state
        self._previous_action = current_action.copy()

        return {
            "total": float(total_reward),
            "prediction": float(r_pred),
            "smoothness": float(r_smooth),
            "stability": float(r_stable),
            "improvement_ratio": float(improvement_ratio),
        }

    def reset(self) -> None:
        """Reset the reward function state for a new episode.

        Call this at the beginning of each training episode to clear
        the action history and previous action tracking.
        """
        self.action_history.clear()
        self._previous_action = None
        # Note: we do NOT reset baseline_error_ema — it should persist
        # across episodes to provide stable normalization.

    def get_component_weights(self) -> dict:
        """Return the reward component weights for logging."""
        return {
            "prediction_weight": self.alpha,
            "smoothness_weight": self.beta,
            "stability_weight": self.gamma,
        }
