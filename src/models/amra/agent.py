"""
AMRA Agent — Adaptive Market Representation Agent (Level 1).

Purpose:
    The AMRA Agent is the CORE NOVELTY of this framework. It wraps
    the PPO policy/value networks with the AMRA-specific action space,
    reward function, and interaction loop.

    AMRA's job: Given a market state, output the optimal indicator
    configuration for the current market conditions.

How AMRA Works (Step by Step):
    1. Market Encoder produces a state embedding from OHLCV data
    2. AMRA's policy network observes: [market_embedding, prev_action, prev_error]
    3. Policy outputs a 11-dim action in [0, 1]
    4. Action is decoded to indicator parameters (SMA window, EMA window, etc.)
    5. AdaptiveIndicatorGenerator computes indicators with these parameters
    6. Indicators are fed to the frozen TFT for prediction
    7. Prediction error (vs actual) is computed
    8. AMRA receives reward based on prediction quality + smoothness + stability
    9. PPO updates AMRA's policy and value networks

    This loop runs for many episodes, with each episode covering the
    training period of market data.

Why Meta-RL?
    AMRA is a meta-RL agent because it's learning HOW to configure
    another model (the TFT), not directly solving a prediction task.
    It "meta-learns" which indicator configurations work best for
    different market regimes.

    The "meta" aspect: AMRA doesn't memorize a fixed configuration.
    It learns a POLICY that maps market states to configurations.
    When the market changes (new regime), the policy automatically
    adapts the indicators — no retraining needed.

Dependencies:
    - torch
    - numpy
    - src.training.ppo (ContinuousPolicy, ValueNetwork, PPOTrainer, RolloutBuffer)
    - src.models.amra.action_space (AMRAActionSpace)
    - src.models.amra.reward (AMRAReward)
    - src.indicators.generator (AdaptiveIndicatorGenerator, FeatureConfig)

Example Usage:
    >>> agent = AMRAAgent(state_dim=64, config=amra_config)
    >>> action = agent.act(market_state)         # raw [0, 1] vector
    >>> config = agent.decode_action(action)      # FeatureConfig
    >>> agent.store_transition(state, action, reward, done)
    >>> metrics = agent.update()                  # PPO update
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.models.amra.action_space import AMRAActionSpace
from src.models.amra.reward import AMRAReward
from src.indicators.generator import FeatureConfig
from src.training.ppo import (
    ContinuousPolicy,
    ValueNetwork,
    PPOTrainer,
    RolloutBuffer,
)

logger = logging.getLogger(__name__)


class AMRAAgent:
    """Adaptive Market Representation Agent.

    AMRA uses PPO to learn a policy that maps market states to
    optimal indicator configurations. It is the core novel
    contribution of this research.

    The agent operates in two modes:
    1. Training: Explores different configurations, collects rollouts,
       updates policy via PPO.
    2. Evaluation: Uses the learned policy deterministically to
       configure indicators for the best predictions.

    State Space:
        [market_embedding (d_model) | prev_action (11) | prev_error (1)]
        Total state dim = d_model + 11 + 1

    Action Space:
        11-dimensional continuous [0, 1] → indicator params + feature gates

    Reward:
        R = α·R_pred + β·R_smooth + γ·R_stable
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dims: Optional[List[int]] = None,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coeff: float = 0.01,
        value_coeff: float = 0.5,
        max_grad_norm: float = 0.5,
        num_epochs: int = 10,
        batch_size: int = 64,
        prediction_weight: float = 1.0,
        smoothness_weight: float = 0.1,
        stability_weight: float = 0.05,
        stability_lookback: int = 10,
        device: str = "cpu",
    ) -> None:
        """Initialize the AMRA agent.

        Args:
            state_dim: Dimension of the market state embedding from Level 0.
                       The full state will be state_dim + 11 (prev_action) + 1 (prev_error).
            hidden_dims: Hidden layer dimensions for policy/value networks.
            learning_rate: PPO learning rate.
            gamma: Discount factor.
            gae_lambda: GAE lambda.
            clip_epsilon: PPO clipping parameter.
            entropy_coeff: Entropy bonus coefficient.
            value_coeff: Value loss weight.
            max_grad_norm: Gradient clipping norm.
            num_epochs: PPO update epochs per rollout.
            batch_size: Mini-batch size.
            prediction_weight: α for reward function.
            smoothness_weight: β for reward function.
            stability_weight: γ for reward function.
            stability_lookback: Lookback window for stability penalty.
            device: "cpu" or "cuda".
        """
        if hidden_dims is None:
            hidden_dims = [256, 256, 128]

        self.device = device
        self.action_space = AMRAActionSpace()

        # Full state: market_embedding + prev_action + prev_error
        self.market_state_dim = state_dim
        self.full_state_dim = state_dim + self.action_space.action_dim + 1

        # Policy network (outputs [0,1] via sigmoid)
        self.policy = ContinuousPolicy(
            state_dim=self.full_state_dim,
            action_dim=self.action_space.action_dim,
            hidden_dims=hidden_dims,
            output_activation="sigmoid",
        ).to(device)

        # Value network
        self.value_net = ValueNetwork(
            state_dim=self.full_state_dim,
            hidden_dims=hidden_dims,
        ).to(device)

        # PPO trainer
        self.trainer = PPOTrainer(
            policy=self.policy,
            value_net=self.value_net,
            learning_rate=learning_rate,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_epsilon=clip_epsilon,
            entropy_coeff=entropy_coeff,
            value_coeff=value_coeff,
            max_grad_norm=max_grad_norm,
            num_epochs=num_epochs,
            batch_size=batch_size,
            device=device,
        )

        # Reward function
        self.reward_fn = AMRAReward(
            prediction_weight=prediction_weight,
            smoothness_weight=smoothness_weight,
            stability_weight=stability_weight,
            stability_lookback=stability_lookback,
        )

        # Rollout storage
        self._states: List[np.ndarray] = []
        self._actions: List[np.ndarray] = []
        self._log_probs: List[float] = []
        self._rewards: List[float] = []
        self._values: List[float] = []
        self._dones: List[float] = []

        # State tracking
        self._prev_action = self.action_space.get_default_action()
        self._prev_error = 0.0

        # Logging
        self._episode_rewards: List[float] = []
        self._episode_reward_components: List[dict] = []

        logger.info(
            f"AMRA Agent initialized: "
            f"state_dim={self.full_state_dim}, "
            f"action_dim={self.action_space.action_dim}, "
            f"policy_params={sum(p.numel() for p in self.policy.parameters()):,}, "
            f"value_params={sum(p.numel() for p in self.value_net.parameters()):,}"
        )

    def build_state(
        self,
        market_embedding: np.ndarray,
        prev_action: Optional[np.ndarray] = None,
        prev_error: Optional[float] = None,
    ) -> np.ndarray:
        """Construct the full state vector for the policy.

        The state includes:
        1. Market embedding from Level 0 encoder (d_model dims)
        2. Previous action (11 dims) — for temporal consistency
        3. Previous prediction error (1 dim) — feedback signal

        Args:
            market_embedding: Market state from encoder, shape (d_model,).
            prev_action: Previous action vector. If None, uses default.
            prev_error: Previous prediction error. If None, uses 0.

        Returns:
            Full state vector, shape (full_state_dim,).
        """
        if prev_action is None:
            prev_action = self._prev_action
        if prev_error is None:
            prev_error = self._prev_error

        return np.concatenate([
            market_embedding.flatten(),
            prev_action.flatten(),
            [prev_error],
        ]).astype(np.float32)

    def act(
        self,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, float, float]:
        """Select an action (indicator configuration) for the given state.

        Args:
            state: Full state vector, shape (full_state_dim,).
            deterministic: If True, use mean action (no exploration).

        Returns:
            Tuple of:
                - action: Raw action vector in [0, 1], shape (11,).
                - log_prob: Log probability of the action.
                - value: Estimated state value V(s).
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action, log_prob = self.policy.act(state_tensor, deterministic=deterministic)
            value = self.value_net(state_tensor)

        action_np = action.cpu().numpy().squeeze(0)
        log_prob_val = log_prob.cpu().item()
        value_val = value.cpu().item()

        return action_np, log_prob_val, value_val

    def decode_action(self, action: np.ndarray) -> FeatureConfig:
        """Decode raw action to FeatureConfig for indicator computation.

        Args:
            action: Raw action vector in [0, 1], shape (11,).

        Returns:
            FeatureConfig with decoded parameters.
        """
        return FeatureConfig.from_vector(action)

    def store_transition(
        self,
        state: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
    ) -> None:
        """Store a single transition in the rollout buffer.

        Args:
            state: State at which action was taken.
            action: Action taken.
            log_prob: Log probability of the action under the current policy.
            reward: Reward received.
            value: Value estimate V(s).
            done: Whether the episode ended.
        """
        self._states.append(state)
        self._actions.append(action)
        self._log_probs.append(log_prob)
        self._rewards.append(reward)
        self._values.append(value)
        self._dones.append(float(done))

        # Update internal state
        self._prev_action = action.copy()
        self._episode_rewards.append(reward)

    def compute_reward(
        self,
        adaptive_error: float,
        baseline_error: float,
        current_action: np.ndarray,
    ) -> dict:
        """Compute the AMRA reward for the current step.

        Delegates to the AMRAReward function and returns all components.

        Args:
            adaptive_error: Prediction error with AMRA's indicators.
            baseline_error: Prediction error with fixed indicators.
            current_action: Current action vector.

        Returns:
            Reward dictionary with 'total', 'prediction', 'smoothness',
            'stability', and 'improvement_ratio'.
        """
        reward_info = self.reward_fn.compute(
            adaptive_error=adaptive_error,
            baseline_error=baseline_error,
            current_action=current_action,
        )
        self._episode_reward_components.append(reward_info)
        return reward_info

    def update(self) -> Dict[str, float]:
        """Perform PPO update using collected transitions.

        Creates a RolloutBuffer from stored transitions, computes GAE
        advantages, and runs the PPO update.

        Returns:
            Dictionary of training metrics from PPO.

        Raises:
            RuntimeError: If no transitions have been stored.
        """
        if len(self._states) == 0:
            raise RuntimeError("No transitions stored. Collect rollout first.")

        # Build rollout buffer
        rollout = RolloutBuffer(
            states=torch.FloatTensor(np.array(self._states)),
            actions=torch.FloatTensor(np.array(self._actions)),
            log_probs=torch.FloatTensor(np.array(self._log_probs)),
            rewards=torch.FloatTensor(np.array(self._rewards)),
            values=torch.FloatTensor(np.array(self._values)),
            dones=torch.FloatTensor(np.array(self._dones)),
        )

        # Compute GAE advantages
        # Last value: estimate V(s_T) for the final state
        with torch.no_grad():
            last_state = torch.FloatTensor(self._states[-1]).unsqueeze(0).to(self.device)
            last_value = self.value_net(last_state).cpu().item()

        rollout.compute_gae(
            last_value=last_value,
            gamma=self.trainer.gamma,
            gae_lambda=self.trainer.gae_lambda,
        )

        # PPO update
        metrics = self.trainer.update(rollout)

        # Add AMRA-specific metrics
        metrics["episode_reward_mean"] = np.mean(self._episode_rewards) if self._episode_rewards else 0
        metrics["episode_reward_total"] = np.sum(self._episode_rewards) if self._episode_rewards else 0

        if self._episode_reward_components:
            components = self._episode_reward_components
            metrics["reward_prediction_mean"] = np.mean([c["prediction"] for c in components])
            metrics["reward_smoothness_mean"] = np.mean([c["smoothness"] for c in components])
            metrics["reward_stability_mean"] = np.mean([c["stability"] for c in components])
            metrics["improvement_ratio_mean"] = np.mean([c["improvement_ratio"] for c in components])

        # Clear rollout storage
        self._clear_rollout()

        return metrics

    def reset_episode(self) -> None:
        """Reset state for a new episode.

        Resets the reward function's action history and internal tracking.
        Does NOT reset the rollout buffer — call update() for that.
        """
        self._prev_action = self.action_space.get_default_action()
        self._prev_error = 0.0
        self.reward_fn.reset()
        self._episode_rewards = []
        self._episode_reward_components = []

    def _clear_rollout(self) -> None:
        """Clear the rollout storage after PPO update."""
        self._states.clear()
        self._actions.clear()
        self._log_probs.clear()
        self._rewards.clear()
        self._values.clear()
        self._dones.clear()
        self._episode_rewards.clear()
        self._episode_reward_components.clear()

    def save(self, path: str) -> None:
        """Save the agent's policy and value networks.

        Args:
            path: File path for the checkpoint (e.g., "checkpoints/amra_best.pt").
        """
        torch.save({
            "policy_state_dict": self.policy.state_dict(),
            "value_state_dict": self.value_net.state_dict(),
            "optimizer_state_dict": self.trainer.optimizer.state_dict(),
        }, path)
        logger.info(f"AMRA agent saved to {path}")

    def load(self, path: str) -> None:
        """Load the agent's policy and value networks.

        Args:
            path: File path of the checkpoint.
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.value_net.load_state_dict(checkpoint["value_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logger.info(f"AMRA agent loaded from {path}")

    def get_action_stats(self) -> Dict[str, float]:
        """Get statistics about the current action distribution.

        Useful for monitoring AMRA's behavior during training.
        Shows what indicator configurations AMRA is currently producing.

        Returns:
            Dictionary with mean and std of each action dimension.
        """
        if not self._actions:
            return {}

        actions = np.array(self._actions)
        stats = {}
        for dim in self.action_space.dimensions:
            vals = actions[:, dim.index]
            decoded = dim.low + vals * (dim.high - dim.low)
            stats[f"{dim.name}_mean"] = float(np.mean(decoded))
            stats[f"{dim.name}_std"] = float(np.std(decoded))

        return stats
