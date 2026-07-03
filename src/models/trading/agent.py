"""
Trading Agent — Level 3 of the AMRL Framework.

Purpose:
    The Trading Agent uses the full market representation (from frozen
    AMRA + TFT) to make trading decisions. It learns a risk-adjusted
    trading policy using PPO.

    This is the FINAL layer — it uses everything below it:
    Level 0 (Encoder) → Level 1 (AMRA) → Level 2 (TFT) → Level 3 (HERE)

How the Trading Agent Differs from AMRA:
    - AMRA: Configures indicator parameters (meta-RL)
    - Trading Agent: Makes direct buy/sell/hold decisions

    The Trading Agent is NOT meta-RL. It's a standard continuous-action
    RL agent that operates in the MarketTradingEnv. Its observation
    includes AMRA-adapted predictions, giving it the full benefit of
    the framework.

State Space:
    [market_embedding | adaptive_indicators | tft_predictions | portfolio_state | time]
    (This is exactly what MarketTradingEnv provides)

Action Space:
    [direction (0=sell, 0.5=hold, 1=buy)] × [size (fraction of portfolio)]
    2-dimensional continuous in [0, 1]

Training:
    Standard PPO on the MarketTradingEnv with:
    - Multi-objective reward (PnL + Sharpe + Drawdown + Cost)
    - Early termination on ruin (>50% loss)
    - Evaluation on held-out test period

Dependencies:
    - src.training.ppo (reused, not duplicated)
    - src.environment.market_env
    - src.models.amra.agent (frozen, for action generation)
    - src.utils.config

Example Usage:
    >>> agent = TradingAgent(obs_dim, config)
    >>> action = agent.act(observation)
    >>> agent.store_transition(obs, action, log_prob, reward, value, done)
    >>> metrics = agent.update()
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.training.ppo import (
    ContinuousPolicy,
    ValueNetwork,
    PPOTrainer,
    RolloutBuffer,
)

logger = logging.getLogger(__name__)


class TradingAgent:
    """Level 3 Trading Agent using PPO.

    Wraps the PPO components with trading-specific logic:
    - Action decoding (direction + size → trade instruction)
    - State tracking
    - Checkpoint management

    The agent's policy is deliberately simple (2 outputs) to focus
    the complexity in the representation learning layers (AMRA + TFT),
    not in the final decision layer. This is a key architectural choice.
    """

    def __init__(
        self,
        obs_dim: int,
        hidden_dims: Optional[List[int]] = None,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coeff: float = 0.005,
        value_coeff: float = 0.5,
        max_grad_norm: float = 0.5,
        num_epochs: int = 10,
        batch_size: int = 128,
        device: str = "cpu",
    ) -> None:
        """Initialize the Trading Agent.

        Args:
            obs_dim: Observation dimension from MarketTradingEnv.
            hidden_dims: Policy/value network hidden layer dims.
            learning_rate: Adam learning rate.
            gamma: Discount factor.
            gae_lambda: GAE lambda.
            clip_epsilon: PPO clipping.
            entropy_coeff: Entropy bonus.
            value_coeff: Value loss weight.
            max_grad_norm: Gradient norm clipping.
            num_epochs: PPO update epochs.
            batch_size: Mini-batch size.
            device: Compute device.
        """
        if hidden_dims is None:
            hidden_dims = [256, 256, 128]

        self.device = device
        self.obs_dim = obs_dim
        self.action_dim = 2  # [direction, size]

        self.policy = ContinuousPolicy(
            state_dim=obs_dim,
            action_dim=self.action_dim,
            hidden_dims=hidden_dims,
            output_activation="sigmoid",
        ).to(device)

        self.value_net = ValueNetwork(
            state_dim=obs_dim,
            hidden_dims=hidden_dims,
        ).to(device)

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

        # Rollout storage
        self._states: List[np.ndarray] = []
        self._actions: List[np.ndarray] = []
        self._log_probs: List[float] = []
        self._rewards: List[float] = []
        self._values: List[float] = []
        self._dones: List[float] = []

        total_params = (
            sum(p.numel() for p in self.policy.parameters())
            + sum(p.numel() for p in self.value_net.parameters())
        )
        logger.info(
            f"TradingAgent initialized: "
            f"obs_dim={obs_dim}, action_dim={self.action_dim}, "
            f"total_params={total_params:,}"
        )

    def act(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, float, float]:
        """Select a trading action.

        Args:
            obs: Current observation, shape (obs_dim,).
            deterministic: If True, use policy mean (no exploration).

        Returns:
            Tuple of (action, log_prob, value).
            action: [direction, size] both in [0, 1].
        """
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action, log_prob = self.policy.act(obs_tensor, deterministic=deterministic)
            value = self.value_net(obs_tensor)

        return (
            action.cpu().numpy().squeeze(0),
            log_prob.cpu().item(),
            value.cpu().item(),
        )

    def store_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
    ) -> None:
        """Store a single environment transition."""
        self._states.append(obs)
        self._actions.append(action)
        self._log_probs.append(log_prob)
        self._rewards.append(reward)
        self._values.append(value)
        self._dones.append(float(done))

    def update(self) -> Dict[str, float]:
        """Perform PPO update using stored transitions.

        Returns:
            Training metrics dictionary.
        """
        if len(self._states) == 0:
            raise RuntimeError("No transitions stored.")

        rollout = RolloutBuffer(
            states=torch.FloatTensor(np.array(self._states)),
            actions=torch.FloatTensor(np.array(self._actions)),
            log_probs=torch.FloatTensor(np.array(self._log_probs)),
            rewards=torch.FloatTensor(np.array(self._rewards)),
            values=torch.FloatTensor(np.array(self._values)),
            dones=torch.FloatTensor(np.array(self._dones)),
        )

        with torch.no_grad():
            last_state = torch.FloatTensor(self._states[-1]).unsqueeze(0).to(self.device)
            last_value = self.value_net(last_state).cpu().item()

        rollout.compute_gae(
            last_value=last_value,
            gamma=self.trainer.gamma,
            gae_lambda=self.trainer.gae_lambda,
        )

        metrics = self.trainer.update(rollout)
        self._clear_rollout()
        return metrics

    def _clear_rollout(self) -> None:
        """Clear stored transitions."""
        self._states.clear()
        self._actions.clear()
        self._log_probs.clear()
        self._rewards.clear()
        self._values.clear()
        self._dones.clear()

    def save(self, path: str) -> None:
        """Save policy and value checkpoints."""
        torch.save({
            "policy_state_dict": self.policy.state_dict(),
            "value_state_dict": self.value_net.state_dict(),
            "optimizer_state_dict": self.trainer.optimizer.state_dict(),
            "obs_dim": self.obs_dim,
        }, path)
        logger.info(f"TradingAgent saved to {path}")

    def load(self, path: str) -> None:
        """Load policy and value from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.value_net.load_state_dict(checkpoint["value_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logger.info(f"TradingAgent loaded from {path}")
