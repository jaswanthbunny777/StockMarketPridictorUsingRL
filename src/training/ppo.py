"""
Proximal Policy Optimization (PPO) — Clean Implementation.

Purpose:
    A clean, well-documented implementation of PPO for continuous action spaces.
    Used by both AMRA (Level 1) and the Trading Agent (Level 3).

Why PPO?
    PPO is the most widely used policy gradient algorithm because:
    1. Stability: clipped objective prevents catastrophic policy updates
    2. Sample efficiency: reuses data across multiple update epochs
    3. Simplicity: easy to implement correctly (unlike TRPO)
    4. Versatility: works with both discrete and continuous actions
    5. Track record: used in ChatGPT (RLHF), OpenAI Five, many papers

    Alternatives considered:
    - TRPO: Theoretically principled but complex to implement (KL constraint)
    - SAC: Better for continuous control but requires replay buffer
    - A2C: Simpler but less stable than PPO
    - TD3: Deterministic policy — not suitable for exploration in our setting

Mathematical Foundation:

    PPO Objective:
        L^CLIP(θ) = E_t[ min(r_t(θ) · A_t, clip(r_t(θ), 1-ε, 1+ε) · A_t) ]

    Where:
        r_t(θ) = π_θ(a_t|s_t) / π_{θ_old}(a_t|s_t)   ← probability ratio
        A_t = GAE advantage estimate
        ε = 0.2 (clipping parameter)

    The min + clip ensures the policy doesn't change too much in one update.
    If the policy improves (r > 1) and advantage is positive, the improvement
    is capped at (1+ε). If the policy gets worse (r < 1), there's no floor
    beyond (1-ε).

    GAE (Generalized Advantage Estimation):
        A_t = Σ_{l=0}^{T-t} (γλ)^l · δ_{t+l}
        δ_t = r_t + γ·V(s_{t+1}) - V(s_t)

    GAE balances bias vs. variance in advantage estimation:
    - λ=0: TD(0) — low variance, high bias (uses only 1-step returns)
    - λ=1: Monte Carlo — high variance, low bias (uses full returns)
    - λ=0.95: Good practical compromise (default)

Reference:
    Schulman et al., "Proximal Policy Optimization Algorithms", 2017

Dependencies:
    - torch
    - torch.nn
    - numpy

Example Usage:
    >>> ppo = PPOTrainer(policy, value_net, config)
    >>> for episode in range(num_episodes):
    ...     rollout = collect_rollout(env, policy)
    ...     metrics = ppo.update(rollout)
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


@dataclass
class RolloutBuffer:
    """Buffer to store a complete rollout (trajectory) for PPO updates.

    Stores state-action-reward tuples from environment interaction.
    Computes advantages and returns after the rollout is complete.

    All tensors have shape (rollout_length, ...) unless specified.

    Attributes:
        states: Observed states, (T, state_dim)
        actions: Actions taken, (T, action_dim)
        log_probs: Log probabilities of actions under the old policy, (T,)
        rewards: Rewards received, (T,)
        values: Value estimates V(s), (T,)
        dones: Episode termination flags, (T,)
        advantages: GAE advantages (computed post-rollout), (T,)
        returns: Discounted returns (computed post-rollout), (T,)
    """

    states: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor
    values: torch.Tensor
    dones: torch.Tensor
    advantages: Optional[torch.Tensor] = None
    returns: Optional[torch.Tensor] = None

    def compute_gae(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        """Compute Generalized Advantage Estimation (GAE).

        GAE provides a tunable bias-variance tradeoff for advantage estimation.

        Algorithm:
            For t = T-1, T-2, ..., 0:
                δ_t = r_t + γ·V(s_{t+1})·(1 - done_t) - V(s_t)
                A_t = δ_t + γ·λ·(1 - done_t)·A_{t+1}

            Returns = Advantages + Values

        Args:
            last_value: V(s_T) — value of the state after the last action.
            gamma: Discount factor (0.99 typical).
            gae_lambda: GAE lambda (0.95 typical).
        """
        T = len(self.rewards)
        advantages = torch.zeros(T, dtype=torch.float32)
        last_gae = 0.0

        for t in reversed(range(T)):
            if t == T - 1:
                next_value = last_value
            else:
                next_value = self.values[t + 1].item()

            # Temporal difference error
            delta = (
                self.rewards[t].item()
                + gamma * next_value * (1.0 - self.dones[t].item())
                - self.values[t].item()
            )

            # GAE recursive formula
            last_gae = delta + gamma * gae_lambda * (1.0 - self.dones[t].item()) * last_gae
            advantages[t] = last_gae

        self.advantages = advantages
        self.returns = advantages + self.values

    def get_batches(self, batch_size: int) -> list:
        """Split rollout into random mini-batches for PPO updates.

        Args:
            batch_size: Number of samples per mini-batch.

        Returns:
            List of index arrays, each of length batch_size.
        """
        T = len(self.states)
        indices = np.random.permutation(T)
        batches = []
        for start in range(0, T, batch_size):
            end = min(start + batch_size, T)
            batches.append(indices[start:end])
        return batches


class ContinuousPolicy(nn.Module):
    """Policy network for continuous action spaces.

    Outputs a Gaussian distribution over actions.
    The mean (μ) is predicted by a neural network.
    The log standard deviation (log σ) is a learned parameter
    (state-independent, following PPO convention).

    Architecture:
        state → Linear → LayerNorm → GELU
              → Linear → LayerNorm → GELU
              → Linear → LayerNorm → GELU

        μ branch:     Linear → output_activation (sigmoid for bounded)
        log_σ branch: nn.Parameter (learned, clamped to [-5, 2])

    Why learned log_σ (not state-dependent)?
        - Simpler and more stable in practice
        - State-dependent σ can lead to collapse (σ → 0)
        - log_σ prevents negative std (exponentiated during sampling)
        - PPO paper uses learned log_σ as default
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: list = None,
        activation: str = "gelu",
        output_activation: str = "sigmoid",
        action_low: Optional[np.ndarray] = None,
        action_high: Optional[np.ndarray] = None,
    ) -> None:
        """Initialize the policy network.

        Args:
            state_dim: Dimension of the state/observation.
            action_dim: Dimension of the action space.
            hidden_dims: Hidden layer dimensions. Default: [256, 256, 128].
            activation: Activation function.
            output_activation: Output activation ("sigmoid" for [0,1], "tanh" for [-1,1]).
            action_low: Lower bounds of the action space (for scaling).
            action_high: Upper bounds of the action space (for scaling).
        """
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 256, 128]

        self.action_dim = action_dim
        self.output_activation = output_activation

        # Action space bounds (for scaling)
        if action_low is not None:
            self.register_buffer("action_low", torch.FloatTensor(action_low))
            self.register_buffer("action_high", torch.FloatTensor(action_high))
        else:
            self.action_low = None
            self.action_high = None

        # Choose activation
        act_fns = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}
        act_cls = act_fns.get(activation, nn.GELU)

        # Build hidden layers
        layers = []
        prev_dim = state_dim
        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.LayerNorm(dim),
                act_cls(),
            ])
            prev_dim = dim

        self.backbone = nn.Sequential(*layers)

        # Mean head
        self.mu_head = nn.Linear(prev_dim, action_dim)

        # Learnable log standard deviation
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights."""
        for module in self.backbone.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)

        # Small initial μ for exploration
        nn.init.orthogonal_(self.mu_head.weight, gain=0.01)
        nn.init.zeros_(self.mu_head.bias)

    def forward(
        self,
        state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute action mean and log_std.

        Args:
            state: (B, state_dim)

        Returns:
            mu: (B, action_dim) — action mean
            log_std: (action_dim,) — log standard deviation
        """
        features = self.backbone(state)
        mu = self.mu_head(features)

        # Apply output activation
        if self.output_activation == "sigmoid":
            mu = torch.sigmoid(mu)
        elif self.output_activation == "tanh":
            mu = torch.tanh(mu)

        # Clamp log_std to prevent extreme values
        log_std = self.log_std.clamp(-5.0, 2.0)

        return mu, log_std

    def get_distribution(
        self,
        state: torch.Tensor,
    ) -> Normal:
        """Get the action distribution for the given state.

        Args:
            state: (B, state_dim)

        Returns:
            Normal distribution over actions.
        """
        mu, log_std = self.forward(state)
        # Guard against NaN weights corrupting the output
        if torch.isnan(mu).any():
            mu = torch.nan_to_num(mu, nan=0.5)   # safe fallback: neutral action
        std = log_std.exp()
        return Normal(mu, std)

    def act(
        self,
        state: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample an action from the policy.

        Args:
            state: (B, state_dim) or (state_dim,)
            deterministic: If True, return the mean (no sampling).

        Returns:
            action: (B, action_dim) — sampled (or mean) action
            log_prob: (B,) — log probability of the sampled action
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)

        dist = self.get_distribution(state)

        if deterministic:
            action = dist.mean
        else:
            action = dist.sample()

        # Clamp to valid range
        if self.output_activation == "sigmoid":
            action = action.clamp(0.0, 1.0)
        elif self.output_activation == "tanh":
            action = action.clamp(-1.0, 1.0)

        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob

    def evaluate(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log probabilities and entropy for given state-action pairs.

        Used during PPO update to compute the probability ratio.

        Args:
            states: (B, state_dim)
            actions: (B, action_dim)

        Returns:
            log_probs: (B,) — log probability of each action
            entropy: (B,) — entropy of the distribution (for exploration bonus)
        """
        dist = self.get_distribution(states)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_probs, entropy


class ValueNetwork(nn.Module):
    """Value network V(s) for PPO advantage estimation.

    Estimates the expected return from a given state.
    Architecture mirrors the policy network but outputs a single scalar.
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dims: list = None,
        activation: str = "gelu",
    ) -> None:
        """Initialize the value network.

        Args:
            state_dim: Dimension of the state/observation.
            hidden_dims: Hidden layer dimensions.
            activation: Activation function.
        """
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 256, 128]

        act_fns = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}
        act_cls = act_fns.get(activation, nn.GELU)

        layers = []
        prev_dim = state_dim
        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.LayerNorm(dim),
                act_cls(),
            ])
            prev_dim = dim

        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights."""
        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Estimate state value.

        Args:
            state: (B, state_dim)

        Returns:
            (B,) — Estimated value for each state.
        """
        return self.net(state).squeeze(-1)


class PPOTrainer:
    """PPO training loop implementation.

    Handles the update step: takes a rollout buffer and performs
    multiple epochs of mini-batch updates on the policy and value networks.

    This trainer is SHARED between AMRA and the Trading Agent.
    The only difference is the policy/value networks and rollout data.
    """

    def __init__(
        self,
        policy: ContinuousPolicy,
        value_net: ValueNetwork,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coeff: float = 0.01,
        value_coeff: float = 0.5,
        max_grad_norm: float = 0.5,
        num_epochs: int = 10,
        batch_size: int = 64,
        device: str = "cpu",
    ) -> None:
        """Initialize the PPO trainer.

        Args:
            policy: Policy network (outputs action distribution).
            value_net: Value network (estimates V(s)).
            learning_rate: Adam learning rate.
            gamma: Discount factor.
            gae_lambda: GAE lambda.
            clip_epsilon: PPO clipping parameter.
            entropy_coeff: Weight for entropy bonus (encourages exploration).
            value_coeff: Weight for value loss.
            max_grad_norm: Maximum gradient norm for clipping.
            num_epochs: Number of PPO update epochs per rollout.
            batch_size: Mini-batch size for updates.
            device: "cpu" or "cuda".
        """
        self.policy = policy
        self.value_net = value_net
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coeff = entropy_coeff
        self.value_coeff = value_coeff
        self.max_grad_norm = max_grad_norm
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.device = device

        # Single optimizer for both networks
        self.optimizer = torch.optim.Adam(
            list(policy.parameters()) + list(value_net.parameters()),
            lr=learning_rate,
        )

    def update(self, rollout: RolloutBuffer) -> Dict[str, float]:
        """Perform PPO update using the collected rollout.

        This is the core of the PPO algorithm:
        1. Compute advantages via GAE
        2. For each epoch:
            a. Shuffle and split rollout into mini-batches
            b. For each mini-batch:
                - Compute probability ratio r_t(θ)
                - Compute clipped policy loss
                - Compute value loss
                - Compute entropy bonus
                - Combined loss and backprop

        Args:
            rollout: Completed rollout buffer with computed advantages.

        Returns:
            Dictionary of training metrics:
                'policy_loss': Mean policy loss across all updates
                'value_loss': Mean value loss
                'entropy': Mean entropy
                'approx_kl': Approximate KL divergence (for monitoring)
                'clip_fraction': Fraction of updates that were clipped
        """
        # Move to device
        states = rollout.states.to(self.device)
        actions = rollout.actions.to(self.device)
        old_log_probs = rollout.log_probs.to(self.device)
        advantages = rollout.advantages.to(self.device)
        returns = rollout.returns.to(self.device)

        # Normalize advantages (critical for stable training)
        # Guard against single-sample batches where std() is undefined (returns NaN)
        if advantages.numel() > 1:
            adv_std = advantages.std()
            if not torch.isnan(adv_std) and adv_std > 1e-8:
                advantages = (advantages - advantages.mean()) / (adv_std + 1e-8)
            else:
                advantages = advantages - advantages.mean()  # centre only, no scaling

        # Track metrics
        all_policy_losses = []
        all_value_losses = []
        all_entropies = []
        all_kls = []
        all_clip_fractions = []

        for epoch in range(self.num_epochs):
            for batch_indices in rollout.get_batches(self.batch_size):
                batch_idx = torch.LongTensor(batch_indices).to(self.device)

                # Extract mini-batch
                mb_states = states[batch_idx]
                mb_actions = actions[batch_idx]
                mb_old_log_probs = old_log_probs[batch_idx]
                mb_advantages = advantages[batch_idx]
                mb_returns = returns[batch_idx]

                # ── Policy loss ──

                # New log probs and entropy
                new_log_probs, entropy = self.policy.evaluate(mb_states, mb_actions)

                # Probability ratio
                ratio = torch.exp(new_log_probs - mb_old_log_probs)

                # Clipped surrogate objective
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * mb_advantages

                policy_loss = -torch.min(surr1, surr2).mean()

                # ── Value loss ──

                new_values = self.value_net(mb_states)
                value_loss = F.mse_loss(new_values, mb_returns)

                # ── Entropy bonus ──

                entropy_loss = -entropy.mean()

                # ── Combined loss ──

                total_loss = (
                    policy_loss
                    + self.value_coeff * value_loss
                    + self.entropy_coeff * entropy_loss
                )

                # ── Gradient step ──

                self.optimizer.zero_grad()
                total_loss.backward()

                # Skip update if gradients are NaN (can happen with extreme rewards)
                params = list(self.policy.parameters()) + list(self.value_net.parameters())
                has_nan_grad = any(
                    p.grad is not None and torch.isnan(p.grad).any()
                    for p in params
                )
                if not has_nan_grad and not torch.isnan(total_loss):
                    nn.utils.clip_grad_norm_(params, self.max_grad_norm)
                    self.optimizer.step()
                else:
                    self.optimizer.zero_grad()  # discard bad gradients

                # ── Metrics ──

                with torch.no_grad():
                    approx_kl = (mb_old_log_probs - new_log_probs).mean().item()
                    clip_fraction = (
                        (torch.abs(ratio - 1.0) > self.clip_epsilon).float().mean().item()
                    )

                all_policy_losses.append(policy_loss.item())
                all_value_losses.append(value_loss.item())
                all_entropies.append(-entropy_loss.item())
                all_kls.append(approx_kl)
                all_clip_fractions.append(clip_fraction)

        return {
            "policy_loss": np.mean(all_policy_losses),
            "value_loss": np.mean(all_value_losses),
            "entropy": np.mean(all_entropies),
            "approx_kl": np.mean(all_kls),
            "clip_fraction": np.mean(all_clip_fractions),
        }
