from typing import Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCriticNet(nn.Module):
    """Separate actor and critic networks used by the PPO agent."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()

        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight)
                nn.init.constant_(module.bias, 0.0)

        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return action logits and scalar state-value estimates."""
        logits = self.actor(obs)
        values = self.critic(obs).squeeze(-1)
        return logits, values

    def sample_action(
        self, obs: torch.Tensor
    ) -> Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample an action and return action statistics with gradients."""
        actions, log_probs, entropy, values = self.sample_actions(obs)
        return (
            actions.item(),
            log_probs,
            entropy,
            values,
        )

    def sample_actions(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions for one or a batch of observations."""
        logits, values = self.forward(obs)
        distribution = Categorical(logits=logits)
        actions = distribution.sample()
        return (
            actions,
            distribution.log_prob(actions),
            distribution.entropy(),
            values,
        )

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate stored actions under the current policy."""
        logits, values = self.forward(obs)
        distribution = Categorical(logits=logits)
        log_probs = distribution.log_prob(actions)
        entropy = distribution.entropy()
        return log_probs, entropy, values

    def get_action(self, obs: torch.Tensor) -> int:
        """Return the greedy action for evaluation."""
        with torch.no_grad():
            logits, _ = self.forward(obs)
            return torch.argmax(logits).item()

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Return a detached state-value estimate for bootstrapping."""
        with torch.no_grad():
            _, value = self.forward(obs)
            return value
