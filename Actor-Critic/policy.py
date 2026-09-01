from typing import Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCriticNet(nn.Module):
    """Separate policy and value networks used by the Actor-Critic agent."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()

        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return action logits and the scalar state-value estimate."""
        logits = self.actor(obs)
        value = self.critic(obs).squeeze(-1)
        return logits, value

    def sample_action(
        self, obs: torch.Tensor
    ) -> Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample an action and return its log-probability, entropy and value."""
        logits, value = self.forward(obs)
        distribution = Categorical(logits=logits)
        action = distribution.sample()
        return (
            action.item(),
            distribution.log_prob(action),
            distribution.entropy(),
            value,
        )

    def get_action(self, obs: torch.Tensor) -> int:
        """Return the greedy action for evaluation."""
        with torch.no_grad():
            logits, _ = self.forward(obs)
            return torch.argmax(logits).item()

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Return a detached value estimate for bootstrapping."""
        with torch.no_grad():
            _, value = self.forward(obs)
            return value
