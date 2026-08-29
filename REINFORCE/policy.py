import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

import random
from typing import Tuple

class PolicyNet(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)

    def sample_action(self, obs: torch.Tensor) -> Tuple[int, torch.Tensor]:
        """训练采样：返回动作及对应的 log_prob (保留梯度)"""
        logits = self.forward(obs)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action.item(), dist.log_prob(action)

    def get_action(self, obs: torch.Tensor) -> int:
        """评估贪心：返回概率最大的动作"""
        with torch.no_grad():
            logits = self.forward(obs)
            return torch.argmax(logits).item()
        