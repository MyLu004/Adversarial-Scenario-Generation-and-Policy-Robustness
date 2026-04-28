"""
rl/policy.py
------------
PPO Actor-Critic for the CARLA driving environment.

Observation dim : 910  (flattened 70×13 token tensor)
Action dim      : 3    (steer ∈ [-1,1], throttle ∈ [0,1], brake ∈ [0,1])
"""

import sys
import math
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
from torch.distributions import Normal

OBS_DIM = 910
ACT_DIM = 3


def _mlp(in_dim: int, hidden: int, out_dim: int, out_scale: float = 1.0) -> nn.Sequential:
    layers = [
        nn.Linear(in_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, out_dim),
    ]
    for m in layers:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight)
            nn.init.zeros_(m.bias)
    # Scale final layer
    layers[-1].weight.data.mul_(out_scale)
    return nn.Sequential(*layers)


class DrivePolicy(nn.Module):
    """
    Separate actor and critic MLPs sharing no weights.

    forward(obs) → (action_mean, log_std, value)
    act(obs)     → (action, log_prob, value)   — samples, used during rollout
    evaluate(obs, action) → (log_prob, entropy, value)  — used in PPO update
    """

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, hidden: int = 256):
        super().__init__()
        self.actor  = _mlp(obs_dim, hidden, act_dim, out_scale=0.01)
        self.critic = _mlp(obs_dim, hidden, 1,       out_scale=1.0)
        # Learned log_std: one value per action dimension, not input-dependent
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def forward(self, obs: torch.Tensor):
        mean  = self.actor(obs)
        value = self.critic(obs).squeeze(-1)
        return mean, self.log_std, value

    def act(self, obs: torch.Tensor):
        """Sample action during rollout. Returns (action, log_prob, value)."""
        mean, log_std, value = self.forward(obs)
        dist   = Normal(mean, log_std.exp())
        action = dist.sample()
        log_p  = dist.log_prob(action).sum(-1)   # sum over action dims
        return action, log_p, value

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        """Evaluate stored actions during PPO update."""
        mean, log_std, value = self.forward(obs)
        dist    = Normal(mean, log_std.exp())
        log_p   = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return log_p, entropy, value

    def get_action_numpy(self, obs_np: np.ndarray, device: torch.device) -> np.ndarray:
        """Convenience: obs as numpy → action as numpy (no grad)."""
        with torch.no_grad():
            obs    = torch.from_numpy(obs_np).float().unsqueeze(0).to(device)
            action, _, _ = self.act(obs)
        return action.squeeze(0).cpu().numpy()
