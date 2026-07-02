from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


def _extract_obs_and_mask(obs: Any, device: torch.device) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if isinstance(obs, dict):
        x = obs["obs"]
        m = obs.get("mask")
    elif hasattr(obs, "obs"):
        x = obs.obs
        m = getattr(obs, "mask", None)
    else:
        x = obs
        m = None

    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x, dtype=torch.float32, device=device)
    else:
        x = x.to(device=device, dtype=torch.float32)

    if m is not None:
        if not isinstance(m, torch.Tensor):
            m = torch.as_tensor(m, dtype=torch.float32, device=device)
        else:
            m = m.to(device=device, dtype=torch.float32)

    return x, m


class _MLPBackbone(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: Sequence[int] = (128, 128),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(prev, hidden))
            layers.append(nn.ReLU())
            prev = hidden
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class QNet(nn.Module):
    def __init__(
        self,
        state_shape: Sequence[int],
        action_shape: int,
        hidden_sizes: Sequence[int] = (128, 128),
    ) -> None:
        super().__init__()
        input_dim = int(np.prod(state_shape))
        self.action_dim = int(np.prod(action_shape))
        self.backbone = _MLPBackbone(input_dim, self.action_dim, hidden_sizes)

    def forward(self, obs: Any, state: Any = None, info: Any = None):
        device = next(self.parameters()).device
        x, _ = _extract_obs_and_mask(obs, device=device)
        return self.backbone(x), state


class MaskedActor(nn.Module):
    NEG_INF = -1e9

    def __init__(
        self,
        state_shape: Sequence[int],
        action_shape: int,
        hidden_sizes: Sequence[int] = (128, 128),
    ) -> None:
        super().__init__()
        input_dim = int(np.prod(state_shape))
        self.action_dim = int(np.prod(action_shape))
        self.backbone = _MLPBackbone(input_dim, self.action_dim, hidden_sizes)

    def forward(self, obs: Any, state: Any = None, info: Any = None):
        device = next(self.parameters()).device
        x, mask = _extract_obs_and_mask(obs, device=device)
        logits = self.backbone(x)
        if mask is not None:
            logits = logits + (1.0 - mask) * self.NEG_INF
        return logits, state


class Critic(nn.Module):
    def __init__(
        self,
        state_shape: Sequence[int],
        hidden_sizes: Sequence[int] = (128, 128),
    ) -> None:
        super().__init__()
        input_dim = int(np.prod(state_shape))
        self.backbone = _MLPBackbone(input_dim, 1, hidden_sizes)

    def forward(self, obs: Any) -> torch.Tensor:
        device = next(self.parameters()).device
        x, _ = _extract_obs_and_mask(obs, device=device)
        return self.backbone(x).squeeze(-1)


def categorical_from_logits(logits: torch.Tensor):
    return torch.distributions.Categorical(logits=logits)
