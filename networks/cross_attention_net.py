from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from networks.masked_net import _extract_obs_and_mask


class CrossAttentionBackbone(nn.Module):
    def __init__(
        self,
        agent_dim: int = 7,
        weed_dim: int = 7,
        n_max: int = 16,
        embed_dim: int = 64,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        self.agent_dim = agent_dim
        self.weed_dim = weed_dim
        self.n_max = n_max
        self.embed_dim = embed_dim

        self.agent_embed = nn.Sequential(
            nn.Linear(agent_dim, embed_dim),
            nn.ReLU(),
        )
        self.weed_embed = nn.Sequential(
            nn.Linear(weed_dim, embed_dim),
            nn.ReLU(),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=n_heads,
            batch_first=True,
        )

    def forward(self, obs: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = next(self.parameters()).device
        x, mask = _extract_obs_and_mask(obs, device=device)
        batch_size = x.shape[0]

        agent_obs = x[:, :self.agent_dim]
        weed_start = self.agent_dim
        weed_end = weed_start + self.n_max * self.weed_dim
        weed_obs = x[:, weed_start:weed_end].reshape(batch_size, self.n_max, self.weed_dim)

        weed_weight = weed_obs[:, :, -1]
        key_padding_mask = weed_weight == 0.0
        all_empty = key_padding_mask.all(dim=-1)
        if all_empty.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_empty, 0] = False

        agent_emb = self.agent_embed(agent_obs)
        weed_emb = self.weed_embed(weed_obs)
        query = agent_emb.unsqueeze(1)
        attn_out, _attn_weights = self.cross_attn(
            query,
            weed_emb,
            weed_emb,
            key_padding_mask=key_padding_mask,
            average_attn_weights=False,
        )
        context = attn_out.squeeze(1)
        return context, agent_obs, weed_emb, key_padding_mask, mask


class CrossAttentionMaskedActor(nn.Module):
    NEG_INF = -1e9

    def __init__(
        self,
        state_shape: Sequence[int],
        action_shape: int,
        agent_dim: int = 7,
        weed_dim: int = 7,
        n_max: int = 16,
        motion_dim: int = 3,
        task_dim: int = 17,
        embed_dim: int = 64,
        n_heads: int = 4,
        value_hidden: int = 128,
        mask_empty_logits: bool = True,
        use_action_mask: bool = True,
    ) -> None:
        super().__init__()
        _ = state_shape
        self.action_dim = int(np.prod(action_shape))
        self.motion_dim = motion_dim
        self.task_dim = task_dim
        self.mask_empty_logits = mask_empty_logits
        self.use_action_mask = use_action_mask
        assert self.action_dim == motion_dim * task_dim, (
            f"action_dim {self.action_dim} != motion_dim*task_dim "
            f"{motion_dim}*{task_dim}={motion_dim * task_dim}"
        )

        self.backbone = CrossAttentionBackbone(
            agent_dim=agent_dim,
            weed_dim=weed_dim,
            n_max=n_max,
            embed_dim=embed_dim,
            n_heads=n_heads,
        )
        self.motion_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, motion_dim),
        )
        self.strike_score = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )
        self.cool_score = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(self, obs: Any, state: Any = None, info: Any = None):
        _ = info
        context, _agent_obs, weed_emb, key_padding_mask, mask = self.backbone(obs)

        context_exp = context.unsqueeze(1).expand(-1, weed_emb.shape[1], -1)
        strike_in = torch.cat([context_exp, weed_emb], dim=-1)
        strike_logits = self.strike_score(strike_in).squeeze(-1)
        if self.use_action_mask and self.mask_empty_logits:
            strike_logits = strike_logits.masked_fill(key_padding_mask, self.NEG_INF)

        cool_logit = self.cool_score(context)
        task_logits = torch.cat([cool_logit, strike_logits], dim=-1)
        if self.motion_dim == 1:
            flat_logits = task_logits
        else:
            motion_logits = self.motion_head(context)
            flat_logits = (
                motion_logits.unsqueeze(-1) + task_logits.unsqueeze(-2)
            ).reshape(context.shape[0], -1)

        if self.use_action_mask and mask is not None:
            flat_logits = flat_logits + (1.0 - mask) * self.NEG_INF
        return flat_logits, state


class CrossAttentionCritic(nn.Module):
    def __init__(
        self,
        state_shape: Sequence[int],
        agent_dim: int = 7,
        weed_dim: int = 7,
        n_max: int = 16,
        embed_dim: int = 64,
        n_heads: int = 4,
        value_hidden: int = 128,
        backbone: Optional[CrossAttentionBackbone] = None,
    ) -> None:
        super().__init__()
        _ = state_shape
        if backbone is None:
            self.backbone = CrossAttentionBackbone(
                agent_dim=agent_dim,
                weed_dim=weed_dim,
                n_max=n_max,
                embed_dim=embed_dim,
                n_heads=n_heads,
            )
        else:
            assert backbone.agent_dim == agent_dim, f"backbone.agent_dim {backbone.agent_dim} != {agent_dim}"
            assert backbone.weed_dim == weed_dim, f"backbone.weed_dim {backbone.weed_dim} != {weed_dim}"
            assert backbone.n_max == n_max, f"backbone.n_max {backbone.n_max} != {n_max}"
            assert backbone.embed_dim == embed_dim, f"backbone.embed_dim {backbone.embed_dim} != {embed_dim}"
            self.backbone = backbone
        self.value_head = nn.Sequential(
            nn.Linear(embed_dim + agent_dim, value_hidden),
            nn.ReLU(),
            nn.Linear(value_hidden, value_hidden),
            nn.ReLU(),
            nn.Linear(value_hidden, 1),
        )

    def forward(self, obs: Any) -> torch.Tensor:
        context, agent_obs, _weed_emb, _key_padding_mask, _mask = self.backbone(obs)
        value_in = torch.cat([context, agent_obs], dim=-1)
        return self.value_head(value_in).squeeze(-1)
