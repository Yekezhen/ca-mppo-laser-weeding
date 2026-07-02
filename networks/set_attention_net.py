from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from networks.masked_net import _extract_obs_and_mask


class _SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_hidden: int = 0,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.ff = None
        self.ff_norm = None
        if ff_hidden > 0:
            self.ff = nn.Sequential(
                nn.Linear(embed_dim, ff_hidden),
                nn.ReLU(),
                nn.Linear(ff_hidden, embed_dim),
            )
            self.ff_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        tokens: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_out, _attn_weights = self.self_attn(
            tokens,
            tokens,
            tokens,
            key_padding_mask=key_padding_mask,
            average_attn_weights=False,
        )
        tokens = self.attn_norm(tokens + attn_out)
        if self.ff is not None and self.ff_norm is not None:
            tokens = self.ff_norm(tokens + self.ff(tokens))
        return tokens


class SetSelfAttentionBackbone(nn.Module):
    def __init__(
        self,
        agent_dim: int = 7,
        weed_dim: int = 7,
        n_max: int = 16,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 1,
        ff_hidden: int = 0,
    ) -> None:
        super().__init__()
        self.agent_dim = agent_dim
        self.weed_dim = weed_dim
        self.n_max = n_max
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers

        self.agent_embed = nn.Sequential(
            nn.Linear(agent_dim, embed_dim),
            nn.ReLU(),
        )
        self.weed_embed = nn.Sequential(
            nn.Linear(weed_dim, embed_dim),
            nn.ReLU(),
        )
        self.self_attn_layers = nn.ModuleList(
            [
                _SelfAttentionBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ff_hidden=ff_hidden,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        obs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        device = next(self.parameters()).device
        x, mask = _extract_obs_and_mask(obs, device=device)
        batch_size = x.shape[0]

        agent_obs = x[:, :self.agent_dim]
        weed_start = self.agent_dim
        weed_end = weed_start + self.n_max * self.weed_dim
        weed_obs = x[:, weed_start:weed_end].reshape(batch_size, self.n_max, self.weed_dim)

        weed_weight = weed_obs[:, :, -1]
        weed_padding_mask = weed_weight == 0.0
        agent_padding_mask = torch.zeros(
            batch_size,
            1,
            dtype=torch.bool,
            device=x.device,
        )
        token_padding_mask = torch.cat([agent_padding_mask, weed_padding_mask], dim=1)

        agent_emb = self.agent_embed(agent_obs)
        weed_emb = self.weed_embed(weed_obs)
        tokens = torch.cat([agent_emb.unsqueeze(1), weed_emb], dim=1)
        for layer in self.self_attn_layers:
            tokens = layer(tokens, token_padding_mask)

        h_agent = tokens[:, 0]
        h_weed = tokens[:, 1:]
        return h_agent, agent_obs, h_weed, weed_emb, weed_padding_mask, mask


class SetSelfAttentionMaskedActor(nn.Module):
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
        num_heads: int = 4,
        num_layers: int = 1,
        ff_hidden: int = 0,
        value_hidden: int = 128,
        mask_empty_logits: bool = True,
        use_action_mask: bool = True,
    ) -> None:
        super().__init__()
        _ = state_shape, value_hidden
        self.action_dim = int(np.prod(action_shape))
        self.motion_dim = motion_dim
        self.task_dim = task_dim
        self.mask_empty_logits = mask_empty_logits
        self.use_action_mask = use_action_mask
        assert self.action_dim == motion_dim * task_dim, (
            f"action_dim {self.action_dim} != motion_dim*task_dim "
            f"{motion_dim}*{task_dim}={motion_dim * task_dim}"
        )

        self.backbone = SetSelfAttentionBackbone(
            agent_dim=agent_dim,
            weed_dim=weed_dim,
            n_max=n_max,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            ff_hidden=ff_hidden,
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
        h_agent, _agent_obs, h_weed, _weed_emb, weed_padding_mask, mask = self.backbone(obs)

        agent_exp = h_agent.unsqueeze(1).expand(-1, h_weed.shape[1], -1)
        strike_in = torch.cat([agent_exp, h_weed], dim=-1)
        strike_logits = self.strike_score(strike_in).squeeze(-1)
        if self.use_action_mask and self.mask_empty_logits:
            strike_logits = strike_logits.masked_fill(weed_padding_mask, self.NEG_INF)

        cool_logit = self.cool_score(h_agent)
        task_logits = torch.cat([cool_logit, strike_logits], dim=-1)
        if self.motion_dim == 1:
            flat_logits = task_logits
        else:
            motion_logits = self.motion_head(h_agent)
            flat_logits = (
                motion_logits.unsqueeze(-1) + task_logits.unsqueeze(-2)
            ).reshape(h_agent.shape[0], -1)

        if self.use_action_mask and mask is not None:
            flat_logits = flat_logits + (1.0 - mask) * self.NEG_INF
        return flat_logits, state


class SetSelfAttentionCritic(nn.Module):
    def __init__(
        self,
        state_shape: Sequence[int],
        agent_dim: int = 7,
        weed_dim: int = 7,
        n_max: int = 16,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 1,
        ff_hidden: int = 0,
        value_hidden: int = 128,
        backbone: Optional[SetSelfAttentionBackbone] = None,
    ) -> None:
        super().__init__()
        _ = state_shape
        if backbone is None:
            self.backbone = SetSelfAttentionBackbone(
                agent_dim=agent_dim,
                weed_dim=weed_dim,
                n_max=n_max,
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                ff_hidden=ff_hidden,
            )
        else:
            assert backbone.agent_dim == agent_dim, f"backbone.agent_dim {backbone.agent_dim} != {agent_dim}"
            assert backbone.weed_dim == weed_dim, f"backbone.weed_dim {backbone.weed_dim} != {weed_dim}"
            assert backbone.n_max == n_max, f"backbone.n_max {backbone.n_max} != {n_max}"
            assert backbone.embed_dim == embed_dim, f"backbone.embed_dim {backbone.embed_dim} != {embed_dim}"
            assert backbone.num_heads == num_heads, f"backbone.num_heads {backbone.num_heads} != {num_heads}"
            assert backbone.num_layers == num_layers, f"backbone.num_layers {backbone.num_layers} != {num_layers}"
            self.backbone = backbone
        self.value_head = nn.Sequential(
            nn.Linear(embed_dim + agent_dim, value_hidden),
            nn.ReLU(),
            nn.Linear(value_hidden, value_hidden),
            nn.ReLU(),
            nn.Linear(value_hidden, 1),
        )

    def forward(self, obs: Any) -> torch.Tensor:
        h_agent, agent_obs, _h_weed, _weed_emb, _weed_padding_mask, _mask = self.backbone(obs)
        value_in = torch.cat([h_agent, agent_obs], dim=-1)
        return self.value_head(value_in).squeeze(-1)


SetAttentionBackbone = SetSelfAttentionBackbone
SetAttentionMaskedActor = SetSelfAttentionMaskedActor
SetAttentionCritic = SetSelfAttentionCritic
