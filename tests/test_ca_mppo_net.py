"""Structural sanity tests for the Tianshou-side CA-MPPO network.

These tests only verify the claims the implementation plan (ch 18.12)
lists as structural invariants — shape, external hard mask, empty-slot
mask, motion/task broadcast. They intentionally don't touch training.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from networks.cross_attention_net import (  # noqa: E402
    CrossAttentionCritic,
    CrossAttentionMaskedActor,
)

AGENT_DIM = 7
WEED_DIM = 7
N_MAX = 16
MOTION_DIM = 3
TASK_DIM = 17
ACTION_DIM = MOTION_DIM * TASK_DIM  # 51
OBS_DIM = AGENT_DIM + N_MAX * WEED_DIM  # 119


def _make_actor() -> CrossAttentionMaskedActor:
    torch.manual_seed(0)
    return CrossAttentionMaskedActor(
        state_shape=(OBS_DIM,),
        action_shape=ACTION_DIM,
        agent_dim=AGENT_DIM,
        weed_dim=WEED_DIM,
        n_max=N_MAX,
        motion_dim=MOTION_DIM,
        task_dim=TASK_DIM,
    )


def _make_critic() -> CrossAttentionCritic:
    torch.manual_seed(1)
    return CrossAttentionCritic(
        state_shape=(OBS_DIM,),
        agent_dim=AGENT_DIM,
        weed_dim=WEED_DIM,
        n_max=N_MAX,
    )


def _random_obs(batch_size: int, empty_slots: int = 0, seed: int = 0) -> dict:
    """Build a stripped obs + all-ones mask, with optional empty trailing slots."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((batch_size, OBS_DIM)).astype(np.float32)
    # 保证每个 weed 的 weight(最后一维)非零,除非显式设为空槽位
    for b in range(batch_size):
        for k in range(N_MAX):
            weight_idx = AGENT_DIM + k * WEED_DIM + (WEED_DIM - 1)
            x[b, weight_idx] = 1.0 + float(rng.random())
        for k in range(N_MAX - empty_slots, N_MAX):
            weight_idx = AGENT_DIM + k * WEED_DIM + (WEED_DIM - 1)
            x[b, weight_idx] = 0.0
    mask = np.ones((batch_size, ACTION_DIM), dtype=np.float32)
    return {
        "obs": torch.from_numpy(x),
        "mask": torch.from_numpy(mask),
    }


def test_actor_output_shape():
    actor = _make_actor()
    obs = _random_obs(batch_size=4)
    logits, _ = actor(obs)
    assert logits.shape == (4, ACTION_DIM)


def test_critic_output_shape():
    critic = _make_critic()
    obs = _random_obs(batch_size=4)
    v = critic(obs)
    assert v.shape == (4,)


def test_external_mask_pushes_prob_to_zero():
    actor = _make_actor()
    obs = _random_obs(batch_size=2)
    # 手动把一批动作禁掉
    forbidden = [3, 7, 20, 44]
    obs["mask"][:, forbidden] = 0.0
    logits, _ = actor(obs)
    probs = torch.softmax(logits, dim=-1)
    assert probs[:, forbidden].max().item() < 1e-6
    # 合法动作里至少有一个拿到非零概率
    assert probs.sum(dim=-1).min().item() > 0.9


def test_empty_slot_strike_logits_are_masked():
    """末尾若干个 weed 槽位置空,对应 strike 动作的 flat logits 应被压到 -1e9 附近。"""
    actor = _make_actor()
    empty = 5
    obs = _random_obs(batch_size=2, empty_slots=empty, seed=3)
    logits, _ = actor(obs)
    # flat index = motion * task_dim + task;task=0 是 COOL,task>=1 对应 strike slot task-1
    for motion in range(MOTION_DIM):
        for slot in range(N_MAX - empty, N_MAX):
            task = 1 + slot
            flat_idx = motion * TASK_DIM + task
            assert logits[:, flat_idx].max().item() < -1e8


def test_use_action_mask_false_skips_empty_and_external_masks():
    actor = _make_actor()
    actor.use_action_mask = False
    empty = 4
    obs = _random_obs(batch_size=2, empty_slots=empty, seed=11)
    forbidden = [3, 7, 20, 44]
    obs["mask"][:, forbidden] = 0.0

    logits, _ = actor(obs)

    assert torch.isfinite(logits).all()
    for motion in range(MOTION_DIM):
        for slot in range(N_MAX - empty, N_MAX):
            task = 1 + slot
            flat_idx = motion * TASK_DIM + task
            assert logits[:, flat_idx].min().item() > -1e8
    assert logits[:, forbidden].min().item() > -1e8


def test_broadcast_add_matches_reshape_contract():
    """
    上游用 motion_logits.unsqueeze(-1) + task_logits.unsqueeze(-2) → (B,3,17) → (B,51)。
    flat_index = motion * task_dim + task。这条测试验证 reshape 顺序没写反。
    """
    actor = _make_actor()
    obs = _random_obs(batch_size=1)
    # 关闭 empty-slot mask 以便检查 broadcast 本身的索引行为
    actor.mask_empty_logits = False
    logits, _ = actor(obs)
    logits = logits.view(1, MOTION_DIM, TASK_DIM)
    # 差值(m, t) - (m, 0) 对所有 m 是同一个量,因为 motion 贡献在 unsqueeze 后被抵消
    diff = logits[0, :, 1:] - logits[0, :, :1]
    for m in range(1, MOTION_DIM):
        assert torch.allclose(diff[m], diff[0], atol=1e-5)


def test_all_empty_window_does_not_nan():
    actor = _make_actor()
    # 整批 weeds 全空:backbone 内部的兜底逻辑应把 slot 0 的 padding 解除,避免 NaN
    obs = _random_obs(batch_size=2, empty_slots=N_MAX, seed=7)
    logits, _ = actor(obs)
    assert torch.isfinite(logits).all()


def test_shared_backbone_dedup_keeps_one_copy():
    """方案 B: critic 接外部 backbone 时,actor.parameters() + critic.parameters() 会有 id 重叠;
    optimizer 喂参数前必须按 id 去重,保证每个 tensor 只收一次梯度。"""
    actor = _make_actor()
    critic = CrossAttentionCritic(
        state_shape=(OBS_DIM,),
        agent_dim=AGENT_DIM,
        weed_dim=WEED_DIM,
        n_max=N_MAX,
        backbone=actor.backbone,
    )
    # backbone 被两边共享,所以 id 重叠
    actor_ids = {id(p) for p in actor.parameters()}
    critic_ids = {id(p) for p in critic.parameters()}
    assert len(actor_ids & critic_ids) > 0, "shared backbone 应当出现 id 重叠"
    # 去重后的参数数 == actor 参数 ∪ critic 专属参数(value_head)
    total_unique = len(actor_ids | critic_ids)
    # critic 专属部分应是 value_head
    critic_only = len(critic_ids - actor_ids)
    value_head_params = sum(1 for _ in critic.value_head.parameters())
    assert critic_only == value_head_params, f"critic 独占 {critic_only} 个 tensor, value_head 有 {value_head_params} 个"
    # 原始并列长度 > 去重长度,证明确有重复
    assert len(list(actor.parameters())) + len(list(critic.parameters())) > total_unique


def test_shared_backbone_gradient_flows_through_both_heads():
    """共享 backbone 时,从 actor logits 和 critic value 都反传一次,backbone 梯度应累积,且非零。"""
    actor = _make_actor()
    critic = CrossAttentionCritic(state_shape=(OBS_DIM,), backbone=actor.backbone)
    obs = _random_obs(batch_size=3)
    logits, _ = actor(obs)
    value = critic(obs)
    loss = logits.sum() + value.sum()
    loss.backward()
    # 取 backbone 第一层 weight,grad 应非零
    w = actor.backbone.agent_embed[0].weight
    assert w.grad is not None
    assert torch.abs(w.grad).sum().item() > 0.0


def test_motion_dim_one_outputs_task_logits_only():
    torch.manual_seed(2)
    actor = CrossAttentionMaskedActor(
        state_shape=(OBS_DIM,),
        action_shape=TASK_DIM,
        agent_dim=AGENT_DIM,
        weed_dim=WEED_DIM,
        n_max=N_MAX,
        motion_dim=1,
        task_dim=TASK_DIM,
    )
    obs = _random_obs(batch_size=3)
    obs["mask"] = obs["mask"][:, :TASK_DIM]
    logits, _ = actor(obs)
    assert logits.shape == (3, TASK_DIM)


def test_shape_assertion_catches_bad_dims():
    with pytest.raises(AssertionError):
        CrossAttentionMaskedActor(
            state_shape=(OBS_DIM,),
            action_shape=50,  # 故意与 motion*task=51 不匹配
            motion_dim=MOTION_DIM,
            task_dim=TASK_DIM,
        )
