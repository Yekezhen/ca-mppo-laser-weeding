from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from tianshou.data import Batch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algos.train_ca_mppo import build_set_attn_mppo_policy
from envs.env_factory import make_env
from laserenv import EnvConfig
from networks.set_attention_net import SetSelfAttentionCritic, SetSelfAttentionMaskedActor
from utils import load_yaml

AGENT_DIM = 7
WEED_DIM = 7
N_MAX = 16
MOTION_DIM = 3
TASK_DIM = 17
ACTION_DIM = MOTION_DIM * TASK_DIM
OBS_DIM = AGENT_DIM + N_MAX * WEED_DIM


def _make_actor() -> SetSelfAttentionMaskedActor:
    torch.manual_seed(0)
    return SetSelfAttentionMaskedActor(
        state_shape=(OBS_DIM,),
        action_shape=ACTION_DIM,
        agent_dim=AGENT_DIM,
        weed_dim=WEED_DIM,
        n_max=N_MAX,
        motion_dim=MOTION_DIM,
        task_dim=TASK_DIM,
    )


def _make_critic() -> SetSelfAttentionCritic:
    torch.manual_seed(1)
    return SetSelfAttentionCritic(
        state_shape=(OBS_DIM,),
        agent_dim=AGENT_DIM,
        weed_dim=WEED_DIM,
        n_max=N_MAX,
    )


def _random_obs(batch_size: int, empty_slots: int = 0, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((batch_size, OBS_DIM)).astype(np.float32)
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


def test_actor_and_critic_output_shapes():
    actor = _make_actor()
    critic = _make_critic()
    obs = _random_obs(batch_size=4)

    logits, _ = actor(obs)
    value = critic(obs)

    assert logits.shape == (4, ACTION_DIM)
    assert value.shape == (4,)


def test_external_flat_action_mask_is_applied():
    actor = _make_actor()
    obs = _random_obs(batch_size=2)
    forbidden = [3, 7, 20, 44]
    obs["mask"][:, forbidden] = 0.0

    logits, _ = actor(obs)

    assert logits[:, forbidden].max().item() < -1e8
    valid_mask = obs["mask"].bool()
    assert torch.isfinite(logits[valid_mask]).all()
    assert logits[valid_mask].min().item() > -1e8


def test_empty_slot_strike_actions_are_masked_and_finite_elsewhere():
    actor = _make_actor()
    empty = 5
    obs = _random_obs(batch_size=2, empty_slots=empty, seed=3)

    logits, _ = actor(obs)

    assert torch.isfinite(logits[:, [0, TASK_DIM, TASK_DIM * 2]]).all()
    for motion in range(MOTION_DIM):
        for slot in range(N_MAX - empty, N_MAX):
            task = 1 + slot
            flat_idx = motion * TASK_DIM + task
            assert logits[:, flat_idx].max().item() < -1e8


def test_all_empty_window_does_not_nan():
    actor = _make_actor()
    obs = _random_obs(batch_size=3, empty_slots=N_MAX, seed=7)

    logits, _ = actor(obs)

    assert not torch.isnan(logits).any()
    assert torch.isfinite(logits[:, [0, TASK_DIM, TASK_DIM * 2]]).all()


def test_use_action_mask_false_skips_empty_and_external_masks():
    actor = _make_actor()
    actor.use_action_mask = False
    obs = _random_obs(batch_size=2, empty_slots=4, seed=11)
    forbidden = [3, 7, 20, 44]
    obs["mask"][:, forbidden] = 0.0

    logits, _ = actor(obs)

    assert torch.isfinite(logits).all()
    assert logits[:, forbidden].min().item() > -1e8
    for motion in range(MOTION_DIM):
        for slot in range(N_MAX - 4, N_MAX):
            task = 1 + slot
            flat_idx = motion * TASK_DIM + task
            assert logits[:, flat_idx].min().item() > -1e8


def test_broadcast_add_matches_flat_joint_contract():
    actor = _make_actor()
    actor.mask_empty_logits = False
    obs = _random_obs(batch_size=1)

    logits, _ = actor(obs)
    logits = logits.view(1, MOTION_DIM, TASK_DIM)

    diff = logits[0, :, 1:] - logits[0, :, :1]
    for m in range(1, MOTION_DIM):
        assert torch.allclose(diff[m], diff[0], atol=1e-5)


def test_shared_backbone_gradient_flows_through_actor_and_critic():
    actor = _make_actor()
    critic = SetSelfAttentionCritic(state_shape=(OBS_DIM,), backbone=actor.backbone)
    obs = _random_obs(batch_size=3)

    logits, _ = actor(obs)
    value = critic(obs)
    loss = logits.sum() + value.sum()
    loss.backward()

    w = actor.backbone.agent_embed[0].weight
    assert w.grad is not None
    assert torch.abs(w.grad).sum().item() > 0.0


def test_motion_dim_one_outputs_task_logits_only():
    torch.manual_seed(2)
    actor = SetSelfAttentionMaskedActor(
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
        SetSelfAttentionMaskedActor(
            state_shape=(OBS_DIM,),
            action_shape=50,
            motion_dim=MOTION_DIM,
            task_dim=TASK_DIM,
        )


def test_build_policy_and_evaluate_one_episode_smoke():
    cfg_data = load_yaml(ROOT / "configs" / "set_attn_mppo_smoke.yaml")
    env_cfg = EnvConfig(time_budget=2.0, num_weeds=6, num_weeds_min=6, num_weeds_max=6)

    policy, _optim, meta = build_set_attn_mppo_policy(cfg_data, env_cfg, "cpu")
    env = make_env(env_cfg, seed=123)
    try:
        obs, _info = env.reset(seed=123)
        with torch.no_grad():
            result = policy(Batch(obs=Batch(obs=[obs["obs"]], mask=[obs["mask"]]), info={}))
        action = int(result.act[0])
        next_obs, reward, terminated, truncated, info = env.step(action)

        assert meta.action_shape == ACTION_DIM
        assert next_obs["obs"].shape == obs["obs"].shape
        assert next_obs["mask"].shape == (ACTION_DIM,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert "current_speed" in info
    finally:
        env.close()
