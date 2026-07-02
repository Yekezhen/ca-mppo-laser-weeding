from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import BaseVectorEnv, DummyVectorEnv, SubprocVectorEnv
from tianshou.policy import PPOPolicy
from tianshou.trainer import onpolicy_trainer
from tianshou.utils import TensorboardLogger
from torch.utils.tensorboard import SummaryWriter

from envs.env_factory import make_env_and_shapes, make_env_fn
from laserenv import EnvConfig
from networks.cross_attention_net import CrossAttentionCritic, CrossAttentionMaskedActor
from networks.masked_net import categorical_from_logits
from networks.set_attention_net import SetSelfAttentionCritic, SetSelfAttentionMaskedActor
from utils import build_env_config, ensure_dir, env_config_to_dict, load_yaml, save_json


def _resolve_vector_env_cls(name: str) -> type[BaseVectorEnv]:
    name = (name or "dummy").lower()
    if name == "subproc":
        return SubprocVectorEnv
    if name == "dummy":
        return DummyVectorEnv
    raise ValueError(f"Unknown vector_env_type: {name!r} (expected 'dummy' or 'subproc')")


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class CAMPPOBuildMeta:
    state_shape: tuple[int, ...]
    action_shape: int


def _build_masked_ppo_policy_from_modules(
    actor: torch.nn.Module,
    critic: torch.nn.Module,
    algo_cfg: dict[str, Any],
    env,
):
    seen_ids: set[int] = set()
    unique_params: list[torch.nn.Parameter] = []
    for p in list(actor.parameters()) + list(critic.parameters()):
        if id(p) not in seen_ids:
            seen_ids.add(id(p))
            unique_params.append(p)
    optim = torch.optim.Adam(unique_params, lr=float(algo_cfg["lr"]))
    policy = PPOPolicy(
        actor=actor,
        critic=critic,
        optim=optim,
        dist_fn=categorical_from_logits,
        eps_clip=float(algo_cfg.get("eps_clip", 0.2)),
        dual_clip=algo_cfg.get("dual_clip"),
        value_clip=bool(algo_cfg.get("value_clip", False)),
        advantage_normalization=bool(algo_cfg.get("adv_norm", True)),
        recompute_advantage=bool(algo_cfg.get("recompute_adv", False)),
        max_batchsize=int(algo_cfg.get("max_batchsize", 256)),
        vf_coef=float(algo_cfg["vf_coef"]),
        ent_coef=float(algo_cfg["ent_coef"]),
        max_grad_norm=float(algo_cfg["max_grad_norm"]),
        gae_lambda=float(algo_cfg["gae_lambda"]),
        action_space=env.action_space,
        observation_space=env.observation_space,
        discount_factor=float(algo_cfg["gamma"]),
        deterministic_eval=bool(algo_cfg.get("deterministic_eval", True)),
    )
    return policy, optim


def build_ca_mppo_policy(
    cfg_data: dict[str, Any],
    env_cfg,
    device: str,
    *,
    no_motion: bool = False,
):
    algo_cfg = cfg_data["algo"]
    model_cfg = cfg_data.get("model", {})
    env, state_shape, action_shape = make_env_and_shapes(cfg=env_cfg, seed=0, no_motion=no_motion)

    agent_dim = int(model_cfg.get("agent_dim", 7))
    weed_dim = int(model_cfg.get("weed_dim", 7))
    n_max = int(model_cfg.get("n_max", 16))
    motion_dim = int(model_cfg.get("motion_dim", 3))
    task_dim = int(model_cfg.get("task_dim", 17))
    embed_dim = int(model_cfg.get("ca_embed_dim", 64))
    n_heads = int(model_cfg.get("ca_n_heads", 4))
    value_hidden = int(model_cfg.get("ca_value_hidden", 128))
    share_backbone = bool(model_cfg.get("share_backbone", True))

    actor = CrossAttentionMaskedActor(
        state_shape=state_shape,
        action_shape=action_shape,
        agent_dim=agent_dim,
        weed_dim=weed_dim,
        n_max=n_max,
        motion_dim=motion_dim,
        task_dim=task_dim,
        embed_dim=embed_dim,
        n_heads=n_heads,
        value_hidden=value_hidden,
        mask_empty_logits=bool(model_cfg.get("mask_empty_logits", True)),
        use_action_mask=bool(model_cfg.get("use_action_mask", True)),
    ).to(device)
    critic = CrossAttentionCritic(
        state_shape=state_shape,
        agent_dim=agent_dim,
        weed_dim=weed_dim,
        n_max=n_max,
        embed_dim=embed_dim,
        n_heads=n_heads,
        value_hidden=value_hidden,
        backbone=actor.backbone if share_backbone else None,
    ).to(device)

    policy, optim = _build_masked_ppo_policy_from_modules(actor, critic, algo_cfg, env)
    return policy, optim, CAMPPOBuildMeta(state_shape=state_shape, action_shape=action_shape)


def build_set_attn_mppo_policy(
    cfg_data: dict[str, Any],
    env_cfg,
    device: str,
    *,
    no_motion: bool = False,
):
    algo_cfg = cfg_data["algo"]
    model_cfg = cfg_data.get("model", {})
    env, state_shape, action_shape = make_env_and_shapes(cfg=env_cfg, seed=0, no_motion=no_motion)

    agent_dim = int(model_cfg.get("agent_dim", 7))
    weed_dim = int(model_cfg.get("weed_dim", 7))
    n_max = int(model_cfg.get("n_max", 16))
    motion_dim = int(model_cfg.get("motion_dim", 3))
    task_dim = int(model_cfg.get("task_dim", 17))
    embed_dim = int(model_cfg.get("set_embed_dim", model_cfg.get("embed_dim", model_cfg.get("ca_embed_dim", 64))))
    num_heads = int(model_cfg.get("set_num_heads", model_cfg.get("num_heads", model_cfg.get("ca_n_heads", 4))))
    num_layers = int(model_cfg.get("set_num_layers", model_cfg.get("num_layers", 1)))
    ff_hidden = int(model_cfg.get("set_ff_hidden", model_cfg.get("ff_hidden", 0)))
    value_hidden = int(model_cfg.get("set_value_hidden", model_cfg.get("value_hidden", model_cfg.get("ca_value_hidden", 128))))
    share_backbone = bool(model_cfg.get("share_backbone", True))

    actor = SetSelfAttentionMaskedActor(
        state_shape=state_shape,
        action_shape=action_shape,
        agent_dim=agent_dim,
        weed_dim=weed_dim,
        n_max=n_max,
        motion_dim=motion_dim,
        task_dim=task_dim,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        ff_hidden=ff_hidden,
        value_hidden=value_hidden,
        mask_empty_logits=bool(model_cfg.get("mask_empty_logits", True)),
        use_action_mask=bool(model_cfg.get("use_action_mask", True)),
    ).to(device)
    critic = SetSelfAttentionCritic(
        state_shape=state_shape,
        agent_dim=agent_dim,
        weed_dim=weed_dim,
        n_max=n_max,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        ff_hidden=ff_hidden,
        value_hidden=value_hidden,
        backbone=actor.backbone if share_backbone else None,
    ).to(device)

    policy, optim = _build_masked_ppo_policy_from_modules(actor, critic, algo_cfg, env)
    return policy, optim, CAMPPOBuildMeta(state_shape=state_shape, action_shape=action_shape)


def run_ca_mppo_training(
    cfg_data: dict[str, Any],
    env_cfg: EnvConfig,
    run_dir: Path,
    device: str,
    seed: int,
    *,
    total_timesteps: int | None = None,
    show_progress: bool = False,
    no_motion: bool = False,
    resume: str | Path | None = None,
    policy_builder: Callable[..., tuple[Any, Any, CAMPPOBuildMeta]] | None = None,
) -> tuple[Path, Path]:
    """训完返回 (best_policy_path, final_policy_path).

    - 与 main() 共享 policy / trainer 构建逻辑,供消融脚本在进程内复用。
    - total_timesteps 非 None 时覆盖 cfg_data['training']['max_epoch'];
      step_per_epoch 保持不变,max_epoch = ceil(total_timesteps / step_per_epoch)。
    - run_dir 下直接落盘 best_policy.pt / final_policy.pt / train_result.json / tb/。
    - seed 顺序:先 torch/np/cuda seed,再 build policy,保证权重初始化也受控。
    """
    train_cfg = dict(cfg_data["training"])
    env_runtime_cfg = cfg_data["env"]

    if total_timesteps is not None:
        step_per_epoch = int(train_cfg["step_per_epoch"])
        train_cfg["max_epoch"] = max(1, math.ceil(int(total_timesteps) / step_per_epoch))

    _seed_everything(seed)

    builder = policy_builder or build_ca_mppo_policy
    policy, _optim, _meta = builder(cfg_data, env_cfg, device, no_motion=no_motion)
    if resume:
        checkpoint = torch.load(resume, map_location=device, weights_only=False)
        policy.load_state_dict(checkpoint["policy"])

    train_env_num = int(env_runtime_cfg["num_train_envs"])
    eval_env_num = int(env_runtime_cfg["num_eval_envs"])
    VectorEnvCls = _resolve_vector_env_cls(env_runtime_cfg.get("vector_env_type", "dummy"))

    train_envs = VectorEnvCls(
        [make_env_fn(cfg=env_cfg, seed=seed + i, no_motion=no_motion) for i in range(train_env_num)]
    )
    test_envs = VectorEnvCls(
        [make_env_fn(cfg=env_cfg, seed=seed + 10_000 + i, no_motion=no_motion) for i in range(eval_env_num)]
    )
    train_envs.seed(seed)
    test_envs.seed(seed + 20_000)

    train_collector = Collector(
        policy,
        train_envs,
        VectorReplayBuffer(
            int(
                train_cfg.get(
                    "buffer_size",
                    train_env_num * int(train_cfg["step_per_collect"]) * 4,
                )
            ),
            buffer_num=train_env_num,
        ),
    )
    test_collector = Collector(policy, test_envs)
    train_collector.reset()
    test_collector.reset()

    run_dir = ensure_dir(run_dir)
    tb_dir = ensure_dir(run_dir / "tb")
    writer = SummaryWriter(str(tb_dir))
    logger = TensorboardLogger(writer)

    best_path = run_dir / "best_policy.pt"
    final_path = run_dir / "final_policy.pt"

    def save_best_fn(best_policy) -> None:
        torch.save(
            {
                "policy": best_policy.state_dict(),
                "config": cfg_data,
                "env_config": env_config_to_dict(env_cfg),
            },
            best_path,
        )

    result = onpolicy_trainer(
        policy=policy,
        train_collector=train_collector,
        test_collector=test_collector,
        max_epoch=int(train_cfg["max_epoch"]),
        step_per_epoch=int(train_cfg["step_per_epoch"]),
        step_per_collect=int(train_cfg["step_per_collect"]),
        repeat_per_collect=int(train_cfg["repeat_per_collect"]),
        episode_per_test=int(env_runtime_cfg["num_eval_episodes"]),
        batch_size=int(train_cfg["batch_size"]),
        save_best_fn=save_best_fn,
        logger=logger,
        show_progress=show_progress,
    )

    torch.save(
        {
            "policy": policy.state_dict(),
            "config": cfg_data,
            "env_config": env_config_to_dict(env_cfg),
            "trainer_result": result,
        },
        final_path,
    )
    save_json(run_dir / "train_result.json", result)

    return best_path, final_path


def run_set_attn_mppo_training(
    cfg_data: dict[str, Any],
    env_cfg: EnvConfig,
    run_dir: Path,
    device: str,
    seed: int,
    *,
    total_timesteps: int | None = None,
    show_progress: bool = False,
    no_motion: bool = False,
    resume: str | Path | None = None,
) -> tuple[Path, Path]:
    return run_ca_mppo_training(
        cfg_data=cfg_data,
        env_cfg=env_cfg,
        run_dir=run_dir,
        device=device,
        seed=seed,
        total_timesteps=total_timesteps,
        show_progress=show_progress,
        no_motion=no_motion,
        resume=resume,
        policy_builder=build_set_attn_mppo_policy,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Tianshou CA-MPPO baseline")
    parser.add_argument("--config", default="configs/ca_mppo.yaml", type=str)
    parser.add_argument("--device", default="cpu", type=str)
    parser.add_argument("--resume", default=None, type=str)
    parser.add_argument("--output-root", default="checkpoints", type=str)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg_data = load_yaml(args.config)
    env_cfg = build_env_config(cfg_data.get("env_config", {}))
    seed = int(cfg_data["training"]["seed"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"ca_mppo_{timestamp}"
    output_root = ensure_dir(args.output_root)
    run_dir = output_root / run_name

    run_ca_mppo_training(
        cfg_data=cfg_data,
        env_cfg=env_cfg,
        run_dir=run_dir,
        device=args.device,
        seed=seed,
        show_progress=True,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
