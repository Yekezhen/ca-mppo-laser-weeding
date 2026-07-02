from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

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
from networks.masked_net import Critic, MaskedActor, categorical_from_logits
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
class PPOBuildMeta:
    state_shape: tuple[int, ...]
    action_shape: int


def build_ppo_policy(cfg_data: dict[str, Any], env_cfg, device: str):
    algo_cfg = cfg_data["algo"]
    model_cfg = cfg_data.get("model", {})
    env, state_shape, action_shape = make_env_and_shapes(cfg=env_cfg, seed=0)
    hidden_sizes = tuple(model_cfg.get("hidden_sizes", [128, 128]))

    actor = MaskedActor(state_shape, action_shape, hidden_sizes=hidden_sizes).to(device)
    critic = Critic(state_shape, hidden_sizes=hidden_sizes).to(device)
    optim = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()),
        lr=float(algo_cfg["lr"]),
    )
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
    return policy, optim, PPOBuildMeta(state_shape=state_shape, action_shape=action_shape)


def run_ppo_training(
    cfg_data: dict[str, Any],
    env_cfg: EnvConfig,
    run_dir: Path,
    device: str,
    seed: int,
    *,
    total_timesteps: int | None = None,
    show_progress: bool = False,
    resume: str | Path | None = None,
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

    policy, _optim, _meta = build_ppo_policy(cfg_data, env_cfg, device)
    if resume:
        checkpoint = torch.load(resume, map_location=device, weights_only=False)
        policy.load_state_dict(checkpoint["policy"])

    train_env_num = int(env_runtime_cfg["num_train_envs"])
    eval_env_num = int(env_runtime_cfg["num_eval_envs"])
    VectorEnvCls = _resolve_vector_env_cls(env_runtime_cfg.get("vector_env_type", "dummy"))

    train_envs = VectorEnvCls(
        [make_env_fn(cfg=env_cfg, seed=seed + i) for i in range(train_env_num)]
    )
    test_envs = VectorEnvCls(
        [make_env_fn(cfg=env_cfg, seed=seed + 10_000 + i) for i in range(eval_env_num)]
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train masked PPO baseline with Tianshou")
    parser.add_argument("--config", default="configs/ppo.yaml", type=str)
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
    run_name = f"ppo_{timestamp}"
    output_root = ensure_dir(args.output_root)
    run_dir = output_root / run_name

    run_ppo_training(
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
