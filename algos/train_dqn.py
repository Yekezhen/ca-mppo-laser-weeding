from __future__ import annotations

import argparse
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
from tianshou.policy import DQNPolicy
from tianshou.trainer import offpolicy_trainer
from tianshou.utils import TensorboardLogger
from torch.utils.tensorboard import SummaryWriter

from envs.env_factory import make_env_and_shapes, make_env_fn
from networks.masked_net import QNet
from utils import build_env_config, ensure_dir, env_config_to_dict, load_yaml, save_json


def _resolve_vector_env_cls(name: str) -> type[BaseVectorEnv]:
    name = (name or "dummy").lower()
    if name == "subproc":
        return SubprocVectorEnv
    if name == "dummy":
        return DummyVectorEnv
    raise ValueError(f"Unknown vector_env_type: {name!r} (expected 'dummy' or 'subproc')")


@dataclass
class DQNBuildMeta:
    state_shape: tuple[int, ...]
    action_shape: int


def build_dqn_policy(cfg_data: dict[str, Any], env_cfg, device: str):
    algo_cfg = cfg_data["algo"]
    model_cfg = cfg_data.get("model", {})
    _env, state_shape, action_shape = make_env_and_shapes(cfg=env_cfg, seed=0)
    hidden_sizes = tuple(model_cfg.get("hidden_sizes", [128, 128]))

    net = QNet(state_shape, action_shape, hidden_sizes=hidden_sizes).to(device)
    optim = torch.optim.Adam(net.parameters(), lr=float(algo_cfg["lr"]))
    policy = DQNPolicy(
        model=net,
        optim=optim,
        discount_factor=float(algo_cfg["gamma"]),
        estimation_step=int(algo_cfg["n_step"]),
        target_update_freq=int(algo_cfg["target_update_freq"]),
        is_double=bool(algo_cfg.get("is_double", True)),
        action_space=_env.action_space,
        observation_space=_env.observation_space,
    )
    return policy, optim, DQNBuildMeta(state_shape=state_shape, action_shape=action_shape)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train masked DQN baseline with Tianshou")
    parser.add_argument("--config", default="configs/dqn.yaml", type=str)
    parser.add_argument("--device", default="cpu", type=str)
    parser.add_argument("--resume", default=None, type=str)
    parser.add_argument("--output-root", default="checkpoints", type=str)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg_data = load_yaml(args.config)
    env_cfg = build_env_config(cfg_data.get("env_config", {}))
    algo_cfg = cfg_data["algo"]
    train_cfg = cfg_data["training"]
    env_runtime_cfg = cfg_data["env"]

    policy, _optim, _meta = build_dqn_policy(cfg_data, env_cfg, args.device)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=args.device, weights_only=False)
        policy.load_state_dict(checkpoint["policy"])

    seed = int(train_cfg["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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
        VectorReplayBuffer(int(train_cfg["buffer_size"]), buffer_num=train_env_num),
        exploration_noise=True,
    )
    test_collector = Collector(policy, test_envs)
    train_collector.reset()
    test_collector.reset()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"dqn_{timestamp}"
    output_root = ensure_dir(args.output_root)
    run_dir = ensure_dir(output_root / run_name)
    tb_dir = ensure_dir(run_dir / "tb")
    writer = SummaryWriter(str(tb_dir))
    logger = TensorboardLogger(writer)

    def train_fn(epoch: int, env_step: int) -> None:
        decay_steps = int(algo_cfg["eps_decay_steps"])
        eps_train = float(algo_cfg["eps_train"])
        eps_test = float(algo_cfg["eps_test"])
        if env_step <= decay_steps:
            ratio = env_step / max(decay_steps, 1)
            eps = eps_train * (1.0 - ratio) + eps_test * ratio
        else:
            eps = eps_test
        policy.set_eps(float(eps))

    def test_fn(epoch: int, env_step: int | None) -> None:
        policy.set_eps(float(algo_cfg["eps_test"]))

    def save_best_fn(best_policy) -> None:
        torch.save(
            {
                "policy": best_policy.state_dict(),
                "config": cfg_data,
                "env_config": env_config_to_dict(env_cfg),
            },
            run_dir / "best_policy.pt",
        )

    result = offpolicy_trainer(
        policy=policy,
        train_collector=train_collector,
        test_collector=test_collector,
        max_epoch=int(train_cfg["max_epoch"]),
        step_per_epoch=int(train_cfg["step_per_epoch"]),
        step_per_collect=int(train_cfg["step_per_collect"]),
        episode_per_test=int(env_runtime_cfg["num_eval_episodes"]),
        batch_size=int(train_cfg["batch_size"]),
        update_per_step=float(train_cfg["update_per_step"]),
        train_fn=train_fn,
        test_fn=test_fn,
        save_best_fn=save_best_fn,
        logger=logger,
        show_progress=True,
    )

    torch.save(
        {
            "policy": policy.state_dict(),
            "config": cfg_data,
            "env_config": env_config_to_dict(env_cfg),
            "trainer_result": result,
        },
        run_dir / "final_policy.pt",
    )
    save_json(run_dir / "train_result.json", result)


if __name__ == "__main__":
    main()
