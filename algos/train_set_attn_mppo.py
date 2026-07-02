from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algos.train_ca_mppo import build_set_attn_mppo_policy, run_set_attn_mppo_training
from utils import build_env_config, ensure_dir, load_yaml


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Tianshou Set/Self-Attn. MPPO baseline")
    parser.add_argument("--config", default="configs/set_attn_mppo.yaml", type=str)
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
    run_name = f"set_attn_mppo_{timestamp}"
    output_root = ensure_dir(args.output_root)
    run_dir = output_root / run_name

    run_set_attn_mppo_training(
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
