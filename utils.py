from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from laserenv import EnvConfig


ROOT = Path(__file__).resolve().parent
DEFAULT_EVAL_SEEDS = [42 + i for i in range(100)]


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def build_env_config(overrides: dict[str, Any] | None = None) -> EnvConfig:
    cfg = EnvConfig()
    for key, value in (overrides or {}).items():
        if value is None:
            continue
        if not hasattr(cfg, key):
            raise ValueError(f"EnvConfig has no field '{key}'")
        setattr(cfg, key, value)
    return cfg


def save_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_or_create_eval_seeds(path: str | Path, count: int = 100) -> list[int]:
    path = Path(path)
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [int(x) for x in data]
    seeds = DEFAULT_EVAL_SEEDS[:count]
    save_json(path, seeds)
    return seeds


def env_config_to_dict(cfg: EnvConfig) -> dict[str, Any]:
    return asdict(cfg)


def resolve_output_path(raw: str | Path) -> Path:
    """把 CLI 传入的 --output / --output-dir 解析成相对当前工作目录的路径。

    Windows 上 `/results/foo.json` 会落到当前盘符根目录,
    用户通常并不是这个意思。这里把"有 root 但没有盘符"的路径(例如 `/x`、
    `\\x`)去掉前导分隔符,按 cwd 相对解析。带盘符的绝对路径
    和 UNC 路径(`\\\\server\\share\\...`)原样保留。
    """
    raw_str = str(raw)
    p = Path(raw_str)
    if p.drive == "" and p.root != "":
        stripped = raw_str.lstrip("/\\")
        return Path.cwd() / stripped
    if p.is_absolute():
        return p
    return Path.cwd() / p
