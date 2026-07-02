from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def test_reward_ablation_smoke(tmp_path: Path) -> None:
    out_root = tmp_path / "reward_ablation"
    cmd = [
        PYTHON,
        str(ROOT / "scripts" / "reward_ablation.py"),
        "--config",
        "configs/ca_mppo_smoke.yaml",
        "--only",
        "full",
        "no_heat",
        "--seeds",
        "22",
        "--total-timesteps",
        "40",
        "--eval-episodes",
        "5",
        "--out-root",
        str(out_root),
        "--device",
        "cpu",
    ]
    subprocess.run(cmd, cwd=ROOT, check=True, timeout=180)

    eval_raw_path = out_root / "eval_raw.json"
    summary_path = out_root / "summary.json"
    table_path = out_root / "table4_reward_ablation.md"

    assert eval_raw_path.is_file()
    assert summary_path.is_file()
    assert table_path.is_file()

    eval_raw = json.loads(eval_raw_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert set(eval_raw["groups"]) == {"full", "no_heat"}
    assert set(summary["groups"]) == {"full", "no_heat"}

    for group in ("full", "no_heat"):
        run = eval_raw["groups"][group]["22"]
        assert len(run["per_episode"]) == 5
        assert Path(run["checkpoint"]).is_file()
        assert {"avg_speed", "overheated", "temp_safety", "step_eff", "time_eff"} <= run["per_episode"][0].keys()
        assert {"avg_speed", "avg_overheat_rate", "avg_temp_safety", "avg_step_eff", "avg_time_eff"} <= run["summary"].keys()
        assert "avg_score" in summary["groups"][group]

    table = table_path.read_text(encoding="utf-8")
    assert "full" in table
    assert "no_heat" in table


def test_structure_ablation_smoke(tmp_path: Path) -> None:
    out_root = tmp_path / "structure_ablation"
    cmd = [
        PYTHON,
        str(ROOT / "scripts" / "structure_ablation.py"),
        "--config",
        "configs/ca_mppo_smoke.yaml",
        "--only",
        "full",
        "set_self_attn",
        "no_cross_attn",
        "--seeds",
        "22",
        "--total-timesteps",
        "40",
        "--eval-episodes",
        "5",
        "--out-root",
        str(out_root),
        "--device",
        "cpu",
    ]
    subprocess.run(cmd, cwd=ROOT, check=True, timeout=180)

    eval_raw_path = out_root / "eval_raw.json"
    summary_path = out_root / "summary.json"
    table_path = out_root / "table4_structure_ablation.md"

    assert eval_raw_path.is_file()
    assert summary_path.is_file()
    assert table_path.is_file()

    eval_raw = json.loads(eval_raw_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert set(eval_raw["groups"]) == {"full", "set_self_attn", "no_cross_attn"}
    assert set(summary["groups"]) == {"full", "set_self_attn", "no_cross_attn"}

    for group in ("full", "set_self_attn", "no_cross_attn"):
        run = eval_raw["groups"][group]["22"]
        assert len(run["per_episode"]) == 5
        assert Path(run["checkpoint"]).is_file()
        assert {"avg_speed", "overheated", "temp_safety", "step_eff", "time_eff"} <= run["per_episode"][0].keys()
        assert {"avg_speed", "avg_overheat_rate", "avg_temp_safety", "avg_step_eff", "avg_time_eff"} <= run["summary"].keys()
        assert "avg_score" in summary["groups"][group]

    table = table_path.read_text(encoding="utf-8")
    assert "CA-MPPO" in table
    assert "Set/Self-Attn." in table
    assert "w/o Cross-Attn." in table
