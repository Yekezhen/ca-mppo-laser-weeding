"""Generate sensitivity comparison plots from results/<algo>_eval_*.json.

Two groups:
  * weed density (low / medium / high)  - x axis
  * spatial pattern (sparse / cluster / band) - x axis

One figure per metric per group. Each figure has one line per algorithm.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt


ALGOS_DEFAULT = ["dqn", "a2c", "ppo", "ca_mppo"]

ALGO_DISPLAY = {
    "dqn": "DQN",
    "a2c": "A2C",
    "ppo": "PPO",
    "ca_mppo": "CA-MPPO",
}

ALGO_STYLE = {
    "dqn":     {"color": "#888888", "marker": "s", "linestyle": "--", "linewidth": 1.6, "zorder": 2},
    "a2c":     {"color": "#4C78A8", "marker": "^", "linestyle": "--", "linewidth": 1.6, "zorder": 2},
    "ppo":     {"color": "#59A14F", "marker": "D", "linestyle": "--", "linewidth": 1.6, "zorder": 2},
    "ca_mppo": {"color": "#E15759", "marker": "o", "linestyle": "-",  "linewidth": 2.2, "zorder": 3},
}

DENSITY_ORDER = ["low", "medium", "high"]
SPATIAL_ORDER = ["sparse", "cluster", "band"]

DENSITY_TICKS = ["Low", "Medium", "High"]
SPATIAL_TICKS = ["Sparse", "Cluster", "Band"]

METRICS = [
    ("avg_hit",           "Hit Rate",                 "up"),
    ("avg_w_hit",         "Weighted Hit Rate",        "up"),
    ("avg_time",          "Average Time (s)",         "down"),
    ("avg_max_temp",      "Max Temperature",          "down"),
    ("avg_mean_temp",     "Mean Temperature",         "down"),
    ("weighted_move_eff", "Weighted Move Efficiency", "up"),
]

ARROW = {"up": "↑", "down": "↓"}


def warn(msg: str) -> None:
    print(f"[plot_sensitivity] WARNING: {msg}", file=sys.stderr)


def load_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        warn(f"failed to parse {path.name}: {exc}")
        return None


def load_density_metrics(results_dir: Path, algo: str, level: str):
    path = results_dir / f"{algo}_eval_{level}.json"
    data = load_json(path)
    if data is None:
        warn(f"missing file {path.name}")
        return None, None
    try:
        entry = data["per_density"][level]
    except KeyError:
        warn(f"{path.name}: no per_density[{level}] block")
        return None, None
    return entry.get("metrics", {}), entry.get("num_episodes")


def load_spatial_metrics(results_dir: Path, algo: str, pattern: str):
    path = results_dir / f"{algo}_eval_{pattern}.json"
    data = load_json(path)
    if data is None:
        warn(f"missing file {path.name}")
        return None, None
    return data.get("metrics", {}), data.get("num_episodes")


def collect(results_dir: Path, algos, order, loader):
    """Return {algo: {x: metrics_dict}}."""
    values = {}
    for algo in algos:
        values[algo] = {}
        for x in order:
            metrics, _ = loader(results_dir, algo, x)
            values[algo][x] = metrics or {}
    return values


def plot_group(
    kind: str,
    order,
    tick_labels,
    values,
    algos,
    metrics,
    xlabel: str,
    out_dir: Path,
    dpi: int,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    produced = 0

    for entry in metrics:
        key, label, direction = entry
        fig, ax = plt.subplots(figsize=(6.4, 4.2))

        any_line = False
        for algo in algos:
            ys = []
            for x in order:
                v = values[algo].get(x, {}).get(key)
                ys.append(v if v is not None else float("nan"))

            if all(y != y for y in ys):
                warn(f"{kind}/{key}: {algo} has no data, skipping line")
                continue

            style = ALGO_STYLE.get(algo, {"marker": "o"})
            ax.plot(tick_labels, ys, label=ALGO_DISPLAY.get(algo, algo), **style)
            any_line = True

        if not any_line:
            plt.close(fig)
            warn(f"{kind}/{key}: no algorithm had data, skipping figure")
            continue

        title_suffix = "Weed Density" if kind == "density" else "Spatial Pattern"
        arrow = ARROW.get(direction, "")
        title = f"{label} vs {title_suffix}"
        if arrow:
            title = f"{title} ({arrow})"
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", frameon=False)

        out_path = out_dir / f"{kind}_{key}.png"
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        produced += 1

    return produced


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/plots/sensitivity"))
    parser.add_argument("--algorithms", nargs="+", default=ALGOS_DEFAULT)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument(
        "--group",
        choices=["both", "density", "spatial"],
        default="both",
        help="which comparison group to plot",
    )
    args = parser.parse_args()

    results_dir = args.results_dir.resolve()
    if not results_dir.is_dir():
        print(f"results dir not found: {results_dir}", file=sys.stderr)
        return 2

    total = 0

    if args.group in ("both", "density"):
        values = collect(results_dir, args.algorithms, DENSITY_ORDER, load_density_metrics)
        total += plot_group(
            "density",
            DENSITY_ORDER,
            DENSITY_TICKS,
            values,
            args.algorithms,
            METRICS,
            xlabel="Weed Density",
            out_dir=args.output_dir,
            dpi=args.dpi,
        )

    if args.group in ("both", "spatial"):
        values = collect(results_dir, args.algorithms, SPATIAL_ORDER, load_spatial_metrics)
        total += plot_group(
            "spatial",
            SPATIAL_ORDER,
            SPATIAL_TICKS,
            values,
            args.algorithms,
            METRICS,
            xlabel="Spatial Pattern",
            out_dir=args.output_dir,
            dpi=args.dpi,
        )

    print(f"[plot_sensitivity] wrote {total} figure(s) to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
